"""Dataset inspection, cleaning and patch cropping for RDD2022.

The dataset ships Pascal-VOC bounding boxes for whole road scenes.  This module
turns those annotations into a *classification* table of damage patches:

    scan      -> every XML is parsed into one row per bounding box
    clean     -> non-target classes, tiny boxes and off-image boxes are dropped
    crop      -> each surviving box is cropped with context, resized and saved

Every dropped row is counted, so the cleaning log in ``artifacts/`` can be
reported honestly in the paper and the README.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from . import config as C

ANNOTATION_SUFFIX = ".xml"
IMAGE_SUFFIX = ".jpg"


# ---------------------------------------------------------------------------
# Pascal-VOC parsing
# ---------------------------------------------------------------------------
@dataclass
class VocImage:
    """One parsed annotation file."""

    image_id: str
    image_path: Path
    width: int
    height: int
    objects: List[Dict] = field(default_factory=list)
    parse_error: Optional[str] = None


def parse_voc_file(xml_path: Path) -> VocImage:
    """Parse one Pascal-VOC XML file into a :class:`VocImage`."""
    xml_path = Path(xml_path)
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        return VocImage(xml_path.stem, Path(""), 0, 0, [], parse_error=str(exc))

    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    filename = root.findtext("filename") or f"{xml_path.stem}{IMAGE_SUFFIX}"

    objects: List[Dict] = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            coords = {k: float(box.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")}
        except (TypeError, ValueError):
            continue
        objects.append({"class_name": (obj.findtext("name") or "").strip(), **coords})

    return VocImage(xml_path.stem, Path(filename), width, height, objects)


def _country_dirs(raw_dir: Path, country: str) -> Tuple[Path, Path]:
    """Return ``(image_dir, annotation_dir)`` for one country's train split."""
    base = Path(raw_dir) / country / "train"
    image_dir = base / "images"
    annotation_dir = base / "annotations"
    if not annotation_dir.is_dir():
        # Some mirrors flatten annotations next to the images
        annotation_dir = base
    if not image_dir.is_dir():
        image_dir = base
    return image_dir, annotation_dir


def annotation_index(raw_dir: Path, country: str) -> Dict[str, Path]:
    """Map ``image_id -> annotation path`` for one country."""
    _, annotation_dir = _country_dirs(raw_dir, country)
    return {path.stem: path for path in sorted(annotation_dir.rglob(f"*{ANNOTATION_SUFFIX}"))}


def sample_image_ids(raw_dir: Path, country: str, max_images: Optional[int],
                     random_state: int = C.RANDOM_STATE) -> List[str]:
    """Deterministically sample ``max_images`` annotation ids for one country."""
    ids = sorted(annotation_index(raw_dir, country))
    if max_images is not None and len(ids) > max_images:
        rng = np.random.default_rng(random_state)
        picked = rng.choice(len(ids), size=max_images, replace=False)
        ids = [ids[i] for i in np.sort(picked)]
    return ids


def scan_annotations(raw_dir: Path, countries: Sequence[str],
                     max_images_per_country: Optional[int] = C.MAX_IMAGES_PER_COUNTRY,
                     verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Parse the annotations of ``countries`` into two tables.

    Returns
    -------
    boxes : one row per bounding box found in the selected XML files
    images : one row per selected image (width, height, number of boxes)
    stats : raw counters used by the cleaning log
    """
    box_rows: List[Dict] = []
    image_rows: List[Dict] = []
    stats: Dict[str, Dict[str, int]] = {}

    for country in countries:
        image_dir, _ = _country_dirs(raw_dir, country)
        index = annotation_index(raw_dir, country)
        ids = sample_image_ids(raw_dir, country, max_images_per_country)
        parsed_ok = parse_errors = 0
        for image_id in ids:
            voc = parse_voc_file(index[image_id])
            if voc.parse_error:
                parse_errors += 1
                continue
            parsed_ok += 1
            candidate = image_dir / (voc.image_path.name or f"{image_id}{IMAGE_SUFFIX}")
            if not candidate.exists():
                candidate = image_dir / f"{image_id}{IMAGE_SUFFIX}"
            image_path = candidate
            image_rows.append({
                "source_image_id": image_id,
                "country": country,
                "image_path": str(image_path),
                "width": voc.width,
                "height": voc.height,
                "n_boxes": len(voc.objects),
            })
            for obj in voc.objects:
                box_rows.append({
                    "source_image_id": image_id,
                    "country": country,
                    "class_name": obj["class_name"],
                    "xmin": obj["xmin"], "ymin": obj["ymin"],
                    "xmax": obj["xmax"], "ymax": obj["ymax"],
                    "image_width": voc.width, "image_height": voc.height,
                    "image_path": str(image_path),
                })
        stats[country] = {
            "images_selected": len(ids),
            "annotations_parsed": parsed_ok,
            "annotation_parse_errors": parse_errors,
        }
        if verbose:
            print(f"[data] {country}: {parsed_ok} annotations parsed, {parse_errors} unreadable")

    boxes = pd.DataFrame(box_rows)
    images = pd.DataFrame(image_rows)
    if boxes.empty:
        raise RuntimeError(
            f"no annotations found under {raw_dir}; check that the archive was extracted "
            "into <data_dir>/<Country>/train/annotations")
    return boxes, images, stats


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_annotations(boxes: pd.DataFrame,
                      target_classes: Sequence[str] = C.TARGET_CLASSES,
                      ignored_classes: Sequence[str] = C.IGNORED_CLASSES,
                      min_box_side: int = C.MIN_BOX_SIDE,
                      min_clamped_area_ratio: float = C.MIN_CLAMPED_AREA_RATIO,
                      ) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drop unusable boxes and return ``(clean_boxes, log)``.

    Cleaning rules, in order (each step's removals are logged):
      1. class not one of the four required classes;
      2. degenerate geometry (NaN, zero or negative width/height);
      3. shorter side below ``min_box_side`` pixels;
      4. box mostly outside the image after clamping to the image bounds.
    """
    log: Dict[str, int] = {"input_boxes": int(len(boxes))}
    frame = boxes.copy()

    # 1. class filter
    is_ignored = frame["class_name"].isin(ignored_classes)
    unknown = ~frame["class_name"].isin(list(target_classes) + list(ignored_classes))
    log["dropped_ignored_class"] = int(is_ignored.sum())
    log["dropped_unknown_class"] = int(unknown.sum())
    frame = frame[~is_ignored & ~unknown].copy()

    # 2. degenerate geometry
    frame["box_width"] = frame["xmax"] - frame["xmin"]
    frame["box_height"] = frame["ymax"] - frame["ymin"]
    bad_geometry = (~np.isfinite(frame[["xmin", "ymin", "xmax", "ymax"]])).any(axis=1) \
        | (frame["box_width"] <= 0) | (frame["box_height"] <= 0)
    log["dropped_degenerate"] = int(bad_geometry.sum())
    frame = frame[~bad_geometry].copy()

    # 3. tiny boxes
    short_side = np.minimum(frame["box_width"], frame["box_height"])
    tiny = short_side < min_box_side
    log["dropped_tiny_box"] = int(tiny.sum())
    frame = frame[~tiny].copy()

    # 4. boxes that fall mostly outside the image
    width = frame["image_width"].to_numpy(dtype=float)
    height = frame["image_height"].to_numpy(dtype=float)
    x1 = np.clip(frame["xmin"].to_numpy(dtype=float), 0, width - 1)
    y1 = np.clip(frame["ymin"].to_numpy(dtype=float), 0, height - 1)
    x2 = np.clip(frame["xmax"].to_numpy(dtype=float), 0, width - 1)
    y2 = np.clip(frame["ymax"].to_numpy(dtype=float), 0, height - 1)
    original_area = frame["box_width"].to_numpy(dtype=float) * frame["box_height"].to_numpy(dtype=float)
    clamped_area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    ratio = np.divide(clamped_area, original_area, out=np.zeros_like(clamped_area), where=original_area > 0)
    off_image = ratio < min_clamped_area_ratio
    log["dropped_off_image"] = int(off_image.sum())
    frame = frame[~off_image].copy()
    frame["xmin"], frame["ymin"], frame["xmax"], frame["ymax"] = x1[~off_image], y1[~off_image], x2[~off_image], y2[~off_image]

    # 5. exact duplicate annotations (same image, same class, same box)
    before = len(frame)
    frame = frame.drop_duplicates(subset=["source_image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
    log["dropped_duplicate_annotation"] = int(before - len(frame))

    log["clean_boxes"] = int(len(frame))
    log["dropped_total"] = int(log["input_boxes"] - log["clean_boxes"])
    return frame.reset_index(drop=True), log


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------
def box_to_crop(box: Sequence[float], width: int, height: int,
                margin: float = C.CROP_MARGIN) -> Tuple[int, int, int, int]:
    """Expand a box by ``margin`` (fraction of its size) and clamp to the image."""
    xmin, ymin, xmax, ymax = box
    dx = (xmax - xmin) * margin
    dy = (ymax - ymin) * margin
    x1 = int(max(0, round(xmin - dx)))
    y1 = int(max(0, round(ymin - dy)))
    x2 = int(min(width, round(xmax + dx)))
    y2 = int(min(height, round(ymax + dy)))
    return x1, y1, x2, y2


def difference_hash(gray: np.ndarray) -> int:
    """64-bit difference hash of a grayscale patch, used for duplicate removal."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def make_crops(clean_boxes: pd.DataFrame, crops_dir: Path,
               size: int = C.IMG_SIZE, margin: float = C.CROP_MARGIN,
               drop_perceptual_duplicates: bool = C.DROP_PERCEPTUAL_DUPLICATES,
               verbose: bool = True) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Crop every cleaned box, resize it and save it to ``crops_dir``.

    Returns the metadata table (one row per saved patch) plus a cleaning log with
    unreadable-image and duplicate counters.  Images are decoded once and reused
    for all of their boxes.
    """
    crops_dir = Path(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)
    log: Dict[str, int] = {"input_boxes": int(len(clean_boxes)),
                           "corrupted_images": 0, "missing_images": 0,
                           "duplicate_patches": 0}
    rows: List[Dict] = []
    seen_hashes: Dict[int, str] = {}
    corrupted: List[str] = []

    for image_path, group in clean_boxes.groupby("image_path", sort=True):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            log["corrupted_images"] += len(group)
            corrupted.append(str(image_path))
            continue
        height, width = image.shape[:2]
        for index, (_, row) in enumerate(group.iterrows()):
            x1, y1, x2, y2 = box_to_crop((row.xmin, row.ymin, row.xmax, row.ymax), width, height, margin)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            patch = image[y1:y2, x1:x2]
            resized = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
            if drop_perceptual_duplicates:
                digest = difference_hash(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
                if digest in seen_hashes:
                    log["duplicate_patches"] += 1
                    continue
                seen_hashes[digest] = row.source_image_id
            class_name = row.class_name
            out_dir = crops_dir / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{row.source_image_id}_{index:02d}.jpg"
            out_path = out_dir / filename
            cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, C.JPEG_QUALITY])
            rows.append({
                "crop_path": str(out_path),
                "crop_relpath": str(out_path.relative_to(crops_dir)),
                "source_image_id": row.source_image_id,
                "country": row.country,
                "class_name": class_name,
                "xmin": int(row.xmin), "ymin": int(row.ymin),
                "xmax": int(row.xmax), "ymax": int(row.ymax),
                "crop_x1": x1, "crop_y1": y1, "crop_x2": x2, "crop_y2": y2,
                "image_width": int(width), "image_height": int(height),
                "width": size, "height": size,
            })
        if verbose and len(rows) and len(rows) % 2000 < len(group):
            print(f"[data]   {len(rows)} patches saved ...")

    meta = pd.DataFrame(rows)
    log["saved_patches"] = int(len(meta))
    if corrupted:
        log["corrupted_image_ids"] = corrupted[:50]
    return meta, log


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------
def save_json(payload: Dict, path: Path) -> None:
    """Write a JSON file, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def load_json(path: Path) -> Dict:
    """Read a JSON file written by :func:`save_json`."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_metadata(path: Path = C.METADATA_CSV) -> pd.DataFrame:
    """Load the patch metadata table produced by notebook 02."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebooks/02_crop_and_split.ipynb first")
    frame = pd.read_csv(path)
    # crop_path may point at a previous Colab session's local disk; rebuild it
    frame["crop_path"] = frame["crop_relpath"].apply(lambda rel: str(Path(C.CROPS_DIR) / rel))
    return frame


def class_distribution(meta: pd.DataFrame) -> pd.DataFrame:
    """Counts per class (and per country) with percentages."""
    counts = (meta.groupby("class_name").size().rename("count").to_frame())
    counts["percent"] = 100 * counts["count"] / counts["count"].sum()
    counts = counts.reindex([c for c in C.TARGET_CLASSES if c in counts.index])
    return counts


def dataset_summary(meta: pd.DataFrame) -> pd.DataFrame:
    """Per-country summary: images, patches and patches per image."""
    summary = (meta.groupby("country")
               .agg(patches=("crop_relpath", "size"),
                    images=("source_image_id", "nunique"))
               .assign(patches_per_image=lambda d: d["patches"] / d["images"]))
    return summary.round(2)
