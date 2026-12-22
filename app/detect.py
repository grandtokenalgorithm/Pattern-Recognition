"""Detection pipeline for the web app: sliding window, no-damage gate, classifier, NMS.

This module is deliberately free of Streamlit so it can be unit-tested and reused (the same
functions are exercised by the smoke test in ``app/README.md``).

Two stages, in the order the app runs them:

1. **Gate** (``models/gate.joblib``): a binary NoDamage-vs-Damage classifier on the same features.
   It is a *separate task* from the four-class problem: its job is to throw away windows that
   contain no damage at all, which is most of a photo. Its threshold is exposed to the user because
   the gate's weak side is background recall (~19% of clean windows get through at 0.5).
2. **Classifier** (``models/<name>.joblib``): the four-class Track A model (or any other model in
   the manifest), applied to the windows that survive the gate.

Overlapping boxes are merged with per-class NMS. Every box carries its class and its probability,
because the model has never been validated outside RDD2022 and the app must not imply otherwise.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CLASSES = ["D00", "D10", "D20", "D40"]

CLASS_LONG = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}

COLORS = {  # BGR, one colour per class so a video is readable at a glance
    "D00": (60, 76, 231),
    "D10": (219, 152, 52),
    "D20": (46, 204, 113),
    "D40": (60, 60, 240),
}


# --------------------------------------------------------------------------- features
def window_features(patch_bgr: np.ndarray) -> np.ndarray:
    """The exact feature vector the classifiers were trained on.

    Training used margin-0 crops (the box itself) resized to 128 px and to 64 px, the v2
    descriptor stack on each, concatenated. The app must reproduce that exactly, so it imports the
    same extractor rather than re-implementing it.
    """
    from src.features_v2 import extract_features_v2

    v128 = extract_features_v2(patch_bgr, size=128, mode="squash")
    v64 = extract_features_v2(patch_bgr, size=64, mode="squash")
    if v128 is None or v64 is None:
        raise ValueError("feature extraction failed on a window")
    return np.concatenate([v128, v64]).astype(np.float32)


# --------------------------------------------------------------------------- windows
@dataclass
class Window:
    x1: int
    y1: int
    x2: int
    y2: int


def sliding_windows(width: int, height: int, sizes: Sequence[int] = (192, 288, 384),
                    stride_ratio: float = 0.5, max_windows: int = 400) -> List[Window]:
    """Multi-scale sliding windows over the frame, largest first.

    ``max_windows`` caps the work per frame: the app shows the cap and the real per-frame time so
    the user can trade coverage for speed instead of guessing.
    """
    windows: List[Window] = []
    for size in sorted(sizes, reverse=True):
        if size > max(width, height):
            continue
        step = max(int(size * stride_ratio), 16)
        xs = list(range(0, max(width - size, 0) + 1, step))
        ys = list(range(0, max(height - size, 0) + 1, step))
        if xs[-1] + size < width:
            xs.append(max(width - size, 0))
        if ys[-1] + size < height:
            ys.append(max(height - size, 0))
        for y in ys:
            for x in xs:
                windows.append(Window(x, y, min(x + size, width), min(y + size, height)))
                if len(windows) >= max_windows:
                    return windows
    return windows


# --------------------------------------------------------------------------- NMS
def iou(a: Window, b: Window) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    return inter / float(area_a + area_b - inter)


@dataclass
class Detection:
    window: Window
    label: str
    confidence: float


def nms(detections: List[Detection], iou_threshold: float = 0.35) -> List[Detection]:
    """Per-class greedy NMS, highest confidence first."""
    kept: List[Detection] = []
    for label in sorted({d.label for d in detections}):
        group = sorted([d for d in detections if d.label == label], key=lambda d: -d.confidence)
        while group:
            best = group.pop(0)
            kept.append(best)
            group = [d for d in group if iou(best.window, d.window) <= iou_threshold]
    return sorted(kept, key=lambda d: -d.confidence)


# --------------------------------------------------------------------------- pipeline
def load_manifest(repo_root: Path) -> Dict:
    path = Path(repo_root) / "models" / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {"models": []}


def model_path(repo_root: Path, entry: Dict) -> Path:
    return Path(repo_root) / entry["file"]


def detect_frame(frame_bgr: np.ndarray, classifier, gate, class_names: Sequence[str] = CLASSES,
                 gate_threshold: float = 0.5, sizes: Sequence[int] = (192, 288, 384),
                 stride_ratio: float = 0.5, max_windows: int = 400,
                 conf_threshold: float = 0.0, nms_iou: float = 0.35,
                 max_boxes: int = 0, min_support: int = 1) -> Tuple[List[Detection], Dict]:
    """Run gate → classifier → NMS on one frame and return the boxes plus timing/coverage stats."""
    h, w = frame_bgr.shape[:2]
    windows = sliding_windows(w, h, sizes=sizes, stride_ratio=stride_ratio, max_windows=max_windows)

    t0 = time.perf_counter()
    patches = [frame_bgr[win.y1:win.y2, win.x1:win.x2] for win in windows]
    feats = np.vstack([window_features(p) for p in patches]) if patches else np.zeros((0, 2380), np.float32)
    t_feat = time.perf_counter() - t0

    t1 = time.perf_counter()
    if gate is not None and len(feats):
        gate_p = gate.predict_proba(feats)[:, 1]
        survivors = gate_p >= gate_threshold
    else:
        gate_p = np.ones(len(feats))
        survivors = np.ones(len(feats), dtype=bool)
    t_gate = time.perf_counter() - t1

    t2 = time.perf_counter()
    detections: List[Detection] = []
    if survivors.any():
        proba = classifier.predict_proba(feats[survivors])
        idx = np.flatnonzero(survivors)
        for row, wi in enumerate(idx):
            k = int(np.argmax(proba[row]))
            conf = float(proba[row, k])
            if conf >= conf_threshold:
                detections.append(Detection(windows[wi], str(class_names[k]), conf))
    t_cls = time.perf_counter() - t2

    merged = nms(detections, iou_threshold=nms_iou)
    if min_support and min_support > 1:
        # A box must be backed by at least `min_support` overlapping windows of the same class.
        # Measured on validation: support >= 2 roughly halves the fully-false boxes (1.87 -> 1.07 per
        # image at gate 0.75) but keeps only 10 of 27 strict hits, so it is offered, not defaulted.
        merged = [d for d in merged
                  if sum(1 for o in merged if o.label == d.label and iou(d.window, o.window) >= 0.1)
                  >= min_support]
    if max_boxes:
        # A sliding window over plain asphalt produces a mosaic of overlapping "damage" tiles.
        # Keeping the strongest few is honest as long as the cap is visible in the UI, and it makes
        # the picture readable; it is applied AFTER NMS and never hides the total found.
        merged = sorted(merged, key=lambda d: -d.confidence)[:max_boxes]
    stats = {"windows": len(windows), "survived_gate": int(survivors.sum()),
             "boxes_before_nms": len(detections), "boxes_after_nms": len(merged),
             "feature_ms": t_feat * 1000, "gate_ms": t_gate * 1000, "classifier_ms": t_cls * 1000,
             "total_ms": (t_feat + t_gate + t_cls) * 1000}
    return merged, stats


def draw(frame_bgr: np.ndarray, detections: List[Detection], show_confidence: bool = True) -> np.ndarray:
    """Draw boxes with the class and the probability.

    Labels get a filled background and are staggered downwards when several boxes share a top edge:
    stacked windows produce stacked labels, and unreadable text is worse than none.
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.4, min(0.7, w / 1200))
    thick = max(1, int(round(w / 600)))
    ordered = sorted(detections, key=lambda d: -((d.window.x2 - d.window.x1) * (d.window.y2 - d.window.y1)))
    used_rows: List[int] = []
    for det in ordered:
        win = det.window
        color = COLORS.get(det.label, (200, 200, 200))
        cv2.rectangle(out, (win.x1, win.y1), (win.x2, win.y2), color, thick)
        text = f"{det.label} {det.confidence:.2f}" if show_confidence else det.label
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = win.y1 + th + 4
        while any(abs(ty - r) < th + 4 for r in used_rows) and ty + th + 4 < win.y2:
            ty += th + 6
        used_rows.append(ty)
        x0, y0 = win.x1 + 1, ty - th - 3
        cv2.rectangle(out, (x0, y0), (x0 + tw + 6, ty + base - 2), color, -1)
        cv2.putText(out, text, (x0 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return out


def summarise(detections: List[Detection]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for det in detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    return counts
