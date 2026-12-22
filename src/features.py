"""Handcrafted feature extraction.

One function, :func:`extract_features`, is used for training *and* for the
inference demo, which guarantees the two paths can never drift apart.

Feature vector layout (1839 dimensions)
---------------------------------------
======  ==========  ==========================================================
block   slice       contents
======  ==========  ==========================================================
hog     [0:1764]    HOG on the CLAHE-enhanced gray patch, 9 orientations,
                    16x16 cells, 2x2 blocks, L2-Hys -> 7x7x2x2x9 = 1764
lbp     [1764:1792] uniform LBP histograms for (P,R) = (8,1) and (16,2)
glcm    [1792:1800] GLCM contrast/homogeneity/energy/correlation, distances
                    {1,3}, mean over four angles -> 4 props x 2 distances
hsv     [1800:1832] marginal H/S/V histograms, 16+8+8 bins, L1-normalised
edge    [1832:1834] Canny edge density, mean Sobel gradient magnitude
stats   [1834:1839] mean, std, skewness, kurtosis, entropy of the gray patch
======  ==========  ==========================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import shannon_entropy

from . import config as C

FEATURE_BLOCKS: List[str] = ["hog", "lbp", "glcm", "hsv", "edge", "stats"]

BLOCK_DIMENSIONS: Dict[str, int] = {
    "hog": 1764,
    "lbp": sum(p + 2 for p, _ in C.LBP_RADII),        # uniform LBP -> P+2 bins
    "glcm": len(C.GLCM_PROPS) * len(C.GLCM_DISTANCES),
    "hsv": int(sum(C.HSV_BINS)),      # marginal H/S/V histograms
    "edge": 2,
    "stats": 5,
}

FEATURE_LAYOUT: Dict[str, Tuple[int, int]] = {}
_offset = 0
for _name in FEATURE_BLOCKS:
    FEATURE_LAYOUT[_name] = (_offset, _offset + BLOCK_DIMENSIONS[_name])
    _offset += BLOCK_DIMENSIONS[_name]
FEATURE_DIM = _offset

#: Feature sets compared in the ablation study.
FEATURE_SETS: Dict[str, List[str]] = {
    "hog_only": ["hog"],
    "lbp_only": ["lbp"],
    "texture_lbp_glcm": ["lbp", "glcm"],
    "color_hsv": ["hsv"],
    "hog_plus_texture": ["hog", "lbp", "glcm"],
    "all": list(FEATURE_BLOCKS),
}


def feature_layout_table() -> pd.DataFrame:
    """Human-readable description of the vector layout."""
    rows = []
    for name in FEATURE_BLOCKS:
        start, end = FEATURE_LAYOUT[name]
        rows.append({"block": name, "start": start, "end": end, "dimensions": end - start})
    rows.append({"block": "TOTAL", "start": 0, "end": FEATURE_DIM, "dimensions": FEATURE_DIM})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(image_bgr: np.ndarray, size: int = C.IMG_SIZE) -> Dict[str, np.ndarray]:
    """Resize, denoise, and contrast-enhance one patch.

    Returns a dict with the intermediate stages so notebook 03 can show a
    before/after figure of exactly what the pipeline does.
    """
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, C.DENOISE_KERNEL)
    clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP_LIMIT, tileGridSize=C.CLAHE_TILE_GRID)
    enhanced = clahe.apply(denoised)
    return {"resized_bgr": resized, "gray": gray, "denoised": denoised, "enhanced": enhanced}


# ---------------------------------------------------------------------------
# Individual feature blocks
# ---------------------------------------------------------------------------
def hog_features(gray: np.ndarray) -> np.ndarray:
    """Histogram of oriented gradients."""
    return hog(gray, **C.HOG_PARAMS).astype(np.float32)


def lbp_features(gray: np.ndarray) -> np.ndarray:
    """Concatenated uniform LBP histograms for each (P, R) pair."""
    parts = []
    for points, radius in C.LBP_RADII:
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist, _ = np.histogram(codes, bins=points + 2, range=(0, points + 1))
        hist = hist.astype(np.float32)
        hist /= max(hist.sum(), 1e-8)
        parts.append(hist)
    return np.concatenate(parts)


def glcm_features(gray: np.ndarray) -> np.ndarray:
    """GLCM texture statistics, averaged over four orientations."""
    quantised = (gray.astype(np.float32) / 256.0 * C.GLCM_LEVELS).astype(np.uint8)
    quantised = np.clip(quantised, 0, C.GLCM_LEVELS - 1)
    matrix = graycomatrix(quantised, distances=C.GLCM_DISTANCES, angles=C.GLCM_ANGLES,
                          levels=C.GLCM_LEVELS, symmetric=True, normed=True)
    values = []
    for prop in C.GLCM_PROPS:
        stats = graycoprops(matrix, prop)          # shape (n_distances, n_angles)
        values.append(stats.mean(axis=1))          # rotation-invariant: mean over angles
    return np.concatenate(values).astype(np.float32)


def hsv_features(image_bgr: np.ndarray) -> np.ndarray:
    """Marginal H, S and V histograms (16 + 8 + 8 bins), each L1-normalised.

    Marginal histograms are used instead of a joint 16x8x8 one because the joint
    version would add 1024 mostly-empty dimensions, which hurts the distance-based
    models far more than it helps.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    ranges = [(0, 180), (0, 256), (0, 256)]
    parts = []
    for channel, bins in enumerate(C.HSV_BINS):
        hist = cv2.calcHist([hsv], [channel], None, [bins], list(ranges[channel])).flatten().astype(np.float32)
        hist /= max(hist.sum(), 1e-8)
        parts.append(hist)
    return np.concatenate(parts)


def edge_features(gray: np.ndarray) -> np.ndarray:
    """Canny edge density and mean Sobel gradient magnitude."""
    edges = cv2.Canny(gray, 100, 200)
    density = float((edges > 0).mean())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = float(np.mean(np.hypot(gx, gy)))
    return np.array([density, magnitude], dtype=np.float32)


def stat_features(gray: np.ndarray) -> np.ndarray:
    """Basic intensity statistics of the enhanced gray patch."""
    values = gray.astype(np.float32).ravel()
    return np.array([
        float(values.mean()),
        float(values.std()),
        float(skew(values)),
        float(kurtosis(values)),
        float(shannon_entropy(gray)),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Combined extraction (training and inference share this function)
# ---------------------------------------------------------------------------
def extract_features(image_bgr: np.ndarray, blocks: Optional[Sequence[str]] = None,
                     size: int = C.IMG_SIZE) -> np.ndarray:
    """Extract the full feature vector from one BGR image.

    ``blocks`` selects a subset of the layout (used by the ablation study);
    ``None`` means all blocks in the canonical order.
    """
    blocks = list(FEATURE_BLOCKS if blocks is None else blocks)
    unknown = set(blocks) - set(FEATURE_BLOCKS)
    if unknown:
        raise ValueError(f"unknown feature blocks: {sorted(unknown)}")

    stage = preprocess_image(image_bgr, size=size)
    gray = stage["enhanced"]
    parts: List[np.ndarray] = []
    for name in blocks:
        if name == "hog":
            parts.append(hog_features(gray))
        elif name == "lbp":
            parts.append(lbp_features(gray))
        elif name == "glcm":
            parts.append(glcm_features(gray))
        elif name == "hsv":
            parts.append(hsv_features(stage["resized_bgr"]))
        elif name == "edge":
            parts.append(edge_features(gray))
        elif name == "stats":
            parts.append(stat_features(gray))
    vector = np.concatenate(parts).astype(np.float32)
    vector[~np.isfinite(vector)] = 0.0
    return vector


def extract_features_from_path(path: str | Path, blocks: Optional[Sequence[str]] = None,
                               size: int = C.IMG_SIZE) -> Optional[np.ndarray]:
    """Read one image from disk and extract its features (``None`` if unreadable)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return extract_features(image, blocks=blocks, size=size)


def extract_feature_matrix(paths: Sequence[str | Path],
                           blocks: Optional[Sequence[str]] = None,
                           n_jobs: int = -1,
                           verbose: bool = True) -> Tuple[np.ndarray, List[int]]:
    """Extract features for many patches.

    Returns ``(X, failed_indices)``; unreadable patches are reported instead of
    silently producing zeros, so the caller can drop them together with their
    labels.
    """
    from joblib import Parallel, delayed

    def _one(path):
        return extract_features_from_path(path, blocks=blocks)

    results = Parallel(n_jobs=n_jobs, batch_size=64, verbose=10 if verbose else 0)(
        delayed(_one)(path) for path in paths
    )
    failed = [i for i, vector in enumerate(results) if vector is None]
    dimension = sum(BLOCK_DIMENSIONS[b] for b in (blocks or FEATURE_BLOCKS))
    matrix = np.zeros((len(results), dimension), dtype=np.float32)
    for i, vector in enumerate(results):
        if vector is not None:
            matrix[i] = vector
    return matrix, failed


def extract_feature_matrix_cached(paths: Sequence[str | Path], split_name: str,
                                  cache_dir: Path, blocks: Optional[Sequence[str]] = None,
                                  chunk_size: int = 2500, n_jobs: int = -1) -> Tuple[np.ndarray, List[int]]:
    """Chunked, resumable version of :func:`extract_feature_matrix`.

    Each chunk of ``chunk_size`` patches is written to ``cache_dir`` as soon as it
    is finished, so a session that dies half-way through extraction does not lose
    the work: the next run skips the chunks that already exist.  On a normal Colab
    run this behaves exactly like the plain extractor, just with a checkpoint.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dimension = sum(BLOCK_DIMENSIONS[b] for b in (blocks or FEATURE_BLOCKS))
    matrices: List[np.ndarray] = []
    failed: List[int] = []
    for start in range(0, len(paths), chunk_size):
        chunk_path = cache_dir / f"{split_name}_{start:06d}.npy"
        stop = min(start + chunk_size, len(paths))
        if chunk_path.exists():
            chunk = np.load(chunk_path)
        else:
            chunk, chunk_failed = extract_feature_matrix(paths[start:stop], blocks=blocks,
                                                         n_jobs=n_jobs, verbose=False)
            np.save(chunk_path, chunk)
            np.save(cache_dir / f"{split_name}_{start:06d}_failed.npy", np.array(chunk_failed, dtype=int))
            print(f"  [{split_name}] extracted patches {start}-{stop - 1}")
        else_failed = cache_dir / f"{split_name}_{start:06d}_failed.npy"
        if else_failed.exists():
            failed.extend((start + np.load(else_failed)).tolist())
        matrices.append(chunk)
    matrix = np.vstack(matrices) if matrices else np.zeros((0, dimension), dtype=np.float32)
    return matrix, failed


def select_blocks(X: np.ndarray, blocks: Sequence[str]) -> np.ndarray:
    """Return the columns of ``X`` that belong to ``blocks``."""
    if blocks == list(FEATURE_BLOCKS):
        return X
    columns: List[int] = []
    for name in blocks:
        start, end = FEATURE_LAYOUT[name]
        columns.extend(range(start, end))
    return X[:, columns]


def block_slice(name: str) -> slice:
    """Slice object for one feature block."""
    start, end = FEATURE_LAYOUT[name]
    return slice(start, end)
