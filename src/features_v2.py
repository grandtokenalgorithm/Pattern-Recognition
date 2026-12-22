"""Phase-2 feature set: richer texture, orientation and shape descriptors.

Motivation from notebook 13: the phase-1 vector confuses alligator with longitudinal
cracks and loses accuracy on small and elongated boxes.  Those failures are about
*structure* (how many cracks, at which orientation, how they branch) and about *scale*,
so this module adds descriptors aimed at exactly that:

* ``lbp_multi``  three radius/point configurations instead of two, to capture crack
  texture at several scales;
* ``gabor``      a filter bank over four frequencies and four orientations, which responds
  strongly to a linear crack at a specific angle;
* ``glcm_full``  Haralick statistics at three distances (contrast/homogeneity/energy/
  correlation), averaged over four angles;
* ``gradhist``   an 18-bin gradient-orientation histogram: a longitudinal crack and a
  transverse crack produce histograms peaked 90 degrees apart, which HOG only encodes
  implicitly through cell layout;
* ``lines``      Hough and connected-component statistics: how much of the patch is one
  long straight segment (longitudinal/transverse) versus many short branching ones
  (alligator);
* ``hu``         seven log Hu moments (shape of the thresholded damage mask);
* ``edge``       Canny density at three thresholds plus mean gradient magnitude;
* ``color``      HSV and brightness statistics;
* ``stats``      intensity statistics.

Preprocessing is configurable so the aspect-ratio question can be tested honestly:
``mode="squash"`` resizes the crop to a square (phase-1 behaviour, and what a square
detection window produces at inference), ``mode="letterbox"`` preserves the aspect ratio
and pads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor_kernel
from skimage.measure import shannon_entropy

from . import config as C

#: Feature groups, in the canonical order used by the layout.
GROUPS: List[str] = ["hog16", "lbp_multi", "gabor", "glcm_full", "gradhist",
                     "lines", "hu", "edge", "color", "stats"]

LBP_CONFIGS = [(8, 1), (16, 2), (24, 3)]
GABOR_FREQUENCIES = [0.1, 0.2, 0.3, 0.4]
GABOR_ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_DISTANCES_V2 = [1, 2, 4]

_GABOR_KERNELS = [(gabor_kernel(f, theta=t).real.astype(np.float32), f, t)
                  for f in GABOR_FREQUENCIES for t in GABOR_ANGLES]


def _hog_dims(size: int, cell: int) -> int:
    blocks = size // cell - 1
    return blocks * blocks * 4 * 9


#: Dimensions per group, computed rather than guessed so the layout cannot drift.
def group_dimensions(size: int = C.IMG_SIZE) -> Dict[str, int]:
    """Number of features produced by each group at a given patch size."""
    return {
        "hog16": _hog_dims(size, 16),
        "lbp_multi": sum(p + 2 for p, _ in LBP_CONFIGS),
        "gabor": len(_GABOR_KERNELS) * 2,
        "glcm_full": 4 * len(GLCM_DISTANCES_V2),
        "gradhist": 18,
        "lines": 6,
        "hu": 7,
        "edge": 4,
        "color": 8,
        "stats": 5,
    }


def layout(size: int = C.IMG_SIZE) -> Dict[str, Tuple[int, int]]:
    """``group -> (start, end)`` slice of the concatenated vector."""
    dims = group_dimensions(size)
    out, offset = {}, 0
    for name in GROUPS:
        out[name] = (offset, offset + dims[name])
        offset += dims[name]
    return out


def total_dimension(size: int = C.IMG_SIZE) -> int:
    """Length of the full phase-2 vector."""
    return sum(group_dimensions(size).values())


def layout_table(size: int = C.IMG_SIZE) -> pd.DataFrame:
    """Human-readable layout table for the notebook."""
    table = pd.DataFrame([{"group": g, "start": s, "end": e, "dimensions": e - s}
                          for g, (s, e) in layout(size).items()])
    return table


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess_v2(image_bgr: np.ndarray, size: int = C.IMG_SIZE,
                  mode: str = "squash") -> Dict[str, np.ndarray]:
    """Resize (squash or letterbox), denoise and contrast-enhance one patch.

    ``squash`` reproduces phase 1 and matches a square detection window at inference
    time.  ``letterbox`` keeps the crop's aspect ratio and pads the shorter side with
    edge-replicated pixels, which preserves the orientation of a long crack.
    """
    if mode == "squash":
        resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    elif mode == "letterbox":
        height, width = image_bgr.shape[:2]
        scale = size / max(height, width)
        new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
        shrunk = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pad_top = (size - new_h) // 2
        pad_left = (size - new_w) // 2
        resized = cv2.copyMakeBorder(shrunk, pad_top, size - new_h - pad_top,
                                     pad_left, size - new_w - pad_left,
                                     cv2.BORDER_REPLICATE)
    else:
        raise ValueError("mode must be 'squash' or 'letterbox'")

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, C.DENOISE_KERNEL)
    clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP_LIMIT, tileGridSize=C.CLAHE_TILE_GRID)
    return {"resized_bgr": resized, "gray": gray, "denoised": denoised, "enhanced": clahe.apply(denoised)}


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
def f_hog16(gray: np.ndarray) -> np.ndarray:
    """HOG with 16x16 cells (the phase-1 descriptor)."""
    return hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def f_lbp_multi(gray: np.ndarray) -> np.ndarray:
    """Uniform LBP histograms at three radius/point configurations."""
    parts = []
    for points, radius in LBP_CONFIGS:
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist, _ = np.histogram(codes, bins=points + 2, range=(0, points + 1))
        hist = hist.astype(np.float32)
        parts.append(hist / max(hist.sum(), 1e-8))
    return np.concatenate(parts)


def f_gabor(gray: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of the response to a 4x4 Gabor bank."""
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = np.empty(len(_GABOR_KERNELS) * 2, dtype=np.float32)
    for index, (kernel, _, _) in enumerate(_GABOR_KERNELS):
        response = cv2.filter2D(small, cv2.CV_32F, kernel)
        out[2 * index] = float(np.abs(response).mean())
        out[2 * index + 1] = float(response.std())
    return out


def f_glcm_full(gray: np.ndarray) -> np.ndarray:
    """Haralick statistics at three distances, averaged over four angles."""
    quantised = np.clip((gray.astype(np.float32) / 256.0 * C.GLCM_LEVELS).astype(np.uint8),
                        0, C.GLCM_LEVELS - 1)
    matrix = graycomatrix(quantised, distances=GLCM_DISTANCES_V2, angles=C.GLCM_ANGLES,
                          levels=C.GLCM_LEVELS, symmetric=True, normed=True)
    values = []
    for prop in C.GLCM_PROPS:
        values.append(graycoprops(matrix, prop).mean(axis=1))
    return np.concatenate(values).astype(np.float32)


def f_gradhist(gray: np.ndarray) -> np.ndarray:
    """Magnitude-weighted gradient orientation histogram (18 bins over 180 degrees)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    hist, _ = np.histogram(angle, bins=18, range=(0, 180), weights=magnitude)
    hist = hist.astype(np.float32)
    return hist / max(hist.sum(), 1e-8)


def f_lines(gray: np.ndarray) -> np.ndarray:
    """Straightness and connected-component statistics of the thresholded damage mask."""
    edges = cv2.Canny(gray, 60, 160)
    diagonal = float(np.hypot(*gray.shape))
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25,
                               minLineLength=int(0.20 * diagonal), maxLineGap=4)
    if segments is None or len(segments) == 0:
        count, total_length, longest = 0.0, 0.0, 0.0
    else:
        # OpenCV returns (N, 1, 4) in 4.x and (N, 4) in 5.x; normalise both.
        segments = np.asarray(segments).reshape(-1, 4)
        lengths = np.hypot(segments[:, 2] - segments[:, 0],
                           segments[:, 3] - segments[:, 1]) / diagonal
        count = float(len(lengths))
        total_length = float(lengths.sum())
        longest = float(lengths.max())

    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        largest = float(areas.max() / mask.size)
        elongation = float(max(stats[1:, cv2.CC_STAT_WIDTH].max(), 1) /
                           max(stats[1:, cv2.CC_STAT_HEIGHT].max(), 1))
        n_components = float(min(n_labels - 1, 200))
    else:
        largest, elongation, n_components = 0.0, 1.0, 0.0
    return np.array([count, total_length, longest, largest, np.log1p(elongation), n_components],
                    dtype=np.float32)


def f_hu(gray: np.ndarray) -> np.ndarray:
    """Seven log-scaled Hu moments of the thresholded damage mask."""
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    moments = cv2.HuMoments(cv2.moments(mask)).flatten()
    return -np.sign(moments) * np.log10(np.abs(moments) + 1e-30)


def f_edge(gray: np.ndarray) -> np.ndarray:
    """Edge density at three Canny thresholds plus mean gradient magnitude."""
    densities = [float((cv2.Canny(gray, low, high) > 0).mean())
                 for low, high in [(30, 90), (60, 160), (120, 240)]]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.array(densities + [float(np.hypot(gx, gy).mean())], dtype=np.float32)


def f_color(image_bgr: np.ndarray) -> np.ndarray:
    """HSV and brightness statistics."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    values = []
    for channel in range(3):
        values.extend([float(hsv[:, :, channel].mean()), float(hsv[:, :, channel].std())])
    values.extend([float(np.percentile(gray, 10)), float(np.percentile(gray, 90))])
    return np.array(values, dtype=np.float32)


def f_stats(gray: np.ndarray) -> np.ndarray:
    """Intensity statistics of the enhanced patch."""
    values = gray.astype(np.float32).ravel()
    return np.array([float(values.mean()), float(values.std()), float(skew(values)),
                     float(kurtosis(values)), float(shannon_entropy(gray))], dtype=np.float32)


_GROUP_FUNCTIONS = {
    "hog16": lambda stage: f_hog16(stage["enhanced"]),
    "lbp_multi": lambda stage: f_lbp_multi(stage["enhanced"]),
    "gabor": lambda stage: f_gabor(stage["enhanced"]),
    "glcm_full": lambda stage: f_glcm_full(stage["enhanced"]),
    "gradhist": lambda stage: f_gradhist(stage["enhanced"]),
    "lines": lambda stage: f_lines(stage["enhanced"]),
    "hu": lambda stage: f_hu(stage["enhanced"]),
    "edge": lambda stage: f_edge(stage["enhanced"]),
    "color": lambda stage: f_color(stage["resized_bgr"]),
    "stats": lambda stage: f_stats(stage["enhanced"]),
}


def extract_features_v2(image_bgr: np.ndarray, groups: Optional[Sequence[str]] = None,
                        size: int = C.IMG_SIZE, mode: str = "squash") -> np.ndarray:
    """Extract the phase-2 vector from one BGR patch."""
    groups = list(GROUPS if groups is None else groups)
    stage = preprocess_v2(image_bgr, size=size, mode=mode)
    parts = [_GROUP_FUNCTIONS[group](stage) for group in groups]
    vector = np.concatenate(parts).astype(np.float32)
    vector[~np.isfinite(vector)] = 0.0
    return vector


def extract_from_path_v2(path: str | Path, groups: Optional[Sequence[str]] = None,
                         size: int = C.IMG_SIZE, mode: str = "squash") -> Optional[np.ndarray]:
    """Read one patch and extract its phase-2 features (``None`` if unreadable)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return extract_features_v2(image, groups=groups, size=size, mode=mode)


def select_groups(X: np.ndarray, groups: Sequence[str], size: int = C.IMG_SIZE) -> np.ndarray:
    """Columns of ``X`` belonging to ``groups``."""
    columns: List[int] = []
    for group in groups:
        start, end = layout(size)[group]
        columns.extend(range(start, end))
    return X[:, columns]
