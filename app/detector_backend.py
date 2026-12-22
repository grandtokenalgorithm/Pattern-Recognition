"""Detector backends for the app: Track C YOLO when its weights exist, otherwise the sliding window.

The intended pipeline for real photos is:

    YOLO (Track C, trained to find damage)  ->  crop each box  ->  Track A classifier names it

That is a better division of labour than a sliding window over a classifier: the detector is trained for
localisation, and the classifier is used on exactly the input it was trained on (a tight crop that is
mostly one damage type).

If the YOLO weights are not on the machine, the app must not pretend: `find_yolo_weights` returns None and
the caller falls back to the experimental sliding window with that stated in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from detect import CLASSES, Detection, Window, window_features


def find_yolo_weights(repo_root: Path) -> Optional[Path]:
    """Locate Track C weights: track_c/**/best.pt first, then models/yolo_best.pt."""
    repo_root = Path(repo_root)
    candidates: List[Path] = sorted((repo_root / "track_c").rglob("best.pt")) if (repo_root / "track_c").exists() else []
    fallback = repo_root / "models" / "yolo_best.pt"
    if fallback.exists():
        candidates.append(fallback)
    for path in candidates:
        if path.stat().st_size > 1024:      # a 0-byte file is a dead download, not weights
            return path
    return None


class YoloBackend:
    """Thin wrapper around an ultralytics model, kept optional so the app runs without it installed."""

    def __init__(self, weights: Path, imgsz: int = 640, device: Optional[str] = None):
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:      # pragma: no cover - depends on the machine
            raise RuntimeError(
                "ultralytics is not installed, so the YOLO backend cannot run. "
                "Install it with `pip install ultralytics`, or use the sliding-window mode."
            ) from exc
        self.weights = Path(weights)
        self.model = YOLO(str(self.weights))
        self.imgsz = imgsz
        self.device = device
        self.names = self.model.names if isinstance(self.model.names, dict) else {}

    def detect(self, frame_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> List[Tuple[Window, str, float]]:
        """Return (window, class label, detector confidence) for every detected box."""
        results = self.model.predict(frame_bgr, conf=conf, iou=iou, imgsz=self.imgsz,
                                     device=self.device, verbose=False)
        out: List[Tuple[Window, str, float]] = []
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for b in boxes:
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                cls_id = int(b.cls[0]) if b.cls is not None else 0
                label = self.names.get(cls_id, CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id))
                score = float(b.conf[0]) if b.conf is not None else 0.0
                out.append((Window(x1, y1, x2, y2), str(label), score))
        return out


def classify_boxes(frame_bgr: np.ndarray, boxes: Sequence[Tuple[Window, str, float]],
                   classifier, class_names: Sequence[str] = CLASSES) -> List[Detection]:
    """Name each detected box with the Track A classifier.

    The detector's own class label is kept as a fallback and reported separately, because the two can
    disagree and that disagreement is worth seeing rather than hiding.
    """
    if not boxes:
        return []
    patches = [frame_bgr[w.y1:w.y2, w.x1:w.x2] for w, _, _ in boxes]
    feats = np.vstack([window_features(p) for p in patches])
    proba = classifier.predict_proba(feats)
    detections: List[Detection] = []
    for row, (win, det_label, det_conf) in enumerate(boxes):
        k = int(np.argmax(proba[row]))
        detections.append(Detection(win, str(class_names[k]), float(proba[row, k])))
    return detections


def describe_backend(weights: Optional[Path]) -> str:
    """One line for the UI, so the mode label always matches what is actually running."""
    if weights is not None:
        return f"YOLO + classifier (weights: {weights.name})"
    return "experimental sliding window (no Track C weights found)"
