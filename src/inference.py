"""Inference: one road image in, predicted damage class out.

The predictor uses :func:`src.features.extract_features`, the exact same
function that produced the training matrix, so train and inference preprocessing
cannot diverge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from .features import extract_features
from .viz import class_labels


class RoadDamagePredictor:
    """Load a saved model + scaler and classify road patches.

    Parameters
    ----------
    model_path : path to a joblib file holding the fitted estimator.
    scaler_path : path to the joblib file holding the ``StandardScaler`` fitted
        on the training split (``None`` when the estimator is a Pipeline).
    classes : class codes in the order the model was trained on.
    """

    def __init__(self, model_path: Path, scaler_path: Optional[Path] = None,
                 classes: Sequence[str] = C.TARGET_CLASSES):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path) if scaler_path is not None else None
        self.classes: List[str] = list(classes)

    def _prepare(self, features: np.ndarray) -> np.ndarray:
        matrix = features.reshape(1, -1)
        if self.scaler is not None:
            matrix = self.scaler.transform(matrix)
        return matrix

    def predict(self, image_path: str | Path) -> Dict:
        """Classify one image and return the label, scores and features."""
        image_path = Path(image_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"could not read image: {image_path}")
        features = extract_features(image)
        matrix = self._prepare(features)

        predicted = self.model.predict(matrix)[0]
        scores: Dict[str, float] = {}
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(matrix)[0]
            scores = {cls: float(p) for cls, p in zip(self.model.classes_, probabilities)}
        elif hasattr(self.model, "decision_function"):
            margins = np.atleast_2d(self.model.decision_function(matrix))[0]
            exp = np.exp(margins - margins.max())
            scores = {cls: float(p) for cls, p in zip(self.model.classes_, exp / exp.sum())}
        return {
            "image_path": str(image_path),
            "predicted_class": predicted,
            "predicted_name": C.CLASS_DISPLAY_NAMES.get(predicted, predicted),
            "scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])),
            "image": image,
            "features": features,
        }

    def explain(self, result: Dict, figure_path: Optional[Path] = None) -> plt.Figure:
        """Figure with the input image and the class scores next to it."""
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2),
                                    gridspec_kw={"width_ratios": [1, 1.15]})
        axes[0].imshow(cv2.cvtColor(result["image"], cv2.COLOR_BGR2RGB))
        axes[0].set_title("input road image")
        axes[0].set_xticks([])
        axes[0].set_yticks([])
        axes[0].grid(False)

        scores = result["scores"]
        if scores:
            names = [C.CLASS_DISPLAY_NAMES.get(c, c) for c in scores]
            values = list(scores.values())
            colors = [C.PALETTE[0] if c == result["predicted_class"] else "#B8B8B8" for c in scores]
            axes[1].barh(names[::-1], values[::-1], color=colors[::-1])
            axes[1].set_xlim(0, 1)
            axes[1].set_xlabel("score")
            axes[1].set_title(f"predicted: {result['predicted_name']}")
            for position, value in enumerate(values[::-1]):
                axes[1].annotate(f"{value:.2f}", (value, position), xytext=(3, 0),
                                 textcoords="offset points", va="center", fontsize=8)
        else:
            axes[1].axis("off")
            axes[1].text(0.05, 0.5, f"predicted: {result['predicted_name']}", fontsize=12)
        figure.tight_layout()
        if figure_path is not None:
            figure.savefig(figure_path)
        return figure


def save_predictor(model, scaler, model_path: Path, scaler_path: Optional[Path] = None) -> Path:
    """Persist a fitted model (and optional scaler) with joblib."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    if scaler is not None and scaler_path is not None:
        joblib.dump(scaler, Path(scaler_path))
    return model_path
