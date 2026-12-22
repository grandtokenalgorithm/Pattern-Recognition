"""Helpers that the packaged Track A models were pickled with.

``models/svm.joblib`` and ``models/ensemble.joblib`` are pickles of pipelines that
reference the two classes below. Neither file can be loaded without this module:
unpickling fails with ``Can't get attribute 'MarginSoftmax'`` /
``'SoftVote'`` on ``src.ensemble``. They were originally defined inside the Colab
session that fitted the models and were never committed, which made both headline
artifacts unloadable anywhere else.

They are reconstructed here from two sources, because the pickled state alone does
not carry the arithmetic:

1. The fitted state inside the files. ``MarginSoftmax`` stores exactly
   ``estimator`` (the fitted ``SVC``) and ``classes_``; ``SoftVote`` stores
   ``members`` (a list of ``(name, pipeline)`` tuples, in the order hgb then svm),
   ``multipliers`` (the four per-class values) and ``classes_``.
2. The project report, section 3.1 ("The final model"):
     - ``SVC(kernel='rbf', C=10)`` on standardised features.
     - Soft vote with weights 0.7 (HGB) and 0.3 (SVM).
     - Per-class score multipliers [1.05, 1.20, 1.00, 1.00], tuned for macro-F1.
   Section 4.9 records temperature scaling at T = 1.0, "the model is already
   calibrated", which is why the softmax below has no temperature parameter.

The stored ``SVC`` has ``probability=False`` and empty Platt arrays (``_probA`` /
``_probB``), so it has no ``predict_proba`` of its own; the margin softmax over the
one-vs-rest decision values is what produces probabilities. That matches the class
name and the report.

What is faithful and what is not: the class decisions are pinned by the stored
state and the documented weights, so ``predict`` reproduces the original argmax.
The probability scale depends on the softmax temperature, which the state does not
store; the report's T = 1.0 is what is implemented here. Any temperature would
leave ``predict`` unchanged, because a softmax is monotone.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class MarginSoftmax(ClassifierMixin, BaseEstimator):
    """SVC decision values -> probabilities through a softmax over the margins.

    The fitted ``SVC`` was saved without Platt scaling, so this is the only
    calibrated output available for it. ``classes_`` follows the SVC's own class
    order, which is alphabetical: D00, D10, D20, D40.
    """

    #: Softmax temperature. The report records T = 1.0 for the final model.
    temperature: float = 1.0

    def __init__(self, estimator: Any = None, classes_: Optional[Sequence[str]] = None):
        self.estimator = estimator
        self.classes_ = np.asarray(classes_) if classes_ is not None else None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "MarginSoftmax":
        """Load-only wrapper: the wrapped SVC is already fitted. Present so sklearn's
        ``check_is_fitted`` treats this as an estimator inside a Pipeline."""
        if self.estimator is None:
            raise ValueError("MarginSoftmax needs a fitted estimator")
        return self

    def decision_values(self, X: np.ndarray) -> np.ndarray:
        """One-vs-rest margins, shape ``(n_samples, n_classes)``."""
        scores = np.asarray(self.estimator.decision_function(X), dtype=np.float64)
        if scores.ndim == 1:                      # binary case, kept for completeness
            scores = np.column_stack([-scores, scores])
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_values(X) / float(self.temperature)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.decision_values(X), axis=1)
        return np.asarray(self.classes_)[idx]


class SoftVote(ClassifierMixin, BaseEstimator):
    """Weighted soft vote of the fitted members, then the tuned class multipliers.

    ``members`` is the stored list of ``(name, estimator, weight)`` triples: the
    vote weights travel with the fitted file (0.7 for HistGradientBoosting, 0.3 for
    the standardised SVC), and the report records the same two numbers. The class
    attribute ``weights`` is only a fallback for a state that omits them.
    """

    #: Vote weights, in the order the members are stored.
    weights: Tuple[float, ...] = (0.7, 0.3)

    def __init__(self, members: Optional[List[Tuple[str, Any]]] = None,
                 multipliers: Optional[Sequence[float]] = None,
                 classes_: Optional[Sequence[str]] = None):
        self.members = members
        self.multipliers = np.asarray(multipliers, dtype=np.float64) if multipliers is not None else None
        self.classes_ = np.asarray(classes_) if classes_ is not None else None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SoftVote":
        """Load-only wrapper: the members are already fitted."""
        if not self.members:
            raise ValueError("SoftVote needs fitted members")
        return self

    def member_probabilities(self, X: np.ndarray) -> np.ndarray:
        """Weighted sum of the members' probabilities, shape ``(n_samples, n_classes)``."""
        total = None
        for index, member in enumerate(self.members):
            name, estimator = member[0], member[1]
            weight = float(member[2]) if len(member) > 2 else float(self.weights[index])
            proba = np.asarray(estimator.predict_proba(X), dtype=np.float64)
            total = weight * proba if total is None else total + weight * proba
        return total

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.member_probabilities(X)
        if self.multipliers is not None:
            scores = scores * self.multipliers
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes_)[np.argmax(self.predict_proba(X), axis=1)]

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        names = [member[0] for member in (self.members or [])]
        return f"SoftVote(members={names}, weights={self.weights})"
