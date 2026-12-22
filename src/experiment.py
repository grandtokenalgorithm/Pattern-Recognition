"""Cross-validated experiment runner with caching and an improvement log.

Every modelling decision in phase 2 is made on the **training split only**, using the
grouped folds created in notebook 02 (`StratifiedGroupKFold`, groups = `source_image_id`).
The test split is never touched here; notebook 16 evaluates it once per finalist and logs
each evaluation.

Two things make the experiments affordable on a Colab CPU:

* each configuration is cached (out-of-fold predictions + metrics), so an interrupted or
  re-run notebook does not repeat finished work;
* one row per configuration is appended to ``results/tables/improvement_log.csv`` with a
  timestamp, so the improvement story is auditable rather than reconstructed from memory.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import config as C

IMPROVEMENT_LOG = C.TABLES_DIR / "improvement_log.csv"
CACHE_DIR = C.ARTIFACTS_DIR / "experiments"


@dataclass
class CVResult:
    """Out-of-fold predictions and their metrics for one configuration."""

    name: str
    accuracy: float
    f1_macro: float
    f1_weighted: float
    fold_scores: List[Dict[str, float]] = field(default_factory=list)
    oof_prediction: Optional[np.ndarray] = None
    oof_proba: Optional[np.ndarray] = None
    classes: Optional[np.ndarray] = None
    fit_seconds: float = 0.0
    cached: bool = False

    def summary(self) -> pd.Series:
        """One-line summary for the improvement log."""
        return pd.Series({
            "config": self.name,
            "cv_accuracy": round(self.accuracy, 4),
            "cv_f1_macro": round(self.f1_macro, 4),
            "cv_f1_weighted": round(self.f1_weighted, 4),
            "fit_seconds": round(self.fit_seconds, 1),
        })


def _cache_key(name: str, X: np.ndarray, y: np.ndarray) -> str:
    digest = hashlib.md5()
    digest.update(name.encode())
    digest.update(str(X.shape).encode())
    digest.update(np.ascontiguousarray(X[:64], dtype=np.float32).tobytes())
    # y is an object array of class labels: hashing its raw bytes would hash pointers
    # (different in every process), so the values are hashed as text instead.
    digest.update("|".join(map(str, y)).encode())
    return digest.hexdigest()[:16]


def grouped_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray,
               build_estimator: Callable[[], object], name: str,
               use_cache: bool = True, predict_proba: bool = False,
               train_mask: Optional[np.ndarray] = None) -> CVResult:
    """Run grouped K-fold CV and return out-of-fold predictions plus metrics.

    Parameters
    ----------
    X, y : the training split only.
    folds : fold id per row (0..k-1), produced by ``src.split.make_group_split``.
    build_estimator : zero-argument factory returning a fresh, unfitted estimator.
    name : identifies the configuration in the cache and the improvement log.
    train_mask : optional boolean mask over the rows. When given, the model is *fitted*
        only on the masked rows but still *evaluated* on every row of each fold. That is
        what makes a "drop these patches" experiment comparable: the two models are scored
        on exactly the same validation patches, so the difference is the training set, not
        the evaluation set.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(name + ("" if train_mask is None else f"|mask{train_mask.sum()}"), X, y)
    cache_file = CACHE_DIR / f"{key}.npz"
    if use_cache and cache_file.exists():
        payload = np.load(cache_file, allow_pickle=True)
        proba = payload["oof_proba"] if "oof_proba" in payload.files else None
        return CVResult(name=name,
                        accuracy=float(payload["accuracy"]),
                        f1_macro=float(payload["f1_macro"]),
                        f1_weighted=float(payload["f1_weighted"]),
                        oof_prediction=payload["oof_prediction"],
                        oof_proba=proba if proba is not None and getattr(proba, "size", 0) else None,
                        classes=payload["classes"],
                        fold_scores=json.loads(str(payload["fold_scores"])),
                        fit_seconds=float(payload["fit_seconds"]),
                        cached=True)

    classes = np.unique(y)
    oof = np.empty(len(y), dtype=object)
    oof_proba = np.zeros((len(y), len(classes)), dtype=np.float32) if predict_proba else None
    fold_scores: List[Dict[str, float]] = []
    started = time.perf_counter()

    # Per-fold checkpoints: an expensive configuration (a 300-tree forest, a boosting run)
    # that outlives one command keeps the folds it already finished.
    fold_dir = CACHE_DIR / f"{key}_folds"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for fold in sorted(np.unique(folds)):
        fit_mask = folds != fold
        if train_mask is not None:
            fit_mask = fit_mask & train_mask
        valid_mask = folds == fold
        fold_file = fold_dir / f"fold_{int(fold)}.npz"
        if fold_file.exists():
            payload = np.load(fold_file, allow_pickle=True)
            oof[valid_mask] = payload["prediction"]
            if oof_proba is not None and "proba" in payload.files and payload["proba"].size:
                oof_proba[valid_mask] = payload["proba"]
            score = {"fold": int(fold), "accuracy": float(payload["accuracy"]),
                     "f1_macro": float(payload["f1_macro"])}
            fold_scores.append(score)
            print(f"  [{name}] fold {fold}: cached (accuracy {score['accuracy']:.4f})")
            continue

        estimator = build_estimator()
        estimator.fit(X[fit_mask], y[fit_mask])
        prediction = estimator.predict(X[valid_mask])
        proba = None
        if predict_proba and hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(X[valid_mask]).astype(np.float32)
            oof_proba[valid_mask] = proba
        oof[valid_mask] = prediction
        score = {"fold": int(fold),
                 "accuracy": float(accuracy_score(y[valid_mask], prediction)),
                 "f1_macro": float(f1_score(y[valid_mask], prediction, average="macro"))}
        fold_scores.append(score)
        np.savez_compressed(fold_file, prediction=prediction,
                            proba=proba if proba is not None else np.array([]),
                            accuracy=score["accuracy"], f1_macro=score["f1_macro"])
        print(f"  [{name}] fold {fold}: accuracy {score['accuracy']:.4f} "
              f"macro F1 {score['f1_macro']:.4f}")

    oof = oof.astype(str)
    elapsed = time.perf_counter() - started
    result = CVResult(name=name,
                      accuracy=float(accuracy_score(y, oof)),
                      f1_macro=float(f1_score(y, oof, average="macro")),
                      f1_weighted=float(f1_score(y, oof, average="weighted")),
                      fold_scores=fold_scores, oof_prediction=oof, oof_proba=oof_proba,
                      classes=classes, fit_seconds=elapsed)
    np.savez_compressed(cache_file, accuracy=result.accuracy, f1_macro=result.f1_macro,
                        f1_weighted=result.f1_weighted, oof_prediction=oof,
                        oof_proba=oof_proba if oof_proba is not None else np.array([]),
                        classes=classes, fold_scores=json.dumps(fold_scores),
                        fit_seconds=elapsed)
    return result


def log_improvement(step: str, result: CVResult, notes: str = "",
                    log_path: Path = IMPROVEMENT_LOG) -> pd.DataFrame:
    """Append one configuration to the improvement log and return the whole log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = result.summary().to_dict()
    row["step"] = step
    row["notes"] = notes
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    frame = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    if len(frame):
        # upsert: re-running a notebook must not duplicate the same configuration
        same = (frame["step"] == step) & (frame["config"] == row["config"])
        frame = frame[~same]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(log_path, index=False)
    return frame
