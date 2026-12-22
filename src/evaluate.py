"""Evaluation: metrics tables, confusion matrices, comparison charts.

Every table and figure in the project goes through these helpers so that the
numbers are computed in one place and saved with a consistent name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from . import config as C
from .viz import class_labels, save_figure


def metrics_row(model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                labels: Sequence[str] = C.TARGET_CLASSES,
                extra: Optional[Dict] = None) -> Dict:
    """One row of the final comparison table."""
    row = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0),
    }
    if extra:
        row.update(extra)
    return row


def comparison_table(rows: Iterable[Dict], sort_by: str = "f1_macro") -> pd.DataFrame:
    """Assemble and sort the model comparison table."""
    table = pd.DataFrame(list(rows))
    table = table.sort_values(sort_by, ascending=False).reset_index(drop=True)
    numeric = [c for c in table.columns if table[c].dtype.kind == "f" and c != "train_time_s"]
    table[numeric] = table[numeric].round(4)
    return table


def per_class_table(model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                    labels: Sequence[str] = C.TARGET_CLASSES) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support."""
    report = classification_report(y_true, y_pred, labels=list(labels),
                                   output_dict=True, zero_division=0)
    rows = []
    for label in labels:
        stats = report.get(label, {})
        rows.append({
            "model": model_name,
            "class": label,
            "class_name": C.CLASS_DISPLAY_NAMES.get(label, label),
            "precision": round(stats.get("precision", 0.0), 4),
            "recall": round(stats.get("recall", 0.0), 4),
            "f1": round(stats.get("f1-score", 0.0), 4),
            "support": int(stats.get("support", 0)),
        })
    return pd.DataFrame(rows)


def confusion(y_true: np.ndarray, y_pred: np.ndarray,
              labels: Sequence[str] = C.TARGET_CLASSES) -> np.ndarray:
    """Raw confusion matrix with a fixed label order."""
    return confusion_matrix(y_true, y_pred, labels=list(labels))


def plot_confusion_matrix(matrix: np.ndarray, labels: Sequence[str], title: str,
                          normalize: bool = False, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Annotated confusion matrix (counts or row-normalised)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.8))
    data = matrix.astype(float)
    if normalize:
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums > 0)
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max() if data.max() > 0 else 1)
    names = class_labels(labels)
    ax.set_xticks(range(len(labels)), names, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title + (" (row-normalised)" if normalize else " (counts)"))
    ax.grid(False)
    threshold = data.max() * 0.6 if data.max() > 0 else 1
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            text = f"{value:.2f}" if normalize else f"{int(matrix[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if value > threshold else "black")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_model_comparison(table: pd.DataFrame, metric: str = "f1_macro",
                          ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Bar chart of the main metric across models."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.2))
    ordered = table.sort_values(metric)
    colors = [C.PALETTE[i % len(C.PALETTE)] for i in range(len(ordered))]
    bars = ax.barh(ordered["model"], ordered[metric], color=colors)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(f"Model comparison ({metric.replace('_', ' ')})")
    ax.set_xlim(0, 1)
    for bar, value in zip(bars, ordered[metric]):
        ax.annotate(f"{value:.3f}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    return ax


def plot_per_class_f1(per_class: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Grouped bar chart of per-class F1 for every model."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.2))
    models = per_class["model"].unique()
    classes = [c for c in C.TARGET_CLASSES if c in set(per_class["class"])]
    width = 0.8 / max(len(models), 1)
    for index, model in enumerate(models):
        subset = per_class[per_class["model"] == model].set_index("class").reindex(classes)
        positions = np.arange(len(classes)) + index * width
        ax.bar(positions, subset["f1"].to_numpy(), width=width, label=model,
               color=C.PALETTE[index % len(C.PALETTE)])
    ax.set_xticks(np.arange(len(classes)) + width * (len(models) - 1) / 2, class_labels(classes),
                  rotation=15, fontsize=8)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1 by model")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    return ax


def save_table(table: pd.DataFrame, name: str, tables_dir: Path = C.TABLES_DIR,
               index: bool = False) -> Path:
    """Save a table as CSV under ``results/tables`` and return its path."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / f"{name}.csv"
    table.to_csv(path, index=index)
    return path


def show_table(table: pd.DataFrame, title: str = "") -> pd.DataFrame:
    """Display a table with a title in the notebook."""
    from IPython.display import display

    if title:
        print(title)
    display(table)
    return table
