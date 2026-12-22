"""Plot helpers: consistent style, saved figures, and the figures reused by
several notebooks (class distribution, preprocessing stages, sample patches)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .features import preprocess_image


def set_style() -> None:
    """Apply one consistent matplotlib style to every figure."""
    plt.rcParams.update({
        "figure.dpi": C.FIGURE_DPI,
        "savefig.dpi": C.FIGURE_DPI,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    })


def save_figure(fig: plt.Figure, name: str, figures_dir: Path = C.FIGURES_DIR) -> Path:
    """Save a figure as PNG under ``results/figures`` and return its path."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path)
    return path


def class_labels(order: Sequence[str] = C.TARGET_CLASSES) -> List[str]:
    """Display labels for the given class codes."""
    return [C.CLASS_DISPLAY_NAMES.get(code, code) for code in order]


def plot_class_distribution(counts: pd.DataFrame, title: str = "Class distribution",
                            ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Bar chart of patch counts per class."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    labels = class_labels(counts.index)
    bars = ax.bar(labels, counts["count"].to_numpy(), color=C.PALETTE[: len(counts)])
    ax.set_ylabel("number of patches")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=15)
    total = counts["count"].sum()
    for bar, value in zip(bars, counts["count"]):
        ax.annotate(f"{value}\n{100 * value / total:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, counts["count"].max() * 1.2)
    return ax


def plot_country_class_heatmap(meta: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Heat map of patch counts per country and class."""
    table = pd.crosstab(meta["country"], meta["class_name"])
    table = table.reindex(columns=[c for c in C.TARGET_CLASSES if c in table.columns], fill_value=0)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.4))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), class_labels(table.columns), rotation=15)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_title("Patches per country and class")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            ax.text(j, i, f"{value}", ha="center", va="center",
                    color="white" if value > table.to_numpy().max() * 0.6 else "black", fontsize=8)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.grid(False)
    return ax


def show_preprocessing_stages(meta: pd.DataFrame, n: int = 4,
                              random_state: int = C.RANDOM_STATE) -> plt.Figure:
    """Before/after grid: original crop -> resized -> denoised -> CLAHE."""
    sample = meta.sample(n=min(n, len(meta)), random_state=random_state)
    fig, axes = plt.subplots(len(sample), 4, figsize=(11, 2.6 * len(sample)))
    if len(sample) == 1:
        axes = np.atleast_2d(axes)
    stage_titles = ["original patch", "resized 128x128", "median denoised", "CLAHE enhanced"]
    for row, (_, record) in enumerate(sample.iterrows()):
        image = cv2.imread(record["crop_path"], cv2.IMREAD_COLOR)
        if image is None:
            continue
        stages = preprocess_image(image)
        panels = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                  cv2.cvtColor(stages["resized_bgr"], cv2.COLOR_BGR2RGB),
                  stages["denoised"], stages["enhanced"]]
        for col, (panel, title) in enumerate(zip(panels, stage_titles)):
            axes[row, col].imshow(panel, cmap=None if panel.ndim == 3 else "gray")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].grid(False)
            if row == 0:
                axes[row, col].set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(C.CLASS_SHORT_NAMES.get(record["class_name"], record["class_name"]),
                                fontsize=9)
    fig.suptitle("Preprocessing pipeline applied to every patch", fontweight="bold")
    fig.tight_layout()
    return fig


def show_sample_patches(meta: pd.DataFrame, per_class: int = 4,
                        random_state: int = C.RANDOM_STATE) -> plt.Figure:
    """Grid of random patches, one row per class."""
    classes = [c for c in C.TARGET_CLASSES if (meta["class_name"] == c).any()]
    fig, axes = plt.subplots(len(classes), per_class, figsize=(2.1 * per_class, 2.4 * len(classes)))
    if len(classes) == 1:
        axes = np.atleast_2d(axes)
    for row, class_name in enumerate(classes):
        subset = meta[meta["class_name"] == class_name]
        picks = subset.sample(n=min(per_class, len(subset)), random_state=random_state)
        for col in range(per_class):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if col >= len(picks):
                ax.axis("off")
                continue
            image = cv2.imread(picks.iloc[col]["crop_path"], cv2.IMREAD_COLOR)
            if image is None:
                ax.axis("off")
                continue
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if col == 0:
                ax.set_ylabel(C.CLASS_SHORT_NAMES.get(class_name, class_name), fontsize=9)
    fig.suptitle("Random patches per class", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pca_variance(explained_ratio: np.ndarray, cumulative: np.ndarray,
                      components: Sequence[int] = C.PCA_COMPONENTS) -> plt.Figure:
    """Explained variance of the PCA study."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(range(1, len(explained_ratio) + 1), explained_ratio * 100, color=C.PALETTE[0])
    axes[0].set_xlabel("principal component")
    axes[0].set_ylabel("explained variance (%)")
    axes[0].set_title("Scree plot (first components)")
    axes[1].plot(np.arange(1, len(cumulative) + 1), cumulative * 100, color=C.PALETTE[1], lw=2)
    for component in components:
        if component <= len(cumulative):
            axes[1].axvline(component, color="grey", ls=":", lw=1)
            axes[1].annotate(f"{component}\n{cumulative[component - 1] * 100:.0f}%",
                             (component, cumulative[component - 1] * 100), fontsize=7,
                             xytext=(3, -18), textcoords="offset points")
    axes[1].set_xlabel("number of components")
    axes[1].set_ylabel("cumulative explained variance (%)")
    axes[1].set_title("Cumulative explained variance")
    fig.tight_layout()
    return fig


def plot_k_selection(study: pd.DataFrame) -> plt.Figure:
    """Elbow curve, silhouette curve and label-agreement curves side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(study["k"], study["inertia_scratch"], "o-", color=C.PALETTE[0])
    axes[0].set_title("Elbow method (inertia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("within-cluster sum of squares")

    axes[1].plot(study["k"], study["silhouette"], "o-", color=C.PALETTE[1])
    best = study.loc[study["silhouette"].idxmax()]
    axes[1].axvline(best["k"], color="grey", ls="--", lw=1)
    axes[1].annotate(f"best k={int(best['k'])}", (best["k"], best["silhouette"]),
                     xytext=(5, 0), textcoords="offset points", fontsize=8)
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("mean silhouette")

    axes[2].plot(study["k"], study["ari_vs_true"], "o-", label="ARI vs true labels", color=C.PALETTE[2])
    axes[2].plot(study["k"], study["nmi_vs_true"], "s-", label="NMI vs true labels", color=C.PALETTE[3])
    axes[2].plot(study["k"], study["purity"], "^--", label="purity", color=C.PALETTE[4])
    axes[2].set_title("Cluster/label agreement")
    axes[2].set_xlabel("k")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_knn_curve(knn_table: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Validation accuracy against k for the from-scratch KNN."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(knn_table["k"], knn_table["accuracy_scratch"], "o-", color=C.PALETTE[0],
            label="from-scratch KNN")
    ax.plot(knn_table["k"], knn_table["accuracy_sklearn"], "x--", color=C.PALETTE[1],
            label="scikit-learn KNN")
    ax.set_xlabel("k")
    ax.set_ylabel("accuracy")
    ax.set_title("KNN: accuracy vs number of neighbours")
    ax.legend()
    return ax


def plot_history(history: List[float], ax: Optional[plt.Axes] = None) -> plt.Axes:
    """K-Means convergence curve (inertia per iteration)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(range(1, len(history) + 1), history, "o-", color=C.PALETTE[0])
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia")
    ax.set_title("K-Means convergence")
    return ax
