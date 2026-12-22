"""Leakage-free splitting at the level of the ORIGINAL image.

RDD2022 contains several damage boxes per road scene.  If the split were made on
patches, crops of the same scene would land in both train and test and the
reported accuracy would be inflated: the model would recognise the photo, not
the damage.  Every split here is therefore grouped by ``source_image_id``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from . import config as C


def image_level_label(meta: pd.DataFrame) -> pd.Series:
    """Dominant damage class of each source image (used for stratification)."""
    dominant = (meta.groupby(["source_image_id", "class_name"]).size()
                .reset_index(name="n")
                .sort_values(["source_image_id", "n", "class_name"], ascending=[True, False, True])
                .drop_duplicates("source_image_id")
                .set_index("source_image_id")["class_name"])
    return dominant


def make_group_split(meta: pd.DataFrame,
                     test_size: float = C.TEST_SIZE,
                     val_size: float = C.VAL_SIZE,
                     n_folds: int = C.CV_FOLDS,
                     random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Assign each patch to ``train`` / ``val`` / ``test`` plus a CV fold id.

    * test is a grouped, stratified hold-out (never touched before notebook 09);
    * val is carved out of the remainder, also grouped;
    * the train part is split into ``n_folds`` stratified group folds, so the
      notebooks can report cross-validated numbers without ever seeing test.
    """
    dominant = image_level_label(meta)
    groups = meta["source_image_id"].to_numpy()
    strata = meta["source_image_id"].map(dominant).to_numpy()

    split = np.empty(len(meta), dtype=object)

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(outer.split(meta, groups=groups, y=strata))
    split[train_val_idx] = "train"
    split[test_idx] = "test"

    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size),
                              random_state=random_state + 1)
    rel_train, rel_val = next(inner.split(meta.iloc[train_val_idx],
                                          groups=groups[train_val_idx],
                                          y=strata[train_val_idx]))
    val_idx = train_val_idx[rel_val]
    train_idx = train_val_idx[rel_train]
    split[val_idx] = "val"

    # Cross-validation folds inside the training part only
    fold = np.full(len(meta), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    train_frame = meta.iloc[train_idx]
    for fold_id, (_, held_out) in enumerate(
            cv.split(train_frame, y=strata[train_idx], groups=groups[train_idx])):
        fold[train_idx[held_out]] = fold_id

    assignments = pd.DataFrame({
        "crop_relpath": meta["crop_relpath"].to_numpy(),
        "source_image_id": meta["source_image_id"].to_numpy(),
        "class_name": meta["class_name"].to_numpy(),
        "country": meta["country"].to_numpy(),
        "split": split,
        "fold": fold,
    })
    # Proof of leakage-freedom: raises if any source image spans two splits.
    assignments.attrs["overlap"] = validate_split(assignments)
    return assignments


def validate_split(assignments: pd.DataFrame) -> Dict[str, int]:
    """Assert that no source image appears in more than one split.

    Raises ``AssertionError`` on overlap and returns the overlap counters so the
    notebooks can print them as evidence.
    """
    summary: Dict[str, int] = {}
    sets = {name: set(assignments.loc[assignments["split"] == name, "source_image_id"])
            for name in ("train", "val", "test")}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        overlap = sets[a] & sets[b]
        summary[f"{a}_{b}_overlap"] = len(overlap)
        assert not overlap, f"leakage: {len(overlap)} images appear in both {a} and {b}"

    # A crop can only appear once, by construction, but check anyway.
    duplicated = assignments["crop_relpath"].duplicated().sum()
    summary["duplicate_crops"] = int(duplicated)
    assert duplicated == 0, "the same crop was assigned twice"

    for name, count in summary.items():
        print(f"[split] {name}: {count}")
    for name in ("train", "val", "test"):
        n_img = len(sets[name])
        n_patch = int((assignments["split"] == name).sum())
        print(f"[split] {name}: {n_img} source images, {n_patch} patches")
    return summary


def split_summary(assignments: pd.DataFrame) -> pd.DataFrame:
    """Patches per class for each split (counts and row percentages)."""
    table = pd.crosstab(assignments["class_name"], assignments["split"])
    table = table.reindex(columns=[c for c in ("train", "val", "test") if c in table.columns])
    table = table.reindex([c for c in C.TARGET_CLASSES if c in table.index])
    table.loc["TOTAL"] = table.sum()
    return table


def split_frames(meta: pd.DataFrame, assignments: pd.DataFrame
                 ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(train, val, test)`` metadata frames aligned with the split."""
    merged = meta.merge(assignments[["crop_relpath", "split", "fold"]], on="crop_relpath", how="left")
    assert merged["split"].notna().all(), "some patches were not assigned to a split"
    return (merged[merged["split"] == "train"].reset_index(drop=True),
            merged[merged["split"] == "val"].reset_index(drop=True),
            merged[merged["split"] == "test"].reset_index(drop=True))
