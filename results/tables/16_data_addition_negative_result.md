# Data addition experiment: D20/D40 patches from four extra RDD2022 sources

**Outcome: rejected.** No configuration of the added patches improved grouped cross-validation
on the original-source validation folds, so the additions are dropped and the experiment is
recorded as a negative result. Every number below comes from executed code
(`results/tables/16_data_addition_*.csv`, `improvement_log.csv`) and was measured on the
training split only. The test split was not touched.

## What was added

RDD2022 ships seven country subsets. Four of them were downloaded in phase 1 for a
data-availability survey but never used for training: Norway, United States, China_MotorBike,
China_Drone. Those four contribute almost only D00 and D10 annotations (about 90% of their
boxes), so only their D20 (alligator crack) and D40 (pothole) patches were extracted:

| item | value |
| --- | --- |
| added patches | 2,824 |
| classes added | D20, D40 |
| sources | Norway, United_States, China_MotorBike, China_Drone |
| feature set | same 1,910-dim v2 extractor, squash 128 px |
| files | `artifacts/features_added_v2.npz`, `artifacts/metadata_added.csv` (`source` column present) |

The added rows are appended to the *fitting* set of every fold and are never part of a
validation fold, so the reported metrics stay measured on the original patches only
(`extra_X` / `extra_y` / `extra_weight` in `src/experiment.py`). Class balance of the original
data is unchanged, so a D00/D10-heavy addition would otherwise just shift the priors.

## Results (grouped 3-fold CV, `source_image_id` groups, train split)

| configuration | accuracy | macro F1 | D00 F1 | D10 F1 | D20 F1 | D40 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| **v2 + HGB, no additions** | **0.7930** | **0.7967** | **0.780** | **0.825** | **0.805** | **0.777** |
| + added, unweighted (w=1.0) | 0.7755 | 0.7799 | 0.755 | 0.813 | 0.788 | 0.763 |
| + added, w=0.7 | 0.7799 | 0.7843 | 0.762 | 0.818 | 0.792 | 0.766 |
| + added, w=0.5 | 0.7804 | 0.7856 | 0.759 | 0.819 | 0.790 | 0.774 |
| + added, w=0.3 | 0.7793 | 0.7844 | 0.760 | 0.821 | 0.792 | 0.765 |

Per source (out-of-fold accuracy):

| country | no additions | w=1.0 | w=0.7 | w=0.5 | w=0.3 |
| --- | --- | --- | --- | --- | --- |
| Czech | 0.8325 | 0.8284 | 0.8273 | 0.8335 | 0.8345 |
| India | 0.7952 | 0.7697 | 0.7815 | 0.7820 | 0.7770 |
| Japan | 0.7803 | 0.7641 | 0.7653 | 0.7641 | 0.7650 |

Per-fold accuracy also got worse on all three folds at every weight, not just on average:
baseline folds 0.7981 / 0.7996 / 0.7817, best added-data fold per fold 0.7856 / 0.7927 / 0.7767.

Figure: `results/figures/16_data_addition_weights.png`.

## Why it failed

1. **The extra patches are a different distribution, not more of the same.** Norway and the
   US subsets are photographed in different climates, cameras and road surfaces than the
   Japan/India/Czech training images. The model spends capacity separating the new sources
   instead of the four damage classes, and the loss on India (-1.3 to -2.6 points) and Japan
   (-1.5 to -1.6) is larger than any gain.
2. **The additions barely touch the real bottleneck.** 40% of the errors are D00 vs D20 at
   128 px. The added data is mostly *easy* D00/D10 and only 2,824 D20/D40 patches spread over
   four countries, so it does not densify the D00/D20 boundary in the original sources.
3. **Down-weighting only recovers part of the damage.** At w=0.5 the model is still 1.3
   accuracy points and 1.1 macro-F1 points behind the baseline; there is no weight at which
   the additions are neutral, let alone helpful.

## Decision

The additions are **dropped** from the pipeline. `artifacts/features_added_v2.npz` and
`artifacts/metadata_added.csv` stay on disk as evidence for this section, but no model that is
saved or evaluated uses them. The four extra RDD2022 subsets are not needed for the project
and are not part of the reported dataset.

The honest framing for the report: the data was available and was tried properly (four
configurations, three folds, original-source validation), and the measurement said no. This
is recorded rather than hidden, in line with the project rule that an honest lower number is
better than an inflated one.

## Reproduce

```python
import numpy as np
from src import config as C, experiment as EX
from sklearn.ensemble import HistGradientBoostingClassifier

v2  = np.load(C.ARTIFACTS_DIR / "features_v2_squash_128.npz", allow_pickle=True)
add = np.load(C.ARTIFACTS_DIR / "features_added_v2.npz", allow_pickle=True)

def factory():
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.12, max_leaf_nodes=31,
                                          max_bins=64, l2_regularization=1.0,
                                          early_stopping=False, random_state=C.RANDOM_STATE)

EX.grouped_cv(v2["X_train"], v2["y_train"], v2["f_train"], factory,
              name="v2_hgb_plus_D20D40_w0.5", extra_X=add["X"], extra_y=add["y"],
              extra_weight=0.5, weight_param="sample_weight")
```
