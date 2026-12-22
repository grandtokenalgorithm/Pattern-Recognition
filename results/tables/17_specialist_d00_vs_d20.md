# D00-vs-D20 specialist (second stage)

Goal: D00 (longitudinal crack) vs D20 (alligator crack) is the largest error pair in the flat
4-class model (40% of its errors). A second-stage model that only has to separate those two
classes has an easier job, so this experiment measures (a) how good a pairwise expert can be
and (b) what it actually buys when bolted onto the flat model.

All numbers are grouped 3-fold cross-validation on the training split, folds = `source_image_id`
groups from notebook 02. The test split was not touched.

## Features (35 dims, `spec_features.py`)

Shape, not texture, because texture features already failed to separate the pair:

* skeleton topology: skeleton ratio, endpoint count, junction count and density, branch count
  and branch-length mean/max/std (skeleton = `skeletonize(canny | dark-mask)`);
* gradient-orientation entropy, concentration, dominant angle (18 bins, magnitude-weighted),
  structure-tensor anisotropy and coherence;
* connected components of the edge/dark mask: count, largest-area ratio, mean area, Euler sum;
* Hough line statistics at two thresholds: count, mean/max accumulator, angle std and span;
* edge density, mean gradient on edges, dark-pixel ratio, dark component count;
* longest and mean run length in 0/45/90/135 degrees, and skeleton-inside-dark ratio.

Data: 4,373 D00/D20 train patches (1,992 D00, 2,381 D20), `artifacts/features_specialist.npz`.
Sanity check that the features are not noise: on a 24-patch sample D00 has more strong Hough
lines (22.1 vs 8.9) and higher anisotropy (0.42 vs 0.31) than D20, which is the expected
direction (a crack is a few long straight lines; alligator cracking is a network).

## Pairwise expert accuracy

| model | features | D00-vs-D20 accuracy | macro F1 |
| --- | --- | --- | --- |
| flat 4-class v2+HGB, on the same 4,373 rows | v2 (1,910) | 0.7976 | - |
| specialist HGB, geometry only | 35 | 0.7748 | 0.7723 |
| specialist SVM RBF C=10, geometry only | 35 | 0.7716 | 0.7690 |
| specialist logistic regression, geometry only | 35 | 0.7658 | 0.7630 |
| **specialist HGB, v2 + geometry** | **1,945** | **0.8546** | **0.8534** |

Two things to read here. Geometry alone is *worse* than the texture features it was meant to
beat (0.775 vs 0.798): the shape descriptors add signal only in combination, which is why the
concatenated model is the one that matters. And the concatenated expert is genuinely better at
the pair than the flat model: **0.8546 vs 0.7976**, a 5.7-point improvement on exactly the
decision that produces 40% of the errors.

## What the second stage actually buys (4-class CV accuracy)

| configuration | 4-class CV accuracy | macro F1 | rows overridden |
| --- | --- | --- | --- |
| flat v2+HGB (baseline) | 0.7930 | 0.7967 | 0 |
| override with geometry-only specialist | 0.7435 | 0.7590 | 4,032 |
| override with v2+geometry specialist | 0.7909 | 0.7950 | 4,032 |
| override, specialist confidence >= 0.15 | 0.7939 | 0.7973 | 3,728 |
| override, specialist confidence >= 0.30 | 0.7939 | 0.7973 | 3,375 |
| override, specialist confidence >= 0.40 | 0.7936 | 0.7971 | 2,992 |

The override rule: whenever the flat model predicts D00 or D20, the specialist's decision
replaces it. Both stages are out-of-fold on the same folds, so no row is scored by a model
that saw it.

**The honest result: +0.0009 accuracy, +0.0006 macro-F1.** A 5.7-point better pairwise expert
buys essentially nothing in the hard-override scheme, for a structural reason. The override only
re-decides rows the flat model already called D00 or D20, and on those 4,032 rows the flat model
is already **86.5% correct** (3,488 of 4,032). A specialist that is 85.5% accurate overall
cannot beat that: it can only trade one correct call for another. The 885 real pair errors are
split between rows the rule touches (544, where the flat model guessed the wrong one of the two)
and 341 rows it never touches because the flat model labelled them D10 or D40. So the second
stage is aimed at the part of the problem that is already mostly solved.

The geometry-only override is also a clean demonstration of what a bad expert does: it drags
the 4-class model down 5 points by confidently relabelling correct D00/D20 calls.

## Conclusion and next step

The specialist itself is worth keeping (0.8546 on the pair, saved as a reusable pipeline), but
a hard second stage is the wrong way to use it. The right use is a **soft** combination: keep
the 4-class probabilities, and use the specialist's pairwise probability to redistribute mass
between D00 and D20 for every patch, not just the ones already labelled D00/D20. That is
exactly the OOF stacking step that is already next in the plan, so the specialist becomes a
stacking feature rather than a gate.

No model in this section is a finalist; nothing here was evaluated on the test split.

Tables: `results/tables/17_specialist_binary_cv.csv`, `17_specialist_two_stage.csv`.
Figure: `results/figures/17_specialist_two_stage.png`.
