# Track A — final report (classical pipeline)

Road-damage classification on RDD2022, four classes (D00 longitudinal, D10 transverse, D20 alligator,
D40 pothole). This report covers everything after `baseline_v1`: what was tried, what worked, what
failed, and the one test evaluation that decides the number.

**Headline, test split (1,969 patches from 1,102 source images, opened once):**

| model | test accuracy | test macro-F1 | 95% CI (bootstrap by image) |
| --- | --- | --- | --- |
| **final: soft vote (HGB + SVM) with tuned priors** | **0.8228** | **0.8308** | acc 0.8043-0.8401, F1 0.8126-0.8476 |
| SVM RBF C=10 | 0.8207 | 0.8292 | acc 0.8027-0.8386 |
| HGB + flip TTA | 0.8182 | 0.8252 | acc 0.7992-0.8355 |
| *baseline_v1 (SVM RBF, tuned)* | *0.7791* | *0.7905* | - |

+4.37 accuracy points and +4.03 macro-F1 points over the archived baseline. The 85% target is **not**
met; section 8 explains where the remaining error actually is, with evidence.

## 1 · What the final model is

1. **Crops**: bounding box with **no extra context margin** (margin 0). The phase-1 pipeline used a
   25% margin, which turned out to cost about 1.1 accuracy points (section 5.1).
2. **Features**: the phase-2 descriptor stack (1,910 dims: HOG, multi-scale LBP, Gabor, full GLCM,
   gradient histogram, line statistics, Hu moments, multi-threshold edges, colour, statistics)
   computed twice on the same crop, at **128 px and 64 px**, then concatenated (2,380 dims).
3. **Models**: HistGradientBoosting (120 iters, lr 0.12, 31 leaves) and SVM RBF C=10 on standardised
   features, combined as a **soft vote with weights 0.7 / 0.3**, then **per-class score multipliers**
   [1.05, 1.20, 1.00, 1.00] tuned for macro-F1.
4. **Inference**: optional flip TTA (average the probabilities of the patch and its mirror), which
   adds about +0.002 in CV and is available in the saved pipeline.

Saved as a complete `sklearn` Pipeline in `models/ensemble.joblib` (joblib, `compress=3`), with the
members available separately (section 7).

## 2 · Protocol and integrity

* **Split**: `artifacts/split.csv` from notebook 02, grouped by `source_image_id`, so no source image
  appears in two splits. Train 6,561 / val 1,514 / test 1,969 patches.
* **Every modelling decision on train-only grouped 3-fold CV.** The folds are the same for every
  configuration, so differences are the model, not the evaluation set.
* **The test split was opened once**, at the end, for three finalists chosen from CV, each evaluated
  exactly once, each logged with a timestamp in `results/tables/test_evaluation_log.csv`.
* Every number in this report comes from executed code; the tables it references are in
  `results/tables/`.

## 3 · The complete improvement log

CV = grouped 3-fold on the training split. "kept" means it beat the previous best and is part of the
final model.

| # | configuration | CV accuracy | CV macro-F1 | verdict |
| --- | --- | --- | --- | --- |
| 1 | v1 features (1,839 dims) + SVM RBF | 0.7744 | 0.7816 | baseline of phase 2 |
| 2 | v1, patches < 32 px / bad aspect dropped | 0.7574 | 0.7501 | rejected (negative) |
| 3 | v2 features (1,910 dims) + SVM RBF | 0.7795 | 0.7854 | kept (+0.5) |
| 4 | v2 + HGB 120 | 0.7930 | 0.7967 | **kept (+1.35)** |
| 5 | v2 + ExtraTrees 400 | 0.7401 | 0.7458 | rejected |
| 6 | v2 + LDA(3) + SVM | 0.6848 | 0.6932 | rejected |
| 7 | v2 + PCA(150) + SVM | 0.7781 | 0.7837 | rejected |
| 8 | + D20/D40 from 4 extra sources, unweighted | 0.7755 | 0.7799 | rejected (negative) |
| 9 | + same, weight 0.3 | 0.7793 | 0.7844 | rejected |
| 10 | + same, weight 0.5 | 0.7804 | 0.7856 | rejected |
| 11 | + same, weight 0.7 | 0.7799 | 0.7843 | rejected |
| 12 | D00-vs-D20 specialist (binary task) | 0.8546 | 0.8534 | kept as a *feature*, not a gate |
| 13 | hard two-stage override with the specialist | 0.7939 | 0.7973 | rejected (negative) |
| 14 | multi-scale 128 + 64 px, margin 0.25 | 0.8061 | 0.8093 | kept (+1.3) |
| 15 | multi-scale + SVM RBF | 0.7977 | 0.8022 | kept as ensemble member |
| 16 | margin 0.00, 128 px only | 0.8040 | 0.8110 | **kept (+1.1 over margin 0.25)** |
| 17 | margin 0.20 | 0.7987 | 0.8048 | rejected |
| 18 | margin 0.25 (phase-1 setting) | 0.7930 | 0.7967 | reference |
| 19 | margin 0.30 | 0.7938 | 0.7988 | rejected |
| 20 | **margin 0 + 128/64 multi-scale, HGB** | **0.8133** | **0.8200** | **kept (best single model)** |
| 21 | same space, SVM RBF | 0.8002 | 0.8067 | kept as ensemble member |
| 22 | same space, RandomForest 300 | 0.7673 | 0.7766 | rejected |
| 23 | same space, LogisticRegression | 0.7208 | 0.7276 | rejected |
| 24 | LR meta-stack (4 bases + specialist column) | 0.8109 | 0.8180 | rejected (worse than HGB alone) |
| 25 | **soft vote 0.7 HGB + 0.3 SVM + tuned priors** | **0.8160** | **0.8231** | **kept (final)** |
| 26 | hard-example reweighting x2.0 from OOF | 0.8086 | 0.8161 | rejected (negative) |
| 27 | flip-averaged TTA on the HGB | 0.8153 | 0.8219 | kept as an inference option |
| 28 | KNN from scratch (standardise + PCA-100) | 0.7537 | 0.7593 | reported, below the leaders |
| 29 | *3-class, D20 removed (analysis only)* | *0.8868* | *0.8862* | *not comparable, explains the gap* |

## 4 · What actually produced the gain

Two changes, and they are both about **resolution and framing**, not about more model capacity:

1. **Tighter crops** (margin 0 instead of 25%): +1.1 accuracy. At 128 px, a wider crop shrinks the
   crack and the texture descriptors lose the detail that separates D00 from D20.
2. **A second, coarser scale** (64 px added to 128 px): +1.3 accuracy, and the two compose:
   0.7930 → 0.8040 (margin) → 0.8133 (margin + multi-scale).

Everything else was a small or negative return: ensembling added +0.27, prior tuning +0.07, TTA
+0.20, and stacking, extra data, filtering, hierarchical decomposition, hard-example weighting and
LR/RF members all made it worse. That pattern is the honest headline of the modelling work: the
classical pipeline was limited by its input representation, not by the choice of classifier.

## 5 · Negative results (all measured, all kept in the log)

### 5.1 Wider context hurts
Margin 0.20 / 0.25 / 0.30 score 0.7987 / 0.7930 / 0.7938 against 0.8040 at margin 0. The 25% margin
that phase 1 shipped with was a measurable handicap.

### 5.2 Extra data from four more RDD2022 countries hurts
2,824 D20/D40 patches from Norway, United States, China_MotorBike and China_Drone, appended to every
fold's *fitting* set and scored on the original-source validation folds. Every weight was worse on
every fold, every class and every source (unweighted 0.7755, w=0.3 0.7793, w=0.5 0.7804, w=0.7
0.7799, against 0.7930). The additions are ~90% easy D00/D10 from a different camera/climate
distribution, so they cost India (-1.3 to -2.6) and Japan (-1.5 to -1.6) without touching the real
bottleneck. Full write-up: `results/tables/16_data_addition_negative_result.md`.

### 5.3 The D00-vs-D20 specialist is a better expert but a bad gate
A 35-dim geometry feature set (skeleton junctions and branch lengths, gradient-orientation entropy,
structure-tensor anisotropy, connected components, Hough line statistics, directional run lengths)
plus the v2 features separates D00 from D20 at **0.8546** against **0.7976** for the flat model on
the same 4,373 rows. But using it as a hard second stage moves the 4-class score only from 0.7930 to
0.7939, because the override only re-decides rows the flat model already called D00/D20, where it is
already 86.5% correct. Geometry alone is *worse* than texture (0.7748), so the gain comes from
combining them. Kept as a stacking feature; write-up in `results/tables/17_specialist_d00_vs_d20.md`.

### 5.4 Hard-example reweighting and LR stacking
Weighting the 18.4% of rows the tuned soft vote got wrong out-of-fold (x2.0) gives 0.8086 / 0.8161,
worse than 0.8133 / 0.8200. LR meta-stacking over four bases plus the specialist column gives 0.8109,
worse than HGB alone, because RF (0.767) and LR (0.721) are weak members and the meta-learner cannot
unlearn them.

## 6 · KNN and K-Means from scratch (course requirements, verified)

**KNN** (`src/models.py:KNNScratch`, plain NumPy: batched distances, `argpartition` for the k
smallest, distance weighting, deterministic tie-breaking). Extended for this work with
`metric="manhattan"` (per-feature L1 accumulation, so no n_query x n_train x d tensor) and
`metric="cosine"`. On the best feature space, standardise → PCA-100 → KNN, 18 configurations:

| configuration | CV accuracy | CV macro-F1 |
| --- | --- | --- |
| k=15, uniform, euclidean | **0.7537** | **0.7593** |
| k=15, cosine | 0.7322 | 0.7332 |
| k=15, manhattan | 0.7171 | 0.7139 |
| sklearn `KNeighborsClassifier`, same space/k/metric | 0.7485 | 0.7532 |

The from-scratch version matches sklearn within noise (the small edge is its documented tie-breaking
rule: closer neighbours win), which is the implementation check. It sits well below SVM (0.8002) and
HGB (0.8133), which is the expected ordering for a distance-based method on 100 reduced dimensions.

**K-Means** (`src/models.py:KMeansScratch`). On the standardised PCA-100 space, K swept 4-12:
silhouette peaks at **K=4** (0.2029, Davies-Bouldin 1.71), so the four damage classes are re-justified
by the data rather than assumed. Implementation check: at K=4 our inertia is 7,685,626 against
sklearn's 7,685,625 (ratio 1.000).

## 7 · Saved models and the reload check

`models/manifest.json` records name, file, size, CV accuracy/macro-F1, inference time per patch, and
whether the file can be committed.

| model | size | CV acc / F1 | inference | in git? |
| --- | --- | --- | --- | --- |
| ensemble (final) | 53.52 MB | 0.8160 / 0.8231 | 10.1 ms | no, external |
| svm | 52.11 MB | 0.8002 / 0.8067 | 10.0 ms | no, external |
| rf | 9.14 MB | 0.7673 / 0.7766 | 0.61 ms | yes |
| knn (scratch, in a Pipeline) | 3.41 MB | 0.7537 / 0.7593 | 0.11 ms | yes |
| hgb | 1.42 MB | 0.8133 / 0.8200 | 0.19 ms | yes |
| lr | 0.13 MB | 0.7208 / 0.7276 | 0.02 ms | yes |
| gate (separate task) | 0.84 MB | 0.9167 / 0.9049 | - | yes |

Every model is a complete Pipeline (scaler/PCA included) so inference never re-implements
preprocessing. A **fresh-process reload check** loads all six from disk and predicts 20 patches: all
six reproduce their in-memory predictions exactly. The two files over the 50 MB limit are flagged
`hosted_externally: true` and are not committed.

## 8 · Honest gap analysis against 85%

The target was not reached. 0.8228 with a 95% CI upper bound of 0.8401. What the evidence says:

**The error is one specific confusion.** Test confusion matrix (rows true, columns predicted):

|  | D00 | D10 | D20 | D40 |
| --- | --- | --- | --- | --- |
| **D00** | 515 | 6 | **74** | 42 |
| **D10** | 6 | 195 | 6 | 12 |
| **D20** | **66** | 9 | 579 | 36 |
| **D40** | 37 | 8 | **47** | 331 |

349 errors in total. D00↔D20 accounts for 140 of them (40%), and D40↔D20 for 83 more (24%). D10 is
essentially solved (195/219 recall 0.89) and never confused with D00 or D20 in more than single
digits. The classes that hurt are exactly the two that are visually adjacent: a longitudinal crack and
an alligator crack are both thin dark structures on the same asphalt, and at 128 px the alligator
network often looks like a single thick crack.

**The class that carries the gap is D20.** Removing every D20 patch and retraining the same pipeline
on the remaining three classes lifts CV accuracy to **0.8868** (macro-F1 0.8862, D00 recall 0.910, D10
0.866, D40 0.866). That is an analysis, not a result: it is the same model with the hard class deleted,
and the four-class number stays the headline. But it locates the ceiling precisely.

**It is not uniform across sources.** Test accuracy is 0.884 on Czech (n=309), 0.836 on India
(n=635) and 0.796 on Japan (n=1,025). Japan dominates the test set and drags the average; the model is
markedly better on European and Indian pavement than on Japanese.

**What was ruled out as the cause**, each with a measurement: more training data from other countries
(section 5.2), better pairwise features (5.3), class reweighting (5.4), calibration (temperature
scaling found T=1.0, i.e. already calibrated), model capacity (RF and LR are worse, HGB is best),
stacking (5.4), threshold tuning (worth +0.001). The ceiling is the input representation at this
resolution and this dataset size, which is exactly the limitation a fine-tuned CNN at 224 px is meant
to attack (Track B).

**Examples.** `results/figures/20_test_errors.png` shows 12 randomly drawn test errors with true and
predicted labels; the D00/D20 pairs in that figure are the pattern described above.

### 8.1 Domain transfer: what this model does and does not know

Every image used anywhere in this project comes from RDD2022, and the three countries in our split are
India, Japan and Czech Republic. The model has **never been validated on any other road surface**, so
its behaviour on Egyptian roads is genuinely unknown: not "probably fine", not "probably worse",
unknown. Nothing in the reported numbers supports a claim about Egyptian pavement, and a photo taken in
Egypt is exactly the kind of input the model has not seen.

Two things follow honestly. First, running it on Egyptian photos is a legitimate demo, but the
predictions should be presented as unvalidated output, with the gate's confidence and the model's
probability shown rather than a bare label. Second, if Egyptian data is ever wanted for training, it
has to go through the same protocol that rejected the four extra RDD2022 countries: train-only,
scored on the original-source folds, kept only if CV improves, with the source recorded per patch. The
research on what Egyptian data exists was done separately and found no open, provenance-verified
Egyptian pavement dataset; that is a data-availability answer, not a modelling one.

## 9 · No-damage gate (a separate task, not part of the headline)

The web app slides a window over a photo, so it needs to know whether a window contains damage at all.
Built as a **separate binary stage**, never mixed into the four-class numbers:

* Background patches: **3,508** sampled from 3,581 train source images, one per image, requiring
  **zero IoU** against every annotated box in that image, same crop recipe (margin 0, 128 + 64 px).
* Damage side: the 6,561 existing train patches. Same grouped folds, so an image never straddles the
  two sides.
* CV: **accuracy 0.9167, macro-F1 0.9049**. No-damage precision 0.942 / recall 0.811 / F1 0.871;
  damage precision 0.906 / recall 0.973 / F1 0.938.
* Saved as `models/gate.joblib` with its own manifest entry labelled as a separate task.

The weak side is background recall: 664 of 3,508 clean windows would reach the classifier. In the app
that is a tunable threshold, and it is exposed as one rather than hidden.

## 10 · Track B (extension: fine-tuned CNN)

Authorised, and **not trained here**: this machine has no GPU (no CUDA, no `torch`, one CPU core), so
fine-tuning EfficientNet-B0 would take hours rather than minutes. It ships as
`notebooks/17_track_b_cnn_colab.ipynb`, unexecuted by design, which runs the B1 pipeline on a free
Colab T4: 224 px aspect-preserving padding, three margins compared on validation, two-stage training
with discriminative LRs, AdamW + cosine with warmup, label smoothing 0.1, early stopping on validation
macro-F1, train-only augmentation, and plain CE vs class weights vs focal loss. It writes to
`track_b/` in the Drive project folder, is resumable from its checkpoints, and its own test step is
switched off until the finalists are chosen on validation. Track A remains the deliverable.

## 11 · Where everything is

| item | path |
| --- | --- |
| final test table | `results/tables/20_test_finalists.csv` |
| test evaluation log (timestamped) | `results/tables/test_evaluation_log.csv` |
| confusion matrices (raw / normalised) | `results/tables/20_confusion*_ensemble_softvote_priors.csv` |
| test confusion, per-source accuracy | `results/tables/20_top_confusions.csv`, `20_test_per_source.csv` |
| test error examples | `results/figures/20_test_errors.png` |
| full experiment log | `results/tables/improvement_log.csv` |
| data-addition negative result | `results/tables/16_data_addition_negative_result.md` |
| specialist write-up | `results/tables/17_specialist_d00_vs_d20.md` |
| alternative-source report | `results/tables/18_alternative_sources_report.md` |
| margin / multi-scale / stacking tables | `results/tables/19a_*.csv`, `19b_*.csv`, `19c_*.csv`, `19d_*.csv` |
| gate tables | `results/tables/21_gate_cv.csv`, `21_gate_confusion.csv` |
| models + manifest | `models/`, `models/manifest.json` |
| Track B notebook | `notebooks/17_track_b_cnn_colab.ipynb` |
