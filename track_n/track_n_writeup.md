# Track N — RDD2022 Norway added to the phase-1 pipeline

Short honest writeup of what was run, what it measured, and what it does not settle.
Notebook with the real outputs: `track_n_norway.ipynb`. Numbers: `track_n_numbers.csv`.

## What was run

The phase-1 pipeline, unchanged: 25 % crop margin, 128 x 128 patches, the 1,839-dim handcrafted
vector, `RANDOM_STATE = 42`. Norway patches were added to **train only**. The frozen test split was
not touched. Five configurations, one HistGradientBoosting fit each (120 iters, lr 0.12, 31 leaves,
the published phase-2 base learner), scored once on the same 1,969 test patches from 1,102 source
images.

## Parity check first

The pipeline was rebuilt from raw RDD2022 XML + JPEG with the project's own code
(`src/data_utils.py`, `src/features.py`, `src/config.py`): 15,378 boxes -> 10,054 clean -> **10,044
patches**, per class D00 3,105 / D10 1,092 / D20 3,575 / D40 2,272, per country Japan 5,192 /
India 3,382 / Czech 1,470. That is `artifacts/metadata.csv` exactly, and all 10,044 crops join 1:1 to
`artifacts/split_assignments.csv` (train 6,561 / val 1,514 / test 1,969). Everything below rests on
that.

## How Norway entered

* Cap: **2,000 of the 8,161** annotated Norway train images, drawn with the same seeded rule the
  pipeline uses for the other countries (`numpy.random.default_rng(42)`, the rule inside
  `sample_image_ids`), so the sample is reproducible and not hand-picked.
* Why a uniform sample: it keeps Norway's own class mix, which is what "use Norway" means. Rebalancing
  is a second experiment, not the first.
* Cost: 2.1 GB of images instead of 10.61 GB for the whole Norway archive. Norway is 80 % of the
  bytes of RDD2022 and its frames are 3643 x 2041 stitched survey images against 540-720 px phone
  photos elsewhere.
* What it produced: 2,652 boxes -> 2,481 patches from 710 source images, and **77 % of them are
  D00** (D00 1,915 / D10 337 / D20 124 / D40 105).

## Results, frozen test split (n = 1,969)

| variant | Norway patches added | train patches | accuracy | macro-F1 | D00 F1 | D10 F1 | D20 F1 | D40 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0 | 6,561 | **0.7974** | **0.8063** | 0.7819 | 0.8802 | 0.8139 | 0.7494 |
| norway_full | 2,481 (natural mix) | 9,042 | 0.7847 | 0.7948 | 0.7693 | 0.8776 | 0.8000 | 0.7322 |
| norway_natural903 | 903 (natural mix) | 7,464 | 0.7862 | 0.7959 | 0.7717 | 0.8791 | 0.8040 | 0.7289 |
| norway_bal337 | 903 (D00 cut to 337) | 7,464 | 0.7902 | 0.8002 | 0.7724 | 0.8813 | 0.8068 | 0.7404 |
| norway_bal124 | 496 (all classes cut to 124) | 7,251 | 0.7923 | 0.8022 | 0.7739 | 0.8833 | 0.8093 | 0.7424 |

Adding Norway as it ships costs **1.26 accuracy points and 1.15 macro-F1 points**. No configuration
beat the baseline.

## Isolating the cause: size against class mix

The two 903-patch runs differ in exactly one thing, the mix:

* `norway_natural903` (77 % D00): 0.7862 / 0.7959
* `norway_bal337` (D00 cut to 337): 0.7902 / 0.8002

At equal size, balancing is worth **+0.40 accuracy and +0.43 macro-F1**. So class mix is real and
accounts for roughly a third of the full-run damage. The rest of the gap survives balancing: even
the small balanced addition (496 patches) is 0.53 points below baseline. The drop also grows with the
number of patches added (0.53 at 496, 0.72 at 903, 1.26 at 2,481), which is what a domain difference
looks like, not what a class-mix artefact looks like.

## Is the drop real? Paired bootstrap over source images

2,000 resamples of the 1,102 test source images, both models scored on the same resample:

| variant | Δ accuracy | 95 % CI | Δ macro-F1 | 95 % CI | P(worse) |
| --- | --- | --- | --- | --- | --- |
| norway_full | -0.0126 | [-0.0258, +0.0010] | -0.0115 | [-0.0242, +0.0012] | 0.965 |
| norway_natural903 | -0.0111 | [-0.0231, 0.0000] | -0.0103 | [-0.0214, +0.0004] | 0.973 |
| norway_bal337 | -0.0072 | [-0.0186, +0.0036] | -0.0063 | [-0.0172, +0.0047] | 0.883 |
| norway_bal124 | -0.0053 | [-0.0163, +0.0062] | -0.0044 | [-0.0151, +0.0066] | 0.816 |

**Every interval crosses zero.** The correct statement is therefore not "Norway makes the model
worse". It is: adding Norway does not help, the direction is consistently negative (96.5 % of
resamples for the full run), and with 1,969 test patches a 1.3-point effect cannot be separated from
noise at 95 %. The well-supported part is the class-mix comparison, because it holds size fixed and
varies one thing.

## Where the errors move

From the confusion matrices (row-normalised, in the notebook): pothole recall falls 0.74 -> 0.67, and
the potholes do not vanish: the share of true potholes predicted as **longitudinal crack** rises from
0.13 to 0.21 while D00 recall rises 0.77 -> 0.82. D40 precision goes up (0.764 -> 0.809) at the same
time. Adding 1,915 D00 patches moved the decision boundary toward D00; the model reads a pothole as a
crack more often. That is a named mechanism, not a general "performance dropped".

## What this does not settle

1. **The SVM is not in this comparison.** `SVC(kernel="rbf", C=10)` on 6,561 x 1,839 needs 5-10
   minutes of one core; this environment kills any single step past ~110 s, so the phase-1 headline
   model (0.7791 / 0.7905) could not be refit here. The like-for-like statement is HGB-to-HGB on
   phase-1 features. To run it: a Colab session with the cached feature matrix
   (`features.npz`), or any machine without the per-step limit; the fit itself is one call.
2. **One seed per configuration.** Norway sampled with seed 42, model with seed 42. Three seeds per
   configuration would settle whether the 0.5-point residual is real.
3. **Norway is capped at 2,000 of 8,161 images.** A larger cap adds more D00, not more scarce
   classes, so it would very likely push the point estimate further down, not up.
4. **Track A's 0.8228 / 0.8308 is not the comparison point.** That number comes from margin-0 crops,
   2,380-dim multi-scale features and an HGB + SVM soft vote. Track N kept the phase-1 pipeline
   because that was the protocol; its reference is the reproduced 0.7974 / 0.8063.

## The experiment this suggests next

The original hope was "Norway has D20 and D40, so it should help the scarce classes". Track N did not
test that: it added Norway exactly as it ships. The clean test is a run that adds **only Norway's D20
+ D40 patches** (229 in this sample), or the same patches with a higher sample weight, and reports
D20/D40 recall on the frozen test. The earlier phase-2 experiment that added D20/D40 from four
sources (CV 0.7755 vs 0.7930 baseline) suggests it will be hard, but it was never run on this
pipeline or on the frozen test.
