# Smart Road Damage Detection — Pattern Recognition

Handcrafted-feature pipeline that classifies a road-surface patch into one of four damage
types, with the two required algorithms (**KNN** and **K-Means**) implemented from scratch
in NumPy and validated against scikit-learn.

> **Status, 19 December 2026.** The tables in this README are the phase-1 deliverable: the 1,839-dim
> pipeline with a 25% crop margin and the full model zoo, best test accuracy 0.7791 (SVM, RBF, tuned).
> The phase-2 work that followed is recorded in `results/tables/REPORT_phase2.md`: margin-0 crops,
> 128 + 64 px multi-scale features (2,380 dims) and a soft vote of HistGradientBoosting and SVM reach
> **0.8228 accuracy / 0.8308 macro-F1** on the same frozen test split, and the no-damage gate reaches
> 0.9167 accuracy on its own separate task. A fine-tuned CNN (Track B, `track_b/`) and a YOLOv8n
> detector (Track C, `track_c/`) are extensions beyond the brief. Nothing in the tables below was
> edited for this note; they are the phase-1 numbers as they were produced.

## The four classes

| code | damage | what it looks like |
|------|--------|--------------------|
| D00 | longitudinal crack | runs along the direction of travel |
| D10 | transverse crack | crosses the road |
| D20 | alligator crack | interconnected cracking, "crocodile skin" |
| D40 | pothole | a hole with sharp edges |

RDD2022 also annotates D01, D11, D43, D44 and D50 (construction joints, blurred white
lines, manholes). They are **out of scope** for this brief and are dropped, with counts, in
the cleaning log.

## Dataset and the exact subset used

- **RDD2022**, the multi-national Road Damage Dataset released through CRDDC 2022.
- Official copy: Figshare, DOI `10.6084/m9.figshare.21431547`, one 13.2 GB archive.
- The per-country links in the upstream README are dead (HTTP 403), so `src/download.py`
  reads the archive's central directory over HTTP range requests and streams only the
  nested per-country archives it needs.
- **Subset used here: Czech + India + Japan**, capped at 4,000 source images per country
  (a seeded sample; Czech has 2,829 in total). That is 10,829 images, 15,378 bounding boxes,
  and **10,044 patches** after cleaning.
- Splits are grouped by source image: 6,561 train / 1,514 validation / 1,969 test patches
  from 3,581 / 827 / 1,102 distinct road scenes. Zero overlap is asserted in code.

The dataset is **not** redistributed here; see `DATASET_LICENSE.md`.

## Pipeline

```
RDD2022 zip (13.2 GB, Figshare)
   -> range-request extraction of 3 country archives      src/download.py
   -> Pascal-VOC parsing + cleaning                       src/data_utils.py
   -> crops (128x128, 25% context margin)                 src/data_utils.py
   -> grouped, stratified split (no scene in two splits)   src/split.py
   -> 1839-dim features: HOG 1764 + LBP 28 + GLCM 8
      + HSV 32 + edge 2 + statistics 5                     src/features.py
   -> from-scratch KNN, from-scratch K-Means, SVM, RF,
      logistic regression, decision tree, naive Bayes      src/models.py
   -> metrics, confusion matrices, comparison              src/evaluate.py
```

## Repository structure

```
.
├── app/                  the Streamlit inspector: streamlit_app.py, detect.py,
│                         detector_backend.py, requirements-app.txt, README.md
├── models/               manifest.json and the five small Track A models; the two over
│                         50 MB (ensemble.joblib, svm.joblib) are downloaded on first start
├── notebooks/            18 notebooks: 00-13 and 16-19 (14 and 15 are unused, see below)
├── src/                  reusable code imported by the notebooks
│   ├── config.py         every path and hyper-parameter, plus GITHUB_REPO_OWNER/GITHUB_REPO
│   ├── download.py       resumable range-request download of RDD2022
│   ├── data_utils.py     annotation parsing, cleaning, cropping
│   ├── features.py       the 1839-dim feature vector and its layout
│   ├── split.py          leakage-free grouped split
│   ├── models.py         KNN + K-Means from scratch, SVM search, model zoo
│   ├── evaluate.py       metrics tables and confusion matrices
│   ├── viz.py            figures
│   └── inference.py      RoadDamagePredictor
├── results/figures/      every figure used in the report (tracked)
├── results/tables/       every table as CSV (tracked)
├── artifacts/            metadata.csv, split_assignments.csv, features.npz, models (NOT tracked)
├── README.md, requirements.txt, LICENSE, DATASET_LICENSE.md, .gitignore
├── MODEL_HOSTING.md      how to publish the two >50 MB models and how the app fetches them
├── GIT_PUSH_PLAN.md      the commit-by-commit commands for pushing this repository
```

### Extension tracks

Four tracks go beyond the brief, one directory each:

- **Track B, `track_b/`:** a fine-tuned CNN, 0.8360 on the frozen test split against the classical
  0.8228, McNemar p = 0.1515.
- **Track C, `track_c/`:** a YOLOv8n detector that finds the damage in the full frame instead of
  classifying an already-cropped patch.
- **Track D, `track_d/`:** IRD-Dataset (Iraq, dashcam) as extra training data. Documented negative
  result: -0.0031 CV accuracy and -0.0022 macro-F1, and the two classes it barely contains get worse,
  so it is dropped.
- **Track N, `track_n/`:** RDD2022 Norway added to the training pool. Documented negative result:
  adding Norway does not help, -1.26 test accuracy points and -1.15 macro-F1, with all bootstrap
  intervals crossing zero.

## How to run

Run the notebooks in order; each one loads what the previous produced.

| # | notebook |
|---|----------|
| 00 | [00_setup_and_data_download](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/00_setup_and_data_download.ipynb) |
| 01 | [01_eda_and_cleaning](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/01_eda_and_cleaning.ipynb) |
| 02 | [02_crop_and_split](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/02_crop_and_split.ipynb) |
| 03 | [03_preprocessing_and_feature_extraction](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/03_preprocessing_and_feature_extraction.ipynb) |
| 04 | [04_class_imbalance](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/04_class_imbalance.ipynb) |
| 05 | [05_kmeans_clustering](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/05_kmeans_clustering.ipynb) |
| 06 | [06_knn](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/06_knn.ipynb) |
| 07 | [07_svm](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/07_svm.ipynb) |
| 08 | [08_additional_classifiers](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/08_additional_classifiers.ipynb) |
| 09 | [09_evaluation_and_comparison](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/09_evaluation_and_comparison.ipynb) |
| 10 | [10_inference_demo](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/10_inference_demo.ipynb) |
| 11 | [11_severity_estimation](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/11_severity_estimation.ipynb) |
| 12 | [12_publish_to_github](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/12_publish_to_github.ipynb) |
| 13 | [13_error_analysis](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/13_error_analysis.ipynb) |
| 16 | [16_phase2_improvements](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/16_phase2_improvements.ipynb) |
| 17 | [17_track_b_cnn_colab](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/17_track_b_cnn_colab.ipynb) |
| 18 | [18_track_c_yolo_colab](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/18_track_c_yolo_colab.ipynb) |
| 19 | [19_track_b_test_eval_colab](https://colab.research.google.com/github/grandtokenalgorithm/Pattern-Recognition/blob/main/notebooks/19_track_b_test_eval_colab.ipynb) |

Notebooks 12, 17, 18 and 19 ship without saved outputs on purpose: 12 needs a GitHub token, and the
three Track B / Track C notebooks need a GPU. Every other notebook carries its saved outputs.

Notebook numbers **14 and 15 are unused**: the phase-2 work was consolidated into notebook 16 instead
of being split across three notebooks, and nothing was renumbered afterwards. The steps a reader might
look for in 14 and 15 are all in **16_phase2_improvements**, section by section: context margin
(section 2), multi-scale features (3), stacking and soft voting (4), the D00-vs-D20 specialist (5), the
data-addition negative result (6), the from-scratch KNN and K-Means verification (7), the single test
evaluation (8) and the no-damage gate (9). Notebook 13 is the error analysis that came before all of it.

Two ways to run them:

- **From Google Drive (default).** Mount Drive, keep the project in
  `MyDrive/RoadDamage_PR`, and artifacts stay next to the notebooks across sessions.
  If the folder lives inside a folder owned by another Google account, open it in Drive and
  use *Add shortcut to Drive -> My Drive* first; otherwise the mount cannot see it.
- **From a fresh Colab session with the repository cloned.** Open any badge above; Colab
  clones the repository to `/content/Pattern-Recognition` and the notebooks bootstrap
  `src/` from there. Set `RDD_MODE = "local"` (or `os.environ["RDD_MODE"]="local"`) to keep
  artifacts on `/content` instead of Drive.

`src/config.py` resolves everything in one place: `MODE` (`drive` / `local`),
`PROJECT_ROOT`, `DATA_DIR`, the country subset, the crop margin, the feature parameters and
every model hyper-parameter.

## Results


**Current result: the phase-2 ensemble (HistGradientBoosting + SVM soft vote on margin-0 crops with
128 + 64 px multi-scale features) reaches 0.8228 accuracy and 0.8308 macro-F1 on the frozen test split
(1,969 patches from 1,102 unseen road scenes).** The full write-up is
`results/tables/REPORT_phase2.md`.

The tables below are the **phase-1 baseline**, kept exactly as they were produced. Its best model,
SVM (RBF, tuned), reaches 0.7791 accuracy and 0.7905 macro-F1 on the same split; the phase-2 ensemble
above is +4.37 accuracy points and +4.03 macro-F1 over it.

| model | accuracy | precision_macro | recall_macro | f1_macro | f1_weighted |
|---|---|---|---|---|---|
| SVM (RBF, tuned) | 0.7791 | 0.7890 | 0.7926 | 0.7905 | 0.7786 |
| Random Forest | 0.7410 | 0.7593 | 0.7424 | 0.7498 | 0.7403 |
| Logistic Regression | 0.6851 | 0.6839 | 0.6981 | 0.6898 | 0.6842 |
| Gaussian Naive Bayes | 0.6460 | 0.6353 | 0.6782 | 0.6446 | 0.6431 |
| KNN (from scratch) | 0.6592 | 0.6737 | 0.6755 | 0.6361 | 0.6399 |
| Decision Tree | 0.6176 | 0.6165 | 0.6108 | 0.6134 | 0.6175 |

### Per-class F1

| class | Decision Tree | Gaussian Naive Bayes | KNN (from scratch) | Logistic Regression | Random Forest | SVM (RBF, tuned) |
|---|---|---|---|---|---|---|
| D00 | 0.615 | 0.675 | 0.704 | 0.682 | 0.721 | 0.767 |
| D10 | 0.629 | 0.706 | 0.732 | 0.746 | 0.836 | 0.880 |
| D20 | 0.654 | 0.657 | 0.682 | 0.698 | 0.769 | 0.790 |
| D40 | 0.556 | 0.541 | 0.426 | 0.634 | 0.673 | 0.727 |

### Error analysis: potholes read as longitudinal cracks

The per-class table above is the phase-1 model zoo. Measured on the same frozen test split with the
Track N baseline (the phase-1 pipeline with the HistGradientBoosting base learner, 0.7974 accuracy /
0.8063 macro-F1), the per-class F1 and the movement that matters are:

| measure | baseline | with RDD2022 Norway added (Track N) |
|---|---|---|
| D00 F1 | 0.7819 | 0.7693 |
| D10 F1 | 0.8802 | 0.8776 |
| D20 F1 | 0.8139 | 0.8000 |
| D40 F1 | 0.7494 | 0.7322 |
| D40 recall | 0.735 | 0.669 |
| share of true D40 predicted D00 | 0.13 | 0.21 |
| D00 recall | 0.77 | 0.82 |
| D40 precision | 0.764 | 0.809 |

Pothole (D40) is the weakest class, and its errors do not spread across the other three: 13% of true
potholes are predicted as longitudinal crack (D00). Adding Norway pushes that to 21%, D40 recall falls
0.735 -> 0.669 and D00 recall rises 0.77 -> 0.82. D40 precision goes up at the same time
(0.764 -> 0.809): the decision boundary moved toward D00, so the potholes still called potholes are
more often real ones and the rest are read as cracks. Norway brought 1,915 D00 patches against 105 D40
and 124 D20, which is the plausible cause.

That is a named mechanism, not a general "performance dropped". The row-normalised confusion matrices
are in `track_n/track_n_confusion_0.png`, baseline on the left and Norway on the right. The per-class
shift describes that one run: the accuracy change itself (-1.26 points) is not significant, and every
bootstrap interval crosses zero (`track_n/track_n_writeup.md`).

### Class-imbalance study (validation)

| strategy | accuracy_val | f1_macro_val | recall_D10 |
|---|---|---|---|
| no handling | 0.7140 | 0.7259 | 0.8365 |
| random oversampling | 0.7127 | 0.7245 | 0.8428 |
| class_weight=balanced | 0.7114 | 0.7233 | 0.8428 |
| SMOTE | 0.7100 | 0.7216 | 0.8365 |

### K-Means: k selection and agreement with the true labels

| k | inertia_scratch | silhouette | ari_vs_true | nmi_vs_true | purity |
|---|---|---|---|---|---|
| 2 | 10859896.273 | 0.092 | 0.113 | 0.140 | 0.417 |
| 3 | 10313937.579 | 0.073 | 0.085 | 0.130 | 0.427 |
| 4 | 9974186.138 | 0.065 | 0.087 | 0.140 | 0.454 |
| 5 | 9748852.194 | 0.047 | 0.077 | 0.132 | 0.480 |
| 6 | 9581989.768 | 0.045 | 0.089 | 0.172 | 0.519 |
| 7 | 9470584.095 | 0.028 | 0.087 | 0.171 | 0.527 |
| 8 | 9363082.893 | 0.026 | 0.085 | 0.172 | 0.531 |
| 9 | 9288688.511 | 0.021 | 0.081 | 0.171 | 0.544 |
| 10 | 9223244.491 | 0.018 | 0.080 | 0.171 | 0.550 |

### Feature ablation (logistic regression, validation)

| feature_set | dimensions | accuracy_val | f1_macro_val |
|---|---|---|---|
| all | 1839 | 0.7140 | 0.7259 |
| hog_plus_texture | 1800 | 0.6948 | 0.7039 |
| texture_lbp_glcm | 36 | 0.6863 | 0.6853 |
| lbp_only | 28 | 0.6744 | 0.6772 |
| hog_only | 1764 | 0.6169 | 0.6283 |
| color_hsv | 32 | 0.4531 | 0.3562 |

### PCA study (logistic regression, validation)

| components | accuracy_val | f1_macro_val |
|---|---|---|
| 10 | 0.6757 | 0.6884 |
| 20 | 0.7325 | 0.7470 |
| 50 | 0.7576 | 0.7704 |
| 100 | 0.7655 | 0.7746 |
| 200 | 0.7629 | 0.7718 |
| 400 | 0.7609 | 0.7711 |

### Cleaning log

| step | count | share_of_input_% |
|---|---|---|
| input_boxes | 15378 | 100 |
| dropped_ignored_class | 3880 | 25.23 |
| dropped_unknown_class | 0 | 0 |
| dropped_degenerate | 0 | 0 |
| dropped_tiny_box | 1444 | 9.39 |
| dropped_off_image | 0 | 0 |
| dropped_duplicate_annotation | 0 | 0 |
| clean_boxes | 10054 | 65.38 |
| dropped_total | 5324 | 34.62 |

## What is not in the repository

| file | why | how to regenerate |
|------|-----|-------------------|
| raw images and crops (`data/`) | ~1.9 GB, dataset license | notebook 00 downloads, 02 crops |
| `artifacts/features.npz` (~56 MB) | over the 50 MB rule | notebook 03 |
| `artifacts/models/*.joblib` | KNN stores the training matrix; SVM/RF are large | notebooks 06, 07, 08, or the retraining cell in 09 |
| `artifacts/metadata.csv`, `split_assignments.csv` | derived | notebook 02 |

Every number in this README comes from those runs. Nothing is hand-written.

## Limitations

- **Classification, not detection.** The model classifies a patch that already contains one
  damage instance; locating the damage in a full street photograph is a detection problem
  and is out of scope.
- **Four classes only.** Out-of-scope RDD classes (D01/D11/D43/D44/D50) are dropped, so the
  model will still answer one of four labels when shown a manhole or a crosswalk blur.
- **Handcrafted features** are what the brief asks for, and the measured cost is small here: the
  project's own fine-tuned CNN (Track B) reached 0.8360 against the classical 0.8228 on the same frozen
  test split, about 1.3 accuracy points, with McNemar p = 0.1515, so the difference is not statistically
  significant at this test size.
- **Country mix.** Czech, India and Japan only, and capped at 4,000 images per country, so
  the numbers describe this subset, not RDD2022 as a whole.
- **Severity (notebook 11) is a heuristic**, not a validated severity scale.
- Figures and tables are reproducible with `RANDOM_STATE = 42`, but exact scores can move
  by a fraction of a point across library versions (Colab's scikit-learn build differs from
  the one used for these runs).

## Requirement checklist

`REQUIREMENTS_CHECKLIST.md` maps every requirement from the brief (academic requirements,
Colab rules, dataset, leakage-free split, features, imbalance, notebooks, output quality and
the GitHub requirements) to the notebook and the file that satisfies it.

## Publishing

`notebooks/12_publish_to_github.ipynb` publishes to the existing repository `grandtokenalgorithm/Pattern-Recognition`. Hassan pushes with his separate collaborator account `hassanmostafa7sn`; the repository owner and push identity are not interchangeable.

The notebook reads the classic PAT only from the Colab Secret `GITHUB_TOKEN`. It checks the GitHub API for `permissions.push == true`, uses a plain remote URL, and supplies the secret to a one-time credential helper at push time. It never puts the token in a remote URL or saves it in `.git/config`. Review the staged file list; files over 50 MB stop the run before the commit/push. After pushing, it compares local and GitHub commit lists and checks `.git/config` for a token.

Do not paste the token into a notebook cell, terminal command, remote URL, or project file. After a successful push, revoke/delete the token and remove the Colab Secret `GITHUB_TOKEN`.

## License

Code, notebooks and documentation: MIT (`LICENSE`).
The dataset keeps its own terms and is not redistributed here (`DATASET_LICENSE.md`).

