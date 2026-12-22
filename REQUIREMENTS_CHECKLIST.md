# Requirements checklist

Every requirement from the project brief, mapped to the notebook (and the step inside it)
that satisfies it. All notebooks are executed and their outputs are saved, so each entry can
be checked by opening the notebook rather than by trusting this table.

## A. Hard academic requirements

| # | requirement | where it is satisfied | evidence to look at |
|---|-------------|----------------------|---------------------|
| 1 | KNN from scratch in NumPy: distances, k neighbours, majority vote, optional distance weighting; validated against sklearn | `src/models.py::KNNScratch`, notebook **06** | `results/tables/06_knn_k_sweep.csv`: `prediction_agreement = 1.000` at every k from 1 to 21; `06_knn_weights.csv` compares uniform vs distance weighting |
| 2 | K-Means from scratch: k-means++ or random init, assignment/update loop, convergence criterion, inertia; validated against sklearn; K justified with elbow AND silhouette; clusters compared with true labels (ARI/NMI/purity) | `src/models.py::KMeansScratch`, notebook **05** | `05_kmeans_k_selection.csv` (inertia, silhouette, ARI, NMI, purity for k=2..10), `05_kmeans_validation_vs_sklearn.csv` (relative inertia difference ~1e-15 from identical starts) |
| 3 | SVM with GridSearchCV/RandomizedSearchCV, stratified CV, linear and RBF kernels, C and gamma explained | notebook **07** | `07_svm_grid_results.csv` (7 configurations x grouped 3-fold CV), `07_svm_grid_search.png`, and the "What C and gamma do" markdown cell |
| 4 | At least Random Forest, Logistic Regression and one of Decision Tree / Gaussian NB | `src/models.py::build_model_zoo`, notebook **08** | `08_model_zoo_validation.csv`, `08_rf_feature_importance_by_block.csv` |
| 5 | No pretrained deep model as the solution; deep learning optional only at the end | whole project | every feature is handcrafted (`src/features.py`); there is no pretrained network anywhere, and no deep-learning notebook is included |
| 6 | Accuracy, Precision, Recall, F1 (macro + weighted + per class), confusion matrix raw and normalised, final comparison table + bar chart | notebook **09** | `09_test_comparison.csv`, `09_per_class_scores.csv`, `09_confusion_best_model.png` (counts + row-normalised side by side), `09_model_comparison_test.png` |
| 7 | Dataset exploration and visualisation, cleaning, preprocessing, feature extraction, class imbalance handling, leakage-free split | notebooks **01-04** | `01_class_distribution_raw.png`, `01_box_size_distribution.png`, `01_cleaning_log.csv`, `02_sample_patches.png`, `03_preprocessing_stages.png`, `04_imbalance_comparison.csv` |

## B. Environment rules (Google Colab)

| requirement | where |
|-------------|-------|
| Everything runs on Colab, `drive.mount('/content/drive')` | notebook **00**, first two cells (mount + bootstrap), guarded so the same notebook also runs locally |
| `PROJECT_ROOT` under the Drive folder | `src/config.py` (`PROJECT_ROOT`, `MODE = "drive" / "local"`) |
| Raw images never on Drive, no local download by the user | `src/download.py` streams only the needed country archives into `/content/data`; `.gitignore` excludes `data/` |
| Light artifacts only on Drive; notebooks re-runnable from the cache | notebook **03** (fingerprinted `features.npz` cache), **02** (metadata cache), **06** (per-k cache), **05** (per-k cache), **07** (grid cache) |
| `src/*.py` imported by notebooks via `sys.path` | first cell of every notebook |
| Short markdown explanation before each step, interpretation after | every notebook |
| Fixed random seed everywhere, paths and hyper-parameters in `src/config.py` | `RANDOM_STATE = 42` in `src/config.py`; no absolute path outside it |
| Only Colab-preinstalled packages, extras listed in `requirements.txt` | `requirements.txt`; `imbalanced-learn` installed by a guarded cell in notebook **00** |
| English comments and variable names | all source files |

## C. Dataset

| requirement | where |
|-------------|-------|
| RDD2022, verified download route, subset clearly stated | `src/download.py`; README "Dataset and the exact subset used"; the dead per-country links and the Figshare range-request workaround are documented in notebook **00** |
| Convert detection boxes to classification crops with a metadata CSV (`crop_path`, `source_image_id`, class, bbox, country, width, height) | `src/data_utils.py::make_crops`, notebook **02**; columns are exactly those plus the crop coordinates |
| Drop corrupted images, tiny boxes (defined and justified), duplicates, unreadable files; log how many and why | notebook **01** (box-size study + crop-quality figure justify `MIN_BOX_SIDE = 24`), `01_cleaning_log.csv`, `make_crops` logs corrupted images and perceptual duplicates |
| Optional "No damage" class behind a config flag, default OFF | `src/config.py::INCLUDE_NO_DAMAGE_CLASS = False`; notebook **01** reports how many unannotated images are available for it |

## D. Leakage-free split

| requirement | where |
|-------------|-------|
| Split at the level of the original image (GroupShuffleSplit / StratifiedGroupKFold, groups = source_image_id) | `src/split.py::make_group_split`, notebook **02** |
| Assertion that proves zero overlap | `src/split.py::validate_split` raises `AssertionError` on any overlap; notebook **02** prints the counters (`train_test_overlap: 0`, etc.) |
| Train / validation / test, test touched only for the final evaluation | notebooks **02** (creates), **06-08** (validation only), **09** (test) |
| Scalers, PCA, imputers and resampling fitted on training data only | scalers live inside the `Pipeline`s (`src/models.py`), the saved `StandardScaler` is fitted on train in notebook **03**, and SMOTE/RandomOverSampler run inside an imbalanced-learn `Pipeline` in notebook **04** |

## E. Features

| requirement | where |
|-------------|-------|
| Preprocessing: resize, grayscale, CLAHE, denoise, with before/after examples | `src/features.py::preprocess_image`, notebook **03** (`03_preprocessing_stages.png`) |
| HOG, LBP histogram, GLCM (contrast, homogeneity, energy, correlation), HSV histogram, Canny edge density, shape/statistical features, concatenated with a documented layout | `src/features.py`, layout table in notebook **03** and in the module docstring |
| Ablation across feature sets, optional PCA with explained-variance plot | notebook **03** (`03_feature_ablation.csv`, `03_pca_variance.png`, `03_pca_accuracy.csv`) |
| One `extract_features(image)` used for training and inference | `src/features.py::extract_features`; used by notebook **03** for training and by `src/inference.py` in notebook **10** |

## F. Class imbalance

| requirement | where |
|-------------|-------|
| Class distribution plot | notebook **04** (`04_train_class_distribution.png`) |
| No handling vs `class_weight="balanced"` vs oversampling (SMOTE / RandomOverSampler), applied inside the training fold only | notebook **04** (`04_imbalance_comparison.csv`) |
| Report macro F1 for each and justify the choice | notebook **04**, "Takeaways" (no handling wins at 0.7259; the 3.3:1 ratio does not reward resampling) |

## G. Notebooks

| # | notebook | state |
|---|----------|-------|
| 00 | `00_setup_and_data_download` | executed |
| 01 | `01_eda_and_cleaning` | executed |
| 02 | `02_crop_and_split` | executed |
| 03 | `03_preprocessing_and_feature_extraction` | executed |
| 04 | `04_class_imbalance` | executed |
| 05 | `05_kmeans_clustering` | executed |
| 06 | `06_knn` | executed |
| 07 | `07_svm` | executed |
| 08 | `08_additional_classifiers` | executed |
| 09 | `09_evaluation_and_comparison` | executed |
| 10 | `10_inference_demo` | executed (held-out patches; upload cell ready for his own photo) |
| 11 | `11_severity_estimation` (OPTIONAL, marked as an extension) | executed on a 2,000-patch sample |
| 12 | `12_publish_to_github` (added for the GitHub requirement) | not executed: it needs his token, and running it here would only record a token error |

## H. Output quality

| requirement | where |
|-------------|-------|
| Docstrings, no unused code, no absolute paths outside `config.py` | `src/*.py` |
| Plots with titles, labels and legends; confusion matrices with class names | `src/viz.py`, `src/evaluate.py` |
| Figures saved to `results/figures`, tables to `results/tables` as CSV | `src/viz.py::save_figure`, `src/evaluate.py::save_table` |
| README with overview, run order, results summary, limitations | `README.md` |
| requirements.txt | `requirements.txt` |

## I. GitHub requirements (added later)

| requirement | where |
|-------------|-------|
| `.gitignore` for datasets, images, large arrays/models, caches, secrets | `.gitignore` |
| No tracked file over 50 MB | 92 tracked files, 14.3 MB total, largest 1.7 MB (`artifacts/annotations_raw.csv`) |
| Large models not committed, retraining path documented | `.gitignore` excludes `*.joblib`; notebook **09** has a retrain cell; README "What is not in the repository" |
| Notebooks saved with outputs, light figures | every notebook; figures show at most 16 sample images |
| "Open in Colab" badge in each notebook and in the README | first cell of all 13 notebooks, README header |
| Notebook 00 works from a fresh Colab session by cloning the repo | first cell of every notebook (clone fallback) + `src/config.py` (`MODE`, `find_drive_project`) |
| README sections: title, description, classes, dataset + subset, structure, run order, results, limitations, license | `README.md` |
| MIT LICENSE and a dataset-license note | `LICENSE`, `DATASET_LICENSE.md` |
| No secrets or personal paths | token read from Colab Secrets in notebook **12**; no credential anywhere else |
| Publish notebook that commits and pushes safely | notebook **12** |
