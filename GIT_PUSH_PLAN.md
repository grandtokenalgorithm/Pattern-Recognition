# Pushing this repository to GitHub

Repository: `grandtokenalgorithm/Pattern-Recognition`, owned by `grandtokenalgorithm`.
Hassan pushes from the separate collaborator account `hassanmostafa7sn`, which has write
access. The repository links and Colab badges use the owner account, not the push account.
The repository already exists; do not create a duplicate under the collaborator account.

The token stays only in Colab Secrets under `GITHUB_TOKEN`. Use notebook 12 for publishing;
it passes the secret to a temporary credential helper, keeps the remote plain, checks push
permission and verifies the result. Never put the token in a URL, file, command output, or
`.git/config`. Remove the Colab secret and revoke/delete the token after the push.

Nothing in this file has been run. It is the command list to run yourself.

## 0. Once, before the first commit

    cd ~/RoadDamage_PR
    git init -b main
    git config user.name "Hassan Mostafa"
    git config user.email "<Hassan's GitHub-associated email>"

Keep the heavy working data out of git. `.gitignore` already covers `data/`, `artifacts/models/` and
the feature cache; add the rest of the binary material that lives in this Drive folder:

    cat >> .gitignore <<'EOF'

# handover copies and working data, not source
models_all/
track_b/crops/
track_b/checkpoints/
track_b/embeddings/
track_d/track_d_crops.zip
track_d/*.npz
track_c/runs/**/weights/last.pt
models/ensemble.joblib
models/svm.joblib
*.part
EOF

`models/ensemble.joblib` and `models/svm.joblib` stay out of git on purpose: the app downloads them
on first start (see `MODEL_HOSTING.md`). `track_c/runs/rdd_yolov8n/weights/best.pt` (6.5 MB) is fine
to commit and is the detector the app looks for.

## 1. Commits, smallest useful unit first

Code first, then notebooks in order, then results, then the app, then the docs.

    git add src/
    git commit -m "src: config, RDD2022 download, data utils, features v1/v2, grouped split, models, evaluate, viz, inference"

    git add notebooks/00_setup_and_data_download.ipynb notebooks/01_eda_and_cleaning.ipynb
    git commit -m "notebooks 00-01: setup, resumable RDD2022 download, EDA and cleaning"

    git add notebooks/02_crop_and_split.ipynb notebooks/03_preprocessing_and_feature_extraction.ipynb
    git commit -m "notebooks 02-03: crops, grouped split, preprocessing and the 1,839-dim features"

    git add notebooks/04_class_imbalance.ipynb notebooks/05_kmeans_clustering.ipynb
    git commit -m "notebooks 04-05: class-imbalance study, K-Means from scratch with k selection"

    git add notebooks/06_knn.ipynb notebooks/07_svm.ipynb
    git commit -m "notebooks 06-07: KNN from scratch checked against sklearn, SVM grid search"

    git add notebooks/08_additional_classifiers.ipynb notebooks/09_evaluation_and_comparison.ipynb
    git commit -m "notebooks 08-09: model zoo, metrics, confusion matrices, test comparison"

    git add notebooks/10_inference_demo.ipynb notebooks/11_severity_estimation.ipynb
    git commit -m "notebooks 10-11: inference demo and the severity heuristic"

    git add notebooks/12_publish_to_github.ipynb notebooks/13_error_analysis.ipynb
    git commit -m "notebooks 12-13: publish helper and error analysis"

    git add notebooks/16_phase2_improvements.ipynb
    git commit -m "notebook 16: phase-2 improvements (margin, multi-scale, specialist, stacking, gate, test evaluation)"

    git add notebooks/17_track_b_cnn_colab.ipynb notebooks/18_track_c_yolo_colab.ipynb notebooks/19_track_b_test_eval_colab.ipynb
    git commit -m "notebooks 17-19: CNN extension (Colab GPU) and the YOLO detector"

    git add results/tables/
    git commit -m "results: every table and the phase-2 report"

    git add results/figures/
    git commit -m "results: figures"

    git add track_b/metrics/ track_b/README.md 2>/dev/null || git add track_b/metrics/
    git commit -m "track_b: CNN metrics, finalists, McNemar table"

    git add track_c/dataset/ track_c/metrics/ track_c/runs/rdd_yolov8n/weights/best.pt track_c/runs/rdd_yolov8n/results.csv track_c/runs/rdd_yolov8n/args.yaml
    git commit -m "track_c: YOLO dataset lists, validation metrics and the trained detector"

    git add track_d/
    git commit -m "track_d: the rejected IRD experiment (code, CV table, metadata)"

    git add app/ models/manifest.json models/hgb.joblib models/rf.joblib models/knn.joblib models/lr.joblib models/gate.joblib
    git commit -m "app: Streamlit inspector, detector backend, model manifest and the small Track A models"

    git add README.md REQUIREMENTS_CHECKLIST.md DATASET_LICENSE.md LICENSE requirements.txt .gitignore MODEL_HOSTING.md GIT_PUSH_PLAN.md
    git commit -m "docs: README with the phase-2 status, requirements checklist, licences, model hosting and push plan"

Check the size of what you are about to push before the first push:

    git ls-files -z | xargs -0 du -h | sort -h | tail -20
    git count-objects -vH

Nothing should be over 50 MB. If something is, add it to `.gitignore` and `git rm --cached` it before
pushing.

## 2. Push from Colab

Use `notebooks/12_publish_to_github.ipynb`. The repository already exists at
`https://github.com/grandtokenalgorithm/Pattern-Recognition.git`. The notebook sets `origin` to
that plain URL, verifies the token has `permissions.push == true`, and uses a one-time credential
helper that reads `GITHUB_TOKEN` from Colab Secrets at push time. It does not save credentials in
`.git/config` or the remote URL. Do not push with a token pasted into a URL, terminal command, or file.

The notebook refuses staged files over 50 MB before committing. If a push fails, check that the
classic token has `repo` scope, the collaborator account retains write access, and the branch is not
protected. Do not put token-bearing error output into a report.

## 3. After the push

- Open a Colab badge and confirm it points to the repository owned by `grandtokenalgorithm`.
- Notebook 12 compares the local Git commit list with the GitHub API commit list and checks that
  `.git/config` contains no token before reporting success.
- Revoke/delete the classic token and remove the Colab Secret `GITHUB_TOKEN` once the push is done.
