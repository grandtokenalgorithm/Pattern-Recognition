# Fitted models

The two Track A artifacts the site reports on. They are the files that produced the
numbers in `results/tables/20_test_finalists.csv`; nothing here was retrained.

| file | size | sha256 |
|---|---|---|
| `svm.joblib` | 52106443 bytes (52.1 MB) | `7ea233e4de17f4025a477c270915b62fd1ed66a8fc1961939dcebdd2919f54a1` |
| `ensemble.joblib` | 53522698 bytes (53.5 MB) | `92a43d603104cc59255fcc486c429466b168b52d1a1b8838871500cec0b4d46f` |

- `svm.joblib` — `Pipeline(StandardScaler, MarginSoftmax(SVC(kernel="rbf", C=10)))` on the
  2,380-dim descriptor. Test accuracy 0.8207, macro-F1 0.8292.
- `ensemble.joblib` — `SoftVote`, 0.7 x HistGradientBoosting + 0.3 x the SVM above, with
  per-class multipliers [1.05, 1.20, 1.00, 1.00]. Test accuracy 0.8228, macro-F1 0.8308.

Both unpickle with `src/ensemble.py` (the `MarginSoftmax` and `SoftVote` classes).
Load them with `joblib.load("road-damage-models/ensemble.joblib")` and feed the vector from
`src.features_v2.extract_features_v2` at 128 px and 64 px, concatenated: 2,380 dims.

These are the artifacts the hosted endpoint serves; they are committed here so the models
live with the project rather than in a second repository.
