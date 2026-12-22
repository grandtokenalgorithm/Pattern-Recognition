"""Track D: does IRD (Iraq, dashcam) help the classical pipeline on the ORIGINAL folds?"""
import sys, time
sys.path.insert(0, "/downloads/build/proj")
import numpy as np, pandas as pd
from pathlib import Path
from src import config as C, experiment as EX
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score

OUT = Path("/downloads/build/track_d")
A = C.ARTIFACTS_DIR
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 95
t0 = time.time()

def fac():
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.12, max_leaf_nodes=31, max_bins=64,
                                          l2_regularization=1.0, early_stopping=False,
                                          random_state=C.RANDOM_STATE)

d128 = np.load(A / "features_v2_m00_train.npz", allow_pickle=True)
d64 = np.load(A / "features_v2_m00_s64_train.npz", allow_pickle=True)
X = np.hstack([d128["X"], d64["X"]]).astype(np.float32)
y = d128["y"]; f = d128["f"]; g = d128["g"]
meta = pd.read_csv(A / "metadata.csv").merge(pd.read_csv(C.SPLIT_CSV)[["crop_relpath", "split"]], on="crop_relpath")
country = meta[meta.split == "train"].reset_index(drop=True).country.to_numpy()
assert len(country) == len(y)
print(f"base train {X.shape}, folds {sorted(set(f))}")

t128 = np.load(OUT / "features_v2_m00_s128_trackD.npz", allow_pickle=True)
t64 = np.load(OUT / "features_v2_m00_s64_trackD.npz", allow_pickle=True)
XE = np.hstack([t128["X"], t64["X"]]).astype(np.float32)
yE = t128["y"]
print(f"IRD extra {XE.shape}, classes {pd.Series(yE).value_counts().to_dict()}")

rows = []
def run(tag, **kw):
    r = EX.grouped_cv(X, y, f, fac, name=tag, **kw)
    cls = list(r.classes)
    rec = recall_score(y, r.oof_prediction, average=None, labels=cls)
    acc_by_country = {c: round(float((r.oof_prediction[country == c] == y[country == c]).mean()), 4)
                      for c in sorted(set(country))}
    rows.append(dict(config=tag, cv_accuracy=round(r.accuracy, 4), cv_f1_macro=round(r.f1_macro, 4),
                     **{f"recall_{c}": round(v, 4) for c, v in zip(cls, rec)},
                     **{f"acc_{c}": v for c, v in acc_by_country.items()}))
    print(f"{tag}: {r.accuracy:.4f} / {r.f1_macro:.4f} | recalls " +
          ", ".join(f"{c} {v:.3f}" for c, v in zip(cls, rec)) + f" | per country {acc_by_country}", flush=True)
    EX.log_improvement("trackD", r, f"Track D: {tag} (margin 0, v2 128+64, HGB 120, grouped folds)")
    return r

if time.time() - t0 < budget:
    run("trackD_base_current_data")
if time.time() - t0 < budget:
    run("trackD_plus_IRD", extra_X=XE, extra_y=yE)

if rows:
    tab = pd.DataFrame(rows)
    p = OUT / "cv_table_trackD.csv"
    old = pd.read_csv(p) if p.exists() else None
    tab = pd.concat([old, tab], ignore_index=True).drop_duplicates(subset=["config"], keep="last") if old is not None else tab
    tab.to_csv(p, index=False)
    print(tab.to_string(index=False))
