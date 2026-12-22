# Road damage inspector (Streamlit)

Sliding-window damage detector on top of the project's **Track A** classifiers, with the
**No-damage gate** as a first stage. Everything runs locally; nothing is uploaded anywhere.

## Install and run

```bash
pip install -r requirements.txt -r app/requirements-app.txt
streamlit run app/streamlit_app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## What you need on your machine

| file | needed for | in the repo? |
| --- | --- | --- |
| `models/manifest.json` | the sidebar model list | yes |
| `models/hgb.joblib`, `models/rf.joblib`, `models/lr.joblib`, `models/knn.joblib` | the small Track A models | yes |
| `models/gate.joblib` | the No-damage gate | yes |
| `models/svm.joblib` (52 MB) | SVM as a selectable model | **no**, over the 50 MB limit |
| `models/ensemble.joblib` (54 MB) | the best model (soft vote) | **no**, over the 50 MB limit |
| `src/features_v2.py` | the feature extractor the models were trained on | yes |

If a model file is missing, the app says so in the sidebar and you can still use the others. The two
big ones are fetched on first use: the app downloads the file into `models/`, checks its SHA256
against the value recorded in `app/streamlit_app.py`, and only then loads it. Point
`RDD_MODEL_BASE_URL` at wherever you published them, and see `MODEL_HOSTING.md` for the publishing
steps. There is also a "Download them now" button in the sidebar.

**Feature extraction must match training exactly**, which is why the app imports
`src.features_v2.extract_features_v2` instead of re-implementing anything: same margin-0 crop, same
128 px and 64 px passes, concatenated to 2,380 dims.

## How the detection works

1. **Sliding windows** at the sizes you pick (default 192, 288, 384 px) with a stride you control.
2. **No-damage gate** (`models/gate.joblib`) on every window: a *separate binary* task that answers
   "is there damage in this window at all". Its threshold is a slider because its weak side is
   background recall (~19% of clean windows get through at 0.5).
3. **Classifier** on the windows that survive, giving class probabilities.
4. **Per-class NMS** to merge overlapping boxes.
5. **Draw** with the class, the long name and the probability, plus the measured time per frame.

## Two detector backends

| backend | when it runs | what it does |
| --- | --- | --- |
| **YOLO + classifier** | `track_c/**/best.pt` exists (or `models/yolo_best.pt`) | Track C YOLO finds the boxes, then the selected Track A classifier names each detected crop |
| **experimental sliding window** | no YOLO weights on the machine | windows over the frame, gate, classifier, NMS |

The mode label in the app always says which backend is actually running. The YOLO path is now **tested
for real**: with `track_c/runs/rdd_yolov8n/weights/best.pt` present, `find_yolo_weights` resolves exactly
that path, ultralytics loads it, and the four class names come back as `{0: D00, 1: D10, 2: D20, 3: D40}`.
Without the weights the app says so and falls back to the sliding window; it never pretends.

## Measured comparison on the same 30 validation images

| backend | boxes drawn | per image | touch damage (IoU >= 0.1) | tight (IoU >= 0.3) | false boxes | false per image |
| --- | --- | --- | --- | --- | --- | --- |
| experimental sliding window | 166 | 5.53 | 63 | 27 | 56 | **1.87** |
| **YOLO + classifier** | **52** | **1.73** | **43** | **41** | **6** | **0.20** |
| ceiling: ground-truth boxes + classifier | 58 | 1.93 | 58 | 58 | 0 | 0.00 |

Same 30 validation images, detector confidence 0.25, classifier floor 0.5. The YOLO backend cuts false
boxes by 9.4x (1.87 -> 0.20 per image) and its boxes are almost all tight (41 of 43), at the cost of
drawing fewer boxes than exist (52 vs 58): it misses some damage rather than inventing it. The third row
is not a detector, it is the annotated boxes used as a stand-in, showing what the naming stage does when
localisation is perfect (51 of 58 named correctly, 0.879).

One honest caveat visible in the examples: the classifier's probabilities are not calibrated. Many crops
come back at 0.98-1.00, so treat the number as a ranking, not as a real probability.

## Measured false-positive behaviour (validation only)

The classifier has no "none of these" class, so the app's real question is how often it fires on clean
asphalt. Measured on validation windows (2,094 background windows with zero IoU against every annotated
box, 1,200 damage windows):

| gate threshold | background windows rejected | damage windows kept |
| --- | --- | --- |
| 0.05 | 74.6% | 99.6% |
| 0.55 | 94.3% | 95.1% |
| **0.75 (default)** | **97.3%** | **92.2%** |
| 0.90 | 98.9% | 84.9% |

Gate ROC AUC on that task: 0.9905. End to end on 30 validation images at gate 0.75 and floor 0.5, of
166 drawn boxes 63 overlapped real damage (IoU >= 0.1), 27 of those tightly (IoU >= 0.3), and 56 sat on
clean asphalt — about 1.9 false boxes per image. A confidence floor does not fix that: 100% of the clean
windows that passed the gate still produced a box at 0.5 confidence, 84% at 0.7 and 70% at 0.9. A
minimum-window-support rule does help precision (support 2 takes false boxes from 1.87 to 1.07 per image)
but keeps only 10 of 27 real hits, so it is a control, not a default.

Cheap pre-filters were tested and rejected: a grey-std or Sobel-edge cut that rejects 5-10% of background
windows keeps only 11-66% of damage windows, and a dark-pixel-ratio cut rejects 5% while keeping 96%,
which is not worth a knob.

**So: use patch mode for what the model was trained for, and use the YOLO + classifier backend when the
weights are present.** The sliding window remains only as a fallback for machines without Track C weights,
and it is labelled experimental because of the numbers above.

## Honest limits, on screen

The models were trained and validated on RDD2022 (India, Japan, Czech Republic) and have **never**
been validated on Egyptian roads. Every box therefore shows its probability, and the app says so in
the "Read this before trusting a box" panel rather than implying certainty. The numbers quoted there
are the cross-validated ones from `models/manifest.json`; the project's frozen test-set evaluation is
never re-run by the app.

## Speed

Feature extraction dominates: roughly 25-35 ms per window on a laptop CPU, so a 1024x768 photo with
the default settings (about 40-60 windows) takes a couple of seconds. The app measures and shows the
real number for every run instead of guessing. To go faster: larger stride, fewer/smaller window
sizes, or a higher gate threshold so fewer windows reach the classifier.

## Smoke test (no UI)

```bash
python - <<'PY'
import sys, cv2, joblib
sys.path[:0] = [".", "app"]
from detect import detect_frame, draw
frame = cv2.imread("data/Japan/train/images/Japan_000006.jpg")
clf = joblib.load("models/hgb.joblib")
gate = joblib.load("models/gate.joblib")
dets, stats = detect_frame(frame, clf, gate)
print(stats)
cv2.imwrite("/tmp/annotated.jpg", draw(frame, dets))
PY
```

