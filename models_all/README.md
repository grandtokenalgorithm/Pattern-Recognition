# Every model this project produced

Road damage classification on RDD2022: four classes, **D00** longitudinal crack, **D10** transverse crack,
**D20** alligator crack, **D40** pothole.

This folder is a complete handover collection. It does not replace anything: the repo's own `models/`
folder and its `manifest.json` are untouched, and these are byte-identical copies (checksums in
`sha256.txt` and in `manifest.json`). Nothing was re-trained or re-exported.

Corrected 2026-12-19: the Track B test evaluation has now been run, so the numbers below are test numbers
wherever a test number exists. The earlier version of this file called the classical ensemble the best
model in the project and described Track B as validation-only. Both statements are now wrong and are fixed.

## The table

| model | file | size | task | the metric that matters |
|---|---|---:|---|---|
| `ensemble_softvote_priors` | `ensemble.joblib` (3 parts) | 53.5 MB | patch classification, 4 classes | **frozen test: 0.8228 accuracy / 0.8308 macro-F1** |
| `svm_rbf` | `svm.joblib` (3 parts) | 52.1 MB | patch classification, 4 classes | frozen test: 0.8207 / 0.8292 |
| `hgb_flip_tta` | `hgb.joblib` | 1.4 MB | patch classification, 4 classes | frozen test: 0.8182 / 0.8252 |
| `rf` | `rf.joblib` | 9.1 MB | patch classification, 4 classes | CV only: 0.7673 / 0.7766 |
| `knn` | `knn.joblib` | 3.4 MB | patch classification, 4 classes | CV only: 0.7537 / 0.7593 |
| `lr` | `lr.joblib` | 0.1 MB | patch classification, 4 classes | CV only: 0.7208 / 0.7276 |
| `gate` | `gate.joblib` | 0.8 MB | binary: damage vs no damage | CV: 0.9167 accuracy / 0.9049 macro-F1 |
| `b0_final_m20_focal` | `b0_final_m20_focal.pt` | 16.3 MB | patch classification, 4 classes (CNN) | validation 0.8514 / 0.8552; **test 0.8177 / 0.8235** |
| `resnet50_final` | `resnet50_final.pt` | 94.4 MB | patch classification, second CNN backbone | validation macro-F1 0.8287 standalone; **inside the Track B ensemble: test 0.8360 / 0.8435** |
| `yolov8n_rdd` | `yolo.pt` | 6.5 MB | object detection in a photo or frame | validation mAP50 0.4408, mAP50-95 0.1805 |

Track A is the classical stack (rows 1 to 7), Track B the fine-tuned CNNs (rows 8 and 9), Track C the
detector (row 10). Every test number above comes from a single evaluation on the frozen split of 1,969
patches from 1,102 source images, logged in `results/tables/test_evaluation_log.csv`.

**Finding the detector:** the YOLO model is the file `yolo.pt`. In the repo it lives at
`track_c/runs/rdd_yolov8n/weights/best.pt`, which is Ultralytics' default checkpoint name; this handoff
copy is renamed `yolo.pt` and its bytes are identical (sha256
`23826eaeb1f1937a9a5603f7d2f3c381915c854445355290aba53adb517ec1e9`, the same checksum as the repo file).
The three `.pt` files in the folder are `b0_final_m20_focal.pt` (Track B EfficientNet-B0),
`resnet50_final.pt` (Track B ResNet50) and `yolo.pt` (Track C YOLOv8n).

## Where the project actually stands

**Best packaged classical pipeline: `ensemble.joblib`, test 0.8228 accuracy / 0.8308 macro-F1.**
It is a shipped artifact, it loads in one line, and it is the model the app uses.

**Best observed test point estimate in the project: the Track B ensemble, 0.8360 accuracy / 0.8435
macro-F1**, which is +0.0132 accuracy and +0.0127 macro-F1 over Track A. That is the highest number
anything in this project has reached on the frozen test split. It is **not a statistically significant
win**: McNemar against the Track A ensemble on the same 1,969 patches gives 165 patches where only Track B
is right and 139 where only Track A is right, p = 0.1515. At this test size the two are not separable, so
the honest statement is "best observed point estimate, inside the noise", not "Track B beats Track A".

The Track B finalists on test, for completeness:

| finalist | test accuracy | 95% CI | test macro-F1 | 95% CI | McNemar vs Track A |
|---|---:|---|---:|---|---|
| B0 + ResNet50 soft vote, flip TTA | **0.8360** | [0.8188, 0.8519] | **0.8435** | [0.8255, 0.8603] | p = 0.1515 |
| SVM RBF on B0 embeddings | 0.8324 | [0.8144, 0.8498] | 0.8399 | [0.8211, 0.8562] | p = 0.2794 |
| EfficientNet-B0 + flip TTA | 0.8177 | [0.8007, 0.8342] | 0.8235 | [0.8050, 0.8411] | p = 0.6161 |

The confidence intervals overlap Track A's heavily, which is the same thing the McNemar test says.

## Which one to use for what

**A single patch, already cropped to a damage box, and you want the shipped model: `ensemble.joblib`.**
It is the best packaged classical pipeline: 0.8228 test accuracy, 0.8308 macro-F1, one line to load. For a
second opinion `svm.joblib` (0.8207) and `hgb.joblib` (0.8182) are within noise of it.

**A single patch, and you are willing to run two CNNs to chase the last point: the Track B ensemble.**
It scored 0.8360 / 0.8435 on test, the best point estimate here, but it needs both checkpoints, two
forward passes each, and it is not significantly better than the classical pipeline. There is **no
standalone ensemble artifact in this folder**; see "How to reproduce the Track B ensemble" below.

**A whole photo or video frame: use `yolo.pt` for localisation.**
The four-class models classify patches, not scenes, and they have no "nothing here" class, so pointing
them at a whole frame finds damage in empty road. The detector's own numbers are detection numbers and
stand in a separate column of their own: mAP50 0.4408, mAP50-95 0.1805.

**"Is there any damage in this window at all?": use `gate.joblib`.**
It is a binary no-damage gate built from background windows. In the app it runs before the four-class
model so clean road can be rejected instead of being labelled D00.

**Do not use `rf`, `knn` or `lr` for anything but a baseline.** They were never test finalists.

## How to load them

The classical models expect one feature vector per patch, 2,380 numbers, built by the project's own code:

```python
import sys, joblib, numpy as np
sys.path.insert(0, "RoadDamage_PR")            # the repo, for src.features_v2
from src.features_v2 import extract_from_path_v2

x128 = extract_from_path_v2("patch.jpg", size=128, mode="squash")   # 1,910 dims
x64  = extract_from_path_v2("patch.jpg", size=64,  mode="squash")   #   470 dims
X = np.hstack([x128, x64])[None, :]                                  # 2,380 dims

model = joblib.load("models_all/ensemble.joblib")
label = model.predict(X)[0]                     # 'D00' | 'D10' | 'D20' | 'D40'
proba = model.predict_proba(X)[0]               # same class order as model.classes_
```

`knn.joblib` pickles a class from `src.models`, so it needs the repo on `sys.path` too; the others load
standalone as long as `joblib` and `scikit-learn` are installed.

The gate takes the same style of feature vector from its own gate feature set:

```python
gate = joblib.load("models_all/gate.joblib")
is_damage = bool(gate.predict(X_gate)[0])       # 0 = no damage, 1 = damage
```

Track B, the fine-tuned EfficientNet-B0:

```python
import torch, timm
from torchvision import transforms
from PIL import Image

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=4, drop_rate=0.2)
model.load_state_dict(torch.load("models_all/b0_final_m20_focal.pt", map_location="cpu"))
model.eval()

tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
x = tf(Image.open("patch.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    p = torch.softmax(model(x), dim=1)          # flip TTA: average with model(torch.flip(x, [3]))
classes = ["D00", "D10", "D20", "D40"]
```

Track C, the detector:

```python
from ultralytics import YOLO
det = YOLO("models_all/yolo.pt")
results = det.predict("photo.jpg", conf=0.25)
for box in results[0].boxes:
    print(int(box.cls), float(box.conf), box.xyxy.tolist())
```

## How to reproduce the Track B ensemble

No ensemble checkpoint is shipped, because the ensemble was never saved as an artifact: it is a soft vote
over two models that are both in this folder. To reproduce it, load both checkpoints exactly as above and:

1. Crop the patch at context margin 0.20, resize to 224 px, ImageNet-normalise.
2. Run a clean forward pass and a horizontally flipped pass through **each** model.
3. Average the clean and flipped softmax for each model (flip TTA), giving `p_b0` and `p_r50`.
4. Combine `0.7 * p_b0 + 0.3 * p_r50`; the weight 0.7 was chosen on the validation split, not on test.
5. Take the argmax over the class order `["D00", "D10", "D20", "D40"]`.

That reproduces 0.8360 accuracy / 0.8435 macro-F1 on the frozen test split, to within float noise.

## The two chunked files

Drive transfers in this environment cap at 25 MiB per file, so the two models over that size are stored as
three byte-exact parts. Reassemble and verify:

```bash
cat ensemble.joblib.part-00 ensemble.joblib.part-01 ensemble.joblib.part-02 > ensemble.joblib
cat svm.joblib.part-00 svm.joblib.part-01 svm.joblib.part-02 > svm.joblib
sha256sum ensemble.joblib svm.joblib     # compare with sha256.txt
```

Expected: `ensemble.joblib` 92a43d603104cc59255fcc486c429466b168b52d1a1b8838871500cec0b4d46f,
`svm.joblib` 7ea233e4de17f4025a477c270915b62fd1ed66a8fc1961939dcebdd2919f54a1.

## The honest caveats

- **Every model here was trained and validated on RDD2022 only** (Japan, India, Czech). They have never
  been validated on another road network, another camera, or another country. A photo from a phone in a
  city this data does not cover should be treated as untested, not as validated.
- **The four-class models have no "none of these" class.** On clean windows they still return a label:
  100% / 84% / 70% of clean windows got a box at confidence 0.5 / 0.7 / 0.9. That is why the gate exists
  and why whole-frame use should go through the detector.
- **Track B's best result is not a proven win.** 0.8360 / 0.8435 is the highest test point estimate in the
  project, +0.0132 accuracy over Track A, but McNemar p = 0.1515 on 1,969 patches. Do not report it as
  beating Track A; report it as the best observed point estimate with overlapping confidence intervals.
- **The detector's mAP is modest, and it has not been measured as part of a full pipeline.** mAP50 0.4408
  is a small YOLOv8n on a hard dataset. The one measurement of detector plus classifier on 30 clean
  validation images produced 0.20 boxes per image against 1.87 for the sliding-window fallback, but the
  best-looking row in that table used ground-truth boxes standing in for the detector, which is a naming
  ceiling, not an end-to-end result. Do not quote it as the best measured configuration.
- **The gate's 0.9167 is on background windows**, not on the four damage classes, so it is not comparable
  to the classifier's accuracy.

## Provenance

- Data: RDD2022, four classes, grouped split by source image, frozen test split of 1,969 patches from
  1,102 images that no model selection ever touched.
- The frozen test log: `results/tables/test_evaluation_log.csv`, three Track A rows and three Track B rows.
- Track B's own outputs: `track_b/metrics/b4_summary.json`, `b4_finalists.csv`, `b4_mcnemar_vs_trackA.csv`.
- The phase-2 report: `results/REPORT_phase2.md`. The detector's numbers are in the Track C notebook.
- Full per-model details, including sha256 for every file: `manifest.json` in this folder.
