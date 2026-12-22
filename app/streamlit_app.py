"""Road-damage inspector — Streamlit app (Track A models, with the no-damage gate).

Run it on your own machine:

    pip install -r app/requirements-app.txt
    streamlit run app/streamlit_app.py

What it does: you give it a photo or a video, it slides a window over the frame, asks the
No-damage gate whether each window contains damage at all, runs the four-class classifier on the
windows that survive, merges overlapping boxes with NMS, and draws the boxes with the class name
and the model's probability.

Honest framing, deliberately visible in the UI: the models were trained and validated on RDD2022
(India, Japan, Czech Republic) and have **never** been validated on Egyptian roads, so the output is
unvalidated on his own photos. Every box therefore carries its confidence, and the app says so on
screen rather than implying certainty.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(APP_DIR))

from detect import (CLASSES, CLASS_LONG, Detection, detect_frame, draw, load_manifest,  # noqa: E402
                    model_path, summarise)
from detector_backend import (YoloBackend, classify_boxes, describe_backend,  # noqa: E402
                              find_yolo_weights)

st.set_page_config(page_title="Road damage inspector", layout="wide")

# --------------------------------------------------------------------------- models
@st.cache_resource(show_spinner=False)
def load_model(path_str: str, mtime: float):
    import joblib
    return joblib.load(path_str)

# --------------------------------------------------------------------------- hosted models
# The two strongest models are over the 50 MB git limit, so they are not in the repository. On first
# start the app fetches whichever of them you pick and verifies its SHA256 before loading it.
# Publish them once as MODEL_HOSTING.md describes, then either leave the default below or point
# RDD_MODEL_BASE_URL at the folder or release that holds the two files.
MODEL_BASE_URL = os.environ.get(
    "RDD_MODEL_BASE_URL",
    "https://huggingface.co/hassanmostafa7sn/roaddamage-models/resolve/main",
)

# The same values as models_all/sha256.txt. A download is rejected unless the bytes match.
RECORDED_SHA256 = {
    "ensemble.joblib": "92a43d603104cc59255fcc486c429466b168b52d1a1b8838871500cec0b4d46f",
    "svm.joblib": "7ea233e4de17f4025a477c270915b62fd1ed66a8fc1961939dcebdd2919f54a1",
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_model(target: Path, expected: str) -> str:
    """Make sure `target` exists and matches `expected`; download it from MODEL_BASE_URL if not.

    The bytes land in a .part file and only move into place after the SHA256 check, so an
    interrupted or corrupted download can never leave a broken model behind. Returns a one-line
    status message and raises RuntimeError with a readable explanation on any failure.
    """
    if target.exists():
        got = sha256_of(target)
        if expected and got != expected:
            raise RuntimeError(
                f"{target.name} is already here but its SHA256 is {got[:12]}..., not the recorded "
                f"{expected[:12]}... Delete the file and restart the app to download it again."
            )
        return f"{target.name} already present, SHA256 verified"

    url = f"{MODEL_BASE_URL.rstrip('/')}/{target.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as fh:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                fh.write(block)
        got = sha256_of(part)
        if expected and got != expected:
            raise RuntimeError(
                f"downloaded {target.name} from {url} has SHA256 {got[:12]}..., expected "
                f"{expected[:12]}... The download was discarded."
            )
        part.replace(target)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"could not download {target.name} from {url} ({exc}). Publish the models as "
            "MODEL_HOSTING.md describes, or set RDD_MODEL_BASE_URL, or copy the file into models/."
        ) from exc
    finally:
        if part.exists():
            part.unlink()
    return f"{target.name} downloaded and SHA256 verified"


manifest = load_manifest(REPO_ROOT)
# The gate is a binary model and must never appear as a four-class classifier in the picker.
entries = [e for e in manifest.get("models", []) if e["name"] != "gate_nodamage"]

st.title("Road damage inspector")
st.caption(
    "Sliding-window detector on top of the project's four-class classifiers. "
    "Track A models are the deliverable; the gate is a separate binary stage."
)

with st.expander("Read this before trusting a box", expanded=False):
    st.markdown(
        """
**The models were trained and validated on RDD2022 (India, Japan and the Czech Republic only).**
They have never been validated on Egyptian roads, so on your own photos the output is
*unvalidated*: every box shows its probability for exactly that reason.

What the numbers mean: the four-class model reaches **82.3% accuracy / 0.831 macro-F1** on the
project's frozen test split, and the No-damage gate reaches **91.7% accuracy** on its own separate
task. Those are different tasks and are not comparable to each other.

The gate's weak side is background recall: at a 0.5 threshold about 19% of clean windows still reach
the classifier. Measured end to end on 30 validation images (gate 0.75, floor 0.5): of 166 drawn boxes,
63 overlapped real damage (IoU >= 0.1), 27 of those tightly (IoU >= 0.3), and **56 sat on completely
clean asphalt** — about 1.9 false boxes per image. The four-class model has no "none of these" class, so
its probability on a clean window is not a detection score: 100% of the clean windows that got through
the gate still produced a box at 0.5 confidence, and 70% still did at 0.9. A confidence floor therefore
does not fix this; the gate threshold and the window-support rule are the levers that do, and both cost
recall.

**With Track C weights present** the detector mode runs YOLO for localisation and then the classifier
names each box. Measured on the same 30 validation images, that path draws 52 boxes instead of 166, cuts
false boxes from 1.87 to **0.20 per image**, and its boxes are nearly all tight (41 of 43 at IoU >= 0.3).
Without the weights it falls back to the sliding window and says so in the mode label.

One more caveat: the classifier's probabilities are not calibrated. Many crops come back at 0.98-1.00, so
read the number as a ranking, not as a real probability.
        """
    )

if not entries:
    st.error(
        "models/manifest.json is missing or empty. Run the project's notebooks (or copy the saved "
        "models into models/) before starting the app."
    )
    st.stop()

model_names = [e["name"] for e in entries]
by_name = {e["name"]: e for e in entries}

# --------------------------------------------------------------------------- sidebar
st.sidebar.header("Models")
# Default to the best model that is actually on this machine: the two strongest are over the 50 MB
# git limit, so on a fresh clone they are absent and defaulting to them would be a dead end.
def _present(e):
    return (REPO_ROOT / e["file"]).exists()

default_index = 0
for i, e in enumerate(entries):
    if e["name"] == "ensemble" and _present(e):
        default_index = i
        break
else:
    for i, e in enumerate(entries):
        if _present(e):
            default_index = i
            break
selected_name = st.sidebar.selectbox("Classifier", model_names, index=default_index)
entry = by_name[selected_name]

ms = entry.get("inference_ms_per_patch")
cv_acc, cv_f1 = entry.get("cv_accuracy"), entry.get("cv_f1_macro")
cols = st.sidebar.columns(2)
cols[0].metric("CV accuracy", f"{cv_acc:.4f}" if cv_acc else "n/a")
cols[1].metric("CV macro-F1", f"{cv_f1:.4f}" if cv_f1 else "n/a")
if ms is not None:
    st.sidebar.caption(f"Classifier inference: **{ms:.2f} ms per window** (measured when saved)")
if entry.get("hosted_externally"):
    st.sidebar.caption("This model is larger than 50 MB, so it is not in the git repo (hosted externally).")

classifier_file = model_path(REPO_ROOT, entry)
classifier = None
hosted_sha = RECORDED_SHA256.get(classifier_file.name)

# First start on a fresh clone: fetch the hosted model if it is the one you picked.
if hosted_sha and not classifier_file.exists():
    with st.sidebar:
        with st.spinner(f"Downloading {classifier_file.name} (over 50 MB, once)"):
            try:
                st.caption(ensure_model(classifier_file, hosted_sha))
            except RuntimeError as exc:
                st.error(str(exc))

if classifier_file.exists():
    try:
        classifier = load_model(str(classifier_file), classifier_file.stat().st_mtime)
    except Exception as exc:  # a half-downloaded file, an old sklearn, etc.
        st.sidebar.error(f"Could not load {classifier_file.name}: {exc}")
elif hosted_sha:
    st.sidebar.warning(
        f"**{classifier_file.name} is not on this machine yet.** It is over 50 MB, so the repository "
        "does not carry it; the app fetches it on first use. If the download failed, see "
        "MODEL_HOSTING.md, set RDD_MODEL_BASE_URL, or copy the file into `models/`."
    )
else:
    st.sidebar.warning(
        f"**{classifier_file.name} is not on this machine.** Copy it into `models/`, or pick a "
        "smaller model (hgb, rf, lr, knn) from the list above — they are committed and load instantly."
    )

st.sidebar.header("Hosted models")
_missing_hosted = [n for n in RECORDED_SHA256 if not (REPO_ROOT / "models" / n).exists()]
if _missing_hosted:
    st.sidebar.caption("Over 50 MB, so not in the repo: " + ", ".join(_missing_hosted))
    if st.sidebar.button("Download them now"):
        for _name in _missing_hosted:
            with st.sidebar:
                with st.spinner(f"Downloading {_name}"):
                    try:
                        st.caption(ensure_model(REPO_ROOT / "models" / _name, RECORDED_SHA256[_name]))
                    except RuntimeError as exc:
                        st.error(str(exc))
else:
    st.sidebar.caption("Both over-50 MB models are present, SHA256 verified.")

st.sidebar.header("Detection settings")
gate_threshold = st.sidebar.slider(
    "No-damage gate threshold", 0.05, 0.95, 0.75, 0.05,
    help="A window is kept only if the gate says 'damage' with at least this probability. On validation "
         "0.75 rejects 97.3% of clean windows and keeps 92.2% of damage windows; 0.55 rejects 94.3% and "
         "keeps 95.1%.",
)
conf_threshold = st.sidebar.slider(
    "Minimum box confidence", 0.0, 0.9, 0.40, 0.05,
    help="Classifier probability a surviving window needs before it becomes a box.",
)
min_support = st.sidebar.slider("Minimum window support", 1, 5, 1, 1,
                                help="A box must be backed by at least this many overlapping windows of "
                                     "the same class. On validation support 2 halves the fully false boxes "
                                     "(1.87 -> 1.07 per image) but keeps only 10 of 27 real hits, so it "
                                     "trades recall for precision. Default is off.")
max_boxes = st.sidebar.slider("Max boxes shown", 1, 20, 6, 1,
                              help="The strongest N boxes after NMS. A sliding window over plain "
                                   "asphalt produces many overlapping candidates; the cap keeps the "
                                   "picture readable. It never hides the total, which is shown below.")
nms_iou = st.sidebar.slider("NMS overlap", 0.1, 0.9, 0.20, 0.05,
                            help="Boxes overlapping more than this are merged.")
window_sizes = st.sidebar.multiselect("Window sizes (px)", [128, 192, 288, 384, 512], default=[128, 192, 288])
stride_ratio = st.sidebar.slider("Stride (fraction of window)", 0.25, 1.0, 0.5, 0.05,
                                 help="Smaller stride = more windows = slower but finer coverage.")
max_windows = st.sidebar.number_input("Max windows per frame", 20, 2000, 400, 20)

gate_file = REPO_ROOT / "models" / "gate.joblib"
gate = None
if gate_file.exists():
    gate = load_model(str(gate_file), gate_file.stat().st_mtime)
    st.sidebar.caption("No-damage gate: loaded")
else:
    st.sidebar.caption("No-damage gate: **not found** (models/gate.joblib) — every window goes to the classifier")

st.sidebar.header("Detector")
yolo_weights = find_yolo_weights(REPO_ROOT)
st.sidebar.caption(describe_backend(yolo_weights))
yolo_backend = None
if yolo_weights is not None:
    if st.sidebar.checkbox("Load the YOLO detector", value=True,
                           help="Track C weights found on this machine. Detection is done by YOLO and each "
                                "detected crop is then named by the selected classifier."):
        try:
            yolo_backend = YoloBackend(yolo_weights)
            st.sidebar.caption(f"YOLO loaded from {yolo_weights.relative_to(REPO_ROOT)}")
        except Exception as exc:
            st.sidebar.error(f"Could not load the YOLO backend: {exc}")
else:
    st.sidebar.info(
        "No Track C weights on this machine, so detector mode falls back to the experimental sliding "
        "window. Run notebooks/18_track_c_yolo_colab.ipynb on a GPU, then copy best.pt into "
        "track_c/runs/.../weights/ to enable the YOLO path."
    )

st.sidebar.header("Compare")
compare_name = st.sidebar.selectbox(
    "Second model (optional)", ["none"] + [n for n in model_names if n != selected_name]
)

compare_model = None
if compare_name != "none":
    cfile = model_path(REPO_ROOT, by_name[compare_name])
    if cfile.exists():
        compare_model = load_model(str(cfile), cfile.stat().st_mtime)
    else:
        st.sidebar.warning(f"{cfile.name} is not on this machine, so the comparison is unavailable.")

# --------------------------------------------------------------------------- helpers
def run(frame_bgr, model):
    return detect_frame(
        frame_bgr, model, gate, class_names=CLASSES, gate_threshold=gate_threshold,
        sizes=tuple(window_sizes) or (192,), stride_ratio=stride_ratio, max_windows=int(max_windows),
        conf_threshold=conf_threshold, nms_iou=nms_iou, max_boxes=int(max_boxes),
        min_support=int(min_support),
    )


def show_result(frame_bgr, detections, stats, caption):
    st.image(cv2.cvtColor(draw(frame_bgr, detections), cv2.COLOR_BGR2RGB), caption=caption,
             use_container_width=True)
    counts = summarise(detections)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Boxes shown", len(detections))
    c2.metric("Boxes found", stats["boxes_after_nms"])
    c3.metric("Windows / gate", f"{stats['windows']} / {stats['survived_gate']}")
    c4.metric("Time / frame", f"{stats['total_ms']/1000:.2f} s")
    if counts:
        st.write(" · ".join(f"**{k}** {CLASS_LONG.get(k, '')}: {v}" for k, v in sorted(counts.items())))
    with st.expander("Timing breakdown"):
        st.write(
            f"feature extraction {stats['feature_ms']:.0f} ms · gate {stats['gate_ms']:.0f} ms · "
            f"classifier {stats['classifier_ms']:.0f} ms · {stats['windows']} windows, "
            f"{stats['boxes_before_nms']} boxes before NMS, {stats['boxes_after_nms']} after"
        )


# --------------------------------------------------------------------------- input
detector_label = ("Detector: YOLO + classifier" if yolo_backend is not None
                  else "Detector: experimental sliding window (no Track C weights)")
mode = st.radio(
    "Mode",
    ["Classify one patch (what the model was trained for)", detector_label],
    index=0,
)
st.subheader("1 · Give it a photo or a video")
uploaded = st.file_uploader("Image (jpg/png) or video (mp4/mov/avi)", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])

if uploaded is None:
    st.info("Upload a file to start. Nothing is uploaded anywhere: the app runs entirely on your machine.")
    st.stop()

is_video = uploaded.name.lower().endswith(("mp4", "mov", "avi"))

# --------------------------------------------------------------------------- image
if not is_video:
    data = np.frombuffer(uploaded.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not read that image.")
        st.stop()

    st.caption(f"Image {frame.shape[1]}x{frame.shape[0]} px")

    if classifier is None:
        st.warning("Pick a model that is present on this machine (the sidebar explains which).")
        st.stop()

    patch_mode = mode.startswith("Classify one patch")
    if st.button("Classify" if patch_mode else "Detect damage", type="primary"):
        if patch_mode:
            from detect import window_features
            with st.spinner("Classifying the image as a single patch…"):
                t0 = time.perf_counter()
                proba = classifier.predict_proba(window_features(frame)[None, :])[0]
                elapsed = (time.perf_counter() - t0) * 1000
            order = np.argsort(proba)[::-1]
            st.subheader("Result")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            top = CLASSES[order[0]]
            st.metric("Predicted class", f"{top} · {CLASS_LONG.get(top, '')}",
                      f"{proba[order[0]]:.3f} probability")
            st.table(pd.DataFrame({"class": [CLASSES[i] for i in order],
                                   "description": [CLASS_LONG.get(CLASSES[i], "") for i in order],
                                   "probability": [round(float(proba[i]), 4) for i in order]}))
            st.caption(
                f"One patch, {elapsed:.0f} ms. This is the task the classifier was trained for: a crop "
                "that is mostly one damage type. A whole photo containing several damages, or none, is "
                "not that task — use the detector mode or Track C for that."
            )
            st.stop()
        if yolo_backend is not None:
            with st.spinner("YOLO is finding boxes, then the classifier is naming each one…"):
                t0 = time.perf_counter()
                boxes = yolo_backend.detect(frame, conf=conf_threshold)
                detections = classify_boxes(frame, boxes, classifier)
                elapsed = (time.perf_counter() - t0) * 1000
            stats = {"windows": len(boxes), "survived_gate": len(boxes),
                     "boxes_before_nms": len(boxes), "boxes_after_nms": len(detections),
                     "feature_ms": elapsed, "gate_ms": 0.0, "classifier_ms": 0.0, "total_ms": elapsed,
                     "backend": "yolo"}
            st.caption(f"Backend: YOLO + classifier ({len(boxes)} detected boxes, {elapsed:.0f} ms)")
        else:
            with st.spinner("Running the gate and the classifier over the sliding windows…"):
                detections, stats = run(frame, classifier)
            st.caption("Backend: experimental sliding window (no Track C weights on this machine)")

        st.subheader("2 · Result")
        show_result(frame, detections, stats, f"{selected_name} · gate {gate_threshold:.2f}")

        if compare_model is not None:
            st.subheader("3 · Side by side")
            with st.spinner(f"Running {compare_name}…"):
                det_b, stats_b = run(frame, compare_model)
            left, right = st.columns(2)
            with left:
                show_result(frame, detections, stats, f"{selected_name}")
            with right:
                show_result(frame, det_b, stats_b, f"{compare_name}")
            st.caption(
                "Same windows, same gate, same thresholds — only the classifier differs. "
                "Timing differences are mostly the model; window count is identical."
            )

        st.download_button(
            "Download the annotated image",
            data=cv2.imencode(".png", draw(frame, detections))[1].tobytes(),
            file_name=f"detected_{Path(uploaded.name).stem}.png",
            mime="image/png",
        )

# --------------------------------------------------------------------------- video
else:
    tmp = Path("/tmp") / f"app_input_{uploaded.name}"
    tmp.write_bytes(uploaded.read())
    cap = cv2.VideoCapture(str(tmp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    st.caption(f"Video: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} px, "
               f"{n_frames} frames at {fps:.0f} fps")

    max_frames = st.slider("Frames to process", 10, max(10, min(n_frames, 600)), min(120, max(10, n_frames)), 10)
    frame_skip = st.slider("Process every Nth frame", 1, 10, 1)

    if classifier is None:
        st.warning("Pick a model that is present on this machine (the sidebar explains which).")
        cap.release()
        st.stop()

    if st.button("Process the video", type="primary"):
        writer_path = Path("/tmp") / f"annotated_{Path(uploaded.name).stem}.mp4"
        writer = None
        times, processed = [], 0
        progress = st.progress(0.0, text="Processing…")
        preview = st.empty()
        idx = 0
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_skip == 0:
                detections, stats = run(frame, classifier)
                times.append(stats["total_ms"])
                out = draw(frame, detections)
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(out)
                processed += 1
                if processed % 5 == 0 or processed == 1:
                    preview.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB),
                                  caption=f"frame {idx} · {len(detections)} boxes · {stats['total_ms']:.0f} ms")
                progress.progress(min(processed / max_frames, 1.0), text=f"{processed}/{max_frames} frames")
            idx += 1
        cap.release()
        if writer is not None:
            writer.release()
        if times:
            st.subheader("Measured speed on this machine")
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean per frame", f"{np.mean(times)/1000:.2f} s")
            c2.metric("Median per frame", f"{np.median(times)/1000:.2f} s")
            c3.metric("Frames per second", f"{1000/np.mean(times):.2f}")
            st.caption(
                "These are real numbers from this run on this machine, including feature extraction. "
                "Fewer/smaller windows, a larger stride or a higher gate threshold all make it faster."
            )
            if writer_path.exists():
                st.video(str(writer_path))
                st.download_button("Download the annotated video", data=writer_path.read_bytes(),
                                   file_name=writer_path.name, mime="video/mp4")

st.divider()
st.caption(
    "Models: Track A (classical features + SVM/HGB/ensemble). The gate is a separate binary stage. "
    "The project's test-set evaluation is frozen and this app never re-runs it; the numbers shown are "
    "the cross-validated ones recorded in models/manifest.json."
)

