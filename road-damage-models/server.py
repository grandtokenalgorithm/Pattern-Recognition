"""Classical road-damage models over HTTP.

Runs the project's own pipeline, not a port of it: the same src/features_v2.py the
models were trained with, at both scales (128 px and 64 px, 2,380 dims), then the
fitted joblib. That is the whole point of this service: the browser cannot run
OpenCV's Hough, CLAHE and Canny bit-identically, so the honest path is to run the
real Python here and send the answer back.

Endpoints
  GET  /health          -> {"ok": true, "models": [...]}
  POST /predict         multipart: file=<image>, model=<name>
                        -> {"model","label","label_ar","classes","proba","ms"}
The response carries the same numbers the Python pipeline produces locally.

CORS is open to the Pages site only; add or change ALLOWED_ORIGINS to move it.
"""

from __future__ import annotations

import io
import os
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from src import features_v2 as F  # noqa: E402

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(HERE, "models"))
CLASS_AR = {"D00": "شق طولي", "D10": "شق عرضي", "D20": "شق تمساحي", "D40": "حفرة"}
DEFAULT_MODELS = ["ensemble", "svm", "hgb", "rf", "knn", "lr"]
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "https://grandtokenalgorithm.github.io",
).split(",")

app = Flask(__name__)


@app.after_request
def _cors(resp):
    """CORS by hand: no flask_cors on the host, and only the Pages site may call us."""
    origin = request.headers.get("Origin", "")
    if origin in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Max-Age"] = "86400"
    return resp


@app.route("/predict", methods=["OPTIONS"])
def _predict_preflight():
    return ("", 204)


@app.errorhandler(Exception)
def _json_error(exc):
    """Always answer JSON, so the page can show a real reason instead of a network error."""
    if isinstance(exc, HTTPException):
        return jsonify({"error": exc.description, "status": exc.code}), exc.code
    return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

_cache: Dict[str, object] = {}


def load_model(name: str):
    """Load a fitted model once and keep it in memory."""
    if name in _cache:
        return _cache[name]
    if name not in DEFAULT_MODELS:
        raise KeyError(f"unknown model: {name}")
    import joblib

    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}.joblib is not on this account")
    model = joblib.load(path)
    _cache[name] = model
    return model


def available_models() -> List[str]:
    return [n for n in DEFAULT_MODELS if os.path.exists(os.path.join(MODEL_DIR, f"{n}.joblib"))]


def featurize(image_bgr: np.ndarray) -> np.ndarray:
    """The training pipeline: two scales, concatenated, 2,380 dims."""
    small = F.extract_features_v2(image_bgr, size=128, mode="squash")
    tiny = F.extract_features_v2(image_bgr, size=64, mode="squash")
    return np.concatenate([small, tiny]).astype(np.float32).reshape(1, -1)


@app.get("/health")
def health():
    return jsonify({"ok": True, "models": available_models()})


@app.post("/predict")
def predict():
    name = (request.form.get("model") or "ensemble").strip()
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "send an image in the 'file' field"}), 400
    raw = upload.read()
    if not raw:
        return jsonify({"error": "empty upload"}), 400
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "that file is not an image this server can read"}), 400

    t0 = time.perf_counter()
    try:
        model = load_model(name)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc), "available": available_models()}), 503

    x = featurize(image)
    features_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    proba = np.asarray(model.predict_proba(x), dtype=np.float64)[0]
    predict_ms = (time.perf_counter() - t1) * 1000.0
    classes = [str(c) for c in model.classes_]
    idx = int(np.argmax(proba))
    label = classes[idx]

    return jsonify({
        "model": name,
        "label": label,
        "label_ar": CLASS_AR.get(label, label),
        "classes": classes,
        "proba": [round(float(v), 6) for v in proba],
        "ms": round(features_ms + predict_ms, 1),
        "features_ms": round(features_ms, 1),
        "predict_ms": round(predict_ms, 1),
        "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
    })


@app.get("/")
def index():
    return jsonify({
        "service": "road-damage classical models",
        "endpoints": ["/health", "/predict"],
        "models": available_models(),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
