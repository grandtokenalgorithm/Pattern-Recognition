"""Print the two models' predictions on the two sample images.

Run it anywhere the models and the pipeline are present, for example on the host
that serves the endpoint:

    python3 road-damage-models/check.py

It prints one line per image and model, so the numbers can be compared with the
reference run in the project (ensemble D20 0.8553 on sample-road, svm D20 0.6764).
"""
import os
import sys
import time

import cv2
import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import features_v2 as F  # noqa: E402


def featurize(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {path}")
    small = F.extract_features_v2(image, size=128, mode="squash")
    tiny = F.extract_features_v2(image, size=64, mode="squash")
    return np.concatenate([small, tiny]).astype(np.float32).reshape(1, -1)


def main():
    images = [os.path.join(ROOT, "Web", "sample-road.jpg"),
              os.path.join(ROOT, "Web", "sample-potholes.jpg")]
    images = [p for p in images if os.path.exists(p)] or [p for p in sys.argv[1:] if os.path.exists(p)]
    if not images:
        raise SystemExit("no sample images found; pass paths as arguments")
    for name in ["svm", "ensemble"]:
        model = joblib.load(os.path.join(HERE, f"{name}.joblib"))
        classes = [str(c) for c in model.classes_]
        for path in images:
            x = featurize(path)
            t0 = time.perf_counter()
            proba = np.asarray(model.predict_proba(x), dtype=float)[0]
            ms = (time.perf_counter() - t0) * 1000
            print(f"{os.path.basename(path)} {name}: {classes[int(np.argmax(proba))]} "
                  f"{[round(float(v), 6) for v in proba]}  {ms:.1f} ms")


if __name__ == "__main__":
    main()
