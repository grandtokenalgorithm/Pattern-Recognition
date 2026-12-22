"""Track D: convert the IRD-Dataset dashcam subset into margin-0 crops (TRAIN-only extra data)."""
import sys, math, time
sys.path.insert(0, "/downloads/build/proj")
import numpy as np, pandas as pd, cv2
from pathlib import Path
from src import data_utils as D

IRD = Path("/downloads/ird")
OUT = Path("/downloads/build/track_d")
CLASS_MAP = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}      # 4 = SpeedBump, dropped
SIZES = (128, 64)

gps = pd.read_csv(IRD / "gps_metadata" / "IRD_Dataset_GPS_Metadata.csv")
gps["source"] = gps["source"].astype(str).str.strip()
dash = gps[gps.source == "Dash"].copy().reset_index(drop=True)
dash["idx"] = dash.image_name.str.extract(r"Dash_(\d+)").astype(int)

# capture-sequence grouping: new sequence when the clock resets, time jumps, or the camera moves >25 m
def hav(a, b):
    R = 6371000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp = p2 - p1; dl = math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))

groups, gid, prev = [], 0, None
for r in dash.sort_values("idx").itertuples():
    if prev is not None:
        dt = r.t_sec - prev.t_sec
        dist = hav((prev.lat, prev.lon), (r.lat, r.lon))
        if dt <= 0 or dt > 3 or dist > 25:
            gid += 1
    groups.append(gid)
    prev = r
dash = dash.sort_values("idx").reset_index(drop=True)
dash["seq"] = groups
print(f"dashcam images {len(dash)} | capture sequences {dash.seq.nunique()}")

rows, skipped_empty, skipped_cls4 = [], 0, 0
t0 = time.time()
for r in dash.itertuples():
    lab = IRD / "labels_bbox" / f"Dash_{r.idx:04d}.txt"
    boxes = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            if c == 4:
                skipped_cls4 += 1
                continue
            if c not in CLASS_MAP:
                continue
            cx, cy, w, h = map(float, p[1:5])
            boxes.append((CLASS_MAP[c], cx, cy, w, h))
    if not boxes:
        skipped_empty += 1
        continue
    img = cv2.imread(str(IRD / "images" / f"Dash_{r.idx:04d}.jpg"), cv2.IMREAD_COLOR)
    if img is None:
        continue
    H, W = img.shape[:2]
    for j, (cls, cx, cy, w, h) in enumerate(boxes):
        x1p, y1p = (cx - w / 2) * W, (cy - h / 2) * H
        x2p, y2p = (cx + w / 2) * W, (cy + h / 2) * H
        a, b, c2, d2 = D.box_to_crop((x1p, y1p, x2p, y2p), W, H, 0.0)   # margin 0
        if c2 - a < 8 or d2 - b < 8:
            continue
        patch = img[b:d2, a:c2]
        for size in SIZES:
            dst = OUT / f"crops_m0_s{size}" / cls / f"IRD_{r.idx:04d}_{j:02d}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            small = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(source="IRD", source_image_id=f"IRD_Dash_{r.idx:04d}", class_name=cls,
                         seq=int(r.seq), lat=float(r.lat), lon=float(r.lon), t_sec=float(r.t_sec),
                         box_index=j, xmin=x1p, ymin=y1p, xmax=x2p, ymax=y2p,
                         image_width=W, image_height=H))

df = pd.DataFrame(rows)
df.to_csv(OUT / "metadata_trackD.csv", index=False)
print(f"patches {len(df)} from {df.source_image_id.nunique()} images, {df.seq.nunique()} sequences, "
      f"{time.time()-t0:.0f}s")
print(df.class_name.value_counts().to_dict())
print("dropped: images with no target box", skipped_empty, "| speed-bump boxes", skipped_cls4)
print(df.groupby("class_name").seq.nunique().to_dict(), "(distinct sequences per class)")
