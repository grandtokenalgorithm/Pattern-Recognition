import sys, time
sys.path.insert(0, "/downloads/build/proj")
import numpy as np, pandas as pd
from pathlib import Path
from src import features_v2 as F2

OUT = Path("/downloads/build/track_d")
meta = pd.read_csv(OUT / "metadata_trackD.csv")
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 95
t0 = time.time()
for size in (128, 64):
    dim = F2.total_dimension(size)
    cache = OUT / f"chunks_s{size}"; cache.mkdir(exist_ok=True)
    CH = 400
    for start in range(0, len(meta), CH):
        out = cache / f"{start:06d}.npy"
        if out.exists():
            continue
        if time.time() - t0 > budget:
            print(f"budget reached, s{size} chunk {start}", flush=True); break
        sub = meta.iloc[start:start + CH]
        vecs = []
        for i, r in sub.iterrows():
            p = OUT / f"crops_m0_s{size}" / r.class_name / f"IRD_{int(r.source_image_id.split('_')[-1]):04d}_{int(r.box_index):02d}.jpg"
            v = F2.extract_from_path_v2(str(p), size=size, mode="squash")
            vecs.append(v if v is not None else np.zeros(dim, dtype=np.float32))
        np.save(out, np.vstack(vecs).astype(np.float32))
        print(f"  s{size} {start}-{start+len(vecs)-1} ({time.time()-t0:.0f}s)", flush=True)
    parts = sorted(cache.glob("*.npy"))
    if len(parts) * CH >= len(meta):
        X = np.vstack([np.load(p) for p in parts])[:len(meta)]
        np.savez_compressed(OUT / f"features_v2_m00_s{size}_trackD.npz", X=X,
                            y=meta.class_name.to_numpy(), g=meta.source_image_id.to_numpy(),
                            seq=meta.seq.to_numpy(), size=size, dim=dim)
        print(f"saved s{size} {X.shape}", flush=True)
    else:
        print(f"s{size} partial {len(parts)} chunks", flush=True)
