"""Compute content stats + factor estimators for every KADID-10k image (refs + distorted) -> results/kadid_features.csv
and the reference-only table results/content_stats.csv used by g1_oracle.py."""
import os, sys, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import all_features
from physiqa.paths import DATA_ROOT, RESULTS_DIR  # noqa: E402

IMG = os.path.join(DATA_ROOT, "kadid10k/images")
RES = RESULTS_DIR

def work(p):
    d = all_features(p); d["img"] = os.path.basename(p); return d

if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(IMG, "*.png")))
    print("images found:", len(paths), flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as pool:
        rows = pool.map(work, paths, chunksize=16)
    F = pd.DataFrame(rows)
    F = F[["img"] + [c for c in F.columns if c != "img"]]
    F.to_csv(os.path.join(RES, "kadid_features.csv"), index=False)
    refs = F[F.img.str.fullmatch(r"I\d\d\.png")]
    refs.to_csv(os.path.join(RES, "content_stats.csv"), index=False)
    print("features:", F.shape, "refs:", len(refs))
