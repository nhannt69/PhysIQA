"""Reference-disjoint 80/20 splits of KADID-10k, 10 seeds (seed = 0..9). Regenerates splits/kadid_ref8020_*.

    python scripts/make_kadid_splits.py
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.data import KADID_ROOT  # noqa: E402
from physiqa.paths import REPO_ROOT  # noqa: E402

KADID = KADID_ROOT
OUT = os.path.join(REPO_ROOT, "splits")
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(KADID, "dmos.csv"))
refs = sorted(df.ref_img.unique())
assert len(refs) == 81 and len(df) == 10125
n_train = int(round(0.8 * len(refs)))  # 65 train refs, 16 test refs
allsplits = {}
for seed in range(10):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(refs)
    tr, te = sorted(perm[:n_train].tolist()), sorted(perm[n_train:].tolist())
    assert not set(tr) & set(te)
    allsplits[seed] = {"train_refs": tr, "test_refs": te}
    d = df.copy(); d["split"] = np.where(d.ref_img.isin(tr), "train", "test")
    d[["dist_img", "ref_img", "split"]].to_csv(os.path.join(OUT, f"kadid_ref8020_seed{seed}.csv"), index=False)
    print(seed, "train imgs", (d.split == "train").sum(), "test imgs", (d.split == "test").sum(), "test refs", te)
json.dump({"dataset": "KADID-10k", "rule": "80/20 by reference image, numpy default_rng(seed).permutation(sorted refs), first 65 train",
           "splits": allsplits}, open(os.path.join(OUT, "kadid_ref8020_splits.json"), "w"), indent=1)
