"""Median / mean +- std over splits of the eval metrics: python scripts/summarize.py --prefix kadid_cnx_s"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.paths import CKPT_DIR  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--prefix", required=True)
ap.add_argument("--ckpt_dir", default=CKPT_DIR); ap.add_argument("--which", default="last")
a = ap.parse_args()
rows = []
for p in sorted(glob.glob(os.path.join(a.ckpt_dir, a.prefix + "*", f"eval_{a.which}", "metrics.json"))):
    rows.append(json.load(open(p)))
if not rows:
    raise SystemExit("no metrics found")
out = {"n_splits": len(rows), "runs": [r["run"] for r in rows]}
for k in ["srcc", "plcc", "residual_share", "factor_share", "exact_attribution_max_err", "kadid_top1_factor_acc"]:
    v = np.array([r[k] for r in rows if k in r], float)
    if len(v):
        out[k] = dict(median=float(np.median(v)), mean=float(v.mean()), std=float(v.std()))
for key in ["NE", "spearman"]:
    v = np.array([r["F1_reference_deletion"][key] for r in rows if "F1_reference_deletion" in r], float)
    if len(v):
        out[f"F1_{key}"] = dict(median=float(np.median(v)), mean=float(v.mean()))
path = os.path.join(a.ckpt_dir, f"summary_{a.prefix.rstrip('_')}.json")
json.dump(out, open(path, "w"), indent=1); print(json.dumps(out, indent=1)); print("written", path)
