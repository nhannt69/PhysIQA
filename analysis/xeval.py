"""Cross-dataset accuracy and real-image factor validation of a PhysIQA checkpoint.

    python -m analysis.xeval --run kadid_cnx_s0 --sets tid2013 csiq live livec spaq koniqpp [--max_n N]

Data: --iqa_root holds the pyiqa HF mirror extracted folders and meta/ (meta_info_*.csv). Images are found by
file name anywhere under iqa_root (index built once). Every image is resized so that its long side is 512 px
(KADID / KonIQ training resolution), aspect kept, batch size 1.

Outputs <ckpt_dir>/<run>/xeval/<set>.csv (q, z, r, I_k, theta_bar_k per image) and xeval/metrics.json:
  srcc / plcc (sign-corrected for DMOS sets: CSIQ dmos, LIVE is MOS-like in pyiqa meta),
  attribute validation (real photos, human attribute labels or EXIF): Spearman between a factor's impairment
  I_k (and theta_bar_k) and the matching attribute. Pairs (pre-registered, signs reported as measured):
    SPAQ   : noise~Noisiness, noise~ISO, blur~Sharpness, under~Brightness, over~Brightness,
             contrast~Contrast, saturation~Colorfulness, color_shift~Colorfulness
    KonIQ++: blur~blur, contrast~contrast, saturation~colors, color_shift~colors, compression~artifacts,
             noise~artifacts
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import to_tensor  # noqa: E402
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import DATA_ROOT, CKPT_DIR  # noqa: E402

META = {"tid2013": ("meta_info_TID2013Dataset.csv", "dist_name", "mos", +1),
        "csiq": ("meta_info_CSIQDataset.csv", "dist_name", "dmos", -1),
        "live": ("meta_info_LIVEIQADataset.csv", "dist_name", "mos", +1),
        "livec": ("meta_info_LIVEChallengeDataset.csv", "img_name", "mos", +1),
        "spaq": ("meta_info_SPAQDataset.csv", "Image name", "MOS", +1),
        "koniqpp": ("meta_info_KonIQ10k++Dataset.csv", "filename", "qmos", +1)}
ATTR = {"spaq": [("noise", "Noisiness"), ("noise", "ISO"), ("blur", "Sharpness"), ("under", "Brightness"),
                 ("over", "Brightness"), ("contrast", "Contrast"), ("saturation", "Colorfulness"),
                 ("color_shift", "Colorfulness")],
        "koniqpp": [("blur", "blur"), ("contrast", "contrast"), ("saturation", "colors"), ("color_shift", "colors"),
                    ("compression", "artifacts"), ("noise", "artifacts")]}
EXT = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".BMP", ".JPG", ".PNG")


def build_index(root, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    idx = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(EXT):
                idx.setdefault(f, []).append(os.path.join(dp, f))
    json.dump(idx, open(cache, "w"))
    return idx


def find(idx, name, hint):
    base = os.path.basename(name)
    c = idx.get(base, [])
    if len(c) > 1:  # same file name in several datasets: prefer the one whose path mentions the set / sub-path
        sub = [p for p in c if name.replace("\\", "/") in p.replace("\\", "/")] or [p for p in c if hint in p.lower()]
        c = sub or c
    return c[0] if c else None


def load(path, long_side=512):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = long_side / max(w, h)
    if s < 1:
        im = im.resize((max(32, round(w * s)), max(32, round(h * s))), Image.BICUBIC)
    return to_tensor(im)


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--iqa_root", default=os.environ.get("PHYSIQA_IQA_ROOT", os.path.join(DATA_ROOT, "iqa")))
    ap.add_argument("--which", default="last")
    ap.add_argument("--sets", nargs="+", default=list(META))
    ap.add_argument("--max_n", type=int, default=None)
    ap.add_argument("--split", default=None, help="e.g. ratio802_seed123_split_01:val to evaluate one fold only")
    args = ap.parse_args()

    run_dir = os.path.join(args.ckpt_dir, args.run)
    ck = torch.load(os.path.join(run_dir, f"{args.which}.pt"), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; cfg["model"]["pretrained"] = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg); model.load_state_dict(ck["model"]); model.to(dev).eval()
    factors = model.factors
    out_dir = os.path.join(run_dir, "xeval"); os.makedirs(out_dir, exist_ok=True)
    idx = build_index(args.iqa_root, os.path.join(args.iqa_root, "_index.json"))
    mpath = os.path.join(out_dir, "metrics.json")
    M = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for s in args.sets:
        f, col, ycol, sign = META[s]
        meta = pd.read_csv(os.path.join(args.iqa_root, "meta", f))
        if args.split:
            c, v = args.split.split(":"); meta = meta[meta[c] == v]
        if args.max_n:
            meta = meta.sample(n=min(args.max_n, len(meta)), random_state=0)
        hint = {"koniqpp": "koniq", "livec": "challenge"}.get(s, s)
        rows, miss = [], 0
        with torch.no_grad():
            for _, row in meta.iterrows():
                p = find(idx, str(row[col]), hint)
                if p is None:
                    miss += 1; continue
                x = load(p).unsqueeze(0).to(dev)
                with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                    o = model(x)
                r = dict(name=row[col], y=float(row[ycol]), q=float(o["q"][0]), z=float(o["z"][0]), r=float(o["r"][0]))
                for k, fk in enumerate(factors):
                    r[f"I_{fk}"] = float(o["imp"][0, k]); r[f"theta_{fk}"] = float(o["theta"][0, k].float().mean())
                for _, a in ATTR.get(s, []):
                    r[f"attr_{a}"] = float(row[a]) if pd.notna(row[a]) else float("nan")
                rows.append(r)
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out_dir, f"{s}.csv"), index=False)
        res = dict(n=len(df), missing=miss, srcc=sign * sp(df.q, df.y),
                   plcc=sign * float(pearsonr(df.q, df.y)[0]) if len(df) > 2 else float("nan"),
                   residual_share=float(df.r.var() / max(df.z.var(), 1e-12)))
        if s in ATTR:
            res["attributes"] = {f"{fk}~{a}": dict(srcc_I=sp(df[f"I_{fk}"], df[f"attr_{a}"]),
                                                   srcc_theta=sp(df[f"theta_{fk}"], df[f"attr_{a}"]))
                                 for fk, a in ATTR[s] if fk in factors}
        M[s] = res
        print(s, json.dumps(res), flush=True)
        json.dump(M, open(mpath, "w"), indent=1)


if __name__ == "__main__":
    main()
