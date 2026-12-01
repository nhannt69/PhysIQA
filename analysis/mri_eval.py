"""Unseen domain: brain MRI with real motion artefacts (MR-ART, OpenNeuro ds004173). Diagnosis only (scans of
different runs are not aligned, so no pixel-wise repair metric).

    python -m analysis.mri_eval --run koniq_v12_s01 --root <datasets>/physiqa_domain/raw/MRART

Per subject: standard (no motion), headmotion1 (slight), headmotion2 (strong) T1w volumes. Five central axial slices
(every 4th around the middle), percentile-normalised to [0, 1], grey -> RGB, long side 512. Reported:
  - mean predicted Q and impairments per motion level (prediction: Q decreases and I_blur increases with motion)
  - Spearman correlation of Q and of each I_k with the expert quality score (1 good .. 3 bad)
  - paired "excess" diagnosis: argmax_k [I_k(motion) - I_k(standard)] histogram (which factor the model blames)
"""
import argparse
import copy
import glob
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402


def slices(path, n=5, step=4):
    v = np.asarray(nib.load(path).get_fdata(), np.float32)
    ax = int(np.argmin(v.shape))  # thinnest axis is usually the slice axis of sagittal T1w; use the axial = last
    ax = 2
    mid = v.shape[ax] // 2
    out = []
    for k in range(-(n // 2), n // 2 + 1):
        s = np.take(v, mid + k * step, axis=ax)
        lo, hi = np.percentile(s, [1, 99.5]); s = np.clip((s - lo) / max(hi - lo, 1e-6), 0, 1)
        im = Image.fromarray(np.uint8(np.rot90(s) * 255)).convert("RGB")
        sc = 512 / max(im.size); im = im.resize((round(im.size[0] * sc), round(im.size[1] * sc)), Image.BICUBIC)
        out.append(im)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    args = ap.parse_args()
    ck = torch.load(os.path.join(args.ckpt_dir, args.run, "last.pt"), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["cfg"]); cfg["model"]["pretrained"] = False
    m = build_model(cfg); m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev).eval(); F = m.factors
    scores = pd.read_csv(os.path.join(args.root, "scores.tsv"), sep="\t").set_index("bids_name")["score"].to_dict()
    rows = []
    for sd in sorted(glob.glob(os.path.join(args.root, "sub-*"))):
        s = os.path.basename(sd)
        files = {a: os.path.join(sd, f"{s}_acq-{a}_T1w.nii.gz") for a in ("standard", "headmotion1", "headmotion2")}
        if not all(os.path.exists(f) and os.path.getsize(f) > 1e6 for f in files.values()):
            continue
        for lvl, (a, f) in enumerate(files.items()):
            I, Q = [], []
            for im in slices(f):
                x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
                with torch.no_grad():
                    o = m(x)
                I.append(o["imp"][0].cpu().numpy()); Q.append(float(o["q"][0]))
            rows.append(dict(sub=s, level=lvl, acq=a, expert=scores.get(f"{s}_acq-{a}_T1w", np.nan), Q=np.mean(Q),
                             **{f"I_{k}": v for k, v in zip(F, np.mean(I, 0))}))
    df = pd.DataFrame(rows)
    out = os.path.join(args.ckpt_dir, args.run, "mri"); os.makedirs(out, exist_ok=True); df.to_csv(os.path.join(out, "mrart.csv"), index=False)
    print("subjects", df["sub"].nunique())
    print(df.groupby("level")[["Q", "expert"] + [f"I_{k}" for k in F]].mean().round(4).T.to_string())
    print("Spearman with expert score (higher = worse):")
    print(" Q", round(spearmanr(df.Q, df.expert, nan_policy="omit")[0], 3),
          {k: round(spearmanr(df[f"I_{k}"], df.expert, nan_policy="omit")[0], 3) for k in F})
    wide = df.pivot(index="sub", columns="level")
    exc = {}
    for lvl in (1, 2):
        d = np.stack([wide[(f"I_{k}", lvl)] - wide[(f"I_{k}", 0)] for k in F], 1)
        exc[lvl] = pd.Series(np.array(F)[d.argmax(1)]).value_counts().to_dict()
        print(f"motion level {lvl}: Q drop vs standard = {float((wide[('Q', 0)] - wide[('Q', lvl)]).mean()):.3f}, "
              f"fraction Q lower = {float((wide[('Q', lvl)] < wide[('Q', 0)]).mean()):.2f}; excess-diagnosis {exc[lvl]}")


if __name__ == "__main__":
    main()
