"""Unseen real-capture benchmarks with references: diagnosis accuracy and diagnose-then-repair.

    python -m analysis.domain_eval --run koniq_v12_s01 --manifest <datasets>/physiqa_domain/manifest.csv [--max_per_set 150]

manifest.csv columns: dataset, deg, ref, factor   (factor = the physical factor the capture protocol varies:
SIDD -> noise, LOL -> under, SICE -> under/over by exposure, RealBlur-J / DPDD -> blur). Nothing here was seen in
training. For every pair (x = deg, y = ref), both resized to long side 512:
  single-image diagnosis  k1 = argmax_k I_k(x)                  (what a user gets without a reference)
  paired diagnosis        k2 = argmax_k [I_k(x) - I_k(y)]       (identifiable differential quantity)
  repair                  PSNR / SSIM to y of OPS[k1](x) vs a random other op, the best fixed op of the dataset,
                          and the per-image oracle op.
Prediction (falsifiable): accuracy of k1, k2 >> 1/K = 0.1; targeted repair gain > random and >= best fixed op.
Writes <ckpt>/<run>/domain/{pairs.csv, metrics.json}.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis.dxr import OPS, boot_ci, psnr, ssim  # noqa: E402
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402


def load(p, long_side=512):
    im = Image.open(p).convert("RGB")
    s = long_side / max(im.size)
    if s < 1:
        im = im.resize((max(16, round(im.size[0] * s)), max(16, round(im.size[1] * s))), Image.BICUBIC)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--max_per_set", type=int, default=150)
    ap.add_argument("--n_pristine", type=int, default=200, help="top-MOS KonIQ TRAIN images defining the null impairment level")
    args = ap.parse_args()
    ck = torch.load(os.path.join(args.ckpt_dir, args.run, "last.pt"), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["cfg"]); cfg["model"]["pretrained"] = False
    m = build_model(cfg); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev).eval(); F = m.factors
    ops = [f for f in F if f in OPS]
    man = pd.read_csv(args.manifest)
    man = pd.concat([g.sample(min(len(g), args.max_per_set), random_state=0) for _, g in man.groupby("dataset")])
    rng = np.random.default_rng(0)

    def imp(im):
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            o = m(x)
        return o["imp"][0].float().cpu().numpy(), (o["theta"] / m.scales.view(1, -1, 1, 1)).mean((2, 3))[0].cpu().numpy()

    # null level: impairment of pristine content (top-MOS KonIQ train fold). Diagnosis = argmax of EXCESS impairment
    from physiqa.data import KONIQ_IMG_DIR, koniq_table
    kt = koniq_table(); kt = kt[kt.seed01 == "train"].sort_values("MOS", ascending=False).head(args.n_pristine)
    I0 = np.mean([imp(load(os.path.join(KONIQ_IMG_DIR, n)))[0] for n in kt.img_name], 0)
    print("null impairment", dict(zip(F, np.round(I0, 3))), flush=True)
    rows = []
    for r in man.itertuples():
        x, y = load(r.deg), load(r.ref)
        if x.size != y.size:
            x = x.resize(y.size, Image.BICUBIC)
        Ix, tx = imp(x); Iy, ty = imp(y)
        k1 = ops[int(np.argmax([Ix[F.index(f)] - I0[F.index(f)] for f in ops]))]
        k1_raw = ops[int(np.argmax([Ix[F.index(f)] for f in ops]))]
        k2 = ops[int(np.argmax([Ix[F.index(f)] - Iy[F.index(f)] for f in ops]))]
        p0, s0 = psnr(x, y), ssim(x, y)
        gp = {f: psnr(OPS[f](x), y) - p0 for f in ops}
        krand = rng.choice([f for f in ops if f != k1])
        rows.append(dict(dataset=r.dataset, factor=r.factor, k1=k1, k1_raw=k1_raw, k2=k2, psnr0=p0, ssim0=s0,
                         g_target=gp[k1], g_random=gp[krand], g_true=gp.get(r.factor, np.nan),
                         **{f"g_{f}": gp[f] for f in ops},
                         d_theta_true=float(tx[F.index(r.factor)] - ty[F.index(r.factor)]) if r.factor in F else np.nan,
                         d_under_minus_over=float((tx[F.index("under")] - ty[F.index("under")]) - (tx[F.index("over")] - ty[F.index("over")]))))
    df = pd.DataFrame(rows)
    out = os.path.join(args.ckpt_dir, args.run, "domain"); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    res = {}
    for ds, g in df.groupby("dataset"):
        best_fixed = max(ops, key=lambda f: g[f"g_{f}"].mean())
        gall = g[[f"g_{f}" for f in ops]].values
        d = dict(n=len(g), factor=g.factor.mode()[0], acc_single=float((g.k1 == g.factor).mean()), acc_single_raw=float((g.k1_raw == g.factor).mean()),
                 acc_paired=float((g.k2 == g.factor).mean()), chance=1 / len(ops),
                 k1_hist=g.k1.value_counts().to_dict(), psnr0=float(g.psnr0.mean()),
                 gain_target=boot_ci(g.g_target), gain_random=boot_ci(g.g_random), gain_true_op=boot_ci(g.g_true),
                 best_fixed=best_fixed, gain_best_fixed=boot_ci(g[f"g_{best_fixed}"]),
                 target_minus_best_fixed=boot_ci(g.g_target - g[f"g_{best_fixed}"]),
                 target_minus_random=boot_ci(g.g_target - g.g_random), gain_oracle=boot_ci(gall.max(1)),
                 dtheta_true_pos=float((g.d_theta_true > 0).mean()))
        if set(g.factor) >= {"under", "over"}:
            sgn = np.where(g.factor == "under", 1, -1)
            d["exposure_direction_acc"] = float((np.sign(g.d_under_minus_over) == sgn).mean())
        res[ds] = d
        print(ds, json.dumps(d), flush=True)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
