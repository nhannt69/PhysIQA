"""Real acoustic-microscopy noise (SAMTest18 = 36 deep-layer scans, layers 6/7, real noise, no clean counterpart).

Clean reference pool: the shallow-layer scans of the same samples (layers 0-5; the targets of SAMTest540, 18 images).
Tests, for PhysIQA and pyiqa NR metrics:
  (1) separation AUC: fraction of (shallow clean, deep noisy) pairs ranked correctly (chance 0.5);
  (2) depth trend: Spearman of the score with the layer index on the samples that have both shallow and deep scans;
  (3) PhysIQA cause: argmax_k [I_k(deep) - mean I_k(shallow of the same sample)] (or minus the KonIQ pristine mean
      when the sample has no shallow scan); chance 10%.

    python -m analysis.sam_eval --run koniq_v13_s01
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import pyiqa
import torch
from PIL import Image
from scipy.stats import spearmanr

from physiqa.data import KONIQ_IMG_DIR, koniq_table
from analysis.domain_eval import load
from analysis.metric_compare import physiqa
from physiqa.paths import DATA_ROOT, RESULTS_DIR  # noqa: E402

A = os.environ.get("PHYSIQA_SAM_ROOT", os.path.join(DATA_ROOT, "sam"))  # folder with SAMTest18/ and SAMTest540/
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v13_s01"); a = ap.parse_args()
dev = torch.device("cuda")
m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
NR = {n: pyiqa.create_metric(n, device=dev) for n in ("topiq_nr", "musiq", "niqe", "brisque", "clipiqa")}


def rgb512(p):
    im = Image.open(p).convert("RGB")
    s = 512 / max(im.size)
    return im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)


rows = []
deep = sorted(glob.glob(f"{A}/SAMTest18/input/*.png"))
shallow = sorted({re.sub(r"_(gaussian|speckle)_0\.\d+", "", os.path.basename(f)): f
                  for f in glob.glob(f"{A}/SAMTest540/target/*.png")}.items())
for kind, items in (("deep", [(os.path.basename(f), f) for f in deep]), ("shallow", shallow)):
    for name, f in items:
        mm = re.match(r"(Bot|Top)_(\d+)_layer_(\d+)", name)
        im = rgb512(f); x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            o = m(x); r = dict(kind=kind, smp=f"{mm.group(1)}_{mm.group(2)}", layer=int(mm.group(3)), name=name, Q=float(o["q"][0]))
            I = o["imp"][0].float().cpu().numpy(); th = o["theta"].mean((2, 3))[0].cpu().numpy()
            r.update({f"I_{k}": v for k, v in zip(F, I)}); r["theta_noise"] = float(th[F.index("noise")])
            for n, met in NR.items():
                v = float(met(x)); r[n] = -v if met.lower_better else v  # higher = better for every NR column
        rows.append(r)
df = pd.DataFrame(rows); out = os.path.join(RESULTS_DIR, "sam18"); os.makedirs(out, exist_ok=True)
df.to_csv(f"{out}/sam18_{a.run}.csv", index=False)

print(f"deep (real noise) {sum(df.kind == 'deep')}, shallow (clean) {sum(df.kind == 'shallow')}; samples with both:",
      sorted(set(df[df.kind == 'deep'].smp) & set(df[df.kind == 'shallow'].smp)))
both = df[df.smp.isin(set(df[df.kind == 'deep'].smp) & set(df[df.kind == 'shallow'].smp))]
res = []
for col in ["Q", "theta_noise"] + list(NR):
    s = df[col] if col != "theta_noise" else -df[col]  # lower theta_noise = better
    cl, dp = s[df.kind == "shallow"].values, s[df.kind == "deep"].values
    auc = float((cl[:, None] > dp[None, :]).mean() + 0.5 * (cl[:, None] == dp[None, :]).mean())
    sb = both[col] if col != "theta_noise" else -both[col]
    rho = float(np.mean([spearmanr(-g.layer, sb[g.index])[0] for _, g in both.groupby("smp") if g.layer.nunique() > 2]))
    res.append(dict(metric="PhysIQA " + col if col in ("Q", "theta_noise") else col, AUC_clean_vs_real_noise=round(auc, 3),
                    depth_trend_spearman=round(rho, 3)))
print(pd.DataFrame(res).to_string(index=False))

kt = koniq_table(); kt = kt[kt.seed01 == "train"].sort_values("MOS", ascending=False).head(200)
I0 = []
with torch.no_grad():
    for n in kt.img_name:
        im = load(os.path.join(KONIQ_IMG_DIR, n)); I0.append(m(torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev))["imp"][0].float().cpu().numpy())
I0 = np.mean(I0, 0); Ic = [f"I_{k}" for k in F]
cause_ref, cause_pristine = [], []
for _, r in df[df.kind == "deep"].iterrows():
    sh = df[(df.kind == "shallow") & (df.smp == r.smp)]
    if len(sh):
        cause_ref.append(F[int(np.argmax(r[Ic].values.astype(float) - sh[Ic].values.astype(float).mean(0)))])
    cause_pristine.append(F[int(np.argmax(r[Ic].values.astype(float) - I0))])
print("cause vs shallow scans of the same sample:", pd.Series(cause_ref).value_counts().to_dict())
print("cause vs KonIQ pristine level (all 36):", pd.Series(cause_pristine).value_counts().to_dict())
print("mean Q deep %.3f vs shallow %.3f; mean theta_noise deep %.2f vs shallow %.2f" % (
    df[df.kind == "deep"].Q.mean(), df[df.kind == "shallow"].Q.mean(), df[df.kind == "deep"].theta_noise.mean(), df[df.kind == "shallow"].theta_noise.mean()))
