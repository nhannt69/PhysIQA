"""Inference-only cross-factor calibration of the diagnosis rule (no retraining).

    python -m analysis.calib_eval --run koniq_v13_s01 --manifests manifest.csv manifest_sidd.csv manifest_realblur.csv

The impairments I_k share the unit of z, but their natural ranges differ per factor, so argmax_k I_k is biased
toward factors with a large natural spread (noise). Rules compared (same images, same model):
  raw     argmax_k I_k(x)
  excess  argmax_k I_k(x) - mu0_k                       (mu0 = mean on the 200 top-MOS KonIQ train images; current rule)
  z       argmax_k (I_k(x) - mu0_k) / sd_k               (sd = spread on a natural pool of 1000 random KonIQ train images)
  cdf     argmax_k F_k(I_k(x))                          (F_k = empirical CDF of I_k on the natural pool: how unusual)
Paired versions use the same normalisation on I_k(x) - I_k(y) (mu0 cancels): raw/excess -> difference, z -> diff / sd,
cdf -> F_k(I_k(x)) - F_k(I_k(y)). Pools come from the KonIQ TRAIN fold only (no test image is used).
Restricted to the factors that have a repair op (same candidate set as domain_eval.py).
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from physiqa.data import KONIQ_IMG_DIR, koniq_table
from analysis.domain_eval import OPS, load
from analysis.metric_compare import physiqa
from physiqa.paths import DATA_ROOT, RESULTS_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--root", default=os.path.join(DATA_ROOT, "physiqa_domain"))
    ap.add_argument("--max_per_set", type=int, default=150)
    ap.add_argument("--alpha", type=float, default=0.5, help="strength chosen on KADID train by calib_alpha.py")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
    ops = [F.index(f) for f in F if f in OPS]; names = np.array(F)[ops]

    def imp(im):
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            return m(x)["imp"][0].float().cpu().numpy()[ops]

    kt = koniq_table(); kt = kt[kt.seed01 == "train"]
    clean = np.stack([imp(load(os.path.join(KONIQ_IMG_DIR, n))) for n in kt.sort_values("MOS", ascending=False).head(200).img_name])
    nat = np.stack([imp(load(os.path.join(KONIQ_IMG_DIR, n))) for n in kt.sample(1000, random_state=0).img_name])
    mu0, sd = clean.mean(0), nat.std(0) + 1e-6
    srt = np.sort(nat, 0)
    cdf = lambda v: np.array([np.searchsorted(srt[:, j], v[j]) / len(srt) for j in range(len(v))])  # noqa: E731
    print("factors", list(names)); print("mu0", mu0.round(3)); print("sd ", sd.round(3))
    man = pd.concat([pd.read_csv(os.path.join(a.root, f)) for f in a.manifests])
    man = pd.concat([g.sample(min(len(g), a.max_per_set), random_state=0) for _, g in man.groupby("dataset")])
    rows = []
    for r in man.itertuples():
        x, y = load(r.deg), load(r.ref)
        if x.size != y.size:
            x = x.resize(y.size)
        Ix, Iy = imp(x), imp(y)
        s = dict(raw=Ix, excess=Ix - mu0, z=(Ix - mu0) / sd, cdf=cdf(Ix), za=(Ix - mu0) / sd ** a.alpha)
        p = dict(raw=Ix - Iy, excess=Ix - Iy, z=(Ix - Iy) / sd, cdf=cdf(Ix) - cdf(Iy), za=(Ix - Iy) / sd ** a.alpha)
        rows.append(dict(dataset=r.dataset, factor=r.factor, **{f"s_{k}": names[v.argmax()] for k, v in s.items()},
                         **{f"p_{k}": names[v.argmax()] for k, v in p.items()}))
    d = pd.DataFrame(rows)
    out = []
    for ds, g in d.groupby("dataset"):
        row = dict(dataset=ds, factor=g.factor.iloc[0], n=len(g))
        for c in [c for c in d.columns if c[:2] in ("s_", "p_")]:
            row[c] = round(float((g[c] == g.factor).mean()), 3)
        out.append(row)
    t = pd.DataFrame(out); t.loc["mean"] = t.mean(numeric_only=True).round(3); print(t.to_string())
    for k in ("excess", "z", "cdf", "za"):
        print(k, "single-image top-factor histogram:", d[f"s_{k}"].value_counts().to_dict())
    t.to_csv(os.path.join(RESULTS_DIR, f"calib_{a.run}.csv"))


if __name__ == "__main__":
    main()
