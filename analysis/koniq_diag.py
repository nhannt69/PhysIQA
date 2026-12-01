"""Per-image PhysIQA output on the KonIQ seed01 test fold (for the qualitative metric sheet).

    python -m analysis.koniq_diag --run koniq_v13_s01

Writes <ckpt>/<run>/koniq_diag.csv: img, mos, q, I_k, excess_k = I_k - I0_k (I0 = mean impairment of the
200 highest-MOS train images, the null level used in domain_eval.py), top = argmax_k excess_k.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from physiqa.data import KONIQ_IMG_DIR, koniq_table
from analysis.metric_compare import physiqa, tens
from physiqa.paths import CKPT_DIR  # noqa: E402


def run(m, paths, dev):
    out = []
    with torch.no_grad():
        for p in paths:
            o = m(tens(p).to(dev)); out.append((float(o["q"][0]), o["imp"][0].cpu().numpy()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = physiqa(a.run, a.ckpt_dir).to(dev).eval(); F = list(m.factors)
    df = koniq_table()
    tr = df[df["seed01"] == "train"].sort_values("MOS", ascending=False).head(200)
    I0 = np.mean([i for _, i in run(m, [os.path.join(KONIQ_IMG_DIR, f) for f in tr.img_name], dev)], 0)
    te = df[df["seed01"] == "val"].reset_index(drop=True)
    res = run(m, [os.path.join(KONIQ_IMG_DIR, f) for f in te.img_name], dev)
    I = np.stack([i for _, i in res]); ex = I - I0
    out = pd.DataFrame(dict(img=te.img_name, mos=te.MOS, q=[q for q, _ in res]))
    for k, f in enumerate(F):
        out[f"I_{f}"] = I[:, k]; out[f"ex_{f}"] = ex[:, k]
    out["top"] = np.array(F)[ex.argmax(1)]
    p = os.path.join(a.ckpt_dir, a.run, "koniq_diag.csv"); out.to_csv(p, index=False)
    print(p, len(out)); print(out.top.value_counts().to_dict())
    print("SRCC", round(out[["q", "mos"]].corr("spearman").iloc[0, 1], 4))


if __name__ == "__main__":
    main()
