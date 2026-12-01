"""Check: global photometric factors are identifiable from raw-image statistics but not from normalised backbone features.

    python -m analysis.photostats_check [--n 800]

For held-out KonIQ bases x and each photometric factor k in {under, over, contrast, saturation} at random v:
  stats(x) = 14 global statistics computed on the raw RGB (gamma-domain luma mean/std/percentiles, linear-light
  log-mean, clipped fractions, chroma mean/std). A ridge model is fit on 70% of bases to predict v from
  [stats(render(x,k,v)), stats(render(x,k,v)) - stats(x)] (paired) and from stats(render) alone (single image);
  reported: R^2 on the held-out 30%. Prediction: single-image R^2 well above 0 for under/over/contrast/saturation
  (information exists in raw stats), contrasting with theta_head (frozen ConvNeXt features) whose response stays ~0
  for under/contrast after paired fine-tuning (ft_check).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import FACTOR_RANGES, KONIQ_IMG_DIR, KONIQ_SCORES, load_rgb, render  # noqa: E402


def stats(a):
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lin = np.clip(y, 1e-4, 1) ** 2.2
    mx, mn = a.max(-1), a.min(-1)
    chroma = mx - mn
    p = np.percentile(y, [1, 5, 25, 50, 75, 95, 99])
    return np.array([y.mean(), y.std(), *p, np.log(lin).mean(), (y < 0.02).mean(), (y > 0.98).mean(),
                     chroma.mean(), chroma.std(), p[5] - p[1]], np.float64)


def r2(yt, yp):
    return 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    args = ap.parse_args()
    s = pd.read_csv(KONIQ_SCORES).sample(n=args.n, random_state=1)
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ("under", "over", "contrast", "saturation")}
    for nm in s.image_name:
        a = np.asarray(load_rgb(os.path.join(KONIQ_IMG_DIR, nm), size=(256, 192)), np.float32) / 255.
        s0 = stats(a)
        for k in rows:
            lo, hi = FACTOR_RANGES[k]; v = rng.uniform(lo, hi)
            s1 = stats(render(a, k, v, rng))
            rows[k].append((s1, s1 - s0, v))
    from numpy.linalg import solve
    for k, R in rows.items():
        X1 = np.stack([r[0] for r in R]); X2 = np.hstack([X1, np.stack([r[1] for r in R])]); y = np.array([r[2] for r in R])
        n = len(y); tr = np.arange(n) < int(0.7 * n)
        out = {}
        for name, X in (("single", X1), ("paired", X2)):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; Z = (X - mu) / sd
            Z = np.hstack([Z, Z ** 2, np.ones((n, 1))])  # quadratic ridge
            w = solve(Z[tr].T @ Z[tr] + 1.0 * np.eye(Z.shape[1]), Z[tr].T @ y[tr])
            out[name] = round(float(r2(y[~tr], Z[~tr] @ w)), 3)
        print(k, "held-out R^2", out, flush=True)


if __name__ == "__main__":
    main()
