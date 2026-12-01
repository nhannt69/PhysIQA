"""Score every SAM crop (in-focus GT, out-of-focus input, 6 deblurred versions) with PhysIQA (Q, Shapley impairments I_k,
mean theta_k in physical units), NR metrics (TOPIQ-NR, NIQE, MUSIQ, CLIP-IQA) and FR metrics vs the in-focus scan
(PSNR, SSIM, LPIPS, plus PSNR after a least-squares gain/offset match, since defocus also lowers the echo amplitude).
For each out-of-focus input, an FR blur estimate sigma_fit (px) is fitted: argmin_s || a*G_s*GT + b - input ||.

    python -m analysis.sam_deblur.eval   -> per_image.csv (cached; delete the file to recompute)
"""
import os
import sys

import numpy as np
import pandas as pd
import pyiqa
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from analysis.metric_compare import physiqa  # noqa: E402
from physiqa.paths import DATA_ROOT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(DATA_ROOT, "sam_deblur/crops"); RS = os.path.join(DATA_ROOT, "sam_deblur/restored")
METHODS = ["RL-s1.5", "RL-s3", "Wiener-s2", "AdaIR", "MoCE-IR", "Restormer"]
SIG = np.r_[0, np.arange(0.25, 3, 0.25), np.arange(3, 12.1, 0.5)]


def grey(p):
    return np.asarray(Image.open(p).convert("L"), np.float64) / 255.


def gain_fit(x, g):
    A = np.c_[g.ravel(), np.ones(g.size)]; c, *_ = np.linalg.lstsq(A, x.ravel(), rcond=None)
    return (A @ c).reshape(g.shape)


def psnr(x, y):
    return 10 * np.log10(1.0 / np.mean((x - y) ** 2))


def psnr_gm(x, g):  # PSNR of x against GT after mapping GT by the best gain/offset
    return psnr(x, gain_fit(x, g))


def sigma_fit(x, g):
    err = [np.mean((x - gain_fit(x, gaussian_filter(g, s) if s > 0 else g)) ** 2) for s in SIG]
    return float(SIG[int(np.argmin(err))])


def main():
    out = f"{HERE}/per_image.csv"
    if os.path.exists(out):
        print("cached", out); return
    man = pd.read_csv(f"{HERE}/manifest.csv")
    dev = torch.device("cuda"); m = physiqa("koniq_v14bft_s01").to(dev).eval(); F = list(m.factors)
    NR = {n: pyiqa.create_metric(n, device=dev) for n in ("topiq_nr", "niqe", "musiq", "clipiqa")}
    FR = {n: pyiqa.create_metric(n, device=dev) for n in ("psnr", "ssim", "lpips")}
    T = lambda a: torch.from_numpy(np.repeat(a[None], 3, 0).astype(np.float32))[None].to(dev)  # noqa: E731

    def score(a, g=None):
        r = {}
        with torch.no_grad():
            x = T(a)
            r.update({k: float(f(x)) for k, f in NR.items()})
            if g is not None:
                gg = T(g); r.update({k: float(f(x, gg)) for k, f in FR.items()}); r["psnr_gm"] = psnr_gm(a, g)
            o = m(x)
        r["Q"] = float(o["q"][0])
        r.update({f"I_{f}": float(v) for f, v in zip(F, o["imp"][0].float().cpu().numpy())})
        r.update({f"th_{f}": float(v) for f, v in zip(F, o["theta"].float().mean((2, 3))[0].cpu().numpy())})
        return r

    rows = []
    for gname in sorted(man["gt"].unique()):
        rows.append(dict(kind="GT", method="GT", name=gname, gt=gname, **score(grey(f"{C}/gt/{gname}"))))
    print("GT done", flush=True)
    for i, r0 in man.iterrows():
        g = grey(f"{C}/gt/{r0['gt']}"); b = grey(f"{C}/blur/{r0['blur']}")
        meta = dict(name=r0["blur"], gt=r0["gt"], layer=r0["layer"], sample=r0["sample"], gate=r0["gate"], scan=r0["scan"],
                    dz_mm=r0["dz_mm"])
        rows.append(dict(kind="input", method="Input", sigma_fit=sigma_fit(b, g), **meta, **score(b, g)))
        for mth in METHODS:
            rows.append(dict(kind="restored", method=mth, **meta, **score(grey(f"{RS}/{mth}/{r0['blur']}"), g)))
        if i % 20 == 0:
            print(i, flush=True); torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows))
    del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
