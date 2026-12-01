"""Basler robot-camera cross-domain test.

    python -m analysis.basler_eval --root <dir with scene folders> [--run koniq_v13_s01] [--out <dir>]

Layout: <root>/<scene>/{ref_*.ppm|png, focus_<lvl>_<k>.*, exp_<us>_<k>.*, gain_<db>_<k>.*} (+ optional .json, unused here).
Focus levels: m3..p3 (signed defocus steps, 0 = best focus) or z<mm>; exposure in microseconds; gain in dB.
Per series and scene:
  level trend : Spearman of the matching PhysIQA factor with the physical level
                focus -> theta_blur vs |steps| (or |z - z_ref|); exposure -> theta_under below and theta_over above the
                reference exposure (log2 ratio = stops); gain -> theta_noise vs dB
  Q trend     : Spearman of Q with the distance from the reference setting (expected negative)
  diagnosis   : argmax_k [I_k(x) - I_k(ref)] equals the series factor (chance 10%)
  metrics     : PSNR / SSIM / LPIPS of x against ref and NR metrics (TOPIQ, MUSIQ, NIQE), their trend with the level
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr

from analysis.metric_compare import physiqa
from physiqa.paths import RESULTS_DIR  # noqa: E402

SERIES_FACTOR = {"focus": "blur", "gain": "noise"}


def parse(name):
    b = os.path.splitext(os.path.basename(name))[0]
    if b.startswith("ref"):
        return "ref", 0.0
    m = re.match(r"(focus|exp|gain)_([a-z]?)(-?[0-9.]+)", b)
    if not m:
        return None, None
    s, pre, v = m.group(1), m.group(2), float(m.group(3))
    if s == "focus" and pre == "m":
        v = -v
    return s, v


CROP = False


def load512(p):
    """Long side 512 (default), or a native-resolution 512x512 centre crop (--crop) that keeps the camera's blur and
    noise scale, as for SIDD."""
    im = Image.open(p).convert("RGB")
    if CROP:
        w, h = im.size
        return im.crop((w // 2 - 256, h // 2 - 256, w // 2 + 256, h // 2 + 256))
    s = 512 / max(im.size)
    return im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC) if s < 1 else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--run", default="koniq_v13_s01")
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "basler"))
    ap.add_argument("--no_nr", action="store_true", help="skip pyiqa metrics (fast smoke test)")
    ap.add_argument("--ref_exp", type=float, default=None, help="exposure (us) of the ref frame; default median of the series")
    ap.add_argument("--crop", action="store_true", help="native-resolution 512x512 centre crop instead of resizing")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global CROP
    CROP = a.crop
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
    if not a.no_nr:
        import pyiqa
        NR = {n: pyiqa.create_metric(n, device=dev) for n in ("topiq_nr", "musiq", "niqe")}
        FR = {n: pyiqa.create_metric(n, device=dev) for n in ("psnr", "ssim", "lpips")}
    T = lambda im: torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)  # noqa: E731
    rows = []
    for sc in sorted(d for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d)):
        files = sorted(f for f in glob.glob(os.path.join(sc, "*")) if f.lower().endswith((".ppm", ".png", ".tif", ".tiff", ".jpg")))
        refs = [f for f in files if os.path.basename(f).startswith("ref")]
        if not refs:
            print("skip (no ref):", sc); continue
        y = load512(refs[0]); ty = T(y)
        with torch.no_grad():
            oy = m(ty)
        Iy = oy["imp"][0].float().cpu().numpy()
        for f in files:
            s, v = parse(f)
            if s is None:
                continue
            x = load512(f)
            if x.size != y.size:
                x = x.resize(y.size)
            tx = T(x)
            with torch.no_grad():
                o = m(tx)
            I = o["imp"][0].float().cpu().numpy(); th = o["theta"].mean((2, 3))[0].cpu().numpy()
            r = dict(scene=os.path.basename(sc), series=s, level=v, file=os.path.basename(f), Q=float(o["q"][0]),
                     diag=F[int(np.argmax(I - Iy))], **{f"theta_{k}": float(t) for k, t in zip(F, th)},
                     **{f"I_{k}": float(i) for k, i in zip(F, I)})
            if not a.no_nr:
                with torch.no_grad():
                    r.update({k: float(mt(tx)) for k, mt in NR.items()}); r.update({k: float(mt(tx, ty)) for k, mt in FR.items()})
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, f"basler_{a.run}.csv"), index=False)
    out = []
    for (sc, s), g in df[df.series != "ref"].groupby(["scene", "series"]):
        ref_lvl = 0.0
        if s == "exp":  # reference exposure = the ref file's exposure if recorded in its name, else the median level
            ref_lvl = a.ref_exp or float(np.median(g.level))
            stops = np.log2(g.level / ref_lvl)
            fac_val = np.where(stops < 0, g.theta_under, g.theta_over); dist = np.abs(stops)
            truth = np.where(stops < 0, "under", np.where(stops > 0, "over", "none"))
        else:
            dist = np.abs(g.level - ref_lvl) if s == "focus" else g.level
            fac_val = g[f"theta_{SERIES_FACTOR[s]}"]; truth = np.array([SERIES_FACTOR[s]] * len(g))
        keep = dist > 0
        rec = dict(scene=sc, series=s, n=len(g), factor_trend=spearmanr(dist, fac_val)[0], Q_trend=spearmanr(dist, g.Q)[0],
                   diag_acc=float(np.mean(g.diag.values[keep] == truth[keep])) if keep.any() else np.nan)
        for k in ("psnr", "ssim", "lpips", "topiq_nr", "musiq", "niqe"):
            if k in g:
                rec[f"{k}_trend"] = spearmanr(dist, g[k])[0]
        out.append(rec)
    t = pd.DataFrame(out).round(3); t.to_csv(os.path.join(a.out, f"summary_{a.run}.csv"), index=False)
    print(t.to_string(index=False))
    print("\nmean over scenes:\n", t.groupby("series").mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
