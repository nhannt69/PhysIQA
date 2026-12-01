"""Candidate figures: PhysIQA on restoration outputs.

  restoration_grid.{pdf,png} : rows = tasks, columns = Input, three restorers, GT. Same red zoom box in each column,
      zoom inset bottom-right. Under each image: method; PSNR/SSIM (grey); PhysIQA Q and the factor whose impairment
      exceeds the GT's the most, with its estimated physical level (red; "no excess impairment" if that excess < DI_MIN).
  restoration_bars.{pdf,png}  : mean Shapley impairment I_k per method (stacked, factor colours), one panel per task.

Image per row: the test image with the largest PSNR spread among the three shown restorers (selection does not look at
PhysIQA). Zoom box: window with the largest mean |best - worst restorer| difference times GT local texture.
    python -m analysis.restoration.make_fig_restoration
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from analysis.restoration.eval_restoration import build  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix"})
RED, GREY = "#c0141c", "0.35"
DI_MIN = 0.005  # below this excess impairment over the GT, report "no excess impairment"
FACT = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
FCOL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd", contrast="#8c564b",
            saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
UNIT = dict(noise=("noise", "grey lev."), blur=("blur", "px"), compression=("JPEG", "100-q"), under=("under", "stops"),
            over=("over", "stops"), contrast=("contrast", "stops"), saturation=("satur.", "log2"), pixelate=("pixelate", "oct."),
            sharpen=("sharpen", "gain"), color_shift=("col. shift", "px"))
ROWS = [("sr", "Super-resolution x4\n(Urban100)", ["Bicubic", "RRDB-PSNR", "ESRGAN"], "LR input (x4)"),
        ("denoise50", "Denoising $\\sigma$=50\n(CBSD68)", ["PromptIR", "AdaIR", "WaFIR"], "Noisy input"),
        ("derain", "Deraining\n(Rain100L)", ["PromptIR", "AdaIR", "WaFIR"], "Rainy input"),
        ("dehaze", "Dehazing\n(SOTS-outdoor)", ["PromptIR", "AdaIR", "MoCE-IR"], "Hazy input"),
        ("deblur", "Motion deblurring\n(GoPro)", ["AdaIR", "MoCE-IR", "Restormer"], "Blurry input")]


def img(x):
    return np.asarray(Image.open(x).convert("RGB")) if isinstance(x, str) else np.asarray(x)


def crop43(a):
    h, w = a.shape[:2]
    if w / h > 4 / 3:
        nw = int(round(h * 4 / 3)); x0 = (w - nw) // 2; return a[:, x0:x0 + nw], (0, x0)
    nh = int(round(w * 3 / 4)); y0 = (h - nh) // 2; return a[y0:y0 + nh], (y0, 0)


def zoom_box(imgs, gt):
    h, w = imgs[0].shape[:2]; s = int(min(h, w) * 0.26)
    diff = np.abs(imgs[0].astype(np.float32) - imgs[1].astype(np.float32)).mean(2)
    g = gt.astype(np.float32).mean(2); tex = np.sqrt(np.maximum(uniform_filter(g ** 2, s) - uniform_filter(g, s) ** 2, 0))
    sc = uniform_filter(diff, s) * tex; half = s // 2  # restorer disagreement weighted by GT texture (avoid flat sky)
    mask = np.zeros_like(sc, bool); mask[half:h - half, half:w - half] = True
    mask[int(h * 0.50) - half:, int(w * 0.52) - half:] = False  # keep the box away from the inset (bottom-right)
    sc[~mask] = -1; cy, cx = np.unravel_index(np.argmax(sc), sc.shape)
    return cy - half, cx - half, s


def main():
    d = pd.concat([pd.read_csv(f"{HERE}/per_image_{t}.csv") for t, *_ in ROWS], ignore_index=True)
    fig, ax = plt.subplots(len(ROWS), 5, figsize=(7.16, 7.55))
    for r, (task, tname, meths, inlab) in enumerate(ROWS):
        dt = d[d.task == task]; piv = dt.pivot(index="image", columns="method", values="psnr")[meths]
        name = (piv.max(1) - piv.min(1)).idxmax()
        it = {i["name"]: i for i in build(task)[1]}[name]
        sel = dt[dt.image == name].set_index("method")
        cols = ["Input"] + meths + ["GT"]
        raw = [img(it[c]) for c in cols]  # WaFIR outputs are centre-cropped to x16 -> centre-crop all to a common size
        hmin = min(a.shape[0] for a in raw); wmin = min(a.shape[1] for a in raw)
        raw = [a[(a.shape[0] - hmin) // 2:(a.shape[0] - hmin) // 2 + hmin, (a.shape[1] - wmin) // 2:(a.shape[1] - wmin) // 2 + wmin] for a in raw]
        arrs = [crop43(a)[0] for a in raw]
        best, worst = sel.loc[meths, "psnr"].idxmax(), sel.loc[meths, "psnr"].idxmin()
        y0, x0, s = zoom_box([arrs[cols.index(best)], arrs[cols.index(worst)]], arrs[-1])
        gI = np.array([sel.loc["GT", f"I_{f}"] for f in FACT])
        for c, (meth, a) in enumerate(zip(cols, arrs)):
            t = ax[r, c]; h, w = a.shape[:2]
            t.imshow(a, extent=(0, w, h, 0)); t.set_xlim(0, w); t.set_ylim(h, 0); t.set_xticks([]); t.set_yticks([])
            for sp in t.spines.values():
                sp.set_linewidth(0.4)
            t.add_patch(Rectangle((x0, y0), s, s, fill=False, ec="red", lw=0.8))
            iw = 0.46 * w; ih = iw; ex = (w - iw - 1, w - 1, h - 1, h - ih - 1)
            t.imshow(a[y0:y0 + s, x0:x0 + s], extent=ex, interpolation="lanczos", zorder=3)
            t.add_patch(Rectangle((ex[0], ex[3]), iw, ih, fill=False, ec="red", lw=0.8, zorder=4))
            lab = inlab if meth == "Input" else ("Ground truth" if meth == "GT" else meth)
            row = sel.loc[meth]; q = row.Q
            if meth == "GT":
                fr = "reference"; red = f"$Q$ {q:.2f}"
            else:
                fr = f"{row.psnr:.2f} dB / {row.ssim:.3f}"
                dI = np.array([row[f"I_{f}"] for f in FACT]) - gI; k = int(np.argmax(dI))
                red = (f"$Q$ {q:.2f} | {UNIT[FACT[k]][0]} {row[f'th_{FACT[k]}']:.2f} {UNIT[FACT[k]][1]}" if dI[k] >= DI_MIN
                       else f"$Q$ {q:.2f} | no excess impairment")
            t.text(0.5, -0.025, lab, transform=t.transAxes, ha="center", va="top", fontsize=7, weight="bold")
            t.text(0.5, -0.135, fr, transform=t.transAxes, ha="center", va="top", fontsize=7, color=GREY)
            t.text(0.5, -0.245, red, transform=t.transAxes, ha="center", va="top", fontsize=7, color=RED)
            if c == 0:
                t.set_ylabel(tname, fontsize=7, labelpad=3, weight="bold")
        print(task, name, "best", best, "worst", worst)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.995, bottom=0.045, wspace=0.03, hspace=0.42)
    out = f"{HERE}/restoration_grid"; fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); plt.close(fig); print(out)
    bars(d)


SHORT = dict(sr="SR x4 (Urban100)", denoise50="Denoise $\sigma$=50 (CBSD68)", derain="Derain (Rain100L)",
             dehaze="Dehaze (SOTS-out)", deblur="Deblur (GoPro)")


def bars(d):
    tasks = [r for r in ROWS]
    fig, ax = plt.subplots(1, len(tasks), figsize=(7.16, 1.85), sharey=False)
    for i, (task, tname, meths, _) in enumerate(tasks):
        dt = d[d.task == task]; allm = [m for m in dt.method.unique() if m not in ("Input", "GT")]
        order = ["Input"] + allm + ["GT"]
        mean = dt.groupby("method")[[f"I_{f}" for f in FACT]].mean().loc[order]
        top = mean.drop("Input").sum(1).max() * 1.18; t = ax[i]
        for j, m in enumerate(order):
            bot = 0
            for f in FACT:
                v = mean.loc[m, f"I_{f}"]; t.bar(j, v, bottom=bot, color=FCOL[f], width=0.72, lw=0); bot += v
            if bot > top:
                t.text(j, top * 1.01, f"{bot:.2f}", ha="center", va="bottom", fontsize=6.5, color="black", clip_on=False)
        t.set_ylim(0, top); t.set_xticks(range(len(order)))
        t.set_xticklabels(["Input" if m == "Input" else ("GT" if m == "GT" else m) for m in order], rotation=55, ha="right", fontsize=6.5)
        t.set_title(SHORT[task], fontsize=7, pad=9)
        t.tick_params(axis="y", labelsize=6.5, length=2); t.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            t.spines[sp].set_visible(False)
        if i == 0:
            t.set_ylabel("mean impairment (stacked $I_k$)", fontsize=7)
    hs = [Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in FACT]
    fig.legend(hs, [UNIT[f][0] for f in FACT], ncol=10, loc="upper center", fontsize=6.6, frameon=False,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.76, bottom=0.30, wspace=0.34)
    out = f"{HERE}/restoration_bars"; fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); plt.close(fig); print(out)


if __name__ == "__main__":
    main()
