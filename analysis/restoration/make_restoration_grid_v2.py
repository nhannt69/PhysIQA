"""v2 of the restoration figure (compact, <= 6.0 in tall at 7.16 in wide).

  <PHYSIQA_FIG_DIR>/restoration_v2.{pdf,png}
  <PHYSIQA_FIG_DIR>/restoration_bars_v2.{pdf,png}

Grid: rows = SR x4, denoise sigma=25, derain, dehaze (--dehaze task), deblur; columns = Input, three restorers, GT.
Two text lines per tile: (1) name (black, left) and PSNR/SSIM (grey, right); (2) red: PhysIQA Q and the factor with the
largest excess impairment over the GT, dI_k = I_k(img) - I_k(GT), with its estimated physical level theta_k. If no dI_k
reaches DI_MIN the tile reads "no excess impairment" (no contribution exceeds the ground truth).
Denoising row exception: the denoisers' largest dI is saturation/contrast (tiny global changes, not over-smoothing) and
their blur theta does not rise above the GT; the honest over-smoothing signal is residual noise falling BELOW the GT's
natural grain, so the denoising row prints the residual-noise level theta_noise for every tile (GT included).

Image per row: largest PSNR spread among the three shown restorers, restricted to images whose degraded input has the
task's nominal degradation as its top excess factor (pixelate / noise / over / contrast / blur); the restorer outputs'
PhysIQA scores play no part in the selection. Zoom box: largest |best - worst restorer| difference times GT texture.
    python -m analysis.restoration.make_restoration_grid_v2                                   # main: O-HAZE dehaze row
    python -m analysis.restoration.make_restoration_grid_v2 --dehaze dehaze --densest --suffix _sots   # alternative: densest SOTS image
"""
import argparse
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
from physiqa.paths import FIG_DIR  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix"})
RED, GREY = "#c0141c", "0.35"
DI_MIN = 0.005
OUTDIR = FIG_DIR
FACT = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
FCOL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd", contrast="#8c564b",
            saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
UNIT = dict(noise=("noise", "gl"), blur=("blur", "px"), compression=("JPEG", "100-q"), under=("under", "stops"),
            over=("over", "stops"), contrast=("contrast", "stops"), saturation=("satur.", "log2"), pixelate=("pixelate", "oct."),
            sharpen=("sharpen", "gain"), color_shift=("col. shift", "px"))
LEG = dict(noise="noise", blur="blur", compression="JPEG", under="under", over="over", contrast="contrast",
           saturation="satur.", pixelate="pixelate", sharpen="sharpen", color_shift="col. shift")
HAZE = {"dehaze": ("Dehazing\n(SOTS-out)", "Dehaze (SOTS-out)"), "densehaze": ("Dehazing\n(Dense-Haze)", "Dehaze (Dense-Haze)"),
        "ohaze": ("Dehazing\n(O-HAZE)", "Dehaze (O-HAZE)")}
SHORT = {"sr": "SR x4 (Urban100)", "denoise25": "Denoise $\\sigma$=25 (CBSD68)", "derain": "Derain (Rain100L)",
         "deblur": "Deblur (GoPro)", **{k: v[1] for k, v in HAZE.items()}}


def rows(dh):
    return [("sr", "SR x4\n(Urban100)", ["Bicubic", "RRDB-PSNR", "ESRGAN"], "LR input", "pixelate"),
            ("denoise25", "Denoising $\\sigma$=25\n(CBSD68)", ["PromptIR", "AdaIR", "WaFIR"], "Noisy input", "noise"),
            ("derain", "Deraining\n(Rain100L)", ["PromptIR", "AdaIR", "WaFIR"], "Rainy input", "over"),
            (dh, HAZE[dh][0], ["PromptIR", "AdaIR", "MoCE-IR"], "Hazy input", "contrast"),
            ("deblur", "Deblurring\n(GoPro)", ["AdaIR", "MoCE-IR", "Restormer"], "Blurry input", "blur")]


def img(x):
    return np.asarray(Image.open(x).convert("RGB")) if isinstance(x, str) else np.asarray(x)


def crop_ar(a, ar=1.5):
    h, w = a.shape[:2]
    if w / h > ar:
        nw = int(round(h * ar)); x0 = (w - nw) // 2; return a[:, x0:x0 + nw]
    nh = int(round(w / ar)); y0 = (h - nh) // 2; return a[y0:y0 + nh]


def zoom_box(imgs, gt):
    h, w = imgs[0].shape[:2]; s = int(min(h, w) * 0.30)
    diff = np.abs(imgs[0].astype(np.float32) - imgs[1].astype(np.float32)).mean(2)
    g = gt.astype(np.float32).mean(2); tex = np.sqrt(np.maximum(uniform_filter(g ** 2, s) - uniform_filter(g, s) ** 2, 0))
    sc = uniform_filter(diff, s) * tex; half = s // 2
    mask = np.zeros_like(sc, bool); mask[half:h - half, half:w - half] = True
    mask[int(h * 0.58) - half:, int(w * 0.64) - half:] = False  # keep the box away from the inset (bottom-right)
    sc[~mask] = -1; cy, cx = np.unravel_index(np.argmax(sc), sc.shape)
    return cy - half, cx - half, s


def input_dI(dt):
    g = dt[dt.method == "GT"].set_index("image")[[f"I_{f}" for f in FACT]]
    s = dt[dt.method == "Input"].set_index("image")[[f"I_{f}" for f in FACT]]
    return s - g.loc[s.index].values


def pick(dt, meths, nominal, densest=False):
    if densest:  # densest haze = lowest input PSNR (largest input-GT gap)
        dI = input_dI(dt); inp = dt[dt.method == "Input"].set_index("image").psnr; return inp.idxmin(), len(inp), len(inp)
    dI = input_dI(dt); ok = dI.index[(dI.values.argmax(1) == FACT.index(nominal)) & (dI.values.max(1) >= DI_MIN)]
    if len(ok) == 0:
        ok = dI.index
    piv = dt.pivot(index="image", columns="method", values="psnr")[meths].loc[ok]
    return (piv.max(1) - piv.min(1)).idxmax(), len(ok), len(dI)


def label(row, gI, task):
    if task.startswith("denoise"):
        return f"$Q$ {row.Q:.2f} | noise {row.th_noise:.2f} gl"
    if row.name == "GT":
        return f"$Q$ {row.Q:.2f}"
    dI = np.array([row[f"I_{f}"] for f in FACT]) - gI; k = int(np.argmax(dI))
    if dI[k] < DI_MIN:
        return f"$Q$ {row.Q:.2f} | no excess impairment"
    f = FACT[k]; return f"$Q$ {row.Q:.2f} | {UNIT[f][0]} {row[f'th_{f}']:.2f} {UNIT[f][1]}"


def grid(d, R, suffix="", densest=False):
    fig, ax = plt.subplots(len(R), 5, figsize=(7.16, 5.95))
    log = []
    for r, (task, tname, meths, inlab, nominal) in enumerate(R):
        dt = d[d.task == task]; name, n_ok, n_all = pick(dt, meths, nominal, densest and r == 3)
        it = {i["name"]: i for i in build(task)[1]}[name]
        sel = dt[dt.image == name].set_index("method"); cols = ["Input"] + meths + ["GT"]
        raw = [img(it[c]) for c in cols]
        hmin = min(a.shape[0] for a in raw); wmin = min(a.shape[1] for a in raw)
        raw = [a[(a.shape[0] - hmin) // 2:(a.shape[0] - hmin) // 2 + hmin, (a.shape[1] - wmin) // 2:(a.shape[1] - wmin) // 2 + wmin] for a in raw]
        arrs = [crop_ar(a) for a in raw]
        best, worst = sel.loc[meths, "psnr"].idxmax(), sel.loc[meths, "psnr"].idxmin()
        y0, x0, s = zoom_box([arrs[cols.index(best)], arrs[cols.index(worst)]], arrs[-1])
        gI = np.array([sel.loc["GT", f"I_{f}"] for f in FACT])
        for c, (meth, a) in enumerate(zip(cols, arrs)):
            t = ax[r, c]; h, w = a.shape[:2]
            t.imshow(a, extent=(0, w, h, 0)); t.set_xlim(0, w); t.set_ylim(h, 0); t.set_xticks([]); t.set_yticks([])
            for sp in t.spines.values():
                sp.set_linewidth(0.4)
            t.add_patch(Rectangle((x0, y0), s, s, fill=False, ec="red", lw=0.7))
            iw = 0.36 * w; ex = (w - iw - 1, w - 1, h - 1, h - iw - 1)
            t.imshow(a[y0:y0 + s, x0:x0 + s], extent=ex, interpolation="lanczos", zorder=3)
            t.add_patch(Rectangle((ex[0], ex[3]), iw, iw, fill=False, ec="red", lw=0.7, zorder=4))
            row = sel.loc[meth]
            lab = inlab if meth == "Input" else meth
            fr = "reference" if meth == "GT" else f"{row.psnr:.2f}/{row.ssim:.3f}"
            t.text(0.0, -0.03, lab, transform=t.transAxes, ha="left", va="top", fontsize=7, weight="bold")
            t.text(1.0, -0.03, fr, transform=t.transAxes, ha="right", va="top", fontsize=7, color=GREY)
            t.text(0.5, -0.175, label(row, gI, task), transform=t.transAxes, ha="center", va="top", fontsize=7, color=RED)
            if c == 0:
                t.set_ylabel(tname, fontsize=7, labelpad=2, weight="bold")
            log.append(dict(task=task, image=name, method=meth, label=label(row, gI, task).replace("$Q$", "Q"),
                            psnr=row.get("psnr", np.nan), ssim=row.get("ssim", np.nan), Q=row.Q, eligible=f"{n_ok}/{n_all}"))
        print(task, name, f"eligible {n_ok}/{n_all}")
    fig.subplots_adjust(left=0.05, right=0.997, top=0.997, bottom=0.058, wspace=0.025, hspace=0.36)
    out = f"{OUTDIR}/restoration_v2{suffix}"; fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); plt.close(fig)
    pd.DataFrame(log).to_csv(f"{HERE}/grid_v2{suffix}_tiles.csv", index=False, float_format="%.4f"); print(out)


def bars(d, R, suffix=""):
    fig, ax = plt.subplots(1, len(R), figsize=(7.16, 1.85))
    for i, (task, *_r) in enumerate(R):
        dt = d[d.task == task]; allm = [m for m in dt.method.unique() if m not in ("Input", "GT")]
        order = ["Input"] + allm + ["GT"]
        mean = dt.groupby("method")[[f"I_{f}" for f in FACT]].mean().loc[order]
        top = mean.drop("Input").sum(1).max() * 1.18; t = ax[i]
        for j, m in enumerate(order):
            bot = 0
            for f in FACT:
                v = mean.loc[m, f"I_{f}"]; t.bar(j, v, bottom=bot, color=FCOL[f], width=0.72, lw=0); bot += v
            if bot > top:
                t.text(j, top * 1.01, f"{bot:.2f}", ha="center", va="bottom", fontsize=6.5, clip_on=False)
        t.set_ylim(0, top); t.set_xticks(range(len(order)))
        t.set_xticklabels(order, rotation=55, ha="right", fontsize=6.5); t.set_title(SHORT[task], fontsize=7, pad=9)
        t.tick_params(axis="y", labelsize=6.5, length=2); t.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            t.spines[sp].set_visible(False)
        if i == 0:
            t.set_ylabel("mean impairment (stacked $I_k$)", fontsize=7)
    hs = [Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in FACT]
    fig.legend(hs, [LEG[f] for f in FACT], ncol=10, loc="upper center", fontsize=6.6, frameon=False,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.76, bottom=0.30, wspace=0.34)
    out = f"{OUTDIR}/restoration_bars_v2{suffix}"; fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); plt.close(fig); print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dehaze", default="ohaze"); ap.add_argument("--suffix", default="")
    ap.add_argument("--densest", action="store_true", help="dehaze row: pick the image with the lowest input PSNR"); a = ap.parse_args()
    R = rows(a.dehaze)
    d = pd.concat([pd.read_csv(f"{HERE}/per_image_{t}.csv") for t, *_ in R], ignore_index=True)
    grid(d, R, a.suffix, a.densest); bars(d, R, a.suffix)
