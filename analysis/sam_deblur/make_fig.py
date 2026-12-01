"""Candidate figure: real SAM defocus -> deblurring grid. Columns: out-of-focus input, 3 controlled classical deconvolutions,
3 zero-shot learned restorers, in-focus scan (GT). For each example: full 512 crop with the red zoom box, then the zoom.
Under each zoom: PSNR/SSIM vs in-focus scan (grey), PhysIQA Q (red) and its residual blur theta_blur in px (orange).

    python -m analysis.sam_deblur.make_fig [--ex top4_o1_g4.png bot2_o7_g3.png] [--box y x size ...]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image
from physiqa.paths import DATA_ROOT, FIG_DIR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(DATA_ROOT, "sam_deblur/crops"); RS = os.path.join(DATA_ROOT, "sam_deblur/restored")
OUT = os.path.join(FIG_DIR, "sam_deblur")
COLS = [("Input", "Out of focus"), ("RL-s1.5", "RL $\\sigma$=1.5$^\\dagger$"), ("RL-s3", "RL $\\sigma$=3$^\\dagger$"),
        ("Wiener-s2", "Wiener $\\sigma$=2$^\\dagger$"), ("AdaIR", "AdaIR"), ("MoCE-IR", "MoCE-IR"), ("Restormer", "Restormer"),
        ("GT", "In focus (GT)")]
RED, ORANGE = "#c0141c", "#ff7f0e"

ap = argparse.ArgumentParser()
ap.add_argument("--ex", nargs="+", default=["top4_o1_g4.png", "bot2_o7_g3.png"])
ap.add_argument("--box", nargs="+", type=int, default=[176, 176, 128, 176, 176, 128])
a = ap.parse_args()
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix"})
D = pd.read_csv(f"{HERE}/per_image.csv")
man = pd.read_csv(f"{HERE}/manifest.csv").set_index("blur")

ne = len(a.ex); nc = len(COLS)
fig = plt.figure(figsize=(7.16, 2.28 * ne))
hr = []
for _ in range(ne):
    hr += [1, 1, 0.42]
gs = fig.add_gridspec(3 * ne, nc, height_ratios=hr, hspace=0.04, wspace=0.04, left=0.005, right=0.995, top=0.955, bottom=0.0)
for e, name in enumerate(a.ex):
    y, x, s = a.box[3 * e:3 * e + 3]; gt = man.loc[name, "gt"]; r0 = man.loc[name]
    dz = r0["dz_mm"]
    for c, (meth, lab) in enumerate(COLS):
        p = f"{C}/gt/{gt}" if meth == "GT" else f"{C}/blur/{name}" if meth == "Input" else f"{RS}/{meth}/{name}"
        im = np.asarray(Image.open(p).convert("L"))
        row = D[(D.method == meth) & (D.name == (gt if meth == "GT" else name))].iloc[0]
        t = fig.add_subplot(gs[3 * e, c]); t.imshow(im, cmap="gray", vmin=0, vmax=255); t.axis("off")
        t.add_patch(Rectangle((x, y), s, s, fill=False, ec="red", lw=0.8))
        if e == 0:
            t.set_title(lab, fontsize=7, pad=2)
        if c == 0:
            dzs = "n/a" if pd.isna(dz) else f"{dz:+.2f} mm"
            t.text(6, 8, f"{r0['layer'].capitalize()} S{r0['sample']}\n$\\Delta z$ {dzs}", color="white", fontsize=7, va="top", linespacing=1.1,
                   ha="left", bbox=dict(fc="black", alpha=0.55, lw=0, pad=0.8))
        z = fig.add_subplot(gs[3 * e + 1, c]); z.imshow(im[y:y + s, x:x + s], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        z.set_xticks([]); z.set_yticks([])
        for sp in z.spines.values():
            sp.set_color("red"); sp.set_linewidth(0.8)
        tx = fig.add_subplot(gs[3 * e + 2, c]); tx.axis("off")
        fr = "reference" if meth == "GT" else f"{row.psnr:.2f} dB / {row.ssim:.3f}"
        tx.text(0.5, 0.93, fr, ha="center", va="top", fontsize=7, color="0.35", transform=tx.transAxes)
        tx.text(0.5, 0.58, f"$Q$ {row.Q:.2f}", ha="center", va="top", fontsize=7, color=RED, weight="bold", transform=tx.transAxes)
        tx.text(0.5, 0.25, f"blur {row.th_blur:.2f} px", ha="center", va="top", fontsize=7, color=ORANGE, transform=tx.transAxes)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300); print(OUT)
