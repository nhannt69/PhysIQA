"""Candidate figure: PhysIQA on the Basler robot camera (unseen imaging). python -m analysis.basler.make_fig [mode]
Top: the find-stage exposure ladder (one pose, 3000..6200 us, gain 0 dB).
Bottom: (a) theta_under [stops] vs exposure for the two 5-level ladders + all 363 two-level pairs;
        (b) Q and TOPIQ-NR vs exposure (two 5-level ladders, per-series min-max not applied: raw values);
        (c) Z sweep: theta_blur [px] vs camera descent, 60 sweeps (median and IQR) with TOPIQ."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from physiqa.paths import FIG_DIR  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__)); mode = sys.argv[1] if len(sys.argv) > 1 else "resize"
FIG = os.path.join(FIG_DIR, "basler_v14b")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
RED, GREY = "#c0141c", "#7a7a7a"; C_UNDER, C_BLUR, C_OVER = "#d62728", "#ff7f0e", "#9467bd"
man = pd.read_csv(os.path.join(OUT, "manifest.csv")); per = pd.read_csv(os.path.join(OUT, f"per_image_{mode}.csv"))
df = man.merge(per, on="file")
ex = df[df.kind == "exposure"]; zs = df[df.kind == "zsweep"]
lad = sorted(ex.groupby("series_id").filter(lambda g: len(g) == 5).series_id.unique())
g0 = ex[ex.series_id == lad[0]].sort_values("var")

fig = plt.figure(figsize=(7.16, 3.2))
gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.2], hspace=0.3, wspace=0.12, left=0.06, right=0.99, top=0.955, bottom=0.12)
for i, (_, r) in enumerate(g0.iterrows()):
    ax = fig.add_subplot(gs[0, i]); im = Image.open(r.file)
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.set_title(f"{int(r['var'])} $\\mu$s", pad=2)
    ax.text(0.02, 0.03, f"$Q$={r.Q:.3f}\n$\\theta_{{under}}$={r.theta_under:.2f} st", transform=ax.transAxes, color="white", fontsize=6.3,
            va="bottom", ha="left", bbox=dict(boxstyle="square,pad=0.15", fc=(0, 0, 0, 0.55), ec="none"))
sub = gs[1, :].subgridspec(1, 4, wspace=0.5)
SD = {k: df[k].std() for k in ("Q", "topiq_nr", "tenengrad")}  # pooled SD over all 1039 Basler frames


def std_change(frame, key, by, base):
    """per series: (metric - metric at the base level) / pooled SD; median and IQR over series per level."""
    v = frame.assign(d=frame.groupby("series_id")[key].transform(lambda c: c - c[frame.loc[c.index, by] == base].iloc[0]) / SD[key])
    return v.groupby(by).d.quantile([0.25, 0.5, 0.75]).unstack()


# (a) theta_under vs exposure
ax = fig.add_subplot(sub[0])
for sid, g in ex.groupby("series_id"):
    if len(g) == 2:
        g = g.sort_values("var"); ax.plot(np.log2(g["var"] / 3000), g.theta_under, color=C_UNDER, alpha=0.06, lw=0.5)
for k, sid in enumerate(lad):
    g = ex[ex.series_id == sid].sort_values("var")
    ax.plot(np.log2(g["var"] / 3000), g.theta_under, "o-", color=C_UNDER, ms=2.5, lw=1.0, mfc="white" if k else C_UNDER,
            label="5-level ladders" if k == 0 else None)
ax.plot([], [], color=C_UNDER, alpha=0.4, lw=0.6, label="pairs (n=363)")
ax.set_xlabel("exposure vs 3000 $\mu$s [stops]"); ax.set_ylabel(r"$\theta_{under}$ [stops]")
ax.set_title("(a) under-exposure factor", loc="left"); ax.legend(frameon=False, loc="upper right", handlelength=1.4)
# (b) standardised quality change vs exposure (ladders: points; pairs: median at each stop level)
ax = fig.add_subplot(sub[1]); ax.axhline(0, color="k", lw=0.4)
for key, c, mk, lab in (("Q", RED, "o", "PhysIQA $Q$"), ("topiq_nr", GREY, "^", "TOPIQ-NR")):
    for k, sid in enumerate(lad):
        g = ex[ex.series_id == sid].sort_values("var")
        ax.plot(np.log2(g["var"] / 3000), (g[key] - g[key].iloc[0]) / SD[key], mk + "-", color=c, ms=2.5, lw=1.0,
                mfc="white" if k else c, label=lab if k == 0 else None)
ax.set_xlabel("exposure vs 3000 $\mu$s [stops]"); ax.set_ylabel("change from 3000 $\mu$s [SD]")
ax.set_title("(b) quality, ladders", loc="left"); ax.legend(frameon=False, loc="upper left", handlelength=1.4)
# (c) theta_blur along the Z sweep
x = np.arange(5)
ax = fig.add_subplot(sub[2])
zz = zs.assign(db=zs.theta_blur - zs.groupby("series_id").theta_blur.transform(lambda c: c[zs.loc[c.index, "step"] == 0].iloc[0]))
q = zz.groupby("step").db.quantile([0.25, 0.5, 0.75]).unstack()
ax.axhline(0, color="k", lw=0.4)
ax.fill_between(x, q[0.25], q[0.75], color=C_BLUR, alpha=0.25, lw=0)
ax.plot(x, q[0.5], "o-", color=C_BLUR, ms=2.5, lw=1.0, label="median, IQR")
ax.set_xticks(x); ax.set_xticklabels([f"k{i}" for i in x]); ax.set_xlabel("Z level (camera lowered)")
ax.set_ylabel(r"$\Delta\theta_{blur}$ from k0 [px]"); ax.set_title(f"(c) blur factor, {zs.series_id.nunique()} sweeps", loc="left")
ax.legend(frameon=False, loc="upper left", handlelength=1.4)
# (d) standardised change from k0
ax = fig.add_subplot(sub[3]); ax.axhline(0, color="k", lw=0.4)
for key, c, mk, ls, lab in (("Q", RED, "o", "-", "PhysIQA $Q$"), ("topiq_nr", GREY, "^", "--", "TOPIQ-NR"),
                            ("tenengrad", "k", "s", ":", "gradient energy")):
    q = std_change(zs, key, "step", 0)
    ax.fill_between(x, q[0.25], q[0.75], color=c, alpha=0.12, lw=0); ax.plot(x, q[0.5], mk + ls, color=c, ms=2.3, lw=1.0, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"k{i}" for i in x]); ax.set_xlabel("Z level (camera lowered)")
ax.set_ylabel("change from k0 [SD]"); ax.set_title("(d) quality, sweeps", loc="left"); ax.legend(frameon=False, loc="lower left", handlelength=1.6)
os.makedirs(os.path.dirname(FIG), exist_ok=True)
fig.savefig(FIG + ".pdf"); fig.savefig(FIG + ".png", dpi=300); print(FIG)
