"""v2 (supplementary): mix_v2 + mix_v2_additivity in paper/fig. Candidate figure (mixed degradations), in the spirit of SARQUE Fig. 3 (ref. 022): images + per-attribute radar.

PhysIQA analogue: three clean KADID-10k test references receive one, two and three physical degradations at known
levels (renderers of the training code, exact units). Each tile shows Q and the impairment budget I_k (stacked bar,
one colour per factor); a radar per row overlays I_k of the four conditions. Panel (b) quantifies recovery on random
mixtures over all 16 test references.

    python -m analysis.figures.make_cand_mix            # uses cache mix_stats.npz if present
    python -m analysis.figures.make_cand_mix --recompute
"""
import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import spearmanr

from physiqa.data import FACTOR_RANGES, kadid_table, render  # noqa: E402
from analysis.domain_eval import load  # noqa: E402
from analysis.metric_compare import physiqa  # noqa: E402
from physiqa.paths import DATA_ROOT, FIG_DIR  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
KD = os.path.join(DATA_ROOT, "kadid10k/images")
RED = "#c0141c"
FCOL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd",
            contrast="#8c564b", saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
FNAME = dict(noise="noise", blur="blur", compression="JPEG", under="under-exp.", over="over-exp.", contrast="contrast",
             saturation="saturation", pixelate="pixelate", sharpen="sharpen", color_shift="colour shift")
FABBR = dict(noise="N", blur="B", compression="J", under="UE", over="OE", contrast="Ct", saturation="Sa",
             pixelate="Px", sharpen="Sh", color_shift="CS")
# physical application order (optics -> photometric -> sensor -> codec)
ORDER = ["blur", "pixelate", "under", "over", "contrast", "saturation", "sharpen", "color_shift", "noise", "compression"]


def degrade(a, fs, seed=0):
    """a: HxWx3 float in [0,1]; fs: {factor: value in physical units}. Contrast / saturation are reduced (c, s = 2^-v)
    so the direction is fixed; all other factors use the training renderer data.render."""
    rng = np.random.default_rng(seed)
    for f in ORDER:
        if f not in fs:
            continue
        if f in ("contrast", "saturation"):
            y = 0.299 * a[..., 0:1] + 0.587 * a[..., 1:2] + 0.114 * a[..., 2:3]
            mu = y.mean() if f == "contrast" else y
            a = np.clip(mu + 2.0 ** (-fs[f]) * (a - mu), 0, 1).astype(np.float32)
        else:
            a = render(a, f, fs[f], rng).astype(np.float32)
    return a


def lvl(f, v):
    return dict(noise=f"$\\sigma$={v:g}", blur=f"{v:g} px", compression=f"q={100 - v:g}", under=f"-{v:g} EV",
                over=f"+{v:g} EV", contrast=f"$2^{{-{v:g}}}$", saturation=f"$2^{{-{v:g}}}$", pixelate=f"{2 ** v:g} px",
                sharpen=f"g={v:g}", color_shift=f"{v:g} px")[f]


ROWS = [  # (reference, cumulative list of (factor, value))
    ("I15", [("blur", 1.5), ("compression", 70), ("noise", 8)]),
    ("I55", [("under", 1.5), ("noise", 10), ("contrast", 1.0)]),
    ("I60", [("contrast", 1.0), ("saturation", 1.5), ("blur", 1.5)]),
]

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01")
ap.add_argument("--recompute", action="store_true"); args = ap.parse_args()
dev = torch.device("cuda"); m = physiqa(args.run).to(dev).eval(); F = list(m.factors); K = len(F)


@torch.no_grad()
def run(a):
    o = m(torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].to(dev))
    return float(o["q"][0]), o["imp"][0].float().cpu().numpy()


# ---------------- qualitative rows ----------------
rows = []
for ref, steps in ROWS:
    a0 = np.asarray(load(f"{KD}/{ref}.png"), np.float32) / 255.
    conds = [({}, a0)]
    for n in range(1, 4):
        fs = dict(steps[:n]); conds.append((fs, degrade(a0, fs, seed=1)))
    rows.append([(fs, img, *run(img)) for fs, img in conds])

# ---------------- quantitative: random mixtures on all test references ----------------
cache = os.path.join(OUT, "mix_stats.npz")
if args.recompute or not os.path.exists(cache):
    dk = kadid_table(seed=0); refs = sorted(dk[dk.split == "test"].ref_img.unique())
    rng = np.random.default_rng(0); recs = []
    for ri, r in enumerate(refs):
        a0 = np.asarray(load(f"{KD}/{r}"), np.float32) / 255.; _, I0 = run(a0)
        combos = [c for n in (1, 2) for c in itertools.combinations(range(K), n)]
        tri = list(itertools.combinations(range(K), 3)); combos += [tri[i] for i in rng.choice(len(tri), 40, replace=False)]
        for c in combos:
            fs = {}
            for k in c:  # level drawn in [40%, 80%] of the training range, in physical units
                lo, hi = FACTOR_RANGES[F[k]]; fs[F[k]] = round(lo + rng.uniform(0.4, 0.8) * (hi - lo), 2)
                if F[k] == "color_shift":
                    fs[F[k]] = float(round(fs[F[k]]))
            seed = int(rng.integers(1 << 30))
            q, I = run(degrade(a0, fs, seed))
            alone = np.full(K, np.nan)
            if len(c) > 1:
                for k in c:
                    alone[k] = run(degrade(a0, {F[k]: fs[F[k]]}, seed))[1][k] - I0[k]
            mask = np.zeros(K, bool); mask[list(c)] = True
            recs.append((ri, len(c), mask, I, I0, alone))
        print(f"{ri + 1}/{len(refs)} {r}", flush=True)
    np.savez(cache, ref=np.array([x[0] for x in recs]), n=np.array([x[1] for x in recs]),
             mask=np.stack([x[2] for x in recs]), I=np.stack([x[3] for x in recs]),
             I0=np.stack([x[4] for x in recs]), alone=np.stack([x[5] for x in recs]))
S = np.load(cache)
nS, mask, I, I0, alone = S["n"], S["mask"], S["I"], S["I0"], S["alone"]
dI = I - I0


def recall(score):
    out = {}
    for n in (1, 2, 3):
        sel = nS == n; top = np.argsort(-score[sel], 1)[:, :n]
        hit = np.take_along_axis(mask[sel], top, 1).sum(1) / n
        out[n] = (hit.mean(), (hit == 1).mean())
    return out


rec_d, rec_raw = recall(dI), recall(I)
mix = nS > 1; xs = alone[mix][mask[mix]]; ys = dI[mix][mask[mix]]
fk = np.tile(np.arange(K), (mix.sum(), 1))[mask[mix]]
rho_add = spearmanr(xs, ys).correlation
# proportion: share of each injected factor in the mix vs share when measured alone
sh_mix, sh_al = [], []
for i in np.where(mix)[0]:
    k = np.where(mask[i])[0]; a_ = np.clip(alone[i, k], 1e-6, None); d_ = np.clip(dI[i, k], 1e-6, None)
    sh_mix += list(d_ / d_.sum()); sh_al += list(a_ / a_.sum())
rho_share = spearmanr(sh_al, sh_mix).correlation
per_f = {F[k]: recall_k for k, recall_k in enumerate(
    [(np.argsort(-dI[(nS == 1) & mask[:, k]], 1)[:, 0] == k).mean() for k in range(K)])}
lines = ["recovery of injected factors (16 KADID test refs, levels 40-80% of the training range)"]
for n in (1, 2, 3):
    lines.append(f"  n={n} ({(nS == n).sum()} images): top-n precision dI {rec_d[n][0]:.3f} (all correct {rec_d[n][1]:.3f}); "
                 f"raw I {rec_raw[n][0]:.3f} (all correct {rec_raw[n][1]:.3f}); chance {n / K:.2f}")
lines.append(f"  additivity: Spearman dI_k(mix) vs dI_k(alone) = {rho_add:.3f} (n={len(xs)})")
lines.append(f"  proportion: Spearman share-in-mix vs share-alone = {rho_share:.3f}")
lines.append("  single-factor top-1 per factor (dI): " + ", ".join(f"{k} {v:.2f}" for k, v in per_f.items()))
for r, (ref, steps) in zip(rows, ROWS):
    for j, (fs, _, q, Ik) in enumerate(r):
        top = [F[t] for t in np.argsort(-Ik)[:max(1, len(fs))]]
        lines.append(f"  {ref} cond{j}: Q={q:.3f} injected={list(fs)} top={top} I={np.round(Ik, 3).tolist()}")
open(os.path.join(OUT, "mix_numbers.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# ---------------- figure v2 (supplementary): no per-tile match labels, larger I_k bars, additivity split out ----------------
FIG = FIG_DIR
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
fig = plt.figure(figsize=(7.16, 6.9))
gt = GridSpec(3, 5, width_ratios=[1, 1, 1, 1, 1.0], wspace=0.04, hspace=0.14, left=0.005, right=0.975, top=0.968, bottom=0.33)
xmax = max(Ik.sum() for r in rows for *_, Ik in r) * 1.22
ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
ccol = ["0.6", "#f2a3a7", "#de4b52", RED]
for ri, r in enumerate(rows):
    for j, (fs, img, q, Ik) in enumerate(r):
        sub = GridSpecFromSubplotSpec(2, 1, gt[ri, j], height_ratios=[1, 0.30], hspace=0.06)
        t = fig.add_subplot(sub[0]); t.imshow(img); t.set_xticks([]); t.set_yticks([])
        for s in t.spines.values():
            s.set_linewidth(0.4)
        f_, v_ = list(fs.items())[-1] if fs else (None, None)
        title = "clean reference" if not fs else ("" if len(fs) == 1 else "+ ") + f"{FNAME[f_]} {lvl(f_, v_)}"
        t.set_title(title, fontsize=7, pad=1.5, color="black" if not fs else FCOL[f_], weight="normal" if not fs else "bold")
        inj = {F.index(f) for f in fs}
        t.text(0.02, 0.03, f"$Q$ = {q:.2f}", transform=t.transAxes, fontsize=6.6, color="white", weight="bold", va="bottom",
               bbox=dict(boxstyle="square,pad=0.15", fc=RED, ec="none", alpha=0.9))
        b = fig.add_subplot(sub[1]); x = 0.
        for k in np.argsort(-Ik):
            b.barh(0, Ik[k], left=x, color=FCOL[F[k]], height=0.9, lw=0.6 if k in inj else 0,
                   ec="black", alpha=1 if (k in inj or not fs) else 0.45)
            if Ik[k] >= 0.095:
                b.text(x + Ik[k] / 2, 0, FABBR[F[k]], fontsize=6.2, color="white", weight="bold", ha="center", va="center")
            x += Ik[k]
        b.set_xlim(0, xmax); b.set_ylim(-0.5, 0.5); b.axis("off")
        b.text(x + xmax * 0.012, 0, f"{Ik.sum():.2f}", fontsize=6.2, va="center")
    pa = fig.add_subplot(gt[ri, 4], projection="polar")
    vmax = np.sqrt(max(Ik.max() for *_, Ik in r)) * 1.05
    for j, (fs, _, q, Ik) in enumerate(r):
        v = np.sqrt(np.r_[Ik, Ik[0]]); aa = np.r_[ang, ang[0]]
        pa.plot(aa, v, color=ccol[j], lw=0.9 if j < 3 else 1.3, zorder=3 + j)
        if j == 3:
            pa.fill(aa, v, color=RED, alpha=0.10)
    pa.set_ylim(0, vmax); pa.set_xticks(ang); pa.set_xticklabels([])
    pa.set_yticks(np.linspace(0, vmax, 4)[1:]); pa.set_yticklabels([]); pa.grid(lw=0.35, color="0.8")
    pa.spines["polar"].set_linewidth(0.4); pa.set_theta_offset(np.pi / 2); pa.set_theta_direction(-1)
    for k in range(K):
        pa.text(ang[k], vmax * 1.17, FABBR[F[k]], color=FCOL[F[k]], fontsize=6.6, weight="bold", ha="center", va="center")
    bx = pa.get_position(); pa.set_position([bx.x0 + 0.13 * bx.width, bx.y0 + 0.13 * bx.height, 0.74 * bx.width, 0.74 * bx.height])
hd = [plt.Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in F] + [plt.Line2D([], [], color=c, lw=1.2) for c in ccol]
fig.legend(hd, [f"{FABBR[f]} {FNAME[f]}" for f in F] + ["radar ($\sqrt{I_k}$): clean", "+1", "+2", "+3 factors"],
           loc="lower center", ncol=14, fontsize=6.2, frameon=False,
           bbox_to_anchor=(0.5, 0.268), handlelength=0.8, handletextpad=0.25, columnspacing=0.55)
gb = GridSpec(1, 2, width_ratios=[1.0, 1.15], wspace=0.22, left=0.065, right=0.995, top=0.215, bottom=0.055)
ax = fig.add_subplot(gb[0]); xx = np.arange(3); w = 0.26
ax.bar(xx - w, [rec_d[n][0] for n in (1, 2, 3)], w, color=RED, label="PhysIQA, $\Delta I$ vs clean")
ax.bar(xx, [rec_raw[n][0] for n in (1, 2, 3)], w, color="#e8898e", label="PhysIQA, raw $I$ (no reference)")
ax.bar(xx + w, [n / K for n in (1, 2, 3)], w, color="0.78", label="chance")
for i, n in enumerate((1, 2, 3)):
    ax.text(i - w, rec_d[n][0] + 0.02, f"{rec_d[n][0]:.2f}", ha="center", fontsize=6.2, color=RED)
    ax.text(i, rec_raw[n][0] + 0.02, f"{rec_raw[n][0]:.2f}", ha="center", fontsize=6.2, color="#d0646a")
ax.set_xticks(xx); ax.set_xticklabels(["1 factor", "2 factors", "3 factors"]); ax.set_ylim(0, 1.12); ax.set_xlim(-0.5, 4.4)
ax.set_ylabel("top-$n$ precision")
ax.legend(fontsize=6, frameon=False, loc="upper right", handlelength=0.8, bbox_to_anchor=(1.02, 1.02))
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("(b) injected factors among the top-$n$ $I_k$ (random mixtures, 16 refs)", fontsize=7, loc="left")
ax = fig.add_subplot(gb[1]); vals = [per_f[f] for f in F]
ax.bar(range(K), vals, color=[FCOL[f] for f in F], width=0.7)
for k, v in enumerate(vals):
    ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.8)
ax.set_xticks(range(K)); ax.set_xticklabels([FABBR[f] for f in F]); ax.set_ylim(0, 1.12)
ax.set_ylabel("top-1 accuracy"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("(c) single factor: top-1 $I_k$ is the injected one", fontsize=7, loc="left")
fig.text(0.005, 0.971, "(a)", fontsize=7.5, weight="bold", va="bottom")
out = os.path.join(FIG, "mix_v2")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print(out); plt.close(fig)

# additivity, separate single-column figure
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for k in range(K):
    s_ = fk == k; ax.scatter(xs[s_], ys[s_], s=3, color=FCOL[F[k]], lw=0, alpha=0.6, rasterized=True, label=FABBR[F[k]])
lim = np.percentile(np.r_[xs, ys], 99.7) * 1.1; ax.plot([0, lim], [0, lim], color="0.4", lw=0.5, ls="--")
ax.set_xlim(-0.02, lim); ax.set_ylim(-0.02, lim)
ax.set_xlabel("$\Delta I_k$, factor applied alone"); ax.set_ylabel("$\Delta I_k$, same factor in the mixture")
ax.text(0.03, 0.97, f"Spearman {rho_add:.2f} (n = {len(xs)})\nshare-in-mixture vs share-alone {rho_share:.2f}",
        transform=ax.transAxes, fontsize=6.4, va="top", color=RED)
ax.legend(fontsize=6, frameon=False, loc="lower right", ncol=2, markerscale=2.5, handletextpad=0.1, columnspacing=0.5)
ax.spines[["top", "right"]].set_visible(False)
fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.16)
out = os.path.join(FIG, "mix_v2_additivity")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print(out)
m = None; torch.cuda.empty_cache()
