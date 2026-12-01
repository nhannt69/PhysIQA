"""Candidate figure (feature space), in the spirit of GraphIQA Fig. 6 (ref. 024): embedding of distortion types with
the level structure inside each cluster.

KADID-10k test split (16 references never used in training, seed 0) -> 2000 distorted images + 16 references.
Spaces: (i) black-box = pooled layer-4 feature of the same PhysIQA backbone (2048-D);
        (ii) PhysIQA factor space = the 10-D impairment vector I (and, reported, the 10-D mean theta / s_k).
Colour = physical factor that the KADID type maps to (data.KADID_TYPE2FACTOR); the 8 types without a factor are
light grey. Marker size and opacity grow with the level. Numbers: leave-one-reference-out 5-NN accuracy of the factor
label, silhouette, and level ordering (Spearman of level vs distance to the clean reference).

    python -m analysis.figures.make_cand_feature [--recompute]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.patheffects as pe
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier

from physiqa.data import KADID_TYPE2FACTOR, kadid_table  # noqa: E402
from analysis.domain_eval import load  # noqa: E402
from physiqa.paths import DATA_ROOT  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
KD = os.path.join(DATA_ROOT, "kadid10k/images")
RED = "#c0141c"
FCOL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd",
            contrast="#8c564b", saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
FNAME = dict(noise="noise", blur="blur", compression="JPEG", under="under-exp.", over="over-exp.", contrast="contrast",
             saturation="saturation", pixelate="pixelate", sharpen="sharpen", color_shift="colour shift")
FACT = list(FCOL)

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01")
ap.add_argument("--recompute", action="store_true"); args = ap.parse_args()
cache = os.path.join(OUT, "feature_cache.npz")
dk = kadid_table(seed=0); te = dk[dk.split == "test"].reset_index(drop=True)
def _valid(f):
    try:
        from PIL import Image
        with Image.open(f"{KD}/{f}") as im:
            im.load()
        return True
    except Exception:
        return False


ok = te.dist_img.map(_valid)
if not ok.all():
    print(f"WARNING: only {ok.sum()}/{len(te)} test images present locally; using those")
te = te[ok].reset_index(drop=True)
if args.recompute or not os.path.exists(cache) or len(np.load(cache)["q"]) != len(te) + te.ref_img.nunique():
    from analysis.metric_compare import physiqa
    dev = torch.device("cuda"); m = physiqa(args.run).to(dev).eval(); F = list(m.factors); assert F == FACT
    grab = {}
    m.backbone.register_forward_hook(lambda mod, i, o: grab.__setitem__("f", o[-1].float().mean((2, 3))))
    sc = m.scales.view(-1).cpu().numpy()

    @torch.no_grad()
    def feat(p):
        x = torch.from_numpy(np.asarray(load(p), np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        o = m(x)
        return (grab["f"][0].cpu().numpy(), o["imp"][0].float().cpu().numpy(),
                o["theta"].mean((2, 3))[0].float().cpu().numpy() / sc, float(o["q"][0]))
    out = {k: [] for k in ("bb", "imp", "th", "q")}
    for i, p in enumerate(list(te.dist_img) + sorted(te.ref_img.unique())):
        for k, v in zip(out, feat(f"{KD}/{p}")):
            out[k].append(v)
        if i % 250 == 0:
            print(i, flush=True)
    np.savez(cache, **{k: np.array(v) for k, v in out.items()})
    del m; torch.cuda.empty_cache()
C = np.load(cache); N = len(te)
BB, IMP, TH = C["bb"][:N], C["imp"][:N], C["th"][:N]
refs = sorted(te.ref_img.unique()); R = {r: i for i, r in enumerate(refs)}
BBr, IMPr, THr = C["bb"][N:], C["imp"][N:], C["th"][N:]
fac = te.type.map(KADID_TYPE2FACTOR).fillna("none").values
lev = te.level.values; grp = te.ref_img.map(R).values; mapped = fac != "none"
y = np.array([FACT.index(f) if f != "none" else -1 for f in fac])


def z(X, ref=None):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    return (X - mu) / sd, (None if ref is None else (ref - mu) / sd)


# generic black-box control: ImageNet ResNet-50 (not trained for IQA), pooled layer-4 feature
inet_cache = os.path.join(OUT, "feature_cache_imagenet.npz")
if args.recompute or not os.path.exists(inet_cache) or len(np.load(inet_cache)["f"]) != N + len(refs):
    import torchvision
    dev = torch.device("cuda")
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
    net.fc = torch.nn.Identity()
    mu_ = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); sd_ = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    fs = []
    with torch.no_grad():
        for p_ in list(te.dist_img) + refs:
            x = torch.from_numpy(np.asarray(load(f"{KD}/{p_}"), np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            fs.append(net((x - mu_) / sd_)[0].cpu().numpy())
    np.savez(inet_cache, f=np.array(fs)); net = None; torch.cuda.empty_cache()
IN = np.load(inet_cache)["f"]
spaces = {"ImageNet ResNet-50 (2048-D)": (IN[:N], IN[N:]), "PhysIQA backbone (2048-D)": (BB, BBr),
          "PhysIQA backbone PCA-10": None, "PhysIQA I (10-D)": (IMP, IMPr), "PhysIQA theta (10-D)": (TH, THr),
          "PhysIQA [I, theta] (20-D)": (np.c_[IMP, TH], np.c_[IMPr, THr])}
Zb, Zbr = z(BB, BBr); pca = PCA(10, random_state=0).fit(Zb); spaces["PhysIQA backbone PCA-10"] = (pca.transform(Zb), pca.transform(Zbr))
res = {}
for name, (X, Xr) in spaces.items():
    Zx, Zr = (X, Xr) if "PCA" in name else z(X, Xr)
    out_ = []
    for sub in (mapped, mapped & (lev >= 3)):
        pred = np.empty(sub.sum(), int); Zm, ym, gm = Zx[sub], y[sub], grp[sub]
        for g in np.unique(gm):  # leave-one-reference-out: neighbours never share content with the query
            tr, tq = gm != g, gm == g
            pred[tq] = KNeighborsClassifier(5).fit(Zm[tr], ym[tr]).predict(Zm[tq])
        out_ += [(pred == ym).mean(), silhouette_score(Zm, ym)]
    d = np.linalg.norm(Zx - Zr[grp], axis=1)  # distance to own clean reference
    rhos = [spearmanr(lev[s], d[s]).correlation for t in np.unique(te.type[mapped]) for g in range(len(refs))
            for s in [np.where((te.type.values == t) & (grp == g))[0]] if len(s) >= 3]
    res[name] = (*out_, np.nanmean(rhos))
# PhysIQA: level vs theta of the mapped factor (direct physical reading)
rth = [spearmanr(lev[s], TH[s, FACT.index(fac[s[0]])]).correlation for t in np.unique(te.type[mapped])
       for g in range(len(refs)) for s in [np.where((te.type.values == t) & (grp == g))[0]] if len(s) >= 3]
rho_th = np.nanmean(rth)
lines = [f"KADID-10k test split: {N} images, {len(refs)} refs, {mapped.sum()} with a physical factor (17 types -> 10 factors)",
         "space: LORO 5-NN factor acc. all | silhouette all | 5-NN levels 3-5 | silhouette levels 3-5 | mean Spearman(level, dist. to clean ref)"]
lines += [f"  {k:30s} {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {v[3]:.3f} | {v[4]:.3f}" for k, v in res.items()]
lines.append(f"  PhysIQA theta_k of the mapped factor vs level: mean Spearman {rho_th:.3f} (per ref x type, n={len(rth)})")
lines.append(f"  majority-class rate: all {np.bincount(y[mapped]).max() / mapped.sum():.3f}")
open(os.path.join(OUT, "feature_numbers.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# ---------------- embeddings ----------------
def tsne(X):
    return TSNE(2, perplexity=35, init="pca", random_state=0, learning_rate="auto").fit_transform(X)


emb_cache = os.path.join(OUT, "feature_tsne.npz")
if args.recompute or not os.path.exists(emb_cache) or len(np.load(emb_cache)["Eb"]) != N:
    Eb = tsne(PCA(50, random_state=0).fit_transform(Zb)); Ep = tsne(z(IMP)[0]); np.savez(emb_cache, Eb=Eb, Ep=Ep)
E = np.load(emb_cache); Eb, Ep = E["Eb"], E["Ep"]

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
fig = plt.figure(figsize=(7.16, 3.55))
gs = GridSpec(1, 3, width_ratios=[1, 1, 0.92], wspace=0.10, left=0.01, right=0.995, top=0.84, bottom=0.12)
sz = {1: 1.5, 2: 3, 3: 5, 4: 8, 5: 12}; al = {1: 0.30, 2: 0.45, 3: 0.6, 4: 0.75, 5: 0.9}


def scatter(ax, Em, title, key, ell):
    s = ~mapped
    ax.scatter(Em[s, 0], Em[s, 1], s=1.2, color="0.85", lw=0, rasterized=True, zorder=1)
    for f in FACT:
        for L in (1, 2, 3, 4, 5):
            s = (fac == f) & (lev == L)
            ax.scatter(Em[s, 0], Em[s, 1], s=sz[L], color=FCOL[f], alpha=al[L], lw=0, rasterized=True, zorder=2)
        s = fac == f
        if ell and (s & (lev == 5)).sum() > 0:  # factor name at the median of the level-5 points (GraphIQA labels clusters)
            mu = np.median(Em[s & (lev == 5)], 0)
            ax.text(mu[0], mu[1], FNAME[f], fontsize=6.4, color=FCOL[f], weight="bold", ha="center", va="bottom",
                    zorder=5, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    k, sil, k3, sil3, rl = res[key]
    ax.set_title(title, fontsize=7.4, loc="left", pad=21, color=RED if title.startswith("(b)") else "black")
    ax.text(0.0, 1.015, f"5-NN type acc. {100 * k:.1f}% (levels 3-5: {100 * k3:.1f}%)\nsilhouette {sil3:.2f} (levels 3-5)   level order $\\rho$ {rl:.2f}", transform=ax.transAxes,
            fontsize=6.4, va="bottom", linespacing=1.15, color=RED if title.startswith("(b)") else "0.25",
            )


scatter(fig.add_subplot(gs[0]), Eb, "(a) black-box: PhysIQA backbone feature (2048-D)", "PhysIQA backbone (2048-D)", False)
ax = fig.add_subplot(gs[1]); scatter(ax, Ep, "(b) PhysIQA: impairments $I$ (10-D)", "PhysIQA I (10-D)", True)
# legend (factors + level sizes) below the two scatters
hf = [plt.Line2D([], [], ls="", marker="o", ms=4, color=FCOL[f]) for f in FACT] + \
     [plt.Line2D([], [], ls="", marker="o", ms=3.5, color="0.85")]
fig.legend(hf, [FNAME[f] for f in FACT] + ["no factor (8 types)"], loc="lower left", ncol=6, fontsize=6.3, frameon=False,
           bbox_to_anchor=(0.005, -0.012), handletextpad=0.1, columnspacing=0.7)
hl = [plt.Line2D([], [], ls="", marker="o", ms=np.sqrt(sz[L]) * 1.3, color="0.3", alpha=al[L]) for L in (1, 3, 5)]
fig.legend(hl, ["level 1", "3", "5"], loc="lower left", ncol=3, fontsize=6.3, frameon=False,
           bbox_to_anchor=(0.50, -0.012), handletextpad=0.1, columnspacing=0.6)
# (c) level ordering inside each factor: theta_k / s_k of the mapped factor vs KADID level (median over refs and types)
gc = GridSpecFromSubplotSpec(5, 2, gs[2], hspace=0.55, wspace=0.30)
for i, f in enumerate(FACT):
    a = fig.add_subplot(gc[i % 5, i // 5]); k = FACT.index(f); s = fac == f
    med = [np.median(TH[s & (lev == L), k]) for L in range(1, 6)]
    q1 = [np.percentile(TH[s & (lev == L), k], 25) for L in range(1, 6)]; q3 = [np.percentile(TH[s & (lev == L), k], 75) for L in range(1, 6)]
    oth = np.median(np.delete(TH[s], k, 1), 1)  # other factors on the same images (should stay low)
    a.fill_between(range(1, 6), q1, q3, color=FCOL[f], alpha=0.25, lw=0)
    a.plot(range(1, 6), med, color=FCOL[f], lw=1.1, marker="o", ms=2)
    a.plot(range(1, 6), [np.median(oth[lev[s] == L]) for L in range(1, 6)], color="0.55", lw=0.7, ls="--")
    a.set_xticks([1, 3, 5]); a.set_xticklabels(["1", "3", "5"] if i % 5 == 4 else [], fontsize=6)
    a.tick_params(labelsize=6, length=1.5, pad=1); a.set_ylim(bottom=0)
    a.text(0.03, 0.93, FNAME[f], transform=a.transAxes, fontsize=6.3, color=FCOL[f], weight="bold", va="top")
    a.spines[["top", "right"]].set_visible(False)
fig.text(0.715, 0.93, "(c) $\\bar\\theta_k/s_k$ of the mapped factor vs level", fontsize=7.4, color=RED, va="bottom")
fig.text(0.715, 0.035, "KADID level", fontsize=6.4); fig.text(0.86, 0.035, "- - median of other 9 factors", fontsize=6, color="0.4")
out = os.path.join(OUT, "cand_feature")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print(out)
