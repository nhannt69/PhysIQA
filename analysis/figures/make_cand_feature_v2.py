"""Feature-space figure v2 (compact, 7.16 x 2.6 in), in the spirit of GraphIQA Fig. 6 (ref. 024).

KADID-10k test split (seed 0, 16 references never used in training): all distorted images that are present + refs.
Spaces (one pass, cached):
  PhysIQA: impairments I (10-D), mean theta / s_k (10-D), backbone pooled layer-4 (2048-D)
  TOPIQ-NR (pyiqa topiq_nr, KonIQ weights): input of the score head (256-D) = real IQA model feature
  ARNIQA (pyiqa arniqa): 4096-D encoder feature, pre-trained on synthetic distortions of the same families
  ImageNet ResNet-50: pooled layer-4 (2048-D), generic control
Numbers: leave-one-reference-out k-NN accuracy of the physical factor (k=5 and k=10, z-scored, Euclidean),
silhouette (levels 3-5), level order (Spearman of level vs distance to clean ref) and theta_k-vs-level Spearman.

Outputs (paper/fig): feature_v2.pdf/.png (main), feature_v2_levels.pdf/.png (supplementary, 10 factors vs level).
    python -m analysis.figures.make_cand_feature_v2 [--recompute]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as Fn
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier

from physiqa.data import KADID_TYPE2FACTOR, kadid_table  # noqa: E402
from analysis.domain_eval import load  # noqa: E402
from physiqa.paths import DATA_ROOT, FIG_DIR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = FIG_DIR
KD = os.path.join(DATA_ROOT, "kadid10k/images")
RED = "#c0141c"
FCOL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd",
            contrast="#8c564b", saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
FNAME = dict(noise="noise", blur="blur", compression="JPEG", under="under-exp.", over="over-exp.", contrast="contrast",
             saturation="saturation", pixelate="pixelate", sharpen="sharpen", color_shift="colour shift")
FACT = list(FCOL)

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01")
ap.add_argument("--recompute", action="store_true"); args = ap.parse_args()


def valid(f):
    try:
        with Image.open(f"{KD}/{f}") as im:
            im.load()
        return True
    except Exception:
        return False


dk = kadid_table(seed=0); te = dk[dk.split == "test"].reset_index(drop=True)
ok = te.dist_img.map(valid); te = te[ok].reset_index(drop=True)
refs = sorted(te.ref_img.unique()); N = len(te)
print(f"KADID test images used: n = {N} / {len(ok)} ({len(refs)} references)")
cache = os.path.join(HERE, "feature_v2_cache.npz")
if args.recompute or not os.path.exists(cache) or len(np.load(cache)["q"]) != N + len(refs):
    import pyiqa
    import torchvision
    from analysis.metric_compare import physiqa
    dev = torch.device("cuda")
    m = physiqa(args.run).to(dev).eval(); assert list(m.factors) == FACT
    grab = {}
    m.backbone.register_forward_hook(lambda mod, i, o: grab.__setitem__("bb", o[-1].float().mean((2, 3))))
    sc = m.scales.view(-1).cpu().numpy()
    tq = pyiqa.create_metric("topiq_nr", device=dev)  # KonIQ weights (pyiqa default)
    tq.net.score_linear.register_forward_pre_hook(lambda mod, i: grab.__setitem__("tq", i[0].float().mean(0)))
    ar = pyiqa.create_metric("arniqa", device=dev); arn = ar.net
    inet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
    inet.fc = torch.nn.Identity()
    mu_ = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); sd_ = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = {k: [] for k in ("q", "imp", "th", "bb", "tq", "tqs", "ar", "inet")}
    with torch.no_grad():
        for i, p in enumerate(list(te.dist_img) + refs):
            x = torch.from_numpy(np.asarray(load(f"{KD}/{p}"), np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            o = m(x)
            out["q"].append(float(o["q"][0])); out["imp"].append(o["imp"][0].float().cpu().numpy())
            out["th"].append(o["theta"].float().mean((2, 3))[0].cpu().numpy() / sc); out["bb"].append(grab["bb"][0].cpu().numpy())
            out["tqs"].append(float(tq(x))); out["tq"].append(grab["tq"].cpu().numpy())
            xa, xd = arn._preprocess(x)  # same as pyiqa ARNIQA.forward (as in make_cand_dist_synth.py)
            fc = torch.hstack((Fn.normalize(arn.encoder(xa), dim=1), Fn.normalize(arn.encoder(xd), dim=1))).view(-1, arn.feat_dim * 2)
            out["ar"].append(fc[0].float().cpu().numpy().astype(np.float16))
            out["inet"].append(inet((x - mu_) / sd_)[0].cpu().numpy())
            if i % 250 == 0:
                print(i, flush=True)
    np.savez(cache, **{k: np.array(v) for k, v in out.items()})
    m = tq = ar = arn = inet = None; torch.cuda.empty_cache()
C = np.load(cache)
S = {k: (C[k][:N].astype(np.float32), C[k][N:].astype(np.float32)) for k in ("imp", "th", "bb", "tq", "ar", "inet")}
R = {r: i for i, r in enumerate(refs)}
fac = te.type.map(KADID_TYPE2FACTOR).fillna("none").values
lev = te.level.values; grp = te.ref_img.map(R).values; mapped = fac != "none"; typ = te.type.values
y = np.array([FACT.index(f) if f != "none" else -1 for f in fac])


def z(X, ref):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    return (X - mu) / sd, (ref - mu) / sd


def knn(Zx, sub, k):
    pred = np.empty(sub.sum(), int); Zm, ym, gm = Zx[sub], y[sub], grp[sub]
    for g in np.unique(gm):  # leave-one-reference-out
        tr, tq_ = gm != g, gm == g
        pred[tq_] = KNeighborsClassifier(k).fit(Zm[tr], ym[tr]).predict(Zm[tq_])
    return (pred == ym).mean()


NAMES = {"inet": "ImageNet ResNet-50 (2048-D)", "tq": "TOPIQ-NR head input (256-D)", "ar": "ARNIQA encoder (4096-D)",
         "bb": "PhysIQA backbone (2048-D)", "imp": "PhysIQA I (10-D)", "th": "PhysIQA mean theta (10-D)"}
res = {}
hi = mapped & (lev >= 3)
for key, name in NAMES.items():
    Zx, Zr = z(*S[key])
    d = np.linalg.norm(Zx - Zr[grp], axis=1)
    rh = [spearmanr(lev[s], d[s]).correlation for t in np.unique(typ[mapped]) for g in range(len(refs))
          for s in [np.where((typ == t) & (grp == g))[0]] if len(s) >= 3]
    res[key] = dict(k5=knn(Zx, mapped, 5), k10=knn(Zx, mapped, 10), k5hi=knn(Zx, hi, 5),
                    sil=silhouette_score(Zx[hi], y[hi]), rho=np.nanmean(rh))
rth = [spearmanr(lev[s], S["th"][0][s, FACT.index(fac[s[0]])]).correlation for t in np.unique(typ[mapped])
       for g in range(len(refs)) for s in [np.where((typ == t) & (grp == g))[0]] if len(s) >= 3]
lines = [f"KADID-10k test split: n = {N} images ({len(refs)} refs), {mapped.sum()} with a physical factor (17 types -> 10 factors)",
         "LORO k-NN factor accuracy, z-scored Euclidean | 5-NN all | 10-NN all | 5-NN levels 3-5 | silhouette levels 3-5 | level order rho"]
lines += [f"  {NAMES[k]:30s} {v['k5']:.3f} | {v['k10']:.3f} | {v['k5hi']:.3f} | {v['sil']:.3f} | {v['rho']:.3f}" for k, v in res.items()]
lines.append(f"  theta_k of the mapped factor vs level: mean Spearman {np.nanmean(rth):.3f} (n = {len(rth)} ref x type)")
lines.append(f"  majority-class rate {np.bincount(y[mapped]).max() / mapped.sum():.3f}")
open(os.path.join(HERE, "feature_v2_numbers.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

emb_cache = os.path.join(HERE, "feature_v2_tsne.npz")
if args.recompute or not os.path.exists(emb_cache) or len(np.load(emb_cache)["Ep"]) != N:
    ts = lambda X: TSNE(2, perplexity=35, init="pca", random_state=0, learning_rate="auto").fit_transform(X)  # noqa: E731
    np.savez(emb_cache, Et=ts(PCA(50, random_state=0).fit_transform(z(*S["tq"])[0])), Ep=ts(z(*S["imp"])[0]))
E = np.load(emb_cache)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
sz = {1: 0.8, 2: 1.6, 3: 3, 4: 5, 5: 8}; al = {1: 0.30, 2: 0.45, 3: 0.6, 4: 0.75, 5: 0.9}


def scatter(ax, Em, title, key, label, physiqa_):
    s = ~mapped
    ax.scatter(Em[s, 0], Em[s, 1], s=0.8, color="0.85", lw=0, rasterized=True, zorder=1)
    for f in FACT:
        for L in range(1, 6):
            s = (fac == f) & (lev == L)
            ax.scatter(Em[s, 0], Em[s, 1], s=sz[L], color=FCOL[f], alpha=al[L], lw=0, rasterized=True, zorder=2)
        if label and ((fac == f) & (lev == 5)).any():
            mu = np.median(Em[(fac == f) & (lev == 5)], 0)
            ax.text(mu[0], mu[1], FNAME[f], fontsize=6, color=FCOL[f], weight="bold", ha="center", va="bottom", zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.4, foreground="white")])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    r = res[key]; col = RED if physiqa_ else "black"
    ax.set_title(title, fontsize=7, loc="left", pad=19, color=col)
    ax.text(0, 1.012, f"5-NN type acc. {100 * r['k5']:.1f}% (lev. 3-5: {100 * r['k5hi']:.1f}%), silh. {r['sil']:.2f}",
            transform=ax.transAxes, fontsize=6, va="bottom", color=RED if physiqa_ else "0.25")


fig = plt.figure(figsize=(7.16, 2.6))
gs = GridSpec(1, 3, width_ratios=[1, 1, 0.98], wspace=0.12, left=0.008, right=0.995, top=0.80, bottom=0.025)
a0 = fig.add_subplot(gs[0]); scatter(a0, E["Et"], "(a) TOPIQ-NR feature (256-D, KonIQ)", "tq", False, False)
a0.text(0, 1.058, f"other 5-NN: ImageNet {100 * res['inet']['k5']:.1f}%, PhysIQA backbone {100 * res['bb']['k5']:.1f}%, "
        f"ARNIQA {100 * res['ar']['k5']:.1f}%", transform=a0.transAxes, fontsize=5.8, va="bottom", color="0.4")
scatter(fig.add_subplot(gs[1]), E["Ep"], "(b) PhysIQA impairments $I$ (10-D)", "imp", True, True)
gc = GridSpecFromSubplotSpec(2, 1, gs[2], height_ratios=[1.0, 0.62], hspace=0.12)
ax = fig.add_subplot(gc[0]); KEY = ["noise", "blur", "compression", "saturation", "pixelate"]
for f in KEY:
    k = FACT.index(f); s = fac == f; th = S["th"][0]
    med = np.array([np.median(th[s & (lev == L), k]) for L in range(1, 6)])
    q1 = np.array([np.percentile(th[s & (lev == L), k], 25) for L in range(1, 6)]); q3 = np.array([np.percentile(th[s & (lev == L), k], 75) for L in range(1, 6)])
    nrm = med[-1]
    ax.plot(range(1, 6), med / nrm, color=FCOL[f], lw=1.1, marker="o", ms=2)
oth = np.array([np.median([np.median(np.delete(S["th"][0][(fac == f) & (lev == L)], FACT.index(f), 1), 1).mean() /
                            np.median(S["th"][0][(fac == f) & (lev == 5), FACT.index(f)]) for f in KEY]) for L in range(1, 6)])
ax.plot(range(1, 6), oth, color="0.5", lw=0.7, ls="--")
ax.set_xticks(range(1, 6)); ax.set_xlabel("KADID level", fontsize=6.3, labelpad=1); ax.tick_params(labelsize=6, length=1.5, pad=1)
ax.set_ylabel(r"$\bar\theta_k$ / level-5 value", fontsize=6.3, labelpad=1); ax.set_ylim(0, 1.12)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"(c) physical reading vs level ($\\rho$ = {np.nanmean(rth):.2f}, 10 factors)", fontsize=7, loc="left", pad=3, color=RED)
ax.text(5.05, oth[-1] + 0.03, "other\nfactors", fontsize=5.6, color="0.45", ha="right", va="bottom", linespacing=0.9)
lg = fig.add_subplot(gc[1]); lg.axis("off")
hf = [plt.Line2D([], [], ls="", marker="o", ms=3.6, color=FCOL[f]) for f in FACT] + \
     [plt.Line2D([], [], ls="", marker="o", ms=3.2, color="0.82")] + \
     [plt.Line2D([], [], ls="", marker="o", ms=np.sqrt(sz[L]) * 1.4, color="0.3", alpha=al[L]) for L in (1, 3, 5)]
lg.legend(hf, [FNAME[f] for f in FACT] + ["no factor", "level 1", "level 3", "level 5"], loc="center", ncol=4, fontsize=6,
          frameon=False, handletextpad=0.05, columnspacing=0.55, labelspacing=0.25, borderaxespad=0)
lg.set_position([lg.get_position().x0 - 0.01, 0.0, lg.get_position().width + 0.02, lg.get_position().height + 0.02])
out = os.path.join(FIG, "feature_v2")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print(out); plt.close(fig)

# ---------------- supplementary: all 10 factors vs level ----------------
fig, axs = plt.subplots(2, 5, figsize=(7.16, 2.3))
for i, f in enumerate(FACT):
    a = axs[i // 5, i % 5]; k = FACT.index(f); s = fac == f; th = S["th"][0]
    med = [np.median(th[s & (lev == L), k]) for L in range(1, 6)]
    q1 = [np.percentile(th[s & (lev == L), k], 25) for L in range(1, 6)]; q3 = [np.percentile(th[s & (lev == L), k], 75) for L in range(1, 6)]
    oth = np.median(np.delete(th[s], k, 1), 1)
    a.fill_between(range(1, 6), q1, q3, color=FCOL[f], alpha=0.25, lw=0)
    a.plot(range(1, 6), med, color=FCOL[f], lw=1.1, marker="o", ms=2)
    a.plot(range(1, 6), [np.median(oth[lev[s] == L]) for L in range(1, 6)], color="0.55", lw=0.7, ls="--")
    a.set_xticks(range(1, 6)); a.tick_params(labelsize=6, length=1.5, pad=1); a.set_ylim(bottom=0)
    a.set_title(FNAME[f], fontsize=7, color=FCOL[f], weight="bold", pad=2)
    a.spines[["top", "right"]].set_visible(False)
    if i // 5 == 1:
        a.set_xlabel("KADID level", fontsize=6.3, labelpad=1)
    if i % 5 == 0:
        a.set_ylabel(r"$\bar\theta_k / s_k$", fontsize=6.5)
fig.subplots_adjust(left=0.06, right=0.995, top=0.92, bottom=0.13, wspace=0.38, hspace=0.55)
out = os.path.join(FIG, "feature_v2_levels")
fig.savefig(out + ".pdf", dpi=300); fig.savefig(out + ".png", dpi=300); print(out)
