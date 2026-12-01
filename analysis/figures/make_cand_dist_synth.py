"""Candidate figures (set B, synthetic): distribution of KADID-10k degradation types in the PhysIQA physical factor space.

Follows SHAMISA (TIP 2026, ref. 039) Fig. 3 (2-D t-SNE of image-level representations on KADID-10k, coloured by distortion
family, baseline vs proposed) and Fig. 8 (per-family views coloured by subtype), adapted to PhysIQA:

  cand_B1_tsne_kadid      : t-SNE of ARNIQA encoder features (4096-d) vs PhysIQA impairment vector I (10-d, physical
                            Shapley contributions). Colour = the physical factor the KADID type maps to (grey = no factor).
                            Number per panel: leave-one-reference-out 10-NN accuracy of the mapped factor label.
  cand_B2_levels_kadid    : per factor, distribution of the matching factor map theta_k (physical unit, spatial mean) over
                            KADID levels 0 (reference) .. 5, plus the same theta_k on the other types at levels 4-5 (grey),
                            and a last panel with the black-box TOPIQ score that mixes types. Numbers: Spearman(theta_k,
                            level) within mapped types, and AUC (mapped types L4-5 vs other types L4-5).
  cand_B3_subtype_kadid   : Fig. 8 analogue: for factors with several KADID subtypes, the 2-D t-SNE of I restricted to that
                            family, coloured by subtype and level.

Only the reference-disjoint KADID test split of seed 0 is used (the model saw the train split as auxiliary data).

    python -m analysis.figures.make_cand_dist_synth [--run koniq_v14bft_s01] [--recompute]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

from physiqa.data import KADID_TYPE2FACTOR, KADID_TYPE_NAMES, kadid_table  # noqa: E402
from physiqa.paths import DATA_ROOT, FIG_DIR  # noqa: E402

OUT = FIG_DIR
KD = os.path.join(DATA_ROOT, "kadid10k/images")
FACT = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
COL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd", contrast="#8c564b",
           saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
UNIT = dict(noise=("noise", "$\\sigma$, grey lev."), blur=("blur", "PSF, px"), compression=("compression", "100$-q$"),
            under=("under-exposure", "stops"), over=("over-exposure", "stops"), contrast=("contrast", "stops"),
            saturation=("saturation", "log$_2$"), pixelate=("pixelate", "octaves"), sharpen=("sharpen", "gain"),
            color_shift=("colour shift", "px"))
RED, GREY = "#c0141c", "#9a9a9a"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "axes.titlesize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42})


def compute(run, path):
    import pyiqa
    import torch
    import torch.nn.functional as F
    from analysis.domain_eval import load
    from analysis.metric_compare import physiqa
    dev = torch.device("cuda")
    t = kadid_table(seed=0); t = t[t.split == "test"].reset_index(drop=True)
    refs = pd.DataFrame(dict(dist_img=sorted(t.ref_img.unique())))
    refs["ref_img"] = refs.dist_img; refs["type"] = 0; refs["level"] = 0; refs["dmos"] = np.nan; refs["split"] = "test"
    t = pd.concat([refs, t[refs.columns]], ignore_index=True)
    m = physiqa(run).to(dev).eval(); assert list(m.factors) == FACT, m.factors
    tq = pyiqa.create_metric("topiq_nr", device=dev)
    ar = pyiqa.create_metric("arniqa", device=dev); net = ar.net
    feats = []

    def arniqa(x):  # same computation as pyiqa ARNIQA.forward, also returning the 4096-d encoder feature
        xa, xd = net._preprocess(x)
        fc = torch.hstack((F.normalize(net.encoder(xa), dim=1), F.normalize(net.encoder(xd), dim=1))).view(-1, net.feat_dim * 2)
        feats.append(fc.float().cpu().numpy()); return float(net._scale_score(net.regressor(fc)))
    Q, IMP, TH, TQ, AR = [], [], [], [], []
    with torch.no_grad():
        for i, r in enumerate(t.itertuples()):
            x = torch.from_numpy(np.asarray(load(os.path.join(KD, r.dist_img)), np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            o = m(x)
            Q.append(float(o["q"][0])); IMP.append(o["imp"][0].float().cpu().numpy())
            TH.append(o["theta"].float().mean((2, 3))[0].cpu().numpy())
            TQ.append(float(tq(x))); AR.append(arniqa(x))
            if i % 200 == 0:
                print(i, len(t), flush=True)
    np.savez_compressed(path, tab=t.to_records(index=False), q=np.array(Q), imp=np.stack(IMP), theta=np.stack(TH),
                        topiq=np.array(TQ), arniqa=np.array(AR), arfeat=np.concatenate(feats).astype(np.float16))
    del m, tq, ar; torch.cuda.empty_cache()


def knn_loro(X, y, groups, k=10):
    """Leave-one-reference-out k-NN accuracy (Euclidean, z-scored features)."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1) if X.shape[1] < 64 else (
        (X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * X @ X.T)
    D[groups[:, None] == groups[None, :]] = np.inf
    nn = np.argsort(D, 1)[:, :k]; pred = []
    for row in y[nn]:
        v, c = np.unique(row, return_counts=True); pred.append(v[np.argmax(c)])
    return float((np.array(pred) == y).mean())


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=300); plt.close(fig); print(f"{OUT}/{name}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01"); ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    cache = f"{OUT}/cache_kadid_test_{a.run}.npz"
    if a.recompute or not os.path.exists(cache):
        compute(a.run, cache)
    d = np.load(cache, allow_pickle=True); t = pd.DataFrame(d["tab"]); imp, th = d["imp"], d["theta"]
    t["factor"] = t.type.map(KADID_TYPE2FACTOR).fillna("none"); t.loc[t.type == 0, "factor"] = "ref"
    nums = {}

    # ---------------- B1: t-SNE, ARNIQA features vs PhysIQA impairment vector (Fig. 3 analogue) ----------------
    dist = (t.type > 0).values; tt = t[dist].reset_index(drop=True)
    y = tt.factor.values; g = tt.ref_img.values
    Xa = d["arfeat"].astype(np.float32)[dist]; Xp = imp[dist]
    Xa_p = Xa - Xa.mean(0); U, S, Vt = np.linalg.svd(Xa_p, full_matrices=False); Xa50 = U[:, :50] * S[:50]
    mapped = y != "none"
    acc = dict(arniqa=knn_loro(Xa50[mapped], y[mapped], g[mapped]), physiqa=knn_loro(Xp[mapped], y[mapped], g[mapped]))
    h45 = mapped & (tt.level.values >= 4)
    acc45 = dict(arniqa=knn_loro(Xa50[h45], y[h45], g[h45]), physiqa=knn_loro(Xp[h45], y[h45], g[h45]))
    nums["B1_knn_acc_mapped_factor"] = acc; nums["B1_knn_acc_mapped_factor_L45"] = acc45
    emb = {}
    for nm, X in (("arniqa", Xa50), ("physiqa", (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-8))):
        emb[nm] = TSNE(2, perplexity=30, init="pca", learning_rate=200, random_state=123).fit_transform(X)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.25))
    titles = dict(arniqa="ARNIQA encoder features (4096-d)", physiqa="PhysIQA impairments $I$ (10-d, physical)")
    for j, nm in enumerate(("arniqa", "physiqa")):
        e = emb[nm]; A = ax[j]
        A.scatter(e[~mapped, 0], e[~mapped, 1], s=2.0, c="#d0d0d0", lw=0, rasterized=True)
        for f in FACT:
            s = y == f
            A.scatter(e[s, 0], e[s, 1], s=2.0 + 0.9 * tt.level.values[s], c=COL[f], lw=0, alpha=0.85, rasterized=True)
        A.set_title(titles[nm], color=RED if nm == "physiqa" else "0.25", weight="bold" if nm == "physiqa" else "normal")
        A.text(0.02, 0.98, f"10-NN factor accuracy: all levels {acc[nm]:.2f}, levels 4-5 {acc45[nm]:.2f}",
               transform=A.transAxes, va="top", fontsize=7, zorder=5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        A.set_xticks([]); A.set_yticks([]); A.set_xlabel("t-SNE dim 1"); A.set_ylabel("t-SNE dim 2")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=COL[f], mec="none", label=UNIT[f][0]) for f in FACT]
    h.append(plt.Line2D([], [], ls="", marker="o", ms=4, mfc="#d0d0d0", mec="none", label="no factor (7 types)"))
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, handletextpad=0.1, columnspacing=0.9)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.93, bottom=0.17, wspace=0.08)
    save(fig, "cand_B1_tsne_kadid")

    # ---------------- B2: matching factor value theta_k across levels ----------------
    fig, ax = plt.subplots(2, 6, figsize=(7.16, 3.3))
    ax = ax.ravel(); nums["B2"] = {}
    for p, f in enumerate(FACT):
        A = ax[p]; k = FACT.index(f); types = sorted(tp for tp, ff in KADID_TYPE2FACTOR.items() if ff == f)
        own = t.type.isin(types).values; ref = (t.type == 0).values
        vals = [th[ref, k]] + [th[own & (t.level == L).values, k] for L in range(1, 6)]
        other = th[(~own) & (~ref) & (t.level >= 4).values, k]
        vp = A.violinplot(vals + [other], positions=list(range(6)) + [6.9], widths=0.8, showextrema=False)
        for i, b in enumerate(vp["bodies"]):
            b.set_facecolor(COL[f] if i < 6 else GREY); b.set_edgecolor("none")
            b.set_alpha(0.25 + 0.12 * i if i < 6 else 0.55)
        A.plot(range(6), [np.median(v) for v in vals], "-o", color=COL[f], ms=2, lw=0.8)
        A.plot([6.9], [np.median(other)], "o", color="0.35", ms=2)
        lv = np.concatenate([np.full(len(v), L) for L, v in enumerate(vals)]); rho = spearmanr(np.concatenate(vals), lv)[0]
        hi = th[own & (t.level >= 4).values, k]
        auc = roc_auc_score(np.r_[np.ones(len(hi)), np.zeros(len(other))], np.r_[hi, other])
        nums["B2"][f] = dict(types=[KADID_TYPE_NAMES[x] for x in types], rho_level=round(float(rho), 3), auc_vs_other=round(float(auc), 3))
        A.set_title(UNIT[f][0], color=COL[f], weight="bold", pad=2)
        A.text(0.03, 0.97, f"$\\rho$={rho:.2f}\nAUC={auc:.2f}", transform=A.transAxes, va="top", fontsize=6.5, linespacing=1.0)
        A.set_xticks(list(range(6)) + [6.9]); A.set_xticklabels(["R", "1", "2", "3", "4", "5", "o"], fontsize=6.5)
        A.tick_params(axis="y", labelsize=6.5, pad=1); A.set_xlim(-0.6, 7.5)
        A.set_ylabel(UNIT[f][1], fontsize=6.5, labelpad=1)
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    # black-box panels: TOPIQ and PhysIQA Q over levels, coloured by factor of the type (mixes types)
    for p, (nm, v, lab) in enumerate((("TOPIQ", d["topiq"], "score"), ("PhysIQA $Q$", d["q"], "score"))):
        A = ax[10 + p]; dist_m = (t.factor != "none").values & (t.type > 0).values
        rng = np.random.default_rng(0)
        for f in FACT:
            s = (t.factor == f).values
            A.scatter(t.level.values[s] + rng.uniform(-0.3, 0.3, s.sum()), v[s], s=0.8, c=COL[f], lw=0, alpha=0.6, rasterized=True)
        A.scatter(rng.uniform(-0.3, 0.3, (t.type == 0).sum()), v[(t.type == 0).values], s=0.8, c="k", lw=0)
        # how well does the score alone tell the factor at level 4-5? (k-NN on the 1-D score, by reference)
        s45 = dist_m & (t.level >= 4).values
        acc1 = knn_loro(v[s45][:, None], t.factor.values[s45], t.ref_img.values[s45])
        acc10 = knn_loro(imp[s45], t.factor.values[s45], t.ref_img.values[s45])
        nums["B2"][nm] = dict(knn_factor_acc_L45_score=round(acc1, 3), knn_factor_acc_L45_I=round(acc10, 3))
        A.set_title(nm, color=RED if "Phys" in nm else "0.25", weight="bold", pad=2)
        A.set_xlabel(f"factor acc. (L4-5) {acc1:.2f}", fontsize=6.5, labelpad=1, color=RED if "Phys" in nm else "0.25")
        A.set_xticks(range(6)); A.set_xticklabels(["R", "1", "2", "3", "4", "5"], fontsize=6.5)
        A.tick_params(axis="y", labelsize=6.5, pad=1); A.set_ylabel(lab, fontsize=6.5, labelpad=1)
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    fig.text(0.40, 0.005, "KADID-10k level (R = reference, o = other types at levels 4-5)", ha="center", fontsize=7)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.94, bottom=0.12, wspace=0.55, hspace=0.42)
    save(fig, "cand_B2_levels_kadid")

    # ---------------- B3: subtype views in factor space (Fig. 8 analogue) ----------------
    fams = [("blur", [1, 2, 3]), ("noise", [11, 12, 13, 14]), ("compression", [9, 10]), ("saturation", [7, 8]),
            ("brightness", [16, 17, 18]), ("spatial", [19, 20, 21, 22, 23])]
    SUBC = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 4.3)); ax = ax.ravel(); nums["B3_knn_subtype_acc"] = {}
    for p, (fam, types) in enumerate(fams):
        A = ax[p]; s = t.type.isin(types).values; X = imp[s]; X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        e = TSNE(2, perplexity=30, init="pca", learning_rate=200, random_state=123).fit_transform(X)
        ty = t.type.values[s]; lv = t.level.values[s]
        sacc = knn_loro(imp[s], ty, t.ref_img.values[s]); nums["B3_knn_subtype_acc"][fam] = round(sacc, 3)
        for i, tp in enumerate(types):
            q = ty == tp
            A.scatter(e[q, 0], e[q, 1], s=1.0 + 1.2 * lv[q], c=SUBC[i], lw=0, alpha=0.75, rasterized=True,
                      label=KADID_TYPE_NAMES[tp].replace("_", " "))
        A.set_title(fam, pad=2, weight="bold"); A.set_xticks([]); A.set_yticks([])
        A.text(0.02, 0.98, f"10-NN subtype acc. {sacc:.2f}", transform=A.transAxes, va="top", fontsize=6.5, zorder=5,
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        A.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3 if len(types) > 3 else len(types), frameon=False,
                 fontsize=6.5, markerscale=2.5, handletextpad=0.05, columnspacing=0.6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.10, wspace=0.06, hspace=0.42)
    save(fig, "cand_B3_subtype_kadid")
    pd.Series(nums).to_json(f"{OUT}/numbers_B_synth.json", indent=1); print(nums)


if __name__ == "__main__":
    main()
