"""Summaries from per_image.csv -> stats.json, table_methods.csv, table_detect.csv, printed tables.

    python -m analysis.sam_deblur.analyze
"""
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(f"{HERE}/per_image.csv")
F = [c[2:] for c in D.columns if c.startswith("I_")]
NRM = {"PhysIQA Q": ("Q", 1), "TOPIQ-NR": ("topiq_nr", 1), "MUSIQ": ("musiq", 1), "CLIP-IQA": ("clipiqa", 1), "NIQE": ("niqe", -1)}
S = {}

# ---------- A. in-focus vs out-of-focus ----------
G = D[D.kind == "GT"].set_index("name"); X = D[D.kind == "input"].copy()
det = []
for lab, (c, sgn) in NRM.items():
    g = G.loc[X["gt"], c].to_numpy(); x = X[c].to_numpy()
    acc = float(np.mean(sgn * (g - x) > 0))
    y = np.r_[np.ones(len(G)), np.zeros(len(X))]; s = sgn * np.r_[G[c].to_numpy(), x]
    auc = float(roc_auc_score(y, s))
    rho_sig = float(spearmanr(sgn * x, -X.sigma_fit).statistic)
    det.append(dict(metric=lab, pair_acc=acc, auc=auc, srcc_vs_minus_sigma=rho_sig))
det = pd.DataFrame(det); det.to_csv(f"{HERE}/table_detect.csv", index=False); print(det.round(3).to_string(index=False))

X["dth_blur"] = X.th_blur.to_numpy() - G.loc[X["gt"], "th_blur"].to_numpy()
exc = X[[f"I_{f}" for f in F]].to_numpy() - G.loc[X["gt"], [f"I_{f}" for f in F]].to_numpy()
X["top_excess"] = [F[i] for i in exc.argmax(1)]
X["top_nr"] = [F[i] for i in X[[f"I_{f}" for f in F]].to_numpy().argmax(1)]
gtop = [F[i] for i in G[[f"I_{f}" for f in F]].to_numpy().argmax(1)]
near = X.sigma_fit <= 1.0
S["A"] = dict(
    n_pairs=int(len(X)), n_gt=int(len(G)), n_scans=int(X.groupby(["layer", "sample", "scan"]).ngroups),
    sigma_fit_median=float(X.sigma_fit.median()), sigma_fit_iqr=[float(X.sigma_fit.quantile(.25)), float(X.sigma_fit.quantile(.75))],
    frac_near_focus_sigma_le1=float(near.mean()),
    th_blur_gt_median=float(G.th_blur.median()), th_blur_in_median=float(X.th_blur.median()),
    frac_th_blur_rises=float((X.dth_blur > 0).mean()), frac_th_blur_rises_sigma_gt1=float((X.dth_blur[~near] > 0).mean()),
    srcc_th_blur_sigma_fit=float(spearmanr(X.th_blur, X.sigma_fit).statistic),
    srcc_th_blur_absdz=float(spearmanr(X.th_blur[X.dz_mm.notna()], X.dz_mm.abs()[X.dz_mm.notna()]).statistic),
    srcc_sigma_fit_absdz=float(spearmanr(X.sigma_fit[X.dz_mm.notna()], X.dz_mm.abs()[X.dz_mm.notna()]).statistic),
    srcc_Q_sigma_fit=float(spearmanr(X.Q, X.sigma_fit).statistic),
    top_excess_counts=X.top_excess.value_counts().to_dict(),
    top_excess_counts_sigma_gt1=X.top_excess[~near].value_counts().to_dict(),
    top_nr_counts_input=X.top_nr.value_counts().to_dict(), top_nr_counts_gt=pd.Series(gtop).value_counts().to_dict(),
    pair_acc_Q_sigma_gt1=float(np.mean(G.loc[X["gt"][~near], "Q"].to_numpy() > X.Q[~near].to_numpy())),
    pair_acc_Q_sigma_le1=float(np.mean(G.loc[X["gt"][near], "Q"].to_numpy() > X.Q[near].to_numpy())),
    I_mean_gt={f: float(G[f"I_{f}"].mean()) for f in F}, I_mean_in={f: float(X[f"I_{f}"].mean()) for f in F},
    th_mean_gt={f: float(G[f"th_{f}"].mean()) for f in F}, th_mean_in={f: float(X[f"th_{f}"].mean()) for f in F},
)
# per-sigma-bin
X["sbin"] = pd.cut(X.sigma_fit, [-0.1, 1, 2, 4, 13], labels=["<=1", "1-2", "2-4", ">4"])
sb = X.groupby("sbin", observed=True).agg(n=("Q", "size"), th_blur=("th_blur", "median"), dth_blur=("dth_blur", "median"),
                                           Q=("Q", "mean"), psnr=("psnr", "mean"))
print(sb.round(3)); S["A"]["by_sigma_bin"] = sb.reset_index().astype({"sbin": str}).to_dict("records")

# ---------- B. deblurring methods ----------
M = D[D.kind != "GT"]
order = ["Input", "RL-s1.5", "RL-s3", "Wiener-s2", "AdaIR", "MoCE-IR", "Restormer"]
cols = ["psnr", "psnr_gm", "ssim", "lpips", "topiq_nr", "niqe", "musiq", "clipiqa", "Q", "th_blur", "th_sharpen", "th_noise",
        "I_blur", "I_sharpen", "I_noise"]
tab = M.groupby("method")[cols].mean().loc[order]
gt_row = D[D.kind == "GT"][[c for c in cols if c in D]].mean(); tab.loc["GT (in focus)"] = gt_row
tab.to_csv(f"{HERE}/table_methods.csv"); print(tab.round(3).to_string())
tab_r = M.groupby("method")[cols].median().loc[order]; tab_r.to_csv(f"{HERE}/table_methods_median.csv")

rank = {}
for ref in ("psnr", "ssim", "lpips", "psnr_gm"):
    rs = -1 if ref == "lpips" else 1
    for lab, (c, sgn) in NRM.items():
        t = kendalltau(rs * tab.loc[order, ref], sgn * tab.loc[order, c]).statistic
        rank[f"{lab}|{ref}"] = float(t)
# per-image pairwise agreement with PSNR / SSIM / LPIPS over all method pairs (incl. Input)
P = M.pivot_table(index="name", columns="method", values=["psnr", "ssim", "lpips"] + [v[0] for v in NRM.values()])
agree = {}
for ref in ("psnr", "ssim", "lpips"):
    rs = -1 if ref == "lpips" else 1
    for lab, (c, sgn) in NRM.items():
        a = []
        for m1, m2 in itertools.combinations(order, 2):
            dr = rs * (P[(ref, m1)] - P[(ref, m2)]); dq = sgn * (P[(c, m1)] - P[(c, m2)])
            ok = dr.abs() > 1e-9; a.append(((np.sign(dr) == np.sign(dq)) & ok).sum() / ok.sum() * ok.sum())
            a[-1] = (a[-1], ok.sum())
        agree[f"{lab}|{ref}"] = float(sum(x for x, _ in a) / sum(n for _, n in a))
S["B"] = dict(kendall_method_rank=rank, pair_agreement=agree)
ag = pd.DataFrame([dict(metric=l, **{f"tau_{r}": rank[f"{l}|{r}"] for r in ("psnr", "ssim", "lpips")},
                        **{f"agree_{r}": agree[f"{l}|{r}"] for r in ("psnr", "ssim", "lpips")}) for l in NRM])
ag.to_csv(f"{HERE}/table_agreement.csv", index=False); print(ag.round(3).to_string(index=False))
# does Q see deconvolution ringing? fraction where sharpen impairment rises vs input
for mth in order[1:]:
    mm = M[M.method == mth].set_index("name"); ii = X.set_index("name").loc[mm.index]
    S["B"][f"{mth}_frac_th_blur_below_input"] = float((mm.th_blur < ii.th_blur).mean())
    S["B"][f"{mth}_frac_Q_above_input"] = float((mm.Q > ii.Q).mean())
    S["B"][f"{mth}_frac_psnr_above_input"] = float((mm.psnr > ii.psnr).mean())
    S["B"][f"{mth}_top_excess_vs_input"] = pd.Series(
        [F[i] for i in (mm[[f"I_{f}" for f in F]].to_numpy() - ii[[f"I_{f}" for f in F]].to_numpy()).argmax(1)]).value_counts().head(3).to_dict()
json.dump(S, open(f"{HERE}/stats.json", "w"), indent=1, default=str)
X.to_csv(f"{HERE}/per_pair_detect.csv", index=False)
print(json.dumps({k: v for k, v in S["A"].items() if not isinstance(v, (dict, list)) or k.startswith("top")}, indent=1, default=str))
print(json.dumps({k: v for k, v in S["B"].items() if "frac" in k or "excess" in k}, indent=1, default=str))

# ---------- within-series (same sample, same gate) trends vs defocus distance ----------
W = []
for k, g in X[X.dz_mm.notna()].groupby(["layer", "sample", "gate"]):
    if len(g) < 3:
        continue
    ad = g.dz_mm.abs()
    W.append(dict(series=f"{k[0]}{k[1]}_g{k[2]}", n=len(g), sigma_vs_dz=spearmanr(g.sigma_fit, ad).statistic,
                  thblur_vs_dz=spearmanr(g.th_blur, ad).statistic, thblur_vs_sigma=spearmanr(g.th_blur, g.sigma_fit).statistic,
                  Q_vs_dz=spearmanr(g.Q, ad).statistic, Inoise_vs_dz=spearmanr(g.I_noise, ad).statistic,
                  psnrgm_vs_dz=spearmanr(g.psnr_gm, ad).statistic, mean_vs_dz=spearmanr(g.th_under, ad).statistic))
W = pd.DataFrame(W); W.to_csv(f"{HERE}/within_series.csv", index=False)
print("within-series median SRCC:\n", W.drop(columns=["series", "n"]).median().round(3).to_string())
S["A"]["within_series_median_srcc"] = W.drop(columns=["series", "n"]).median().to_dict(); S["A"]["n_series"] = int(len(W))
json.dump(S, open(f"{HERE}/stats.json", "w"), indent=1, default=str)
