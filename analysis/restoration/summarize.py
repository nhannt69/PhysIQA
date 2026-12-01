"""Aggregate per_image_<task>.csv into: summary_means.csv, ranking_agreement.csv, residual_profile.csv, summary.md.

Ranking protocols (restored outputs only; Input and GT excluded unless stated):
  method_tau_psnr / method_tau_lpips : Kendall tau between the method ranking by the metric's mean and by mean PSNR / LPIPS.
  pair_acc_psnr : over images and method pairs with |dPSNR| >= 0.5 dB, fraction where the metric orders the pair like PSNR.
  pair_acc_lpips: same with |dLPIPS| >= 0.02 and LPIPS as the reference ordering.
  srocc_psnr    : Spearman correlation with PSNR across all restored (image, method) rows of the task.
  restored>input: fraction of (image, method) where the metric rates the restored output better than the degraded input.
  gt>restored   : fraction of (image, method) where the metric rates the GT better than the restored output.
"""
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
TASK_ORDER = ["sr", "denoise25", "denoise50", "derain", "dehaze", "ohaze", "densehaze", "deblur"]
TASK_NAME = {"sr": "SR x4 (Urban100)", "denoise25": "Denoise s=25 (CBSD68)", "denoise50": "Denoise s=50 (CBSD68)",
             "derain": "Derain (Rain100L)", "dehaze": "Dehaze (SOTS-out)", "ohaze": "Dehaze (O-HAZE, real)", "densehaze": "Dehaze (Dense-Haze, real)", "deblur": "Deblur (GoPro)"}
HIGHER = {"psnr": 1, "ssim": 1, "lpips": -1, "topiq_nr": 1, "niqe": -1, "musiq": 1, "Q": 1}
NR = ["topiq_nr", "niqe", "musiq", "Q"]
FACT = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]


def load():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f"{HERE}/per_image_*.csv")], ignore_index=True)
    return d[d.task.isin(TASK_ORDER)]


def main():
    d = load(); tasks = [t for t in TASK_ORDER if t in set(d.task)]
    cols = ["psnr", "ssim", "lpips", "topiq_nr", "niqe", "musiq", "Q"] + [f"I_{f}" for f in FACT]
    means = d.groupby(["task", "method"], sort=False)[cols].mean().reset_index()
    means.insert(2, "n", d.groupby(["task", "method"], sort=False).size().values)
    means.to_csv(f"{HERE}/summary_means.csv", index=False, float_format="%.4f")

    rk = []
    for t in tasks:
        dt = d[d.task == t]; meths = [m for m in dt.method.unique() if m not in ("Input", "GT")]
        r = dt[dt.method.isin(meths)]; piv = {c: r.pivot(index="image", columns="method", values=c) for c in HIGHER}
        mm = r.groupby("method")[list(HIGHER)].mean()
        inp = dt[dt.method == "Input"].set_index("image"); gt = dt[dt.method == "GT"].set_index("image")
        for c in ["psnr", "ssim", "lpips"] + NR:
            s = HIGHER[c]; row = dict(task=t, metric=c)
            row["method_tau_psnr"] = kendalltau(s * mm[c], mm["psnr"])[0] if len(meths) > 2 else np.nan
            row["method_tau_lpips"] = kendalltau(s * mm[c], -mm["lpips"])[0] if len(meths) > 2 else np.nan
            row["top1_psnr"] = (s * mm[c]).idxmax() == mm["psnr"].idxmax()
            for ref, thr, rs in (("psnr", 0.5, 1), ("lpips", 0.02, -1)):
                ok = tot = 0
                for a, b in itertools.combinations(meths, 2):
                    dr = rs * (piv[ref][a] - piv[ref][b]); dm = s * (piv[c][a] - piv[c][b]); sel = dr.abs() >= thr
                    ok += int(((np.sign(dr[sel]) == np.sign(dm[sel])) & (dm[sel] != 0)).sum()); tot += int(sel.sum())
                row[f"pair_acc_{ref}"] = ok / tot if tot else np.nan; row[f"n_pairs_{ref}"] = tot
            row["srocc_psnr"] = spearmanr(s * r[c], r["psnr"])[0]
            if c not in ("psnr", "ssim", "lpips"):
                row["restored>input"] = np.mean([((s * piv[c][m]) > (s * inp.loc[piv[c].index, c])).mean() for m in meths])
                row["gt>restored"] = np.mean([((s * gt.loc[piv[c].index, c]) > (s * piv[c][m])).mean() for m in meths])
            rk.append(row)
    rk = pd.DataFrame(rk); rk.to_csv(f"{HERE}/ranking_agreement.csv", index=False, float_format="%.3f")

    gtI = means[means.method == "GT"].set_index("task")
    prof = means[["task", "method"] + [f"I_{f}" for f in FACT]].copy()
    for f in FACT:
        prof[f"dI_{f}"] = prof[f"I_{f}"] - prof.task.map(gtI[f"I_{f}"])
    prof.to_csv(f"{HERE}/residual_profile.csv", index=False, float_format="%.4f")

    L = ["# PhysIQA on image restoration outputs", "", "Means per task and method (PSNR/SSIM/LPIPS vs GT; TOPIQ-NR, NIQE, MUSIQ, PhysIQA Q are no-reference).",
         "Top residual = factor with the largest mean dI_k = I_k(output) - I_k(GT) (impairment left or added relative to the clean reference).", ""]
    L += ["| Task | Method | n | PSNR | SSIM | LPIPS | TOPIQ | NIQE | MUSIQ | Q | top residual (dI) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for _, r in means[means.task == t].iterrows():
            p = prof[(prof.task == t) & (prof.method == r.method)].iloc[0]
            dI = np.array([p[f"dI_{f}"] for f in FACT]); k = int(np.argmax(dI))
            top = "-" if r.method == "GT" else f"{FACT[k]} (+{dI[k]:.3f})"
            fr = ("-", "-", "-") if r.method == "GT" else (f"{r.psnr:.2f}", f"{r.ssim:.4f}", f"{r.lpips:.4f}")
            L.append(f"| {TASK_NAME[t]} | {r.method} | {r.n} | {fr[0]} | {fr[1]} | {fr[2]} | {r.topiq_nr:.3f} | {r.niqe:.2f} | {r.musiq:.1f} | {r.Q:.3f} | {top} |")
    L += ["", "Ranking agreement (restored outputs only). pair_acc_psnr: pairs with |dPSNR|>=0.5 dB; pair_acc_lpips: |dLPIPS|>=0.02.", "",
          "| Task | Metric | tau(PSNR) | tau(LPIPS) | top-1=PSNR | pair acc PSNR (n) | pair acc LPIPS (n) | SROCC PSNR | restored>input | GT>restored |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in rk.iterrows():
        if r.metric in ("psnr",):
            continue
        f = lambda v: "-" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
        L.append(f"| {TASK_NAME[r.task]} | {r.metric} | {f(r.method_tau_psnr)} | {f(r.method_tau_lpips)} | {r.top1_psnr} | {f(r.pair_acc_psnr)} ({r.n_pairs_psnr}) | "
                 f"{f(r.pair_acc_lpips)} ({r.n_pairs_lpips}) | {f(r.srocc_psnr)} | {f(r.get('restored>input'))} | {f(r.get('gt>restored'))} |")
    open(f"{HERE}/summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
