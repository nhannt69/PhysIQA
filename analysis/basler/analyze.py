"""Series-level analysis of per_image_<mode>.csv + manifest.csv.  python -m analysis.basler.analyze [mode]
Writes series_<mode>.csv, pairs_<mode>.csv, frames_<mode>.csv and prints the summary numbers used in summary.md."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
from physiqa.paths import CKPT_DIR  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__)); mode = sys.argv[1] if len(sys.argv) > 1 else "resize"
F = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
man = pd.read_csv(os.path.join(OUT, "manifest.csv")); per = pd.read_csv(os.path.join(OUT, f"per_image_{mode}.csv"))
df = man.merge(per, on="file", how="inner")
kd = pd.read_csv(os.path.join(CKPT_DIR, "koniq_v14bft_s01/koniq_diag.csv"))
I0 = np.array([(kd[f"I_{f}"] - kd[f"ex_{f}"]).mean() for f in F])  # null level: top-200-MOS KonIQ train mean
I = df[[f"I_{f}" for f in F]].values
df["top_nr"] = np.array(F)[(I - I0).argmax(1)]
MET = {"Q": 1, "topiq_nr": 1, "musiq": 1, "clipiqa": 1, "niqe": -1}  # sign: +1 = higher is better
print("frames", len(df), "I0", dict(zip(F, I0.round(3))))
sp = lambda x, y: spearmanr(x, y)[0] if len(set(x)) > 1 and len(set(y)) > 1 else np.nan  # noqa: E731

# ------------------------------------------------------------------ exposure
ex = df[df.kind == "exposure"].copy()
# the camera's own rule (rv1_grab / dlook ladder): best = the LONGEST exposure whose saturated fraction <= 2 %;
# shorter frames are under-exposed relative to it, frames above the 2 % cap are over-exposed.
recs, pairs, frames = [], [], []
for sid, g in ex.groupby("series_id"):
    g = g.sort_values("var"); ok = g[g.sat_frac <= 0.02]
    best = ok.iloc[-1] if len(ok) else g.iloc[0]
    Ib = best[[f"I_{f}" for f in F]].values.astype(float)
    for _, r in g.iterrows():
        truth = "none" if r.file == best.file else ("under" if r["var"] < best["var"] else "over")
        Ir = r[[f"I_{f}" for f in F]].values.astype(float)
        frames.append(dict(series_id=sid, file=r.file, exp_us=r["var"], best_us=best["var"], sat_frac=r.sat_frac, mean_lum=r.mean_lum,
                           truth=truth, top_ref=F[int(np.argmax(Ir - Ib))], top_nr=r.top_nr, Q=r.Q))
    rec = dict(series_id=sid, n=len(g), levels="/".join(str(int(v)) for v in g["var"]), best_us=best["var"],
               max_sat=g.sat_frac.max())
    rec["s_under"] = sp(g["var"], g.theta_under); rec["s_over"] = sp(g["var"], g.theta_over); rec["s_lum"] = sp(g["var"], g.mean_lum)
    for k in MET:
        rec[f"s_{k}"] = sp(g["var"], g[k])
    recs.append(rec)
    v = g.reset_index(drop=True)
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            lo, hi = v.loc[i], v.loc[j]
            p = dict(series_id=sid, e_lo=lo["var"], e_hi=hi["var"], stops=np.log2(hi["var"] / lo["var"]),
                     below_best=hi["var"] <= best["var"], d_under=hi.theta_under - lo.theta_under, d_over=hi.theta_over - lo.theta_over,
                     d_Iunder=hi.I_under - lo.I_under, d_sat=hi.sat_frac - lo.sat_frac)
            for k, sgn in MET.items():
                p[f"d_{k}"] = sgn * (hi[k] - lo[k])  # > 0 = the metric says the longer exposure is better
            pairs.append(p)
S = pd.DataFrame(recs); P = pd.DataFrame(pairs); FR = pd.DataFrame(frames)
S.to_csv(os.path.join(OUT, f"series_exposure_{mode}.csv"), index=False); P.to_csv(os.path.join(OUT, f"pairs_exposure_{mode}.csv"), index=False)
FR.to_csv(os.path.join(OUT, f"frames_exposure_{mode}.csv"), index=False)
print(f"\n=== EXPOSURE ({mode}): {len(S)} series, {len(ex)} frames, {ex.scene.nunique()} poses-groups, {len(P)} within-series pairs")
print("series sizes", S.n.value_counts().to_dict())
Pb = P[P.below_best]
print(f"pairs with both frames at or below the camera's best exposure: {len(Pb)}")
for c in ["d_under", "d_Iunder"] + [f"d_{k}" for k in MET]:
    x = Pb[c].values; want_neg = c in ("d_under", "d_Iunder")
    frac = np.mean(x < 0) if want_neg else np.mean(x > 0)
    pv = wilcoxon(x)[1] if np.any(x != 0) else np.nan
    print(f"  {c:10s} frac correct direction {frac:.3f}  median {np.median(x):+.4f}  Wilcoxon p {pv:.2g}")
sl = np.polyfit(Pb.stops, Pb.d_under, 1)[0]
print(f"  slope d_theta_under / d_stops (ideal -1 while under-exposed): {sl:.3f};  median d_theta_under per stop {np.median(Pb.d_under / Pb.stops):.3f}")
print(f"  theta_under at 3000 us: median {ex[ex['var'] == 3000].theta_under.median():.3f}, at best exposure: median "
      f"{FR[FR.truth == 'none'].merge(ex[['file', 'theta_under']], on='file').theta_under.median():.3f}")
Pa = P[~P.below_best]
print(f"pairs crossing into saturation (>2 %): {len(Pa)};  d_over > 0 frac {np.mean(Pa.d_over > 0) if len(Pa) else np.nan:.3f}")
S3 = S[S.n >= 3]
print(f"series with >= 3 levels: {len(S3)}")
print(S3[["series_id", "levels", "best_us", "max_sat", "s_lum", "s_under", "s_over"] + [f"s_{k}" for k in MET]].round(2).to_string(index=False))
under = FR[FR.truth == "under"]; over = FR[FR.truth == "over"]
print(f"diagnosis (truth under, n={len(under)}): top_ref==under {np.mean(under.top_ref == 'under'):.3f}  top_nr==under {np.mean(under.top_nr == 'under'):.3f}")
print("  top_ref counts", under.top_ref.value_counts().to_dict()); print("  top_nr counts", under.top_nr.value_counts().to_dict())
if len(over):
    print(f"diagnosis (truth over, n={len(over)}): top_ref==over {np.mean(over.top_ref == 'over'):.3f}; counts {over.top_ref.value_counts().to_dict()}")
print("top_nr on best-exposure frames", FR[FR.truth == "none"].top_nr.value_counts().to_dict())

# ------------------------------------------------------------------ Z sweep
zs = df[df.kind == "zsweep"].copy()
recs = []
for sid, g in zs.groupby("series_id"):
    g = g.sort_values("var")
    rec = dict(series_id=sid, scene=g.scene.iloc[0], n=len(g), dz_max=g["var"].max(), z0=g.z_tcp.max(),
               s_blur=sp(g["var"], g.theta_blur), s_Iblur=sp(g["var"], g.I_blur), s_ten=sp(g["var"], g.tenengrad),
               s_blur_ten=sp(g.tenengrad, g.theta_blur), blur_range=g.theta_blur.max() - g.theta_blur.min(),
               sharpest_step=int(g.loc[g.tenengrad.idxmax(), "step"]))
    for k in MET:
        rec[f"s_{k}"] = sp(g["var"], g[k])
    recs.append(rec)
Z = pd.DataFrame(recs); Z.to_csv(os.path.join(OUT, f"series_zsweep_{mode}.csv"), index=False)
print(f"\n=== Z SWEEP ({mode}): {len(Z)} sweeps, {len(zs)} frames, {Z.scene.nunique()} distinct start poses")
print("dz_max", Z.dz_max.round().value_counts().to_dict(), " sharpest (Tenengrad) step", Z.sharpest_step.value_counts().to_dict())
cols = ["s_ten", "s_blur", "s_Iblur", "s_blur_ten"] + [f"s_{k}" for k in MET]
print("mean per-sweep Spearman vs dz:", Z[cols].mean().round(3).to_dict())
print("median:", Z[cols].median().round(3).to_dict())
print("theta_blur per-sweep range: median", round(Z.blur_range.median(), 4), " overall theta_blur mean", round(zs.theta_blur.mean(), 4),
      "sd", round(zs.theta_blur.std(), 4))
print("top_nr on Z frames", zs.top_nr.value_counts().to_dict())
for st, g in zs.groupby("step"):
    print(f"  step {st}: theta_blur {g.theta_blur.mean():.4f} I_blur {g.I_blur.mean():.4f} Q {g.Q.mean():.3f} topiq {g.topiq_nr.mean():.3f} ten {g.tenengrad.mean():.1f}")
