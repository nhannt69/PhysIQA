"""Which factors move with exposure (pairs below the camera's best exposure) and along the Z sweep. python -m analysis.basler.drivers [mode]"""
import sys, numpy as np, pandas as pd
mode = sys.argv[1] if len(sys.argv) > 1 else "resize"
F = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
df = pd.read_csv("manifest.csv").merge(pd.read_csv(f"per_image_{mode}.csv"), on="file")
P = pd.read_csv(f"pairs_exposure_{mode}.csv"); ex = df[df.kind == "exposure"]
out = []
for sid, g in ex.groupby("series_id"):
    g = g.sort_values("var"); lo, hi = g.iloc[0], g.iloc[-1]
    out.append({**{f"dI_{f}": hi[f"I_{f}"] - lo[f"I_{f}"] for f in F}, **{f"dth_{f}": hi[f"theta_{f}"] - lo[f"theta_{f}"] for f in F},
                "dQ": hi.Q - lo.Q, "dlum": hi.mean_lum - lo.mean_lum})
o = pd.DataFrame(out)
print("exposure, longest - shortest frame per series (n=%d), median:" % len(o)); print(o.median().round(4).to_string())
print("frac dI>0:", {f: round(float(np.mean(o[f'dI_{f}'] > 0)), 3) for f in F})
print("corr(dQ, -sum dI)", np.corrcoef(o.dQ, -o[[f"dI_{f}" for f in F]].sum(1))[0, 1].round(3))
z = df[df.kind == "zsweep"]
print("\nZ sweep mean by step:"); print(z.groupby("step")[[f"theta_{f}" for f in ["noise", "blur", "compression", "under", "contrast", "sharpen"]] + ["Q", "mean_lum"]].mean().round(4).to_string())
