"""Numbers for the summary table. python -m analysis.basler.table_numbers [mode]"""
import sys, numpy as np, pandas as pd
mode = sys.argv[1] if len(sys.argv) > 1 else "resize"
Z = pd.read_csv(f"series_zsweep_{mode}.csv"); P = pd.read_csv(f"pairs_exposure_{mode}.csv")
sign = {"blur": 1, "Iblur": 1, "Q": -1, "topiq_nr": -1, "musiq": -1, "clipiqa": -1, "niqe": 1, "ten": -1}
print(f"Z sweeps ({mode}) n={len(Z)}: median rho, mean rho, frac sweeps with expected sign (rho*sign>0)")
for k, s in sign.items():
    v = Z[f"s_{k}"]; print(f"  {k:9s} median {v.median():+.2f} mean {v.mean():+.2f} frac {np.mean(v * s > 0):.2f}")
Pb = P[P.below_best]
print(f"exposure pairs below best n={len(Pb)} (series {Pb.series_id.nunique()})")
g = Z.groupby("scene")[[f"s_{k}" for k in sign]].mean()
print(f"per start pose (n={len(g)}; sweeps per pose {Z.scene.value_counts().to_dict()}): frac poses with expected mean sign")
print({k: round(float(np.mean(g[f's_{k}'] * s > 0)), 2) for k, s in sign.items()})
