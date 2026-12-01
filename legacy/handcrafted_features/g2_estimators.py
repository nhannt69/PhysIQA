"""G2 groundwork: SRCC of training-free NR factor estimators vs the known KADID level, within their own distortion types.

For each (estimator, type): pooled SRCC over all 81 refs x 5 levels (405 images); mean +- std of the pooled SRCC over the
10 seed test sets (16 refs each, 80 images); mean per-reference SRCC (ranking of the 5 levels of one content).
Sign convention: estimators are oriented so that +1 = increases with distortion level (WSB S is negated)."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from physiqa.paths import REPO_ROOT, DATA_ROOT, RESULTS_DIR  # noqa: E402

RES = RESULTS_DIR
F = pd.read_csv(os.path.join(RES, "kadid_features.csv"))
D = pd.read_csv(os.path.join(DATA_ROOT, "kadid10k/dmos.csv")).rename(columns={"dist_img": "img"})
df = D.merge(F, on="img", how="left")
df["type"] = df.img.str.slice(4, 6).astype(int); df["level"] = df.img.str.slice(7, 9).astype(int)
df["jpeg_wang_S_neg"] = -df["jpeg_wang_S"]
splits = json.load(open(os.path.join(REPO_ROOT, "splits", "kadid_ref8020_splits.json")))["splits"]

PLAN = [  # (estimator, factor, own types)
    ("noise_mad", "noise sigma", [11, 12, 13, 14, 15]),
    ("noise_pca", "noise sigma", [11, 12, 13, 14, 15]),
    ("blur_crete", "blur", [1, 2, 3]),
    ("blur_lapvar", "blur", [1, 2, 3]),
    ("blur_hf_ratio", "blur", [1, 2, 3]),
    ("jpeg_wang_B", "JPEG blockiness", [10, 9]),
    ("jpeg_bratio", "JPEG blockiness", [10, 9]),
    ("jpeg_wang_S_neg", "JPEG (WSB score, negated)", [10, 9]),
    ("mean_lum", "brightness", [16, 17, 18]),
    ("rms_contrast", "contrast", [25]),
    ("colourfulness", "colour saturation", [7, 8]),
]
rows = []
for est, fac, types in PLAN:
    for t in types:
        g = df[df.type == t]
        pooled = spearmanr(g[est], g.level)[0]
        seeds = [spearmanr(g[g.ref_img.isin(splits[str(s)]["test_refs"])][est],
                           g[g.ref_img.isin(splits[str(s)]["test_refs"])].level)[0] for s in range(10)]
        perref = [spearmanr(h[est], h.level)[0] for _, h in g.groupby("ref_img")]
        dm = spearmanr(g[est], -g.dmos)[0]
        rows.append({"estimator": est, "factor": fac, "type": t, "srcc_level_pooled": pooled,
                     "srcc_level_test_mean": np.mean(seeds), "srcc_level_test_std": np.std(seeds, ddof=1),
                     "srcc_level_per_ref_mean": np.nanmean(perref), "srcc_vs_impairment(-dmos)": dm})
R = pd.DataFrame(rows)
R.to_csv(os.path.join(RES, "g2_estimators.csv"), index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))

# specificity: pooled SRCC with level of each main estimator in every distortion type
main = ["noise_pca", "noise_mad", "blur_crete", "jpeg_bratio", "jpeg_wang_B"]
spec = pd.DataFrame({e: [spearmanr(df[df.type == t][e], df[df.type == t].level)[0] for t in range(1, 26)] for e in main},
                    index=pd.Index(range(1, 26), name="type"))
spec.to_csv(os.path.join(RES, "g2_specificity.csv"))
print(spec.round(2).to_string())
# reference-image (pristine) values: what a clean image reads
refs = F[F.img.str.fullmatch(r"I\d\d\.png")]
print("pristine refs:", refs[["noise_mad", "noise_pca", "blur_crete", "jpeg_bratio"]].describe().round(3).to_string())
