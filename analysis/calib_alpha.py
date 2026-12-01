"""Choose the calibration strength alpha of rule  argmax_k (I_k - mu0_k) / sd_k**alpha  on KADID TRAIN images whose
distortion type maps to a repair-op factor (labels known, synthetic), then report it on the real-capture sets.
alpha = 0 -> current 'excess' rule, alpha = 1 -> full z-score. No test image is used to select alpha.

    python -m analysis.calib_alpha --run koniq_v13_s01
"""
import argparse, os
import numpy as np, pandas as pd, torch
from physiqa.data import KADID_ROOT, KADID_TYPE2FACTOR, KONIQ_IMG_DIR, kadid_table, koniq_table
from analysis.domain_eval import OPS, load
from analysis.metric_compare import physiqa
from physiqa.paths import RESULTS_DIR

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
dev = torch.device("cuda"); m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
ops = [F.index(f) for f in F if f in OPS]; names = np.array(F)[ops]
def imp(im):
    x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad(): return m(x)["imp"][0].float().cpu().numpy()[ops]
kt = koniq_table(); kt = kt[kt.seed01 == "train"]
mu0 = np.stack([imp(load(os.path.join(KONIQ_IMG_DIR, n))) for n in kt.sort_values("MOS", ascending=False).head(200).img_name]).mean(0)
sd = np.stack([imp(load(os.path.join(KONIQ_IMG_DIR, n))) for n in kt.sample(1000, random_state=0).img_name]).std(0) + 1e-6
t = kadid_table(seed=0); t = t[(t.split == "train") & (t.level >= 3)]
t["f"] = t.type.map(KADID_TYPE2FACTOR); t = t[t.f.isin(names)]
t = t[t.dist_img.map(lambda f: os.path.exists(os.path.join(KADID_ROOT, "images", f)))]
I = np.stack([imp(load(os.path.join(KADID_ROOT, "images", f))) for f in t.dist_img]); y = t.f.values
print("KADID train calibration images", len(t), pd.Series(y).value_counts().to_dict())
alphas = np.round(np.linspace(0, 1, 11), 2)
acc = [float((names[((I - mu0) / sd ** al).argmax(1)] == y).mean()) for al in alphas]
# balanced accuracy (mean over factors) so that frequent types do not dominate
bal = [float(np.mean([(names[((I[y == f] - mu0) / sd ** al).argmax(1)] == f).mean() for f in np.unique(y)])) for al in alphas]
for al, ac, b in zip(alphas, acc, bal): print(f"alpha {al:.1f}  acc {ac:.3f}  balanced {b:.3f}")
best = alphas[int(np.argmax(bal))]; print("chosen alpha", best)
np.save(os.path.join(RESULTS_DIR, f"calib_{a.run}.npy"), dict(mu0=mu0, sd=sd, alpha=best, names=names))
