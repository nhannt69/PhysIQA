"""Gate G1: oracle ceiling on KADID-10k from distortion type + level only, plus a first content term.

Models (all fitted on the train refs of each reference-disjoint 80/20 split, evaluated on test refs, 10 seeds):
 a   lookup: mean train DMOS per (type, level)
 a*  in-sample lookup on the test set itself (upper bound of ANY function of (type, level) evaluated pointwise)
 b1  isotonic (non-increasing) per-type function of level
 b2  linear per-type function of level with non-positive slope
 c1  planned fusion, parametric:  Q = lo + (hi-lo)*sigmoid(c - I),  I = sum_k w_k * phi_k(l_k),
     w_k >= 0, phi_k(l) = (l/5)^gamma_k  (monotone), oracle factors theta_k = level * 1[type = k]
 c2  planned fusion, non-parametric monotone phi: phi_k(l) = sum_{j<=l} softplus(d_kj), same link g
 d1  c2 + content masking with a shared weight: I = exp(beta^T z) * phi_k(l)  (z = standardized content stats)
 d2  c2 + per-type content masking:              I = exp(beta_k^T z) * phi_k(l)
 d3  as d2 but z = the same 4 statistics measured on the DISTORTED image (available in a no-reference setting)
 e   black-box reference: gradient boosting on (type one-hot, level, z)  (not interpretable; upper reference)
Content stats z (of the REFERENCE image, from content_stats.csv): mean luminance, RMS contrast, SI, colourfulness.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from physiqa.paths import REPO_ROOT, DATA_ROOT, RESULTS_DIR  # noqa: E402

KADID = os.path.join(DATA_ROOT, "kadid10k")
SPLITS = os.path.join(REPO_ROOT, "splits", "kadid_ref8020_splits.json")
RES = RESULTS_DIR
CONTENT = os.path.join(RES, "content_stats.csv")
NT, NL = 25, 5

df = pd.read_csv(os.path.join(KADID, "dmos.csv"))
df["type"] = df.dist_img.str.slice(4, 6).astype(int)
df["level"] = df.dist_img.str.slice(7, 9).astype(int)
assert df.type.between(1, 25).all() and df.level.between(1, 5).all()
splits = json.load(open(SPLITS))["splits"]
CSTATS = ["mean_lum", "rms_contrast", "si", "colourfulness"]
have_content = os.path.exists(CONTENT)
have_nr = False
if have_content:
    cs = pd.read_csv(CONTENT)
    df = df.merge(cs[["img"] + CSTATS].rename(columns={"img": "ref_img"}), on="ref_img", how="left")
    assert df[CSTATS].notna().all().all()
    FEAT = os.path.join(RES, "kadid_features.csv")
    fd = pd.read_csv(FEAT)[["img"] + CSTATS].rename(columns={"img": "dist_img", **{c: "nr_" + c for c in CSTATS}})
    NRSTATS = ["nr_" + c for c in CSTATS]
    have_nr = fd.dist_img.isin(df.dist_img).sum() == len(df)  # d3 only when all 10,125 distorted images are present
    if have_nr:
        df = df.merge(fd, on="dist_img", how="left")
    else:
        print("d3 skipped: distorted-image features cover", fd.dist_img.isin(df.dist_img).sum(), "of", len(df))

def metrics(y, p):
    return spearmanr(y, p)[0], pearsonr(y, p)[0]

sp = lambda x: np.logaddexp(0, x)
from scipy.special import expit as sig

def link(I, th):
    lo, hi, c = th[0], th[0] + np.exp(np.clip(th[1], -20, 5)), th[2]
    return lo + (hi - lo) * sig(c - I)

# ---------- fusion models ----------
def fit_fusion(tr, kind, z_tr=None):
    t = tr.type.values - 1; l = tr.level.values; y = tr.dmos.values
    nz = 0 if z_tr is None else z_tr.shape[1]
    def unpack(p):
        th = p[:3]; q = p[3:]
        if kind == "par":
            w = sp(q[:NT]); g = np.exp(q[NT:2 * NT]); rest = q[2 * NT:]
            phi = lambda tt, ll: w[tt] * (ll / 5.0) ** g[tt]
        else:
            D = sp(q[:NT * NL].reshape(NT, NL)); C = np.cumsum(D, 1); rest = q[NT * NL:]
            phi = lambda tt, ll: C[tt, ll - 1]
        return th, phi, rest
    def predict(p, tt, ll, z):
        th, phi, rest = unpack(p)
        I = phi(tt, ll)
        if kind == "np_cshared":
            I = I * np.exp(z @ rest[:nz])
        elif kind == "np_ctype":
            B = rest.reshape(NT, nz); I = I * np.exp(np.sum(z * B[tt], 1))
        return link(I, th)
    n_q = 2 * NT if kind == "par" else NT * NL
    n_c = {"np_cshared": nz, "np_ctype": NT * nz}.get(kind, 0)
    p0 = np.concatenate([[1.0, np.log(4.0), 2.0], np.zeros(n_q) + (0.0 if kind == "par" else -1.0), np.zeros(n_c)])
    ridge = 1e-2
    def resid(p):
        r = predict(p, t, l, z_tr) - y
        if n_c:
            r = np.concatenate([r, np.sqrt(ridge * len(y)) * 0.1 * p[3 + n_q:]])
        return r
    sol = least_squares(resid, p0, method="trf", max_nfev=20000)
    return lambda d, z=None: predict(sol.x, d.type.values - 1, d.level.values, z)

def run_seed(seed):
    s = splits[str(seed)]
    tr = df[df.ref_img.isin(s["train_refs"])]; te = df[df.ref_img.isin(s["test_refs"])]
    out = {}
    # a: lookup
    m = tr.groupby(["type", "level"]).dmos.mean()
    out["a_lookup"] = metrics(te.dmos, m.loc[list(zip(te.type, te.level))].values)
    mt = te.groupby(["type", "level"]).dmos.transform("mean")
    out["a*_lookup_insample_test"] = metrics(te.dmos, mt)
    # within-type SRCC of the lookup (level-only ranking inside each type)
    out["a_within_type_mean_srcc"] = (np.mean([spearmanr(g.dmos, g.level)[0] * -1 for _, g in te.groupby("type")]), np.nan)
    # b1 isotonic per type, b2 linear per type
    pb1 = np.zeros(len(te)); pb2 = np.zeros(len(te))
    for k in range(1, NT + 1):
        a, b = tr[tr.type == k], te.type.values == k
        iso = IsotonicRegression(increasing=False).fit(a.level, a.dmos)
        pb1[b] = iso.predict(te.level.values[b])
        A = np.c_[np.ones(len(a)), a.level]
        coef = np.linalg.lstsq(A, a.dmos.values, rcond=None)[0]
        if coef[1] > 0:
            coef = np.array([a.dmos.mean(), 0.0])
        pb2[b] = coef[0] + coef[1] * te.level.values[b]
    out["b1_isotonic_per_type"] = metrics(te.dmos, pb1)
    out["b2_linear_per_type"] = metrics(te.dmos, pb2)
    # c1, c2 fusion
    out["c1_fusion_param"] = metrics(te.dmos, fit_fusion(tr, "par")(te))
    out["c2_fusion_monotone"] = metrics(te.dmos, fit_fusion(tr, "np")(te))
    if have_content:
        mu, sd = tr[CSTATS].mean(), tr[CSTATS].std()
        ztr = ((tr[CSTATS] - mu) / sd).values; zte = ((te[CSTATS] - mu) / sd).values
        out["d1_fusion+content_shared"] = metrics(te.dmos, fit_fusion(tr, "np_cshared", ztr)(te, zte))
        out["d2_fusion+content_per_type"] = metrics(te.dmos, fit_fusion(tr, "np_ctype", ztr)(te, zte))
        X = lambda d, z: np.c_[np.eye(NT)[d.type.values - 1], d.level.values, z]
        gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed).fit(X(tr, ztr), tr.dmos)
        out["e_gbm_type_level_content"] = metrics(te.dmos, gb.predict(X(te, zte)))
        gb0 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed).fit(X(tr, ztr)[:, :NT + 1], tr.dmos)
    if have_content and have_nr:
        mu2, sd2 = tr[NRSTATS].mean(), tr[NRSTATS].std()
        ntr = ((tr[NRSTATS] - mu2) / sd2).values; nte = ((te[NRSTATS] - mu2) / sd2).values
        out["d3_fusion+NR_content_of_distorted_per_type"] = metrics(te.dmos, fit_fusion(tr, "np_ctype", ntr)(te, nte))
    if have_content:
        out["e0_gbm_type_level_only"] = metrics(te.dmos, gb0.predict(X(te, zte)[:, :NT + 1]))
    return out

if __name__ == "__main__":
    rows = []
    for seed in range(10):
        o = run_seed(seed)
        for k, (s_, p_) in o.items():
            rows.append({"seed": seed, "model": k, "srcc": s_, "plcc": p_})
        print(seed, {k: round(v[0], 4) for k, v in o.items()}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "g1_per_seed.csv"), index=False)
    S = R.groupby("model", sort=False).agg(srcc_mean=("srcc", "mean"), srcc_std=("srcc", "std"),
                                            plcc_mean=("plcc", "mean"), plcc_std=("plcc", "std"))
    S.to_csv(os.path.join(RES, "g1_summary.csv"))
    print(S.round(4).to_string())
