"""Candidate figure (set B, real captures): distribution of real degradations in the PhysIQA physical factor space.

Adapts SHAMISA (TIP 2026, ref. 039) Fig. 8 (one panel per distortion family showing how its members are organised in the
learned space) to real paired captures, where the true cause is known from the capture protocol:

  cand_B4_real_pairs : top row, one panel per real benchmark (SIDD noise, DPDD defocus, RealBlur-J shake, LOL and SICE
                       under-exposure): distribution of the true-cause factor map theta_k (physical unit, spatial mean) on
                       the clean vs the degraded capture. Numbers: AUC clean vs degraded for theta_k, paired rate
                       theta_k(deg) > theta_k(clean), and the same AUC for TOPIQ (black box, cannot name the cause).
                       Bottom row: KonIQ-10k held-out fold, impairment I_k of the top vs bottom MOS quartile per factor, AUC.

    python -m analysis.figures.make_cand_dist_real [--run koniq_v14bft_s01] [--recompute]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from physiqa.data import KONIQ_IMG_DIR, koniq_table  # noqa: E402
from physiqa.paths import DATA_ROOT, FIG_DIR  # noqa: E402

OUT = FIG_DIR
FACT = ["noise", "blur", "compression", "under", "over", "contrast", "saturation", "pixelate", "sharpen", "color_shift"]
COL = dict(noise="#1f77b4", blur="#ff7f0e", compression="#2ca02c", under="#d62728", over="#9467bd", contrast="#8c564b",
           saturation="#e377c2", pixelate="#7f7f7f", sharpen="#bcbd22", color_shift="#17becf")
UNIT = dict(noise=("noise", "$\\sigma$, grey lev."), blur=("blur", "PSF, px"), compression=("compr.", "100$-q$"),
            under=("under", "stops"), over=("over", "stops"), contrast=("contrast", "stops"), saturation=("satur.", "log$_2$"),
            pixelate=("pixelate", "oct."), sharpen=("sharpen", "gain"), color_shift=("col. shift", "px"))
RED, GREY = "#c0141c", "#9a9a9a"
BENCH = [("SIDD", "phone noise"), ("DPDD", "defocus"), ("RealBlur-J", "camera shake"), ("LOL", "low light"),
         ("SICE_under", "under-exposure")]
CAP = {"RealBlur-J": 300}

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "axes.titlesize": 7.5, "pdf.fonttype": 42})


def compute(run, path):
    import pyiqa
    import torch
    from analysis.domain_eval import load
    from analysis.metric_compare import physiqa
    dev = torch.device("cuda")
    man = pd.concat([pd.read_csv(os.path.join(DATA_ROOT, "physiqa_domain", f)) for f in
                     ("manifest_real.csv", "manifest_sidd.csv", "manifest_realblur.csv")], ignore_index=True)
    man = pd.concat([g.sample(min(len(g), CAP.get(ds, 10 ** 6)), random_state=0) for ds, g in man.groupby("dataset")],
                    ignore_index=True)
    kt = koniq_table(); kt = kt[kt.seed01 == "val"].reset_index(drop=True)
    rows = [dict(set=r.dataset, pair=i, role=role, path=getattr(r, role), mos=np.nan)
            for i, r in enumerate(man.itertuples()) for role in ("ref", "deg")]
    rows += [dict(set="KonIQ", pair=-1, role="img", path=os.path.join(KONIQ_IMG_DIR, r.img_name), mos=r.MOS) for r in kt.itertuples()]
    t = pd.DataFrame(rows)
    m = physiqa(run).to(dev).eval(); assert list(m.factors) == FACT
    tq = pyiqa.create_metric("topiq_nr", device=dev)
    Q, IMP, TH, TQ = [], [], [], []
    with torch.no_grad():
        for i, r in enumerate(t.itertuples()):
            x = torch.from_numpy(np.asarray(load(r.path), np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            o = m(x)
            Q.append(float(o["q"][0])); IMP.append(o["imp"][0].float().cpu().numpy())
            TH.append(o["theta"].float().mean((2, 3))[0].cpu().numpy()); TQ.append(float(tq(x)))
            if i % 300 == 0:
                print(i, len(t), flush=True)
    np.savez_compressed(path, tab=t.to_records(index=False), q=np.array(Q), imp=np.stack(IMP), theta=np.stack(TH), topiq=np.array(TQ))
    del m, tq; torch.cuda.empty_cache()


def auc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def half_violin(A, x, v, side, color, alpha, w=0.42):
    b = A.violinplot([v], positions=[x], widths=2 * w, showextrema=False)["bodies"][0]
    p = b.get_paths()[0].vertices
    p[:, 0] = np.clip(p[:, 0], x, None) if side > 0 else np.clip(p[:, 0], None, x)
    b.set_facecolor(color); b.set_edgecolor("none"); b.set_alpha(alpha)
    q1, md, q3 = np.percentile(v, [25, 50, 75]); xo = x + side * 0.07
    A.plot([xo, xo], [q1, q3], color="k", lw=1.0, solid_capstyle="butt"); A.plot([xo], [md], "o", ms=1.8, color="white", mec="k", mew=0.4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01"); ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    cache = f"{OUT}/cache_real_{a.run}.npz"
    if a.recompute or not os.path.exists(cache):
        compute(a.run, cache)
    d = np.load(cache, allow_pickle=True); t = pd.DataFrame(d["tab"]); imp, th, tq = d["imp"], d["theta"], d["topiq"]
    true = {"SIDD": "noise", "DPDD": "blur", "RealBlur-J": "blur", "LOL": "under", "SICE_under": "under"}
    nums = {}
    fig = plt.figure(figsize=(7.16, 3.75))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05], left=0.06, right=0.995, top=0.93, bottom=0.085, wspace=0.42, hspace=0.50)
    for j, (ds, desc) in enumerate(BENCH):
        A = fig.add_subplot(gs[0, j]); f = true[ds]; k = FACT.index(f)
        s = t[t.set == ds]; r = s[s.role == "ref"].sort_values("pair"); g = s[s.role == "deg"].sort_values("pair")
        vr, vd = th[r.index, k], th[g.index, k]
        a_th = auc(vr, vd); win = float((vd > vr).mean()); a_tq = auc(-tq[r.index], -tq[g.index])
        ir, idg = imp[r.index], imp[g.index]
        top1 = float((idg.argmax(1) == k).mean()); rise = float(((idg - ir).argmax(1) == k).mean())
        nums[ds] = dict(factor=f, n_pairs=len(r), auc_theta=round(a_th, 3), paired_rate=round(win, 3), auc_topiq=round(a_tq, 3),
                        top1_cause_single=round(top1, 3), top1_cause_rise=round(rise, 3),
                        med_theta_clean=round(float(np.median(vr)), 3), med_theta_deg=round(float(np.median(vd)), 3))
        half_violin(A, 0, vr, -1, "#bdbdbd", 0.9); half_violin(A, 0, vd, +1, COL[f], 0.75)
        A.set_xlim(-0.55, 0.55); A.set_xticks([-0.22, 0.22]); A.set_xticklabels(["clean", "degraded"])
        A.set_title(f"{ds.replace('_under', '')} ({desc})", pad=2, fontsize=7.2)
        A.set_ylabel(f"$\\theta$ {UNIT[f][0]} ({UNIT[f][1]})", fontsize=6.8, labelpad=1, color=COL[f])
        A.text(0.03, 0.985, f"AUC {a_th:.2f}\npaired {win:.2f}", transform=A.transAxes, va="top", fontsize=6.5,
               color=RED, linespacing=1.0)
        A.text(0.03, 0.795, f"TOPIQ AUC {a_tq:.2f}", transform=A.transAxes, va="top", fontsize=6.5, color="0.35")
        A.tick_params(labelsize=6.5, pad=1)
        lo, hi = np.min(np.r_[vr, vd]), np.max(np.r_[vr, vd]); pad = 0.06 * (hi - lo)
        A.set_ylim(lo - pad, hi + 0.42 * (hi - lo))
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
    # KonIQ: unseen by both PhysIQA (seed01 val fold) and TOPIQ (official test split); top vs bottom MOS quartile.
    # Plotted: impairment share I_k / sum_j I_j (which causes make up the deficit), raw-I AUCs go to the json.
    A = fig.add_subplot(gs[1, :]); kt = koniq_table().set_index("img_name")
    kq = t[t.set == "KonIQ"]; kq = kq[kq.path.map(os.path.basename).map(kt.official_split).values == "test"]
    lo_t, hi_t = np.percentile(kq.mos, [25, 75]); good, bad = kq[kq.mos >= hi_t].index, kq[kq.mos <= lo_t].index
    I = np.clip(imp, 0, None); share = 100 * I / I.sum(1, keepdims=True)
    nums["KonIQ"] = dict(subset="seed01 val & official test", n=len(kq), n_good=len(good), n_bad=len(bad),
                         mos_q25=round(float(lo_t), 2), mos_q75=round(float(hi_t), 2),
                         auc_q=round(auc(-d["q"][good], -d["q"][bad]), 3), auc_topiq=round(auc(-tq[good], -tq[bad]), 3))
    for k, f in enumerate(FACT):
        half_violin(A, k, share[good, k], -1, "#bdbdbd", 0.9, w=0.4); half_violin(A, k, share[bad, k], +1, COL[f], 0.75, w=0.4)
        ak = auc(share[good, k], share[bad, k]); nums["KonIQ"][f"auc_share_{f}"] = round(ak, 3)
        nums["KonIQ"][f"auc_rawI_{f}"] = round(auc(imp[good, k], imp[bad, k]), 3)
        strong = abs(ak - 0.5) >= 0.2
        A.text(k, 1.0, f"{ak:.2f}", transform=A.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5,
               color=RED if strong else "0.35", weight="bold" if strong else "normal")
    A.set_xticks(range(10)); A.set_xticklabels([UNIT[f][0] for f in FACT]); A.set_xlim(-0.6, 9.6)
    for lab, f in zip(A.get_xticklabels(), FACT):
        lab.set_color(COL[f])
    A.set_ylabel("share of impairment (%)", fontsize=6.8, labelpad=1); A.tick_params(labelsize=6.5, pad=1)
    A.set_title(f"KonIQ-10k unseen images (n={len(kq)}): high-MOS quartile (grey, left) vs low-MOS quartile (colour, right); "
                f"AUC of the share above (>0.5: larger in low-MOS)", pad=9, fontsize=7.2)
    for sp in ("top", "right"):
        A.spines[sp].set_visible(False)
    fig.savefig(f"{OUT}/cand_B4_real_pairs.pdf"); fig.savefig(f"{OUT}/cand_B4_real_pairs.png", dpi=300); plt.close(fig)
    pd.Series(nums).to_json(f"{OUT}/numbers_B_real.json", indent=1); print(nums)


if __name__ == "__main__":
    main()
