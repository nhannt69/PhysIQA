"""Agreement with human scores: PhysIQA vs classic / learned IQA metrics (pyiqa).

    python -m analysis.metric_compare --set koniq|kadid [--metrics ...] [--runs koniq_v12_s01 koniq_v13_s01]

koniq: seed01 test fold (authentic, no reference) -> NR metrics only.
kadid: reference-disjoint seed0 test split (synthetic, with reference) -> FR (PSNR, SSIM, MS-SSIM, LPIPS, DISTS) + NR.
Per (set, metric) scores are cached as CSV; summary = SRCC / KRCC / PLCC (after 4-parameter logistic) vs MOS.
FID is a distribution-level distance (one number per image set), so it has no per-image score to correlate with MOS.
"""
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import KADID_ROOT, KONIQ_IMG_DIR, kadid_table, koniq_table  # noqa: E402
from physiqa.paths import DATA_ROOT, CKPT_DIR, RESULTS_DIR  # noqa: E402

OUT = os.environ.get("PHYSIQA_MC_OUT", os.path.join(RESULTS_DIR, "metric_compare"))
FR = ["psnr", "ssim", "ms_ssim", "lpips", "dists"]
NR = ["niqe", "brisque", "clipiqa", "musiq-spaq", "topiq_nr-spaq", "musiq", "topiq_nr", "maniqa", "liqe_mix"]
# training data of the learned NR metrics (pyiqa default weights) - overlap flags for the table
TRAINED_ON = {"musiq": "KonIQ", "topiq_nr": "KonIQ", "maniqa": "KonIQ", "liqe_mix": "KonIQ+KADID+4",
              "musiq-spaq": "SPAQ", "topiq_nr-spaq": "SPAQ", "clipiqa": "zero-shot", "niqe": "none", "brisque": "LIVE"}


def mrart_table(root=os.path.join(DATA_ROOT, "physiqa_domain/raw/MRART"), out=os.path.join(DATA_ROOT, "physiqa_domain/mrart_slices")):
    """MR-ART T1w volumes -> 5 axial slice PNGs each (same preprocessing as mri_eval.py); mos = 4 - expert (1 good..3 bad)."""
    import glob
    from analysis.mri_eval import slices
    os.makedirs(out, exist_ok=True)
    sc = pd.read_csv(os.path.join(root, "scores.tsv"), sep="	").set_index("bids_name")["score"].to_dict()
    rows = []
    for sd in sorted(glob.glob(os.path.join(root, "sub-*"))):
        sub = os.path.basename(sd)
        for acq in ("standard", "headmotion1", "headmotion2"):
            f = os.path.join(sd, f"{sub}_acq-{acq}_T1w.nii.gz"); key = f"{sub}_acq-{acq}_T1w"
            if not (os.path.exists(f) and os.path.getsize(f) > 1e6 and key in sc):
                continue
            ps = [os.path.join(out, f"{key}_{i}.png") for i in range(5)]
            if not all(map(os.path.exists, ps)):
                for im, pp in zip(slices(f), ps):
                    im.save(pp)
            rows += [dict(img=pp, ref="", mos=4.0 - sc[key], vol=key) for pp in ps]
    return pd.DataFrame(rows)


def table(name):
    if name == "mrart":
        return mrart_table()
    if name == "koniq":
        df = koniq_table(); df = df[df["seed01"] == "val"].reset_index(drop=True)
        return pd.DataFrame(dict(img=[os.path.join(KONIQ_IMG_DIR, f) for f in df.img_name], ref="", mos=df.MOS))
    df = kadid_table(seed=0); df = df[df.split == "test"].reset_index(drop=True)
    im = lambda f: os.path.join(KADID_ROOT, "images", f)  # noqa: E731
    return pd.DataFrame(dict(img=df.dist_img.map(im), ref=df.ref_img.map(im), mos=df.dmos))


def tens(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.).permute(2, 0, 1)[None]


def physiqa(run, ckpt_dir=CKPT_DIR):
    from physiqa.model import build_model
    ck = torch.load(os.path.join(ckpt_dir, run, "last.pt"), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["cfg"]); cfg["model"]["pretrained"] = False
    m = build_model(cfg); m.load_state_dict({k: v.float() for k, v in ck["model"].items()}); return m


def score(name, df, dev):
    if name.startswith("koniq_v"):
        m = physiqa(name).to(dev).eval(); lower = False
        f = lambda x, y: m(x)["q"]  # noqa: E731
    else:
        import pyiqa
        m = pyiqa.create_metric(name, device=dev); lower = bool(m.lower_better)
        f = (lambda x, y: m(x, y)) if name in FR else (lambda x, y: m(x))  # noqa: E731
    s = []
    with torch.no_grad():
        for r in df.itertuples():
            x = tens(r.img).to(dev); y = tens(r.ref).to(dev) if r.ref else None
            s.append(float(f(x, y)))
    return np.array(s), lower


def logistic(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / (abs(b4) + 1e-8))) + b2


def plcc_fit(s, mos):
    try:
        p, _ = curve_fit(logistic, s, mos, p0=[mos.max(), mos.min(), np.mean(s), np.std(s) + 1e-6], maxfev=20000)
        return pearsonr(logistic(s, *p), mos)[0]
    except Exception:
        return abs(pearsonr(s, mos)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["koniq", "kadid", "mrart"])
    ap.add_argument("--metrics", nargs="*")
    ap.add_argument("--runs", nargs="*", default=["koniq_v12_s01", "koniq_v13_s01"])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = table(a.set); os.makedirs(OUT, exist_ok=True)
    names = a.metrics or (a.runs + (FR if a.set == "kadid" else []) + NR)
    rows = []
    for n in names:
        p = os.path.join(OUT, f"{a.set}_{n}.csv")
        if os.path.exists(p):
            c = pd.read_csv(p); s, lower = c.score.values, bool(c.lower[0])
        else:
            try:
                s, lower = score(n, df, dev)
            except Exception as e:  # keep going if one pyiqa metric fails (weights, memory)
                print(f"[skip] {n}: {type(e).__name__} {str(e)[:120]}", flush=True); continue
            pd.DataFrame(dict(img=df.img, score=s, lower=lower)).to_csv(p, index=False)
        mos = df.mos.values.astype(float); ss = -s if lower else s
        if "vol" in df:  # MR-ART: one score per volume (mean over its slices)
            g = pd.DataFrame(dict(vol=df.vol, ss=ss, mos=mos)).groupby("vol").mean()
            ss, mos = g.ss.values, g.mos.values
        ok = np.isfinite(ss)
        rows.append(dict(metric=n, type=("PhysIQA" if n.startswith("koniq_v") else "FR" if n in FR else "NR"),
                         trained_on=TRAINED_ON.get(n, "KonIQ(+KADID factors)" if n.startswith("koniq_v") else "none"),
                         SRCC=spearmanr(ss[ok], mos[ok])[0], KRCC=kendalltau(ss[ok], mos[ok])[0],
                         PLCC=plcc_fit(ss[ok], mos[ok]), n=int(ok.sum())))
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows).round(4)
    t.to_csv(os.path.join(OUT, f"summary_{a.set}.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
