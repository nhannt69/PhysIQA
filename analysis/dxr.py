"""Diagnose-then-repair: are the explanations actionable?

    python -m analysis.dxr --run kadid_cnx_s0 [--part kadid|authentic|both] [--max_n N] [--judges clipiqa niqe]

For every image the model names the dominant factor k* = argmax_k I_k(x). We apply a fixed, simple repair operator
for that factor (targeted) and compare with the repair operator of a random other factor (random) and, on KADID,
with the operator of the true distortion's factor (oracle-type) and the best of all operators (oracle-best).

Part A (KADID test, reference available -> full-reference ground truth): gain = PSNR(repair(x), ref) - PSNR(x, ref),
  same for SSIM. Also predicted vs actual score change: pred = I_{k*}(x) - I_{k*}(repair(x)), actual = z(repair) - z(x).
Part B (authentic, KonIQ test): no reference; external no-reference judges (pyiqa, not trained by us, e.g. clipiqa,
  niqe) score x and repair(x). Optional: if pyiqa is missing only our own predicted change is reported.

Prediction (falsifiable): targeted gain > random gain (paired, bootstrap CI), and targeted op == oracle-best op far
more often than 1/K. Outputs <ckpt_dir>/<run>/dxr/{kadid,authentic}.csv and metrics.json.
"""
import argparse
import os as _os
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import KADID, KADID_TYPE2FACTOR, KonIQ, to_tensor  # noqa: E402
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None


def _gamma(im, g):
    a = np.asarray(im, np.float32) / 255.
    return Image.fromarray(np.uint8(np.clip(a ** g, 0, 1) * 255 + 0.5))


def _grayworld(im):
    a = np.asarray(im, np.float32)
    m = a.reshape(-1, 3).mean(0); a = a * (m.mean() / np.maximum(m, 1e-3))
    return Image.fromarray(np.uint8(np.clip(a, 0, 255) + 0.5))


def _denoise(im):
    if cv2 is not None:
        a = cv2.fastNlMeansDenoisingColored(np.asarray(im)[:, :, ::-1].copy(), None, 7, 7, 7, 21)
        return Image.fromarray(a[:, :, ::-1].copy())
    return im.filter(ImageFilter.MedianFilter(3))


def _deblock(im):
    if cv2 is not None:
        return Image.fromarray(cv2.bilateralFilter(np.asarray(im), 7, 30, 5))
    return im.filter(ImageFilter.SMOOTH)


OPS = {"noise": _denoise,
       "blur": lambda im: im.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=2)),
       "compression": _deblock,
       "under": lambda im: _gamma(im, 0.7),
       "over": lambda im: _gamma(im, 1.4),
       "contrast": lambda im: ImageOps.autocontrast(im, cutoff=1),
       "saturation": lambda im: ImageEnhance.Color(im).enhance(1.3),
       "pixelate": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
       "sharpen": lambda im: im.filter(ImageFilter.GaussianBlur(0.8)),
       "color_shift": _grayworld}


def psnr(a, b):
    m = np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)
    return 10 * np.log10(255. ** 2 / max(m, 1e-8))


def ssim(a, b):
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(np.asarray(a), np.asarray(b), channel_axis=2, data_range=255))
    except Exception:  # noqa: BLE001
        return float("nan")


def to_pil(t):
    return Image.fromarray(np.uint8(t.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5))


def boot_ci(d, n=2000, seed=0):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    g = np.random.default_rng(seed); bs = [g.choice(d, len(d)).mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--which", default="last")
    ap.add_argument("--part", default="both")
    ap.add_argument("--max_n", type=int, default=None)
    ap.add_argument("--judges", nargs="*", default=["clipiqa", "niqe"])
    ap.add_argument("--koniq_split", default="seed01")
    args = ap.parse_args()
    run_dir = os.path.join(args.ckpt_dir, args.run)
    ck = torch.load(os.path.join(run_dir, f"{args.which}.pt"), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; cfg["model"]["pretrained"] = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg); model.load_state_dict(ck["model"]); model.to(dev).eval()
    F = model.factors; K = len(F)
    ops = [f for f in F if f in OPS]
    out = os.path.join(run_dir, "dxr"); os.makedirs(out, exist_ok=True)
    g = np.random.default_rng(0)

    @torch.no_grad()
    def score(ims):
        x = torch.stack([to_tensor(i) for i in ims]).to(dev)
        o = model(x)
        return o["z"].float().cpu().numpy(), o["imp"].float().cpu().numpy()

    M = {}
    if args.part in ("kadid", "both"):
        ds = KADID("test", seed=cfg["data"]["seed"], factors=F, max_items=args.max_n)
        rows = []
        for i in range(len(ds)):
            it = ds[i]
            x = to_pil(it["img"]); ref = Image.open(ds.ref_path(it["ref"])).convert("RGB")
            if ref.size != x.size:
                continue
            z0, I0 = score([x]); I0 = I0[0]
            kstar = ops[int(np.argmax([I0[F.index(f)] for f in ops]))]
            krand = g.choice([f for f in ops if f != kstar])
            ktrue = KADID_TYPE2FACTOR.get(int(it["type"]))
            reps = {f: OPS[f](x) for f in ops}
            zs, Is = score([reps[f] for f in ops])
            p0 = psnr(x, ref); gains = {f: psnr(reps[f], ref) - p0 for f in ops}
            fbest = max(gains, key=gains.get)
            r = dict(name=it["name"], type=int(it["type"]), level=int(it["level"]), k_star=kstar, k_rand=krand,
                     k_true=ktrue, k_best=fbest, psnr0=p0,
                     g_target=gains[kstar], g_rand=gains[krand], g_true=gains.get(ktrue, np.nan), g_best=gains[fbest],
                     s_target=ssim(reps[kstar], ref) - ssim(x, ref), s_rand=ssim(reps[krand], ref) - ssim(x, ref),
                     dz_pred=float(I0[F.index(kstar)] - Is[ops.index(kstar)][F.index(kstar)]),
                     dz_act=float(zs[ops.index(kstar)] - z0[0]), dz_rand=float(zs[ops.index(krand)] - z0[0]))
            rows.append(r)
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "kadid.csv"), index=False)
        from scipy.stats import spearmanr
        M["kadid"] = dict(n=len(df), gain_target_psnr=boot_ci(df.g_target), gain_rand_psnr=boot_ci(df.g_rand),
                          diff_target_minus_rand_psnr=boot_ci(df.g_target - df.g_rand),
                          diff_target_minus_rand_ssim=boot_ci(df.s_target - df.s_rand),
                          target_eq_best=float((df.k_star == df.k_best).mean()), chance=1.0 / len(ops),
                          target_eq_true=float((df.k_star == df.k_true).mean()),
                          gain_oracle_type=boot_ci(df.g_true), gain_oracle_best=boot_ci(df.g_best),
                          dz_pred_vs_act_srcc=float(spearmanr(df.dz_pred, df.dz_act)[0]))
        print("kadid", json.dumps(M["kadid"]), flush=True)
    if args.part in ("authentic", "both"):
        judges = {}
        try:
            import pyiqa
            for j in args.judges:
                judges[j] = pyiqa.create_metric(j, device=dev)
        except Exception as e:  # noqa: BLE001
            print("pyiqa unavailable:", str(e)[:120])
        ds = KonIQ("test", args.koniq_split, max_items=args.max_n)
        rows = []
        for i in range(len(ds)):
            it = ds[i]; x = to_pil(it["img"])
            z0, I0 = score([x]); I0 = I0[0]
            kstar = ops[int(np.argmax([I0[F.index(f)] for f in ops]))]
            krand = g.choice([f for f in ops if f != kstar])
            xt, xr = OPS[kstar](x), OPS[krand](x)
            zz, _ = score([xt, xr])
            r = dict(name=it["name"], mos=float(it["mos"]), k_star=kstar, k_rand=krand,
                     I_star=float(I0[F.index(kstar)]), dz_target=float(zz[0] - z0[0]), dz_rand=float(zz[1] - z0[0]))
            for jn, jm in judges.items():
                with torch.no_grad():
                    s = [float(jm(to_tensor(im).unsqueeze(0).to(dev))) for im in (x, xt, xr)]
                sgn = -1.0 if jm.lower_better else 1.0
                r[f"{jn}_target"] = sgn * (s[1] - s[0]); r[f"{jn}_rand"] = sgn * (s[2] - s[0])
            rows.append(r)
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "authentic.csv"), index=False)
        A = dict(n=len(df), dz_target_minus_rand=boot_ci(df.dz_target - df.dz_rand),
                 k_star_hist=df.k_star.value_counts().to_dict())
        top = df[df.I_star >= df.I_star.quantile(0.75)]  # images the model calls clearly impaired
        for jn in judges:
            A[f"{jn}_target_minus_rand"] = boot_ci(df[f"{jn}_target"] - df[f"{jn}_rand"])
            A[f"{jn}_target_minus_rand_topQ"] = boot_ci(top[f"{jn}_target"] - top[f"{jn}_rand"])
        M["authentic"] = A
        print("authentic", json.dumps(A), flush=True)
    json.dump(M, open(os.path.join(out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
