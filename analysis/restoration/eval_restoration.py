"""Score restoration outputs with FR metrics (PSNR/SSIM/LPIPS vs GT), NR metrics (TOPIQ-NR, NIQE, MUSIQ) and PhysIQA
(Q, Shapley impairments I_k, mean theta_k in physical units). One row per (task, image, method); Input and GT included.

    python -m analysis.restoration.eval_restoration [--run koniq_v14bft_s01] [--tasks sr denoise25 denoise50 derain dehaze deblur]
Writes per_image_<task>.csv into this folder (cached; delete the file to recompute).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyiqa
import torch
from PIL import Image

from analysis.metric_compare import physiqa  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
O = f"{HERE}/outputs"
# external repositories with test sets and restoration outputs (set the environment variables)
P = os.environ.get("PROMPTIR_ROOT", "PromptIR")
W = os.environ.get("WAFIR_ROOT", "WaFIR")


def lst(d, pat="*.png"):
    return sorted(glob.glob(os.path.join(d, pat)))


def bn(p):
    return os.path.basename(p)


def denoise_task(sig):
    clean = lst(f"{P}/test/denoise/bsd68/original")
    meth = {"PromptIR": f"{P}/results/bsd68/promptir/sigma_{sig}", "AdaIR": f"{P}/results/bsd68/adair/sigma_{sig}",
            "WaFIR": f"{P}/results/bsd68/wafir/sigma_{sig}"}
    items = []
    for idx, c in enumerate(clean):  # noisy input regenerated exactly as in _infer_batch.py (seed idx*1000+sigma)
        cl = np.array(Image.open(c).convert("RGB")).astype(np.float32)
        np.random.seed(idx * 1000 + sig)
        noisy = np.clip(cl + np.random.randn(*cl.shape) * sig, 0, 255).astype(np.uint8)
        stem = os.path.splitext(bn(c))[0]
        items.append(dict(name=bn(c), Input=noisy, GT=c, **{k: f"{v}/{stem}.png" for k, v in meth.items()}))
    return list(meth), items


def gen_task(task, methods, gt_dir=None, inp_dir=None, gt_prefix=""):
    inp_dir = inp_dir or f"{O}/{task}/input"; gt_dir = gt_dir or f"{O}/{task}/gt"
    items = [dict(name=bn(f), Input=f, GT=f"{gt_dir}/{gt_prefix}{bn(f)}", **{m: d.format(n=bn(f)) for m, d in methods.items()})
             for f in lst(inp_dir)]
    return list(methods), items


def build(task):
    if task == "sr":
        return gen_task("sr", {m: f"{O}/sr/{m}/{{n}}" for m in ("Bicubic", "RRDB-PSNR", "ESRGAN", "Real-ESRGAN")})
    if task.startswith("denoise"):
        return denoise_task(int(task[7:]))
    if task == "derain":
        return gen_task("derain", {"PromptIR": f"{P}/results/rain100L/derain/promptir/{{n}}",
                                   "AdaIR": f"{P}/results/rain100L/derain/adair/{{n}}",
                                   "WaFIR": f"{P}/results/rain100L/derain/wafir/{{n}}"},
                        gt_dir=f"{P}/test/derain/Rain100L/target", inp_dir=f"{P}/test/derain/Rain100L/input", gt_prefix="no")
    if task == "dehaze":
        return gen_task("dehaze", {"PromptIR": f"{O}/dehaze/PromptIR/{{n}}", "AdaIR": f"{O}/dehaze/AdaIR/{{n}}",
                                   "MoCE-IR": f"{O}/dehaze/MoCE-IR/{{n}}", "WaFIR": f"{W}/output/dehaze/{{n}}"})
    if task in ("densehaze", "ohaze"):
        return gen_task(task, {m: f"{O}/{task}/{m}/{{n}}" for m in ("PromptIR", "AdaIR", "MoCE-IR")})
    if task == "deblur":
        return gen_task("deblur", {m: f"{O}/deblur/{m}/{{n}}" for m in ("AdaIR", "MoCE-IR", "Restormer")})
    raise KeyError(task)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="koniq_v14bft_s01")
    ap.add_argument("--tasks", nargs="+", default=["sr", "denoise25", "denoise50", "derain", "dehaze", "deblur"])
    a = ap.parse_args()
    dev = torch.device("cuda"); m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
    NR = {n: pyiqa.create_metric(n, device=dev) for n in ("topiq_nr", "niqe", "musiq")}
    FR = {n: pyiqa.create_metric(n, device=dev) for n in ("psnr", "ssim", "lpips")}

    def ten(x):
        x = np.asarray(Image.open(x).convert("RGB")) if isinstance(x, str) else x
        return torch.from_numpy(np.asarray(x, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)

    for task in a.tasks:
        out = f"{HERE}/per_image_{task}.csv"
        if os.path.exists(out):
            print("cached", out); continue
        meths, items = build(task); rows = []
        for it in items:
            gt = ten(it["GT"])
            for meth in ["Input"] + meths + ["GT"]:
                x = ten(it[meth])
                if x.shape != gt.shape:  # WaFIR outputs are centre-cropped to a multiple of 16 -> centre-crop both
                    h, w = min(x.shape[2], gt.shape[2]), min(x.shape[3], gt.shape[3])
                    cc = lambda t: t[..., (t.shape[2] - h) // 2:(t.shape[2] - h) // 2 + h, (t.shape[3] - w) // 2:(t.shape[3] - w) // 2 + w]  # noqa: E731
                    x = cc(x); g = cc(gt)
                else:
                    g = gt
                r = dict(task=task, image=it["name"], method=meth)
                with torch.no_grad():
                    if meth != "GT":
                        r.update({k: float(f(x, g)) for k, f in FR.items()})
                    r.update({k: float(f(x)) for k, f in NR.items()})
                    o = m(x)
                r["Q"] = float(o["q"][0])
                imp = o["imp"][0].float().cpu().numpy(); th = o["theta"].float().mean((2, 3))[0].cpu().numpy()
                r.update({f"I_{f}": float(v) for f, v in zip(F, imp)}); r.update({f"th_{f}": float(v) for f, v in zip(F, th)})
                rows.append(r)
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows), flush=True)


if __name__ == "__main__":
    main()
