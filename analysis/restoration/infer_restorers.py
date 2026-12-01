"""Generate restoration outputs that do not already exist on disk (inference only, public / author checkpoints).

  dehaze : SOTS-outdoor, first N images (sorted)  -> PromptIR (official 3-task), AdaIR-3D, MoCE-IR-AIO3
  deblur : GoPro test, 3 frames x 11 sequences, centre crop 512x512 -> AdaIR-5D, MoCE-IR-AIO5, Restormer (motion)
  sr     : Urban100 HR centre crop 512x512, LR = bicubic x4 (PIL) -> Bicubic, RRDB-PSNR, ESRGAN, Real-ESRGAN (x4)

Writes to outputs/<task>/{input,gt,<method>}/<name>.png . The WaFIR repo is only read (checkpoint loader imported).
    python -m analysis.restoration.infer_restorers --tasks dehaze deblur sr
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from physiqa.paths import DATA_ROOT  # noqa: E402

IR = os.environ.get("WAFIR_ROOT", "WaFIR")      # WaFIR repository (all-in-one restorers and their checkpoint loader)
ESR = os.environ.get("ESRGAN_ROOT", "ESRGAN")   # ESRGAN repository (RRDBNet architecture)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
dev = torch.device("cuda")


def save(a, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.fromarray(np.clip(np.round(a * 255), 0, 255).astype(np.uint8)).save(p)


def arr(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.


def run(net, a, mult=16, scale=1):
    x = torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)
    h, w = x.shape[2:]; ph, pw = (mult - h % mult) % mult, (mult - w % mult) % mult
    xp = Fn.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        y = net(xp)
    if isinstance(y, (list, tuple)):
        y = y[0]
    return y[0, :, :h * scale, :w * scale].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()


def aio(name):
    sys.path.insert(0, IR); sys.path.insert(0, os.path.join(IR, "analysis"))
    from attn_rank_multi import build
    net, miss, unexp = build(name)
    assert not miss and not unexp, (name, miss[:5], unexp[:5])
    return net.to(dev).float().eval()


def rrdb(path):
    sys.path.insert(0, os.path.join(ESR, "src"))
    import RRDBNet_arch as A
    net = A.RRDBNet(3, 3, 64, 23, gc=32); sd = torch.load(path, map_location="cpu")
    if "body.0.rdb1.conv1.weight" in sd:  # Real-ESRGAN (ai-forever) key names -> ESRGAN names
        ren = {"conv_body": "trunk_conv", "body.": "RRDB_trunk.", "rdb1": "RDB1", "rdb2": "RDB2", "rdb3": "RDB3",
               "conv_up1": "upconv1", "conv_up2": "upconv2", "conv_hr": "HRconv"}
        new = {}
        for k, v in sd.items():
            for a, b in ren.items():
                k = k.replace(a, b)
            new[k] = v
        sd = new
    net.load_state_dict(sd, strict=True)
    return net.to(dev).eval()


def centre(a, s=512):
    h, w = a.shape[:2]; y0, x0 = (h - s) // 2, (w - s) // 2
    return a[y0:y0 + s, x0:x0 + s]


def free(net):
    del net; torch.cuda.empty_cache()


def dehaze(n):
    D = f"{IR}/test/Main/dehaze"; files = sorted(glob.glob(f"{D}/input/*.jpg") + glob.glob(f"{D}/input/*.png"))[:n]
    for f in files:
        b = os.path.splitext(os.path.basename(f))[0] + ".png"; save(arr(f), f"{OUT}/dehaze/input/{b}")
        save(arr(f"{D}/target/{b.split('_')[0]}.png"), f"{OUT}/dehaze/gt/{b}")
    for meth, key in (("PromptIR", "promptir_official"), ("AdaIR", "adair3d"), ("MoCE-IR", "moceir_aio3")):
        net = aio(key)
        for f in files:
            save(run(net, arr(f)), f"{OUT}/dehaze/{meth}/{os.path.splitext(os.path.basename(f))[0]}.png")
        print("dehaze", meth, flush=True); free(net)


def realhaze(task, hazy, gt_of, long_side=800):
    """Real haze (Dense-Haze / O-HAZE): downscale pairs to long_side px (models trained on ~600 px SOTS; 12 GB GPU)."""
    files = sorted(glob.glob(hazy))
    for f in files:
        b = os.path.splitext(os.path.basename(f))[0].replace("_hazy", "") + ".png"
        for src, sub in ((f, "input"), (gt_of(f), "gt")):
            im = Image.open(src).convert("RGB"); s = long_side / max(im.size)
            im = im.resize((round(im.size[0] * s) // 16 * 16, round(im.size[1] * s) // 16 * 16), Image.BICUBIC)
            im.save(_mk(f"{OUT}/{task}/{sub}/{b}"))
    for meth, key in (("PromptIR", "promptir_official"), ("AdaIR", "adair3d"), ("MoCE-IR", "moceir_aio3")):
        net = aio(key)
        for f in sorted(glob.glob(f"{OUT}/{task}/input/*.png")):
            save(run(net, arr(f)), f"{OUT}/{task}/{meth}/{os.path.basename(f)}")
        print(task, meth, flush=True); free(net)


def deblur(per_seq):
    seqs = sorted(glob.glob(f"{IR}/test/Main/deblur/gopro/GOPR*"))
    items = []
    for s in seqs:
        fr = sorted(glob.glob(f"{s}/blur/*.png")); idx = np.linspace(0, len(fr) - 1, per_seq + 2)[1:-1].round().astype(int)
        items += [(s, fr[i]) for i in idx]
    for s, f in items:
        b = f"{os.path.basename(s)}_{os.path.basename(f)}"
        save(centre(arr(f)), f"{OUT}/deblur/input/{b}"); save(centre(arr(os.path.join(s, 'sharp', os.path.basename(f)))), f"{OUT}/deblur/gt/{b}")
    for meth, key in (("AdaIR", "adair5d"), ("MoCE-IR", "moceir_aio5"), ("Restormer", "restormer_motion")):
        net = aio(key)
        for s, f in items:
            b = f"{os.path.basename(s)}_{os.path.basename(f)}"
            save(run(net, arr(f"{OUT}/deblur/input/{b}")), f"{OUT}/deblur/{meth}/{b}")
        print("deblur", meth, flush=True); free(net)


def sr(n):
    files = sorted(glob.glob(f"{IR}/test/Main/denoise/urban100/*.png"))[:n]
    for f in files:
        b = os.path.basename(f); hr = Image.open(f).convert("RGB")            # this Urban100 copy is 512 px on the long side
        W4, H4 = hr.size[0] // 4 * 4, hr.size[1] // 4 * 4; hr = hr.crop((0, 0, W4, H4))
        lr = hr.resize((W4 // 4, H4 // 4), Image.BICUBIC)
        hr.save(_mk(f"{OUT}/sr/gt/{b}")); lr.save(_mk(f"{OUT}/sr/lr/{b}"))
        lr.resize((W4, H4), Image.NEAREST).save(_mk(f"{OUT}/sr/input/{b}"))      # LR shown at HR size (nearest)
        lr.resize((W4, H4), Image.BICUBIC).save(_mk(f"{OUT}/sr/Bicubic/{b}"))
    for meth, p in (("RRDB-PSNR", f"{ESR}/models/RRDB_PSNR_x4.pth"), ("ESRGAN", f"{ESR}/models/RRDB_ESRGAN_x4.pth"),
                    ("Real-ESRGAN", f"{ESR}/models/RealESRGAN_weights/RealESRGAN_x4.pth")):
        net = rrdb(p)
        for f in files:
            b = os.path.basename(f); save(run(net, arr(f"{OUT}/sr/lr/{b}"), mult=1, scale=4), f"{OUT}/sr/{meth}/{b}")
        print("sr", meth, flush=True); free(net)


def _mk(p):
    os.makedirs(os.path.dirname(p), exist_ok=True); return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", nargs="+", default=["dehaze", "deblur", "sr"])
    ap.add_argument("--n", type=int, default=50); a = ap.parse_args()
    torch.manual_seed(0)
    if "dehaze" in a.tasks: dehaze(a.n)
    if "deblur" in a.tasks: deblur(3)
    if "sr" in a.tasks: sr(a.n)
    if "densehaze" in a.tasks:
        realhaze("densehaze", os.path.join(DATA_ROOT, "Dense-Haze/hazy/*_hazy.png"), lambda f: f.replace("hazy", "GT").replace("_GT.png", "_GT.png"))
    if "ohaze" in a.tasks:
        realhaze("ohaze", os.path.join(DATA_ROOT, "O-HAZE/# O-HAZY NTIRE 2018/hazy/*_hazy.*"), lambda f: f.replace("hazy", "GT"))
