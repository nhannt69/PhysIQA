"""Per-frame PhysIQA (koniq_v14bft_s01) + NR baselines on the Basler manifest.
   python -m analysis.basler.eval_frames --manifest manifest.csv --mode resize|crop --out per_image_<mode>.csv
resize = long side 512 (KonIQ training scale 512x384, as domain_eval.py); crop = native 512x512 centre crop."""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from PIL import Image
from analysis.metric_compare import physiqa

ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--mode", default="resize")
ap.add_argument("--out", required=True); ap.add_argument("--run", default="koniq_v14bft_s01"); ap.add_argument("--no_nr", action="store_true")
a = ap.parse_args()
dev = torch.device("cuda")
m = physiqa(a.run).to(dev).eval(); F = list(m.factors)
NR = {}
if not a.no_nr:
    import pyiqa
    NR = {n: pyiqa.create_metric(n, device=dev) for n in ("topiq_nr", "musiq", "niqe", "clipiqa")}


def load(p):
    im = Image.open(p).convert("RGB")
    if a.mode == "crop":
        w, h = im.size; return im.crop((w // 2 - 256, h // 2 - 256, w // 2 + 256, h // 2 + 256))
    s = 512 / max(im.size); return im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)


def stats(im):
    g = np.asarray(im.convert("L"), np.float32); c = np.asarray(im, np.float32)
    gx, gy = np.diff(g, axis=1)[:-1], np.diff(g, axis=0)[:, :-1]
    return dict(mean_lum=float(g.mean()), sat_frac=float((c.max(2) >= 250).mean()), dark_frac=float((g <= 10).mean()),
                tenengrad=float(np.mean(gx ** 2 + gy ** 2)))


man = pd.read_csv(a.manifest).drop_duplicates("file"); rows = []; done = set()
if os.path.exists(a.out):
    old = pd.read_csv(a.out); rows = old.to_dict("records"); done = set(old.file)
for i, r in enumerate(man.itertuples()):
    if r.file in done:
        continue
    im = load(r.file); x = torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        o = m(x)
        rec = dict(file=r.file, Q=float(o["q"][0]))
        th = o["theta"].float().mean((2, 3))[0].cpu().numpy(); I = o["imp"][0].float().cpu().numpy()
        rec.update({f"theta_{k}": float(v) for k, v in zip(F, th)}); rec.update({f"I_{k}": float(v) for k, v in zip(F, I)})
        for k, mt in NR.items():
            rec[k] = float(mt(x))
    rec.update(stats(im)); rows.append(rec)
    if i % 50 == 0:
        print(i, len(man), flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)
pd.DataFrame(rows).to_csv(a.out, index=False)
torch.cuda.empty_cache(); print("done", len(rows))
