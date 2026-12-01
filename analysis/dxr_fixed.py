"""Stronger control for diagnose-then-repair on authentic photos: targeted op vs the best FIXED op (the single
operator that, applied to every image, gives the largest mean judge gain - chosen with hindsight on the same data,
so it favours the control). python -m analysis.dxr_fixed --run kadid_cnx_s0 --max_n 600 --judges clipiqa musiq-spaq"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis.dxr import OPS, boot_ci, to_pil
from physiqa.data import KonIQ, to_tensor
from physiqa.model import build_model
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--max_n", type=int, default=600)
ap.add_argument("--judges", nargs="+", default=["clipiqa", "musiq-spaq"]); ap.add_argument("--which", default="last")
ap.add_argument("--ckpt_dir", default=CKPT_DIR)
a = ap.parse_args()
ck = torch.load(os.path.join(a.ckpt_dir, a.run, f"{a.which}.pt"), map_location="cpu", weights_only=False)
cfg = ck["cfg"]; cfg["model"]["pretrained"] = False
dev = torch.device("cuda"); m = build_model(cfg)
m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}); m.to(dev).eval()
import pyiqa
from physiqa.paths import CKPT_DIR  # noqa: E402
J = {j: pyiqa.create_metric(j, device=dev) for j in a.judges}
F = m.factors; ops = [f for f in F if f in OPS]
ds = KonIQ("test", "seed01", max_items=a.max_n)
G = {j: [] for j in J}; ks = []
with torch.no_grad():
    for i in range(len(ds)):
        x = to_pil(ds[i]["img"]); I = m(to_tensor(x)[None].to(dev))["imp"][0].float().cpu().numpy()
        ks.append(ops.index(ops[int(np.argmax([I[F.index(f)] for f in ops]))]))
        ims = [x] + [OPS[f](x) for f in ops]
        for j, jm in J.items():
            s = np.array([float(jm(to_tensor(im)[None].to(dev))) for im in ims]); s = -s if jm.lower_better else s
            G[j].append(s[1:] - s[0])
ks = np.array(ks); M = {}
for j in J:
    g = np.stack(G[j]); best_fixed = int(g.mean(0).argmax()); tgt = g[np.arange(len(g)), ks]
    M[j] = dict(best_fixed_op=ops[best_fixed], mean_gain_per_op=dict(zip(ops, g.mean(0).round(4).tolist())),
                targeted=boot_ci(tgt), best_fixed=boot_ci(g[:, best_fixed]), targeted_minus_best_fixed=boot_ci(tgt - g[:, best_fixed]),
                oracle_per_image=boot_ci(g.max(1)), targeted_is_best_op=float((g.argmax(1) == ks).mean()))
    print(j, json.dumps(M[j]), flush=True)
out = os.path.join(a.ckpt_dir, a.run, "dxr"); os.makedirs(out, exist_ok=True)
json.dump(M, open(os.path.join(out, "fixed_control.json"), "w"), indent=1)
