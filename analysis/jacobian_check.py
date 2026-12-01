"""Factor response (finite-difference Jacobian) on authentic photos.

    python -m analysis.jacobian_check --run kadid_cnx_s0 [--n 60]

For base images x (KonIQ: top-MOS 'HQ' group and bottom-MOS 'LQ' group) and each factor k rendered at a mid value v_k:
  J[k, j] = mean_x ( theta_bar_j(render(x, k, v_k)) - theta_bar_j(x) ) / scale_j
Specificity of row k = |J[k,k]| / sum_j |J[k,j]| (1 = only the right factor responds). Identifiability on a content
distribution requires a diagonal-dominant J there; the collapse seen on KonIQ (inter-factor SRCC 0.98) predicts low
specificity on LQ authentic bases, higher on HQ bases (closer to the pristine bases used in training).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import KONIQ_IMG_DIR, KONIQ_SCORES, load_rgb, render, to_tensor  # noqa: E402
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402

MID = {"noise": 20.0, "blur": 2.0, "compression": 70.0, "under": 1.2, "over": 1.0, "contrast": 1.0,
       "saturation": 1.5, "pixelate": 2.0, "sharpen": 2.0, "color_shift": 6.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    ck = torch.load(os.path.join(args.ckpt_dir, args.run, "last.pt"), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; cfg["model"]["pretrained"] = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model(cfg); m.load_state_dict(ck["model"]); m.to(dev).eval()
    F = m.factors; sc = m.scales.cpu().numpy()
    s = pd.read_csv(KONIQ_SCORES).sort_values("MOS")
    groups = {"LQ": s.head(args.n).image_name.tolist(), "HQ": s.tail(args.n).image_name.tolist()}
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def th(arrs):
        x = torch.stack([torch.from_numpy(a).permute(2, 0, 1).float() for a in arrs]).to(dev)
        return m(x)["theta"].float().mean((2, 3)).cpu().numpy() / sc

    res = {}
    for gname, names in groups.items():
        J = np.zeros((len(F), len(F)))
        for nm in names:
            a = np.asarray(load_rgb(os.path.join(KONIQ_IMG_DIR, nm), size=(512, 384)), np.float32) / 255.
            t0 = th([a])[0]
            degs = [render(a, f, MID[f], rng).astype(np.float32) for f in F]
            J += th(degs) - t0[None]
        J /= len(names)
        spec = np.abs(np.diag(J)) / np.abs(J).sum(1)
        res[gname] = dict(specificity=dict(zip(F, spec.round(3).tolist())), mean_specificity=float(spec.mean()),
                          diag_positive=int((np.diag(J) > 0).sum()), J=J.round(4).tolist())
        print(gname, "mean specificity", round(float(spec.mean()), 3), dict(zip(F, spec.round(2).tolist())))
        print(gname, "diag gain", dict(zip(F, np.round(np.abs(np.diag(J)), 2).tolist())), flush=True)
        print(pd.DataFrame(J, index=[f"+{f}" for f in F], columns=F).round(3).to_string())
    out = os.path.join(args.ckpt_dir, args.run, "jacobian_check.json")
    json.dump(dict(F=F, mid=MID, res=res), open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
