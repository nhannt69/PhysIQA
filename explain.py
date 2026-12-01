"""Explain the quality of single images with a trained PhysIQA checkpoint.

    python explain.py --ckpt checkpoints/koniq_v14bft_s01/last.pt --images photo1.jpg photo2.png [--size 512 384]
                      [--save_maps out_dir]

For every image prints Q, the measured factor values in physical units, the impairments I_k (z-domain Shapley
values are -I_k) and the exact Q-domain Shapley values, which sum to Q - g(b + r). The factor with the most negative
Shapley value is the predicted dominant cause. With --save_maps the attribution maps A_k(p) are written as .npz.
"""
import argparse
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import load_rgb, to_tensor  # noqa: E402
from physiqa.explain import explain, format_explanation  # noqa: E402
from physiqa.model import build_model  # noqa: E402


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["cfg"])
    cfg["model"]["pretrained"] = False  # weights come from the checkpoint
    model = build_model(cfg)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint written by train.py (last.pt or best.pt)")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--size", nargs=2, type=int, default=[512, 384], metavar=("W", "H"),
                    help="resize to W x H before scoring (training resolution 512 x 384); 0 0 keeps the size")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_maps", default=None, help="folder for per-image attribution maps (.npz)")
    a = ap.parse_args()
    model = load_checkpoint(a.ckpt, a.device)
    size = None if a.size == [0, 0] else tuple(a.size)
    for p in a.images:
        x = to_tensor(load_rgb(p, size=size))[None].to(a.device)
        with torch.no_grad():
            out = model(x)
        ex = explain(model, out)
        print(f"\n== {p}")
        print(format_explanation(model, ex, 0))
        k = int(torch.argmin(ex["shapley_q"][0]))
        print(f"dominant factor: {model.factors[k]}")
        if a.save_maps:
            os.makedirs(a.save_maps, exist_ok=True)
            name = os.path.splitext(os.path.basename(p))[0]
            np.savez_compressed(os.path.join(a.save_maps, f"{name}.npz"), factors=np.array(model.factors),
                                amap=out["amap"][0].cpu().numpy(), theta=out["theta"][0].cpu().numpy())


if __name__ == "__main__":
    main()
