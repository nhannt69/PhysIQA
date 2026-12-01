"""Numerical check for the paired (differential) factor loss before any full training run.

    python -m analysis.ft_check --run kadid_cnx_s0 --steps 1500

Claim checked: the collapse of photometric factors (under, contrast, sharpen, saturation) is caused by the absolute
single-image target (scene-dependent clean value -> regression to ~0), not by missing information in the features.
Test: freeze everything except theta_head; train it on pairs (x, render(x, k, v)) with authentic KonIQ bases using
  L_pair = sum_j smoothL1( (theta_j(deg) - theta_j(x)) / s_j , (j==k) * v * box / s_j )
then re-run the finite-difference Jacobian on held-out KonIQ images (jacobian_check groups are excluded from
training). Prediction: mean specificity rises clearly above the baseline (LQ 0.40 / HQ 0.46) and the photometric
diagonal entries become O(1). Writes <ckpt>/<run>_pairft/last.pt (same format) for jacobian_check / xeval.
"""
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F_

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import KONIQ_IMG_DIR, KONIQ_SCORES, SyntheticFactors, koniq_table  # noqa: E402
from physiqa.model import build_model  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_bases", type=int, default=3000)
    ap.add_argument("--photostats", action="store_true")
    ap.add_argument("--floor", type=float, default=0.0, help="weight of the logit floor loss relu(-3 - l)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--floor_t", type=float, default=-3.0, help="logit floor threshold t in relu(t - l)")
    ap.add_argument("--split_col", default="", help="restrict bases to the KonIQ train fold of this split column")
    ap.add_argument("--hold", type=int, default=60, help="top/bottom-MOS images excluded (used by jacobian_check)")
    args = ap.parse_args()
    ck = torch.load(os.path.join(args.ckpt_dir, args.run, "last.pt"), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["cfg"]); cfg["model"]["pretrained"] = False
    dev = torch.device("cuda")
    if args.photostats:
        cfg["model"]["photostats"] = True
    m = build_model(cfg)
    mi, un = m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=False)
    assert all(k.startswith("ps_head") for k in mi) and not un, (mi, un)
    m.to(dev)
    for p in m.parameters():
        p.requires_grad = False
    heads = list(m.theta_head.parameters()) + (list(m.ps_head.parameters()) if args.photostats else [])
    for p in heads:
        p.requires_grad = True
    m.eval()  # backbone frozen incl. norm statistics
    s = pd.read_csv(KONIQ_SCORES).sort_values("MOS")
    held = set(s.head(args.hold).image_name) | set(s.tail(args.hold).image_name)
    allowed = set(koniq_table().query(f"{args.split_col} == 'train'").img_name) if args.split_col else None
    names = [n for n in s.image_name.sample(frac=1, random_state=0) if n not in held and (allowed is None or n in allowed)][:args.n_bases]
    print("bases", len(names), "train-fold only" if allowed else "all", flush=True)
    paths = [os.path.join(KONIQ_IMG_DIR, n) for n in names]
    ds = SyntheticFactors(paths, m.factors, n_items=args.steps * args.bs, box_prob=0.5, two_factor_prob=0.2,
                          cache=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=4, shuffle=False)
    opt = torch.optim.AdamW(heads, lr=args.lr, weight_decay=1e-4)
    sc = m.scales.view(1, -1, 1, 1)
    for it, b in enumerate(dl):
        x = torch.cat([b["deg"], b["clean"]]).to(dev)
        th, _, _, _ = m.encode(x)
        nb = b["deg"].shape[0]
        H, W = th.shape[-2:]
        mask = F_.interpolate(b["mask"].to(dev), size=(H, W), mode="area")
        tgt = b["units"].to(dev).view(nb, -1, 1, 1) * mask
        d = (th[:nb] - th[nb:]) / sc
        loss = F_.smooth_l1_loss(d, tgt / sc, beta=0.1)
        if args.floor > 0:
            lg = torch.log(torch.expm1((th / sc).clamp_min(1e-6)))
            loss = loss + args.floor * F_.relu(args.floor_t - lg).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % 100 == 0:
            print(f"step {it} pair loss {loss.item():.4f}", flush=True)
    out = os.path.join(args.ckpt_dir, args.run + ("_pairft_ps" if args.photostats else "_pairft") + args.tag); os.makedirs(out, exist_ok=True)
    torch.save(dict(model=m.state_dict(), cfg=cfg, epoch=ck.get("epoch", -1)), os.path.join(out, "last.pt"))
    print("saved", out)


if __name__ == "__main__":
    main()
