"""Re-train a public BIQA baseline on our exact reference-disjoint KADID-10k splits (fair comparison for Table main).

    python baselines/train_topiq.py --model topiq --seed 0 [--epochs 15]

topiq: TOPIQ-NR (CFANet, ResNet-50 backbone with ImageNet weights, pyiqa architecture), trained from the ImageNet
initialisation (no IQA-pretrained weights). Same loader, split, image size (512x384), epochs and MOS losses
(L1 + PLCC + rank) as PhysIQA; AdamW, lr 1e-4 (backbone 1e-5), cosine schedule with 1 warm-up epoch.
Writes logs/baseline_<model>_s<seed>.json with the last-epoch test SRCC / PLCC and the best-val epoch.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.data import KADID, collate  # noqa: E402
from physiqa.losses import plcc_loss, rank_loss  # noqa: E402


def build(name):
    if name == "topiq":
        from pyiqa.archs.topiq_arch import CFANet
        m = CFANet(semantic_model_name="resnet50", backbone_pretrain=True, use_ref=False, pretrained=False)
        bb = [p for n, p in m.named_parameters() if n.startswith("semantic_model")]
        hd = [p for n, p in m.named_parameters() if not n.startswith("semantic_model")]
        return m, bb, hd
    raise ValueError(name)


def evaluate(m, dl, dev):
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for b in dl:
            P.append(m(b["img"].to(dev)).float().flatten().cpu()); Y.append(b["y"].float())
    p, y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    m.train()
    return float(spearmanr(p, y)[0]), float(pearsonr(p, y)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="topiq"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--bb_lr", type=float, default=1e-5); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")
    tr = DataLoader(KADID("train", seed=a.seed, flip=True), batch_size=a.bs, shuffle=True, num_workers=6, collate_fn=collate, drop_last=True)
    va = DataLoader(KADID("val", seed=a.seed), batch_size=16, num_workers=4, collate_fn=collate)
    te = DataLoader(KADID("test", seed=a.seed), batch_size=16, num_workers=4, collate_fn=collate)
    m, bb, hd = build(a.model); m.to(dev).train()
    opt = torch.optim.AdamW([{"params": bb, "lr": a.bb_lr}, {"params": hd, "lr": 1e-4}], weight_decay=1e-5)
    total = a.epochs * len(tr); warm = len(tr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.cuda.amp.GradScaler()
    hist, best = [], -1
    for ep in range(a.epochs):
        for b in tr:
            x, y = b["img"].to(dev), b["y"].to(dev).float()
            with torch.autocast("cuda"):
                q = m(x).float().flatten()
            loss = (q - y).abs().mean() + plcc_loss(q, y) + rank_loss(q, y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        vs, _ = evaluate(m, va, dev); ts, tp = evaluate(m, te, dev)
        hist.append(dict(epoch=ep, val_srcc=vs, test_srcc=ts, test_plcc=tp)); best = max(best, vs)
        print(f"== epoch {ep}: val SRCC {vs:.4f} | test SRCC {ts:.4f} PLCC {tp:.4f}", flush=True)
    os.makedirs("logs", exist_ok=True)
    json.dump(dict(model=a.model, seed=a.seed, last=hist[-1], hist=hist), open(f"logs/baseline_{a.model}{a.tag}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
