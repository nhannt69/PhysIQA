"""CPU smoke test of the released configurations (no data, no pretrained weights needed).

    python tests/test_smoke.py [--config configs/koniq_v14b.yaml]

Builds the model from the config (backbone with random weights), forwards a random 2x3x384x384 batch, checks output
shapes, that Q is finite, that the z-domain contributions -I_k sum to z - (b + r) and the Q-domain Shapley values
sum to Q - g(b + r), and runs one backward pass through the MOS losses and the dominant-factor loss L_dom.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.config import load_cfg  # noqa: E402
from physiqa.explain import explain  # noqa: E402
from physiqa.losses import dominant_factor_loss, plcc_loss, rank_loss  # noqa: E402
from physiqa.model import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/koniq_v14b.yaml")
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    torch.manual_seed(0)
    cfg = load_cfg(a.config)
    cfg["model"]["pretrained"] = False
    model = build_model(cfg).eval()
    with torch.no_grad():  # move the zero-initialised heads away from their init so the checks are not trivial
        for name, p in model.named_parameters():
            if not name.startswith("backbone"):
                p.add_(0.05 * torch.randn_like(p))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"config {a.config}: backbone {cfg['model'].get('backbone')}, K = {model.K} factors {model.factors}")
    print(f"parameters {n_par / 1e6:.2f} M")
    x = torch.rand(2, 3, 384, 384)
    with torch.no_grad():
        out = model(x)
    B, K = 2, model.K
    H, W = out["theta"].shape[-2:]
    shapes = {k: tuple(v.shape) for k, v in out.items()}
    print("output shapes:", shapes)
    assert shapes["q"] == (B,) and shapes["z"] == (B,) and shapes["r"] == (B,)
    assert shapes["theta"] == (B, K, H, W) and shapes["w"] == (B, K, H, W) and shapes["amap"] == (B, K, H, W)
    assert shapes["imp"] == (B, K) and shapes["m"] == (B, 1, H, W) and (H, W) == (24, 24)
    assert torch.isfinite(out["q"]).all(), "Q is not finite"
    print("Q =", [round(float(v), 6) for v in out["q"]])

    def exactness(out):
        ex = explain(model, out)
        return (float((ex["contrib_z"].sum(1) - (ex["z"] - ex["baseline_z"])).abs().max()),
                float((ex["shapley_q"].sum(1) - (ex["q"] - ex["baseline_q"])).abs().max()),
                float((out["amap"].flatten(2).sum(-1) - out["imp"]).abs().max()), ex)

    e32 = exactness(out)
    print(f"float32: max abs errors z-sum {e32[0]:.3e}, Q-Shapley-sum {e32[1]:.3e}, map-sum {e32[2]:.3e} "
          f"(|Q| up to {float(out['q'].abs().max()):.3g})")
    model.double()
    with torch.no_grad():
        out64 = model(x.double())
    err_z, err_q, err_map, ex = exactness(out64)
    print(f"float64: max |sum_k (-I_k) - (z - (b + r))|       = {err_z:.3e}")
    print(f"float64: max |sum_k Shapley_Q,k - (Q - g(b + r))| = {err_q:.3e}")
    print(f"float64: max |sum_p A_k(p) - I_k|                 = {err_map:.3e}")
    assert err_z < a.tol and err_q < a.tol and err_map < a.tol
    assert bool((ex["shapley_q"] <= 1e-12).all()), "a factor raised Q"
    model.float()
    # one training step through the MOS losses and L_dom (factor 0 marked dominant at level 3 for image 0)
    model.train()
    out = model(x)
    y = torch.tensor([0.3, 0.7])
    q = out["q"]
    l_dom = dominant_factor_loss(out["imp"], torch.tensor([0, -1]), torch.tensor([3, 0]), 0.02, 3)
    loss = (q - y).abs().mean() + plcc_loss(q, y) + rank_loss(q, y) + 2.0 * l_dom
    loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    print(f"train step: loss {float(loss):.4f} (L_dom {float(l_dom):.4f}), finite grads: {g > 0 and g == g}")
    assert torch.isfinite(loss) and g > 0 and g == g
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
