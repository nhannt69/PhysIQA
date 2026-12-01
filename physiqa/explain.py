"""Per-image explanations of a PhysIQA prediction.

Because the pre-link score is additive, z = b + r - sum_k I_k, the Shapley value of factor k for the game
v(S) = b + r - sum_{k in S} I_k is exactly -I_k (z domain), and the contributions sum to z - (b + r).
In the quality domain Q = g(z) the exact Shapley values are computed by PhysIQA.shapley_q with 2^K evaluations
of the scalar link g; they sum to Q - g(b + r).
"""
import torch

from physiqa.model import FACTOR_SPECS


@torch.no_grad()
def explain(model, out):
    """out = model(x). Returns a dict of per-image tensors (batch first):
    q, z                  predicted quality and pre-link score
    baseline_z            b + r (all factors at their clean value)
    contrib_z             (B, K) z-domain Shapley values = -I_k; rows sum to z - baseline_z
    baseline_q            g(b + r)
    shapley_q             (B, K) exact Q-domain Shapley values; rows sum to q - baseline_q
    theta_bar             (B, K) image-mean factor values in physical units
    """
    baseline_z = model.b + out["r"]
    return dict(q=out["q"], z=out["z"], baseline_z=baseline_z, contrib_z=-out["imp"],
                baseline_q=model.g(baseline_z), shapley_q=model.shapley_q(out),
                theta_bar=out["theta"].mean((2, 3)))


def format_explanation(model, ex, i=0):
    """Human-readable table for image i of a batch."""
    lines = [f"Q = {float(ex['q'][i]):.4f}   (all factors clean: {float(ex['baseline_q'][i]):.4f})",
             f"{'factor':<12}{'value':>10}  {'unit':<40}{'I_k':>9}{'Shapley(Q)':>12}"]
    order = torch.argsort(ex["shapley_q"][i])  # most harmful first
    for k in order.tolist():
        f = model.factors[k]
        lines.append(f"{f:<12}{float(ex['theta_bar'][i, k]):>10.3f}  {FACTOR_SPECS[f][0]:<40}"
                     f"{float(-ex['contrib_z'][i, k]):>9.4f}{float(ex['shapley_q'][i, k]):>12.4f}")
    lines.append(f"residual r = {float(ex['baseline_z'][i] - model.b):+.4f}")
    return "\n".join(lines)
