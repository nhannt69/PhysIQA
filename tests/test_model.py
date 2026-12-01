"""Numerical checks of the by-construction guarantees (P1, P2, P2'). Run:
    python tests/test_model.py      (float64, random-init backbone, CPU)
Each check prints its worst-case number; the script exits non-zero on failure.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.model import PhysIQA  # noqa: E402

torch.manual_seed(0)
TOL = 1e-6
fails = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        fails.append(name)


def randomise_heads(model):
    """Move all constrained parameters away from their init so the checks are not trivial."""
    with torch.no_grad():
        for p in list(model.psi.parameters()) + list(model.g.parameters()):
            p.add_(torch.randn_like(p))
        for mod in [model.w_head, model.r_head, model.theta_head]:
            for p in mod.parameters():
                p.add_(0.3 * torch.randn_like(p))
        if model.pooling == "saliency":
            for p in model.m_head.parameters():
                p.add_(0.3 * torch.randn_like(p))


from physiqa.model import V2_FACTORS

for pooling, psi_norm in [("uniform", False), ("saliency", False), ("uniform", True), ("saliency", True)]:
    print(f"\n=== pooling = {pooling}, psi_norm = {psi_norm}, factors = {len(V2_FACTORS)} ===")
    model = PhysIQA(factors=V2_FACTORS, pretrained=False, pooling=pooling, psi_norm=psi_norm).double().eval()
    randomise_heads(model)
    x = torch.rand(3, 3, 128, 160, dtype=torch.float64)
    with torch.no_grad():
        out = model(x)
    K = model.K

    # constraints on head outputs
    check("w >= 0", bool((out["w"] >= 0).all()), f"min w = {out['w'].min().item():.3e}")
    check("theta >= 0", bool((out["theta"] >= 0).all()), f"min theta = {out['theta'].min().item():.3e}")
    msum = out["m"].flatten(1).sum(1)
    check("m >= 0 and sum m = 1", bool((out["m"] >= 0).all()) and float((msum - 1).abs().max()) < 1e-12,
          f"max |sum m - 1| = {(msum - 1).abs().max().item():.2e}")
    check("|r| <= r_max", bool((out["r"].abs() <= model.r_max).all()), f"max |r| = {out['r'].abs().max().item():.3f}")

    # psi: non-decreasing on a dense grid, psi(0) = 0
    t = torch.linspace(0, 6, 4001, dtype=torch.float64).view(1, 1, 1, -1).expand(1, K, 1, -1)
    with torch.no_grad():
        ps = model.psi(t.contiguous())
    dpsi = ps[..., 1:] - ps[..., :-1]
    check("psi_k non-decreasing (grid 0..6, 4001 pts)", bool((dpsi >= -1e-15).all()),
          f"min increment = {dpsi.min().item():.3e}")
    check("psi_k(0) = 0", float(ps[..., 0].abs().max()) < 1e-15, f"max |psi(0)| = {ps[..., 0].abs().max().item():.1e}")
    if psi_norm:
        with torch.no_grad():
            p1 = model.psi(torch.ones(1, K, 1, 1, dtype=torch.float64))
        check("psi_k(1) = 1 (normalised)", float((p1 - 1).abs().max()) < 1e-12, f"max |psi(1) - 1| = {(p1 - 1).abs().max().item():.1e}")

    # g: strictly increasing on a dense grid
    zg = torch.linspace(-20, 20, 20001, dtype=torch.float64)
    with torch.no_grad():
        gz = model.g(zg)
    dg = gz[1:] - gz[:-1]
    check("g strictly increasing (grid -20..20, 20001 pts)", bool((dg > 0).all()), f"min increment = {dg.min().item():.3e}")

    # P1: monotonicity of z and Q in each theta_k(p) (w, m, r fixed)
    worst = -1e9
    with torch.no_grad():
        for k in range(K):
            for _ in range(20):
                th = out["theta"].clone()
                b = torch.randint(0, th.shape[0], (1,)).item()
                i = torch.randint(0, th.shape[2], (1,)).item()
                j = torch.randint(0, th.shape[3], (1,)).item()
                th[b, k, i, j] += torch.rand(1, dtype=th.dtype).item() * 5 * model.scales[k]
                o2 = model.fuse(th, out["w"], out["m"], out["r"])
                worst = max(worst, float((o2["z"] - out["z"]).max()), float((o2["q"] - out["q"]).max()))
    check("P1: raising any theta_k(p) never raises z or Q (140 random bumps)", worst <= 1e-15, f"max increase = {worst:.3e}")

    # P1 also via autograd: dQ/dtheta <= 0 everywhere
    th = out["theta"].clone().requires_grad_(True)
    o2 = model.fuse(th, out["w"], out["m"], out["r"])
    (gq,) = torch.autograd.grad(o2["q"].sum(), th)
    check("P1: dQ/dtheta_k(p) <= 0 (autograd, all entries)", bool((gq <= 1e-18).all()), f"max grad = {gq.max().item():.3e}")

    # P2: exact attribution -- setting theta_k to its clean value changes z by exactly I_k = sum_p m w_k psi_k
    with torch.no_grad():
        err = 0.0
        for k in range(K):
            cf = model.counterfactual(out, clean=[k])
            ik = (out["m"] * out["w"][:, k:k + 1] * model.psi(out["theta"] / model.scales.view(1, -1, 1, 1))[:, k:k + 1]).flatten(1).sum(1)
            err = max(err, float(((cf["z"] - out["z"]) - ik).abs().max()))
        check("P2: z(theta_k:=0) - z(theta) = sum_p m w_k psi_k  (all k)", err < TOL, f"max abs error = {err:.2e}")
        comp = (out["z"] - (model.b + out["r"] - out["imp"].sum(1))).abs().max().item()
        check("P2: completeness z = b + r - sum_k I_k", comp < TOL, f"max abs error = {comp:.2e}")
        mapsum = (out["amap"].flatten(2).sum(-1) - out["imp"]).abs().max().item()
        check("P2: maps A_k(p) sum to I_k", mapsum < TOL, f"max abs error = {mapsum:.2e}")
        cf_all = model.counterfactual(out, clean=list(range(K)))
        e_all = (cf_all["z"] - (model.b + out["r"])).abs().max().item()
        check("P2: all factors clean -> z = b + r", e_all < TOL, f"max abs error = {e_all:.2e}")
        # separability: removing k then j equals removing j then k equals sum of single removals
        sep = 0.0
        for k in range(K):
            for j in range(k + 1, K):
                cfkj = model.counterfactual(out, clean=[k, j])
                sep = max(sep, float(((cfkj["z"] - out["z"]) - out["imp"][:, k] - out["imp"][:, j]).abs().max()))
        check("P2: separability (pairwise removal = sum of single contributions)", sep < TOL, f"max abs error = {sep:.2e}")
        # P2' Shapley efficiency in Q domain
        phi = model.shapley_q(out)
        eff = (phi.sum(1) - (out["q"] - model.g(model.b + out["r"]))).abs().max().item()
        check("P2': sum_k Shapley_k = Q - g(b + r)", eff < TOL, f"max abs error = {eff:.2e}")
        check("P2': every Shapley_k <= 0 (each factor can only lower Q)", bool((phi <= 1e-15).all()), f"max = {phi.max().item():.2e}")

# Shapley values vs brute force over all K! orderings (4-factor model)
import itertools as _it
m4 = PhysIQA(factors=["noise", "blur", "compression", "under"], pretrained=False).double().eval()
randomise_heads(m4)
with torch.no_grad():
    o4 = m4(torch.rand(2, 3, 64, 96, dtype=torch.float64))
    phi = m4.shapley_q(o4)
    bf = torch.zeros_like(phi)
    perms = list(_it.permutations(range(4)))
    for perm in perms:
        present = []
        for k in perm:
            before = m4.g(m4.b + o4["r"] - o4["imp"][:, present].sum(1))
            present.append(k)
            after = m4.g(m4.b + o4["r"] - o4["imp"][:, present].sum(1))
            bf[:, k] += (after - before) / len(perms)
err = (phi - bf).abs().max().item()
check("P2': vectorised Shapley = brute force over 24 orderings", err < TOL, f"max abs error = {err:.2e}")

print()
if fails:
    print("FAILED:", fails)
    sys.exit(1)
print("ALL CHECKS PASSED")
