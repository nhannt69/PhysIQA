"""Training losses of PhysIQA.

MOS losses (L1, 1 - PLCC, pairwise rank hinge), KADID-10k factor losses (ordinal rank, absolute, absent),
the synthetic dense factor loss, the paired loss on authentic bases and the dominant-factor hinge
L_dom = mean_{j != k*} relu(m - (I_k* - I_j)) (v14b, m = 0.02).
"""
import torch
import torch.nn.functional as F

def plcc_loss(q, y):
    q = q - q.mean()
    y = y - y.mean()
    return 1 - (q * y).sum() / (q.norm() * y.norm() + 1e-8)


def rank_loss(q, y):
    """Pairwise hinge: predicted difference must match the sign and at least the size of the MOS difference."""
    dq = q[:, None] - q[None, :]
    dy = y[:, None] - y[None, :]
    mask = dy > 0
    if mask.sum() == 0:
        return q.sum() * 0
    return F.relu(dy - dq)[mask].mean()


def kadid_factor_losses(theta_bar, scales, fidx, typ, level, unit, margin_per_level):
    """theta_bar: (B,K) image-mean factor values. Within a KADID type the physical parameter is fixed per level,
    so theta of the mapped factor must increase with level across images (any content): rank hinge.
    Where the KADID parameter is known in model units (unit >= 0): absolute smooth-L1.
    Factors not belonging to the type are pushed towards 0 (types without a factor get no factor loss)."""
    t = theta_bar / scales
    B, K = t.shape
    has = fidx >= 0
    rank_terms, absent_terms, abs_terms = [], [], []
    for i in range(B):
        if not has[i]:
            continue
        k = int(fidx[i])
        same = (typ == typ[i]) & (level < level[i])
        if same.any():
            gap = (level[i] - level[same]).float() * margin_per_level
            rank_terms.append(F.relu(gap - (t[i, k] - t[same, k])))
        if unit[i] >= 0:
            abs_terms.append(F.smooth_l1_loss(t[i, k], unit[i] / scales[k], beta=0.1).view(1))
        other = torch.ones(K, dtype=torch.bool, device=t.device)
        other[k] = False
        absent_terms.append(t[i, other])
    zero = t.sum() * 0
    rank = torch.cat(rank_terms).mean() if rank_terms else zero
    absent = torch.cat(absent_terms).mean() if absent_terms else zero
    absl = torch.cat(abs_terms).mean() if abs_terms else zero
    return rank, absent, absl


QUADRATURE = ("noise", "blur")  # Gaussian noise sigma and Gaussian PSF sigma compose as sqrt(a^2 + b^2)


def dominant_factor_loss(imp, fidx, level, margin, min_level):
    """Hinge ranking on the exact contributions: for images degraded by one known factor k* at a clear level,
    mean_j relu(margin - (I_k* - I_j)) over j != k*. Images without a mapped factor or below min_level are ignored.
    This is the supervision that the MOS losses lack: MOS fixes the sum of the I_k, not how it splits across factors."""
    sel = (fidx >= 0) & (level >= min_level)
    if not bool(sel.any()):
        return imp.sum() * 0.0
    I, f = imp[sel], fidx[sel].long()
    tgt = I.gather(1, f[:, None])
    off = torch.ones_like(I); off[torch.arange(I.shape[0], device=I.device), f] = 0.0
    return (F.relu(margin - (tgt - I)) * off).sum(1).div(off.sum(1)).mean()


def paired_factor_loss(theta_deg, theta_base, units, mask, scales, factors=None, skip=()):
    """Authentic bases with unknown native degradation: only the change is supervised.
    Additive factors: d theta_k = v_k * box-mask; quadrature factors (noise, blur sigma):
    theta_k(deg) = sqrt(theta_k(base)^2 + v_k^2) inside the box (base value detached); 0 change for factors not rendered."""
    H, W = theta_deg.shape[-2:]
    m = F.interpolate(mask.float(), size=(H, W), mode="area")
    s = scales.view(1, -1, 1, 1)
    v = units.view(units.shape[0], -1, 1, 1)
    target = v * m
    if factors is not None:
        tb = theta_base.detach()
        for k, f in enumerate(factors):
            if f in QUADRATURE:
                target[:, k] = (torch.sqrt(tb[:, k] ** 2 + v[:, k] ** 2) - tb[:, k]) * m[:, 0]
    keep = [k for k, f in enumerate(factors or []) if f not in skip] if skip else slice(None)
    return F.smooth_l1_loss(((theta_deg - theta_base) / s)[:, keep], (target / s)[:, keep], beta=0.1)


def synth_factor_loss(theta_deg, theta_clean, units, mask, scales):
    """Dense targets: theta_k(p) = units_k * box-mask(p) on the degraded image, 0 on the clean image."""
    H, W = theta_deg.shape[-2:]
    m = F.adaptive_avg_pool2d(mask, (H, W))                     # (B,1,H,W) area fraction per cell
    target = units.view(*units.shape, 1, 1) * m                  # (B,K,H,W)
    s = scales.view(1, -1, 1, 1)
    return (F.smooth_l1_loss(theta_deg / s, target / s, beta=0.1)
            + F.smooth_l1_loss(theta_clean / s, torch.zeros_like(theta_clean), beta=0.1))
