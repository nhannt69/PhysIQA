"""PhysIQA: blind IQA as a monotone, separable fusion of content-masked physical impairments.

    z(x) = b + r(x) - sum_k I_k(x),   I_k(x) = sum_p m(p) * w_k(p) * psi_k( theta_k(p) / s_k )
    Q(x) = g( z(x) )

Equivalently, Q = g( b + sum_k w_k * phi_k(theta_k) + r ) with phi_k = -psi_k.

Constraints guaranteed by construction (not by penalties):
  theta_k(p) >= 0          softplus head, in physical units (clean value = 0)
  psi_k non-decreasing,    psi_k(t) = a0_k t + sum_j a_kj [sp(beta(t - c_j)) - sp(-beta c_j)] / beta,  a >= 0 (softplus)
  psi_k(0) = 0             (so a clean factor contributes exactly nothing)
  w_k(p) >= 0              softplus content-masking weight
  m(p) >= 0, sum_p m = 1   uniform mean or softmax saliency pooling
  g strictly increasing    g(z) = d + eps z + sum_j softplus(v_j) sigmoid(softplus(u_j) z + c_j),  eps > 0
  |r(x)| <= r_max          tanh-bounded residual

Consequences (checked numerically in tests/test_model.py):
  P1 monotonicity:   dQ/dtheta_k(p) = -g'(z) m(p) w_k(p) psi_k'(.) / s_k <= 0
  P2 exact additive attribution: z(theta) - z(theta with theta_k := 0) = -I_k exactly (w, m, r held fixed),
     completeness z = b + r - sum_k I_k, and maps A_k(p) sum exactly to I_k.
  P2' in the Q domain: exact Shapley values over the K factors sum to Q - g(b + r) (efficiency).
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# name: (unit description, normalisation scale s_k in physical units)
FACTOR_SPECS = {
    "noise": ("Gaussian noise sigma [8-bit grey levels]", 25.0),
    "blur": ("Gaussian PSF sigma [px at 512x384]", 2.0),
    "compression": ("JPEG quality deficit 100-Q", 50.0),
    "under": ("under-exposure [stops, -log2 gain]", 1.0),
    "over": ("over-exposure [stops, log2 gain]", 1.0),
    "contrast": ("contrast change |log2 c| [stops]", 1.0),
    "saturation": ("saturation change |log2 s|", 1.0),
    "haze": ("optical depth tau = -ln t", 1.0),
    "pixelate": ("pixelation log2(block size in px)", 2.0),
    "sharpen": ("over-sharpening unsharp-mask gain", 2.0),
    "color_shift": ("colour channel displacement [px]", 8.0),
}
DEFAULT_FACTORS = ["noise", "blur", "compression", "under", "over", "contrast", "saturation"]
V2_FACTORS = DEFAULT_FACTORS + ["pixelate", "sharpen", "color_shift"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _inv_softplus(y):
    return math.log(math.expm1(y))


# ---------------------------------------------------------------------------------------------
# Monotone building blocks
# ---------------------------------------------------------------------------------------------
class MonotoneImpairment(nn.Module):
    """psi_k: R+ -> R+, non-decreasing, psi_k(0) = 0. One function per factor, vectorised over k.

    psi_k(t) = a0_k * t + sum_j a_kj * [softplus(beta (t - c_j)) - softplus(-beta c_j)] / beta
    Every term is non-decreasing in t and zero at t = 0; a = softplus(.) >= 0.
    """

    def __init__(self, n_factors, n_knots=8, t_max=3.0, beta=4.0, normalize=False):
        super().__init__()
        self.normalize = normalize  # psi_k(1) = 1: fixes the w/psi scale ambiguity (w carries the magnitude)
        self.register_buffer("knots", torch.linspace(0.0, t_max, n_knots))
        self.beta = beta
        self.a0_raw = nn.Parameter(torch.full((n_factors,), _inv_softplus(0.3)))
        self.a_raw = nn.Parameter(torch.full((n_factors, n_knots), _inv_softplus(0.05)))

    def coeffs(self):
        return F.softplus(self.a0_raw), F.softplus(self.a_raw)

    def _raw(self, t):
        a0, a = self.coeffs()
        K = t.shape[1]
        c = self.knots.view(1, 1, 1, 1, -1).to(t.dtype)
        tt = t.unsqueeze(-1)
        terms = (F.softplus(self.beta * (tt - c)) - F.softplus(-self.beta * c)) / self.beta
        return (terms * a.view(1, K, 1, 1, -1)).sum(-1) + a0.view(1, K, 1, 1) * t

    def forward(self, t):
        """t: (B, K, H, W) normalised factor values (>= 0). Returns psi of the same shape."""
        out = self._raw(t)
        if self.normalize:  # divide by psi_raw(1) > 0 (a0 > 0): still non-decreasing, psi(0) = 0, psi(1) = 1
            one = torch.ones(1, t.shape[1], 1, 1, dtype=t.dtype, device=t.device)
            out = out / self._raw(one)
        return out


class MonotoneLink(nn.Module):
    """g: R -> R strictly increasing: g(z) = d + eps z + sum_j softplus(v_j) sigmoid(softplus(u_j) z + c_j)."""

    def __init__(self, n_units=8, eps_floor=1e-3):
        super().__init__()
        self.eps_floor = eps_floor
        self.eps_raw = nn.Parameter(torch.tensor(_inv_softplus(0.1)))
        self.v_raw = nn.Parameter(torch.full((n_units,), _inv_softplus(0.1)))
        self.u_raw = nn.Parameter(torch.full((n_units,), _inv_softplus(4.0)))
        self.c = nn.Parameter(torch.linspace(-2.0, 2.0, n_units))
        self.d = nn.Parameter(torch.tensor(0.0))

    def forward(self, z):
        eps = F.softplus(self.eps_raw) + self.eps_floor
        v = F.softplus(self.v_raw)
        u = F.softplus(self.u_raw)
        s = torch.sigmoid(z.unsqueeze(-1) * u + self.c)
        return self.d + eps * z + (s * v).sum(-1)


# ---------------------------------------------------------------------------------------------
# Backbone (multi-scale features resampled to stride 16)
# ---------------------------------------------------------------------------------------------
class Backbone(nn.Module):
    def __init__(self, name="resnet50", pretrained=True, freeze_stages=1):
        super().__init__()
        self.name = name
        if name == "resnet50":
            import torchvision
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = torchvision.models.resnet50(weights=weights)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
            self.channels = [256, 512, 1024, 2048]
            frozen = [self.stem] + list(self.stages[:freeze_stages])
        elif name == "convnext_tiny":
            import timm
            net = timm.create_model("convnext_tiny", pretrained=pretrained, features_only=True,
                                    out_indices=(0, 1, 2, 3))
            self.timm_net = net
            self.channels = list(net.feature_info.channels())
            frozen = []
            if freeze_stages > 0:
                for n, p in net.named_parameters():
                    if n.startswith("stem") or any(n.startswith(f"stages_{i}") or n.startswith(f"stages.{i}")
                                                   for i in range(freeze_stages)):
                        p.requires_grad_(False)
        else:
            raise ValueError(name)
        for mod in frozen:
            for p in mod.parameters():
                p.requires_grad_(False)
        self.frozen_modules = frozen
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        for mod in self.frozen_modules:  # keep frozen BN statistics fixed
            mod.eval()
        return self

    def forward(self, x):
        x = (x - self.mean) / self.std
        if self.name == "resnet50":
            h = self.stem(x)
            feats = []
            for st in self.stages:
                h = st(h)
                feats.append(h)
            return feats
        return self.timm_net(x)


def _to_grid(f, size):
    if f.shape[-2:] == size:
        return f
    if f.shape[-2] > size[0]:
        return F.adaptive_avg_pool2d(f, size)
    return F.interpolate(f, size=size, mode="bilinear", align_corners=False)


N_PHOTOSTATS = 16


def photo_stats(x, size):
    """Raw-image photometric statistics on the (H, W) grid: 7 windowed + 9 global (broadcast) channels.
    x in [0, 1], gamma domain. Windowed: luma mean, luma std, log linear-light mean, dark / clipped fractions,
    chroma mean, chroma std. Global: same 7 + luma 5th and 95th percentiles."""
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lin = torch.log(y.clamp(1e-4, 1) ** 2.2)
    chroma = x.max(1, keepdim=True)[0] - x.min(1, keepdim=True)[0]
    maps = [y, y * y, lin, (y < 0.02).to(x.dtype), (y > 0.98).to(x.dtype), chroma, chroma * chroma]
    loc = [F.adaptive_avg_pool2d(t, size) for t in maps]
    glb = [t.mean((2, 3), keepdim=True) for t in maps]

    def fix(v):  # E[y^2] -> std, E[c^2] -> std
        v[1] = (v[1] - v[0] ** 2).clamp_min(0).sqrt(); v[6] = (v[6] - v[5] ** 2).clamp_min(0).sqrt()
        return v
    loc, glb = fix(loc), fix(glb)
    ys = F.interpolate(y, size=(64, 64), mode="area").flatten(1)
    q = torch.quantile(ys, torch.tensor([0.05, 0.95], device=x.device, dtype=x.dtype), dim=1).T  # (B, 2)
    glb = glb + [q[:, 0:1, None, None], q[:, 1:2, None, None]]
    H, W = size
    return torch.cat(loc + [g.expand(-1, -1, H, W) for g in glb], 1)


SIGNED_FACTORS = ("under", "over", "contrast", "saturation")


def signed_coords(x, size):
    """Analytic signed photometric coordinates on the (H, W) grid, x in [0, 1] gamma domain:
    u_e = log2 mean(y^2.2) (exposure, stops), u_c = log2 (std(y) + 0.01) (contrast), u_s = log2 (mean chroma + 0.01).
    Equivariant: global gain g in linear light shifts u_e by log2 g; contrast c about the mean shifts u_c by log2 c;
    saturation s shifts u_s by log2 s (exact without clipping; measured slope 0.77-0.91 on KonIQ-10k)."""
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lin = y.clamp(0, 1) ** 2.2
    chroma = x.max(1, keepdim=True)[0] - x.min(1, keepdim=True)[0]
    m_lin = F.adaptive_avg_pool2d(lin, size)
    m_y = F.adaptive_avg_pool2d(y, size); m_y2 = F.adaptive_avg_pool2d(y * y, size)
    sd = (m_y2 - m_y ** 2).clamp_min(0).sqrt()
    m_c = F.adaptive_avg_pool2d(chroma, size)
    return torch.cat([torch.log2(m_lin + 1e-4), torch.log2(sd + 0.01), torch.log2(m_c + 0.01)], 1)


# ---------------------------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------------------------
class PhysIQA(nn.Module):
    def __init__(self, factors=None, backbone="resnet50", pretrained=True, freeze_stages=1, red_ch=96,
                 head_ch=256, n_knots=8, link_units=8, pooling="uniform", r_max=0.5, residual=True,
                 psi_norm=False, blackbox=False, photostats=False,
                 signed_photo=False, hinge_beta=4.0, signed_global=False, signed_tol=False):
        super().__init__()
        self.blackbox = blackbox  # control: z = b + r(global features), factor path unused (same backbone, MLP head)
        self.factors = list(factors or DEFAULT_FACTORS)
        K = len(self.factors)
        self.K = K
        self.register_buffer("scales", torch.tensor([FACTOR_SPECS[f][1] for f in self.factors]))
        self.backbone = Backbone(backbone, pretrained, freeze_stages)
        ch = self.backbone.channels
        self.reduce = nn.ModuleList([nn.Conv2d(c, red_ch, 1) for c in ch])
        # factor-measurement head: all scales (low-level stages carry noise / blur / block statistics)
        self.theta_head = nn.Sequential(
            nn.Conv2d(4 * red_ch, head_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(head_ch, head_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(head_ch, K, 1))
        nn.init.constant_(self.theta_head[-1].bias, -3.0)  # theta starts near 0 (clean)
        # photometric statistics branch: global gain / contrast / colourfulness are (nearly) normalised away by the
        # backbone (ImageNet normalisation, LayerNorm/BN), so they are measured on the raw image (windowed + global)
        self.photostats = photostats
        if photostats:
            self.ps_head = nn.Sequential(nn.Conv2d(N_PHOTOSTATS, 64, 1), nn.GELU(), nn.Conv2d(64, 64, 1), nn.GELU(),
                                         nn.Conv2d(64, K, 1))
            nn.init.zeros_(self.ps_head[-1].weight); nn.init.zeros_(self.ps_head[-1].bias)
        # signed photometric branch: deviation d = u(x) - u0(content). u is analytic (signed_coords); the reference
        # u0 (preferred rendering of this content) comes from semantic features, which are gain/contrast normalised and
        # therefore cannot see the deviation itself. theta_under/over = hinge(-/+ d_e), theta_contrast/sat = |d_c|, |d_s|.
        self.signed_photo = signed_photo
        self.hinge_beta = hinge_beta
        self.signed_global = signed_global  # deviation of the whole rendering (pooled u, pooled content reference)
        if signed_photo:
            assert all(f in self.factors for f in SIGNED_FACTORS), "signed_photo needs under/over/contrast/saturation"
            self.sidx = [self.factors.index(f) for f in SIGNED_FACTORS]
            self.ref_head = nn.Sequential(nn.Conv2d(2 * red_ch, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 3, 1))
            nn.init.zeros_(self.ref_head[-1].weight)
            with torch.no_grad():
                self.ref_head[-1].bias.copy_(torch.tensor([-2.3, -3.5, -2.6]))  # typical u of well-exposed images
            self.last_signed = None
            # tolerance band (JND-like): deviations |d| < tau from the preferred rendering are not impairments
            self.signed_tol = signed_tol
            if signed_tol:
                self.sig_tol = nn.Parameter(torch.full((3,), 0.5))
        # content-masking head: semantic stages only (masking is a property of content)
        self.w_head = nn.Sequential(nn.Conv2d(2 * red_ch, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, K, 1))
        nn.init.zeros_(self.w_head[-1].weight)
        nn.init.constant_(self.w_head[-1].bias, _inv_softplus(1.0))  # w starts at 1
        self.pooling = pooling
        if pooling == "saliency":
            self.m_head = nn.Sequential(nn.Conv2d(2 * red_ch, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))
            nn.init.zeros_(self.m_head[-1].weight)
            nn.init.zeros_(self.m_head[-1].bias)
        self.use_residual = residual
        self.r_max = r_max
        self.r_head = nn.Sequential(nn.Linear(ch[-1], 256), nn.GELU(), nn.Linear(256, 1))
        nn.init.zeros_(self.r_head[-1].weight)
        nn.init.zeros_(self.r_head[-1].bias)
        self.psi = MonotoneImpairment(K, n_knots=n_knots, normalize=psi_norm)
        self.g = MonotoneLink(link_units)
        self.b = nn.Parameter(torch.tensor(0.5))

    # -- heads -----------------------------------------------------------------------------------
    def encode(self, x):
        """Image -> (theta, w, m, r). Backbone may run under autocast; heads run in the input float dtype."""
        feats = self.backbone(x)
        H, W = feats[2].shape[-2:]  # stride-16 grid
        dt = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            fr = [_to_grid(red(f.to(dt)), (H, W)) for red, f in zip(self.reduce, feats)]
            logit = self.theta_head(torch.cat(fr, 1))
            if self.photostats:
                logit = logit + self.ps_head(photo_stats(x.to(dt), (H, W)))
            theta = F.softplus(logit) * self.scales.view(1, -1, 1, 1).to(dt)
            content = torch.cat(fr[2:], 1)
            if self.signed_photo:
                if self.signed_global:
                    u = signed_coords(x.to(dt), (1, 1)).expand(-1, -1, H, W)
                    u0 = self.ref_head(content).mean((2, 3), keepdim=True).expand(-1, -1, H, W)
                else:
                    u = signed_coords(x.to(dt), (H, W)); u0 = self.ref_head(content)
                d = u - u0
                bt, dl = self.hinge_beta, 0.1
                if getattr(self, "signed_tol", False):
                    tau = self.sig_tol.abs().view(1, 3, 1, 1).to(dt); ad = (d * d + dl * dl).sqrt() - dl
                    sv = torch.cat([F.softplus(bt * (-d[:, 0:1] - tau[:, 0:1])) / bt, F.softplus(bt * (d[:, 0:1] - tau[:, 0:1])) / bt,
                                    F.softplus(bt * (ad[:, 1:2] - tau[:, 1:2])) / bt, F.softplus(bt * (ad[:, 2:3] - tau[:, 2:3])) / bt], 1)
                else:
                    sv = torch.cat([F.softplus(-bt * d[:, 0:1]) / bt, F.softplus(bt * d[:, 0:1]) / bt,
                                    (d[:, 1:2] ** 2 + dl * dl).sqrt() - dl, (d[:, 2:3] ** 2 + dl * dl).sqrt() - dl], 1)
                theta = theta.clone()
                theta[:, self.sidx] = sv * self.scales[self.sidx].view(1, -1, 1, 1).to(dt)
                self.last_signed = (u, u0)
            w = F.softplus(self.w_head(content))
            B = x.shape[0]
            if self.pooling == "saliency":
                m = torch.softmax(self.m_head(content).flatten(1), 1).view(B, 1, H, W)
            else:
                m = torch.full((B, 1, H, W), 1.0 / (H * W), device=x.device, dtype=dt)
            if self.use_residual:
                r = self.r_max * torch.tanh(self.r_head(feats[-1].to(dt).mean((2, 3)))).squeeze(1)
            else:
                r = torch.zeros(B, device=x.device, dtype=dt)
        return theta, w, m, r

    def fuse(self, theta, w, m, r):
        """Deterministic fusion from (theta, w, m, r). Used for forward passes and counterfactuals."""
        t = theta / self.scales.view(1, -1, 1, 1).to(theta.dtype)
        amap = m * w * self.psi(t)                   # (B, K, H, W) attribution maps, >= 0
        imp = amap.flatten(2).sum(-1)                # (B, K) impairment per factor I_k
        z = self.b + r if self.blackbox else self.b + r - imp.sum(1)  # pre-link score
        q = self.g(z)
        return dict(theta=theta, w=w, m=m, r=r, amap=amap, imp=imp, z=z, q=q)

    def forward(self, x):
        return self.fuse(*self.encode(x))

    # -- explanations ----------------------------------------------------------------------------
    def counterfactual(self, out, clean=()):
        """Recompute the output with the listed factor indices set to their clean value (theta = 0)."""
        theta = out["theta"].clone()
        for k in clean:
            theta[:, k] = 0.0
        return self.fuse(theta, out["w"], out["m"], out["r"])

    @torch.no_grad()
    def shapley_q(self, out):
        """Exact Shapley values of each factor for Q (players = factors, removal = theta_k := 0).
        Because z is additive, only the K scalars I_k enter: 2^K evaluations of g per image.
        Returns (B, K); rows sum to Q - g(b + r) (efficiency)."""
        imp = out["imp"]
        B, K = imp.shape
        z0 = self.b + out["r"]
        subsets = torch.tensor(list(itertools.product([0, 1], repeat=K)), dtype=imp.dtype, device=imp.device)
        G = self.g(z0.unsqueeze(1) - imp @ subsets.T)          # (B, 2^K): Q when factors in S are present
        size = subsets.sum(1).long()
        fact = torch.tensor([math.factorial(i) for i in range(K + 1)], dtype=imp.dtype, device=imp.device)
        phi = torch.zeros(B, K, dtype=imp.dtype, device=imp.device)
        ids = torch.arange(2 ** K, device=imp.device)
        for k in range(K):
            bit = 2 ** (K - 1 - k)                                 # product() order: first factor = most significant bit
            without = ids[subsets[:, k] == 0]
            wgt = fact[size[without]] * fact[K - size[without] - 1] / fact[K]
            phi[:, k] = ((G[:, without + bit] - G[:, without]) * wgt).sum(1)
        return phi

    def param_groups(self, lr_backbone, lr_heads, weight_decay=1e-4):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        bb_ids = {id(p) for p in self.backbone.parameters()}
        heads = [p for p in self.parameters() if id(p) not in bb_ids and p.requires_grad]
        return [dict(params=bb, lr=lr_backbone, weight_decay=weight_decay),
                dict(params=heads, lr=lr_heads, weight_decay=weight_decay)]


def build_model(cfg):
    m = cfg.get("model", {})
    return PhysIQA(factors=m.get("factors", DEFAULT_FACTORS), backbone=m.get("backbone", "resnet50"),
                   pretrained=m.get("pretrained", True), freeze_stages=m.get("freeze_stages", 1),
                   red_ch=m.get("red_ch", 96), head_ch=m.get("head_ch", 256), n_knots=m.get("n_knots", 8),
                   link_units=m.get("link_units", 8), pooling=m.get("pooling", "uniform"),
                   r_max=m.get("r_max", 0.5), residual=m.get("residual", True), psi_norm=m.get("psi_norm", False),
                   blackbox=m.get("blackbox", False), photostats=m.get("photostats", False),
                   signed_photo=m.get("signed_photo", False), hinge_beta=m.get("hinge_beta", 4.0),
                   signed_global=m.get("signed_global", False), signed_tol=m.get("signed_tol", False))
