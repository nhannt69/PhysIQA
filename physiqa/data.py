"""Datasets: KADID-10k (MOS + factor labels), KonIQ-10k (MOS), and a synthetic factor set with
exact physical-unit targets rendered on clean reference images.

Images are returned as float tensors in [0, 1] (ImageNet normalisation happens inside the model, so the
synthetic renderer can work in display units).

Paths: defaults live under PHYSIQA_DATA_ROOT (see physiqa/paths.py); each one can be overridden by the environment
variables below. Splits: train / val / test. KADID: reference-disjoint 80/20 (splits/), then N_VAL_REFS train references are
held out as val. KonIQ: pyiqa 80/20 (its 'val' fold is our test), KONIQ_VAL_FRAC of the train fold is val.
"""
import io
import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from physiqa.paths import DATA_ROOT, REPO_ROOT

_HERE = os.path.dirname(os.path.abspath(__file__))


def _first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[-1]


KADID_ROOT = os.environ.get("PHYSIQA_KADID_ROOT", os.path.join(DATA_ROOT, "kadid10k"))
KONIQ_ROOT = os.environ.get("PHYSIQA_KONIQ_ROOT", os.path.join(DATA_ROOT, "koniq10k"))
KONIQ_IMG_DIR = os.environ.get("PHYSIQA_KONIQ_IMG_DIR", os.path.join(KONIQ_ROOT, "koniq10k", "512x384"))
KONIQ_SCORES = os.environ.get("PHYSIQA_KONIQ_SCORES",
                              os.path.join(KONIQ_ROOT, "koniq10k", "koniq10k_scores_and_distributions.csv"))
SPLIT_DIR = os.environ.get("PHYSIQA_SPLIT_DIR", _first_existing(os.path.join(REPO_ROOT, "splits"),
                                                                os.path.join(_HERE, "splits")))
KONIQ_SPLITS = os.environ.get("PHYSIQA_KONIQ_SPLITS", os.path.join(SPLIT_DIR, "koniq_splits.csv"))
N_VAL_REFS = 5          # KADID: train references held out for model selection
KONIQ_VAL_FRAC = 0.06   # KonIQ: fraction of the train fold held out for model selection

# KADID distortion type -> physical factor whose value is ordered by the KADID level (within type).
# A type is used only if its factor is in the model's factor list. Types never listed (colour diffusion,
# colour quantisation, denoise, mean shift, jitter, non-eccentricity patch, quantisation, colour block)
# have no physical factor and must be explained by the bounded residual.
KADID_TYPE2FACTOR = {
    1: "blur", 2: "blur", 3: "blur",            # Gaussian, lens, motion blur
    7: "saturation", 8: "saturation",           # colour saturation 1 / 2
    9: "compression", 10: "compression",        # JPEG2000, JPEG
    11: "noise", 12: "noise", 13: "noise", 14: "noise",  # white, YCbCr, impulse, multiplicative
    16: "over", 17: "under",                    # brighten, darken
    25: "contrast",                             # contrast change
    5: "color_shift", 21: "pixelate", 24: "sharpen",     # v2 factors
}
# Absolute KADID targets in model units: type -> 5 level values, from the KADID generation code where the
# parameter maps onto a model unit. Empty in the released models: every type gets ordinal supervision only.
KADID_LEVEL_UNITS = {}
KADID_TYPE_NAMES = {
    1: "gauss_blur", 2: "lens_blur", 3: "motion_blur", 4: "color_diffusion", 5: "color_shift",
    6: "color_quant", 7: "color_sat1", 8: "color_sat2", 9: "jpeg2000", 10: "jpeg", 11: "white_noise",
    12: "white_noise_cc", 13: "impulse_noise", 14: "mult_noise", 15: "denoise", 16: "brighten",
    17: "darken", 18: "mean_shift", 19: "jitter", 20: "noneccentric_patch", 21: "pixelate",
    22: "quantization", 23: "color_block", 24: "high_sharpen", 25: "contrast_change"}


def load_rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(tuple(size), Image.BICUBIC)
    return im


def to_tensor(im):
    a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def _maybe_flip(t, flip):
    return torch.flip(t, dims=[-1]) if flip else t


# ---------------------------------------------------------------------------------------------
# KADID-10k
# ---------------------------------------------------------------------------------------------
def kadid_table(root=None, seed=0, split_dir=None):
    """dmos.csv + type/level + split column (train / val / test), reference-disjoint for the given seed."""
    root = root or KADID_ROOT
    split_dir = split_dir or SPLIT_DIR
    df = pd.read_csv(os.path.join(root, "dmos.csv"))
    df["type"] = df.dist_img.str.slice(4, 6).astype(int)
    df["level"] = df.dist_img.str.slice(7, 9).astype(int)
    sp_csv = os.path.join(split_dir, f"kadid_ref8020_seed{seed}.csv")
    if os.path.exists(sp_csv):
        sp = pd.read_csv(sp_csv)[["dist_img", "split"]]
        df = df.merge(sp, on="dist_img", how="left")
    else:  # fallback: 80/20 by reference with the same rule as scripts/make_kadid_splits.py
        refs = sorted(df.ref_img.unique())
        perm = np.random.default_rng(seed).permutation(refs)
        n_tr = int(round(0.8 * len(refs)))
        train_refs = set(perm[:n_tr])
        df["split"] = np.where(df.ref_img.isin(train_refs), "train", "test")
    assert df.split.notna().all()
    tr_refs = sorted(df[df.split == "train"].ref_img.unique())
    val_refs = set(np.random.default_rng(1000 + seed).choice(tr_refs, size=N_VAL_REFS, replace=False).tolist())
    df.loc[df.ref_img.isin(val_refs), "split"] = "val"
    return df


class KADID(Dataset):
    def __init__(self, split="train", seed=0, root=None, flip=False, allow_missing=False,
                 max_items=None, factors=None, subset_seed=0):
        root = root or KADID_ROOT
        df = kadid_table(root, seed)
        df = df[df.split == split].reset_index(drop=True)
        self.root = root
        if allow_missing:
            have = set(os.listdir(os.path.join(root, "images")))
            df = df[df.dist_img.isin(have)].reset_index(drop=True)
        if max_items is not None and len(df) > max_items:
            df = df.sample(n=max_items, random_state=subset_seed).reset_index(drop=True)
        self.df = df
        self.flip = flip
        self.factors = list(factors) if factors else None
        self.split = split

    def __len__(self):
        return len(self.df)

    def factor_index(self, t):
        f = KADID_TYPE2FACTOR.get(int(t))
        if f is None or self.factors is None or f not in self.factors:
            return -1
        return self.factors.index(f)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        flip = self.flip and random.random() < 0.5
        x = _maybe_flip(to_tensor(load_rgb(os.path.join(self.root, "images", row.dist_img))), flip)
        lv = KADID_LEVEL_UNITS.get(int(row.type))
        unit = float(lv[int(row.level) - 1]) if (lv is not None and self.factor_index(row.type) >= 0) else -1.0
        return dict(img=x, mos=torch.tensor(float(row.dmos)), y=torch.tensor((float(row.dmos) - 1.0) / 4.0),
                    type=torch.tensor(int(row.type)), level=torch.tensor(int(row.level)),
                    fidx=torch.tensor(self.factor_index(row.type)), unit=torch.tensor(unit),
                    name=row.dist_img, ref=row.ref_img)

    def ref_path(self, ref):
        return os.path.join(self.root, "images", ref)

    def refs(self):
        return sorted(self.df.ref_img.unique())


def kadid_ref_paths(split="train", seed=0, root=None, require_exists=True):
    """Clean references of one split ('train' excludes the val references) or 'all'."""
    root = root or KADID_ROOT
    df = kadid_table(root, seed)
    refs = sorted(df[df.split == split].ref_img.unique()) if split != "all" else sorted(df.ref_img.unique())
    paths = [os.path.join(root, "images", r) for r in refs]
    if require_exists:
        paths = [p for p in paths if os.path.exists(p)]
    return paths


def koniq_hq_paths(n=1500, img_dir=None, require_exists=True):
    """Top-n KonIQ images by MOS: external clean content for the synthetic factor set (no overlap with KADID)."""
    sc = pd.read_csv(KONIQ_SCORES).sort_values("MOS", ascending=False).head(n)
    d = img_dir or KONIQ_IMG_DIR
    paths = [os.path.join(d, f) for f in sc.image_name]
    return [p for p in paths if os.path.exists(p)] if require_exists else paths


# ---------------------------------------------------------------------------------------------
# KonIQ-10k
# ---------------------------------------------------------------------------------------------
def koniq_table(scores=None, split_csv=None):
    sc = pd.read_csv(scores or KONIQ_SCORES)
    sc = sc.rename(columns={"image_name": "img_name"})[["img_name", "MOS", "SD"]]
    sp = pd.read_csv(split_csv or KONIQ_SPLITS)
    df = sp.merge(sc, on="img_name", how="left")
    assert df.MOS.notna().all(), "KonIQ MOS missing for some images"
    return df


class KonIQ(Dataset):
    """KonIQ-10k resized to 512x384. split_col: 'seed01'..'seed10' (pyiqa 'val' fold = our test) or 'official_split'.
    split: 'train' | 'val' (KONIQ_VAL_FRAC of the train fold, fixed per split_col) | 'test'."""

    def __init__(self, split="train", split_col="seed01", img_dir=None, flip=False,
                 allow_missing=False, max_items=None, subset_seed=0):
        df = koniq_table()
        test_name = "val" if split_col.startswith("seed") else "test"
        if split == "test":
            df = df[df[split_col] == test_name].reset_index(drop=True)
        else:
            df = df[df[split_col] == "train"].reset_index(drop=True)
            rng = np.random.default_rng(2000 + sum(map(ord, split_col)))
            is_val = np.zeros(len(df), bool)
            is_val[rng.choice(len(df), size=int(round(KONIQ_VAL_FRAC * len(df))), replace=False)] = True
            df = df[is_val if split == "val" else ~is_val].reset_index(drop=True)
        self.dir = img_dir or KONIQ_IMG_DIR
        if allow_missing:
            have = set(os.listdir(self.dir))
            df = df[df.img_name.isin(have)].reset_index(drop=True)
        if max_items is not None and len(df) > max_items:
            df = df.sample(n=max_items, random_state=subset_seed).reset_index(drop=True)
        self.df = df
        self.flip = flip

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        flip = self.flip and random.random() < 0.5
        x = _maybe_flip(to_tensor(load_rgb(os.path.join(self.dir, row.img_name), size=(512, 384))), flip)
        return dict(img=x, mos=torch.tensor(float(row.MOS)), y=torch.tensor((float(row.MOS) - 1.0) / 4.0),
                    type=torch.tensor(0), level=torch.tensor(0), fidx=torch.tensor(-1), unit=torch.tensor(-1.0),
                    name=row.img_name, ref="")


# ---------------------------------------------------------------------------------------------
# Synthetic factor renderer (exact physical-unit targets)
# ---------------------------------------------------------------------------------------------
def _luma(a):
    return 0.299 * a[..., 0:1] + 0.587 * a[..., 1:2] + 0.114 * a[..., 2:3]


def _u8(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def render(a, factor, value, rng):
    """a: HxWx3 float32 in [0,1]. Returns degraded image (same shape) for one factor with physical value.
    Units match model.FACTOR_SPECS (clean value 0 for every factor)."""
    if factor == "noise":            # value = sigma in 8-bit grey levels
        return np.clip(a + rng.normal(0, value / 255.0, a.shape).astype(np.float32), 0, 1)
    if factor == "blur":             # value = Gaussian PSF sigma in px
        if value <= 1e-3:
            return a
        return np.asarray(_u8(a).filter(ImageFilter.GaussianBlur(radius=value)), dtype=np.float32) / 255.0
    if factor == "compression":      # value = 100 - Q
        q = max(1, min(100, int(round(100 - value))))
        buf = io.BytesIO()
        _u8(a).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    if factor in ("under", "over"):  # value = |log2 gain| in stops, applied in linear light (gamma 2.2)
        gain = 2.0 ** (-value if factor == "under" else value)
        return np.clip(np.clip(a ** 2.2 * gain, 0, 1) ** (1 / 2.2), 0, 1)
    if factor == "contrast":         # value = |log2 c|; direction drawn at random
        c = 2.0 ** (value if rng.random() < 0.3 else -value)
        mu = _luma(a).mean()
        return np.clip(mu + c * (a - mu), 0, 1)
    if factor == "saturation":       # value = |log2 s|; s < 1 desaturates, s > 1 oversaturates
        s = 2.0 ** (value if rng.random() < 0.4 else -value)
        y = _luma(a)
        return np.clip(y + s * (a - y), 0, 1)
    if factor == "haze":             # value = optical depth tau, t = exp(-tau), airlight A ~ U(0.7, 1)
        t = np.exp(-value)
        A = rng.uniform(0.7, 1.0)
        return np.clip(a * t + A * (1 - t), 0, 1)
    if factor == "pixelate":         # value = log2(block size); nearest down / up sampling
        bsz = max(1, int(round(2.0 ** value)))
        if bsz == 1:
            return a
        H, W = a.shape[:2]
        im = _u8(a).resize((max(1, W // bsz), max(1, H // bsz)), Image.NEAREST).resize((W, H), Image.NEAREST)
        return np.asarray(im, dtype=np.float32) / 255.0
    if factor == "sharpen":          # value = unsharp-mask gain g: y = x + g (x - G_1.5 * x)
        if value <= 1e-3:
            return a
        lo = np.asarray(_u8(a).filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0
        return np.clip(a + value * (a - lo), 0, 1)
    if factor == "color_shift":      # value = displacement of the green channel in px (random direction)
        d = int(round(value))
        if d == 0:
            return a
        ang = rng.uniform(0, 2 * np.pi)
        dy, dx = int(round(d * np.sin(ang))), int(round(d * np.cos(ang)))
        H, W = a.shape[:2]
        yy = np.clip(np.arange(H) - dy, 0, H - 1)
        xx = np.clip(np.arange(W) - dx, 0, W - 1)
        out = a.copy()
        out[..., 1] = a[yy][:, xx, 1]
        return out
    raise ValueError(factor)


def quantise_unit(factor, value):
    """Renderers with integer parameters: return the unit value actually applied."""
    if factor == "compression":
        return float(round(value))
    if factor == "pixelate":
        return float(np.log2(max(1, int(round(2.0 ** value)))))
    if factor == "color_shift":
        return float(int(round(value)))
    return float(value)


# value ranges in physical units (sampled uniformly, with a 15% chance of a mild value near the low end)
FACTOR_RANGES = {"noise": (0.0, 50.0), "blur": (0.0, 5.0), "compression": (5.0, 95.0), "under": (0.0, 2.5),
                 "over": (0.0, 2.0), "contrast": (0.0, 2.0), "saturation": (0.0, 3.0), "haze": (0.0, 1.5),
                 "pixelate": (0.0, 4.0), "sharpen": (0.0, 4.0), "color_shift": (0.0, 16.0)}


class SyntheticFactors(Dataset):
    """Pairs (clean, degraded) from clean references with one (or two) factors at known physical values.
    With prob box_prob the degradation is confined to a random 16-aligned box (dense targets for the factor head)."""

    def __init__(self, clean_paths, factors, n_items=4000, box_prob=0.5, two_factor_prob=0.2, flip=True,
                 size=(512, 384), seed=0, cache=True):
        assert len(clean_paths) > 0, "no clean reference images available"
        self.paths = list(clean_paths)
        self.factors = list(factors)
        self.n = n_items
        self.box_prob = box_prob
        self.two = two_factor_prob
        self.flip = flip
        self.size = size
        self.seed = seed
        self.cache = {} if cache else None

    def __len__(self):
        return self.n

    def _clean(self, p):
        if self.cache is not None and p in self.cache:
            return self.cache[p]
        a = np.asarray(load_rgb(p, size=self.size), dtype=np.float32) / 255.0
        if self.cache is not None:
            self.cache[p] = a
        return a

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1_000_003 + i * 7919 + random.randrange(1 << 30)) % (1 << 63))
        a = self._clean(self.paths[rng.integers(len(self.paths))])
        if self.flip and rng.random() < 0.5:
            a = a[:, ::-1].copy()
        K = len(self.factors)
        units = np.zeros(K, np.float32)
        nf = 2 if (rng.random() < self.two and K > 1) else 1
        ks = rng.choice(K, size=nf, replace=False)
        d = a
        for k in ks:
            lo, hi = FACTOR_RANGES[self.factors[k]]
            v = rng.uniform(lo, hi) if rng.random() > 0.15 else rng.uniform(lo, lo + 0.1 * (hi - lo))
            v = quantise_unit(self.factors[k], v)
            d = render(d, self.factors[k], v, rng)
            units[k] = v
        H, W = a.shape[:2]
        mask = np.ones((H, W), np.float32)
        if rng.random() < self.box_prob:
            bh, bw = int(H * rng.uniform(0.35, 0.8)), int(W * rng.uniform(0.35, 0.8))
            y0, x0 = rng.integers(0, H - bh + 1), rng.integers(0, W - bw + 1)
            y0, x0 = (y0 // 16) * 16, (x0 // 16) * 16       # align to the model's 16-px grid
            bh, bw = max(16, (bh // 16) * 16), max(16, (bw // 16) * 16)
            mask[:] = 0
            mask[y0:y0 + bh, x0:x0 + bw] = 1
            d = a * (1 - mask[..., None]) + d * mask[..., None]
        t = lambda z: torch.from_numpy(np.ascontiguousarray(z)).permute(2, 0, 1).contiguous().float()
        return dict(clean=t(a), deg=t(d.astype(np.float32)), units=torch.from_numpy(units),
                    mask=torch.from_numpy(mask)[None])


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if isinstance(v[0], torch.Tensor) else v
    return out
