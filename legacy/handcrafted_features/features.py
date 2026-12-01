"""No-reference image statistics and physical-factor estimators (CPU, numpy/scipy/pywt/cv2).

Content statistics (computed on any image; used on reference images for G1):
  mean_lum       mean of BT.601 luma Y in [0,1]
  rms_contrast   std of Y in [0,1]
  si             spatial information, ITU-T P.910: std of Sobel gradient magnitude of Y (0-255 scale)
  colourfulness  Hasler & Suesstrunk (2003) M on RGB 0-255
Factor estimators (G2):
  noise_mad      Donoho MAD: median(|HH1|)/0.6745 of db1 wavelet on Y (0-255)        -> noise sigma (gray levels)
  noise_pca      Chen, Zhu, Heng (ICCV 2015) patch-PCA noise level on Y (0-255)       -> noise sigma (gray levels)
  blur_crete     Crete-Roffet et al. (SPIE 2007) re-blur metric in [0,1], higher = blurrier
  blur_lapvar    -log variance of Laplacian of Y (higher = blurrier)
  blur_hf_ratio  -log fraction of spectral energy above 0.25 cycles/pixel (higher = blurrier)
  jpeg_wang_B    Wang, Sheikh, Bovik (ICIP 2002) blockiness term B (mean |diff| across 8x8 boundaries)
  jpeg_wang_S    full Wang-Sheikh-Bovik NR JPEG score (higher = better quality), published constants
  jpeg_bratio    log ratio of mean |diff| at 8-px boundaries to mean |diff| inside blocks (higher = blockier)
"""
import numpy as np, cv2, pywt
from scipy.ndimage import uniform_filter1d

def load(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(path)
    return bgr[:, :, ::-1].astype(np.float64)

def luma(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

def content_stats(rgb):
    Y = luma(rgb)
    gx = cv2.Sobel(Y, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(Y, cv2.CV_64F, 0, 1, ksize=3)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = R - G; yb = 0.5 * (R + G) - B
    M = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return {"mean_lum": Y.mean() / 255, "rms_contrast": Y.std() / 255,
            "si": np.sqrt(gx ** 2 + gy ** 2)[1:-1, 1:-1].std(), "colourfulness": M}

def noise_mad(Y):
    _, (_, _, HH) = pywt.dwt2(Y, "db1")
    return np.median(np.abs(HH)) / 0.6745

def noise_pca(Y, p=8, stride=2):
    """Chen et al. ICCV 2015: smallest eigenvalues of the patch covariance; pick the largest prefix whose mean equals its median."""
    win = np.lib.stride_tricks.sliding_window_view(Y, (p, p))[::stride, ::stride]
    X = win.reshape(-1, p * p)
    X = X - X.mean(0)
    C = X.T @ X / len(X)
    ev = np.sort(np.clip(np.linalg.eigvalsh(C), 0, None))
    for i in range(len(ev), 0, -1):
        e = ev[:i]; tau = e.mean()
        if np.sum(e > tau) == np.sum(e < tau):
            return np.sqrt(tau)
    return np.sqrt(ev[0])

def blur_crete(Y):
    """Crete-Roffet 2007: compare neighbour differences before/after a 9-tap average re-blur."""
    F = Y / 255.0
    out = []
    for ax in (0, 1):
        Bl = uniform_filter1d(F, 9, axis=ax)
        dF = np.abs(np.diff(F, axis=ax)); dB = np.abs(np.diff(Bl, axis=ax))
        V = np.maximum(0, dF - dB)
        sF, sV = dF.sum(), V.sum()
        out.append((sF - sV) / max(sF, 1e-12))
    return max(out)

def blur_lapvar(Y):
    return -np.log(cv2.Laplacian(Y, cv2.CV_64F, ksize=3).var() + 1e-8)

def blur_hf_ratio(Y):
    F = np.abs(np.fft.fftshift(np.fft.fft2(Y - Y.mean()))) ** 2
    h, w = Y.shape
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]; fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    return -np.log(F[r > 0.25].sum() / F.sum() + 1e-12)

def _wang_dir(Y):
    """Horizontal-direction features of Wang-Sheikh-Bovik 2002 (applied to rows)."""
    d = np.diff(Y, axis=1)                       # d[:, j] = Y[:, j+1] - Y[:, j]
    n = d.shape[1]
    bidx = np.arange(7, n, 8)                    # boundaries between column 8k-1 and 8k
    B = np.abs(d[:, bidx]).mean()
    A = (8.0 * np.abs(d).mean() - B) / 7.0
    Z = (np.sign(d[:, :-1]) * np.sign(d[:, 1:]) < 0).mean()
    inner = np.setdiff1d(np.arange(n), bidx)
    return B, A, Z, np.abs(d[:, inner]).mean()

def jpeg_feats(Y):
    Bh, Ah, Zh, Ih = _wang_dir(Y); Bv, Av, Zv, Iv = _wang_dir(Y.T)
    B, A, Z = (Bh + Bv) / 2, (Ah + Av) / 2, (Zh + Zv) / 2
    S = -245.9 + 261.9 * (B ** -0.0240) * (A ** 0.0160) * (Z ** 0.0064) if B > 0 and A > 0 and Z > 0 else np.nan
    return {"jpeg_wang_B": B, "jpeg_wang_S": S, "jpeg_bratio": np.log((Bh + Bv + 1e-6) / (Ih + Iv + 1e-6))}

def all_features(path):
    rgb = load(path); Y = luma(rgb)
    f = content_stats(rgb)
    f.update({"noise_mad": noise_mad(Y), "noise_pca": noise_pca(Y), "blur_crete": blur_crete(Y),
              "blur_lapvar": blur_lapvar(Y), "blur_hf_ratio": blur_hf_ratio(Y)})
    f.update(jpeg_feats(Y))
    return f
