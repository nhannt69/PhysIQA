"""Deblur every out-of-focus SAM crop with (a) controlled classical deconvolution (scikit-image, Gaussian PSF of fixed
width, NOT tuned per image) and (b) three pretrained learned restorers applied zero-shot (trained on natural images):
AdaIR-5D and MoCE-IR-AIO5 (all-in-one, includes GoPro deblurring) and Restormer (motion deblurring).

    python -m analysis.sam_deblur.restore   -> <datasets>/sam_deblur/restored/<method>/<blur name>.png (greyscale; mean of RGB output)
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from skimage import restoration
from physiqa.paths import DATA_ROOT  # noqa: E402

IN = os.path.join(DATA_ROOT, "sam_deblur/crops/blur")
OUT = os.path.join(DATA_ROOT, "sam_deblur/restored")


def gpsf(sigma):
    r = int(np.ceil(3 * sigma)); y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)); return k / k.sum()


CLASSIC = {
    "RL-s1.5": lambda a: restoration.richardson_lucy(a, gpsf(1.5), num_iter=30, clip=True),
    "RL-s3": lambda a: restoration.richardson_lucy(a, gpsf(3.0), num_iter=30, clip=True),
    "Wiener-s2": lambda a: np.clip(restoration.wiener(a, gpsf(2.0), balance=0.05, clip=False), 0, 1),
}
LEARNED = {"AdaIR": "adair5d", "MoCE-IR": "moceir_aio5", "Restormer": "restormer_motion"}


def save(a, p):
    Image.fromarray(np.clip(np.round(a * 255), 0, 255).astype(np.uint8)).save(p)


def main():
    files = sorted(glob.glob(f"{IN}/*.png"))
    for name, fn in CLASSIC.items():
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        for f in files:
            p = f"{OUT}/{name}/{os.path.basename(f)}"
            if not os.path.exists(p):
                save(fn(np.asarray(Image.open(f).convert("L"), np.float64) / 255.), p)
        print(name, flush=True)
    from analysis.restoration import infer_restorers as IR  # noqa: E402  (imports torch, uses cuda)
    for name, key in LEARNED.items():
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        todo = [f for f in files if not os.path.exists(f"{OUT}/{name}/{os.path.basename(f)}")]
        if not todo:
            continue
        net = IR.aio(key)
        for f in todo:
            a = np.repeat((np.asarray(Image.open(f).convert("L"), np.float32) / 255.)[..., None], 3, 2)
            save(IR.run(net, a).mean(2), f"{OUT}/{name}/{os.path.basename(f)}")
        print(name, flush=True); IR.free(net)


if __name__ == "__main__":
    main()
