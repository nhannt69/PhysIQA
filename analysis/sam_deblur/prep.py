"""Build the paired SAM defocus set from the author's C-Scan archive (<datasets>/sam_deblur/extracted/C-Scan).

Each in-focus scan (inFocusK) of a sample is paired with the out-of-focus scans of the same sample (outFocusK) at the same
gate (TIFF frame). Z-axis positions come from C-Scan/datasets.xlsx; defocus dz = Z_out - Z_in (mm).
Frames: 7-frame TIFFs use frames 2..6 (frame 0 duplicates frame 2, frame 1 is the saturated front-surface echo);
8-frame TIFFs (top sample 2) use frames 4..7 (as in the author's PNG export). Centre crop 512x512 at native resolution.

    python -m analysis.sam_deblur.prep      -> <datasets>/sam_deblur/crops/{gt,blur}/*.png + manifest.csv (this folder)
"""
import os

import numpy as np
import pandas as pd
from PIL import Image
from physiqa.paths import DATA_ROOT  # noqa: E402

R = os.path.join(DATA_ROOT, "sam_deblur/extracted/C-Scan")
OUT = os.path.join(DATA_ROOT, "sam_deblur/crops")
HERE = os.path.dirname(os.path.abspath(__file__))

# (layer, sample, in-focus tiff, Z_in, [(out tiff, Z_out or None)])
SETS = [
    ("top", 1, "top_layer/inFocus1/in1(pcd_50Hz_3).tiff", 40.461,
     [("top_layer/outFocus1/pcd_50Hz_8.tiff", 36.289), ("top_layer/outFocus1/pcd_50Hz_9.tiff", 35.617),
      ("top_layer/outFocus1/pcd_50Hz_10.tiff", 35.240), ("top_layer/outFocus1/pcd_50Hz_11.tiff", 34.690),
      ("top_layer/outFocus1/pcd_50Hz_14.tiff", 34.116)]),
    ("top", 2, "top_layer/inFocus2/in2(01_blur-pcd_50Hz_3).tiff", 38.805,
     [("top_layer/outFocus2/out1(01_blur-pcd_50Hz_1).tiff", 38.067), ("top_layer/outFocus2/out2(01_blur-pcd_50Hz_2).tiff", 38.763),
      ("top_layer/outFocus2/out3(01_blur-pcd_50Hz_5).tiff", None), ("top_layer/outFocus2/out4(01_blur-pcd_50Hz_6).tiff", 37.864),
      ("top_layer/outFocus2/out5(01_blur-pcd_50Hz_7).tiff", 36.962)]),
    ("top", 3, "top_layer/inFocus3/in3(pcd_50Hz_version2_6).tiff", 39.033,
     [("top_layer/outFocus3/pcd_50Hz_version2_7.tiff", 36.789), ("top_layer/outFocus3/pcd_50Hz_version2.tiff", 35.763),
      ("top_layer/outFocus3/pcd_50Hz_version2_2.tiff", 34.841), ("top_layer/outFocus3/pcd_50Hz_version2_1.tiff", 34.528),
      ("top_layer/outFocus3/pcd_50Hz_version2_4.tiff", 33.802)]),
    ("top", 4, "top_layer/inFocus4/in4(pcd_50Hz_top_11).tiff", 38.717,
     [("top_layer/outFocus4/pcd_50Hz_top_17.tiff", 34.919), ("top_layer/outFocus4/pcd_50Hz_top_18.tiff", 35.830),
      ("top_layer/outFocus4/pcd_50Hz_top_7.tiff", 36.751), ("top_layer/outFocus4/pcd_50Hz_top_10.tiff", 37.338),
      ("top_layer/outFocus4/pcd_50Hz_top_12.tiff", 39.598), ("top_layer/outFocus4/pcd_50Hz_top_13.tiff", 40.292),
      ("top_layer/outFocus4/pcd_50Hz_top_14.tiff", 40.292), ("top_layer/outFocus4/pcd_50Hz_top_15.tiff", 41.361)]),
    ("bot", 1, "bottom_layer/inFocus1/in1-8(pcd_50Hz_version2_19).tiff", 39.033,
     [("bottom_layer/outFocus1/out1(pcd_50Hz_version2_21).tiff", 40.197), ("bottom_layer/outFocus1/out2(pcd_50Hz_version2_22).tiff", 40.663),
      ("bottom_layer/outFocus1/out3(pcd_50Hz_bot_1).tiff", 37.585), ("bottom_layer/outFocus1/out4(pcd_50Hz_bot).tiff", 37.071),
      ("bottom_layer/outFocus1/out5(pcd_50Hz_bot_1).tiff", 36.151), ("bottom_layer/outFocus1/out6(pcd_50Hz_bot_2).tiff", 35.594)]),
    ("bot", 2, "bottom_layer/inFocus2/in2-4(pcd_50Hz_top_9).tiff", 38.713,
     [("bottom_layer/outFocus2/pcd_50Hz_top.tiff", 40.059), ("bottom_layer/outFocus2/pcd_50Hz_top_2.tiff", 40.427),
      ("bottom_layer/outFocus2/pcd_50Hz_top_4.tiff", 39.727), ("bottom_layer/outFocus2/pcd_50Hz_top_6.tiff", 37.264),
      ("bottom_layer/outFocus2/pcd_50Hz_top_3.tiff", 36.395), ("bottom_layer/outFocus2/pcd_50Hz_top_5.tiff", 35.442),
      ("bottom_layer/outFocus2/pcd_50Hz_top_8.tiff", 34.979)]),
    ("bot", 3, "bottom_layer/inFocus3/in3-2(pcd_50Hz_top_20).tiff", 38.717,
     [("bottom_layer/outFocus3/pcd_50Hz_top.tiff", 37.430), ("bottom_layer/outFocus3/pcd_50Hz_top_19.tiff", 39.942),
      ("bottom_layer/outFocus3/pcd_50Hz_top_16.tiff", 40.598)]),
]


def frame(path, i):
    im = Image.open(os.path.join(R, path)); im.seek(i); return np.asarray(im.convert("L"))


def centre(a, s=512):
    h, w = a.shape; y0, x0 = (h - s) // 2, (w - s) // 2
    return a[y0:y0 + s, x0:x0 + s]


def main():
    os.makedirs(f"{OUT}/gt", exist_ok=True); os.makedirs(f"{OUT}/blur", exist_ok=True)
    rows = []
    for layer, s, fin, zin, outs in SETS:
        nf = Image.open(os.path.join(R, fin)).n_frames
        frames = range(2, 7) if nf == 7 else range(4, 8)
        for f in frames:
            gname = f"{layer}{s}_g{f}.png"
            Image.fromarray(centre(frame(fin, f))).save(f"{OUT}/gt/{gname}")
            for j, (fo, zo) in enumerate(outs, 1):
                assert Image.open(os.path.join(R, fo)).n_frames == nf
                bname = f"{layer}{s}_o{j}_g{f}.png"
                Image.fromarray(centre(frame(fo, f))).save(f"{OUT}/blur/{bname}")
                rows.append(dict(layer=layer, sample=s, gate=f, scan=j, blur=bname, gt=gname, src_in=fin, src_out=fo,
                                 z_in=zin, z_out=zo, dz_mm=None if zo is None else round(zo - zin, 3)))
    df = pd.DataFrame(rows); df.to_csv(f"{HERE}/manifest.csv", index=False)
    print(len(df), "blurred,", df["gt"].nunique(), "GT;", df.groupby(["layer", "sample"]).scan.nunique().to_dict())


if __name__ == "__main__":
    main()
