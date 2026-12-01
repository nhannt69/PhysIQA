"""Sanity check of the synthetic renderer: the physical value put in is the value measured back out.

    python tests/test_render.py [image]      (default: KADID-10k reference I01.png under PHYSIQA_DATA_ROOT)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.data import KADID_ROOT, load_rgb, render  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(KADID_ROOT, "images", "I01.png")
a = np.asarray(load_rgb(path, size=(512, 384)), dtype=np.float32) / 255.0
rng = np.random.default_rng(0)
print("noise: input sigma -> measured std(deg - clean) [grey levels] (clipping lowers it slightly)")
for s in [5, 15, 30, 50]:
    print(f"  {s:5.1f} -> {255 * (render(a, 'noise', s, rng) - a).std():6.2f}")
print("exposure: input stops -> measured log2(mean linear deg / mean linear clean) on unclipped pixels")
lin = a ** 2.2
for f, v in [("under", 0.5), ("under", 2.0), ("over", 0.5)]:
    d = render(a, f, v, rng) ** 2.2
    ok = (lin * 2 ** v < 0.99) if f == "over" else np.ones_like(lin, bool)
    print(f"  {f} {v}: {np.log2(d[ok].mean() / lin[ok].mean()):+.3f}")
print("blur: input sigma -> high-frequency energy ratio (monotone decreasing expected)")
def hf(x):
    g = x.mean(2); return np.abs(np.diff(g, axis=1)).mean()
for s in [0.5, 1, 2, 4]:
    print(f"  {s}: {hf(render(a, 'blur', s, rng)) / hf(a):.3f}")
print("compression: 100-Q -> RMSE [grey levels] (monotone increasing expected)")
for v in [10, 50, 80, 95]:
    print(f"  {v}: {255 * np.sqrt(((render(a, 'compression', v, rng) - a) ** 2).mean()):.2f}")
