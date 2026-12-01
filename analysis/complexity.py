"""Complexity of the main model (koniq_v13 config) and of public NR-IQA baselines (pyiqa), 512x384, batch 1, fp32.

    python complexity_v13.py
Params from the module; GMACs with fvcore (FlopCountAnalysis counts one fused multiply-add as one op); latency = mean
of 50 forward passes after 10 warm-up passes on the local GPU.
"""
import os
import time

import torch
import yaml
from physiqa.model import build_model


def measure(name, net, x):
    net = net.eval().cuda()
    p = sum(t.numel() for t in net.parameters()) / 1e6
    try:
        from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(net, x); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False); g = fl.total() / 1e9
    except Exception as e:  # some baselines contain ops fvcore cannot trace
        g = float("nan"); print("  fvcore:", type(e).__name__, str(e)[:80])
    with torch.no_grad():
        for _ in range(10):
            net(x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(50):
            net(x)
        torch.cuda.synchronize(); ms = (time.time() - t0) / 50 * 1e3
    print(f"{name:34s} params {p:6.2f}M  GMACs {g:6.1f}  latency {ms:6.1f} ms  ({torch.cuda.get_device_name()})", flush=True)


x = torch.rand(1, 3, 384, 512, device="cuda")
cfg = yaml.safe_load(open("configs/koniq_v13.yaml")); cfg["model"]["pretrained"] = False
net = build_model(cfg)
pb = sum(t.numel() for t in net.backbone.parameters()) / 1e6
print(f"PhysIQA main: backbone {pb:.2f}M, heads + signed module {sum(t.numel() for t in net.parameters()) / 1e6 - pb:.2f}M")
measure("PhysIQA (main, ConvNeXt-T)", net, x)
import pyiqa  # noqa: E402
for n in ("topiq_nr", "maniqa", "musiq", "liqe_mix", "clipiqa"):
    try:
        mt = pyiqa.create_metric(n, device="cuda", as_loss=False)
        measure(n, mt.net, x)
    except Exception as e:
        print(n, "skip:", type(e).__name__, str(e)[:100])
