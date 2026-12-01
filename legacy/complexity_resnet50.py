"""Params / FLOPs (512x384) / latency for PhysIQA variants. python complexity.py"""
import time, torch, yaml
from physiqa.model import build_model
def run(name, m):
    cfg = {"model": dict(m, pretrained=False)}
    net = build_model(cfg).eval().cuda()
    p = sum(x.numel() for x in net.parameters()) / 1e6
    pb = sum(x.numel() for x in net.backbone.parameters()) / 1e6
    x = torch.rand(1, 3, 384, 512, device="cuda")
    try:
        from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(net, x); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False); g = fl.total() / 1e9
    except Exception as e:
        g = float("nan")
    with torch.no_grad():
        for _ in range(10): net(x)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(50): net(x)
        torch.cuda.synchronize(); ms = (time.time() - t) / 50 * 1e3
    print(f"{name:28s} params {p:6.2f}M (backbone {pb:5.2f}M, heads {p-pb:4.2f}M)  GMACs {g:6.1f}  latency {ms:5.1f} ms  ({torch.cuda.get_device_name()})")
F = yaml.safe_load(open("configs/kadid_hq.yaml"))["model"]["factors"]
for bb in ["resnet50", "convnext_tiny"]:
    run(f"PhysIQA-{bb}", dict(backbone=bb, factors=F, psi_norm=True))
    run(f"black-box-{bb}", dict(backbone=bb, factors=F, blackbox=True))
