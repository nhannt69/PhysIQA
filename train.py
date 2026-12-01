"""Config-driven training of PhysIQA.

    python train.py --config configs/kadid.yaml [--set train.epochs=5 data.seed=3 ...] [--resume]

- Mixed precision on CUDA (backbone only; the constrained heads stay fp32).
- Model selection on the validation fold (best.pt = best val SRCC); test is evaluated every epoch and logged,
  report test at best-val and at the last epoch.
- Resumable: <ckpt_dir>/<run>/last.pt after every epoch. If PHYSIQA_DEADLINE (unix time) is set, training stops
  cleanly (exit code 3) when the next epoch would not finish before it; re-running with --resume continues.
- Per-epoch log <ckpt_dir>/<run>/log.csv: losses, val/test SRCC/PLCC, residual share, s/step, peak GPU memory.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.config import DEFAULTS, deep_update, load_cfg  # noqa: E402,F401
from physiqa.data import (FACTOR_RANGES, KADID, KONIQ_IMG_DIR, KonIQ, SyntheticFactors, collate,  # noqa: E402
                          kadid_ref_paths, koniq_hq_paths, koniq_table)
from physiqa.losses import (dominant_factor_loss, kadid_factor_losses, paired_factor_loss, plcc_loss,  # noqa: E402,F401
                            rank_loss, synth_factor_loss)
from physiqa.model import SIGNED_FACTORS, build_model  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Evaluation helper (used per epoch; eval.py does the full analysis)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, amp, max_batches=None):
    model.eval()
    Q, Y, Z, R = [], [], [], []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x = batch["img"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(x)
        Q.append(out["q"].float().cpu()); Z.append(out["z"].float().cpu()); R.append(out["r"].float().cpu())
        Y.append(batch["mos"].float())
    if not Q:
        raise RuntimeError("empty evaluation set (check data paths / allow_missing subset)")
    q, y, z, r = (torch.cat(a).numpy() for a in (Q, Y, Z, R))
    return dict(n=len(y), srcc=float(spearmanr(q, y)[0]) if len(y) > 2 else float("nan"),
                plcc=float(pearsonr(q, y)[0]) if len(y) > 2 else float("nan"),
                residual_share=float(np.var(r) / max(np.var(z), 1e-12)))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_loaders(cfg, factors):
    d, tr = cfg["data"], cfg["train"]
    am = d["allow_missing"]
    if d["dataset"] == "kadid":
        ds_tr = KADID("train", seed=d["seed"], flip=True, allow_missing=am, max_items=d["max_train"], factors=factors)
        ds_va = KADID("val", seed=d["seed"], allow_missing=am, max_items=d["max_test"], factors=factors)
        ds_te = KADID("test", seed=d["seed"], allow_missing=am, max_items=d["max_test"], factors=factors)
    elif d["dataset"] == "koniq":
        sc = d["koniq_split_col"]
        ds_tr = KonIQ("train", sc, flip=True, allow_missing=am, max_items=d["max_train"])
        ds_va = KonIQ("val", sc, allow_missing=am, max_items=d["max_test"])
        ds_te = KonIQ("test", sc, allow_missing=am, max_items=d["max_test"])
    else:
        raise ValueError(d["dataset"])
    nw = d["num_workers"]
    mk = lambda ds, shuf: DataLoader(ds, batch_size=tr["batch_size"], shuffle=shuf, num_workers=nw, collate_fn=collate,
                                     drop_last=shuf and len(ds) > tr["batch_size"], pin_memory=True,
                                     persistent_workers=nw > 0)
    dl_tr, dl_va, dl_te = mk(ds_tr, True), mk(ds_va, False), mk(ds_te, False)
    dl_sy = None
    sy = cfg["synth"]
    if sy["enabled"]:
        src = sy["clean_source"]
        if src == "kadid_train_refs":   # excludes the val and test references
            paths = kadid_ref_paths("train", seed=d["seed"])
        elif src == "kadid_all_refs":   # allowed for KonIQ (no overlap with KonIQ)
            paths = kadid_ref_paths("all")
        elif src == "kadid_train_refs+koniq_hq":   # KADID train refs + external KonIQ content (test refs unseen)
            paths = kadid_ref_paths("train", seed=d["seed"]) + koniq_hq_paths(sy.get("koniq_hq_n", 1500))
        elif src == "koniq_train_hq":   # KonIQ: top-MOS images of the TRAIN fold only (test content unseen)
            kt = koniq_table(); kt = kt[kt[d["koniq_split_col"]] == "train"].sort_values("MOS", ascending=False)
            paths = [os.path.join(KONIQ_IMG_DIR, n) for n in kt.img_name.head(sy.get("koniq_hq_n", 1500))]
        else:
            raise ValueError(src)
        ds_sy = SyntheticFactors(paths, factors, n_items=sy["items_per_epoch"], box_prob=sy["box_prob"],
                                 two_factor_prob=sy["two_factor_prob"], seed=tr["seed"],
                                 cache=len(paths) <= 300)
        dl_sy = DataLoader(ds_sy, batch_size=sy["batch_size"], shuffle=True, num_workers=max(1, nw // 2),
                           collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=nw > 0)
        print(f"synthetic factor set: {len(paths)} clean references, {len(ds_sy)} items/epoch")
    dl_pr = None
    if sy.get("pair_source") == "koniq_train":
        # authentic bases (native, unknown degradations): paired loss only (no absolute clean target);
        # KonIQ train fold of pair_split_col, so the matching KonIQ test fold stays unseen
        kt = koniq_table()
        names = kt[kt[sy["pair_split_col"]] == "train"].img_name.tolist()
        ppaths = [os.path.join(KONIQ_IMG_DIR, n) for n in names]
        ds_pr = SyntheticFactors(ppaths, factors, n_items=sy["pair_items"], box_prob=sy["box_prob"],
                                 two_factor_prob=sy["two_factor_prob"], seed=tr["seed"] + 77, cache=False)
        dl_pr = DataLoader(ds_pr, batch_size=sy["pair_batch_size"], shuffle=True, num_workers=max(1, nw // 2),
                           collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=nw > 0)
        print(f"paired authentic set: {len(ppaths)} KonIQ bases, {len(ds_pr)} items/epoch")
    print(f"train {len(ds_tr)}  val {len(ds_va)}  test {len(ds_te)}")
    dl_ka = None
    if d.get("aux_kadid") and d["dataset"] != "kadid":
        # auxiliary KADID MOS batches: per-type/level MOS labels calibrate the impairment weights ACROSS factors,
        # which the authentic MOS alone cannot identify (only the sum of impairments is observed)
        ds_ka = KADID("train", seed=d.get("aux_kadid_seed", 0), flip=True, allow_missing=am, factors=factors)
        dl_ka = DataLoader(ds_ka, batch_size=tr["batch_size"] // 2, shuffle=True, num_workers=max(1, nw // 2),
                           collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=nw > 0)
        print(f"auxiliary KADID set: {len(ds_ka)} items")
    return dl_tr, dl_va, dl_te, dl_sy, dl_pr, dl_ka


def infinite(loader):
    while True:
        for b in loader:
            yield b


def main():
    ap = argparse.ArgumentParser(description="Train PhysIQA (see configs/ and README.md).")
    ap.add_argument("--config", default=None, help="YAML config, e.g. configs/koniq_v13.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides key.sub=value, e.g. data.seed=3 train.epochs=5")
    ap.add_argument("--resume", action="store_true", help="continue from <ckpt_dir>/<run>/last.pt if it exists")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.set)
    tr, L = cfg["train"], cfg["loss"]
    if cfg["model"].get("psi_norm", False):
        L["w_norm"] = 0.0  # psi_k(1) = 1 already fixes the w/psi scale
    set_seed(tr["seed"])
    if cfg["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg["device"])
    amp = bool(tr["amp"]) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    run_dir = os.path.join(cfg["ckpt_dir"], cfg["run"])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    deadline = float(os.environ.get("PHYSIQA_DEADLINE", "inf"))

    model = build_model(cfg).to(device)
    if tr.get("init_from"):  # stage-C recalibration: start from a stage-B checkpoint
        ck0 = torch.load(tr["init_from"], map_location="cpu", weights_only=False)
        mi, un = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck0["model"].items()},
                                       strict=False)
        print(f"init_from {tr['init_from']}  missing {len(mi)} unexpected {len(un)}", flush=True)
    for name, p in model.named_parameters():  # freeze listed module prefixes
        if any(name.startswith(f) for f in tr.get("freeze") or []):
            p.requires_grad = False
    if tr.get("w_rows") == "signed" and getattr(model, "signed_photo", False):
        # only the impairment weights of the signed photometric factors are refit; the others keep the base model's w
        rows = torch.zeros(model.K, dtype=torch.bool); rows[model.sidx] = True
        lw = model.w_head[-1]
        lw.weight.register_hook(lambda g: g * rows.to(g.device).view(-1, 1, 1, 1).to(g.dtype))
        lw.bias.register_hook(lambda g: g * rows.to(g.device).to(g.dtype))
        print("w_head rows trainable:", [model.factors[k] for k in model.sidx], flush=True)
    print("trainable params", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    factors = model.factors
    scales = model.scales
    dl_tr, dl_va, dl_te, dl_sy, dl_pr, dl_ka = build_loaders(cfg, factors)
    ds_aff = torch.nn.Parameter(torch.tensor([1.0, 0.0], device=device))  # KADID-scale affine of q (not part of the model)
    pgs = model.param_groups(tr["lr_backbone"], tr["lr_heads"], tr["weight_decay"])
    if dl_ka is not None:
        pgs.append(dict(params=[ds_aff], lr=tr["lr_heads"], weight_decay=0.0))
    opt = torch.optim.AdamW(pgs)
    steps_per_epoch = len(dl_tr) if tr["max_steps_per_epoch"] is None else min(len(dl_tr), tr["max_steps_per_epoch"])
    total = max(1, steps_per_epoch * tr["epochs"])
    warm = max(1, int(steps_per_epoch * tr["warmup_epochs"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best = 0, -1.0
    last = os.path.join(run_dir, "last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start_epoch = ck["epoch"] + 1; best = ck["best"]
        print(f"resumed from epoch {ck['epoch']} (best val SRCC {best:.4f})")
    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path) or start_epoch == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["epoch", "steps", "loss", "l_mos", "l_factor", "l_res", "val_srcc", "val_plcc", "test_srcc",
                       "test_plcc", "test_residual_share", "s_per_step", "peak_mem_gb", "sec", "is_best"])
    sy_iter = infinite(dl_sy) if dl_sy is not None else None
    pr_iter = infinite(dl_pr) if dl_pr is not None else None
    ka_iter = infinite(dl_ka) if dl_ka is not None else None
    d_w = float(cfg["data"].get("aux_kadid_weight", 1.0))
    print(f"device {device}  amp {amp}  steps/epoch {steps_per_epoch}  factors {factors}  "
          f"epochs {start_epoch}->{tr['epochs']}", flush=True)
    last_epoch_sec = None

    for epoch in range(start_epoch, tr["epochs"]):
        if last_epoch_sec is not None and time.time() + 1.15 * last_epoch_sec > deadline:
            print(f"deadline: stopping before epoch {epoch} (resume later)", flush=True)
            logf.close()
            sys.exit(3)
        model.train()
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        agg = dict(loss=0.0, mos=0.0, fac=0.0, res=0.0)
        t_steps, t_mark = [], None
        for step, batch in enumerate(dl_tr):
            if step >= steps_per_epoch:
                break
            x = batch["img"].to(device, non_blocking=True)
            y = batch["y"].to(device).float()
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(x)
            q = out["q"].float()
            l_mos = L["l1"] * (q - y).abs().mean() + L["plcc"] * plcc_loss(q, y) + L["rank"] * rank_loss(q, y)
            l_res = L["residual"] * (out["r"].float() ** 2).mean()
            theta_bar = out["theta"].float().mean((2, 3))
            l_fac = torch.zeros((), device=device)
            if cfg["data"]["dataset"] == "kadid":
                fr, fa, fb = kadid_factor_losses(theta_bar, scales, batch["fidx"].to(device), batch["type"].to(device),
                                                 batch["level"].to(device), batch["unit"].to(device).float(),
                                                 L["rank_margin_per_level"])
                l_fac = l_fac + L["factor_rank"] * fr + L["factor_absent"] * fa + L["factor_abs"] * fb
                if L["dominant"] > 0:
                    l_fac = l_fac + L["dominant"] * dominant_factor_loss(out["imp"].float(), batch["fidx"].to(device),
                                                                         batch["level"].to(device), L["dom_margin"], L["dom_min_level"])
            w = out["w"].float()
            l_wn = L["w_norm"] * (torch.log(w.mean((0, 2, 3)) + 1e-6) ** 2).sum()
            # two backward passes per step (MOS batch, then synthetic batch): same summed gradient, half the peak memory
            opt.zero_grad(set_to_none=True)
            loss_a = l_mos + l_fac + l_res + l_wn
            if L["logit_floor"] > 0:  # keep the measurement map in its sensitive range (softplus'(l) >= sigma(-3))
                lg = torch.log(torch.expm1((out["theta"].float() / scales.view(1, -1, 1, 1)).clamp_min(1e-6)))
                if getattr(model, "signed_photo", False):  # signed channels are not softplus(logit): no floor there
                    keep = [k for k in range(lg.shape[1]) if k not in model.sidx]; lg = lg[:, keep]
                loss_a = loss_a + L["logit_floor"] * F.relu(-3.0 - lg).mean()
            scaler.scale(loss_a).backward()
            l_syn = torch.zeros((), device=device)
            if sy_iter is not None:
                sb = next(sy_iter)
                xs = torch.cat([sb["deg"], sb["clean"]]).to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    th, ws, ms, rs = model.encode(xs)
                nb = sb["deg"].shape[0]
                if L["dominant_synth"] > 0:
                    us, mk = sb["units"].to(device), sb["mask"].to(device)
                    hi = torch.tensor([FACTOR_RANGES[f][1] for f in factors], device=device)
                    single = ((us > 0).sum(1) == 1) & (mk.flatten(1).mean(1) > 0.99)
                    fk = torch.where(single, us.argmax(1), torch.full_like(single, -1, dtype=torch.long))
                    strong = (us / hi).max(1).values >= L["dom_synth_frac"]
                    imp_s = model.fuse(th[:nb].float(), ws[:nb].float(), ms[:nb].float(), rs[:nb].float())["imp"]
                    l_dsyn = L["dominant_synth"] * dominant_factor_loss(imp_s, fk, strong.long() * 3, L["dom_margin"], 3)
                else:
                    l_dsyn = torch.zeros((), device=device)
                l_syn = l_dsyn + L["factor_synth"] * synth_factor_loss(th[:nb].float(), th[nb:].float(),
                                                              sb["units"].to(device), sb["mask"].to(device), scales)
                # content masking is a property of the content: invariant to the rendered degradation
                l_syn = l_syn + L["w_invariance"] * (torch.log(ws[:nb].float() + 1e-6)
                                                     - torch.log(ws[nb:].float() + 1e-6)).abs().mean()
                if getattr(model, "signed_photo", False) and L["ref_invariance"] > 0:
                    # the reference u0 is a property of the content: invariant to the rendered degradation
                    u0 = model.last_signed[1].float()
                    l_syn = l_syn + L["ref_invariance"] * (u0[:nb] - u0[nb:]).abs().mean()
                scaler.scale(l_syn).backward()
            if pr_iter is not None and L["factor_pair"] > 0:
                pb = next(pr_iter)
                xp = torch.cat([pb["deg"], pb["clean"]]).to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    thp, _, _, _ = model.encode(xp)
                npb = pb["deg"].shape[0]
                l_pair = L["factor_pair"] * paired_factor_loss(thp[:npb].float(), thp[npb:].float(),
                                                               pb["units"].to(device), pb["mask"].to(device), scales,
                                                               factors, skip=SIGNED_FACTORS if getattr(model, "signed_photo", False) else ())
                scaler.scale(l_pair).backward()
                l_syn = l_syn + l_pair.detach()
            if ka_iter is not None:
                kb = next(ka_iter)
                with torch.autocast(device_type=device.type, enabled=amp):
                    ok = model(kb["img"].to(device, non_blocking=True))
                qk = ds_aff[0] * ok["q"].float() + ds_aff[1]; yk = kb["y"].to(device).float()
                l_ka = L["l1"] * (qk - yk).abs().mean() + L["plcc"] * plcc_loss(qk, yk) + L["rank"] * rank_loss(qk, yk)
                tbk = ok["theta"].float().mean((2, 3))
                fr, fa, fb = kadid_factor_losses(tbk, scales, kb["fidx"].to(device), kb["type"].to(device),
                                                 kb["level"].to(device), kb["unit"].to(device).float(),
                                                 L["rank_margin_per_level"])
                if L["dominant"] > 0:
                    l_ka = l_ka + L["dominant"] * dominant_factor_loss(ok["imp"].float(), kb["fidx"].to(device),
                                                                       kb["level"].to(device), L["dom_margin"], L["dom_min_level"])
                l_ka = d_w * (l_ka + L["factor_rank"] * fr + L["factor_absent"] * fa + L["factor_abs"] * fb)
                scaler.scale(l_ka).backward()
            if tr["grad_clip"]:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss = loss_a.item() + l_syn.item()
            agg["loss"] += loss; agg["mos"] += l_mos.item(); agg["fac"] += l_fac.item() + l_syn.item()
            agg["res"] += l_res.item()
            now = time.time()
            if t_mark is not None and step >= 5:   # skip warm-up steps (cudnn autotune, worker start)
                t_steps.append(now - t_mark)
            t_mark = now
            if step % 50 == 0 or steps_per_epoch <= 20:
                print(f"ep {epoch} step {step}/{steps_per_epoch} loss {loss:.4f} mos {l_mos.item():.4f} "
                      f"fac {l_fac.item() + l_syn.item():.4f} res {l_res.item():.5f}", flush=True)
        n = max(1, min(steps_per_epoch, step + 1))
        s_step = float(np.mean(t_steps)) if t_steps else float("nan")
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else float("nan")
        nan = float("nan")
        ev_va = {"srcc": nan, "plcc": nan}
        ev_te = {"srcc": nan, "plcc": nan, "residual_share": nan}
        if (epoch + 1) % tr["eval_every"] == 0 or epoch + 1 == tr["epochs"]:
            ev_va = evaluate(model, dl_va, device, amp)
            if tr["eval_test_every_epoch"] or epoch + 1 == tr["epochs"]:
                ev_te = evaluate(model, dl_te, device, amp)
        sec = time.time() - t0
        is_best = not math.isnan(ev_va["srcc"]) and ev_va["srcc"] > best
        if is_best:
            best = ev_va["srcc"]
        logw.writerow([epoch, n, agg["loss"] / n, agg["mos"] / n, agg["fac"] / n, agg["res"] / n,
                       ev_va["srcc"], ev_va["plcc"], ev_te["srcc"], ev_te["plcc"], ev_te["residual_share"],
                       round(s_step, 4), round(peak, 2), round(sec, 1), int(is_best)])
        logf.flush()
        print(f"== epoch {epoch}: val SRCC {ev_va['srcc']:.4f} | test SRCC {ev_te['srcc']:.4f} PLCC {ev_te['plcc']:.4f} "
              f"res.share {ev_te['residual_share']:.4f} | {s_step:.3f} s/step, peak {peak:.2f} GB, {sec:.0f}s", flush=True)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                     scaler=scaler.state_dict(), epoch=epoch, best=best, cfg=cfg)
        torch.save(state, last + ".tmp")
        os.replace(last + ".tmp", last)
        if is_best:
            torch.save(dict(model=model.state_dict(), epoch=epoch, best=best, cfg=cfg), os.path.join(run_dir, "best.pt"))
        last_epoch_sec = sec
    logf.close()
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(dict(best_val_srcc=best, epochs=tr["epochs"]), f, indent=1)
    print(f"done. best val SRCC {best:.4f}")


if __name__ == "__main__":
    main()
