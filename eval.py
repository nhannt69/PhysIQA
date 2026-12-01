"""Full evaluation of a PhysIQA checkpoint.

    python eval.py --run kadid_s0 [--which last|best] [--max_test N] [--n_maps 8] [--n_synth_refs 16]

Writes <ckpt_dir>/<run>/eval_<which>/:
  metrics.json      SRCC/PLCC, residual share, mean impairment and Shapley per factor, factor accuracy,
                    faithfulness (deletion tests), exact-attribution check on real outputs
  per_image.csv     q, z, r, I_k, Shapley_k, theta_bar_k per test image
  per_type.csv      (KADID) mean I_k per distortion type -> which factor carries which distortion
  maps/*.png, *.npz attribution maps A_k(p) = m w_k psi_k(theta_k)

Faithfulness metrics (deletion tests). Notation: c_k(x) = I_k(x) (impairment of factor k), z = pre-link score.
  The explanation is the model's counterfactual computed from the degraded image x1 ALONE:
  setting theta_k := 0 (w, m, r of x1 held fixed) raises z by exactly I_k(x1) (P2). The test asks whether this
  counterfactual matches what really happens when the degradation is physically removed (x1 -> x0), where
  theta, w and r are all re-estimated. Mismatch comes from w/r changing with the degradation and from
  theta(x0) != 0 on the pristine image.
  F1 reference deletion (KADID only): x0 = pristine reference of x1. actual = z(x0) - z(x1);
     predicted = sum_k I_k(x1). Reported: Spearman, PLCC, NE = mean|pred-actual| / mean|actual|.
     (The paired difference sum_k [I_k(x1) - I_k(x0)] equals actual minus the residual change by construction,
     so it is reported only as the residual-change share, not as a faithfulness score.)
  F2 synthetic single-factor deletion: x0 = clean base, x1 = render(x0, factor k, value v), actual = z(x0) - z(x1).
     predicted_k = I_k(x1) (counterfactual from x1 alone) and paired_k = I_k(x1) - I_k(x0).
     Reported per factor: Spearman and NE for both, top-1 attribution accuracy
     (argmax_j [I_j(x1)-I_j(x0)] == k), and the unit-calibration error of theta_bar_k vs v.
  F3 spatial pointing (boxed synthetic degradation): fraction of the change in A_k(p) mass inside the box.
"""
import argparse
import json
import os
import sys


import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiqa.data import (FACTOR_RANGES, KADID, KADID_TYPE2FACTOR, KADID_TYPE_NAMES, KonIQ, collate, kadid_ref_paths,  # noqa: E402
                  load_rgb, quantise_unit, render, to_tensor)
from physiqa.model import FACTOR_SPECS, build_model  # noqa: E402
from physiqa.config import load_cfg  # noqa: E402
from physiqa.paths import CKPT_DIR  # noqa: E402


def sp(a, b):
    return float(spearmanr(a, b)[0]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def pc(a, b):
    return float(pearsonr(a, b)[0]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


@torch.no_grad()
def run_images(model, xs, device, bs=8):
    outs = []
    for i in range(0, len(xs), bs):
        x = torch.stack(xs[i:i + bs]).to(device)
        o = model(x)
        outs.append({k: v.float().cpu() for k, v in o.items()})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def save_maps(model, out, names, imgs, path, factors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(path, exist_ok=True)
    K = len(factors)
    for i, nm in enumerate(names):
        amap = out["amap"][i].numpy()
        theta = out["theta"][i].numpy()
        np.savez_compressed(os.path.join(path, f"{os.path.splitext(nm)[0]}.npz"), amap=amap, theta=theta,
                            w=out["w"][i].numpy(), imp=out["imp"][i].numpy(), z=float(out["z"][i]),
                            q=float(out["q"][i]), r=float(out["r"][i]), factors=np.array(factors))
        fig, ax = plt.subplots(2, K + 1, figsize=(2.2 * (K + 1), 4.2))
        ax[0, 0].imshow(imgs[i].permute(1, 2, 0).numpy()); ax[0, 0].set_title(f"{nm}\nQ={float(out['q'][i]):.2f}", fontsize=7)
        ax[1, 0].axis("off"); ax[1, 0].text(0, 0.5, f"z={float(out['z'][i]):.3f}\nr={float(out['r'][i]):.3f}", fontsize=8)
        vmax = max(amap.max(), 1e-9)
        for k in range(K):
            ax[0, k + 1].imshow(theta[k], cmap="magma"); ax[0, k + 1].set_title(
                f"theta {factors[k]}\nmean {theta[k].mean():.2f}", fontsize=7)
            ax[1, k + 1].imshow(amap[k], cmap="viridis", vmin=0, vmax=vmax); ax[1, k + 1].set_title(
                f"A_{factors[k]}  I={amap[k].sum():.3f}", fontsize=7)
        for a in ax.flat:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(path, f"{os.path.splitext(nm)[0]}.png"), dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    ap.add_argument("--which", default="last", choices=["last", "best"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--n_maps", type=int, default=8)
    ap.add_argument("--n_synth_refs", type=int, default=16, help="clean bases for F2/F3")
    ap.add_argument("--synth_values", type=int, default=3, help="severities per factor for F2")
    ap.add_argument("--allow_missing", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    run_dir = os.path.join(args.ckpt_dir, args.run)
    ck = torch.load(os.path.join(run_dir, f"{args.which}.pt"), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg["model"]["pretrained"] = False  # weights come from the checkpoint
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    factors = model.factors
    K = len(factors)
    out_dir = os.path.join(run_dir, f"eval_{args.which}")
    os.makedirs(out_dir, exist_ok=True)
    d = cfg["data"]
    allow = args.allow_missing or d.get("allow_missing", False)
    if d["dataset"] == "kadid":
        ds = KADID("test", seed=d["seed"], allow_missing=allow, max_items=args.max_test, factors=factors)
    else:
        ds = KonIQ("test", d["koniq_split_col"], allow_missing=allow, max_items=args.max_test)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, collate_fn=collate)

    # ---------------- accuracy, residual share, attributions ----------------
    rows, map_names, map_imgs, map_out = [], [], [], None
    exact_err = 0.0
    with torch.no_grad():
        for batch in dl:
            x = batch["img"].to(device)
            o = model(x)
            # exact attribution on real outputs: z(theta_k := 0) - z = I_k
            for k in range(K):
                cf = model.counterfactual(o, clean=[k])
                exact_err = max(exact_err, float(((cf["z"] - o["z"]) - o["imp"][:, k]).abs().max()))
            phi = model.shapley_q(o)
            for i in range(x.shape[0]):
                r = dict(name=batch["name"][i], mos=float(batch["mos"][i]), type=int(batch["type"][i]),
                         level=int(batch["level"][i]), q=float(o["q"][i]), z=float(o["z"][i]), r=float(o["r"][i]))
                for k, f in enumerate(factors):
                    r[f"I_{f}"] = float(o["imp"][i, k])
                    r[f"shap_{f}"] = float(phi[i, k])
                    r[f"theta_{f}"] = float(o["theta"][i, k].mean())
                rows.append(r)
            if len(map_names) < args.n_maps:
                take = min(args.n_maps - len(map_names), x.shape[0])
                map_names += list(batch["name"][:take]); map_imgs += list(batch["img"][:take])
                oc = {k: v[:take].float().cpu() for k, v in o.items()}
                map_out = oc if map_out is None else {k: torch.cat([map_out[k], oc[k]]) for k in oc}
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    if map_out is not None:
        save_maps(model, map_out, map_names, map_imgs, os.path.join(out_dir, "maps"), factors)
    var_z, var_r = float(df.z.var()), float(df.r.var())
    imp_cols = [f"I_{f}" for f in factors]
    var_f = float(df[imp_cols].sum(1).var())
    M = dict(run=args.run, which=args.which, epoch=int(ck["epoch"]), best_val_srcc=float(ck.get("best", float("nan"))), n_test=len(df),
             srcc=sp(df.q, df.mos), plcc=pc(df.q, df.mos),
             residual_share=var_r / max(var_z, 1e-12),
             factor_share=var_f / max(var_z, 1e-12),
             cov_share=1 - var_r / max(var_z, 1e-12) - var_f / max(var_z, 1e-12),
             exact_attribution_max_err=exact_err,
             mean_impairment={f: float(df[f"I_{f}"].mean()) for f in factors},
             mean_shapley_q={f: float(df[f"shap_{f}"].mean()) for f in factors},
             units={f: FACTOR_SPECS[f][0] for f in factors})

    # ---------------- KADID: per-type table, factor accuracy, F1 reference deletion ----------------
    if d["dataset"] == "kadid":
        pt = df.groupby("type")[imp_cols + ["mos"]].mean()
        pt.insert(0, "type_name", [KADID_TYPE_NAMES[t] for t in pt.index])
        pt.insert(1, "mapped_factor", [KADID_TYPE2FACTOR.get(t, "residual") for t in pt.index])
        pt.to_csv(os.path.join(out_dir, "per_type.csv"))
        fa = {}
        for t, f in KADID_TYPE2FACTOR.items():
            if f not in factors:
                continue
            sub = df[df.type == t]
            if len(sub) > 2:
                fa[KADID_TYPE_NAMES[t]] = dict(factor=f, srcc_theta_vs_level=sp(sub[f"theta_{f}"], sub.level), n=len(sub))
        M["factor_accuracy_kadid"] = fa
        # top-1: is the mapped factor the largest impairment for images of mapped types?
        mapped = df[df.type.isin([t for t, f in KADID_TYPE2FACTOR.items() if f in factors])]
        if len(mapped):
            arg = mapped[imp_cols].values.argmax(1)
            tgt = np.array([factors.index(KADID_TYPE2FACTOR[t]) for t in mapped.type])
            M["kadid_top1_factor_acc"] = float((arg == tgt).mean())
        # F1: delete the whole degradation by swapping in the pristine reference
        refs = sorted(set(ds.df.ref_img))
        ref_imgs = [to_tensor(load_rgb(ds.ref_path(r))) for r in refs if os.path.exists(ds.ref_path(r))]
        refs = [r for r in refs if os.path.exists(ds.ref_path(r))]
        if refs:
            oref = run_images(model, ref_imgs, device, args.bs)
            zref = {r: float(oref["z"][i]) for i, r in enumerate(refs)}
            Iref = {r: oref["imp"][i].numpy() for i, r in enumerate(refs)}
            rref = {r: float(oref["r"][i]) for i, r in enumerate(refs)}
            sub = df.merge(ds.df[["dist_img", "ref_img"]], left_on="name", right_on="dist_img")
            sub = sub[sub.ref_img.isin(refs)]
            actual = np.array([zref[a] for a in sub.ref_img]) - sub.z.values
            pred = sub[imp_cols].values.sum(1)                      # counterfactual from x1 alone
            dres = np.array([rref[a] for a in sub.ref_img]) - sub.r.values
            Iref_sum = np.array([Iref[a].sum() for a in sub.ref_img])
            M["F1_reference_deletion"] = dict(
                n=len(sub), spearman=sp(pred, actual), plcc=pc(pred, actual),
                NE=float(np.abs(pred - actual).mean() / max(np.abs(actual).mean(), 1e-12)),
                mean_actual=float(actual.mean()), mean_pred=float(pred.mean()),
                mean_residual_change=float(dres.mean()), mean_ref_impairment=float(Iref_sum.mean()),
                residual_change_share=float(np.abs(dres).mean() / max(np.abs(actual).mean(), 1e-12)))

    # ---------------- F2 / F3: synthetic single-factor deletion on clean bases ----------------
    if d["dataset"] == "kadid":
        bases = kadid_ref_paths("test", seed=d["seed"])
    else:
        bases = [os.path.join(ds.dir, n) for n in ds.df.sort_values("MOS", ascending=False).img_name[:200]]
    rng = np.random.default_rng(0)
    bases = list(rng.permutation(bases))[:args.n_synth_refs]
    F2, F3 = {}, {}
    if bases:
        base_imgs = [np.asarray(load_rgb(p, size=(512, 384)), dtype=np.float32) / 255.0 for p in bases]
        o0 = run_images(model, [torch.from_numpy(a).permute(2, 0, 1).contiguous() for a in base_imgs], device, args.bs)
        for k, f in enumerate(factors):
            lo, hi = FACTOR_RANGES[f]
            vals = np.linspace(lo + 0.25 * (hi - lo), hi, args.synth_values)
            xs, meta = [], []
            for bi, a in enumerate(base_imgs):
                for v in vals:
                    v = quantise_unit(f, float(v))
                    xs.append(torch.from_numpy(render(a, f, v, np.random.default_rng(bi * 100 + int(v * 10)))).permute(2, 0, 1).contiguous())
                    meta.append((bi, v))
            o1 = run_images(model, xs, device, args.bs)
            b_idx = np.array([m[0] for m in meta]); v_arr = np.array([m[1] for m in meta])
            dI = o1["imp"].numpy() - o0["imp"].numpy()[b_idx]
            actual = o0["z"].numpy()[b_idx] - o1["z"].numpy()
            paired_k = dI[:, k]
            pred_k = o1["imp"][:, k].numpy()                       # counterfactual from x1 alone
            th = o1["theta"][:, k].mean((1, 2)).numpy()
            den = max(np.abs(actual).mean(), 1e-12)
            F2[f] = dict(n=len(xs), spearman_pred_vs_actual=sp(pred_k, actual),
                         NE=float(np.abs(pred_k - actual).mean() / den),
                         spearman_paired_vs_actual=sp(paired_k, actual),
                         NE_paired=float(np.abs(paired_k - actual).mean() / den),
                         top1_attribution_acc=float((dI.argmax(1) == k).mean()),
                         mean_actual_drop=float(actual.mean()), mean_pred_k=float(pred_k.mean()), mean_paired_k=float(paired_k.mean()),
                         theta_srcc_vs_value=sp(th, v_arr), theta_mae_units=float(np.abs(th - v_arr).mean()),
                         unit=FACTOR_SPECS[f][0])
            # F3 pointing game: degrade a 16-aligned box covering ~25% of the image
            inside = []
            for bi, a in enumerate(base_imgs[:8]):
                H, W = a.shape[:2]
                y0, x0, bh, bw = 96, 128, H // 2, W // 2
                mask = np.zeros((H, W), np.float32); mask[y0:y0 + bh, x0:x0 + bw] = 1
                dimg = render(a, f, quantise_unit(f, float(vals[-1])), np.random.default_rng(bi))
                dimg = a * (1 - mask[..., None]) + dimg * mask[..., None]
                o2 = run_images(model, [torch.from_numpy(dimg.astype(np.float32)).permute(2, 0, 1).contiguous()], device)
                dA = np.clip(o2["amap"][0, k].numpy() - o0["amap"][bi, k].numpy(), 0, None)
                gh, gw = dA.shape
                mg = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(mask)[None, None], (gh, gw))[0, 0].numpy()
                if dA.sum() > 0:
                    inside.append(float((dA * mg).sum() / dA.sum()))
            F3[f] = dict(mass_inside_box=float(np.mean(inside)) if inside else float("nan"), box_area_fraction=0.25)
    M["F2_synthetic_deletion"] = F2
    M["F3_pointing"] = F3
    with open(os.path.join(out_dir, "metrics.json"), "w") as fjs:
        json.dump(M, fjs, indent=1)
    print(json.dumps({k: M[k] for k in ["n_test", "srcc", "plcc", "residual_share", "factor_share",
                                         "exact_attribution_max_err"]}, indent=1))
    print("written:", out_dir)


if __name__ == "__main__":
    main()
