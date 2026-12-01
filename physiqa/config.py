"""Training configuration: defaults, YAML loading and command-line overrides (--set a.b=value)."""
import copy
import os

import yaml

from physiqa.paths import CKPT_DIR

DEFAULTS = {
    "run": "kadid_s0",
    "ckpt_dir": CKPT_DIR,
    "device": "auto",
    "data": {"dataset": "kadid", "seed": 0, "koniq_split_col": "seed01", "allow_missing": False,
             "max_train": None, "max_test": None, "num_workers": 6},
    "model": {},
    "synth": {"enabled": True, "batch_size": 8, "items_per_epoch": 4000, "box_prob": 0.5,
              "two_factor_prob": 0.2, "clean_source": "kadid_train_refs",
              "pair_source": None, "pair_split_col": "seed01", "pair_items": 4000, "pair_batch_size": 8},
    "train": {"epochs": 30, "batch_size": 16, "lr_backbone": 2e-5, "lr_heads": 2e-4, "weight_decay": 1e-4,
              "warmup_epochs": 1, "amp": True, "grad_clip": 5.0, "max_steps_per_epoch": None,
              "eval_every": 1, "seed": 0, "eval_test_every_epoch": True},
    "loss": {"l1": 1.0, "plcc": 1.0, "rank": 1.0, "factor_synth": 1.0, "factor_rank": 0.5,
             "factor_abs": 1.0, "factor_absent": 0.1, "w_invariance": 0.1, "w_norm": 0.01, "residual": 1.0, "factor_pair": 0.0, "logit_floor": 0.0, "ref_invariance": 0.1,
             "rank_margin_per_level": 0.05,
             # dominant-factor ranking (v14): on single-distortion images with a known factor k*, the impairment of k*
             # must exceed every other impairment by a margin, which calibrates the cross-factor scale of I_k
             "dominant": 0.0, "dom_margin": 0.02, "dom_min_level": 3,
             # v14b: the same ranking on single-factor, full-frame synthetic renderings of authentic clean bases whose value
             # is at least dom_synth_frac of the factor's physical range (authentic content, unlike KADID references)
             "dominant_synth": 0.0, "dom_synth_frac": 0.3},
}


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_cfg(path, sets=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    for s in sets:
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    if os.environ.get("PHYSIQA_CKPT_DIR"):  # cluster override wins over the config file
        cfg["ckpt_dir"] = os.environ["PHYSIQA_CKPT_DIR"]
    return cfg
