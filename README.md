# PhysIQA

**PhysIQA: Degradation-Aware and Interpretable Blind Image Quality Assessment via Physical Factor Measurement**
(IEEE Transactions on Multimedia, under review)

PhysIQA is a blind image quality assessment (BIQA) model whose score is, by construction, a monotone and separable
fusion of content-masked impairments measured in physical units, plus a bounded residual:

```
z(x) = b + r(x) - sum_k I_k(x),     I_k(x) = sum_p m(p) w_k(p) psi_k( theta_k(p) / s_k ),     Q(x) = g(z(x))
```

`theta_k(p) >= 0` is a spatial field of factor `k` in physical units (clean value 0), `psi_k` is non-decreasing with
`psi_k(0) = 0`, `w_k(p) >= 0` is content masking, `m` is a pooling distribution, `|r| <= 0.5` and `g` is strictly
increasing. Every constraint is enforced by the parameterisation, so each contribution `I_k` is an exact counterfactual
(setting `theta_k := 0` raises `z` by exactly `I_k`) and an exact Shapley value of `z`; the exact Shapley values of `Q`
are computed with `2^K` scalar evaluations of `g`. Exposure, contrast and saturation are measured by a signed
photometric module (analytic coordinates of the raw image relative to a learned content reference), and a
dominant-factor loss trains the largest contribution to name the cause of a single image.

## Physical factors

| # | Factor | Unit of `theta_k` | Scale `s_k` |
|---|---|---|---|
| 1 | `noise` | Gaussian noise standard deviation, 8-bit grey levels | 25 |
| 2 | `blur` | Gaussian PSF sigma, pixels at 512x384 | 2 |
| 3 | `compression` | JPEG quality deficit, 100 - Q | 50 |
| 4 | `under` | under-exposure, stops (-log2 gain) | 1 |
| 5 | `over` | over-exposure, stops (log2 gain) | 1 |
| 6 | `contrast` | contrast change abs(log2 c), stops | 1 |
| 7 | `saturation` | saturation change abs(log2 s) | 1 |
| 8 | `pixelate` | pixelation, log2(block size in px) | 2 |
| 9 | `sharpen` | over-sharpening, unsharp-mask gain | 2 |
| 10 | `color_shift` | colour channel displacement, px | 8 |

Factors 1-3 and 8-10 come from the convolutional factor head (with a raw-image statistics branch); factors 4-7 come
from the signed photometric module. The definitions are in `physiqa/model.py` (`FACTOR_SPECS`) and the synthetic
renderer that produces exact targets is `physiqa/data.py` (`render`).

## Repository layout

```
physiqa/         model (factor heads, photometric module, monotone fusion, Shapley values), datasets and renderer,
                 losses (MOS, KADID factor, synthetic, paired, dominant-factor L_dom), config, explanations
configs/         koniq_v13.yaml, koniq_v14b.yaml (main model), kadid.yaml, kadid_blackbox.yaml
train.py         training (config driven, resumable)
eval.py          full evaluation of a checkpoint (accuracy, residual share, faithfulness F1-F3, attribution maps)
explain.py       per-image explanation with a trained checkpoint
splits/          reference-disjoint KADID-10k splits (10 seeds) and the 10 standard KonIQ-10k splits
scripts/         dataset download, split creation, multi-split runner, Slurm examples, summary over splits
analysis/        scripts behind the paper's analyses (cross-dataset, MRI, acoustic microscopy, real captures,
                 Basler camera, restoration benchmark, feature space, complexity) and figure scripts
baselines/       TOPIQ-NR retrained on our exact KADID-10k splits
tests/           numerical checks of the by-construction guarantees and a CPU smoke test
legacy/          earlier model versions' configs and exploratory scripts, kept for reference
```

## Installation

Python 3.10 and PyTorch 2.x were used (tested with torch 2.9.1, torchvision 0.24.1, timm 1.0.19).

```bash
git clone https://github.com/nhannt69/PhysIQA.git
cd PhysIQA
pip install -r requirements.txt
python tests/test_model.py        # by-construction guarantees in float64 (CPU)
python tests/test_smoke.py        # main configuration: shapes, finiteness, Shapley efficiency, one training step
```

All commands below are run from the repository root. The analysis scripts are modules: `python -m analysis.<name>`.

## Data preparation

Default locations are under `datasets/` in the repository; set `PHYSIQA_DATA_ROOT` to use another folder, or point
to each dataset with the variables below. Checkpoints go to `checkpoints/` (`PHYSIQA_CKPT_DIR`) and analysis outputs
to `results/` (`PHYSIQA_RESULTS_DIR`).

```
datasets/
  kadid10k/images/*.png, kadid10k/dmos.csv                         PHYSIQA_KADID_ROOT
  koniq10k/koniq10k/512x384/*.jpg                                   PHYSIQA_KONIQ_IMG_DIR
  koniq10k/koniq10k/koniq10k_scores_and_distributions.csv           PHYSIQA_KONIQ_SCORES
  iqa/   (TID2013, CSIQ, LIVE, LIVE Challenge, SPAQ, KonIQ++ for cross-dataset tests)   PHYSIQA_IQA_ROOT
```

* **KADID-10k** and **KonIQ-10k**: `bash scripts/download_datasets.sh` downloads both from the IQA-PyTorch dataset
  mirror and prints the matching `export` line. KADID-10k images can also be fetched from OSF with
  `python scripts/download_kadid.py`. `dmos.csv` and `koniq10k_scores_and_distributions.csv` are part of the official
  releases. KonIQ-10k images are resized to 512x384 on load.
* **Splits** are included. KADID-10k uses ten reference-disjoint 80/20 splits (`splits/kadid_ref8020_seed{0..9}.csv`,
  regenerate with `python scripts/make_kadid_splits.py`); five training references are held out for validation.
  KonIQ-10k uses the ten standard 80/20 splits of IQA-PyTorch (`splits/koniq_splits.csv`, columns `seed01`..`seed10`;
  their `val` fold is our test fold), and 6% of the training fold is held out for validation.
* **Cross-dataset sets** (TID2013, CSIQ, LIVE, LIVE Challenge, SPAQ, KonIQ++): extract the IQA-PyTorch mirror folders
  and their `meta_info_*.csv` files under `datasets/iqa/`; images are found by file name
  (`python -m analysis.xeval --run <run> --sets tid2013 csiq live livec spaq koniqpp`).
* The out-of-domain analyses (MR-ART brain MRI, acoustic microscopy, real captures, Basler camera, restoration outputs)
  read their data from the paths given on the command line or under `datasets/`; see each script's docstring.
  The restoration benchmark (`analysis/restoration/`) reads test sets and restorer outputs from external repositories
  given by `PROMPTIR_ROOT`, `WAFIR_ROOT` and `ESRGAN_ROOT`; the acoustic-microscopy test uses `PHYSIQA_SAM_ROOT`.

## Training

The main model is trained on KonIQ-10k with auxiliary KADID-10k batches (v13, 15 epochs) and then fine-tuned for five
epochs with the dominant-factor loss `L_dom = mean_{j != k*} relu(0.02 - (I_k* - I_j))` (v14b). Batches contain 16 MOS
images, 8 synthetic renderings and 8 paired renderings on KonIQ-10k training bases; the backbone is ImageNet-pretrained
ConvNeXt-T at 512x384, AdamW with learning rates 2e-5 (backbone) and 2e-4 (heads), cosine decay.

```bash
# v13 on KonIQ-10k split 1
python train.py --config configs/koniq_v13.yaml
# v14b (main model): 5 epochs from the v13 checkpoint of the same split
python train.py --config configs/koniq_v14b.yaml

# another split, e.g. split 2
python train.py --config configs/koniq_v13.yaml --set run=koniq_v13_s02 data.koniq_split_col=seed02 \
    synth.pair_split_col=seed02 train.seed=2
python train.py --config configs/koniq_v14b.yaml --set run=koniq_v14bft_s02 data.koniq_split_col=seed02 \
    synth.pair_split_col=seed02 train.seed=2 train.init_from=checkpoints/koniq_v13_s02/last.pt

# KADID-10k, reference-disjoint split 0 (seeds 0..9), and the same-backbone black-box control
python train.py --config configs/kadid.yaml --set run=kadid_cnx_s0 data.seed=0 train.seed=0
python train.py --config configs/kadid_blackbox.yaml --set run=kadid_bb_s0 data.seed=0 train.seed=0

# all splits sequentially, with evaluation and a median summary
bash scripts/run_splits.sh koniq 1 10
bash scripts/run_splits.sh kadid 0 9
```

Every run writes `checkpoints/<run>/{last.pt,best.pt,log.csv,config.yaml}`; `--resume` continues an interrupted run.
Slurm examples are in `scripts/slurm/`. Any config entry can be overridden with `--set key.sub=value`.

## Evaluation

```bash
python eval.py --run koniq_v14bft_s01 --which last          # writes checkpoints/<run>/eval_last/
python scripts/summarize.py --prefix koniq_v14bft_s         # median / mean over splits
python -m analysis.xeval --run koniq_v14bft_s01 --sets livec spaq   # cross-dataset
bash scripts/eval_all.sh koniq_v14bft_s01                   # out-of-domain suite
```

`eval.py` reports SRCC / PLCC, the residual share `Var(r)/Var(z)`, the mean impairment and Shapley value per factor,
the exact-attribution error on real outputs, and the faithfulness tests (F1 reference deletion, F2 synthetic
single-factor deletion, F3 spatial pointing), together with attribution maps.

## Per-image explanation

```bash
python explain.py --ckpt checkpoints/koniq_v14bft_s01/last.pt --images kadid10k/images/I01_11_05.png
```

Example output of the main model for a KADID-10k image with white noise (level 5):

```
Q = 0.2121   (all factors clean: 0.6430)
factor           value  unit                                          I_k  Shapley(Q)
noise           23.642  Gaussian noise sigma [8-bit grey levels]   0.5052     -0.3506
sharpen          0.075  over-sharpening unsharp-mask gain          0.0410     -0.0268
compression      1.616  JPEG quality deficit 100-Q                 0.0387     -0.0253
...
residual r = -0.2531
dominant factor: noise
```

The Q-domain Shapley values sum to `Q - g(b + r)` and the z-domain contributions `-I_k` sum to `z - (b + r)`.
In Python:

```python
import torch
from explain import load_checkpoint
from physiqa.data import load_rgb, to_tensor
from physiqa.explain import explain

model = load_checkpoint("checkpoints/koniq_v14bft_s01/last.pt")
x = to_tensor(load_rgb("photo.jpg", size=(512, 384)))[None]
with torch.no_grad():
    out = model(x)                     # q, z, r, theta, w, m, amap (A_k(p)), imp (I_k)
ex = explain(model, out)               # shapley_q, contrib_z, baseline_q, theta_bar (physical units)
cf = model.counterfactual(out, clean=[model.factors.index("noise")])   # score with noise removed
```

## Pretrained weights

Pretrained weights for the main model (v14b, KonIQ-10k split 1) and the KADID-10k models will be released with the
paper. No weights are stored in this repository.

## Citation

```bibtex
@article{physiqa,
  title   = {PhysIQA: Degradation-Aware and Interpretable Blind Image Quality Assessment via Physical Factor Measurement},
  author  = {Anonymous},
  journal = {IEEE Transactions on Multimedia},
  note    = {under review},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`). The datasets are not distributed here and keep their own licenses.
