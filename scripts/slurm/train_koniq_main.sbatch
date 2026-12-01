#!/bin/bash
# Example Slurm job: main model (v13 then v14b fine-tuning) on one KonIQ-10k split.
#   sbatch --export=ALL,SPLIT=01 scripts/slurm/train_koniq_main.sbatch
# Edit the partition / resources for your cluster. Set PHYSIQA_DATA_ROOT (or the per-dataset variables) and
# PHYSIQA_CKPT_DIR before submitting, and activate the Python environment in the marked line.
#SBATCH --job-name=physiqa-koniq
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# source <your conda / venv activation>
S=${SPLIT:-01}; SEED=$((10#$S)); CK=${PHYSIQA_CKPT_DIR:-checkpoints}
mkdir -p logs
python -u train.py --config configs/koniq_v13.yaml --set run=koniq_v13_s$S data.koniq_split_col=seed$S \
    synth.pair_split_col=seed$S train.seed=$SEED --resume >> logs/koniq_v13_s$S.txt 2>&1
python -u train.py --config configs/koniq_v14b.yaml --set run=koniq_v14bft_s$S data.koniq_split_col=seed$S \
    synth.pair_split_col=seed$S train.seed=$SEED train.init_from=$CK/koniq_v13_s$S/last.pt --resume >> logs/koniq_v14bft_s$S.txt 2>&1
python -u eval.py --run koniq_v14bft_s$S --which last >> logs/koniq_v14bft_s${S}_eval.txt 2>&1
