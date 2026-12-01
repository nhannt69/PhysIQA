#!/bin/bash
# Example Slurm job: PhysIQA on one reference-disjoint KADID-10k split (seed 0..9), followed by the full evaluation.
#   sbatch --export=ALL,SEED=3 scripts/slurm/train_kadid.sbatch
#SBATCH --job-name=physiqa-kadid
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# source <your conda / venv activation>
S=${SEED:-0}; R=kadid_cnx_s$S
mkdir -p logs
python -u train.py --config configs/kadid.yaml --set run=$R data.seed=$S train.seed=$S --resume >> logs/$R.txt 2>&1
python -u eval.py --run $R --which last --n_maps 16 --n_synth_refs 16 >> logs/${R}_eval.txt 2>&1
