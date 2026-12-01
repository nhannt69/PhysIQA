#!/usr/bin/env bash
# Download KADID-10k and KonIQ-10k archives from the IQA-PyTorch (pyiqa) dataset mirror on Hugging Face and lay them
# out as expected by physiqa/data.py. Check each dataset's license before use.
#   bash scripts/download_datasets.sh [target_dir]        (default: $PHYSIQA_DATA_ROOT or ./datasets)
set -euo pipefail
D=${1:-${PHYSIQA_DATA_ROOT:-datasets}}; mkdir -p "$D"; cd "$D"
H=https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main
for f in kadid10k.tgz koniq10k.tgz; do [ -s "$f" ] || wget --tries=3 --timeout=120 "$H/$f" -O "$f"; done
mkdir -p x_kadid x_koniq
[ "$(ls -A x_kadid)" ] || tar xzf kadid10k.tgz -C x_kadid
[ "$(ls -A x_koniq)" ] || tar xzf koniq10k.tgz -C x_koniq
KI=$(find x_kadid -maxdepth 4 -type d -name images | head -1)
mkdir -p kadid10k; [ -e kadid10k/images ] || ln -s "$PWD/$KI" kadid10k/images
KD=$(find x_kadid -maxdepth 4 -name dmos.csv | head -1); [ -n "$KD" ] && cp -n "$KD" kadid10k/dmos.csv
echo "KADID-10k images: $KI ($(ls "$KI" | wc -l) files); dmos.csv: ${KD:-NOT FOUND, copy it from the official release}"
KQ=$(find x_koniq -maxdepth 4 -type d -name 512x384 | head -1); [ -n "$KQ" ] || KQ=$(find x_koniq -maxdepth 4 -type d -name 1024x768 | head -1)
KS=$(find x_koniq -maxdepth 4 -name "koniq10k_scores_and_distributions.csv" | head -1)
echo "KonIQ-10k images: $KQ (resized to 512x384 on load)"
echo "export PHYSIQA_KADID_ROOT=$PWD/kadid10k PHYSIQA_KONIQ_IMG_DIR=$PWD/$KQ PHYSIQA_KONIQ_SCORES=$PWD/${KS:-<path to koniq10k_scores_and_distributions.csv>}"
