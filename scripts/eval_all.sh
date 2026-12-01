#!/usr/bin/env bash
# Out-of-domain evaluation suite for one checkpoint (paper Sec. "Analysis"); writes a compact summary.
#   bash scripts/eval_all.sh koniq_v14bft_s01
# Needs $PHYSIQA_CKPT_DIR/<run>/last.pt and the datasets under $PHYSIQA_DATA_ROOT (see README, "Analysis data").
set -u
RUN=$1
cd "$(dirname "$0")/.."
DATA=${PHYSIQA_DATA_ROOT:-datasets}; OUT=${PHYSIQA_RESULTS_DIR:-results}/eval_all; mkdir -p "$OUT"; S=$OUT/$RUN.txt
PY=${PYTHON:-python}
echo "== $RUN $(date)" > "$S"
echo "-- single-image / paired diagnosis on real captures (excess rule, KADID-chosen calibration)" >> "$S"
$PY -m analysis.calib_eval --run "$RUN" --alpha 0.5 --manifests manifest_real.csv manifest_sidd.csv manifest_realblur.csv 2>&1 | grep -v -i warn | tail -12 >> "$S"
echo "-- MR-ART (37 subjects)" >> "$S"
$PY -m analysis.mri_eval --run "$RUN" --root "$DATA/physiqa_domain/raw/MRART" 2>&1 | grep -E "Spearman| Q |motion level" >> "$S"
echo "-- SAMTest18 (real acoustic noise, no reference)" >> "$S"
$PY -m analysis.sam_eval --run "$RUN" 2>&1 | grep -E "PhysIQA|cause vs" >> "$S"
echo "-- Jacobian specificity on KonIQ-10k LQ/HQ" >> "$S"
$PY -m analysis.jacobian_check --run "$RUN" --n 60 2>&1 | grep "mean specificity" | cut -c1-40 >> "$S"
echo "-- KonIQ-10k test (split 1): diagnosis histogram + SRCC" >> "$S"
$PY -m analysis.koniq_diag --run "$RUN" 2>&1 | grep -v -i warn | tail -2 >> "$S"
cat "$S"
