#!/usr/bin/env bash
# Train and evaluate PhysIQA on a range of splits sequentially (one GPU), then summarise.
#   bash scripts/run_splits.sh kadid 0 9      (configs/kadid.yaml, reference-disjoint KADID-10k seeds 0..9)
#   bash scripts/run_splits.sh koniq 1 10     (configs/koniq_v13.yaml + configs/koniq_v14b.yaml, KonIQ-10k seed01..seed10)
# Finished runs (marker file EVAL_DONE in the run folder) are skipped, interrupted runs are resumed.
set -uo pipefail
cd "$(dirname "$0")/.."
DS=$1; A=$2; B=$3; CK=${PHYSIQA_CKPT_DIR:-checkpoints}
mkdir -p "$CK" logs
for i in $(seq "$A" "$B"); do
  if [ "$DS" = kadid ]; then
    r=kadid_cnx_s$i
    [ -f "$CK/$r/EVAL_DONE" ] && continue
    python -u train.py --config configs/kadid.yaml --set run=$r data.seed=$i train.seed=$i --resume >> logs/$r.txt 2>&1 && \
    python -u eval.py --run $r --which last --n_maps 16 --n_synth_refs 16 >> logs/${r}_eval.txt 2>&1 && touch "$CK/$r/EVAL_DONE"
  else
    s=$(printf "%02d" "$i"); r=koniq_v14bft_s$s
    [ -f "$CK/$r/EVAL_DONE" ] && continue
    python -u train.py --config configs/koniq_v13.yaml --set run=koniq_v13_s$s data.koniq_split_col=seed$s \
        synth.pair_split_col=seed$s train.seed=$i --resume >> logs/koniq_v13_s$s.txt 2>&1 && \
    python -u train.py --config configs/koniq_v14b.yaml --set run=$r data.koniq_split_col=seed$s synth.pair_split_col=seed$s \
        train.seed=$i train.init_from=$CK/koniq_v13_s$s/last.pt --resume >> logs/$r.txt 2>&1 && \
    python -u eval.py --run $r --which last >> logs/${r}_eval.txt 2>&1 && touch "$CK/$r/EVAL_DONE"
  fi
done
P=$([ "$DS" = kadid ] && echo kadid_cnx_s || echo koniq_v14bft_s)
python scripts/summarize.py --prefix $P > logs/summary_$DS.txt 2>&1
