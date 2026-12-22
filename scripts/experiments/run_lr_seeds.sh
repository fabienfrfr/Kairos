#!/usr/bin/env bash
# Table 14: 30-step runs, 3 learning rates x 2 seeds. Rerun to continue (finished runs are skipped).
set -e
OUT=docs/experiments/results/lr_seeds
mkdir -p "$OUT"
for lr in 0.001 0.003 0.008; do
  for seed in 0 1; do
    f="$OUT/lr${lr}_seed${seed}.json"
    [ -f "$f" ] && continue
    python scripts/experiments/check_pretraining_readiness.py train --source hf --spec configs/pretrain_real.yaml \
      --max-per-modality 10 --batch-size 4 --lr "$lr" --seed "$seed" \
      --run-dir "${WORK:-/tmp/lr_seeds}/lr${lr}_seed${seed}" --out "$f"
    echo "done $lr $seed"
    [ -n "$ONE" ] && exit 0
  done
done
