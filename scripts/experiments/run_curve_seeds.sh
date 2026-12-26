#!/usr/bin/env bash
# Figure 4 / table 15: 400 steps, batch 4, lr 8e-3, seeds 0 1 2. Rerun until it prints "all seeds done".
for s in 0 1 2; do
  f=docs/experiments/results/learning_curves/learning_curves_real_seed$s.json
  if [ -f "$f" ] && grep -q '"complete": true' "$f"; then continue; fi
  python scripts/experiments/learning_curves.py run --seed $s --eval-every 25 --budget-s "${BUDGET:-240}" \
    --work "${WORK:-/tmp/curves}/seed$s" --out "$f"
  exit $?
done
echo "all seeds done"
