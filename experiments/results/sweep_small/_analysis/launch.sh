#!/usr/bin/env bash
# 2 x 2 sweep on the small battery: {4000, 10000} episodes x {no energy cost, 1 per Wh} x seeds 0-2.
S="experiments/results/sweep_small/_analysis"
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
mkdir -p "$S/logs"
for eps in 4000 10000; do
  for cfg in base energy; do
    for seed in 0 1 2; do
      name="$((eps / 1000))k_${cfg}_seed${seed}"
      "$PY" -m experiments.train_dqn --config "$S/cfg_${cfg}.json" --battery small --seed "$seed" \
        --episodes "$eps" --out "experiments/results/sweep_small/$name" > "$S/logs/$name.log" 2>&1 &
    done
  done
done
wait
echo "all runs finished at $(date +%H:%M:%S)"
grep -h "final eval" "$S"/logs/*.log | head -20
