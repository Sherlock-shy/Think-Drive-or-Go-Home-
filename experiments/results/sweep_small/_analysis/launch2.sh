#!/usr/bin/env bash
# Round 2: 10k episodes + energy cost 1/Wh, with home_no_object -4 (user's idea) or shield -2. Seeds 0-2.
S="experiments/results/sweep_small/_analysis"
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
mkdir -p "$S/logs"
for cfg in home4 shield2; do
  for seed in 0 1 2; do
    name="10k_${cfg}_seed${seed}"
    "$PY" -m experiments.train_dqn --config "$S/cfg_${cfg}.json" --battery small --seed "$seed" \
      --episodes 10000 --out "experiments/results/sweep_small/$name" > "$S/logs/$name.log" 2>&1 &
  done
done
wait
echo "round 2 finished at $(date +%H:%M:%S)"
