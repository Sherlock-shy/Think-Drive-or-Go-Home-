#!/usr/bin/env bash
# Batch 1 (reviewers' plan): 5 configs x seeds 0-2 = 15 runs, small battery. Configs in this folder.
B="experiments/results/sweep_small/_analysis/batch1"
cd "$(dirname "$0")/../../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
mkdir -p "$B/logs"
for cfg in huber10 huber10_stable reward_x0.1 huber10_no_energy huber10_home4; do
  for seed in 0 1 2; do
    name="${cfg}_seed${seed}"
    "$PY" -m experiments.train_dqn --config "$B/cfg_${cfg}.json" --battery small --seed "$seed" \
      --out "experiments/results/sweep_small/$name" > "$B/logs/$name.log" 2>&1 &
  done
done
wait
echo "batch 1 finished at $(date +%H:%M:%S)"
grep -h "final eval" "$B"/logs/*.log
