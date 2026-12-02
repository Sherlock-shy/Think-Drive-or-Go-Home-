#!/usr/bin/env bash
# Batch 2: the frozen recipe (= batch-1 arm huber10, cfg_huber10.json), seeds 3-7 (seeds 0-2 are reused:
# training is bit-deterministic per seed). Small battery, 20,000 episodes.
B="experiments/results/sweep_small/_analysis"
cd "$(dirname "$0")/../../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
mkdir -p "$B/batch2/logs"
for seed in 3 4 5 6 7; do
  name="huber10_seed${seed}"
  "$PY" -m experiments.train_dqn --config "$B/batch1/cfg_huber10.json" --battery small --seed "$seed" \
    --out "experiments/results/sweep_small/$name" > "$B/batch2/logs/$name.log" 2>&1 &
done
wait
echo "batch 2 finished at $(date +%H:%M:%S)"
