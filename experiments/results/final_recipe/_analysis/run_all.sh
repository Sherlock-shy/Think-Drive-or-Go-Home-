#!/usr/bin/env bash
# The remaining runs with the frozen recipe (experiments/configs/dqn_sim2d.json at 274e0a1), 14 at a time.
# Each line of jobs.txt: <run name> <train_dqn arguments>. Output: experiments/results/final_recipe/<run name>.
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
F="experiments/results/final_recipe"
PY="${PY:-python}"
mkdir -p "$F/_analysis/logs"
run_one() {
  name="$1"; shift
  "$PY" -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json "$@" \
    --out "$F/$name" > "$F/_analysis/logs/$name.log" 2>&1
  rc=$?
  echo "$(date +%H:%M:%S) done $name (exit $rc)"
}
export -f run_one
export F PY
tr -d '\r' < "$F/_analysis/jobs.txt" | xargs -P 14 -L 1 bash -c 'run_one "$@"' _
echo "all runs finished at $(date +%H:%M:%S)"
