#!/usr/bin/env bash
# The measured-LLM small-battery runs (plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the small battery").
# Frozen recipe (experiments/configs/dqn_sim2d.json at 274e0a1) + the five measured LLM settings = cfg_real_llm.json.
# Seeds 0-7, 8 at a time. Output: experiments/results/real_llm_small/small_real_seed<k>.
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
F="experiments/results/real_llm_small"
PY="${PY:-python}"
mkdir -p "$F/_analysis/logs"
run_one() {
  seed="$1"; name="small_real_seed$seed"
  "$PY" -m experiments.train_dqn --config "$F/_analysis/cfg_real_llm.json" --battery small \
    --seed "$seed" --out "$F/$name" > "$F/_analysis/logs/$name.log" 2>&1
  rc=$?
  echo "$(date +%H:%M:%S) done $name (exit $rc)"
}
export -f run_one
export F PY
echo "started at $(date +%H:%M:%S)"
printf '%s\n' 0 1 2 3 4 5 6 7 | xargs -P 8 -I{} bash -c 'run_one {}'
echo "all runs finished at $(date +%H:%M:%S)"
