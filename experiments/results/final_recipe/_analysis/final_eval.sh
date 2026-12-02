#!/usr/bin/env bash
# After run_all.sh: shared-valid selection + rule-buffer tuning -> pick -> ONE fresh-map scoring -> verdicts.
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
A="experiments/results/final_recipe/_analysis"
E="experiments/results/sweep_small/_analysis/eval_ckpts.py"
set -e
"$PY" "$A/select_final.py" valid_spec "$A/spec_valid.json"
"$PY" "$E" "$A/spec_valid.json" 300 0 "$A/eval_valid300.json" valid > "$A/eval_valid300.txt" 2>&1
"$PY" "$A/select_final.py" pick "$A/eval_valid300.json" "$A/spec_fresh.json" > "$A/selection.txt" 2>&1
echo "selection done at $(date +%H:%M:%S)"
"$PY" "$E" "$A/spec_fresh.json" 3000 1000 "$A/eval_fresh3000.json" test > "$A/eval_fresh3000.txt" 2>&1
echo "fresh scoring done at $(date +%H:%M:%S)"
"$PY" "$A/verdict_all.py" "$A/eval_fresh3000.json" > "$A/verdict_all.txt" 2>&1
echo "verdicts written at $(date +%H:%M:%S)"
