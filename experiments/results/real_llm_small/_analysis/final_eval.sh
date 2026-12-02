#!/usr/bin/env bash
# After run_all.sh: shared-valid selection + rule-buffer tuning in the measured world -> pick -> ONE fresh-map
# scoring (seed-0 test maps 7000-9999, both worlds) -> verdicts.
# Plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the small battery" (written before any run).
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
A="experiments/results/real_llm_small/_analysis"
E="experiments/results/sweep_small/_analysis/eval_ckpts.py"
set -e
"$PY" "$A/select_real.py" valid_spec "$A/spec_valid.json"
"$PY" "$E" "$A/spec_valid.json" 300 0 "$A/eval_valid300.json" valid > "$A/eval_valid300.txt" 2>&1
"$PY" "$A/select_real.py" pick "$A/eval_valid300.json" "$A/spec_fresh.json" > "$A/selection.txt" 2>&1
echo "selection done at $(date +%H:%M:%S)"
"$PY" "$E" "$A/spec_fresh.json" 3000 7000 "$A/eval_fresh3000.json" test > "$A/eval_fresh3000.txt" 2>&1
echo "fresh scoring done at $(date +%H:%M:%S)"
"$PY" "$A/verdict_real.py" "$A/eval_fresh3000.json" "$A/selection.json" > "$A/verdict_real.txt" 2>&1
echo "verdicts written at $(date +%H:%M:%S)"
