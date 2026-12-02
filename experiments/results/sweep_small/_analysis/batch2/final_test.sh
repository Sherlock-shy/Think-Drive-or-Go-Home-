#!/usr/bin/env bash
# The pre-registered final small-battery test (REPORT_NOTES.md section 4, written 19:15 on 26 Nov):
# shared-valid selection -> convergence check -> ONE scoring on seed-0 test maps 1000-3999 -> verdicts.
cd "$(dirname "$0")/../../../../.." || exit 1
export PYTHONNOUSERSITE=1
PY="${PY:-python}"
B="experiments/results/sweep_small/_analysis/batch2"
E="experiments/results/sweep_small/_analysis/eval_ckpts.py"
set -e
"$PY" "$B/select_batch2.py" spec "$B/spec_valid_sel.json"
"$PY" "$E" "$B/spec_valid_sel.json" 300 0 "$B/eval_valid_sel300.json" valid > "$B/eval_valid_sel300.txt" 2>&1
"$PY" "$B/select_batch2.py" pick "$B/eval_valid_sel300.json" "$B/spec_fresh.json" > "$B/selection.txt" 2>&1
echo "selection done at $(date +%H:%M:%S)"
"$PY" "$E" "$B/spec_fresh.json" 3000 1000 "$B/eval_fresh3000.json" test > "$B/eval_fresh3000.txt" 2>&1
echo "fresh scoring done at $(date +%H:%M:%S)"
"$PY" "$B/verdict.py" "$B/eval_fresh3000.json" > "$B/verdict.txt" 2>&1
echo "verdicts written at $(date +%H:%M:%S)"
