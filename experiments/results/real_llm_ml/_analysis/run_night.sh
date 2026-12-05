#!/usr/bin/env bash
# Measured-LLM networks for the medium and large battery: train, choose, test once (4 Dec, written by Claude).
# Plan: REPORT_NOTES.md, section 4. Everything runs at the lowest priority. Argument: latest start, HH:MM.
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 EVAL_WORKERS=5
PY=<conda-env>/python.exe
A=experiments/results/real_llm_ml/_analysis
E=experiments/results/sweep_small/_analysis/eval_ckpts.py
CKC="<scratch>/bat"
low() { "$PY" -s -c 'import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:], creationflags=0x40).returncode)' "$PY" -s "$@"; }
set -e
"$PY" -s $A/train_ml.py "${1:-02:00}" 4
low $A/select_ml.py valid_spec $A/spec_valid.json
low $E $A/spec_valid.json 300 0 $A/eval_valid300.json valid > $A/eval_valid300.txt 2>&1
low $A/select_ml.py pick $A/eval_valid300.json $A/spec_test.json "$CKC" > $A/selection.txt 2>&1
echo "$(date +%T) networks chosen"; grep "for Gazebo" $A/selection.txt
low $E $A/spec_test.json 3000 7000 $A/eval_test3000.json test > $A/eval_test3000.txt 2>&1
low $A/table_ml.py $A/eval_test3000.json > $A/table_ml.txt 2>&1
echo "$(date +%T) test done"; cat $A/table_ml.txt
