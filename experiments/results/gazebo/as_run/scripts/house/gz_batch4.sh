#!/usr/bin/env bash
# Gazebo runs from one shared list, several at once: every copy of this script works in its own container.
# Usage: gz_batch4.sh <list file> <container>. One "label run x y battery" per line. STOP_BATCH4 ends it after the current run.
SP="<scratch>"
KEEP="<repo>/experiments/results/gazebo_runs/battery"   # git-ignored
Q=$1; CONT=$2; mkdir -p "$KEEP" "$SP/bat/console"
take() { while ! mkdir "$Q.lock" 2>/dev/null; do sleep 0.3; done
  n=$(( $(cat "$Q.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$Q.n"; rmdir "$Q.lock"; sed -n "${n}p" "$Q"; }
while :; do
  [ -e "$SP/bat/STOP_BATCH4" ] && { echo "$(date +%T) $CONT: stopped by STOP_BATCH4"; break; }
  read -r label run x y batt <<< "$(take)"
  [ -z "$label" ] && break
  [ -e "$SP/run_$label" ] && mv "$SP/run_$label" "$SP/run_${label}_old_$(date +%s)"   # a leftover must not pass for a result
  for try in 1 2; do
    bash "$SP/bat/gz_run4.sh" "$label" "$run" "$x" "$y" "$batt" "$CONT" > "$SP/bat/console/$label.txt" 2>&1 < /dev/null
    code=$?; [ $code = 0 ] && break
    echo "$(date +%T) $CONT $label: did not start properly (exit $code), try $try: $(tail -1 "$SP/bat/console/$label.txt" | cut -c1-120)"
    mv "$SP/run_$label" "$SP/run_${label}_failed$try" 2>/dev/null; sleep 10
  done
  [ $code = 0 ] || continue
  mkdir -p "$KEEP/$label"
  cp "$SP/run_$label"/{gazebo_episodes.csv,progress.txt,params.txt,overlay.diff,bag_llm.txt,extract.pkl,map.pgm,map.yaml,tdgh_nodes.log} "$KEEP/$label/" 2>/dev/null
  echo "$CONT" > "$KEEP/$label/container.txt"
  [ -f "$SP/run_$label/gazebo_episodes.csv" ] || { echo "$(date +%T) $CONT $label: NO RESULT ROW, $(tail -1 "$SP/run_$label/progress.txt" | cut -c1-100)"; continue; }
  tail -1 "$SP/run_$label/gazebo_episodes.csv" | awk -F, -v l="$label" -v t="$(date +%T)" '{printf "%s %s: %s, %s decisions, %s LLM questions, %s s\n", t, l, $7, $9, $10, $16}'
done
echo "$(date +%T) $CONT: no more runs"
