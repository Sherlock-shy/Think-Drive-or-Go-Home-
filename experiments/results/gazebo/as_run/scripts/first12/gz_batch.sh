#!/usr/bin/env bash
# Several Gazebo runs, one after the other. Usage: gz_batch.sh <list file> ; the list has one "label run x y" per line.
# Prints one line per run. A run that never started (exit 1-4) is tried once more. A file named STOP_BATCH in the
# scratchpad ends the batch after the current run.
SP="<scratch>"
KEEP="<repo>/experiments/results/gazebo_runs"   # git-ignored, unlike the scratchpad it stays
rm -f "$SP/STOP_BATCH"; mkdir -p "$KEEP"
while read -r label run x y; do
  [ -z "$label" ] && continue
  for try in 1 2; do
    bash "$SP/gz_run2.sh" "$label" "$run" "$x" "$y" > "$SP/overnight/$label.console.txt" 2>&1 < /dev/null
    code=$?
    [ $code = 0 ] && break
    echo "$(date +%T) $label: did not start properly (exit $code), try $try: $(tail -1 "$SP/overnight/$label.console.txt" | cut -c1-120)"
    mv "$SP/run_$label" "$SP/run_${label}_failed$try" 2>/dev/null; sleep 10
  done
  [ $code = 0 ] || continue
  mkdir -p "$KEEP/$label"
  cp "$SP/run_$label"/{gazebo_episodes.csv,progress.txt,params.txt,overlay.diff,bag_llm.txt,extract.pkl,map.pgm,map.yaml,tdgh_nodes.log} "$KEEP/$label/" 2>/dev/null
  [ -f "$SP/run_$label/gazebo_episodes.csv" ] || { echo "$(date +%T) $label: NO RESULT ROW, $(tail -1 "$SP/run_$label/progress.txt" | cut -c1-100)"; continue; }
  tail -1 "$SP/run_$label/gazebo_episodes.csv" | awk -F, -v l="$label" -v t="$(date +%T)" '{printf "%s %s: %s, %s decisions, %s LLM questions, %s s\n", t, l, $7, $9, $10, $16}'
  [ -e "$SP/STOP_BATCH" ] && { echo "stopped by STOP_BATCH"; break; }
done < "$1"
echo "batch finished $(date +%T)"
