#!/usr/bin/env bash
# One list for both kinds of Gazebo runs: in the house (gz_run4.sh) and in buildings of the 2D simulator (gz_run5.sh).
# Usage: gz_batch6.sh <list file> <container>. Lines: "house label run x y battery" or "building label run map battery".
# Several copies can share the list, each in its own container. The file STOP6 ends it after the current run.
SP="<scratch>"
R="<repo>/experiments/results/gazebo_runs"   # git-ignored
Q=$1; CONT=$2; mkdir -p "$R/battery" "$R/buildings" "$SP/bat/console" "$SP/bld/console"
take() { while ! mkdir "$Q.lock" 2>/dev/null; do sleep 0.3; done
  n=$(( $(cat "$Q.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$Q.n"; rmdir "$Q.lock"; sed -n "${n}p" "$Q"; }
while :; do
  [ -e "$SP/bld/STOP6" ] && { echo "$(date +%T) $CONT: stopped by STOP6"; break; }
  read -r kind label rest <<< "$(take)"
  [ -z "$label" ] && break
  case $kind in
    house) SCRIPT="$SP/bat/gz_run4.sh"; KEEP="$R/battery"; CONSOLE="$SP/bat/console/$label.txt" ;;
    building) SCRIPT="$SP/bld/gz_run5.sh"; KEEP="$R/buildings"; CONSOLE="$SP/bld/console/$label.txt" ;;
    *) echo "$(date +%T) unknown line: $kind $label"; continue ;;
  esac
  [ -e "$SP/run_$label" ] && mv "$SP/run_$label" "$SP/run_${label}_old_$(date +%s)"   # a leftover must not pass for a result
  for try in 1 2; do
    bash "$SCRIPT" "$label" $rest "$CONT" > "$CONSOLE" 2>&1 < /dev/null
    code=$?; [ $code = 0 ] && break
    echo "$(date +%T) $CONT $label: did not start properly (exit $code), try $try: $(tail -1 "$CONSOLE" | cut -c1-120)"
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
