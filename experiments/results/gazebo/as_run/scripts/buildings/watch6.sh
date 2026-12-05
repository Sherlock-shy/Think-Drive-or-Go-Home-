#!/usr/bin/env bash
# Night watch for the battery-size runs (4 Dec). Ends, and so wakes Claude, only if something needs a look:
#   - 3 or more starts failed within 10 minutes (Docker down, for example): it also stops the list, so that no run is used up
#   - no new result for 100 minutes
#   - the list is finished
# Usage: watch_night.sh <output file of the batch>
SP="<scratch>"
OUT=$1
results() { grep -cE "decisions, [0-9]+ LLM questions|NO RESULT ROW" "$OUT"; }
failed() { grep -c "did not start properly" "$OUT"; }
last=$(results); last_t=$(date +%s)
f0=$(failed); f_t=$(date +%s)
while :; do
  sleep 60
  now=$(date +%s)
  grep -q "all three workers are done" "$OUT" && { echo "$(date +%T) the list is finished: $(results) results, $(failed) failed starts"; break; }
  r=$(results); [ "$r" != "$last" ] && { last=$r; last_t=$now; }
  f=$(failed)
  if [ $(( f - f0 )) -ge 3 ]; then
    touch "$SP/bld/STOP6"
    echo "$(date +%T) $(( f - f0 )) starts failed within 10 minutes: the list is stopped"; tail -5 "$OUT"; break
  fi
  [ $(( now - f_t )) -ge 600 ] && { f0=$f; f_t=$now; }
  [ $(( now - last_t )) -ge 6000 ] && { echo "$(date +%T) no new result for 100 minutes ($r so far)"; break; }
done
