#!/usr/bin/env bash
# The shared list starts in each container as soon as the old list has let go of it. Usage: start6.sh <output of the old list>
SP="<scratch>"
OLD=$1
for k in 1 2 3; do
  ( until grep -qE "tdgh-g$k: (stopped by|no more runs)" "$OLD"; do sleep 10; done
    sleep 5
    bash "$SP/bld/gz_batch6.sh" "$SP/bld/jobs6.txt" tdgh-g$k ) &
done
wait
echo "$(date +%T) all three workers are done"
