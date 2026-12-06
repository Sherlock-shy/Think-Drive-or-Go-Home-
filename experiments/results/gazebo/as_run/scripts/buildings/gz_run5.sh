#!/usr/bin/env bash
# Gazebo run (a), (b) or (c) for the report (4 Dec). Written by Claude, from testrun4.sh.
#   (a) rule policy: the MVP (SLAM + frontiers + our A* + battery + rule-based return), never asks the LLM
#   (b) placeholder-trained DQN (sweep_small/huber10_seed3, episode 11000) with the stub LLM (9 s, 0.05 Wh)
#   (c) measured-LLM DQN (real_llm_small/small_real_seed2, episode 12500) with the live llama3.2:3b
# Needs fixes A, B, C, D, G in the repo, the run's tdgh.yaml values (apply_fixes_repo.py yaml <run>) and a
# rebuild: it checks the INSTALLED files first and stops if they are not the run's. Spawn (6.3, 1.0), no Gazebo
# window, our nodes once Nav2 is active, a rosbag, progress each minute. Stops at "episode finished", after 15 min with
# no new decision, or after 60 checks (70 min or so). Everything goes to run_<x>/ here.
# The waffle's 1920x1080, 30 Hz camera (no code of ours reads it) is turned down to 64x48 at 1 Hz during the run: that
# made Gazebo 2.8 times faster on this PC (camera_test.txt). It is put back at the end.
# LIVE_RVIZ=1 also shows live RViz on the noVNC desktop (slower). CHECK_ONLY=1 stops after the checks of step 0.
# Exit codes: 0 the run happened, 1 wrong installed files, 3 Nav2 never became active, 4 something else is running.
# This version: gz_run2.sh <label> <a|b|c> <x> <y>, on the scratch copy of the package in /tmp/ovl.
# gz_run5.sh: the same, in a building of the 2D simulator (5 Dec): <label> <a|b|c> <map number> <battery> <container>
LABEL=$1; RUN=$2; MAP=$3; BATT=$4; CONT=$5
BLD="<scratch>/bld"; J="$BLD/worlds/building_$MAP"
source "$J.env" || { echo "no building $MAP"; exit 2; }
# Battery sizes (evening of 4 Dec): the same code as the 12 runs (a copy of their package), only capacity_wh differs, and
# (b) and (c) load a network that was trained for that battery: (b) with the assumed LLM numbers, (c) with the measured ones.
# The networks of (c) for the medium and large battery were trained on the night of 4 Dec; ckc_*.txt names the chosen ones.
SP0="<scratch>/bat"
case "$BATT" in
  small)  CAP=1.1;  CKB=sweep_small/huber10_seed3/checkpoints/episode_011000.pt; CKC=real_llm_small/small_real_seed2/checkpoints/episode_012500.pt;;
  medium) CAP=1.55; CKB=final_recipe/medium_full_seed4/checkpoints/episode_017500.pt; CKC=$(cat "$SP0/ckc_medium.txt" 2>/dev/null);;
  large)  CAP=2.4;  CKB=final_recipe/large_full_seed1/checkpoints/episode_019500.pt; CKC=$(cat "$SP0/ckc_large.txt" 2>/dev/null);;
  *) echo "battery must be small, medium or large"; exit 2;;
esac
# the medium and large networks of (c) are still being trained when the first runs start: wait for them (6 h at most)
if [ "$RUN" = c ]; then
  for i in $(seq 1 360); do [ -n "$CKC" ] && break; sleep 60; CKC=$(cat "$SP0/ckc_$BATT.txt" 2>/dev/null); done
fi
LIVE_RVIZ=${LIVE_RVIZ:-0}
SDF=/opt/ros/jazzy/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf
CK=/ws/repo/experiments/results
case "$RUN" in
  a) POLICY="policy:=rule"; BACKEND=stub
     WANT="capacity_wh: $CAP|map_area_m2: $AREA|shield_margin_wh: 0.15";;
  b) POLICY="policy:=dqn checkpoint:=$CK/$CKB"; BACKEND=stub
     WANT="capacity_wh: $CAP|map_area_m2: $AREA|shield_margin_wh: 0.15|llm_latency_base_s: 6.0|stub_latency_s: 9.0|stub_energy_wh: 0.05";;
  c) POLICY="policy:=dqn checkpoint:=$CK/$CKC"; BACKEND=live
     WANT="capacity_wh: $CAP|map_area_m2: $AREA|shield_margin_wh: 0.15|llm_latency_base_s: 0.49|llm_latency_per_frontier_s: 0.095";;
  *) echo "usage: gz_run5.sh <label> <a|b|c> <map number> <small|medium|large> <container>"; exit 2;;
esac
export PATH="/c/Program Files/Docker/Docker/resources/bin:$PATH"
export MSYS_NO_PATHCONV=1
cd "<repo>" || exit 1
SP="<scratch>"
OUT="$SP/run_$LABEL"; [ -e "$OUT" ] && OUT="$SP/run_${LABEL}_$(date +%H%M)"
mkdir -p "$OUT"
BASE='source /opt/ros/jazzy/setup.bash && source /ws/repo/ros2_ws/install/setup.bash'
ROS="$BASE && { [ ! -f /tmp/ovl/install/local_setup.bash ] || source /tmp/ovl/install/local_setup.bash; }"
X() { docker exec "$CONT" bash -c "$ROS && $1" < /dev/null; }
XD() { docker exec -d "$CONT" bash -c "$ROS && $1" < /dev/null; }
SPAWN="world:=/tmp/bld/building_$MAP.world x_pose:=$PX y_pose:=$PY"
T=/tmp/run_$LABEL
LOG=$T/tdgh_nodes.log
echo "run $LABEL ($RUN, start $PX $PY) start $(date +%T), output $OUT"
other=$(docker exec "$CONT" bash -c "pgrep -af '[r]os2 launch|[g]z sim|[r]os2 bag' | cut -c1-80; true")
[ -z "$other" ] || { echo "something is already running in the container, stopping: $other"; exit 4; }
rm -rf "$SP/ovl_$LABEL"; cp -r "$SP/ovl_${RUN}1" "$SP/ovl_$LABEL" || exit 1
<conda-env>/python.exe -s "$BLD/set_building.py" "$SP/ovl_$LABEL/tdgh_ros/config/tdgh.yaml" "$J.json" "$CAP" || exit 2
docker exec "$CONT" mkdir -p /tmp/bld && docker cp "$J.world" "$CONT":/tmp/bld/ > /dev/null || exit 2
diff -ru "$SP/ovl_${RUN}1/tdgh_ros" "$SP/ovl_$LABEL/tdgh_ros" > "$OUT/overlay.diff"
docker exec "$CONT" bash -c "rm -rf /tmp/ovl && mkdir -p /tmp/ovl/src"
docker cp "$SP/ovl_$LABEL/tdgh_ros" "$CONT":/tmp/ovl/src/ >/dev/null 2>&1
docker exec "$CONT" bash -c "$BASE && cd /tmp/ovl && colcon build --packages-select tdgh_ros 2>&1 | tail -2"
X "ros2 pkg prefix tdgh_ros"

echo "== 0. checks: the installed files are the run's, nothing else is running"
[ "$RUN" = c ] && [ -z "$CKC" ] && { echo "no network for this battery yet"; exit 2; }
I=/tmp/ovl/install/tdgh_ros
bad=0
IFS='|' read -ra keys <<< "$WANT"
for k in "${keys[@]}"; do
  X "grep -q '^ *$k' $I/share/tdgh_ros/config/tdgh.yaml" || { echo "installed tdgh.yaml lacks '$k'"; bad=1; }
done
X "grep -q 'def free_start' $I/lib/python3.12/site-packages/tdgh_ros/planner_node.py" || { echo "fix A not installed"; bad=1; }
X "grep -q 'max_dock_tries' $I/lib/python3.12/site-packages/tdgh_ros/mission_node.py" || { echo "fixes B/G not installed"; bad=1; }
X "grep -q 'transform_timeout: 3.0' $I/share/tdgh_ros/config/slam_params.yaml" || { echo "fix C not installed"; bad=1; }
[ "$bad" = 0 ] || { echo "stopping: rebuild with the run's yaml first"; exit 1; }
if [ "$RUN" != a ]; then
  ck=${POLICY#*checkpoint:=}
  X "cd /ws/repo && python3 -c 'from core.policies.dqn import DQNPolicy; p = DQNPolicy.from_checkpoint(\"$ck\", device=\"cpu\"); print(\"DQN loads:\", p.n_actions, \"actions, battery_blind =\", p.battery_blind)'" || { echo "DQN does not load; stopping"; exit 1; }
fi
[ "${CHECK_ONLY:-0}" = 1 ] && { echo "checks passed"; rmdir "$OUT"; exit 0; }
X "pkill -9 -f '[r]viz2'; rm -rf $T && mkdir -p $T"
restore_camera() { X "[ ! -f /tmp/waffle_model.sdf.orig ] || cp /tmp/waffle_model.sdf.orig $SDF; [ ! -f /tmp/house_feet.py ] || python3 /tmp/house_feet.py on"; }
trap restore_camera EXIT
X "{ [ -f /tmp/waffle_model.sdf.orig ] || cp $SDF /tmp/waffle_model.sdf.orig; } && sed -i 's#<update_rate>30</update_rate>#<update_rate>1</update_rate>#; s#<width>1920</width>#<width>64</width>#; s#<height>1080</height>#<height>48</height>#' $SDF && echo camera turned down: \$(grep -c '<width>64</width>' $SDF)"

# the two kitchen cafe tables stand on 4 cm high feet the laser cannot see: the robot drove onto one in run c1
# (not here: the house's tables are not in this world)

if [ "$RUN" = c ]; then
  echo "== 1. warm Ollama up"
  docker cp "$SP/warmup.sh" "$CONT":/tmp/warmup.sh >/dev/null && X "sed -i 's/\r$//' /tmp/warmup.sh && bash /tmp/warmup.sh"
  # LiveRanker keeps the model for 5 real minutes only: an empty prompt every 2 min renews it without generating anything
  ( while sleep 120; do curl -s -m 60 http://127.0.0.1:11434/api/generate -d '{"model":"llama3.2:3b","prompt":"","stream":false,"keep_alive":"60m","options":{"num_ctx":4096}}' >/dev/null; done ) & WARM=$!
  trap 'kill $WARM 2>/dev/null; restore_camera' EXIT
fi

echo "== 2. bringup"
XD "ros2 launch tdgh_ros bringup.launch.py tdgh:=false gui:=false rviz:=false $SPAWN > $T/bringup.log 2>&1"
start=$(date +%s); active=0
for i in $(seq 1 48); do
  sleep 5
  if X "timeout 8 ros2 service call /lifecycle_manager_navigation/is_active std_srvs/srv/Trigger 2>/dev/null" | grep -q "success=True"; then
    echo "Nav2 active after $(( $(date +%s) - start )) s wall"; active=1; break
  fi
done
cleanup() {  # SIGINT first (the bag needs it to close), then make sure nothing of this run is left
  X "pkill -INT -f '[r]os2 bag record'; sleep 5; pkill -INT -f '[r]os2 launch'; sleep 12; pkill -9 -f '[g]z sim'; pkill -9 -f '[r]viz2'; pkill -9 -f '[r]os2 launch'; pkill -9 -f '[/]opt/ros/jazzy/lib/'; pkill -9 -f '[i]nstall/tdgh_ros/lib'; sleep 2; pgrep -af '[r]os2 launch|[g]z sim|[r]os2 bag' | cut -c1-80; true"
}
if [ "$active" = 0 ]; then
  echo "Nav2 never became active; stopping"
  tail -n 25 "$OUT/bringup.log" 2>/dev/null || X "tail -n 25 $T/bringup.log"
  cleanup; docker cp "$CONT:$T/." "$OUT/" >/dev/null 2>&1; exit 3
fi

echo "== 3. live RViz, bag and our nodes"
[ "$LIVE_RVIZ" = 1 ] && XD "DISPLAY=:1 rviz2 -d /tmp/tdgh_view.rviz --ros-args -p use_sim_time:=true > $T/rviz.log 2>&1"
XD "ros2 bag record --use-sim-time -o $T/bag --topics /tf /tf_static /odom /scan /map /cmd_vel /plan /received_global_plan /robot_description /tdgh/frontiers /tdgh/frontier_markers /tdgh/planned_path /tdgh/object_markers /tdgh/object_found /tdgh/seen_objects /tdgh/battery /tdgh/decision /tdgh/energy_events /tdgh/episode_outcome /rosout > $T/bag.log 2>&1"
sleep 5
XD "cd $T && ros2 launch tdgh_ros tdgh_nodes.launch.py $SPAWN target_object:='$TARGET' use_custom_planner:=true $POLICY llm_backend:=$BACKEND run_label:=run_$LABEL > $LOG 2>&1"
nodes_start=$(date +%s)
sleep 20
X "timeout 10 ros2 param get /mission_node llm_latency_base_s; timeout 10 ros2 param get /mission_node map_area_m2; timeout 10 ros2 param get /battery_node capacity_wh" 2>&1 | tee "$OUT/params.txt"

simtime() {
  X "timeout 10 ros2 topic echo /clock --once --field clock 2>/dev/null" |
    awk '/^sec:/ {s=$2} /^nanosec:/ {n=$2} END {if (s == "") print "nan"; else printf "%.1f", s + n / 1e9}'
}

docker cp "$SP/pose_err.py" "$CONT":/tmp/pose_err.py >/dev/null 2>&1
echo "wall_s sim_s rtf decisions asks llm_failed battery_fraction | believed position against Gazebo's" > "$OUT/progress.txt"
prev_sim=$(simtime); prev_wall=$(date +%s); last_dec=0; still=0; why="60 min limit"
for i in $(seq 1 120); do
  sleep 25
  sim=$(simtime); wall=$(date +%s)
  rtf=$(awk -v a="$sim" -v b="$prev_sim" -v c="$wall" -v d="$prev_wall" \
        'BEGIN { if (a == "nan" || b == "nan") print "?"; else printf "%.2f", (a - b) / (c - d) }')
  prev_sim=$sim; prev_wall=$wall
  dec=$(X "grep -c 'step [0-9]*: policy=' $LOG 2>/dev/null || true" | tr -d '\r')
  asks=$(X "grep -c 'executed=ASK' $LOG 2>/dev/null || true" | tr -d '\r')
  fails=$(X "grep -c 'LLM query failed' $LOG 2>/dev/null || true" | tr -d '\r')
  bat=$(X "timeout 10 ros2 topic echo /tdgh/battery --once --field fraction 2>/dev/null | head -1" | tr -d '\r')
  perr=$(X "timeout 25 python3 /tmp/pose_err.py $PX $PY 2>/dev/null | tail -1" | tr -d '\r')
  echo "$((wall - nodes_start)) $sim $rtf $dec $asks $fails $bat | $perr" | tee -a "$OUT/progress.txt"
  if X "grep -q 'episode finished' $LOG"; then why="episode finished"; break; fi
  if echo "$perr" | awk '{for (i = 1; i < NF; i++) if ($i == "by" && $(i-1) == "off" && $(i+1) + 0 > 1.0) f = 1} END {exit !f}'; then nlost=$((nlost + 1)); else nlost=0; fi
  if [ "${nlost:-0}" -ge 3 ]; then why="position lost (more than 1 m off at 3 checks in a row)"; break; fi
  if [ "${dec:-0}" = "$last_dec" ]; then still=$((still + 1)); else still=0; last_dec=${dec:-0}; fi
  if [ "$still" -ge 20 ]; then why="no new decision for 20 checks"; break; fi
done
echo "stopped at $(date +%T): $why" | tee -a "$OUT/progress.txt"
sleep 5

echo "== 4. save the map, stop everything, copy out"
X "cd $T && timeout 40 ros2 run nav2_map_server map_saver_cli -f $T/map --ros-args -p use_sim_time:=true > $T/map_saver.log 2>&1; ls -la $T/map* 2>&1"
cleanup
docker cp "$SP/bag_extract.py" "$CONT":/tmp/bag_extract.py >/dev/null 2>&1
X "python3 /tmp/bag_extract.py $T/bag $T/extract.pkl | head -c 600"
docker cp "$CONT:$T/." "$OUT/" >/dev/null 2>&1
X "ros2 bag info $T/bag 2>&1 | sed -n '1,12p'"

echo "=== progress ==="; cat "$OUT/progress.txt"
echo "=== mission and LLM lines (node log) ==="
grep -E "llm_node|LLM|mission_node|policy_node" "$OUT/tdgh_nodes.log" | sed -E 's/\[[0-9]+\.[0-9]+\] //' | head -120
echo "=== errors (both logs, counted) ==="
cat "$OUT/bringup.log" "$OUT/tdgh_nodes.log" | grep -i -E "traceback|error|exception" | sed -E 's/\[[0-9]+\.[0-9]+\]//g' | sort | uniq -c | sort -rn | head -25
echo "=== episode CSV ==="; cat "$OUT/gazebo_episodes.csv" 2>/dev/null || echo "no CSV"
echo "=== bag summary ==="
docker cp "$SP/bag_llm.py" "$CONT":/tmp/bag_llm.py >/dev/null 2>&1
X "cd /tmp && python3 bag_llm.py $T/bag 2>&1" > "$OUT/bag_llm.txt"
sed -n '/=== totals ===/,$p' "$OUT/bag_llm.txt"
[ -f "$OUT/extract.pkl" ] && docker exec "$CONT" rm -rf "$T/bag"
echo "end $(date +%T)"
