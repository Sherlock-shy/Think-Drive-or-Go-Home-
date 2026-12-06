# Gazebo runs, 4 and 5 December 2026

282 runs of our whole system in Gazebo: SLAM (slam_toolbox), our frontier detection, our A* (whose path Nav2's path follower drives), our battery model and safety shield, and a controller that decides what to do next (a rule or our DQN), with the live LLM for one of the three robots. Every run's own files are here, with the settings and the scripts that made them.

| Runs | How many | Where | Battery |
|---|---|---|---|
| First 12 (4 Dec) | 3 robots x 4 starts, one run each | TurtleBot3 house | small |
| House (4 and 5 Dec) | 90: 3 robots x 3 battery sizes x 2 starts x 5 repeats | TurtleBot3 house | small, medium, large |
| Buildings (5 Dec) | 180: 10 buildings x 3 robots x (4 repeats on the small battery, 1 on the medium, 1 on the large) | the first 10 test buildings of the 2D simulator, rebuilt in Gazebo (named 1000 to 1009) | small, medium, large |

**Results** ([summary.md](summary.md)): of the first 12 runs, 9 succeeded, 2 came home without the mug and 1 was sent home by the safety shield. In the house, 78 of 90 runs succeeded, 26 of 30 for each robot. In the buildings, 38 of 180 succeeded: 16 of 120 on the small battery, 10 of 30 on the medium and 12 of 30 on the large. We planned the medium and large building runs after we had seen the first small-battery results.

## What is here

| File | What it is |
|---|---|
| `gazebo_episodes.csv` | every row that `episode_logger_node` wrote, copied byte for byte: 279 rows, one per run. The 3 runs that the run script stopped have no row (see Counting) |
| `runs.csv` | one line per run (282): robot, battery, start or building, target, the network and LLM backend that the run's own log names, the parameters read from the running nodes, and how it ended |
| `summary.md` | success, how the runs ended, the safety shield and the LLM's numbers |
| `maps.png` | the SLAM maps of 13 runs. Each run's own map is in its folder |
| `collect.py` | makes the four files above from `runs/` and from the job lists and building files in `as_run/scripts/`: `python3 collect.py` (`maps.png` also needs numpy, Pillow and matplotlib) |
| `runs/first12/`, `runs/house/`, `runs/buildings/` | one folder per run |
| `runs/house_interrupted/` | what is left of 3 house runs that were killed by mistake (see Counting). Not counted |
| `as_run/` | the scripts, settings and tables as they ran on the PC that made the runs, with only that PC's folder paths replaced (see Folder paths) |

In each run's folder:
- `gazebo_episodes.csv`: its row.
- `progress.txt`: the run script's checks, every 25 s of real time: simulated time, real-time factor, decisions, asks, failed asks, battery, and how far the believed position was from Gazebo's. The last line says why the run stopped.
- `params.txt`: three values read from the running nodes, in this order: `llm_latency_base_s` and `map_area_m2` of `mission_node`, and `capacity_wh` of `battery_node`.
- `tdgh_nodes.log`: the log of our nodes. The first 12 runs also have `bringup.log` (Gazebo, SLAM and Nav2).
- `bag_llm.txt`: from the run's rosbag, in simulated time: every decision (the action chosen and the action done, the shield, the Q-values and the 8 inputs), every LLM answer's time and energy, our nodes' log lines, and totals (`as_run/scripts/helpers/bag_llm.py`).
- `map.pgm` and `map.yaml`: the SLAM map at the end (`map_saver_cli`). The dock, where the robot started, is at (0, 0) in the map's coordinates. Missing for `house/c3_medium_r5` and `buildings/b_b1005_large_r1`.
- `overlay.diff`: for the house and building runs, the run's changes to its robot's `tdgh.yaml`: the battery size, and in the buildings also the floor area, the objects and their world's name. For the first 12, how the ROS package they ran differed from the repo's folder that morning (see Code and settings).
- `container.txt`: the Docker container that ran it (not for the first 12).

Not here, because of their size: each run's rosbag, and `extract.pkl`, the data that `as_run/scripts/helpers/bag_extract.py` took from it (29.1 GB for the 270 house and building runs: 22.5 GB of rosbags and 6.6 GB of `extract.pkl`). Both are kept on the PC that made the runs.

**Folder paths.** In the scripts, in the `overlay.diff` files and in the `console.txt` files of the killed runs, folder paths on the PC that made the runs are replaced by `<scratch>` (the working folder of the run scripts), `<repo>` (the repo folder) and `<conda-env>` (the Python environment). Nothing else in any file was changed: `collect.py` makes the same four files, byte for byte, before and after this change.

## The three robots

| Robot | `policy` | `llm_backend` | Network for the small / medium / large battery | Answer time the DQN is told to expect |
|---|---|---|---|---|
| a | `rule`: never asks, and goes home when at most 10% of the battery would be left after the trip home | `stub`, never asked | none | - |
| b | `dqn` | `stub`, a stand-in for the LLM: it ranks the frontiers it is shown (the 3 nearest) by size; each answer takes 9 s and 0.05 Wh | `sweep_small/huber10_seed3/checkpoints/episode_011000.pt` / `final_recipe/medium_full_seed4/checkpoints/episode_017500.pt` / `final_recipe/large_full_seed1/checkpoints/episode_019500.pt`, trained with the assumed LLM numbers | 6.0 s + 1.0 s per frontier (the values in the repo) |
| c | `dqn` | `live`: llama3.2:3b in Ollama | `real_llm_small/small_real_seed2/checkpoints/episode_012500.pt` / `real_llm_ml/medium_real_seed3/checkpoints/episode_018500.pt` / `real_llm_ml/large_real_seed3/checkpoints/episode_020000.pt`, trained with the measured LLM numbers | 0.49 s + 0.095 s per frontier |

The networks are in `experiments/results/`. How robot c's medium and large networks were chosen: `real_llm_ml/_analysis/selection.txt`. `runs.csv` gives each run's network and backend as its own log names them.

## Code and settings

- **Code:** all 282 runs ran the same code. The first 12 ran on the morning of 4 December, before our Gazebo fixes were merged, so our ROS package (`ros2_ws/src/tdgh_ros`) ran from a copy with the fixes, made by `as_run/scripts/first12/make_overlay.py` (with `apply_fixes_repo.py` and `driving_edits.py`) and built in the container (`/tmp/ovl`) on top of the repo's install. The 270 later runs used copies of the same three packages, one per robot. Pull request 51 (commit `90c74ba`) later merged the fixes, and the package that ran differs from `90c74ba` only in comments, docstrings and spacing, in the order of two lines in `planner_node.py` (`import numpy as np`, and `h, w = mask.shape`), and in the default and description of `use_custom_planner`, which every run set to `true` on the command line: [as_run/tdgh_ros/run_package.diff](as_run/tdgh_ros/run_package.diff).
- `core/` and `sim2d/` came from the repo's folder: for the 270 runs the same as in `90c74ba`; for the first 12 (`main` was then `e017267`) different only in one comment in `core/augmented_mcl.py`. `core/`, `sim2d/` and `ros2_ws/src/` are unchanged from `90c74ba` to `179188f`. Pull request 54, merged after that, changed one file there: `llm_node.py` now stops with an error for an unknown `llm_backend` name, where it used to run the stub; with `stub`, `live` or `recorded` it runs as before.
- **`tdgh.yaml`** of each robot: `as_run/tdgh_ros/tdgh_a.yaml`, `tdgh_b.yaml` and `tdgh_c.yaml`. Compared with the file in `90c74ba`, robot a's differs only in comments. Robot b's also has `stub_latency_s: 9.0` and `stub_energy_wh: 0.05`, and robot c's has `llm_latency_base_s: 0.49` and `llm_latency_per_frontier_s: 0.095`. These values have no launch arguments, so each robot had its own copy of `tdgh.yaml`.
- **Battery:** as in the 2D simulator: 1.1 Wh (small), 1.55 Wh (medium) or 2.4 Wh (large), 0.01 Wh per metre driven, 4 W when idle, and a 0.15 Wh margin for the shield. The size is `capacity_wh` in the robot's copy of `tdgh.yaml` (1.1 Wh in the three files above). The house and building runs changed it there, and the building runs also the floor area (`map_area_m2`), the objects and their world's name (`as_run/scripts/buildings/set_building.py`). Each run's changes are in its `overlay.diff`, and its `params.txt` shows what the running nodes had.
- **The buildings:** `as_run/scripts/buildings/make_building.py` turned the 2D maps into Gazebo worlds, with walls as thick as in the 2D simulator (0.5 m) and 1 m high. The worlds, starts, targets and objects are in `as_run/scripts/buildings/worlds/`.

## How a run was made

Each house or building run started a new simulation in one of three Docker containers, `tdgh-g1` to `tdgh-g3` (image `tdgh-ros:jazzy-2026-10-05`, `ROS_DOMAIN_ID` 31 to 33, `GZ_PARTITION` `tdgh_g1` to `tdgh_g3`, `OLLAMA_HOST` `http://host.docker.internal:11434`), with up to three runs at a time. The first 12 ran one after the other in the repo's Docker Compose container. In the container:

```bash
# 1. Gazebo, SLAM and Nav2, without windows
ros2 launch tdgh_ros bringup.launch.py tdgh:=false gui:=false rviz:=false x_pose:=<x> y_pose:=<y> [world:=/tmp/bld/building_<n>.world]
# 2. once /lifecycle_manager_navigation/is_active answers success=True: our nodes
ros2 launch tdgh_ros tdgh_nodes.launch.py x_pose:=<x> y_pose:=<y> [world:=/tmp/bld/building_<n>.world] \
  target_object:=<target> use_custom_planner:=true policy:=<rule|dqn> [checkpoint:=/ws/repo/experiments/results/<network>] \
  llm_backend:=<stub|live> run_label:=run_<label>
```

For example, `house/c3_small_r1` (robot c, living room, small battery):

```bash
ros2 launch tdgh_ros bringup.launch.py tdgh:=false gui:=false rviz:=false x_pose:=-2.0 y_pose:=1.5
ros2 launch tdgh_ros tdgh_nodes.launch.py x_pose:=-2.0 y_pose:=1.5 target_object:=mug use_custom_planner:=true \
  policy:=dqn checkpoint:=/ws/repo/experiments/results/real_llm_small/small_real_seed2/checkpoints/episode_012500.pt \
  llm_backend:=live run_label:=run_c3_small_r1
```

`runs.csv` has every run's values. The run scripts are `as_run/scripts/first12/gz_run2.sh` (first 12), `as_run/scripts/house/gz_run4.sh` (house) and `as_run/scripts/buildings/gz_run5.sh` (buildings); `gz_batch.sh`, `gz_batch4.sh` and `gz_batch6.sh` started them from job lists. `as_run/scripts/house/gz_run3.sh` is the earlier script of a first start that was stopped (see Counting). The scripts are copied as they ran, apart from the folder paths (see Folder paths), so they do not run elsewhere as they are. Besides the two launches, the run script:
- recorded a rosbag of our topics, `/map`, `/scan`, `/tf` and a few others;
- turned the robot's camera, which none of our code reads, down to 64 x 48 pixels at 1 Hz to make Gazebo faster, and put it back afterwards;
- in the house (the first 12 and the 90), made the 4 cm high feet of two kitchen tables passable (`as_run/scripts/helpers/house_feet.py`), because the laser cannot see them;
- for robot c, loaded the model in Ollama before the run (`as_run/scripts/helpers/warmup.sh`) and kept it loaded;
- checked the run every 25 s of real time, and stopped it at the end of the episode, when the believed position was more than 1 m off at 3 checks in a row, after 20 checks without a new decision, or after 120 checks; then it saved the map.

In the house and building runs (not the first 12), Gazebo's clock reached our nodes at most once per 10 ms of simulated time, through a small program (`as_run/scripts/house/clock_thin_src/`), because the full clock kept every Python node busy. It was set up separately in each container; the run scripts do not start it.

## Counting

These rules were written at 22:56 on 4 December, before any of the 90 house runs had finished (the first finished at 22:58), and were used for the buildings too.
- **Success:** the target found while searching, and the robot back at its dock, as `mission_node` reports it (`success` in `gazebo_episodes.csv`).
- **Every other ending is a failure:** home without the target (`home_no_object`), sent home by the safety shield (`shield`), battery empty (`battery_dead`), or `timeout`: 900 s of simulated time, or 5 failed tries to reach the dock.
- **A run that the run script stopped is a failure too.** Such a run has no row: `house/b4_small_r4` (no new decision for 20 checks), and `buildings/a_b1007_small_r4` and `buildings/b_b1007_large_r1` (believed position lost).
- **A run was made again only if it had not started properly** (Nav2 not active, or wrong settings installed).

What we declare:
- House runs were stopped before they had a result and made again 6 times (5 different runs). 3 were a first start of the list at 22:39 on 4 December (`a4_medium_r1`, `b4_medium_r1` and `c4_medium_r1`, with the earlier script `gz_run3.sh` and without the thinned clock), stopped at 22:43 because three runs at once went too slowly, before the rules above were written. The other 3 (`c4_small_r1`, `b4_medium_r1` and `a4_large_r1`) were killed at about 23:05, against the rules, by leftover copies of that start's scripts; what is left of them is in `runs/house_interrupted/`. All three succeeded when made again. Counted as failures instead, each robot would have 25 of 30 in the house, not 26.
- The same leftover scripts mixed up the copied files of one finished run, `house/a4_medium_r1`, so its files were copied again from its container. Its `progress.txt` was rebuilt from the run's console: after the header, the run's 11 check lines and its stop line, it repeats those 12 lines, mixed with 10 check lines of a leftover script (stuck at 12 decisions). This changes no result.
- `buildings/a_b1009_small_r4` hung in start-up from 09:57 to 19:21 on 5 December, before its episode began, and was made again.
- In `buildings/c_b1004_small_r1`, the row counts 17 questions and 16 answers: the mission node logged "llm_node not available, following the planner" and did not send one of them.
- Not here and not counted: the test runs of our set-up and scripts (in the house, and `t5_1008` in building 1008, which was stopped before its episode ended), and the runs we filmed.

## The LLM and the latency numbers

- **Live LLM (robot c):** `llama3.2:3b` (digest `a80c4f17acd5`, the same build as in our recording) in Ollama 0.40.20 on the Windows host, on the RTX 3090. `core/llm/live.py` asks with temperature 0 and a fixed seed.
- **What the DQN is told to expect (0.49 s + 0.095 s per frontier):** `mission_node` gives the DQN an expected answer time of `llm_latency_base_s` + `llm_latency_per_frontier_s` x the number of frontiers shown, at most 30 s, as the 2D simulator does in training. The two numbers come from our recording of llama3.2:3b ([data/llm_cache/README.md](../../../data/llm_cache/README.md)): 10,645 answers on a MacBook Air (Apple M2, Ollama 0.40.16), 0.77 s on average. `python -m experiments.record_llm analyse` fits answer time = base + per frontier x frontiers to the recorded answers by least squares (the numbers we use were made with it on the `llm-sim2d-recording` branch at `937e11f`), which gave 0.49 s and 0.095 s, and a jitter of 0.193 (the 2D simulator then draws each answer time between 0.807 and 1.193 times the expected time). It also gave 0.003206 Wh per answer, which was not measured: 0.77 s x an assumed 15 W, the default power in `core/llm/live.py`; and `acc_clear` 0.506: how often, with ties taken out, the answer to a question with a clear clue chose a best frontier. Robot c's networks were trained with these five numbers: [real_llm_small/_analysis/cfg_real_llm.json](../real_llm_small/_analysis/cfg_real_llm.json), and the same in `real_llm_ml/`.
- **In Gazebo, the live answers came faster:** about 0.38 s on average and 0.61 s at most (`summary.md`). They were not slowed down to the trained time, and `llm_node` charged each answer its own time x 15 W.
- **The stand-in (robot b):** 9 s and 0.05 Wh per answer: the time robot b's networks were trained to expect for the 3 frontiers it is shown (6 s + 3 x 1 s), and their training's energy per answer.

## The machine

One PC: Windows 11 Home, AMD Ryzen 7 7800X3D, 63 GB of memory, NVIDIA RTX 4070 SUPER and RTX 3090, Docker Desktop 27.0.3 (WSL 2). On 5 December, between about 00:05 and 01:20, test simulations, network training and a game also ran on it, and the runs at that time went slower.
