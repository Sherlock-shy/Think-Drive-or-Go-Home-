# Think, Drive, or Go Home?

Our aim is to find out when a robot should use its reasoning capabilities. The robot uses SLAM and standard frontier exploration, while a reinforcement learning (RL) controller decides when to ask an LLM, whether to keep moving while waiting for the answer, and when to return to its dock, with every action draining the same battery.

Intelligent Robotics group project (Group 20), University of Birmingham, 2026, by Abdulrahman Alsanad, Jiayi Li, Suleiman Sadeeq, Ho Yin Siu and Kun Zhang.

## Contents

1. [What is in this repository](#what-is-in-this-repository)
2. [Who built what](#who-built-what)
3. [How it works](#how-it-works)
4. [Key results](#key-results)
5. [Layout](#layout)
6. [Setup](#setup)
7. [Where each result comes from](#where-each-result-comes-from)
8. [Training and evaluating the DQN](#training-and-evaluating-the-dqn)
9. [LLM and kidnapped-robot experiments](#llm-and-kidnapped-robot-experiments)
10. [ROS 2 and Gazebo](#ros-2-and-gazebo)
11. [Known limitations](#known-limitations)
12. [Future work](#future-work)

## What is in this repository

- **A 2D simulator** (`sim2d/`). The DQN controller is trained here, and every controller is compared over thousands of seeded episodes.
- **The controllers** (`core/policies/`): the DQN, and six rule-based baselines: never ask, always ask and wait, always ask while driving, ask every few decisions, ask when the clues are unclear, and a hand-tuned rule. The results also use a clue rule that lives in the scoring script (`AskWhenClear` in `experiments/results/sweep_small/_analysis/eval_ckpts.py`): ask and wait when the clues favour one frontier clearly, follow the planner otherwise, and go home a set distance before the shield would step in. It is the strongest baseline on the small battery.
- **The LLM component** (`core/llm/`):
  - a fixed, versioned prompt, built only from the objects the robot has seen near each frontier;
  - a live ranker that asks a local Ollama server;
  - llama3.2:3b's recorded answers to the 10,645 questions the robot met in sim2d (`data/llm_cache/`).
- **Localisation** (`core/particle_filter.py`, `core/augmented_mcl.py`): Monte Carlo localisation, with Augmented MCL (after Thrun, Burgard and Fox, *Probabilistic Robotics*, Table 8.3; the module docstring lists our four changes) to recover from a kidnap. Augmented MCL is tested in sim2d only (`experiments/kidnap_return.py`); in Gazebo, `localization_node` runs the particle filter with a fixed 5 % of random particles.
- **A ROS 2 Jazzy and Gazebo Harmonic stack** (`ros2_ws/`): TurtleBot3, slam_toolbox, Nav2 and our nodes, for end-to-end runs with the live LLM.

The same `core/` code runs in the simulator and inside the ROS 2 nodes. It never imports `rclpy`, and `tests/test_core_no_ros.py` checks that.

## Who built what

Each member's line is their entry in the Contributions section of our report. The main files are the ones that member wrote most of (`git blame -w` on `main`).

| Member | What they built | Main files |
|---|---|---|
| Abdulrahman Alsanad | LLM component (privacy-preserving prompt, parser, live and recorded rankers) and its evaluation on 10,645 recorded answers; semantic map and object stand-in; ROS 2 LLM node and episode logger; Augmented MCL and the kidnap test; 13 test files and the README. | `core/llm/prompt.py`, `live.py`, `recorded.py`; `core/semantic_map.py`; `core/augmented_mcl.py`; `experiments/record_llm.py`, `llm_agreement.py`, `kidnapping.py`, `kidnap_return.py`; `object_node.py`, `episode_logger_node.py`; `data/llm_cache/`; `docs/report_figures/` |
| Jiayi Li | Implemented and tested the shared battery model for driving, waiting and LLM calls, including input validation, battery depletion handling and numerical accuracy checks (PR #21). Reviewed the follow-up change for per-call LLM energy accounting. | `core/battery.py` |
| Suleiman Sadeeq | ROS 2 Jazzy/Gazebo Harmonic in Docker, slam_toolbox and Nav2 integration, node graph and interfaces, Gazebo stall fixes, the system architecture section, and report co-lead. | `docker/`, `docker-compose.yml`; `ros2_ws/src/tdgh_ros/`: the launch files and `mission_node`, `policy_node`, `llm_node`, `frontier_node`, `planner_node`, `localization_node`, `battery_node`; `docs/ros_setup.md` |
| Ho Yin Siu | DQN controller, 2D simulator, safety shield, DQN experiments and battery-blind ablation and final Gazebo runs, and merging most of the team's pull requests. Wrote the learning step of the DQN, the rule of the safety shield and six functions of the 2D simulator. | `sim2d/`; `core/policies/dqn.py`, `core/shield.py`, `core/features.py`, `core/reward.py`; `experiments/harness.py`, `train_dqn.py`, `evaluate.py`; the DQN and Gazebo folders in `experiments/results/`; `.github/workflows/` |
| Kun Zhang | Particle filter and Monte Carlo localisation, frontier detection and clustering optimisation, A* path planning, rule-based baseline development and evaluation, ROS 2 localisation integration, Gazebo runtime validation, and review of related pull requests. | `core/particle_filter.py`, `core/frontier.py`, `core/planner.py`, `core/grid.py`, `core/policies/baselines.py`; `experiments/tune_baseline_train.py`, `run_baseline_final_eval.py`; `docs/baseline_evaluation/`; `Kun_navigation/` |

### Pre-built software we use

Everything in `core/`, `sim2d/` and `experiments/`, and our nodes in `ros2_ws/src/tdgh_ros/tdgh_ros/`, is our own code. We use these existing packages:

| Software | From | What it does here | What we built on it |
|---|---|---|---|
| ROS 2 Jazzy, Gazebo Harmonic | Open Robotics | Middleware and physics simulation | Our ROS 2 nodes, launch files and messages, and the ten 2D test buildings rebuilt as Gazebo worlds |
| TurtleBot3 waffle, `turtlebot3_house` world | ROBOTIS | Robot model, 2D LiDAR, wheel odometry, the house | The object list for the stand-in detector (`tdgh.yaml`) |
| slam_toolbox | Steve Macenski | Builds the map from the laser scan | Our frontier detection and A* planning run on its map. `config/slam_params.yaml` is its default file with our changes marked `tdgh:` |
| Nav2 | Nav2 project | Follows a given path | Our A* (`core/planner.py`, served by `planner_node`) plans that path. `config/nav2_params.yaml` is TurtleBot3's waffle file with our changes marked `tdgh:` |
| Ollama, llama3.2:3b | Ollama; Meta | Runs the local LLM | Our prompt, reply parser, live and recorded rankers, and the recorded answers |
| PyTorch, Gymnasium, numpy | their open-source projects | Neural networks, environment interface, arrays | Our double DQN and the 2D simulator |

## How it works

- **The task.** A simulated TurtleBot3 explores an unknown building with SLAM and frontier exploration, looks for a named object (for example a mug), and must be back at its dock before its one battery runs out.
- **The decision.** At each decision point (start of the mission, goal reached, goal failed or timed out), the controller picks one of four actions: follow the nearest frontier, ask the LLM and wait, ask the LLM while driving, or return to the dock.
- **The DQN.** A double DQN in PyTorch with two hidden layers of 64 units. Its 8 inputs are the battery left, the energy needed to reach the dock, the explored area, the number of frontiers, the angle between the two nearest ones, how clear the clues are, the expected answer time and the time since the last question. The reward is +10 for finding the object and docking, −1 for coming home without it, −5 for a shield intervention, −10 for an empty battery or a timeout, and −1 for every Wh used. Each network trains for 20,000 episodes in sim2d, and its checkpoint is chosen on 300 validation buildings.
- **The safety shield.** If the energy left is at most the energy needed to reach the dock plus 0.15 Wh, it replaces the action with a return to the dock; if an obstacle is closer than 0.12 m, it stops the robot. A run in which the shield steps in always counts as a failure.
- **The battery.** One budget in Wh: 0.01 Wh per metre driven, 4 W while waiting, and 0.05 Wh per LLM call (assumed; the measured estimate is 0.0032 Wh). The small, medium and large batteries hold 1.1, 1.55 and 2.4 Wh.
- **The LLM.** The prompt holds only the target's name and the names of the objects the robot has seen near each of the three nearest frontiers: no coordinates, unseen objects or target location. llama3.2:3b replies with a JSON ranking, at temperature 0, with a fixed seed and a 30 s timeout. A failed call falls back to the planner's order and is still charged its time and energy.
- **Localisation.** Monte Carlo localisation with a likelihood-field sensor model and systematic resampling replaces a fixed 5 % of its particles with random poses after every update. Augmented MCL injects only when the scans stop fitting the map: it keeps a slow and a fast average of the measurement likelihood (α = 0.001 and 0.1) and replaces a share p = max(0, 1 − w_fast / w_slow) of the particles, treating shares under 5 % as 0 and capping the share at 50 %.
- **In Gazebo.** slam_toolbox builds the map, `frontier_node` finds the frontiers on it, our A* plans each path and Nav2's controller follows it. `object_node` stands in for an object detector (see [Known limitations](#known-limitations)).

## Key results

Every number comes from the committed result files; our report has the full analysis. Square brackets are 95 % intervals. Folders are under `experiments/results/` unless they start with `data/`.

| Question | Result | Folder |
|---|---|---|
| Does the DQN beat never asking? (2D, assumed LLM, small battery) | 67.7 % against 64.7 % success on 3,000 unseen buildings: +3.0 points [1.6, 4.4] | `final_recipe/` |
| Does a simple rule do better? | Asking only at a clear clue and going home in time reaches 69.8 %: +2.1 points over the DQN [1.2, 3.1] | `final_recipe/` |
| Do the battery inputs matter? | Without them the DQN loses 14.1 points on the small battery [9.4, 18.1] | `final_recipe/` |
| How does the real LLM do? | llama3.2:3b answers in 0.77 s, uses about 0.0032 Wh and follows a clear clue about half the time (51 %). 300 of 300 live answers matched the recorded ones | `data/llm_cache/`, `llm_agreement/` |
| Does the DQN still help with the real LLM? | No: 64.6 % against 64.4 % for never asking, +0.2 points [−1.4, 1.8] | `real_llm_small/` |
| Can the robot recover from a kidnap? | Augmented MCL docked in 273 of 500 kidnapped returns, fixed 5 % injection in 208: +0.13 [0.08, 0.18], Holm p = 6.3 × 10⁻⁵ | `kidnap_return/` |
| Does the whole system work in Gazebo? | In the house, 78 of 90 runs succeeded. In the same 10 test buildings, success was 70, 93 and 100 % in 2D but 13, 33 and 40 % in Gazebo (small, medium and large battery). The live LLM answered all 1,806 questions sent, in 0.38 s on average | `gazebo/` |

## Layout

```
Think-Drive-or-Go-Home-/
├── core/                        pure Python, shared by sim2d and ROS
│   ├── grid.py                  occupancy grid
│   ├── frontier.py              frontier detection
│   ├── planner.py               A* path planning
│   ├── particle_filter.py       Monte Carlo localisation (MCL)
│   ├── augmented_mcl.py         Augmented MCL, kidnap recovery
│   ├── semantic_map.py          objects seen near each frontier
│   ├── features.py              the controller's observation
│   ├── battery.py               shared battery model
│   ├── shield.py                safety shield
│   ├── reward.py                episode outcomes and rewards
│   ├── types.py                 shared types
│   ├── llm/
│   │   ├── base.py              ranker interface
│   │   ├── prompt.py            prompt building and reply parsing
│   │   ├── live.py              live Ollama ranker
│   │   └── recorded.py          replay and record answers
│   └── policies/
│       ├── base.py              controller interface
│       ├── baselines.py         rule-based baselines
│       └── dqn.py               the DQN (our own PyTorch code)
├── sim2d/                       2D simulator, one step per decision
│   ├── env.py                   Gymnasium environment
│   ├── floorplan.py             seeded floor plans
│   ├── sensor.py                line-of-sight range sensor
│   ├── llm_sim.py               simulated LLM ranker
│   ├── logic.py                 small pure helpers
│   └── config.py                settings and their defaults
├── experiments/
│   ├── harness.py               training and evaluation loop
│   ├── config.py                run configuration
│   ├── train_dqn.py             train the DQN
│   ├── evaluate.py              score a checkpoint
│   ├── calibrate_sim.py         calibrate the battery sizes
│   ├── cartpole_check.py        check the DQN learning step
│   ├── mock_env.py              decision-level stand-in task
│   ├── record_llm.py            record and analyse LLM answers
│   ├── llm_agreement.py         live against recorded LLM answers
│   ├── kidnap_return.py         kidnapped on the way home
│   ├── kidnapping.py            kidnap test: none, fixed, Augmented
│   ├── tune_baseline_train.py   tune the rule-based baselines
│   ├── run_baseline_final_eval.py  score the rule-based baselines
│   ├── plot_baseline_evaluation.py figures for the baselines
│   ├── configs/                 training configs
│   └── results/                 results in git (README: how to rebuild)
│       ├── sweep_small/         small-battery development
│       ├── final_recipe/        every battery size, ablations
│       ├── real_llm_small/      retrained with measured LLM numbers
│       ├── real_llm_ml/         the same, medium and large batteries
│       ├── gazebo/              our 282 Gazebo runs
│       ├── llm_recording/       the recorded LLM answers, analysed
│       ├── llm_agreement/       live against recorded LLM
│       ├── kidnapping/          first kidnap test (none, fixed, Augmented)
│       └── kidnap_return/       the kidnapped-robot test on the way home
├── ros2_ws/src/
│   ├── tdgh_interfaces/         7 messages, 1 service, 1 action
│   └── tdgh_ros/
│       ├── tdgh_ros/
│       │   ├── mission_node.py          runs each episode
│       │   ├── policy_node.py           DQN or baseline decisions
│       │   ├── llm_node.py              ranks frontiers with the LLM
│       │   ├── frontier_node.py         frontiers on the SLAM map
│       │   ├── object_node.py           stand-in object detector
│       │   ├── planner_node.py          A* path service
│       │   ├── localization_node.py     particle filter
│       │   ├── battery_node.py          energy model
│       │   ├── episode_logger_node.py   one CSV row per episode
│       │   ├── common.py                topic names
│       │   └── fallbacks.py             placeholders until core is ready
│       ├── launch/              bringup, sim, slam, nav2, tdgh_nodes
│       └── config/              tdgh.yaml, slam and Nav2 params
├── data/llm_cache/              llama3.2:3b's recorded answers
├── docs/
│   ├── ros_setup.md             Docker, launch, live LLM, smoke test
│   ├── ros_interfaces.md        topics, services, actions, owners
│   ├── baseline_evaluation/     the rule-based baselines (issue #8)
│   └── report_figures/          scripts that draw the report's figures
├── docker/                      ROS 2 Jazzy / Gazebo Harmonic image
├── maps/                        first SLAM map, made during set-up
├── Kun_navigation/              early navigation and PF prototype
├── tests/                       pytest, one file per module or node
├── .github/workflows/           pytest on every pull request
├── docker-compose.yml
└── pyproject.toml
```

## Setup

Use Python 3.12. `pyproject.toml` allows 3.10 or later, but one analysis script (`experiments/results/sweep_small/_analysis/dev_crossed.py`) needs 3.12. The DQN results were made with numpy 1.26.4, torch 2.5.1 (CPU), gymnasium 1.4.0 and pytest 7.4.4, and the figures with matplotlib 3.10.9. The LLM recording, the live-against-recorded run and the kidnap test used numpy 2.5.4, as their own files say; they give the same results with 1.26.4. The rule-based baseline evaluation used Python 3.11.9 and numpy 2.4.6 (the `manifest.json` in its zips). The commands below install the newest versions, and the tests pass with those too; to match ours exactly, run `pip install "numpy==1.26.4" "torch==2.5.1" "gymnasium==1.4.0" "pytest==7.4.4"` after them.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install "matplotlib==3.10.9"
pytest -q
```

On Windows, activate with `.venv\Scripts\activate` and run the `.sh` scripts in Git Bash. matplotlib is only needed for the figures.

The tests need neither ROS nor Ollama. The ROS nodes are tested without ROS, and `tests/test_llm_live.py` asks a local Ollama server only when one is running.

## Where each result comes from

| Result | Where it is | How to re-make it |
|---|---|---|
| DQN against the baselines: every battery size, the battery-blind ablation, 3 actions against 4, waiting or driving while asking | `experiments/results/final_recipe/`, with `sweep_small/` for the small battery | `experiments/results/README.md` |
| DQN retrained with the measured LLM numbers | `experiments/results/real_llm_small/` (small battery), `experiments/results/real_llm_ml/` (medium and large) | `experiments/results/README.md` |
| Rule-based baselines (issue #8) | `docs/baseline_evaluation/` | its README |
| LLM latency, energy, position bias and coverage | `data/llm_cache/README.md` | `python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl` |
| Live against recorded LLM answers | `experiments/results/llm_agreement/` | `python -m experiments.llm_agreement --cache data/llm_cache/llama3.2-3b.jsonl --n 300` (needs Ollama) |
| The kidnapped robot on its way home | `experiments/results/kidnap_return/` | `python -m experiments.kidnap_return --plots` |
| Gazebo runs: the house and ten rebuilt test buildings | `experiments/results/gazebo/` | its README |
| The report's four figures | `docs/report_figures/` | its README |

`experiments/results/README.md` covers the DQN folders. The other results have their own README with their settings, versions and how to read the numbers.

## Training and evaluating the DQN

Run from the repo root. Training runs on the 2D simulator (`sim2d/env.py`, env `tdgh`, config `experiments/configs/dqn_sim2d.json`) or on `experiments/mock_env.py`, a decision-level stand-in (env `mock`, the default config).

```bash
# 1. Check the learning step on CartPole-v1 (PASS = greedy mean return >= 475, a few minutes on a CPU)
python -m experiments.cartpole_check

# 2. Train on the 2D simulator; results go to experiments/results/<run>/
python -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json --battery small --seed 0
python -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json --battery-blind   # ablation

# 3. Evaluate a checkpoint on held-out test episodes (three sets of them: --seeds 0 1 2)
python -m experiments.evaluate --checkpoint experiments/results/<run>/final.pt --seeds 0 1 2 --out experiments/results/<run>/eval.json
```

- **LLM costs:** sim2d's default LLM costs (6 s + 1 s per frontier shown, 0.05 Wh per call) are placeholders. The measured llama3.2:3b values (0.49 s + 0.095 s per frontier, 0.0032 Wh per call) are in `experiments/results/real_llm_small/_analysis/cfg_real_llm.json`, fitted from `data/llm_cache/`.
- **Battery sizes:** small 1.1 Wh, medium 1.55 Wh and large 2.4 Wh, calibrated with `python -m experiments.calibrate_sim`. Train one run per size: `mixed` (a size drawn per episode) is for evaluation only, since the observation does not show the capacity.
- **Run folders:** each holds `config.json`, `episodes.csv`, `evals.csv`, `checkpoints/`, `best.pt`, `final.pt` and `summary.json`. The config records every simulator setting, so `evaluate` rebuilds the world a network was trained in. A `--out` folder that already holds a run is refused; add `--overwrite` to replace it.
- **Error bars:** `evaluate --seeds` picks different test episodes for one checkpoint, so its mean +- std is test-episode noise. For error bars over training seeds, train one run per `--seed` and evaluate each run's `final.pt`.

## LLM and kidnapped-robot experiments

Run from the repo root. Figures (`--plots`) need matplotlib.

```bash
# Tables for the recorded llama3.2:3b answers (latency, energy, position bias, coverage); no Ollama needed
python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl
# Ask a sample of the recorded questions again, live, and compare (needs Ollama with llama3.2:3b).
# It writes to experiments/results/llm_agreement/, over our committed run: add --out <folder> to keep that.
python -m experiments.llm_agreement --cache data/llm_cache/llama3.2-3b.jsonl --n 300
# Kidnapped on the way home: plain MCL, fixed injection, Augmented MCL and an informed reset
python -m experiments.kidnap_return --plots
```

For the live LLM, install Ollama (`brew install ollama`, or the installer from ollama.com), then run `ollama serve` and `ollama pull llama3.2:3b`.

## ROS 2 and Gazebo

Everything ROS runs in one pinned Docker image (ROS 2 Jazzy, Gazebo Harmonic, TurtleBot3, slam_toolbox, Nav2). It builds natively on Apple Silicon and on x86.

```bash
docker compose build
docker compose run --rm --service-ports ros
# in the container:
cd ros2_ws && colcon build --symlink-install && source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py x_pose:=6.3 y_pose:=1.0      # GUI at http://localhost:6080/vnc.html
```

The robot starts in the office and looks for the mug. Without `x_pose` and `y_pose` it starts outside the house.

Launch arguments:
- `policy:=` chooses the controller: `rule`, `dqn`, `never_ask`, `always_ask_wait`, `always_ask_drive` or `hand_tuned`.
- `llm_backend:=` chooses the LLM: `stub`, `live` or `recorded`.
- `run_label:=` names the run. `episode_logger_node` adds one row per episode to `gazebo_episodes.csv`.

```bash
ros2 launch tdgh_ros bringup.launch.py x_pose:=6.3 y_pose:=1.0 gui:=false policy:=always_ask_wait llm_backend:=live run_label:=wait_1
```

The DQN used in Gazebo with the live LLM is `real_llm_small/small_real_seed2/checkpoints/episode_012500.pt`, trained with the measured LLM numbers. To run it:

1. In `mission_node`'s section of `ros2_ws/src/tdgh_ros/config/tdgh.yaml`, set `llm_latency_base_s: 0.49` and `llm_latency_per_frontier_s: 0.095`. The committed values (6.0 and 1.0) are for the final-recipe networks, and launch arguments cannot override a node's section. Without this edit the run still starts, with no warning, but the network is given an expected latency it was not trained on and chooses differently.
2. Launch it, with a `run_label` that names the network, because the episode log does not record the checkpoint or these two values:

```bash
ros2 launch tdgh_ros bringup.launch.py x_pose:=6.3 y_pose:=1.0 gui:=false policy:=dqn llm_backend:=live run_label:=dqn_real_seed2_1 \
  checkpoint:=/ws/repo/experiments/results/real_llm_small/small_real_seed2/checkpoints/episode_012500.pt
```

The battery in `tdgh.yaml` is sim2d's small battery, the one this network was trained on: 1.1 Wh, 0.01 Wh/m driving, 4 W idle and a 0.15 Wh shield margin.

Our Gazebo runs of 4 and 5 December (282 runs: the house with three battery sizes, and ten test buildings of the 2D simulator) are in [experiments/results/gazebo/](experiments/results/gazebo/README.md), with every run's files, settings, launch commands and scripts. On the medium and large batteries, the live-LLM DQN used `real_llm_ml/medium_real_seed3/checkpoints/episode_018500.pt` and `real_llm_ml/large_real_seed3/checkpoints/episode_020000.pt`.

More detail:
- [docs/ros_setup.md](docs/ros_setup.md): setup, the live LLM from inside the container, and a smoke test.
- [docs/ros_interfaces.md](docs/ros_interfaces.md): topics, services, actions and who owns which node.

## Known limitations

- **Object recognition is simulated.** The Gazebo robot is a TurtleBot3 waffle, but our system uses only its 2D laser and wheel odometry: no node reads its camera, and there is no object recogniser. `object_node` stands in for a detector: it holds a hand-made list of 24 object positions (`tdgh.yaml`) and reports an object only once the robot's own SLAM map shows free floor next to it with no mapped obstacle in between. Recognition is perfect, and a wall the map does not show yet does not block the line.
- **Localisation in Gazebo.** The robot navigates on slam_toolbox's pose. `localization_node` runs the team's particle filter (a fixed 5 % of random particles) alongside it and publishes `/tdgh/pf_pose`, which no node uses. Augmented MCL and the kidnapped-robot test are evaluated in sim2d only.
- **LLM costs.** The latency was measured on a laptop (Apple M2), not on the robot's computer, and the energy per call is an assumed 15 W times that latency.
- **The simulated LLM.** sim2d's LLM follows a clear cue with one accuracy wherever the cue stands. The real model prefers the farthest frontier it is shown (`data/llm_cache/README.md`, "Position bias").
- **Asking while driving.** With the measured latency (under 1 s) the robot covers less than one 0.5 m cell while it waits, so in sim2d asking while driving does what asking and waiting does. In Gazebo the two differ.
- **Failed LLM calls.** A live call that fails or times out falls back to the planner's order. The ranker counts it, but neither the ROS log nor the episode CSV shows it.
- **Platforms.** Results are exact on the machine that made them. On another platform the simulated range sensor breaks floating-point ties differently, so a few maps end differently and success rates move slightly (`experiments/results/README.md`, "Platforms").

## Future work

- Find the cause of the gap between Gazebo and the 2D simulator in the same buildings. Three candidates are still untested: in Gazebo the robot localises with SLAM and drives with Nav2 instead of knowing its pose; exploring may cost more energy and time per metre in Gazebo; and Gazebo's battery node charges idle power whenever the robot moves slower than 0.02 m/s.
- Replace `object_node`'s stand-in with a camera-based object detector.
- Test Augmented MCL and the kidnap in Gazebo.
- Measure the LLM's latency and energy on the robot's own computer, and try prompts or models that follow clear clues more reliably, since the recorded answers show a position bias.
