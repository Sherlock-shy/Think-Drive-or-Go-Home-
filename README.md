# Think, Drive, or Go Home?

Our aim is to find out when a robot should use its reasoning capabilities. The robot uses SLAM and standard frontier exploration, while a reinforcement learning (RL) controller decides when to ask an LLM, whether to keep moving while waiting for the answer, and when to return to its dock, with every action draining the same battery.

Intelligent Robotics group project (Group 20), University of Birmingham, 2026.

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
