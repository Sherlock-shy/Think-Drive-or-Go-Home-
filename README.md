# Think, Drive, or Go Home?

Our aim is to find out when a robot should use its reasoning capabilities. The robot uses SLAM and standard frontier exploration, while a reinforcement learning (RL) controller decides when to ask an LLM, whether to keep moving while waiting for the answer, and when to return to its dock, with every action draining the same battery.

Intelligent Robotics group project, University of Birmingham MSc Robotics.

## Layout

```
core/        pure Python, no ROS imports: grid, frontier, planner (A*), particle_filter (MCL),
             battery, shield, llm/ (live + recorded rankers), policies/ (baselines + DQN)
sim2d/       Gymnasium env (one step = one decision point)
ros2_ws/     thin ROS 2 wrappers + launch files
experiments/ configs, run scripts, results (experiments/results/README.md: how each result is rebuilt)
tests/       pytest, one file per core module
data/        llm_cache/: llama3.2:3b's recorded frontier rankings (data/llm_cache/README.md)
docs/        ROS setup and interfaces; baseline_evaluation/: the rule-based baselines (issue #8)
maps/        first SLAM map of turtlebot3_world
docker/      the ROS 2 Jazzy / Gazebo Harmonic image
Kun_navigation/ the standalone 2D navigation and particle-filter prototype; navigation/ now re-exports core/
```

`core/` must never import `rclpy`, so the same code runs in the 2D simulator and inside ROS 2 nodes. `tests/test_core_no_ros.py` enforces this.

## Setup

```bash
pip install -e ".[dev]"
pytest
```

## ROS 2 / Gazebo

Everything ROS runs in one pinned Docker image (ROS 2 Jazzy, Gazebo Harmonic, TurtleBot3, slam_toolbox, Nav2). It builds natively on Apple Silicon.

```bash
docker compose build
docker compose run --rm --service-ports ros
# in the container:
cd ros2_ws && colcon build --symlink-install && source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py x_pose:=6.3 y_pose:=1.0      # GUI at http://localhost:6080/vnc.html
```

Setup details: [docs/ros_setup.md](docs/ros_setup.md). Topic, service and action contract, and who owns which node: [docs/ros_interfaces.md](docs/ros_interfaces.md).

## RL quickstart

Run from the repo root. Training runs on the 2D simulator (`sim2d/env.py`, env `tdgh`, config `experiments/configs/dqn_sim2d.json`) or on `experiments/mock_env.py`, a decision-level stand-in (env `mock`, the default config). sim2d's default LLM costs (6 s + 1 s per frontier shown, 0.05 Wh per call) and the mock env's numbers are placeholders. The measured llama3.2:3b values (0.49 s + 0.095 s per frontier, 0.0032 Wh per call) are in `experiments/results/real_llm_small/_analysis/cfg_real_llm.json`, fitted from `data/llm_cache/` (see its README).

```bash
# 1. Check the learning step on CartPole-v1 (PASS = greedy mean return >= 475, a few minutes on a CPU)
python -m experiments.cartpole_check

# 2. Train on the 2D simulator; results go to experiments/results/<run>/
python -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json --battery small --seed 0
python -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json --battery-blind   # ablation
#    or on the mock env (experiments/configs/dqn_mock.json, the default)
python -m experiments.train_dqn --battery small --n-actions 3 --seed 1

# 3. Evaluate a checkpoint on held-out test episodes (three sets of them: --seeds 0 1 2)
python -m experiments.evaluate --checkpoint experiments/results/<run>/final.pt --seeds 0 1 2 --out experiments/results/<run>/eval.json
```

The simulator's battery sizes were calibrated with `python -m experiments.calibrate_sim` (baselines and scripted rules on each battery size; `--need` prints the energy never-ask needs). Its tests are in `tests/test_sim2d.py`. A simulator run's `config.json` and checkpoints record every simulator setting, so `evaluate` rebuilds the world it was trained in even after the provisional defaults are recalibrated. Train one run per battery size: `mixed` (a size drawn per episode) is for evaluation only, since the observation does not show the capacity.

Each run folder holds `config.json`, `episodes.csv` (one row per training episode), `evals.csv` (greedy evals), `checkpoints/`, `best.pt` (best greedy eval once training has started), `final.pt` and `summary.json`. A `--out` folder that already holds a run is refused; add `--overwrite` to replace it.

`evaluate --seeds` picks different test episodes for one checkpoint, so its mean +- std is test-episode noise, not training-seed error bars. For error bars, train one run per `--seed` and evaluate each run's `final.pt`.

## LLM and kidnapped-robot experiments

Run from the repo root. Figures (`--plots`) need matplotlib (the results used 3.10.9).

```bash
# Tables for the recorded llama3.2:3b answers (latency, energy, position bias, coverage); no Ollama needed
python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl
# Ask a sample of the recorded questions again, live, and compare (needs Ollama with llama3.2:3b)
python -m experiments.llm_agreement --cache data/llm_cache/llama3.2-3b.jsonl --n 300
# Kidnapped on the way home: plain MCL vs fixed injection vs Augmented MCL (experiments/results/kidnap_return/)
python -m experiments.kidnap_return --plots
```
