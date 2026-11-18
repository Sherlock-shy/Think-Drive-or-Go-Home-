# Think, Drive, or Go Home?

Our aim is to find out when a robot should use its reasoning capabilities. The robot uses SLAM and standard frontier exploration, while a reinforcement learning (RL) controller decides when to ask an LLM, whether to keep moving while waiting for the answer, and when to return to its dock, with every action draining the same battery.

Intelligent Robotics group project, University of Birmingham MSc Robotics.

## Layout

```
core/        pure Python, no ROS imports: grid, frontier, planner (A*), particle_filter (MCL),
             battery, shield, llm/ (live + recorded rankers), policies/ (baselines + DQN)
sim2d/       Gymnasium env (one step = one decision point)
ros2_ws/     thin ROS 2 wrappers + launch files
experiments/ configs, run scripts, results
tests/       pytest, one file per core module
```

`core/` must never import `rclpy`, so the same code runs in the 2D simulator and inside ROS 2 nodes. `tests/test_core_no_ros.py` enforces this.

## Setup

```bash
pip install -e .[dev]
pytest
```

## ROS 2 / Gazebo

Everything ROS runs in one pinned Docker image (ROS 2 Jazzy, Gazebo Harmonic, TurtleBot3, slam_toolbox, Nav2). It builds natively on Apple Silicon.

```bash
docker compose build
docker compose run --rm --service-ports ros
# in the container:
cd ros2_ws && colcon build --symlink-install && source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py      # GUI at http://localhost:6080/vnc.html
```

Setup details: [docs/ros_setup.md](docs/ros_setup.md). Topic, service and action contract, and who owns which node: [docs/ros_interfaces.md](docs/ros_interfaces.md).

## RL quickstart

Run from the repo root. Until the 2D simulator (`sim2d/env.py`) exists, training uses `experiments/mock_env.py`, a decision-level stand-in with placeholder energy and latency numbers. The DQN learning step (`DQNAgent.compute_td_loss` and `train_step` in `core/policies/dqn.py`) is still to be written. Until then, training stops with a message and exit code 2.

```bash
# 1. Check the learning step on CartPole-v1 (PASS = greedy mean return >= 475, a few minutes on a CPU)
python -m experiments.cartpole_check

# 2. Train on the mock env (experiments/configs/dqn_mock.json); results go to experiments/results/<run>/
python -m experiments.train_dqn
python -m experiments.train_dqn --battery small --n-actions 3 --seed 1
python -m experiments.train_dqn --battery-blind            # ablation: no battery features

# 3. Evaluate a checkpoint on held-out test episodes (three sets of them: --seeds 0 1 2)
python -m experiments.evaluate --checkpoint experiments/results/<run>/final.pt --seeds 0 1 2 --out experiments/results/<run>/eval.json
```

Each run folder holds `config.json`, `episodes.csv` (one row per training episode), `evals.csv` (greedy evals), `checkpoints/`, `best.pt` (best greedy eval once training has started), `final.pt` and `summary.json`. A `--out` folder that already holds a run is refused; add `--overwrite` to replace it.

`evaluate --seeds` picks different test episodes for one checkpoint, so its mean +- std is test-episode noise, not training-seed error bars. For error bars, train one run per `--seed` and evaluate each run's `final.pt`.
