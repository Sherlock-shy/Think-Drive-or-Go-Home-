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
