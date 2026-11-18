# ROS 2 setup (Docker)

One pinned image for everyone: **ROS 2 Jazzy, Ubuntu 24.04, Gazebo Harmonic, TurtleBot3 (waffle), slam_toolbox 2.8.5, Nav2 1.3.13**, all from the ROS snapshot of 2026-10-05. It builds natively on Apple Silicon and on x86.

Why Jazzy and not Humble: Humble has no Gazebo or `turtlebot3_gazebo` packages for arm64 (checked against the Humble apt index), so it cannot run on an M-series Mac without x86 emulation.

## 1. Install Docker (once)

Docker Desktop works. A free alternative on a Mac:

```bash
brew install colima docker docker-compose
colima start --cpu 6 --memory 8 --disk 60   # Gazebo + Nav2 need the RAM
```

## 2. Build the image (once, about 15–25 min)

```bash
docker compose build
```

## 3. Build the workspace and launch

```bash
docker compose run --rm --service-ports ros        # shell inside the container, repo at /ws/repo
# inside the container:
cd ros2_ws && colcon build --symlink-install && source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py
```

Open **http://localhost:6080/vnc.html** on the Mac to see Gazebo and RViz.

The `build/`, `install/` and `log/` folders under `ros2_ws/` are git-ignored. With `--symlink-install`, edits to Python nodes and `core/` take effect on the next launch without a rebuild. A change to `tdgh_interfaces` needs `colcon build` again.

Another terminal into the same container:

```bash
docker compose exec ros bash
```

## Useful launch variants

```bash
ros2 launch tdgh_ros bringup.launch.py tdgh:=false                   # sim + SLAM + Nav2 only
ros2 launch tdgh_ros bringup.launch.py gui:=false                    # no Gazebo GUI (much faster)
ros2 launch tdgh_ros bringup.launch.py world:=turtlebot3_world x_pose:=-2.0 y_pose:=-0.5
ros2 launch tdgh_ros bringup.launch.py policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt
ros2 launch tdgh_ros bringup.launch.py llm_backend:=live use_custom_planner:=true
HEADLESS=1 docker compose run --rm ros ros2 launch tdgh_ros bringup.launch.py gui:=false rviz:=false
```

Pieces separately: `sim.launch.py`, `slam.launch.py`, `nav2.launch.py`, `tdgh_nodes.launch.py`.

## Smoke test (run after any change to the image)

```bash
ros2 topic hz /scan                    # ~5 Hz
ros2 topic echo /map --once | head     # SLAM is up
ros2 topic echo /tdgh/battery --once
ros2 topic echo /tdgh/decision         # the robot starts exploring by itself
```

If the robot doesn't move: run `ros2 lifecycle get /bt_navigator` (it should say `active`), then check `/tdgh/frontiers`.

## Updating the pins

Change `ROS_SNAPSHOT` in `docker/Dockerfile` to a newer date from http://snapshots.ros.org/jazzy/, rebuild, run the smoke test, then commit. The base image is pinned by digest, and the Python packages by `docker/requirements.txt`.

Performance note: Docker on a Mac has no GPU, so Gazebo renders in software. Use `gui:=false` for long runs and watch progress in RViz.
