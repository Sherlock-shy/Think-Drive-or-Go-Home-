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
ros2 launch tdgh_ros bringup.launch.py x_pose:=6.3 y_pose:=1.0

```
The robot starts in the office and looks for the mug. Without `x_pose` and `y_pose` it starts outside the house.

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
ros2 launch tdgh_ros bringup.launch.py world:=turtlebot3_world x_pose:=-2.0 y_pose:=-0.5 tdgh:=false   # our object list is for turtlebot3_house only
ros2 launch tdgh_ros bringup.launch.py policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt
ros2 launch tdgh_ros bringup.launch.py llm_backend:=live use_custom_planner:=true
HEADLESS=1 docker compose run --rm ros ros2 launch tdgh_ros bringup.launch.py gui:=false rviz:=false
```

Pieces separately: `sim.launch.py`, `slam.launch.py`, `nav2.launch.py`, `tdgh_nodes.launch.py`.

## Live LLM (`llm_backend:=live`)

The model runs in Ollama on the Mac, outside the container, so it uses the Mac's GPU (Docker on a Mac has none). `docker-compose.yml` sets `OLLAMA_HOST=http://host.docker.internal:11434`, which is where `llm_node` looks.

On the Mac, once:

```bash
brew install ollama
ollama serve                     # keep this terminal open; or start the Ollama app instead
ollama pull llama3.2:3b          # in a second terminal
```

In the container, check that Ollama answers, then launch with a name for the run:

```bash
curl -s "$OLLAMA_HOST/api/version"
ros2 launch tdgh_ros bringup.launch.py llm_backend:=live run_label:=live_1
```

`llm_node` logs `LLM backend: live`. The first answer also loads the model, so it takes a few seconds; after that llama3.2:3b answers in about 0.8 s on an M2 MacBook Air (`data/llm_cache/README.md`). `llm_node` holds each answer until its latency has passed in sim time, so the robot waits as long as in sim2d; Gazebo runs slower than real time, so in wall-clock time an answer takes several times its latency. Each answer's latency and energy go out on `/tdgh/energy_events`: `battery_node` charges that energy and `episode_logger_node` records it.

If the `curl` gets no answer, stop `ollama serve` and start it with `OLLAMA_HOST=0.0.0.0:11434 ollama serve`, which also accepts connections from the container (and from the local network, so stop it when you are done).

Without Ollama, `llm_backend:=recorded llm_cache_path:=/ws/repo/data/llm_cache/llama3.2-3b.jsonl` replays the llama3.2:3b answers recorded in sim2d instead. Answers are looked up by their prompt and Gazebo's scenes were not recorded, so expect misses: `llm_node` logs the first one, and each gets the planner's order at the mean latency and energy of the recorded answers for that many frontiers. That checks the wiring; the Gazebo results need `live`.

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
