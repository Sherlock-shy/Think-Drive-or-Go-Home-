# ROS 2 interfaces (agreed contract)

Every node is a thin wrapper: the logic lives in `core/` (no `rclpy`), the node only converts messages. Until your `core/` code is written, your node runs a placeholder from `ros2_ws/src/tdgh_ros/tdgh_ros/fallbacks.py` and logs a warning once. When your `core/` function stops raising `NotImplementedError`, the node uses it. **You should not need to edit ROS code to plug in.**

Topic names live in one place: `tdgh_ros/common.py`. Custom types are in the `tdgh_interfaces` package.

Launch arguments (`policy:=`, `checkpoint:=`, `llm_backend:=`, `use_custom_planner:=`, `target_object:=`, ...) reach a node only if that node's section of `config/tdgh.yaml` does not set the same parameter. `tdgh_nodes.launch.py` names its nodes without a namespace, so launch_ros hands them the argument values under `/**`, and a node's own section beats `/**`: the yaml value wins without a warning. So a parameter that the launch file sets stays out of `tdgh.yaml`, and its default lives in the launch file and in the node's `declare_parameter`. `tests/test_ros_fallbacks.py` checks this.

## Who owns what

| Node | Owner | Wraps | Inputs | Outputs |
|---|---|---|---|---|
| Gazebo + TurtleBot3, slam_toolbox, Nav2 | Suleiman | — | — | `/scan`, `/odom`, `/tf`, `/map`, Nav2 actions |
| `frontier_node` | Suleiman | `core.frontier.detect_frontiers`, `core.semantic_map.label_frontiers` | `/map`, `/tdgh/seen_objects` | `/tdgh/frontiers`, `/tdgh/frontier_markers` |
| `object_node` | Abdulrahman | `core.semantic_map.SemanticMap` | `/map` | `/tdgh/object_found`, `/tdgh/seen_objects`, `/tdgh/object_markers` |
| `planner_node` | Kun | `core.planner.astar` | `/map`, TF | service `/tdgh/compute_path`, `/tdgh/planned_path` |
| `localization_node` | Kun | `core.particle_filter.ParticleFilter` | `/odom`, `/scan`, `/map` | `/tdgh/pf_pose`, `/tdgh/particles` |
| `battery_node` | Jiayi | `core.battery.Battery` | `/odom`, `/tdgh/energy_events`, `/tdgh/compute_path` | `/tdgh/battery`, `/battery_state` |
| `llm_node` | Abdulrahman | `core.llm.*Ranker` | — | action `/tdgh/rank_frontiers`, `/tdgh/energy_events` |
| `policy_node` | Ho Siu | `core.policies.*` (DQN, baselines) | — | service `/tdgh/decide` |
| `mission_node` | Suleiman | `core.shield`, `core.reward.Outcome` | all of the above | `/tdgh/decision`, `/tdgh/episode_outcome`, Nav2 goals |
| `episode_logger_node` | Abdulrahman | — | `/tdgh/decision`, `/tdgh/energy_events`, `/tdgh/battery`, `/tdgh/object_found`, `/tdgh/episode_outcome` | one CSV row per episode (`csv_path`) |

## Topics, services, actions

| Name | Type | Producer → consumer | Notes |
|---|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | slam_toolbox → frontier, planner, PF, mission | Reliable + transient-local QoS (`common.MAP_QOS`). Row 0 is the bottom of the map. Updated every 2 s. |
| `/scan` | `sensor_msgs/LaserScan` | Gazebo → PF, mission, Nav2 | Sensor-data QoS |
| `/odom` | `nav_msgs/Odometry` | Gazebo → battery, PF | |
| `/tf` | | Gazebo (odom→base_footprint), slam_toolbox (map→odom) | The PF must **not** publish map→odom while SLAM runs |
| `/tdgh/frontiers` | `tdgh_interfaces/FrontierArray` | frontier → mission | `centroid` in the map frame (m) and `row`/`col` cell. `nearby_objects`: names of the seen objects near the frontier |
| `/tdgh/seen_objects` | `tdgh_interfaces/SeenObjectArray` | object → frontier | Every cue object seen so far, map frame. Never the target, never an object not yet seen |
| `/tdgh/object_markers` | `visualization_msgs/MarkerArray` | object → RViz | The seen objects, and the target once found |
| `/tdgh/compute_path` | srv `nav_msgs/GetPlan` | planner ← battery, mission | An empty `start.header.frame_id` means "from the robot's current pose". An empty `plan` means unreachable |
| `/tdgh/pf_pose` | `geometry_msgs/PoseWithCovarianceStamped` | PF → (evaluation) | Placeholder publishes the odom pose in frame `odom` |
| `/tdgh/particles` | `geometry_msgs/PoseArray` | PF → RViz | N×3 particle poses in the map frame (m, m, rad), from `ParticleFilter.get_particles_world()` |
| `/tdgh/battery` | `tdgh_interfaces/BatteryStatus` | battery → mission | 2 Hz. `energy_to_dock_wh` = `energy_for_distance(A* path length to the dock)`; NaN until known |
| `/battery_state` | `sensor_msgs/BatteryState` | battery → tools | Same data as a standard type |
| `/tdgh/energy_events` | `tdgh_interfaces/EnergyEvent` | llm → battery | One per LLM answer (`source="llm"`). The battery is charged the `energy_wh` the answer reports, or `llm_call_wh` when it reports 0 (the stub). An answer of 0 Wh in 0 s sent no query (fewer than two frontiers) and costs nothing |
| `/tdgh/rank_frontiers` | action `tdgh_interfaces/RankFrontiers` | llm ← mission | An action, so ASK_DRIVE keeps driving while the LLM thinks (a goal can also be cancelled). `ranking` = indices into `goal.frontiers`, best first. The result comes `latency_s` after the goal in sim time (`llm_node` holds it), so the robot waits as long as in sim2d; with fewer than two frontiers it comes at once with 0 s and 0 Wh (no query) |
| `/tdgh/decide` | srv `tdgh_interfaces/Decide` | policy ← mission | `observation` is in `core.types.OBS_FIELDS` order. `action` is a `core.types.Action` **value** (not an index into `ACTION_SETS`) |
| `/tdgh/decision` | `tdgh_interfaces/Decision` | mission → episode logger, rosbag | One per decision point: observation, requested and executed action, shield flag, Q-values |
| `/tdgh/object_found` | `std_msgs/Bool` | object → mission | Every map update. `true` once the target has been seen: the robot goes home and the episode is a SUCCESS when it arrives |
| `/tdgh/episode_outcome` | `std_msgs/String` | mission → episode logger | A `core.reward.Outcome` value |
| `navigate_to_pose`, `follow_path` | Nav2 actions | mission → Nav2 | `follow_path` is used with `use_custom_planner:=true`, so the robot drives Kun's A* path |

Frames: `map` (SLAM, origin = spawn pose = **dock**), `odom`, `base_footprint`.

## Owner notes

- **Kun (A*/PF).** `astar(grid, start, goal)` gets `core.grid.OccupancyGrid(data, resolution, origin)` straight from `/map` (values -1/0/100, `data[row, col]`). Unknown cells are `-1`: decide whether A* may cross them, because frontiers sit next to unknown space. `ParticleFilter.predict(odom_delta)` gets `(forward_m, left_m, dtheta_rad)` in the previous robot frame. `update(ranges, angles)` gets numpy arrays, and `ranges` may contain `inf`.
- **Jiayi (battery).** The node calls `drain_drive(m)` on every odom update, `drain_idle(s)` at 2 Hz (sim time), and per LLM event charges the energy the answer reports (`fallbacks.charge_llm_answer`), or calls `drain_llm_call()` when it reports 0 (the stub); an answer of 0 Wh in 0 s sent no query and costs nothing. Put your calibrated numbers in `ros2_ws/src/tdgh_ros/config/tdgh.yaml`.
- **Abdulrahman (LLM).** Choose the backend with `llm_backend:=live|recorded|stub`; `recorded` also needs the answer cache, `llm_cache_path:=/ws/repo/data/llm_cache/llama3.2-3b.jsonl`. In Docker, Ollama on the Mac is reachable at `http://host.docker.internal:11434` (`OLLAMA_HOST`); `docs/ros_setup.md` has the steps for a live run. Your ranker runs in a worker thread and can block.
- **Ho Siu (DQN).** Run `policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt`. The node calls `DQNPolicy.from_checkpoint`, so 3- and 4-action agents and battery-blind agents work unchanged.

## Open items (need a team decision)

1. **Observation scaling** (`max_frontiers`, `max_llm_latency_s`, `max_query_gap_s`, `map_area_m2`) and the **expected LLM latency** (`llm_latency_base_s`, `llm_latency_per_frontier_s`) live in `tdgh.yaml` and must match the values the agent was trained with. `mission_node` computes `expected_llm_latency` as sim2d does: `llm_latency_base_s + llm_latency_per_frontier_s x` the frontiers the LLM would be shown (the `llm_top_k` nearest that are not blacklisted), at most `max_llm_latency_s`, divided by `max_llm_latency_s`, and 0 with fewer than two. The final-recipe networks use sim2d's defaults (6.0 s and 1.0 s, as in `tdgh.yaml`); the measured-LLM networks use the values in `experiments/results/real_llm_small/_analysis/cfg_real_llm.json`. For a run with a measured-LLM network, set those two values in `tdgh.yaml` for that run and do not commit them (launch arguments cannot override a node's section, and a test keeps the committed values at sim2d's defaults).

## Objects and the target (`object_node`)

The TurtleBot3 has a 2D laser and no object recogniser, so `object_node` stands in for a detector. The objects are a hand-made list in `tdgh.yaml` (`objects`, `"name x y"` in Gazebo world metres) that labels `turtlebot3_house` with sim2d's vocabulary (`core.features`). There are six rooms of six types, each with cues just inside its doors and by its furniture, and one target object. Every point is on free floor, at least 0.35 m from the walls and furniture at laser height. `target_object:=` picks which of the six targets the mission looks for (default `mug`, in the kitchen), and `tdgh_nodes.launch.py` gives `mission_node` the same name. The list labels `turtlebot3_house`, the default world (`objects_world`). With another `world:=`, `object_node` stops at start-up and says so, rather than putting objects that are not there into the prompt: that world needs its own list.

An object counts as seen by sim2d's rule, applied to the robot's own SLAM map: mapped free floor within `seen_radius_m` (0.25 m) of it, with no mapped obstacle on the straight line between (`core/semantic_map.py`). So the robot learns about an object only once its laser has swept the floor beside it, and never through a wall that its map already shows: a wall it has not mapped yet does not block the line. The list knows where everything is, as a camera would see it, but only seen cue objects and the found flag leave the node on its topics: the LLM prompt can never name an unseen object or reveal where the target is. (The one exception is for people: the log warning about a misplaced object gives its position.) `tests/test_semantic_map.py` checks this through `build_prompt`.

- `frontier_node` puts the names of the seen objects on the frontiers near them (within 3 m, at most 3 names each: sim2d's `nearby_radius_m` and `max_objects_per_frontier`). When new objects are seen it sends the latest frontiers again at once.
- `mission_node` computes `llm_score_ambiguity` as sim2d does: `score_ambiguity(frontier_scores(...))` over the `llm_top_k` nearest frontiers that are not blacklisted, the ones the LLM would be shown. Objects go on frontiers before the blacklist is applied, so an object whose nearest frontier is blacklisted is not shown; sim2d has no blacklist. It is 1 when none of them has an object that points to the target's room, and 0 when one has an object found only in that type of room (a fridge, for the mug). With fewer than 2 frontiers it is 0.
- The map frame starts at the spawn pose, so `object_node` takes `x_pose` and `y_pose`, the same launch arguments as `sim.launch.py`.
- If an object's point shows up as an obstacle on the map, `object_node` warns once: such an object can never be seen, so move its point in `tdgh.yaml`.

To check it in Gazebo: `ros2 topic echo /tdgh/seen_objects` as the robot explores, add `/tdgh/object_markers` in RViz, and watch `/tdgh/object_found` turn `true` when the robot sees the target.


## Logging Gazebo episodes (`episode_logger_node`)

`tdgh_nodes.launch.py` starts `episode_logger_node`, which adds one row per episode to `gazebo_episodes.csv` in the folder `ros2 launch` runs from (parameter `csv_path`). Name each run, and the rows say what ran:

```
ros2 launch tdgh_ros tdgh_nodes.launch.py policy:=dqn checkpoint:=<network> llm_backend:=live run_label:=dqn_live_1
```

A row holds the outcome, whether it was a success, the decisions, the asks (`ask_wait`, `ask_drive`) and the LLM queries they sent (`llm_queries`; an ask with fewer than two frontiers sends none, `asks_without_query`, as in sim2d), shield interventions, the mission time and the time to find the target (sim time, from the first decision), the energy used and left, and the LLM answers with their measured energy and latency. `run_label`, `llm_backend`, `target_object` and the policy label it. The measures are the 2D simulator's, so the Gazebo table compares with it:

- A shield intervention ends the episode as `shield` (`core/reward.py`), so `success` counts only missions the policy completed itself, never one the shield rescued.
- The LLM latencies are the answers' measured latencies, in wall-clock seconds of the computer running the model; `llm_node` holds each answer that long in sim time. The other times are sim time.
- `energy_used_wh` is `battery_node`'s account, which charges each LLM answer the energy `llm_node` reported for it, or `llm_call_wh` when it reported 0. `llm_energy_wh` is what `llm_node` reported for those answers (0 with the stub backend, whose answers cost `llm_call_wh`).

Several launches append to one file, with one header, so a set of runs is one table.


## Particle filter reset and pose uncertainty

`/tdgh/reset_global` uses `std_srvs/srv/Trigger`. It redistributes particles over free space in the current accepted map, clears posterior caches, and resets the odometry baseline. It does not move the robot or use its ground-truth pose. The response reports failure if the filter is unavailable or the reset operation fails.

`ParticleFilter.get_pose_covariance()` returns an independent 3×3 matrix for x, y, and yaw. It is the weighted second moment of particle errors about the reported highest-weight pose, with wrapped yaw errors. It is an estimate-centred uncertainty approximation, not covariance about the particle mean, and does not fully describe a multimodal posterior.

After a scan update, the matrix is cached before resampling or random injection. Prediction, global reset, and accepted map changes invalidate it. Identical maps and rejected map changes retain it.

`localization_node` places this matrix, including cross terms, into the x/y/yaw rows and columns of `/tdgh/pf_pose`. The remaining z/roll/pitch entries are zero under the planar-model assumption.

`get_spread()` retains its existing circular-standard-deviation definition. Opposite headings may produce infinite circular spread while the wrapped pose-error matrix remains finite.

Particles are published through `get_particles_world()` in the map frame. Internal particle coordinates remain map-local.

Host-side tests cover these behaviours. Augmented-filter compatibility, ROS service registration, generated messages, and Gazebo integration require separate validation.
