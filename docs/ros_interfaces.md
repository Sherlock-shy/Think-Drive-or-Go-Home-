# ROS 2 interfaces (agreed contract)

Every node is a thin wrapper: the logic lives in `core/` (no `rclpy`), the node only converts messages. Until your `core/` code is written, your node runs a placeholder from `ros2_ws/src/tdgh_ros/tdgh_ros/fallbacks.py` and logs a warning once. When your `core/` function stops raising `NotImplementedError`, the node uses it. **You should not need to edit ROS code to plug in.**

Topic names live in one place: `tdgh_ros/common.py`. Custom types are in the `tdgh_interfaces` package.

## Who owns what

| Node | Owner | Wraps | Inputs | Outputs |
|---|---|---|---|---|
| Gazebo + TurtleBot3, slam_toolbox, Nav2 | Suleiman | — | — | `/scan`, `/odom`, `/tf`, `/map`, Nav2 actions |
| `frontier_node` | Suleiman | `core.frontier.detect_frontiers` | `/map` | `/tdgh/frontiers`, `/tdgh/frontier_markers` |
| `planner_node` | Kun | `core.planner.astar` | `/map`, TF | service `/tdgh/compute_path`, `/tdgh/planned_path` |
| `localization_node` | Kun | `core.particle_filter.ParticleFilter` | `/odom`, `/scan`, `/map` | `/tdgh/pf_pose`, `/tdgh/particles` |
| `battery_node` | Jiayi | `core.battery.Battery` | `/odom`, `/tdgh/energy_events`, `/tdgh/compute_path` | `/tdgh/battery`, `/battery_state` |
| `llm_node` | Abdulrahman | `core.llm.*Ranker` | — | action `/tdgh/rank_frontiers`, `/tdgh/energy_events` |
| `policy_node` | Ho Siu | `core.policies.*` (DQN, baselines) | — | service `/tdgh/decide` |
| `mission_node` | Suleiman | `core.shield`, `core.reward.Outcome` | all of the above | `/tdgh/decision`, `/tdgh/episode_outcome`, Nav2 goals |

## Topics, services, actions

| Name | Type | Producer → consumer | Notes |
|---|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | slam_toolbox → frontier, planner, PF, mission | Reliable + transient-local QoS (`common.MAP_QOS`). Row 0 is the bottom of the map. Updated every 2 s. |
| `/scan` | `sensor_msgs/LaserScan` | Gazebo → PF, mission, Nav2 | Sensor-data QoS |
| `/odom` | `nav_msgs/Odometry` | Gazebo → battery, PF | |
| `/tf` | | Gazebo (odom→base_footprint), slam_toolbox (map→odom) | The PF must **not** publish map→odom while SLAM runs |
| `/tdgh/frontiers` | `tdgh_interfaces/FrontierArray` | frontier → mission | `centroid` in the map frame (m) and `row`/`col` cell |
| `/tdgh/compute_path` | srv `nav_msgs/GetPlan` | planner ← battery, mission | An empty `start.header.frame_id` means "from the robot's current pose". An empty `plan` means unreachable |
| `/tdgh/pf_pose` | `geometry_msgs/PoseWithCovarianceStamped` | PF → (evaluation) | Placeholder publishes the odom pose in frame `odom` |
| `/tdgh/particles` | `geometry_msgs/PoseArray` | PF → RViz | Published if `ParticleFilter` has a `particles` (N×3) attribute |
| `/tdgh/battery` | `tdgh_interfaces/BatteryStatus` | battery → mission | 2 Hz. `energy_to_dock_wh` = `energy_for_distance(A* path length to the dock)`; NaN until known |
| `/battery_state` | `sensor_msgs/BatteryState` | battery → tools | Same data as a standard type |
| `/tdgh/energy_events` | `tdgh_interfaces/EnergyEvent` | llm → battery | `source="llm"` triggers `Battery.drain_llm_call()` |
| `/tdgh/rank_frontiers` | action `tdgh_interfaces/RankFrontiers` | llm ← mission | An action, so ASK_DRIVE keeps driving and can cancel. `ranking` = indices into `goal.frontiers`, best first |
| `/tdgh/decide` | srv `tdgh_interfaces/Decide` | policy ← mission | `observation` is in `core.types.OBS_FIELDS` order. `action` is a `core.types.Action` **value** (not an index into `ACTION_SETS`) |
| `/tdgh/decision` | `tdgh_interfaces/Decision` | mission → rosbag | One per decision point: observation, requested and executed action, shield flag, Q-values |
| `/tdgh/object_found` | `std_msgs/Bool` | (perception, TBD) → mission | `true` sends the robot home and makes the episode a SUCCESS when it arrives |
| `/tdgh/episode_outcome` | `std_msgs/String` | mission → logging | A `core.reward.Outcome` value |
| `navigate_to_pose`, `follow_path` | Nav2 actions | mission → Nav2 | `follow_path` is used with `use_custom_planner:=true`, so the robot drives Kun's A* path |

Frames: `map` (SLAM, origin = spawn pose = **dock**), `odom`, `base_footprint`.

## Owner notes

- **Kun (A*/PF).** `astar(grid, start, goal)` gets `core.grid.OccupancyGrid(data, resolution, origin)` straight from `/map` (values -1/0/100, `data[row, col]`). Unknown cells are `-1`: decide whether A* may cross them, because frontiers sit next to unknown space. `ParticleFilter.predict(odom_delta)` gets `(forward_m, left_m, dtheta_rad)` in the previous robot frame. `update(ranges, angles)` gets numpy arrays, and `ranges` may contain `inf`.
- **Jiayi (battery).** The node calls `drain_drive(m)` on every odom update, `drain_idle(s)` at 2 Hz (sim time), and `drain_llm_call()` per LLM event. Put your calibrated numbers in `ros2_ws/src/tdgh_ros/config/tdgh.yaml`.
- **Abdulrahman (LLM).** Choose the backend with `llm_backend:=live|recorded|stub`. In Docker, Ollama on the Mac is reachable at `http://host.docker.internal:11434` (`OLLAMA_HOST`). Your ranker runs in a worker thread and can block.
- **Ho Siu (DQN).** Run `policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt`. The node calls `DQNPolicy.from_checkpoint`, so 3- and 4-action agents and battery-blind agents work unchanged.

## Open items (need a team decision)

1. **`llm_score_ambiguity`** has no ROS source yet. `mission_node` sends 0.5. It needs a per-frontier score, from the LLM or a heuristic, and the same definition as `sim2d`.
2. **Observation scaling** (`max_frontiers`, `max_llm_latency_s`, `max_query_gap_s`, `map_area_m2`) lives in `tdgh.yaml` and must match the values the agent was trained with.
3. **Object detection.** Nothing publishes `/tdgh/object_found` yet. Options: a Gazebo ground-truth distance check, or a camera detector.

## Safe frontier approach targets

`/tdgh/frontiers` now publishes safe approach targets rather than the original boundary cells. Each target's `size` still describes its original frontier group. Robot-to-target reachability and sensor visibility require separate validation.

`FrontierArray` contains:
- `frontiers`: approach targets after clearance filtering.
- `raw_frontier_count`: frontier groups meeting `min_size`, before clearance filtering.
- `detection_valid`: whether the detection status is available.

These fields describe the same map snapshot. An empty target list alone does not mean exploration is complete.

The frontier and planner nodes both use `clearance_m: 0.20`. Padding is conservative and square, rounds up to whole cells, and treats unknown cells and map boundaries as blocked. Frontier approach search is limited by `max_standoff_m: 0.60`, measured as travel distance through known free cells.

When no candidate is available, the mission node:
- Returns home with `HOME_NO_OBJECT` if valid detection reports zero qualifying frontier groups.
- Otherwise waits for updated targets.
- Attempts return with `TIMEOUT` after `frontier_wait_timeout_s: 30.0`.
- Resumes decision-making if a candidate becomes available.

This changes the `FrontierArray` message definition and the meaning of its target coordinates. Rebuild `tdgh_interfaces` and `tdgh_ros`, and restart all communicating nodes together.

Validation so far is host-side logic testing. ROS message generation, middleware communication, target visibility, and Gazebo/Nav2 execution remain to be validated.

## Particle filter reset and pose uncertainty

`/tdgh/reset_global` uses `std_srvs/srv/Trigger`. It redistributes particles over free space in the current accepted map, clears posterior caches, and resets the odometry baseline. It does not move the robot or use its ground-truth pose. The response reports failure if the filter is unavailable or the reset operation fails.

`ParticleFilter.get_pose_covariance()` returns an independent 3×3 matrix for x, y, and yaw. It is the weighted second moment of particle errors about the reported highest-weight pose, with wrapped yaw errors. It is an estimate-centred uncertainty approximation, not covariance about the particle mean, and does not fully describe a multimodal posterior.

After a scan update, the matrix is cached before resampling or random injection. Prediction, global reset, and accepted map changes invalidate it. Identical maps and rejected map changes retain it.

`localization_node` places this matrix, including cross terms, into the x/y/yaw rows and columns of `/tdgh/pf_pose`. The remaining z/roll/pitch entries are zero under the planar-model assumption.

`get_spread()` retains its existing circular-standard-deviation definition. Opposite headings may produce infinite circular spread while the wrapped pose-error matrix remains finite.

Particles are published through `get_particles_world()` in the map frame. Internal particle coordinates remain map-local.

Host-side tests cover these behaviours. Augmented-filter compatibility, ROS service registration, generated messages, and Gazebo integration require separate validation.