# Group 20 standalone 2D prototype

## Run on Windows

Open PowerShell in this directory. For a fresh checkout with Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe demo.py --stage all --show
.\.venv\Scripts\python.exe demo_localisation.py --show
```

The navigation demo covers A*, frontier selection and ask/no-ask rules. The localisation demo uses its own fixed synthetic map, noisy odometry and simulated lidar. To save figures without opening a window, omit `--show`.
## Particle filter recovery experiment

Run from the `Kun_navigation` directory after installing the dependencies above:

```powershell
.\.venv\Scripts\python.exe demo_recovery.py --seed 0
```

Change `--seed` to select a different random seed. By default, the script saves the plot and exits without opening a window. Add `--show` to display the plot:

```powershell
.\.venv\Scripts\python.exe demo_recovery.py --seed 0 --show
```

Run seeds 0–4 automatically and save individual plots, logs and a CSV summary:

```powershell
.\.venv\Scripts\python.exe batch_recovery.py
```

To choose seeds explicitly:

```powershell
.\.venv\Scripts\python.exe batch_recovery.py --seeds 5 6 7 8 9
```

Results are saved in `results`. Each run updates the plot and log for its seed. The CSV filename includes the selected seeds, for example `recovery_summary_seeds_0_1_2_3_4.csv`. Unrecovered runs have an empty recovery-count field and are excluded from the mean and median; the success rate includes all completed runs. Recovery counts include the five-observation confirmation period.

This experiment compares random particle injection enabled and disabled. Both filters start with the same particles near a known initial pose and receive the same simulated lidar observations. At observation index 20, the robot is teleported without reporting the displacement through odometry.

Recovery is confirmed when position error is at most 0.3 m and heading error is at most 15 degrees for five consecutive observations.

| Seed | Injection OFF | Injection ON: observations to confirm recovery |
| --- | --- | --- |
| 0 | Not recovered | 15 |
| 1 | Not recovered | 9 |
| 2 | Not recovered | 7 |
| 3 | Not recovered | 6 |
| 4 | Not recovered | 5 |

With injection enabled, recovery succeeded in 5/5 runs, taking a mean of 8.4 observations and a median of 7. These counts include the five-observation confirmation period. Without injection, recovery was not confirmed within 80 post-teleport observations in any run.

These results cover one fixed 2D map and teleport scenario across five random seeds. They do not establish performance in other environments. ROS2/Gazebo recovery testing remains pending.
## Multi-scenario recovery evaluation

We evaluated three teleport poses, two sensor noise levels and seeds 0–4 on the same fixed 2D map: 30 paired trials, with injection ON and OFF in each trial.

Teleport poses are (x metres, y metres, yaw radians):

- A: (4.4, 3.4, 1.2)
- B: (3.4, 1.3, 2.4)
- C: (6.8, 3.4, -1.2)

| Pose | Sensor noise standard deviation (m) | ON recovered | OFF recovered | ON mean observations, successful runs only |
| --- | --- | --- | --- | --- |
| A | 0.02 | 5/5 | 0/5 | 8.4 |
| A | 0.05 | 5/5 | 0/5 | 8.0 |
| B | 0.02 | 5/5 | 0/5 | 12.4 |
| B | 0.05 | 5/5 | 0/5 | 12.2 |
| C | 0.02 | 4/5 | 0/5 | 39.5 |
| C | 0.05 | 4/5 | 0/5 | 39.0 |

Overall, injection ON recovered in 28/30 trials (93.3%). Injection OFF did not meet the recovery criterion within 80 post-teleport observations in any trial.

Recovery requires position error <= 0.3 m and heading error <= 15 degrees for five consecutive observations. Counts include this confirmation period. Means exclude unsuccessful trials and must be read alongside the recovery counts.

Pose C produced slower recovery and one unsuccessful trial at each noise level. These results support the benefit of random injection in the tested scenarios, but do not establish guaranteed recovery or that higher noise improves performance.

Run from the Kun_navigation directory:

```powershell
.\.venv\Scripts\python.exe batch_recovery.py --teleport-pose 3.4 1.3 2.4 --sensor-noise 0.02
```

Replace the pose and noise arguments to reproduce each table row. The default seeds are 0–4. Non-default scenarios save plots, logs and a CSV summary under results/pose_<x>_<y>_<yaw>_noise_<noise>/. The original default scenario uses results/.

The robot is stationary before and after teleportation. All trials use one fixed synthetic map; no ROS2/Gazebo or physical-robot validation is claimed.
### Unsuccessful recovery cases

Both unsuccessful injection-ON trials occurred at pose C, seed 1, with sensor noise standard deviations of 0.02 m and 0.05 m.

The plots show a brief reduction in position error after teleportation, but the position and heading criteria were not maintained together for five consecutive observations. The estimate subsequently remained far from the true pose, with position error around 5.8 m and heading error near 180 degrees until the end of the trial.

These observations are consistent with a persistent incorrect pose estimate. The plots alone do not establish whether the cause was scan ambiguity, particle depletion or another mechanism. Diagnosing the cause would require inspecting particle distributions and measurement scores.

Both unsuccessful trials are retained in the reported 28/30 recovery count. A temporary reduction in position error is not counted as recovery.
## Shared core particle filter interface

For integration with the shared project code, import `ParticleFilter` from `core.particle_filter`. Run from the repository root, or install the project so that `core` is importable.

The following is an integration template. The map and sensor variables must be supplied by the caller.

```python
from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter

# Initialise once with a fixed, known map.
grid = OccupancyGrid(
    map_data,
    resolution=resolution_m,
    origin=(origin_x_m, origin_y_m),
)
pf = ParticleFilter(
    grid,
    n_particles=2000,
    random_injection=True,
    seed=42,
)
pf.max_range = laser_range_max_m
pf.injection_fraction = 0.05

# For the first scan, update without a motion prediction.
pf.update(scan_ranges, scan_angles)
x, y, yaw = pf.estimate()

# For each subsequent time-aligned odometry/scan pair:
pf.predict((forward_m, left_m, turn_rad))
pf.update(scan_ranges, scan_angles)
x, y, yaw = pf.estimate()
```

### Map and coordinate conventions

- Map values must be -1 unknown, 0 free or 100 occupied. Convert other occupancy encodings before constructing the grid.
- The map must contain both free cells and known obstacles.
- Array indexing is [row, column]. Positive x follows increasing columns; positive y follows increasing rows.
- The origin is the world position of the lower-left corner of cell [0, 0]. Only axis-aligned maps are supported; rotated map origins require conversion.
- Positions and ranges are in metres. Angles are in radians, positive counterclockwise.
- `estimate()` returns world coordinates, including the map origin offset. Internal particle x/y coordinates are local to the map origin.
- The filter copies the map at construction. Updating the caller's map does not update the filter's obstacle model.

### Motion and scan inputs

- `predict()` accepts one tuple: (forward, left, turn). Supply displacement since the previous scan, expressed in the previous robot frame, not absolute odometry coordinates or velocities.
- `update()` accepts ranges first, angles second. Both must be matching one-dimensional sequences.
- Beam angles are relative to the robot's forward axis. The current model assumes a scanner at the robot centre; sensor translation offsets are not handled.
- Set `max_range` to the scanner's maximum range. Only finite, positive readings below this value and with finite beam angles contribute obstacle-hit evidence.
- The caller is responsible for scan/odometry time alignment and sensor-frame conversion.

### Resampling and recovery

- Shared `update()` already performs resampling. Do not add a separate `resample()` call to the normal update loop.
- `estimate()` after `update()` returns the cached highest-weight pose from before resampling, not the mean of all particles.
- With random injection enabled, the configured fraction is replaced by random free-space particles after each update. These particles are evaluated by the next scan.
- If all hypotheses are invalid, injection enabled triggers a full random replacement and retries the scan. With injection disabled, this condition raises `ValueError`.
- Construction samples particles globally across free space. The recovery demo explicitly initialises both filters near the same known pose; global initialisation is a different experiment.
- In a kidnapping test, do not supply the new ground-truth pose or teleport displacement to the filter. Ground truth is used only for evaluation.

ROS2/Gazebo integration still requires agreement on map orientation and occupancy conversion, sensor transforms, timestamps and odometry deltas. Integrated recovery, battery use and return-to-dock behaviour remain unvalidated.

## Legacy standalone particle filter interface

The interface below is retained for the standalone `navigation.particle_filter` wrapper. Its constructor and method signatures differ from the shared `core` interface above.


Import `ParticleFilter` from `navigation.particle_filter`. Initialise it once with a known occupancy grid, its cell size in metres and a particle count. It samples initial poses uniformly across free space. Grid values are -1 unknown, 0 free, 100 occupied. The grid uses [row, column]. The localisation frame places its origin at the lower-left corner of cell [0, 0], x along increasing columns, y along increasing rows and positive angles counterclockwise. A cell centre is at ((column + 0.5) * resolution, (row + 0.5) * resolution).

For each time-aligned odometry/scan pair:

```python
pf.predict(forward, left, turn)
pf.update(angles, ranges, max_range)
x, y, yaw = pf.estimate()
pf.resample()
```

- Supply the displacement since the previous scan in the **previous robot frame** (forward and left in metres, turn in radians). For an initial scan, skip prediction.
- Provide matching 1D sequences of beam angles relative to the robot's forward axis (radians) and ranges (metres). The prototype assumes a scanner centred on the robot. It scores finite positive obstacle hits below max_range. The output is the highest-weight sampled pose before resampling.
- To trial recovery, call `pf.inject_random(fraction)` in place of the final resample on selected cycles. For example, 0.1 replaces 10% of the cloud with random free-space poses after resampling. This is an interface example. The experiment owner chooses the fraction and trigger. Injected particles are evaluated by the following scan.
- For Gazebo, agree on map origin/orientation, occupancy conversion, sensor frame and timestamp handling before connecting. Ground truth is only for evaluation. A teleport in a kidnapping test should not be given to the filter as an odometry displacement.
- The fixed-seed demo reports position RMSE over 31 poses and final position error, and saves results/localisation_demo.png. Recovery time, battery cost and successful return to dock still require the team's integrated experiment.
