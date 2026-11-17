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
## Particle filter handoff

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
