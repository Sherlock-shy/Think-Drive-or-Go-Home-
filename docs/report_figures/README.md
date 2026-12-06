# Figures of the report

The scripts that draw the four figures of our report from files in this repository. Run them from the repository root.

| Figure | Script | Output | Drawn from |
|---|---|---|---|
| Fig. 1: ROS 2 node graph | `make_node_graph.py` | `node_graph.svg` | the node list in `ros2_ws/src/tdgh_ros/` (drawn by hand in the script) |
| Fig. 2: relocalisation after the kidnap | `make_charts.py` | `kidnap_relocalised.png` | `experiments/results/kidnap_return/trials.csv` |
| Fig. 3: SLAM maps of two Gazebo runs | `make_slam_maps.py` | `slam_maps.svg` | `experiments/results/gazebo/runs/house/c4_small_r2/` and `runs/buildings/c_b1005_small_r1/` (`map.pgm`, `map.yaml`) |
| Fig. 4: success by battery, 2D and Gazebo | `make_charts.py` | `gazebo_vs_2d.png` | `experiments/results/gazebo/runs.csv` and `experiments/results/gazebo/as_run/tables/buildings/building_summary_all.md` |

```
python docs/report_figures/make_node_graph.py
python docs/report_figures/make_slam_maps.py
python docs/report_figures/make_charts.py
```

- `make_node_graph.py` and `make_slam_maps.py` need only the standard library. `make_charts.py` needs numpy and matplotlib (`pip install matplotlib`).
- `make_charts.py` prints every count it plots, so the figures can be checked against the result files: 2D 21/30, 28/30, 30/30; Gazebo buildings 16/120, 10/30, 12/30; Gazebo house 20/30, 28/30, 30/30; relocalised 289, 266, 209, 94 and 0 of 500.
- Fig. 2: the 500 kidnapped returns of each method; relocalised means 5 scans in a row within 0.3 m and 15 degrees of the true pose; bands are 95% bootstrap intervals over buildings (seed 0); the axis stops at 300 scans, and 5 runs relocalised later.
- Fig. 4: all three controllers pooled; a run that the run script stopped counts as a failure; whiskers are 95% Wilson intervals.
- The PNGs of Fig. 1 and Fig. 3 in the report are these SVGs rendered at 6 and 7 pixels per point.
