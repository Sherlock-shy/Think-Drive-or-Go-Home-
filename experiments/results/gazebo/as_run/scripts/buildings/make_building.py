"""Buildings of the 2D simulator as Gazebo worlds (5 Dec, written by Claude).

    python make_building.py <first map> <how many> <folder>       (from the repo root)

Map 1000 is the first test building of Table I. For every building it writes
  <name>.world    the walls as boxes, as thick as in sim2d (0.5 m) and 1 m high; the rest as in turtlebot3_house.world
  <name>.json     start, target, floor area and the object list for object_node ("name x y", metres in the world)
  <name>.txt      a picture of the building in letters
Objects are named points without a body, as in sim2d and as in the team's list for the house.
"""
import json
import sys
from pathlib import Path

import numpy as np

from core.grid import FREE, OCCUPIED
from experiments.harness import episode_seed
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv
from sim2d.floorplan import to_ascii

HEAD = """<?xml version="1.0"?>
<sdf version="1.8">
  <world name="default">
    <scene><shadows>0</shadows></scene>
    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <ode>
        <solver><type>quick</type><iters>150</iters><precon_iters>0</precon_iters><sor>1.400000</sor><use_dynamic_moi_rescaling>1</use_dynamic_moi_rescaling></solver>
        <constraints><cfm>0.00001</cfm><erp>0.2</erp><contact_max_correcting_vel>2000.000000</contact_max_correcting_vel><contact_surface_layer>0.01000</contact_surface_layer></constraints>
      </ode>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"></plugin>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"></plugin>
    <include><uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Ground Plane</uri></include>
    <include><uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Sun</uri></include>
    <model name="building">
      <static>1</static>
      <link name="walls">
"""
TAIL = "      </link>\n    </model>\n  </world>\n</sdf>\n"
WALL_M = 1.0  # height


def boxes(grid):
    """The occupied cells as few rectangles (row0, col0, rows, cols), each cell in exactly one."""
    left = grid == OCCUPIED
    out = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if not left[r, c]:
                continue
            w = 1
            while c + w < grid.shape[1] and left[r, c + w]:
                w += 1
            h = 1
            while r + h < grid.shape[0] and left[r + h, c:c + w].all():
                h += 1
            # a single column is better continued downwards than cut off by a one-cell run
            if w > 1:
                h1 = 1
                while r + h1 < grid.shape[0] and left[r + h1, c]:
                    h1 += 1
                if h1 > w * h:
                    w, h = 1, h1
            left[r:r + h, c:c + w] = False
            out.append((r, c, h, w))
    return out


def main(first, count, folder):
    env = TDGHEnv(Sim2DConfig())
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(first, first + count):
        env.reset(seed=episode_seed(0, i, "test"))
        plan, res, name = env.plan, env.plan.resolution, f"building_{i}"
        rects = boxes(plan.grid)
        covered = np.zeros(plan.grid.shape, dtype=int)
        walls = ""
        for k, (r, c, h, w) in enumerate(rects):
            covered[r:r + h, c:c + w] += 1
            pose = f"{(c + w / 2) * res:.3f} {(r + h / 2) * res:.3f} {WALL_M / 2} 0 0 0"
            shape = f"<geometry><box><size>{w * res:.3f} {h * res:.3f} {WALL_M}</size></box></geometry>"
            walls += (f'        <collision name="c{k}"><pose>{pose}</pose>{shape}</collision>\n'
                      f'        <visual name="v{k}"><pose>{pose}</pose>{shape}<material><ambient>0.8 0.8 0.75 1</ambient><diffuse>0.8 0.8 0.75 1</diffuse></material></visual>\n')
        assert ((covered == 1) == (plan.grid == OCCUPIED)).all() and covered.max() == 1
        (folder / f"{name}.world").write_text(HEAD + walls + TAIL, encoding="utf-8", newline="\n")
        xy = lambda cell: (round((cell[1] + 0.5) * res, 3), round((cell[0] + 0.5) * res, 3))
        objects = [f"{n} {xy(cell)[0]} {xy(cell)[1]}" for n, cell in plan.objects + [(plan.target_name, plan.target_cell)]]
        info = dict(name=name, map_index=i, start=xy(plan.dock), target=plan.target_name, target_xy=xy(plan.target_cell),
                    map_area_m2=round(float((plan.grid == FREE).sum()) * res * res, 1), rooms=len(plan.rooms),
                    shortest_run_m=round(plan.optimal_path_m, 1), boxes=len(rects), objects=objects)
        (folder / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
        (folder / f"{name}.txt").write_text(to_ascii(plan) + "\n", encoding="utf-8", newline="\n")
        print(name, {k: v for k, v in info.items() if k in ("start", "target", "target_xy", "map_area_m2", "rooms", "shortest_run_m", "boxes")})


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
