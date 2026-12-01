"""Which objects the robot has seen, so that frontiers in Gazebo carry object names.

The LLM ranks frontiers by the objects seen near them (core/llm/prompt.py), and
a mission ends in SUCCESS once the target has been seen. sim2d works both out
from the robot's own map (sim2d/env.py, _decision_point and _scan): an object
counts as seen once its cell is known, and the target counts as found the same
way. In Gazebo core.frontier.detect_frontiers leaves nearby_objects empty and
no sensor names objects. SemanticMap applies the sim2d rule to the SLAM map,
so the frontier labels, the LLM prompt and the found flag mean the same in
Gazebo as in training. In ROS, object_node keeps the SemanticMap and publishes
the seen objects and the found flag; frontier_node labels its frontiers from
those objects with label_frontiers(), the function behind label().

The rule. Objects are named points standing on free floor, as in
sim2d/floorplan.py. An object counts as seen once the robot's map shows FREE
floor within seen_radius_m of it with nothing solid in between: the straight
line from that FREE cell's centre to the object must touch no OCCUPIED cell.
Its own cell counts when it is FREE. A cell only becomes FREE after a laser
beam has crossed it, so an object out of the laser's range stays unseen, and
a wall mapped from the next room blocks the line, so it hides what stands on
its other side.

  * With seen_radius_m = 0 this is exactly the sim2d rule (a sim2d object's
    cell is free floor, so "known" there means FREE).
  * The default, 0.25 m, suits Gazebo's 0.05 m cells: the object's spot is
    then about as big as one 0.5 m sim2d cell, so a few cells the laser
    happened to miss do not hide an object standing in mapped floor. Keep
    the radius to a few cells: every free cell near the object is checked
    against every solid one, so the work grows quickly with the radius.
  * Once seen, an object stays seen, even if SLAM later redraws that part of
    the map.
  * An object's point must be free floor where a camera would recognise it,
    for example just in front of a fridge, never the origin of a solid
    model: an object whose point lies in, or on the edge of, an OCCUPIED
    cell can never be seen. on_obstacles(grid) lists such objects, to check
    the world's object list.

What leaves this class. update() and seen report seen cue objects only, and
label() attaches only seen cue objects to frontiers, never the target. The
class has to know where every object is, because it plays the part of the
robot's camera, but nothing about an unseen object, and nothing about where
the target is, reaches the frontiers or the LLM prompt.
tests/test_semantic_map.py checks this end to end through
core.llm.prompt.build_prompt. on_obstacles() is a set-up check for the
object list and must never feed the robot.

A world's object list. parse_objects() reads it as 'name x y' lines (the form
object_node's `objects` parameter takes), and SemanticMap.from_world() builds
the SemanticMap of one mission from it: every cue object, plus the one target
the mission looks for.

Names use the sim2d vocabulary: cue objects from core.features.ROOM_CUES and
the target from core.features.ROOM_TARGETS, so a policy trained in sim2d and
the LLM see the same kind of labels in Gazebo.

Frames. Gazebo gives object positions in its world frame. slam_toolbox starts
its map frame on the odom frame, and odometry starts at the robot's spawn
pose, the dock, so world_to_map turns world positions into map positions from
the spawn pose. core.grid takes the map as unrotated (origin yaw 0), as
slam_toolbox publishes it. Positions are kept in metres, not cells, because
the SLAM map grows and moves its origin; label() therefore needs frontiers
found on the same map as the grid it is given.

Pure Python and numpy, no ROS imports.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from core.features import ROOM_CUES, TARGET_ROOM, attach_nearby_objects, target_room_type
from core.grid import FREE, OCCUPIED, OccupancyGrid
from core.llm.prompt import normalise_label
from core.types import Frontier

# sim2d's nearby_radius_m and max_objects_per_frontier (sim2d/config.py);
# tests/test_semantic_map.py keeps them equal.
NEARBY_RADIUS_M = 3.0
MAX_OBJECTS_PER_FRONTIER = 3
# A distance this close to a limit counts as on it (cell centres carry rounding error).
TOLERANCE_M = 1e-9

_CUE_NAMES = frozenset(name for names in ROOM_CUES.values() for name in names)


def world_to_map(x: float, y: float, spawn: tuple[float, float, float]) -> tuple[float, float]:
    """A Gazebo world position (metres) in the SLAM map frame.

    spawn is the robot's spawn pose (x, y, yaw) in the world frame. The map
    frame starts there: its origin is the spawn point and its x axis points
    the way the robot faced.
    """
    if len(spawn) != 3:
        raise ValueError(f"spawn must be (x, y, yaw), got {spawn!r}")
    x0, y0, yaw = (float(v) for v in spawn)
    x, y = float(x), float(y)
    if not all(math.isfinite(v) for v in (x, y, x0, y0, yaw)):
        raise ValueError(f"the position and the spawn pose must be finite, got ({x}, {y}) and {spawn!r}")
    dx, dy = x - x0, y - y0
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


@dataclass(frozen=True)
class MapObject:
    """A named object at (x, y) metres in the map frame.

    The name is normalised as the prompt does it ("Fridge_2" -> "fridge").
    """
    name: str
    x: float
    y: float

    def __post_init__(self):
        name = normalise_label(self.name)
        if not name:
            raise ValueError(f"object name {self.name!r} has no words left after normalising")
        x, y = float(self.x), float(self.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"object {name!r} needs a finite position, got ({self.x}, {self.y})")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)


def parse_objects(specs: Iterable[str]) -> list[tuple[str, float, float]]:
    """'name x y' lines as (name, x, y) tuples, e.g. object_node's `objects` parameter.

    The name is everything before the last two fields, so it may contain
    spaces ("washing machine 1.75 4.6"). x and y must be finite numbers
    (metres). Names are checked later, by SemanticMap.from_world.
    """
    out = []
    for spec in specs:
        if not isinstance(spec, str):
            raise TypeError(f"each object must be a str 'name x y', got {type(spec).__name__}")
        parts = spec.strip().rsplit(None, 2)
        try:
            if len(parts) != 3:
                raise ValueError
            x, y = float(parts[1]), float(parts[2])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except ValueError:
            raise ValueError(f"object {spec!r} is not 'name x y' with x and y finite numbers") from None
        out.append((parts[0], x, y))
    return out


def label_frontiers(frontiers: Iterable[Frontier], grid: OccupancyGrid, seen: Iterable[MapObject],
                    radius_m: float = NEARBY_RADIUS_M,
                    max_per_frontier: int = MAX_OBJECTS_PER_FRONTIER) -> list[Frontier]:
    """Copies of `frontiers` whose nearby_objects name the `seen` objects near them.

    Frontier centroids are (row, col) cells of `grid`; seen objects are
    MapObjects in the map frame, e.g. SemanticMap.seen. Each seen object goes
    to its nearest frontier within radius_m metres, at most max_per_frontier
    names per frontier, nearest first: sim2d's rule,
    core.features.attach_nearby_objects.
    """
    _check_grid(grid)
    seen = tuple(seen)
    for obj in seen:
        if not isinstance(obj, MapObject):
            raise TypeError(f"seen objects must be MapObject instances, got {type(obj).__name__}")
    radius = float(radius_m)
    if not (math.isfinite(radius) and radius >= 0.0):
        raise ValueError(f"radius_m must be finite and >= 0, got {radius_m!r}")
    if (isinstance(max_per_frontier, bool) or not isinstance(max_per_frontier, (int, np.integer))
            or max_per_frontier < 0):
        raise ValueError(f"max_per_frontier must be an int >= 0, got {max_per_frontier!r}")
    cells = [(obj.name, grid.world_to_cell(obj.x, obj.y)) for obj in seen]
    return attach_nearby_objects(list(frontiers), cells, (radius + TOLERANCE_M) / grid.resolution,
                                 int(max_per_frontier))


def _check_grid(grid) -> None:
    if not isinstance(grid, OccupancyGrid):
        raise TypeError(f"grid must be a core.grid.OccupancyGrid, got {type(grid).__name__}")


class SemanticMap:
    """Which cue objects the robot has seen, and whether it has found the target.

    SemanticMap(cues, target, seen_radius_m=0.25): cues are the scene's cue
    objects and target the object the robot is looking for, all MapObjects in
    the map frame. Call update(grid) with every new SLAM map, then
    label(frontiers, grid) to give the frontiers the names of the seen objects
    near them.
    """

    def __init__(self, cues: Iterable[MapObject], target: MapObject, seen_radius_m: float = 0.25):
        cues = tuple(cues)
        for obj in (*cues, target):
            if not isinstance(obj, MapObject):
                raise TypeError(f"objects must be MapObject instances, got {type(obj).__name__}")
        for obj in cues:
            if obj.name not in _CUE_NAMES:
                raise ValueError(f"unknown cue object {obj.name!r}: use a name from "
                                 "core.features.ROOM_CUES, as sim2d does")
        target_room_type(target.name)  # ValueError if the name is not a target object
        radius = float(seen_radius_m)
        if not (math.isfinite(radius) and radius >= 0.0):
            raise ValueError(f"seen_radius_m must be finite and >= 0, got {seen_radius_m!r}")
        self.cues: tuple[MapObject, ...] = cues
        self.target = target
        self.seen_radius_m = radius
        self._seen: list[int] = []  # indices into cues, in the order they were first seen
        self._found = False

    @classmethod
    def from_world(cls, objects: Iterable[tuple[str, float, float]], target: str,
                   spawn: tuple[float, float, float], seen_radius_m: float = 0.25) -> SemanticMap:
        """The SemanticMap of one mission, from a world's object list in world coordinates.

        objects holds (name, x, y) for every labelled object of the world, as
        parse_objects returns them: cue objects, named from
        core.features.ROOM_CUES, and the targets of the missions the world
        offers, named from ROOM_TARGETS. Every cue is kept. Of the targets only
        `target` is kept, and it must be listed exactly once; the others are
        left out, because a sim2d building holds a single target. Any other
        name is an error. Positions go into the map frame with
        world_to_map(x, y, spawn).
        """
        wanted = normalise_label(target)
        target_room_type(wanted)  # ValueError if the mission's target is not a target object
        cues, targets = [], []
        for name, x, y in objects:
            obj = MapObject(name, *world_to_map(x, y, spawn))
            if obj.name in _CUE_NAMES:
                cues.append(obj)
            elif obj.name == wanted:
                targets.append(obj)
            elif obj.name not in TARGET_ROOM:
                raise ValueError(f"unknown object {obj.name!r}: name it from core.features.ROOM_CUES "
                                 "or ROOM_TARGETS, as sim2d does")
        if not targets:
            raise ValueError(f"the target {wanted!r} is not in the object list")
        if len(targets) > 1:
            raise ValueError(f"the target {wanted!r} is listed {len(targets)} times: list it once")
        return cls(cues, targets[0], seen_radius_m)

    @property
    def seen(self) -> tuple[MapObject, ...]:
        """The cue objects seen so far, in the order they were first seen."""
        return tuple(self.cues[i] for i in self._seen)

    @property
    def found(self) -> bool:
        """True once the target has been seen. It stays True."""
        return self._found

    def update(self, grid: OccupancyGrid) -> list[MapObject]:
        """Look at the latest map; return the cue objects seen for the first time."""
        _check_grid(grid)
        done = set(self._seen)
        new = [i for i, obj in enumerate(self.cues) if i not in done and self._in_view(grid, obj)]
        self._seen.extend(new)
        if not self._found:
            self._found = self._in_view(grid, self.target)
        return [self.cues[i] for i in new]

    def label(self, frontiers: Iterable[Frontier], grid: OccupancyGrid, radius_m: float = NEARBY_RADIUS_M,
              max_per_frontier: int = MAX_OBJECTS_PER_FRONTIER) -> list[Frontier]:
        """Copies of `frontiers` whose nearby_objects name the seen cue objects near them.

        label_frontiers with this map's seen cue objects. The target never takes part.
        """
        return label_frontiers(frontiers, grid, self.seen, radius_m, max_per_frontier)

    def on_obstacles(self, grid: OccupancyGrid) -> list[MapObject]:
        """Objects, the target included, whose point lies in or on the edge of an OCCUPIED cell of `grid`.

        Such an object stands on something solid instead of free floor, so it
        can never be seen: move its point in the object list. A set-up check
        (for a warning), never an input for the robot.
        """
        _check_grid(grid)
        n_rows, n_cols = grid.data.shape
        out = []
        for obj in (*self.cues, self.target):
            cells = {grid.world_to_cell(obj.x + sx, obj.y + sy)
                     for sx in (-TOLERANCE_M, TOLERANCE_M) for sy in (-TOLERANCE_M, TOLERANCE_M)}
            if any(0 <= row < n_rows and 0 <= col < n_cols and grid.data[row, col] == OCCUPIED
                   for row, col in cells):
                out.append(obj)
        return out

    def _in_view(self, grid: OccupancyGrid, obj: MapObject) -> bool:
        """True when grid shows FREE floor within seen_radius_m of obj with a clear line to it.

        The candidates are the FREE cells whose centre lies within
        seen_radius_m of obj, and obj's own cell when it is FREE. One is enough
        when the straight line from its centre to obj touches no OCCUPIED cell,
        each OCCUPIED cell taken as a closed square (a line through the corner
        where two wall cells meet is blocked).
        """
        res, (ox, oy) = grid.resolution, grid.origin
        data = grid.data
        n_rows, n_cols = data.shape
        row, col = grid.world_to_cell(obj.x, obj.y)
        reach = int(math.ceil((self.seen_radius_m + TOLERANCE_M) / res)) + 1
        r0, r1 = max(row - reach, 0), min(row + reach + 1, n_rows)
        c0, c1 = max(col - reach, 0), min(col + reach + 1, n_cols)
        if r0 >= r1 or c0 >= c1:
            return False  # no part of the spot is on the map yet
        rows = np.arange(r0, r1)[:, None]
        cols = np.arange(c0, c1)[None, :]
        dx = ox + (cols + 0.5) * res - obj.x
        dy = oy + (rows + 0.5) * res - obj.y
        near = dx * dx + dy * dy <= (self.seen_radius_m + TOLERANCE_M) ** 2
        near |= (rows == row) & (cols == col)
        window = data[r0:r1, c0:c1]
        cand_rows, cand_cols = np.nonzero(near & (window == FREE))
        if cand_rows.size == 0:
            return False
        occ_rows, occ_cols = np.nonzero(window == OCCUPIED)
        if occ_rows.size == 0:
            return True
        # Every line runs from a candidate's centre to obj, inside the window, so only the
        # window's OCCUPIED cells can block it (slab test: Liang and Barsky, 1984).
        start_x = ox + (c0 + cand_cols + 0.5) * res
        start_y = oy + (r0 + cand_rows + 0.5) * res
        box_x = ox + (c0 + occ_cols) * res
        box_y = oy + (r0 + occ_rows) * res
        in_x, out_x = _slab_times(start_x, obj.x - start_x, box_x - TOLERANCE_M, box_x + res + TOLERANCE_M)
        in_y, out_y = _slab_times(start_y, obj.y - start_y, box_y - TOLERANCE_M, box_y + res + TOLERANCE_M)
        enter = np.maximum(np.maximum(in_x, in_y), 0.0)
        leave = np.minimum(np.minimum(out_x, out_y), 1.0)
        blocked = (enter <= leave).any(axis=1)
        return bool(not blocked.all())


def _slab_times(start, step, low, high):
    """When the lines start + t * step (one per row) are inside each slab [low, high] (one per column).

    Returns (t_in, t_out); a line that never enters a slab gets t_in > t_out.
    """
    start, step = start[:, None], step[:, None]
    low, high = low[None, :], high[None, :]
    moving = step != 0.0
    safe = np.where(moving, step, 1.0)
    with np.errstate(over="ignore"):  # a tiny step gives an infinite time, which is right
        t_low, t_high = (low - start) / safe, (high - start) / safe
    inside = (low <= start) & (start <= high)
    t_in = np.where(moving, np.minimum(t_low, t_high), np.where(inside, -np.inf, np.inf))
    t_out = np.where(moving, np.maximum(t_low, t_high), np.where(inside, np.inf, -np.inf))
    return t_in, t_out
