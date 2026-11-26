"""Floor plans for the 2D simulator: a corridor with rooms off both sides.

make_floorplan(rng, cfg) builds a new plan from the reset seed's generator, so
every policy evaluated with the same seed gets the same building, objects and
target (paired comparisons). from_ascii builds hand-made maps for tests.

Layout (SOLO_PLAN style, defaults 20 x 16 m at 0.5 m cells):
- a 1-cell OCCUPIED outer ring and 1-cell walls;
- a horizontal corridor across the whole interior, vertically centred;
- 3-4 rooms per side, from the corridor wall to the outer wall, each with a
  1 m door to the corridor and a 30% chance of a second door to its left
  neighbour (loops);
- the dock at the left end of the corridor;
- one cue object just inside every door, named after the room's type;
- the target in the only room of its type, hidden from the dock and at least
  min_target_path_m of true-map A* path away.
Objects are named points: they never block anything.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from core.features import ROOM_CUES, ROOM_TARGETS, ROOM_TYPES, target_room_type
from core.frontier import detect_frontiers
from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid
from core.planner import astar
from core.types import Cell
from sim2d.sensor import RaySensor

_CELL_TRIES, _LAYOUT_TRIES = 12, 20


@dataclass
class Room:
    index: int
    side: int                      # 0 above the corridor, 1 below
    bounds: tuple[int, int, int, int]  # (row0, col0, height, width) in cells
    room_type: str = ""
    doors: list[list[Cell]] = field(default_factory=list)

    def cells(self) -> list[Cell]:
        r0, c0, h, w = self.bounds
        return [(r, c) for r in range(r0, r0 + h) for c in range(c0, c0 + w)]

    def contains(self, cell: Cell) -> bool:
        r0, c0, h, w = self.bounds
        return r0 <= cell[0] < r0 + h and c0 <= cell[1] < c0 + w


@dataclass
class FloorPlan:
    grid: np.ndarray                    # true map, int8 (core.grid values)
    resolution: float
    dock: Cell
    objects: list[tuple[str, Cell]]     # named points (cues); the target is not among them
    target_name: str
    target_cell: Cell
    rooms: list[Room] = field(default_factory=list)
    target_room: int | None = None
    optimal_path_m: float | None = None  # see_and_return_optimal_m; None = compute at reset

    def digest(self) -> str:
        """sha256 of everything an episode depends on (for the pinned test-split check)."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.grid, dtype=np.int8).tobytes())
        h.update(repr((self.grid.shape, self.resolution, self.dock, sorted(self.objects),
                       self.target_name, self.target_cell, self.optimal_path_m)).encode())
        return h.hexdigest()


def see_and_return_optimal_m(grid: np.ndarray, resolution: float, dock: Cell, target: Cell,
                             sensor: RaySensor) -> float:
    """The shortest possible episode (SPL's optimal_path_m): 2 x the shortest true-map path from
    the dock to a cell from which a scan reveals the target.

    The robot returns from where it first sees the object (like ROS), so every
    success drives out to such a cell and back: path_length_m >= this, and SPL
    never needs its cap. Distances are 4-connected moves, as the robot drives
    them (core.planner.astar). One breadth-first sweep gives them for every
    cell at once; astar would need one search per candidate cell. Raises
    ValueError when the target is not reachable from the dock.
    """
    rows, cols = grid.shape
    free = (grid == FREE).tolist()
    dist = {dock: 0}
    queue = deque([dock])
    while queue:
        r, c = queue.popleft()
        d = dist[(r, c)] + 1
        for n in ((r - 1, c), (r, c - 1), (r, c + 1), (r + 1, c)):
            if 0 <= n[0] < rows and 0 <= n[1] < cols and free[n[0]][n[1]] and n not in dist:
                dist[n] = d
                queue.append(n)
    if target not in dist:
        raise ValueError(f"target {target} is not reachable from the dock {dock}")
    # A scan reveals cells up to range_cells along a ray, so no cell farther than this sees the target.
    reach = sensor.range_cells + 1.0
    candidates = sorted((d, cell) for cell, d in dist.items()
                        if math.hypot(cell[0] - target[0], cell[1] - target[1]) <= reach)
    for d, cell in candidates:  # nearest to the dock first: the first that sees the target is optimal
        if sensor.visible(grid, cell, target):
            return 2.0 * d * resolution
    raise AssertionError("a scan always reveals its own cell, so the target cell sees itself")


# ------------------------------------------------------------------ generator

def _split(rng, total: int, n: int, minimum: int) -> list[int]:
    """n widths >= minimum that sum to total (near-equal, random)."""
    extra = total - n * minimum
    return [minimum + int(k) for k in rng.multinomial(extra, [1.0 / n] * n)]


def _layout(rng, cfg):
    rows, cols = cfg.grid_shape()
    grid = np.full((rows, cols), OCCUPIED, dtype=np.int8)
    door = cfg.cells(cfg.door_m)
    width = int(rng.integers(cfg.cells(cfg.corridor_m[0]), cfg.cells(cfg.corridor_m[1]) + 1))
    top = (rows - width) // 2
    grid[top:top + width, 1:cols - 1] = FREE
    dock = (top + width // 2, 2)
    rooms: list[Room] = []
    for side in (0, 1):
        n = int(rng.integers(cfg.rooms_per_side[0], cfg.rooms_per_side[1] + 1))
        widths = _split(rng, cols - 2 - (n - 1), n, cfg.cells(cfg.min_room_width_m))
        r0, r1 = (1, top - 1) if side == 0 else (top + width + 1, rows - 1)
        wall_row = top - 1 if side == 0 else top + width
        c0 = 1
        for k, w in enumerate(widths):
            room = Room(len(rooms), side, (r0, c0, r1 - r0, w))
            grid[r0:r1, c0:c0 + w] = FREE
            off = int(rng.integers(0, w - door + 1))
            room.doors.append([(wall_row, c0 + off + t) for t in range(door)])
            if k > 0 and rng.random() < cfg.second_door_prob:
                off = int(rng.integers(0, (r1 - r0) - door + 1))
                cells = [(r0 + off + t, c0 - 1) for t in range(door)]
                room.doors.append(cells)
                rooms[-1].doors.append(cells)  # the same door, seen from the left neighbour
            for cells in room.doors:
                for cell in cells:
                    grid[cell] = FREE
            rooms.append(room)
            c0 += w + 1
    return grid, dock, rooms


def _inside(room: Room, door: list[Cell]) -> Cell:
    """The room's cell just inside a door: the inward 4-neighbour of the first door cell."""
    r, c = door[0]
    for cell in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if room.contains(cell):
            return cell
    raise AssertionError(f"door {door} does not touch room {room.index}")


def _target_candidates(room: Room) -> list[Cell]:
    """Room cells not next to (or on) a door's 8-neighbourhood and not a cue cell."""
    near = {(r + dr, c + dc) for door in room.doors for r, c in door
            for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
    return [cell for cell in room.cells() if cell not in near]


def make_floorplan(rng: np.random.Generator, cfg, sensor: RaySensor | None = None) -> FloorPlan:
    """A new corridor-and-rooms plan drawn from rng (see the module docstring).

    A layout is redrawn when no hidden target cell fits, or when the dock scan
    leaves no frontier of cfg.frontier_min_size cells. The env starts from that
    same scan, and core.frontier groups cells 4-connected, so a min_size wider
    than the corridor (4 or more at 0.5 m) can leave none; redrawing keeps such
    a setting from making reset() raise (it still raises on a hand-made map).
    """
    res = cfg.resolution_m
    if sensor is None:
        sensor = RaySensor(cfg.sensor_range_m / res, cfg.n_rays, res)
    min_cells = cfg.min_target_path_m / res
    no_frontier = 0
    for _ in range(_LAYOUT_TRIES):
        grid, dock, rooms = _layout(rng, cfg)
        true = OccupancyGrid(grid, res)
        seen_from_dock = np.full(grid.shape, UNKNOWN, dtype=np.int8)
        sensor.scan(grid, seen_from_dock, dock)
        if not detect_frontiers(OccupancyGrid(seen_from_dock, res), cfg.frontier_min_size):
            no_frontier += 1  # draws no random numbers, so the default plans are unchanged
            continue
        for room_index in rng.permutation(len(rooms)):
            room = rooms[int(room_index)]
            candidates = _target_candidates(room)
            if not candidates:
                continue
            for i in rng.permutation(len(candidates))[:_CELL_TRIES]:
                cell = candidates[int(i)]
                if seen_from_dock[cell] != UNKNOWN:
                    continue
                path = astar(true, dock, cell)
                if path is None or len(path) - 1 < min_cells - 1e-9:
                    continue
                return _finish(rng, cfg, grid, dock, rooms, room, cell, sensor)
    raise RuntimeError(f"could not build a floor plan in {_LAYOUT_TRIES} layouts ({no_frontier} left no "
                       f"frontier of frontier_min_size={cfg.frontier_min_size} cells after the dock scan, the "
                       "rest had no hidden target cell); check the Sim2DConfig world settings")


def _finish(rng, cfg, grid, dock, rooms, target_room, target_cell, sensor) -> FloorPlan:
    """Room types, cue objects and the target name, once the target cell is fixed."""
    target_type = ROOM_TYPES[int(rng.integers(len(ROOM_TYPES)))]
    others = [t for t in ROOM_TYPES if t != target_type]
    for room in rooms:
        room.room_type = target_type if room is target_room else others[int(rng.integers(len(others)))]
    objects: list[tuple[str, Cell]] = []
    for room in rooms:
        cues = ROOM_CUES[room.room_type]
        for door in room.doors:
            objects.append((cues[int(rng.integers(len(cues)))], _inside(room, door)))
    if cfg.inner_objects_per_room:
        taken = {cell for _, cell in objects} | {target_cell}
        for room in rooms:
            cues = ROOM_CUES[room.room_type]
            free = [cell for cell in room.cells() if cell not in taken]
            for i in rng.permutation(len(free))[:cfg.inner_objects_per_room]:
                objects.append((cues[int(rng.integers(len(cues)))], free[int(i)]))
                taken.add(free[int(i)])
    names = ROOM_TARGETS[target_type]
    target_name = names[int(rng.integers(len(names)))]
    optimal = see_and_return_optimal_m(grid, cfg.resolution_m, dock, target_cell, sensor)
    return FloorPlan(grid=grid, resolution=cfg.resolution_m, dock=dock, objects=objects,
                     target_name=target_name, target_cell=target_cell, rooms=rooms,
                     target_room=target_room.index, optimal_path_m=optimal)


# ------------------------------------------------------------------ hand-made maps

def from_ascii(text: str, objects: dict[str, str] | None = None, target_name: str = "mug",
               resolution: float = 0.5) -> FloorPlan:
    """A test map from text: '#' wall, '.' free, 'D' dock, 'T' target, other letters objects.

    objects maps each object letter to its name, e.g. {"f": "fridge"}. The
    border must be all '#'. Rooms are not defined (n_rooms 0).
    """
    objects = dict(objects or {})
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines or len({len(line) for line in lines}) != 1:
        raise ValueError("map lines must be non-empty and of equal length")
    grid = np.full((len(lines), len(lines[0])), FREE, dtype=np.int8)
    dock = target = None
    placed: list[tuple[str, Cell]] = []
    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch == "#":
                grid[r, c] = OCCUPIED
            elif ch == "D":
                if dock is not None:
                    raise ValueError("more than one dock 'D'")
                dock = (r, c)
            elif ch == "T":
                if target is not None:
                    raise ValueError("more than one target 'T'")
                target = (r, c)
            elif ch in objects:
                placed.append((objects[ch], (r, c)))
            elif ch != ".":
                raise ValueError(f"unknown map character {ch!r} at {(r, c)}")
    if dock is None or target is None:
        raise ValueError("the map needs one dock 'D' and one target 'T'")
    border = np.concatenate([grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    if not (border == OCCUPIED).all():
        raise ValueError("the map border must be all '#'")
    target_room_type(target_name)  # unknown target names raise
    return FloorPlan(grid=grid, resolution=float(resolution), dock=dock, objects=placed,
                     target_name=target_name, target_cell=target)


def to_ascii(plan: FloorPlan, legend: dict[str, str] | None = None, known: np.ndarray | None = None) -> str:
    """Text picture of a plan (the from_ascii legend). legend maps object names to letters
    (default 'o'); with `known`, cells still UNKNOWN on the robot map print as ' '."""
    legend = legend or {}
    chars = np.where(plan.grid == OCCUPIED, "#", ".").astype("<U1")
    for name, cell in plan.objects:
        chars[cell] = legend.get(name, "o")
    chars[plan.target_cell] = "T"
    chars[plan.dock] = "D"
    if known is not None:
        chars[known == UNKNOWN] = " "
    return "\n".join("".join(row) for row in chars)
