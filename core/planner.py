"""Optimal unit-cost, four-connected A* using Manhattan distance."""
from heapq import heappop, heappush
import numpy as np
from core.grid import FREE, OccupancyGrid, validate_grid, valid_cell, neighbors
from core.types import Cell

def inflated_grid(grid: OccupancyGrid, clearance_m: float) -> np.ndarray:
    """Return a planning copy with conservative square obstacle padding.

    Unknown cells and space outside the map are blocked.
    clearance_m is the robot radius plus the desired safety margin.
    Padding rounds up to whole cells and is conservative at corners.
    """
    clearance_m = float(clearance_m)
    if not np.isfinite(clearance_m) or clearance_m < 0:
        raise ValueError("clearance_m must be finite and non-negative")

    data = validate_grid(grid.data).copy()
    resolution = float(grid.resolution)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be positive and finite")

    if clearance_m == 0:
        return data

    radius = int(np.ceil(clearance_m / resolution))
    rows, cols = data.shape

    # No robot centre can fit this far from all map boundaries.
    if 2 * radius >= min(rows, cols):
        data[:] = 100
        return data

    blocked = data != FREE
    padded = np.pad(
        blocked,
        ((radius, radius), (radius, radius)),
        mode="constant",
        constant_values=True,
    )
    expanded = np.zeros(data.shape, dtype=bool)

    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            expanded |= padded[
                radius + dr:radius + dr + rows,
                radius + dc:radius + dc + cols,
            ]

    data[expanded] = 100
    return data

def astar(
    grid: OccupancyGrid,
    start: Cell,
    goal: Cell,
    *,
    clearance_m: float = 0.0,
):
    """Return inclusive path, or None for blocked/out-of-bounds/unreachable endpoints.

    Invalid map encoding raises ValueError. Unknown cells are blocked.
    """
    grid = inflated_grid(grid, clearance_m)
    if not all(valid_cell(grid, p) and grid[p] == FREE for p in (start, goal)):
        return None
    heuristic = lambda p: abs(p[0]-goal[0]) + abs(p[1]-goal[1])
    queue = [(heuristic(start), 0, start)]
    cost, parent = {start: 0}, {}
    while queue:
        _, distance, current = heappop(queue)
        if distance != cost[current]:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        for nxt in neighbors(grid, current):
            new_cost = distance + 1
            if grid[nxt] == FREE and new_cost < cost.get(nxt, float('inf')):
                cost[nxt], parent[nxt] = new_cost, current
                heappush(queue, (new_cost + heuristic(nxt), new_cost, nxt))
    return None


def path_length(path, resolution: float) -> float:
    """Metric polyline length. None means no route and returns infinity."""
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be positive and finite")
    if path is None:
        return float('inf')
    if len(path) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(np.asarray(path, dtype=float), axis=0), axis=1).sum()*resolution)
