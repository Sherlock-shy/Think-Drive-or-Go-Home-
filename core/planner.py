"""Optimal unit-cost, four-connected A* using Manhattan distance."""
from heapq import heappop, heappush
import numpy as np
from core.grid import FREE, OccupancyGrid, validate_grid, valid_cell, neighbors
from core.types import Cell


def astar(grid: OccupancyGrid, start: Cell, goal: Cell):
    """Return inclusive path, or None for blocked/out-of-bounds/unreachable endpoints.

    Invalid map encoding raises ValueError. Unknown cells are blocked.
    """
    grid = validate_grid(grid.data)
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
