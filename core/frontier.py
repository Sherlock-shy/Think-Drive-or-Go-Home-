"""A frontier is a FREE cell with at least one UNKNOWN four-neighbor."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from core.types import Frontier
from core.grid import FREE, UNKNOWN, validate_grid, valid_cell, neighbors
from core.planner import inflated_grid


@dataclass
class Target:
    goal: tuple
    path: list
    group_size: int


def frontier_groups(grid, min_size=1):
    """Group frontier cells by four-connectivity; outside the map is not unknown."""
    grid = validate_grid(grid)
    if not isinstance(min_size, int) or isinstance(min_size, bool) or min_size < 1:
        raise ValueError('min_size must be a positive integer')
    remaining = {tuple(p) for p in np.argwhere(grid == FREE)
                 if any(grid[n] == UNKNOWN for n in neighbors(grid, tuple(p)))}
    groups = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        group, queue = [], deque([seed])
        while queue:
            p = queue.popleft()
            group.append(p)
            for n in neighbors(grid, p):
                if n in remaining:
                    remaining.remove(n)
                    queue.append(n)
        if len(group) >= min_size:
            groups.append(sorted(group))
    return groups


def select_target(grid, start, min_size=1):
    """Nearest reachable frontier by path cost; ties prefer larger groups then row/col.

    BFS computes all reachable distances once. A group centroid may lie inside a
    wall, so select an actual reachable frontier cell instead. Returns None when
    no reachable frontier exists. The start itself may be a frontier (zero cost).
    """
    grid = validate_grid(grid)
    groups = frontier_groups(grid, min_size)
    if not valid_cell(grid, start) or grid[start] != FREE:
        return None
    distance, parent, queue = {start: 0}, {}, deque([start])
    while queue:
        p = queue.popleft()
        for n in neighbors(grid, p):
            if grid[n] == FREE and n not in distance:
                distance[n], parent[n] = distance[p] + 1, p
                queue.append(n)
    candidates = [(distance[p], -len(g), p) for g in groups for p in g if p in distance]
    if not candidates:
        return None
    _, negative_size, goal = min(candidates)
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return Target(goal, path[::-1], -negative_size)


def detect_frontiers(grid, min_size: int = 3) -> list[Frontier]:
    """Return groups represented by their member closest to the mean cell.

    The representative is a free frontier cell. Reachability from the robot
    must be checked by the caller, since this interface has no start pose.
    """
    result = []
    for group in frontier_groups(grid.data, min_size):
        centre = np.mean(group, axis=0)
        representative = min(group, key=lambda p: (float(np.sum((p-centre)**2)), p))
        result.append(Frontier(tuple(map(int, representative)), len(group)))
    return result

def detect_navigation_frontiers(
    grid,
    min_size: int = 3,
    *,
    clearance_m: float = 0.2,
    max_standoff_m: float = 0.6,
) -> list[Frontier]:
    """Return safe approach cells near frontier groups.

    Search through known free cells only. Group size still describes the
    original frontier. Reachability from the robot must be checked separately.
    An empty result means no safe approach targets, not necessarily no frontiers.
    """
    max_standoff_m = float(max_standoff_m)
    if not np.isfinite(max_standoff_m) or max_standoff_m < 0:
        raise ValueError("max_standoff_m must be finite and non-negative")

    safe = inflated_grid(grid, clearance_m)
    data = validate_grid(grid.data)
    max_steps = int(np.floor(max_standoff_m / grid.resolution + 1e-9))
    result = []
    used = set()

    for group in frontier_groups(data, min_size):
        centre = np.mean(group, axis=0)
        layer = set(group)
        visited = set(group)

        for _ in range(max_steps + 1):
            candidates = [
                cell for cell in layer
                if safe[cell] == FREE
            ]
            if candidates:
                goal = min(
                    candidates,
                    key=lambda cell: (
                        float(np.sum((np.asarray(cell) - centre) ** 2)),
                        cell,
                    ),
                )
                if goal not in used:
                    result.append(
                        Frontier(tuple(map(int, goal)), len(group))
                    )
                    used.add(goal)
                break

            next_layer = set()
            for cell in sorted(layer):
                for neighbour in neighbors(data, cell):
                    if data[neighbour] == FREE and neighbour not in visited:
                        visited.add(neighbour)
                        next_layer.add(neighbour)

            if not next_layer:
                break
            layer = next_layer

    return result