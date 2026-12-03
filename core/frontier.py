"""A frontier is a FREE cell with at least one UNKNOWN four-neighbor."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from core.types import Frontier
from core.grid import FREE, UNKNOWN, validate_grid, valid_cell, neighbors


@dataclass
class Target:
    goal: tuple
    path: list
    group_size: int



def _group_neighbors(grid, p, connectivity):
    """Neighbours used only for frontier clustering."""
    yield from neighbors(grid, p)

    if connectivity == 8:
        row, col = p
        rows, cols = grid.shape

        for dr, dc in (
            (-1, -1), (-1, 1),
            (1, -1), (1, 1),
        ):
            r, c = row + dr, col + dc
            if 0 <= r < rows and 0 <= c < cols:
                yield (r, c)


def frontier_groups(grid, min_size=1, *, connectivity=4):
    """Group frontier cells by four- or eight-connectivity; outside the map is not unknown."""
    if type(connectivity) is not int or connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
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
            for n in _group_neighbors(grid, p, connectivity):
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


def _split_frontier_group(group, min_size, max_span_cells):
    """Split a large frontier into spatial bins."""
    if max_span_cells is None:
        return [group]

    bins = {}
    for r, c in group:
        key = (r // max_span_cells, c // max_span_cells)
        bins.setdefault(key, []).append((r, c))

    return [
        bins[key]
        for key in sorted(bins)
        if len(bins[key]) >= min_size
    ]


def detect_frontiers(
    grid,
    min_size: int = 3,
    *,
    connectivity: int = 4,
    max_span_cells: int | None = None,
) -> list[Frontier]:
    """Return groups represented by their member closest to the mean cell.

    The representative is a free frontier cell. Reachability from the robot
    must be checked by the caller, since this interface has no start pose.
    """
    if max_span_cells is not None and (
        type(max_span_cells) is not int
        or max_span_cells < 1
    ):
        raise ValueError(
            "max_span_cells must be a positive integer or None"
        )

    result = []
    for group in frontier_groups(
        grid.data, min_size, connectivity=connectivity
    ):
        for part in _split_frontier_group(
            group, min_size, max_span_cells
        ):
            centre = np.mean(part, axis=0)
            representative = min(
                part,
                key=lambda p: (
                    float(np.sum((p-centre)**2)), p
                ),
            )
            result.append(
                Frontier(
                    tuple(map(int, representative)),
                    len(part),
                )
            )
    return result
