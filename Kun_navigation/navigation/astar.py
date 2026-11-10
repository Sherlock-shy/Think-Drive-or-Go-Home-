"""Optimal unit-cost, four-connected A* using Manhattan distance."""
from heapq import heappop, heappush
from .grid import FREE, validate_grid, valid_cell, neighbors


def astar(grid, start, goal):
    """Return inclusive path, or None for blocked/out-of-bounds/unreachable endpoints.

    Invalid map encoding raises ValueError. Unknown cells are blocked.
    """
    grid = validate_grid(grid)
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
