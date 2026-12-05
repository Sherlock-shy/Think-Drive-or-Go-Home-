import math

import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.planner import astar, path_length


def test_open_grid_shortest_path():
    grid = OccupancyGrid(np.zeros((4, 5), dtype=int), resolution=0.25)

    path = astar(grid, (0, 0), (3, 4))

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (3, 4)
    assert len(path) - 1 == 7
    assert all(grid.is_free(cell) for cell in path)
    assert all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        for a, b in zip(path, path[1:])
    )
    assert path_length(path, grid.resolution) == pytest.approx(1.75)


def test_detour_around_wall():
    data = np.zeros((5, 5), dtype=int)
    data[:4, 2] = 100
    grid = OccupancyGrid(data, resolution=0.25)

    path = astar(grid, (0, 0), (0, 4))

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (0, 4)
    assert len(path) - 1 == 12
    assert all(grid.is_free(cell) for cell in path)
    assert all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        for a, b in zip(path, path[1:])
    )


@pytest.mark.parametrize("blocked", [-1, 100])
def test_cannot_cross_blocked_cells_or_move_diagonally(blocked):
    data = np.array([[0, blocked], [blocked, 0]])
    grid = OccupancyGrid(data, resolution=0.25)

    assert astar(grid, (0, 0), (1, 1)) is None


@pytest.mark.parametrize(
    "endpoint",
    [(-1, 0), (1, 0), (0, 3), (0, 1), (0, 2)],
)
def test_invalid_or_blocked_endpoints(endpoint):
    grid = OccupancyGrid(np.array([[0, 100, -1]]), resolution=0.25)

    assert astar(grid, (0, 0), endpoint) is None
    assert astar(grid, endpoint, (0, 0)) is None


def test_start_equals_goal():
    grid = OccupancyGrid(np.zeros((2, 2), dtype=int), resolution=0.25)

    path = astar(grid, (1, 1), (1, 1))

    assert path == [(1, 1)]
    assert path_length(path, grid.resolution) == 0.0


def test_path_length_for_missing_and_empty_paths():
    assert math.isinf(path_length(None, 0.25))
    assert path_length([], 0.25) == 0.0


@pytest.mark.parametrize("resolution", [0, -0.25, float("nan"), float("inf")])
def test_path_length_rejects_invalid_resolution(resolution):
    with pytest.raises(ValueError):
        path_length([(0, 0), (0, 1)], resolution)


def test_random_grids_match_breadth_first_search():
    # the path must be a shortest one whenever one exists: checked against a plain search
    from collections import deque

    rng = np.random.default_rng(20)
    for _ in range(100):
        data = rng.choice([0, 100, -1], (8, 9), p=[0.7, 0.2, 0.1])
        data[0, 0] = data[7, 8] = 0
        queue, distance = deque([(0, 0)]), {(0, 0): 0}
        while queue:
            r, c = queue.popleft()
            for n in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
                if 0 <= n[0] < 8 and 0 <= n[1] < 9 and data[n] == 0 and n not in distance:
                    distance[n] = distance[(r, c)] + 1
                    queue.append(n)

        path = astar(OccupancyGrid(data, 0.25), (0, 0), (7, 8))

        assert (None if path is None else len(path) - 1) == distance.get((7, 8))
