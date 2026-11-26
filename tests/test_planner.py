import math

import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.planner import astar, inflated_grid, path_length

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

def test_inflation_preserves_original_map():
    data = np.zeros((15, 15), dtype=int)
    data[7, 7] = 100
    grid = OccupancyGrid(data, resolution=0.1)
    before = grid.data.copy()

    result = inflated_grid(grid, 0.2)

    np.testing.assert_array_equal(grid.data, before)
    assert not np.shares_memory(result, grid.data)
    assert result[7, 5] == 100
    assert result[7, 4] == 0


@pytest.mark.parametrize("blocked_value", [100, -1])
def test_inflation_blocks_wall_and_unknown_neighbours(blocked_value):
    data = np.zeros((15, 15), dtype=int)
    data[7, 7] = blocked_value
    grid = OccupancyGrid(data, resolution=0.1)

    result = inflated_grid(grid, 0.2)

    assert result[7, 7] == 100
    assert result[7, 6] == 100
    assert result[6, 6] == 100


def test_clearance_rejects_narrow_corridor():
    data = np.full((15, 15), 100, dtype=int)
    data[:, 6:9] = 0
    grid = OccupancyGrid(data, resolution=0.1)

    assert astar(grid, (3, 7), (11, 7)) is not None
    assert astar(
        grid, (3, 7), (11, 7), clearance_m=0.2
    ) is None


def test_clearance_allows_wide_corridor():
    data = np.full((15, 15), 100, dtype=int)
    data[:, 4:11] = 0
    grid = OccupancyGrid(data, resolution=0.1)

    path = astar(grid, (3, 7), (11, 7), clearance_m=0.2)

    assert path is not None
    assert path[0] == (3, 7)
    assert path[-1] == (11, 7)
    assert all(6 <= col <= 8 for row, col in path)


def test_clearance_routes_away_from_wall():
    data = np.zeros((21, 21), dtype=int)
    data[6:15, 10] = 100
    grid = OccupancyGrid(data, resolution=0.1)

    path = astar(grid, (10, 4), (10, 16), clearance_m=0.2)

    assert path is not None
    for row, col in path:
        assert 2 <= row < 19
        assert 2 <= col < 19
        for wall_row in range(6, 15):
            assert max(abs(row - wall_row), abs(col - 10)) > 2


def test_clearance_rejects_map_edge_endpoint():
    grid = OccupancyGrid(np.zeros((15, 15), dtype=int), resolution=0.1)

    assert astar(grid, (0, 7), (7, 7)) is not None
    assert astar(
        grid, (0, 7), (7, 7), clearance_m=0.2
    ) is None


@pytest.mark.parametrize("resolution", [0.05, 0.1])
def test_clearance_uses_metres(resolution):
    data = np.zeros((41, 41), dtype=int)
    data[20, 20] = 100
    grid = OccupancyGrid(data, resolution=resolution)
    radius = int(np.ceil(0.2 / resolution))

    result = inflated_grid(grid, 0.2)

    assert result[20, 20 + radius] == 100
    assert result[20, 21 + radius] == 0


@pytest.mark.parametrize("clearance", [-0.1, float("nan"), float("inf")])
def test_clearance_rejects_invalid_values(clearance):
    grid = OccupancyGrid(np.zeros((15, 15), dtype=int), resolution=0.1)

    with pytest.raises(ValueError):
        astar(grid, (3, 3), (10, 10), clearance_m=clearance)