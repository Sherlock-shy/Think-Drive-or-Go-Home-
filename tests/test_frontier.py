import numpy as np
import pytest

from core.frontier import detect_frontiers, frontier_groups, select_target
from core.grid import OccupancyGrid
from core.frontier import detect_navigation_frontiers
from core.planner import astar, inflated_grid



def test_frontier_definition_and_grouping():
    data = np.array([
        [0, 0, -1],
        [0, 0, -1],
        [100, 100, -1],
    ])

    assert frontier_groups(data) == [[(0, 1), (1, 1)]]
    assert frontier_groups(data, min_size=3) == []


@pytest.mark.parametrize("value", [0, -1, 100])
def test_uniform_map_has_no_frontiers(value):
    data = np.full((3, 3), value, dtype=int)
    grid = OccupancyGrid(data, resolution=0.25)

    assert frontier_groups(data) == []
    assert detect_frontiers(grid) == []
    assert select_target(data, (0, 0)) is None


def test_diagonal_frontiers_are_separate_groups():
    data = np.array([
        [0, -1],
        [100, 0],
    ])

    assert frontier_groups(data) == [[(0, 0)], [(1, 1)]]


def test_unknown_diagonal_alone_does_not_create_frontier():
    data = np.array([
        [0, 100],
        [100, -1],
    ])

    assert frontier_groups(data) == []


def test_detect_frontiers_returns_shared_type_and_cell():
    data = np.array([
        [0, 0, -1],
        [0, 0, -1],
        [0, 0, -1],
    ])
    grid = OccupancyGrid(data, resolution=0.25)

    frontiers = detect_frontiers(grid)

    assert len(frontiers) == 1
    frontier = frontiers[0]
    assert frontier.centroid == (1, 1)
    assert frontier.size == 3
    assert frontier.nearby_objects == []
    assert grid.is_free(frontier.centroid)


def test_detect_frontiers_minimum_size():
    grid = OccupancyGrid(
        np.array([[0, -1], [0, -1]]),
        resolution=0.25,
    )

    assert detect_frontiers(grid) == []
    assert len(detect_frontiers(grid, min_size=2)) == 1


def test_unreachable_frontier_is_not_selected():
    data = np.array([
        [0, 0, 100, 0, -1],
        [0, 0, 100, 0, -1],
    ])
    grid = OccupancyGrid(data, resolution=0.25)

    # Detection has no robot position, so it can report this group.
    assert len(detect_frontiers(grid, min_size=2)) == 1
    # Target selection must check reachability from the robot.
    assert select_target(data, (0, 0)) is None


def test_select_target_returns_valid_shortest_path():
    data = np.array([
        [0, 0, 0, -1],
        [0, 0, 0, -1],
    ])

    target = select_target(data, (0, 0))

    assert target is not None
    assert target.goal == (0, 2)
    assert target.group_size == 2
    assert target.path == [(0, 0), (0, 1), (0, 2)]
    assert all(data[cell] == 0 for cell in target.path)


def test_robot_already_on_frontier():
    data = np.array([[0, 0, -1]])

    target = select_target(data, (0, 1))

    assert target is not None
    assert target.goal == (0, 1)
    assert target.path == [(0, 1)]


@pytest.mark.parametrize("start", [(-1, 0), (1, 0), (0, 1), (0, 2)])
def test_invalid_or_blocked_start(start):
    data = np.array([[0, 100, -1]])

    assert select_target(data, start) is None


@pytest.mark.parametrize("min_size", [0, -1, 1.5, True])
def test_invalid_minimum_size(min_size):
    data = np.array([[0, -1]])
    grid = OccupancyGrid(data, resolution=0.25)

    with pytest.raises(ValueError):
        frontier_groups(data, min_size=min_size)

    with pytest.raises(ValueError):
        detect_frontiers(grid, min_size=min_size)

def test_navigation_target_stands_back_from_unknown():
    data = np.zeros((21, 21), dtype=int)
    data[:, 15:] = -1
    grid = OccupancyGrid(data, resolution=0.1)
    before = grid.data.copy()

    raw = detect_frontiers(grid)
    targets = detect_navigation_frontiers(grid)

    assert len(raw) == 1
    assert raw[0].centroid == (10, 14)
    assert len(targets) == 1
    assert targets[0].centroid == (10, 12)
    assert targets[0].size == raw[0].size

    safe = inflated_grid(grid, 0.2)
    assert safe[targets[0].centroid] == 0
    assert astar(
        grid, (10, 5), targets[0].centroid, clearance_m=0.2
    ) is not None
    np.testing.assert_array_equal(grid.data, before)


def test_navigation_target_respects_search_limit():
    data = np.zeros((21, 21), dtype=int)
    data[:, 15:] = -1
    grid = OccupancyGrid(data, resolution=0.1)

    targets = detect_navigation_frontiers(
        grid, clearance_m=0.2, max_standoff_m=0.1
    )

    assert targets == []


def test_navigation_target_does_not_cross_wall():
    data = np.full((21, 21), 100, dtype=int)
    data[2:19, 2:10] = 0
    data[2:19, 12:14] = 0
    data[2:19, 14:] = -1
    grid = OccupancyGrid(data, resolution=0.1)

    assert detect_frontiers(grid)
    # The only spacious area is across a wall.
    assert detect_navigation_frontiers(grid) == []


def test_navigation_target_rejects_narrow_known_strip():
    data = np.full((21, 21), -1, dtype=int)
    data[:, 9:12] = 0
    grid = OccupancyGrid(data, resolution=0.1)

    assert detect_frontiers(grid)
    assert detect_navigation_frontiers(grid) == []


@pytest.mark.parametrize("distance", [-0.1, float("nan"), float("inf")])
def test_navigation_target_rejects_invalid_standoff(distance):
    grid = OccupancyGrid(
        np.zeros((21, 21), dtype=int), resolution=0.1
    )

    with pytest.raises(ValueError):
        detect_navigation_frontiers(grid, max_standoff_m=distance)