import numpy as np
import pytest

from core.frontier import detect_frontiers, frontier_groups, select_target
from core.grid import OccupancyGrid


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


def _diagonal_frontier_grid():
    """Ten diagonal free frontier cells."""
    data = np.full((12, 12), 100, dtype=int)

    for i in range(1, 11):
        data[i, i] = 0
        data[i, i + 1] = -1

    return data


def test_default_frontier_connectivity_is_unchanged():
    data = _diagonal_frontier_grid()

    default = frontier_groups(data)
    explicit = frontier_groups(data, connectivity=4)

    assert default == explicit
    assert len(default) == 10
    assert all(len(group) == 1 for group in default)


def test_eight_connected_frontier_retention():
    data = _diagonal_frontier_grid()

    old = frontier_groups(
        data, min_size=8, connectivity=4
    )
    new = frontier_groups(
        data, min_size=8, connectivity=8
    )

    assert old == []
    assert len(new) == 1
    assert len(new[0]) == 10
    assert set(new[0]) == {
        (i, i) for i in range(1, 11)
    }


def test_eight_connectivity_does_not_change_classification():
    data = np.array([
        [0, 100],
        [100, -1],
    ])

    assert frontier_groups(
        data, connectivity=8
    ) == []


def test_detect_frontiers_supports_eight_connectivity():
    grid = OccupancyGrid(
        _diagonal_frontier_grid(),
        resolution=0.05,
    )

    assert detect_frontiers(
        grid, min_size=8
    ) == []

    result = detect_frontiers(
        grid, min_size=8, connectivity=8
    )

    assert len(result) == 1
    assert result[0].size == 10
    assert grid.is_free(result[0].centroid)
    assert result[0].nearby_objects == []


@pytest.mark.parametrize(
    "connectivity", [0, 1, 6, 9, 4.0, True, None]
)
def test_invalid_frontier_connectivity(connectivity):
    data = _diagonal_frontier_grid()
    grid = OccupancyGrid(data, resolution=0.05)

    with pytest.raises(ValueError):
        frontier_groups(
            data, connectivity=connectivity
        )

    with pytest.raises(ValueError):
        detect_frontiers(
            grid, connectivity=connectivity
        )


def test_frontier_spatial_split_preserves_cells():
    data = np.zeros((2, 24), dtype=int)
    data[1, :] = -1
    grid = OccupancyGrid(data, resolution=0.05)

    original = detect_frontiers(
        grid, min_size=3, connectivity=8
    )
    split = detect_frontiers(
        grid, min_size=3, connectivity=8,
        max_span_cells=8
    )

    assert len(original) == 1
    assert len(split) == 3
    assert sum(f.size for f in split) == 24
    assert all(grid.is_free(f.centroid) for f in split)


def test_frontier_spatial_split_disabled():
    data = np.zeros((2, 24), dtype=int)
    data[1, :] = -1
    grid = OccupancyGrid(data, resolution=0.05)

    default = detect_frontiers(grid)
    explicit = detect_frontiers(
        grid, max_span_cells=None
    )

    assert [(f.centroid, f.size) for f in default] == [
        (f.centroid, f.size) for f in explicit
    ]


def test_frontier_spatial_split_filters_small_parts():
    data = np.zeros((2, 18), dtype=int)
    data[1, :] = -1
    grid = OccupancyGrid(data, resolution=0.05)

    result = detect_frontiers(
        grid, min_size=3,
        connectivity=8, max_span_cells=8
    )

    assert len(result) == 2
    assert sum(f.size for f in result) == 16


@pytest.mark.parametrize(
    "span", [0, -1, 1.5, True, "8"]
)
def test_invalid_frontier_span(span):
    grid = OccupancyGrid(
        np.array([[0, -1]]),
        resolution=0.05
    )

    with pytest.raises(ValueError):
        detect_frontiers(grid, max_span_cells=span)
