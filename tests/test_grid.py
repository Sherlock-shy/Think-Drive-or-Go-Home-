"""core/grid.py: grid validation, cell checks, neighbours and the world <-> cell conversions."""
import numpy as np
import pytest

from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid, neighbors, valid_cell, validate_grid


def small_grid():
    data = np.full((3, 4), FREE)
    data[0, 1] = OCCUPIED
    data[2, 3] = UNKNOWN
    return data


@pytest.mark.parametrize("bad", [np.zeros(4), np.zeros((0, 3)), np.zeros((2, 2, 2)), np.full((2, 2), 50)])
def test_validate_grid_refuses_a_wrong_shape_or_value(bad):
    with pytest.raises(ValueError):
        validate_grid(bad)


def test_validate_grid_accepts_the_three_cell_values():
    assert validate_grid(small_grid()).shape == (3, 4)


@pytest.mark.parametrize("cell, ok", [((0, 0), True), ((2, 3), True), ((3, 0), False), ((0, 4), False),
                                      ((-1, 0), False), ([0, 0], False), ((0.0, 0), False), ((True, 0), False),
                                      ((0, 0, 0), False)])
def test_valid_cell_takes_only_in_bounds_integer_row_col_tuples(cell, ok):
    assert valid_cell(small_grid(), cell) is ok


def test_neighbors_are_the_in_bounds_4_neighbours():
    grid = small_grid()
    assert sorted(neighbors(grid, (0, 0))) == [(0, 1), (1, 0)]
    assert sorted(neighbors(grid, (1, 1))) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    assert sorted(neighbors(grid, (2, 3))) == [(1, 3), (2, 2)]


def test_the_grid_keeps_its_own_copy_of_the_data():
    data = small_grid()
    grid = OccupancyGrid(data, 0.5)
    data[1, 1] = OCCUPIED
    assert grid.data[1, 1] == FREE


@pytest.mark.parametrize("kwargs", [{"resolution": 0.0}, {"resolution": -1.0}, {"resolution": float("nan")},
                                    {"resolution": 0.5, "origin": (0.0,)},
                                    {"resolution": 0.5, "origin": (0.0, float("inf"))}])
def test_the_grid_refuses_a_bad_resolution_or_origin(kwargs):
    with pytest.raises(ValueError):
        OccupancyGrid(small_grid(), **kwargs)


def test_world_to_cell_returns_row_col_with_x_along_the_columns():
    grid = OccupancyGrid(small_grid(), 0.5, origin=(-1.0, 2.0))
    assert grid.world_to_cell(-1.0, 2.0) == (0, 0)      # the origin is the lower-left corner of cell (0, 0)
    assert grid.world_to_cell(-0.01, 2.0) == (0, 1)     # x moves along the columns
    assert grid.world_to_cell(-1.0, 3.2) == (2, 0)      # y moves along the rows
    assert grid.world_to_cell(-1.2, 1.9) == (-1, -1)    # outside the map: floor, not truncation toward 0
    with pytest.raises(ValueError):
        grid.world_to_cell(float("nan"), 0.0)


def test_cell_to_world_gives_the_cell_centre_and_round_trips():
    grid = OccupancyGrid(small_grid(), 0.5, origin=(-1.0, 2.0))
    assert grid.cell_to_world((0, 0)) == pytest.approx((-0.75, 2.25))
    assert grid.cell_to_world((2, 3)) == pytest.approx((0.75, 3.25))
    for row in range(3):
        for col in range(4):
            assert grid.world_to_cell(*grid.cell_to_world((row, col))) == (row, col)
    with pytest.raises(ValueError):
        grid.cell_to_world((3, 0))


def test_is_free_is_true_only_for_in_bounds_free_cells():
    grid = OccupancyGrid(small_grid(), 0.5)
    assert grid.is_free((1, 1))
    assert not grid.is_free((0, 1))    # occupied
    assert not grid.is_free((2, 3))    # unknown
    assert not grid.is_free((5, 5))    # out of bounds
