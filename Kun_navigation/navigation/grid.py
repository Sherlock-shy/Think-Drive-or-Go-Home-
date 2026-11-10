"""Coordinates are (row, column); only FREE cells are traversable."""
import numpy as np

UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def validate_grid(grid):
    grid = np.asarray(grid)
    if grid.ndim != 2 or 0 in grid.shape:
        raise ValueError("grid must be a non-empty 2D array")
    if not np.isin(grid, [UNKNOWN, FREE, OCCUPIED]).all():
        raise ValueError("grid values must be -1, 0, or 1")
    return grid


def valid_cell(grid, cell):
    return (isinstance(cell, tuple) and len(cell) == 2
            and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in cell)
            and 0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1])


def neighbors(grid, cell):
    r, c = cell
    for p in ((r-1, c), (r, c-1), (r, c+1), (r+1, c)):
        if valid_cell(grid, p):
            yield p
