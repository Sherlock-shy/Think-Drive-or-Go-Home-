"""Coordinates are (row, column); only FREE cells are traversable."""
import numpy as np

UNKNOWN, FREE, OCCUPIED = -1, 0, 100


def validate_grid(grid):
    grid = np.asarray(grid)
    if grid.ndim != 2 or 0 in grid.shape:
        raise ValueError("grid must be a non-empty 2D array")
    if not np.isin(grid, [UNKNOWN, FREE, OCCUPIED]).all():
        raise ValueError("grid values must be -1, 0, or 100")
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


class OccupancyGrid:
    """Axis-aligned map, origin at the lower-left corner of cell (0, 0)."""
    def __init__(self, data: np.ndarray, resolution: float, origin=(0.0, 0.0)):
        self.data = validate_grid(data).copy()
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be positive and finite")
        if len(origin) != 2 or not np.all(np.isfinite(origin)):
            raise ValueError("origin must contain two finite coordinates")
        self.resolution, self.origin = float(resolution), tuple(origin)

    def world_to_cell(self, x: float, y: float):
        if not np.all(np.isfinite([x, y])):
            raise ValueError("world coordinates must be finite")
        col = int(np.floor((x - self.origin[0]) / self.resolution))
        row = int(np.floor((y - self.origin[1]) / self.resolution))
        return row, col

    def cell_to_world(self, cell):
        if not valid_cell(self.data, cell):
            raise ValueError("cell must be an in-bounds (row, column) tuple")
        row, col = cell
        return (self.origin[0] + (col + 0.5)*self.resolution,
                self.origin[1] + (row + 0.5)*self.resolution)

    def is_free(self, cell) -> bool:
        return bool(valid_cell(self.data, cell) and self.data[cell] == FREE)
