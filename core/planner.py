"""A* global planner."""
from core.grid import OccupancyGrid
from core.types import Cell


def astar(grid: OccupancyGrid, start: Cell, goal: Cell):
    """Return list of cells start..goal inclusive, or None if unreachable."""
    raise NotImplementedError


def path_length(path, resolution: float) -> float:
    raise NotImplementedError
