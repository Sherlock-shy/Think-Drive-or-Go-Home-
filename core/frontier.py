"""Frontier detection."""
from core.grid import OccupancyGrid
from core.types import Frontier


def detect_frontiers(grid: OccupancyGrid, min_size: int = 3) -> list[Frontier]:
    raise NotImplementedError
