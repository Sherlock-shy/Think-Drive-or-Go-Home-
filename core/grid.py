"""Occupancy grid (shared interface)."""
import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


class OccupancyGrid:
    def __init__(self, data: np.ndarray, resolution: float, origin=(0.0, 0.0)):
        self.data, self.resolution, self.origin = data, resolution, origin

    def world_to_cell(self, x: float, y: float):
        raise NotImplementedError

    def cell_to_world(self, cell):
        raise NotImplementedError

    def is_free(self, cell) -> bool:
        raise NotImplementedError
