"""Range sensor with line of sight on an occupancy grid (the SLAM stand-in).

The robot map starts UNKNOWN. A scan from a cell copies what is visible on the
true map into the robot map, in place: every cell along each ray up to and
including the first OCCUPIED one. The pose is the true pose.

Rays are precomputed 4-connected traversals (Amanatides and Woo): each step
moves along one axis, so consecutive cells share an edge. That gives the
guarantee the env relies on: every revealed FREE cell is 4-connected, through
revealed FREE cells, to the cell the scan was taken from, so the team's A*
(4-connected, unknown cells blocked) can always reach it.
"""
from __future__ import annotations

import math

import numpy as np

from core.grid import OCCUPIED, UNKNOWN
from core.types import Cell

_AXIS_EPS = 1e-12  # cos(pi/2) is 6e-17, not 0: treat such components as exactly 0


def _ray(angle: float, range_cells: float) -> tuple[list[tuple[int, int]], list[float]]:
    """Cells (dr, dc) a ray from the centre of cell (0, 0) enters, with each entry distance in cells."""
    dc, dr = math.cos(angle), math.sin(angle)
    dc = 0.0 if abs(dc) < _AXIS_EPS else dc
    dr = 0.0 if abs(dr) < _AXIS_EPS else dr
    step_c, step_r = (1 if dc > 0 else -1), (1 if dr > 0 else -1)
    delta_c = abs(1.0 / dc) if dc else math.inf  # distance between column boundaries
    delta_r = abs(1.0 / dr) if dr else math.inf
    next_c = 0.5 * delta_c  # from the cell centre to the first boundary
    next_r = 0.5 * delta_r
    c = r = 0
    cells, dists = [], []
    while True:
        if next_c < next_r:
            t, c, next_c = next_c, c + step_c, next_c + delta_c
        else:
            t, r, next_r = next_r, r + step_r, next_r + delta_r
        if t > range_cells:
            return cells, dists
        cells.append((r, c))
        dists.append(t)


class RaySensor:
    """n_rays evenly spaced rays of range_cells cells; scan() is vectorised numpy."""

    def __init__(self, range_cells: float, n_rays: int, resolution_m: float = 0.5):
        if n_rays < 4 or n_rays % 4:
            raise ValueError("n_rays must be a multiple of 4 (the axis rays reveal the 4 neighbours)")
        if not range_cells >= 1.0:
            raise ValueError("range_cells must be >= 1")
        rays = [_ray(2.0 * math.pi * k / n_rays, range_cells) for k in range(n_rays)]
        length = max(len(cells) for cells, _ in rays)
        self.dr = np.zeros((n_rays, length), dtype=np.int64)
        self.dc = np.zeros((n_rays, length), dtype=np.int64)
        self.dist = np.zeros((n_rays, length), dtype=np.float64)
        for i, (cells, dists) in enumerate(rays):
            pad = length - len(cells)  # repeat the last cell, so padding reveals nothing new
            self.dr[i] = [r for r, _ in cells] + [cells[-1][0]] * pad
            self.dc[i] = [c for _, c in cells] + [cells[-1][1]] * pad
            self.dist[i] = dists + [dists[-1]] * pad
        self.range_cells, self.n_rays = float(range_cells), int(n_rays)
        self.resolution_m = float(resolution_m)
        self._positions = np.arange(length)[None, :]

    def scan(self, true: np.ndarray, known: np.ndarray, cell: Cell) -> float:
        """Reveal what is visible from `cell` in `known` (edited in place).

        Returns nearest_obstacle_m: the entry distance of the nearest OCCUPIED
        cell a ray hit, in metres, or inf when no wall is in range. The map
        border must be OCCUPIED (indices are clipped, and the border stops
        every ray first).
        """
        rows, cols = true.shape
        rr = np.clip(self.dr + cell[0], 0, rows - 1)
        cc = np.clip(self.dc + cell[1], 0, cols - 1)
        values = true[rr, cc]
        hit = values == OCCUPIED
        any_hit = hit.any(axis=1)
        first = np.where(any_hit, hit.argmax(axis=1), self.dr.shape[1] - 1)
        mask = self._positions <= first[:, None]
        known[rr[mask], cc[mask]] = values[mask]
        known[cell] = true[cell]
        if not any_hit.any():
            return math.inf
        return float(self.dist[any_hit, first[any_hit]].min() * self.resolution_m)

    def visible(self, true: np.ndarray, cell: Cell, target: Cell) -> bool:
        """Would a scan from `cell` reveal `target`? (No map is changed.)"""
        scratch = np.full(true.shape, UNKNOWN, dtype=true.dtype)
        self.scan(true, scratch, cell)
        return bool(scratch[target] != UNKNOWN)
