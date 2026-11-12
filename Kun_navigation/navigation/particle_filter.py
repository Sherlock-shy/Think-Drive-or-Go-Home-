"""Planar localisation on an axis-aligned map. Distances in metres, angles in radians."""
import numpy as np

from .grid import FREE, OCCUPIED, validate_grid


class ParticleFilter:
    def __init__(self, grid, resolution, count=1500, seed=None):
        self.grid = validate_grid(grid).copy()
        if not np.isfinite(resolution) or resolution <= 0 or count < 1:
            raise ValueError("resolution and particle count must be positive")
        self.resolution = resolution
        self.rng = np.random.default_rng(seed)
        self.free_cells = np.argwhere(self.grid == FREE)
        walls = np.argwhere(self.grid == OCCUPIED)
        if not len(self.free_cells) or not len(walls):
            raise ValueError("map needs free cells and known obstacles")
        # Precompute distances from cell centres to the closest obstacle centre.
        self.wall_distance = np.full(self.grid.shape, np.inf)
        rows, cols = np.indices(self.grid.shape)
        for row, col in walls:
            np.minimum(self.wall_distance, np.hypot(rows-row, cols-col),
                       out=self.wall_distance)
        self.wall_distance *= resolution
        self.particles = self._sample_free(count)
        self.weights = np.full(count, 1.0 / count)

    def _sample_free(self, count):
        cells = self.free_cells[self.rng.integers(len(self.free_cells), size=count)]
        xy = (cells[:, ::-1] + self.rng.random((count, 2))) * self.resolution
        return np.column_stack((xy, self.rng.uniform(-np.pi, np.pi, count)))

    def predict(self, forward, left, turn, translation_std=0.025, turn_std=0.025):
        """Apply body-frame odometry measured relative to the previous heading."""
        if not np.all(np.isfinite([forward, left, turn, translation_std, turn_std])):
            raise ValueError("odometry and noise must be finite")
        if min(translation_std, turn_std) < 0:
            raise ValueError("noise must be non-negative")
        dx, dy = self.rng.normal([forward, left], translation_std,
                                 (len(self.weights), 2)).T
        heading = self.particles[:, 2]
        self.particles[:, 0] += dx*np.cos(heading) - dy*np.sin(heading)
        self.particles[:, 1] += dx*np.sin(heading) + dy*np.cos(heading)
        heading[:] = (heading + self.rng.normal(turn, turn_std, len(heading))
                      + np.pi) % (2*np.pi) - np.pi

    def update(self, angles, ranges, max_range, sigma=0.25):
        """Weight poses by how closely laser endpoints match known obstacles."""
        angles, ranges = np.asarray(angles, float), np.asarray(ranges, float)
        if angles.ndim != 1 or angles.shape != ranges.shape:
            raise ValueError("angles and ranges must be matching 1D arrays")
        if not np.all(np.isfinite([max_range, sigma])) or min(max_range, sigma) <= 0:
            raise ValueError("max_range and sigma must be positive and finite")
        rows, cols = self.grid.shape
        x, y, theta = self.particles.T
        ix, iy = np.floor(x/self.resolution).astype(int), np.floor(y/self.resolution).astype(int)
        inside = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
        valid = inside.copy()
        valid[inside] = self.grid[iy[inside], ix[inside]] == FREE
        valid &= self.weights > 0
        if not valid.any():
            raise ValueError("all hypotheses lost; inject particles before retrying")
        logw = np.full(len(x), -np.inf)
        logw[valid] = np.log(self.weights[valid])
        hits = np.isfinite(angles) & np.isfinite(ranges) & (ranges > 0) & (ranges < max_range)
        for angle, distance in zip(angles[hits], ranges[hits]):
            cx = np.floor((x + distance*np.cos(theta+angle))/self.resolution).astype(int)
            cy = np.floor((y + distance*np.sin(theta+angle))/self.resolution).astype(int)
            inside = (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
            error = np.full(len(x), np.inf)
            error[inside] = self.wall_distance[cy[inside], cx[inside]]
            logw += np.log(0.05 + 0.95*np.exp(-0.5*(error/sigma)**2))
        w = np.exp(logw - logw.max())
        self.weights = w / w.sum()

    def estimate(self):
        """Return the highest-weight sampled pose, before resampling."""
        return self.particles[np.argmax(self.weights)].copy()

    def resample(self):
        count = len(self.weights)
        points = (self.rng.random() + np.arange(count)) / count
        cumulative = self.weights.cumsum()
        cumulative[-1] = 1.0
        self.particles = self.particles[np.searchsorted(cumulative, points, side="right")]
        self.weights.fill(1.0 / count)

    def inject_random(self, fraction):
        """Resample first, then replace this fraction with global free-space samples."""
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1")
        if fraction == 0:
            return 0
        self.resample()
        count = int(np.ceil(len(self.weights)*fraction))
        indices = self.rng.choice(len(self.weights), count, replace=False)
        self.particles[indices] = self._sample_free(count)
        return count
