"""Planar localisation on an axis-aligned map. Distances in metres, angles in radians."""
import numpy as np

from .grid import FREE, OCCUPIED, validate_grid


class GridParticleFilter:
    def __init__(self, grid, resolution, count=1500, seed=None):
        self.grid = validate_grid(grid).copy()
        if not np.isfinite(resolution) or resolution <= 0 or not isinstance(count, int) or isinstance(count, bool) or count < 1:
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


class ParticleFilter(GridParticleFilter):
    """Shared interface. Poses are world metres/radians; odometry is body-frame.

    update performs observation weighting and prepares resampled particles for
    the next prediction. estimate returns the last posterior's best pose.
    Set max_range to the scanner range_max; infinite/maximum readings are ignored.
    """
    def __init__(self, grid, n_particles: int = 500, random_injection: bool = True, seed=None):
        self.occupancy_grid = grid
        self.n, self.random_injection = n_particles, random_injection
        self.origin = np.asarray(grid.origin, dtype=float)
        super().__init__(grid.data, grid.resolution, n_particles, seed)
        self.max_range = float('inf')
        self.injection_fraction = 0.05
        self._posterior_pose = None
        self._posterior_spread = None
        self._posterior_covariance = None

    def predict(self, odom_delta) -> None:
        delta = np.asarray(odom_delta, dtype=float)
        if delta.shape != (3,):
            raise ValueError("odom_delta must be (forward_m, left_m, turn_rad)")
        super().predict(*delta)
        self._posterior_pose = None
        self._posterior_spread = None
        self._posterior_covariance = None

    def update(self, scan_ranges, scan_angles) -> None:
        if not (self.max_range > 0) or not 0 <= self.injection_fraction <= 1:
            raise ValueError("invalid scan range or injection fraction")
        # The legacy likelihood scorer requires a finite upper bound.
        limit = np.finfo(float).max if self.max_range == float('inf') else self.max_range
        try:
            super().update(scan_angles, scan_ranges, limit)
        except ValueError as error:
            if not self.random_injection or not str(error).startswith('all hypotheses lost'):
                raise
            self.inject_random(1.0)
            super().update(scan_angles, scan_ranges, limit)
        pose = super().estimate()
        pose[:2] += self.origin
        self._posterior_pose = tuple(map(float, pose))
        self._posterior_spread = self._compute_spread()
        self._posterior_covariance = self._compute_pose_covariance()
        if self.random_injection and self.injection_fraction > 0:
            self.inject_random(self.injection_fraction)
        else:
            self.resample()

    def estimate(self):
        if self._posterior_pose is not None:
            return self._posterior_pose
        pose = super().estimate()
        pose[:2] += self.origin
        return tuple(map(float, pose))

    def get_particles_world(self):
        """Return an independent (N, 3) array in world metres/radians."""
        particles = self.particles.copy()
        particles[:, :2] += self.origin
        return particles

    def set_map(self, grid) -> None:
        """Update an axis-aligned map while preserving world particle poses.

        Invalid particles receive zero weight. Reject the update without
        changing filter state if the map is unusable or no weighted particle
        survives. This method does not perform random injection or reset.
        """
        data = validate_grid(grid.data).copy()
        resolution = float(grid.resolution)
        origin = np.asarray(grid.origin, dtype=float).copy()
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be positive and finite")
        if origin.shape != (2,) or not np.all(np.isfinite(origin)):
            raise ValueError("origin must contain two finite coordinates")

        free_cells = np.argwhere(data == FREE)
        walls = np.argwhere(data == OCCUPIED)
        if not len(free_cells) or not len(walls):
            raise ValueError("map needs free cells and known obstacles")

        # Repeated, identical SLAM maps should not invalidate the posterior.
        if (
            resolution == self.resolution
            and np.array_equal(origin, self.origin)
            and np.array_equal(data, self.grid)
        ):
            return

        # Convert old local coordinates into the new map's local coordinates.
        particles = self.particles.copy()
        particles[:, :2] += self.origin - origin
        rows, cols = data.shape
        cells = np.floor(particles[:, :2] / resolution)
        valid = np.all(np.isfinite(particles), axis=1)
        valid &= (
            (cells[:, 0] >= 0)
            & (cells[:, 0] < cols)
            & (cells[:, 1] >= 0)
            & (cells[:, 1] < rows)
        )
        indices = np.flatnonzero(valid)
        inside_cells = cells[indices].astype(np.intp)
        valid[indices] = (
            data[inside_cells[:, 1], inside_cells[:, 0]] == FREE
        )

        weights = self.weights.copy()
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("particle weights must be finite and non-negative")
        weights[~valid] = 0.0
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError(
                "map update leaves no weighted free particles; "
                "previous filter state retained"
            )
        weights /= total

        # Build all replacement state before changing the live filter.
        wall_distance = np.full(data.shape, np.inf)
        rr, cc = np.indices(data.shape)
        for row, col in walls:
            np.minimum(
                wall_distance,
                np.hypot(rr - row, cc - col),
                out=wall_distance,
            )
        wall_distance *= resolution

        self.occupancy_grid = grid
        self.grid = data
        self.resolution = resolution
        self.origin = origin
        self.free_cells = free_cells
        self.wall_distance = wall_distance
        self.particles = particles
        self.weights = weights
        self._posterior_pose = None
        self._posterior_spread = None
        self._posterior_covariance = None

    def reset_global(self) -> None:
        """Reset to free-space samples without using the robot's true pose."""
        count = len(self.weights)
        self.particles = self._sample_free(count)
        self.weights = np.full(count, 1.0 / count)
        self._posterior_pose = None
        self._posterior_spread = None
        self._posterior_covariance = None
    def _compute_spread(self):
        """Weighted position and circular heading standard deviations."""
        weights = self.weights / self.weights.sum()
        xy = self.particles[:, :2]
        mean_xy = np.sum(weights[:, None] * xy, axis=0)
        variance_xy = np.sum(
            weights[:, None] * (xy - mean_xy) ** 2, axis=0
        )
        std_xy = np.sqrt(np.maximum(variance_xy, 0.0))

        yaw = self.particles[:, 2]
        resultant = np.hypot(
            np.sum(weights * np.cos(yaw)),
            np.sum(weights * np.sin(yaw)),
        )
        resultant = float(np.clip(resultant, 0.0, 1.0))
        std_yaw = (
            float("inf")
            if resultant <= 1e-15
            else float(np.sqrt(-2.0 * np.log(resultant)))
        )
        return float(std_xy[0]), float(std_xy[1]), std_yaw

    def get_spread(self):
        """Return (std_x_m, std_y_m, circular_std_yaw_rad).

        After update, use the posterior before resampling/injection.
        Infinite yaw spread means no meaningful mean heading.
        """
        if self._posterior_spread is not None:
            return self._posterior_spread
        return self._compute_spread()

    def _compute_pose_covariance(self):
        """Weighted pose-error second moment about the reported estimate.

        Coordinates are x, y, yaw in metres/radians. Yaw errors are wrapped.
        This is an estimate-centred uncertainty approximation, not covariance
        about the particle mean.
        """
        particles = self.get_particles_world()
        weights = np.asarray(self.weights, dtype=float)

        if (
            weights.shape != (len(particles),)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
        ):
            raise ValueError("invalid particle weights for covariance")

        active = weights > 0
        if not np.any(active):
            raise ValueError("covariance requires positive particle weight")

        particles = particles[active]
        weights = weights[active]
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("invalid total particle weight")
        weights = weights / total

        estimate = np.asarray(self.estimate(), dtype=float)
        if (
            estimate.shape != (3,)
            or not np.all(np.isfinite(estimate))
            or not np.all(np.isfinite(particles))
        ):
            raise ValueError("covariance requires finite particle poses")

        errors = particles - estimate
        errors[:, 2] = np.arctan2(
            np.sin(errors[:, 2]), np.cos(errors[:, 2])
        )
        covariance = (errors * weights[:, None]).T @ errors
        if not np.all(np.isfinite(covariance)):
            raise ValueError("non-finite pose covariance")

        return 0.5 * (covariance + covariance.T)

    def get_pose_covariance(self):
        """Return an independent 3x3 x/y/yaw uncertainty matrix.

        After update, return the posterior before resampling/random injection.
        """
        if self._posterior_covariance is not None:
            return self._posterior_covariance.copy()
        return self._compute_pose_covariance()
