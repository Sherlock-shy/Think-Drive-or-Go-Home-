"""MCL with random particle injection."""
import numpy as np


class ParticleFilter:
    def __init__(self, grid, n_particles: int = 500, random_injection: bool = True, seed=None):
        self.grid, self.n, self.random_injection = grid, n_particles, random_injection
        self.rng = np.random.default_rng(seed)

    def predict(self, odom_delta) -> None:
        raise NotImplementedError

    def update(self, scan_ranges, scan_angles) -> None:
        raise NotImplementedError

    def estimate(self):
        """Return (x, y, theta)."""
        raise NotImplementedError
