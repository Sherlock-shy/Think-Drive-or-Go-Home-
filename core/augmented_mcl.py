"""Augmented MCL: adaptive random-particle injection for kidnapped-robot recovery.

The team's ParticleFilter (core/particle_filter.py) replaces a fixed share of
its particles (injection_fraction, 5 %) with random free-space poses after
every update. That lets a kidnapped robot recover, but it spends those
particles on random guesses even when the robot is well localised, and it
cannot inject more when the robot is clearly lost.

This module keeps that filter, its sensor model and its interface, and changes
only how many particles are injected after each update, following Augmented
MCL (Thrun, Burgard and Fox, Probabilistic Robotics, 2005, Table 8.3):

    w_avg   = average measurement likelihood of the particles for this scan
    w_slow += alpha_slow * (w_avg - w_slow)      long-term average
    w_fast += alpha_fast * (w_avg - w_fast)      short-term average
    inject a share p = max(0, 1 - w_fast / w_slow) of random particles

While localisation is good, w_fast stays close to w_slow and nothing is
injected. After a kidnap the scans stop matching the map, w_fast drops below
w_slow and p rises.

Deliberate differences from Table 8.3:
  * w_avg uses the per-beam geometric mean of each particle's likelihood,
    exp(log L / number of beams). The raw product over 30+ beams swings by many
    orders of magnitude between scans, which would make w_fast / w_slow jump
    while the robot is well localised.
  * p below min_probability counts as 0, because sensor noise alone moves
    w_fast a little. p is capped at max_fraction, so at least
    1 - max_fraction of the particles always come from the current belief,
    even while the robot is lost.
  * As in ROS AMCL (pf.c), both averages start at the first w_avg instead of
    0, and a scan with w_avg = 0 (every particle ruled out) leaves them
    unchanged.

Pure Python + numpy. No ROS imports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.grid import FREE
from core.particle_filter import GridParticleFilter

# The sensor model of GridParticleFilter.update: each beam that hit something
# scores Z_RAND + Z_HIT * exp(-0.5 * (endpoint distance to nearest wall / SIGMA)^2).
# tests/test_augmented_mcl.py checks that these match the filter's own weights.
Z_RAND, Z_HIT, SIGMA = 0.05, 0.95, 0.25


def scan_log_likelihoods(pf: GridParticleFilter, scan_ranges, scan_angles, max_range: float):
    """Per-particle log-likelihood of a scan, and the number of beams used.

    Same model and beam selection as GridParticleFilter.update. A particle
    outside the map, in an occupied or unknown cell, or with zero weight gets
    -inf, as the filter gives it zero weight.
    """
    ranges = np.asarray(scan_ranges, float)
    angles = np.asarray(scan_angles, float)
    hits = np.isfinite(angles) & np.isfinite(ranges) & (ranges > 0) & (ranges < max_range)
    x, y, theta = pf.particles.T
    rows, cols = pf.grid.shape
    ix = np.floor(x / pf.resolution).astype(int)
    iy = np.floor(y / pf.resolution).astype(int)
    valid = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    valid[valid] = pf.grid[iy[valid], ix[valid]] == FREE
    valid &= pf.weights > 0
    loglik = np.zeros(len(x))
    for angle, distance in zip(angles[hits], ranges[hits]):
        cx = np.floor((x + distance * np.cos(theta + angle)) / pf.resolution).astype(int)
        cy = np.floor((y + distance * np.sin(theta + angle)) / pf.resolution).astype(int)
        inside = (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
        error = np.full(len(x), np.inf)
        error[inside] = pf.wall_distance[cy[inside], cx[inside]]
        loglik += np.log(Z_RAND + Z_HIT * np.exp(-0.5 * (error / SIGMA) ** 2))
    loglik[~valid] = -np.inf
    return loglik, int(hits.sum())


def average_likelihood(loglik: np.ndarray, n_beams: int):
    """w_avg in [0, 1]: mean per-beam geometric-mean likelihood. None with no beams."""
    if n_beams == 0:
        return None
    return float(np.mean(np.exp(loglik / n_beams)))


@dataclass(frozen=True)
class InjectionConfig:
    # Table 8.3 requires 0 <= alpha_slow << alpha_fast. The defaults are the values
    # the ROS 2 Nav2 AMCL documentation suggests for recovery_alpha_slow/_fast.
    alpha_slow: float = 0.001
    alpha_fast: float = 0.1
    min_probability: float = 0.05
    max_fraction: float = 0.5

    def __post_init__(self):
        if not 0.0 <= self.alpha_slow < self.alpha_fast <= 1.0:
            raise ValueError("need 0 <= alpha_slow < alpha_fast <= 1")
        if not 0.0 <= self.min_probability < self.max_fraction <= 1.0:
            raise ValueError("need 0 <= min_probability < max_fraction <= 1")


class InjectionRule:
    """The slow and fast averages of w_avg, and the share of particles to inject."""

    def __init__(self, config: InjectionConfig | None = None):
        self.config = config or InjectionConfig()
        self.w_slow = self.w_fast = None

    def share(self, w_avg) -> float:
        """Update w_slow and w_fast with this scan's w_avg; return the share to inject."""
        if w_avg is None or not w_avg > 0.0:
            # No usable beam (None), or every particle ruled out (0): this scan
            # says nothing about how well the belief fits, so the averages stay
            # as they are. "not > 0" also rejects NaN.
            return 0.0
        cfg = self.config
        # An unset average starts at the first w_avg, as in ROS AMCL.
        slow = w_avg if self.w_slow is None else self.w_slow
        fast = w_avg if self.w_fast is None else self.w_fast
        self.w_slow = slow + cfg.alpha_slow * (w_avg - slow)
        self.w_fast = fast + cfg.alpha_fast * (w_avg - fast)
        share = max(0.0, 1.0 - self.w_fast / self.w_slow)
        return 0.0 if share < cfg.min_probability else min(share, cfg.max_fraction)
