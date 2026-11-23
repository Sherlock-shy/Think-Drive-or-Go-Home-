"""Augmented MCL: adaptive random-particle injection for kidnapped-robot recovery.

The team's ParticleFilter (core/particle_filter.py) replaces a fixed share of
its particles (injection_fraction, 5 %) with random free-space poses after
every update. That lets a kidnapped robot recover, but it spends those
particles on random guesses even when the robot is well localised, and it
cannot inject more when the robot is clearly lost.

Augmented MCL (Thrun, Burgard and Fox, Probabilistic Robotics, 2005, Table 8.3)
decides how many particles to inject from how well the scans match the map.
Its input is w_avg, the average measurement likelihood of the particles for a
scan. This module computes it with exactly the sensor model of the team's
filter, so both agree on what a good match is:

  * scan_log_likelihoods(): each particle's log-likelihood of a scan, with the
    same model and beam selection as GridParticleFilter.update.
  * average_likelihood(): w_avg, from the per-beam geometric mean of each
    particle's likelihood, exp(log L / number of beams). The raw product over
    30+ beams swings by many orders of magnitude between scans, which would
    make the averages of Table 8.3 jump while the robot is well localised.

Pure Python + numpy. No ROS imports.
"""
from __future__ import annotations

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
