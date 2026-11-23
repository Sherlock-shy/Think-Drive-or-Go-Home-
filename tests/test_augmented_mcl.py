"""Tests for core/augmented_mcl.py (Augmented MCL injection for kidnapped-robot recovery).

The map and scanner are those of the team's recovery experiment
(Kun_navigation/demo_recovery.py).
"""
import numpy as np
import pytest

from core.augmented_mcl import average_likelihood, scan_log_likelihoods
from core.grid import OccupancyGrid
from core.particle_filter import GridParticleFilter

ANGLES = np.linspace(-np.pi, np.pi, 32, endpoint=False)
MAX_RANGE = 9.0


def demo_grid(origin=(0.0, 0.0)):
    data = np.zeros((22, 32), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    data[12:18, 5:10] = 100
    data[2:10, 23:26] = 100
    data[16:, 20:22] = 100
    return OccupancyGrid(data, resolution=0.25, origin=origin)


def simulate_scan(grid, pose, rng, noise=0.02):
    """Ranges from pose to the first occupied cell along each beam, with noise."""
    distances = np.arange(grid.resolution / 8, MAX_RANGE, grid.resolution / 8)
    bearings = pose[2] + ANGLES[:, None]
    cols = np.floor((pose[0] + np.cos(bearings) * distances - grid.origin[0])
                    / grid.resolution).astype(int)
    rows = np.floor((pose[1] + np.sin(bearings) * distances - grid.origin[1])
                    / grid.resolution).astype(int)
    inside = (rows >= 0) & (rows < grid.data.shape[0]) & (cols >= 0) & (cols < grid.data.shape[1])
    hits = np.zeros_like(inside)
    hits[inside] = grid.data[rows[inside], cols[inside]] == 100
    ranges = np.where(hits.any(axis=1), distances[hits.argmax(axis=1)], MAX_RANGE)
    noisy = np.clip(ranges + rng.normal(0.0, noise, len(ranges)), 0.001, MAX_RANGE)
    return np.where(ranges < MAX_RANGE, noisy, MAX_RANGE)


# ------------------------------------------------------------------ scan likelihood

def test_likelihood_model_matches_the_filter_weights():
    grid = demo_grid()
    pf = GridParticleFilter(grid.data, grid.resolution, count=300, seed=5)
    scan = simulate_scan(grid, (2.0, 3.0, 0.5), np.random.default_rng(1))
    loglik, n_beams = scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE)
    pf.update(ANGLES, scan, MAX_RANGE)
    expected = np.exp(loglik - loglik.max())
    assert n_beams == int((scan < MAX_RANGE).sum()) > 0
    np.testing.assert_allclose(pf.weights, expected / expected.sum(), rtol=1e-9, atol=1e-12)


def test_particles_off_the_map_in_walls_or_with_zero_weight_have_zero_likelihood():
    grid = demo_grid()
    pf = GridParticleFilter(grid.data, grid.resolution, count=5, seed=0)
    pf.particles[:] = [[1.4, 1.3, 0.0], [-3.0, 1.0, 0.0], [0.1, 0.1, 0.0], [3.0, 1.0, 0.0],
                       [1.4, 1.3, 0.0]]
    pf.weights[:] = [0.25, 0.25, 0.25, 0.25, 0.0]
    scan = simulate_scan(grid, (1.4, 1.3, 0.0), np.random.default_rng(0))
    loglik, n_beams = scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE)
    assert np.isfinite(loglik[[0, 3]]).all() and np.isneginf(loglik[[1, 2, 4]]).all()
    assert average_likelihood(loglik, n_beams) == pytest.approx(
        np.exp(loglik[[0, 3]] / n_beams).sum() / 5)


def test_a_scan_with_no_hits_gives_no_evidence():
    grid = demo_grid()
    pf = GridParticleFilter(grid.data, grid.resolution, count=50, seed=0)
    for scan in (np.full(32, MAX_RANGE), np.full(32, np.inf)):
        loglik, n_beams = scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE)
        assert n_beams == 0 and average_likelihood(loglik, n_beams) is None
