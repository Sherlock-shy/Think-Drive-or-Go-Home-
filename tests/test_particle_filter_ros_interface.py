import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter


def make_filter(count=100):
    data = np.zeros((8, 8), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    grid = OccupancyGrid(data, resolution=1.0, origin=(10.0, -5.0))
    return ParticleFilter(grid, n_particles=count, seed=42)


def test_spread_uses_particle_weights():
    pf = make_filter(2)
    pf.particles[:] = [[2.0, 2.0, 0.0], [4.0, 6.0, 0.0]]
    pf.weights[:] = [0.25, 0.75]

    sx, sy, syaw = pf.get_spread()

    assert sx == pytest.approx(np.sqrt(0.75))
    assert sy == pytest.approx(np.sqrt(3.0))
    assert syaw == pytest.approx(0.0)


def test_heading_spread_wraps_at_pi():
    pf = make_filter(2)
    pf.particles[:] = [
        [2.0, 2.0, np.pi - 0.01],
        [2.0, 2.0, -np.pi + 0.01],
    ]

    sx, sy, syaw = pf.get_spread()

    assert sx == pytest.approx(0.0)
    assert sy == pytest.approx(0.0)
    assert syaw == pytest.approx(np.sqrt(-2 * np.log(np.cos(0.01))))


def test_opposite_headings_have_unbounded_circular_spread():
    pf = make_filter(2)
    pf.particles[:] = [[2.0, 2.0, 0.0], [2.0, 2.0, np.pi]]

    assert np.isinf(pf.get_spread()[2])


def test_update_caches_spread_before_random_injection():
    pf = make_filter()
    pf.particles[:] = [2.0, 2.0, 0.0]
    pf.injection_fraction = 1.0

    # Empty scan leaves the identical input poses equally weighted.
    pf.update([], [])

    assert pf.get_spread() == pytest.approx((0.0, 0.0, 0.0))
    assert np.std(pf.particles[:, 0]) > 0.1
    assert pf.estimate() == pytest.approx((12.0, -3.0, 0.0))

    # Prediction must invalidate the old, zero-spread posterior.
    pf.predict((0.0, 0.0, 0.0))

    assert pf.get_spread()[0] == pytest.approx(
        np.std(pf.particles[:, 0])
    )
    assert pf.get_spread()[0] > 0.1


def test_global_reset_restores_free_particles_and_clears_caches():
    pf = make_filter()
    pf.random_injection = False
    pf.particles[:] = [2.0, 2.0, 0.0]
    pf.update([], [])
    old_pose = pf.estimate()
    assert pf.get_spread() == pytest.approx((0.0, 0.0, 0.0))

    result = pf.reset_global()

    assert result is None
    assert pf.particles.shape == (100, 3)
    np.testing.assert_allclose(pf.weights, 0.01)

    # Particle storage is still map-local in this version.
    cells = np.floor(pf.particles[:, :2] / pf.resolution).astype(int)
    assert np.all((cells >= 1) & (cells <= 6))
    assert np.all(pf.grid[cells[:, 1], cells[:, 0]] == 0)
    assert np.all(pf.particles[:, 2] >= -np.pi)
    assert np.all(pf.particles[:, 2] < np.pi)

    expected_pose = pf.particles[0].copy()
    expected_pose[:2] += pf.origin
    assert pf.estimate() == pytest.approx(tuple(expected_pose))
    assert not np.allclose(pf.estimate(), old_pose)
    assert pf.get_spread()[0] == pytest.approx(
        np.std(pf.particles[:, 0])
    )
    assert pf.get_spread()[0] > 0.1

def test_pose_covariance_uses_weights_and_returns_independent_copy():
    pf = make_filter(2)
    pf.particles[:] = [
        [2.0, 2.0, 0.0],
        [4.0, 6.0, 0.2],
    ]
    pf.weights[:] = [0.25, 0.75]

    covariance = pf.get_pose_covariance()

    # Reported estimate is the second, higher-weight particle.
    expected = np.array([
        [1.0, 2.0, 0.1],
        [2.0, 4.0, 0.2],
        [0.1, 0.2, 0.01],
    ])
    np.testing.assert_allclose(covariance, expected, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12

    covariance[:] = 999.0
    np.testing.assert_allclose(
        pf.get_pose_covariance(), expected, atol=1e-12
    )


def test_pose_covariance_wraps_yaw_at_pi():
    pf = make_filter(2)
    pf.particles[:] = [
        [2.0, 2.0, np.pi - 0.01],
        [2.0, 2.0, -np.pi + 0.01],
    ]

    covariance = pf.get_pose_covariance()

    assert covariance[2, 2] == pytest.approx(0.5 * 0.02 ** 2)
    np.testing.assert_allclose(covariance[:2, :2], 0.0)


def test_pose_covariance_is_finite_for_opposite_headings():
    pf = make_filter(2)
    pf.particles[:] = [
        [2.0, 2.0, 0.0],
        [2.0, 2.0, np.pi],
    ]

    covariance = pf.get_pose_covariance()

    assert np.all(np.isfinite(covariance))
    assert covariance[2, 2] == pytest.approx(0.5 * np.pi ** 2)
    assert np.isinf(pf.get_spread()[2])


def test_pose_covariance_is_cached_before_injection():
    pf = make_filter()
    pf.particles[:] = [2.0, 2.0, 0.0]
    pf.injection_fraction = 1.0

    pf.update([], [])

    assert np.std(pf.particles[:, 0]) > 0.1
    np.testing.assert_allclose(pf.get_pose_covariance(), 0.0)

    returned = pf.get_pose_covariance()
    returned[:] = 999.0
    np.testing.assert_allclose(pf.get_pose_covariance(), 0.0)


@pytest.mark.parametrize("operation", ["predict", "reset", "map"])
def test_pose_covariance_cache_is_invalidated(operation):
    pf = make_filter()
    pf.particles[:] = [2.0, 2.0, 0.0]
    pf.injection_fraction = 1.0
    pf.update([], [])
    assert pf._posterior_covariance is not None

    if operation == "predict":
        pf.predict((0.0, 0.0, 0.0))
    elif operation == "reset":
        pf.reset_global()
    else:
        data = pf.grid.copy()
        # Turn one border obstacle into free space; existing particles survive.
        data[0, 3] = 0
        pf.set_map(
            OccupancyGrid(data, pf.resolution, tuple(pf.origin))
        )

    assert pf._posterior_covariance is None
    assert np.all(np.isfinite(pf.get_pose_covariance()))
    assert pf.get_pose_covariance()[0, 0] > 0