import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter


def make_filter(random_injection=False, origin=(0.0, 0.0)):
    data = np.zeros((7, 7), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    data[3, 3] = -1
    grid = OccupancyGrid(data, resolution=1.0, origin=origin)
    pf = ParticleFilter(
        grid,
        n_particles=100,
        random_injection=random_injection,
        seed=42,
    )
    pf.max_range = 10.0
    return pf


def assert_particles_are_free(pf):
    cols = np.floor(pf.particles[:, 0]).astype(int)
    rows = np.floor(pf.particles[:, 1]).astype(int)

    assert np.all((rows >= 0) & (rows < 7))
    assert np.all((cols >= 0) & (cols < 7))
    assert np.all(pf.occupancy_grid.data[rows, cols] == 0)


def test_initial_particles_are_valid_and_reproducible():
    pf = make_filter()
    other = make_filter()

    assert pf.particles.shape == (100, 3)
    assert_particles_are_free(pf)
    assert np.all(pf.particles[:, 2] >= -np.pi)
    assert np.all(pf.particles[:, 2] < np.pi)
    np.testing.assert_allclose(pf.weights, 0.01)
    np.testing.assert_array_equal(pf.particles, other.particles)


def test_estimate_applies_map_origin():
    pf = make_filter(origin=(10.0, -4.0))
    pf.particles[:] = [1.5, 2.5, 0.0]

    assert pf.estimate() == pytest.approx((11.5, -1.5, 0.0))

    # A valid scan with no obstacle hits still updates the posterior.
    pf.update([10.0], [0.0])

    assert pf.estimate() == pytest.approx((11.5, -1.5, 0.0))


@pytest.mark.parametrize("injection", [False, True])
def test_scan_favours_pose_matching_wall(injection):
    pf = make_filter(random_injection=injection)

    # From x=1.5, a 4.7 m forward beam hits the right wall.
    # From x=2.5, the same beam ends outside the map.
    pf.particles[:50] = [1.5, 2.5, 0.0]
    pf.particles[50:] = [2.5, 2.5, 0.0]

    pf.update([4.7], [0.0])

    # Shared update takes ranges first, angles second.
    assert pf.estimate() == pytest.approx((1.5, 2.5, 0.0))
    assert np.isfinite(pf.particles).all()
    assert_particles_are_free(pf)
    assert pf.weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(pf.weights, 0.01)


@pytest.mark.parametrize("injection", [False, True])
def test_all_invalid_particles_recovery_switch(injection):
    pf = make_filter(random_injection=injection)
    pf.particles[:] = [-10.0, -10.0, 0.0]

    if injection:
        pf.update([10.0], [0.0])
        assert_particles_are_free(pf)
        pose = pf.estimate()
        cell = pf.occupancy_grid.world_to_cell(pose[0], pose[1])
        assert pf.occupancy_grid.is_free(cell)
    else:
        with pytest.raises(ValueError, match="all hypotheses lost"):
            pf.update([10.0], [0.0])


def test_full_random_injection_restores_free_space_particles():
    pf = make_filter()
    pf.particles[:] = [-10.0, -10.0, 0.0]

    replaced = pf.inject_random(1.0)

    assert replaced == 100
    assert_particles_are_free(pf)
    np.testing.assert_allclose(pf.weights, 0.01)


@pytest.mark.parametrize(
    "delta",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
    ],
)
def test_predict_rejects_invalid_odometry(delta):
    pf = make_filter()

    with pytest.raises(ValueError):
        pf.predict(delta)


def test_motion_is_applied_in_the_particle_frame_and_heading_wraps():
    from core.particle_filter import GridParticleFilter

    pf = make_filter()
    pf.particles[:] = [2.5, 2.5, np.pi / 2]
    GridParticleFilter.predict(pf, 1.0, 0.25, 0.0, translation_std=0.0, turn_std=0.0)
    np.testing.assert_allclose(pf.particles[0], [2.25, 3.5, np.pi / 2])

    pf.particles[:] = [2.5, 2.5, np.pi - 0.01]
    GridParticleFilter.predict(pf, 0.0, 0.0, 0.05, translation_std=0.0, turn_std=0.0)
    np.testing.assert_allclose(pf.particles[0, 2], -np.pi + 0.04)
