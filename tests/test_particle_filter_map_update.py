import copy

import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter


def make_map(size=8, resolution=1.0, origin=(10.0, -5.0)):
    data = np.zeros((size, size), dtype=int)
    data[0, :] = data[-1, :] = 100
    data[:, 0] = data[:, -1] = 100
    return OccupancyGrid(data, resolution, origin)


def make_filter():
    pf = ParticleFilter(make_map(), n_particles=3, seed=42)
    pf.particles[:] = [
        [2.5, 2.5, 0.0],
        [3.5, 3.5, 0.5],
        [4.5, 4.5, -0.5],
    ]
    pf.weights[:] = [0.2, 0.3, 0.5]
    return pf


@pytest.mark.parametrize(
    "size,resolution,origin",
    [
        (12, 1.0, (8.0, -7.0)),
        (24, 0.5, (8.0, -7.0)),
    ],
)
def test_map_change_preserves_world_poses(size, resolution, origin):
    pf = make_filter()
    world_before = pf.particles.copy()
    world_before[:, :2] += pf.origin
    pose_before = pf.estimate()
    rng_before = copy.deepcopy(pf.rng.bit_generator.state)

    pf.set_map(make_map(size, resolution, origin))

    world_after = pf.particles.copy()
    world_after[:, :2] += pf.origin
    np.testing.assert_allclose(world_after, world_before)
    np.testing.assert_allclose(pf.weights, [0.2, 0.3, 0.5])
    assert pf.estimate() == pytest.approx(pose_before)
    assert pf.resolution == resolution
    assert pf.grid.shape == (size, size)
    assert pf.rng.bit_generator.state == rng_before


@pytest.mark.parametrize("cell_value", [100, -1])
def test_new_obstacle_or_unknown_cell_removes_particle_weight(cell_value):
    pf = make_filter()
    particles_before = pf.particles.copy()
    grid = make_map()
    grid.data[2, 2] = cell_value

    pf.set_map(grid)

    np.testing.assert_array_equal(pf.particles, particles_before)
    np.testing.assert_allclose(pf.weights, [0.0, 0.375, 0.625])
    assert pf.estimate() == pytest.approx((14.5, -0.5, -0.5))


def test_map_shrink_removes_outside_particle_weight():
    pf = make_filter()
    pf.particles[2, :2] = [6.5, 6.5]

    pf.set_map(make_map(size=6))

    np.testing.assert_allclose(pf.weights, [0.4, 0.6, 0.0])


def test_map_change_refreshes_sampling_and_wall_distances():
    pf = make_filter()
    grid = make_map()
    grid.data[1, 1] = 100

    pf.set_map(grid)

    # Cell (2, 2) is now closest to the new obstacle at (1, 1).
    assert pf.wall_distance[1, 1] == 0.0
    assert pf.wall_distance[2, 2] == pytest.approx(np.sqrt(2))
    assert not np.any(np.all(pf.free_cells == [1, 1], axis=1))

    # Restrict the next map to exactly one free cell.
    data = np.full((8, 8), 100, dtype=int)
    data[4, 4] = 0
    pf.set_map(OccupancyGrid(data, 1.0, (10.0, -5.0)))
    pf.reset_global()

    cells = np.floor(pf.particles[:, :2] / pf.resolution).astype(int)
    np.testing.assert_array_equal(cells, np.full((3, 2), 4))
    np.testing.assert_allclose(pf.weights, np.full(3, 1 / 3))


def test_identical_map_keeps_cache_but_changed_map_clears_it():
    pf = make_filter()
    pf.update([], [])
    cached_pose = pf._posterior_pose
    cached_spread = pf._posterior_spread
    cached_covariance = pf._posterior_covariance
    covariance_before = pf.get_pose_covariance()
    particles_before = pf.particles.copy()
    weights_before = pf.weights.copy()

    pf.set_map(make_map())

    assert pf._posterior_pose is cached_pose
    assert pf._posterior_spread is cached_spread
    assert pf._posterior_covariance is cached_covariance
    np.testing.assert_array_equal(
        pf.get_pose_covariance(), covariance_before
    )
    np.testing.assert_array_equal(pf.particles, particles_before)
    np.testing.assert_array_equal(pf.weights, weights_before)

    grid = make_map()
    grid.data[1, 1] = 100
    pf.set_map(grid)

    assert pf._posterior_pose is None
    assert pf._posterior_spread is None
    assert pf._posterior_covariance is None


@pytest.mark.parametrize("case", ["no_walls", "no_free", "no_survivors"])
def test_rejected_map_preserves_entire_filter_state(case):
    pf = make_filter()
    pf._posterior_pose = pf.estimate()
    pf._posterior_spread = pf.get_spread()
    pf._posterior_covariance = pf.get_pose_covariance()
    cached_covariance = pf._posterior_covariance
    before = copy.deepcopy(pf.__dict__)
    original_grid = pf.occupancy_grid

    if case == "no_walls":
        grid = OccupancyGrid(np.zeros((8, 8)), 1.0, (10.0, -5.0))
    elif case == "no_free":
        grid = OccupancyGrid(np.full((8, 8), 100), 1.0, (10.0, -5.0))
    else:
        grid = make_map(origin=(100.0, 100.0))

    with pytest.raises(ValueError):
        pf.set_map(grid)

    assert pf.occupancy_grid is original_grid
    for name in (
        "grid", "origin", "free_cells", "wall_distance",
        "particles", "weights",
    ):
        np.testing.assert_array_equal(getattr(pf, name), before[name])
    assert pf.resolution == before["resolution"]
    assert pf._posterior_pose == before["_posterior_pose"]
    assert pf._posterior_spread == before["_posterior_spread"]
    assert pf._posterior_covariance is cached_covariance
    np.testing.assert_array_equal(
        pf.get_pose_covariance(), before["_posterior_covariance"]
    )
    assert pf.rng.bit_generator.state == before["rng"].bit_generator.state
def test_world_particles_output_is_an_independent_copy():
    pf = make_filter()
    local_before = pf.particles.copy()
    weights_before = pf.weights.copy()

    world = pf.get_particles_world()

    np.testing.assert_allclose(
        world,
        [
            [12.5, -2.5, 0.0],
            [13.5, -1.5, 0.5],
            [14.5, -0.5, -0.5],
        ],
    )
    assert not np.shares_memory(world, pf.particles)

    world[:] = 999.0
    np.testing.assert_array_equal(pf.particles, local_before)
    np.testing.assert_array_equal(pf.weights, weights_before)


def test_world_particles_output_survives_map_origin_change():
    pf = make_filter()
    world_before = pf.get_particles_world()

    pf.set_map(make_map(size=12, origin=(8.0, -7.0)))

    np.testing.assert_allclose(
        pf.get_particles_world(), world_before
    )