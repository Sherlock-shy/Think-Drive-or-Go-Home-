"""Tests for core/augmented_mcl.py (Augmented MCL injection for kidnapped-robot recovery).

The map, scanner and teleport poses are those of the team's recovery
experiment (Kun_navigation/demo_recovery.py). In the kidnap tests the robot is
moved without any odometry, and recovery means position error <= 0.3 m and
heading error <= 15 degrees for five observations in a row.
"""
import numpy as np
import pytest

from core.augmented_mcl import (AugmentedParticleFilter, InjectionConfig, InjectionRule,
                                average_likelihood, scan_log_likelihoods)
from core.grid import OccupancyGrid
from core.particle_filter import GridParticleFilter, ParticleFilter

ANGLES = np.linspace(-np.pi, np.pi, 32, endpoint=False)
MAX_RANGE = 9.0
START = np.array([1.4, 1.3, 0.08])
KIDNAP_STEP = 20
POSE_A, POSE_C = (4.4, 3.4, 1.2), (6.8, 3.4, -1.2)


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


def localised_filter(n=500, seed=0, cls=AugmentedParticleFilter, **kwargs):
    """A filter whose particles start near START, as in the recovery experiment."""
    pf = cls(demo_grid(), n_particles=n, seed=seed, **kwargs)
    pf.max_range = MAX_RANGE
    init = START + np.random.default_rng(seed + 1000).normal(0.0, [0.05, 0.05, 0.03], (n, 3))
    init[:, 2] = (init[:, 2] + np.pi) % (2 * np.pi) - np.pi
    pf.particles[:] = init
    pf.weights[:] = 1.0 / n
    return pf


def kidnap_trace(pf, kidnap_pose, steps, seed):
    """Kidnap at KIDNAP_STEP. Per step: is the estimate accurate, particles injected."""
    grid, rng = demo_grid(), np.random.default_rng(seed + 2000)
    accurate, injected = [], []
    for step in range(steps):
        truth = START if step < KIDNAP_STEP else np.asarray(kidnap_pose)
        before = pf.injected_total
        pf.predict((0.0, 0.0, 0.0))  # the teleport is never reported as odometry
        pf.update(simulate_scan(grid, truth, rng), ANGLES)
        x, y, theta = pf.estimate()
        heading_error = abs((theta - truth[2] + np.pi) % (2 * np.pi) - np.pi)
        accurate.append(np.hypot(x - truth[0], y - truth[1]) <= 0.3
                        and heading_error <= np.radians(15))
        injected.append(pf.injected_total - before)
    return accurate, injected


def recovery_step(accurate):
    """First step of five accurate estimates in a row after the kidnap, or None."""
    for end in range(KIDNAP_STEP + 4, len(accurate)):
        if all(accurate[end - 4:end + 1]):
            return end
    return None


def assert_same_posterior(a, b):
    """Every value ParticleFilter.update caches for its getters (pose, spread, ...) matches."""
    cache_a = {k: v for k, v in vars(a).items() if k.startswith("_posterior")}
    cache_b = {k: v for k, v in vars(b).items() if k.startswith("_posterior")}
    assert cache_a and cache_a.keys() == cache_b.keys()
    for key, value in cache_a.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(cache_b[key]), err_msg=key)


def run_kidnap(pf, kidnap_pose, steps=60, seed=0):
    """Kidnap at KIDNAP_STEP; return the observations needed to recover, or None."""
    end = recovery_step(kidnap_trace(pf, kidnap_pose, steps, seed)[0])
    return None if end is None else end - KIDNAP_STEP + 1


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


# ------------------------------------------------------------------ injection rule

@pytest.mark.parametrize("kwargs", [
    {"alpha_slow": 0.1, "alpha_fast": 0.1}, {"alpha_slow": -0.01},
    {"alpha_fast": 1.5}, {"min_probability": 0.6}, {"max_fraction": 0.0},
])
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        InjectionConfig(**kwargs)


def test_injection_share_follows_table_8_3():
    rule = InjectionRule(InjectionConfig(alpha_slow=0.1, alpha_fast=0.5))
    assert [rule.share(0.8) for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rule.share(0.2) == pytest.approx(1 - 0.5 / 0.74)    # w_fast 0.5, w_slow 0.74
    assert rule.share(0.2) == pytest.approx(1 - 0.35 / 0.686)
    assert rule.share(0.2) == 0.5                              # 0.569, capped at max_fraction
    assert (rule.w_slow, rule.w_fast) == pytest.approx((0.6374, 0.275))


def test_small_dips_from_sensor_noise_inject_nothing():
    rule = InjectionRule(InjectionConfig(alpha_slow=0.1, alpha_fast=0.5))
    rule.share(0.80)
    assert rule.share(0.78) == 0.0  # 1 - 0.79 / 0.798 = 0.01 < min_probability


@pytest.mark.parametrize("no_evidence", [None, 0.0, float("nan")])
def test_no_evidence_leaves_the_averages_alone(no_evidence):
    # None: no beam hit anything. 0.0: every particle was ruled out.
    rule = InjectionRule(InjectionConfig(alpha_slow=0.1, alpha_fast=0.5))
    assert rule.share(no_evidence) == 0.0 and rule.w_slow is None and rule.w_fast is None
    rule.share(0.8)
    assert rule.share(no_evidence) == 0.0
    assert (rule.w_slow, rule.w_fast) == pytest.approx((0.8, 0.8))


# ------------------------------------------------------------------ filter

@pytest.mark.parametrize("max_range", [MAX_RANGE, np.inf])
def test_matches_particle_filter_exactly_when_injection_is_off(max_range):
    grid = demo_grid(origin=(10.0, -4.0))
    plain = ParticleFilter(grid, n_particles=300, random_injection=False, seed=4)
    augmented = AugmentedParticleFilter(grid, n_particles=300, random_injection=False, seed=4)
    rng = np.random.default_rng(9)
    for pf in (plain, augmented):
        pf.max_range = max_range
        pf.particles[:] = START + np.random.default_rng(1).normal(0.0, 0.05, (300, 3))
    for _ in range(15):
        scan = simulate_scan(demo_grid(), START, rng)
        for pf in (plain, augmented):
            pf.predict((0.02, 0.0, 0.01))
            pf.update(scan, ANGLES)
        np.testing.assert_array_equal(augmented.particles, plain.particles)
        assert augmented.estimate() == plain.estimate()
        assert augmented.get_spread() == plain.get_spread()
        assert_same_posterior(augmented, plain)


def test_posterior_is_cached_before_injection_as_in_particle_filter():
    # Give a plain ParticleFilter the augmented filter's state just before a scan
    # that makes it inject: every cached posterior value must be the same.
    augmented, grid, rng = localised_filter(), demo_grid(), np.random.default_rng(5)
    for step in range(KIDNAP_STEP + 2):
        truth = START if step < KIDNAP_STEP else np.asarray(POSE_A)
        augmented.predict((0.0, 0.0, 0.0))
        augmented.update(simulate_scan(grid, truth, rng), ANGLES)
    plain = localised_filter(cls=ParticleFilter, random_injection=False)
    plain.particles, plain.weights = augmented.particles.copy(), augmented.weights.copy()
    scan = simulate_scan(grid, np.asarray(POSE_A), rng)
    for pf in (augmented, plain):
        pf.update(scan, ANGLES)
    assert augmented.last_injection_probability > 0
    assert_same_posterior(augmented, plain)


def test_spread_is_the_posterior_before_injection():
    pf, grid, rng = localised_filter(), demo_grid(), np.random.default_rng(5)
    for step in range(KIDNAP_STEP + 3):  # kidnapped, so particles are injected
        truth = START if step < KIDNAP_STEP else np.asarray(POSE_A)
        pf.predict((0.0, 0.0, 0.0))
        pf.update(simulate_scan(grid, truth, rng), ANGLES)
    assert pf.last_injection_probability > 0
    spread = pf.get_spread()
    assert spread != pf._compute_spread()  # what the injected particles would give
    assert spread == pf.get_spread()  # stays the same until the next predict


def test_is_a_drop_in_particle_filter():
    pf = AugmentedParticleFilter(demo_grid(origin=(10.0, -4.0)), n_particles=200, seed=1)
    pf.max_range = MAX_RANGE
    assert isinstance(pf, ParticleFilter)
    pf.particles[:] = [1.4, 1.3, 0.0]
    scan = simulate_scan(demo_grid(), (1.4, 1.3, 0.0), np.random.default_rng(0))
    pf.predict((0.0, 0.0, 0.0))
    pf.update(scan, ANGLES)
    assert pf.estimate() == pytest.approx((11.4, -2.7, 0.0), abs=0.1)


def test_mismatched_scan_arrays_raise_the_filters_own_error():
    pf = localised_filter()
    with pytest.raises(ValueError, match="matching 1D arrays"):
        pf.update(np.full(5, 2.0), ANGLES)


def test_same_seed_gives_the_same_run_and_another_seed_does_not():
    a, b, c = localised_filter(seed=3), localised_filter(seed=3), localised_filter(seed=4)
    for pf in (a, b, c):
        kidnap_trace(pf, POSE_A, steps=30, seed=3)
    np.testing.assert_array_equal(a.particles, b.particles)
    assert not np.array_equal(a.particles, c.particles)


def test_w_avg_is_taken_from_the_predicted_particles_before_the_update():
    pf, grid, rng = localised_filter(), demo_grid(), np.random.default_rng(3)
    pf.predict((0.0, 0.0, 0.0))
    scan = simulate_scan(grid, START, rng)
    expected = average_likelihood(*scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE))
    pf.update(scan, ANGLES)
    assert pf.last_w_avg == pytest.approx(expected, rel=1e-12)


def test_inject_random_makes_the_same_draws_as_particle_filter():
    plain, augmented = localised_filter(cls=ParticleFilter, seed=6), localised_filter(seed=6)
    assert plain.inject_random(0.3) == augmented.inject_random(0.3) == 150
    np.testing.assert_array_equal(augmented.particles, plain.particles)
    assert augmented._fresh.sum() == 150
    assert augmented.inject_random(0.0) == 0  # as ParticleFilter: nothing changes
    np.testing.assert_array_equal(augmented.particles, plain.particles)
    with pytest.raises(ValueError):
        augmented.inject_random(1.5)


@pytest.mark.parametrize("exclude_injected", [True, False])
def test_freshly_injected_particles_are_left_out_of_the_next_w_avg(exclude_injected):
    pf = localised_filter(exclude_injected=exclude_injected)
    grid, rng = demo_grid(), np.random.default_rng(4)
    pf.update(simulate_scan(grid, START, rng), ANGLES)
    pf.inject_random(0.2)  # as after a scan that triggered injection
    pf.predict((0.0, 0.0, 0.0))
    scan = simulate_scan(grid, START, rng)
    loglik, n_beams = scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE)
    without_guesses = average_likelihood(loglik[~pf._fresh], n_beams)
    with_guesses = average_likelihood(loglik, n_beams)
    pf.update(scan, ANGLES)
    assert without_guesses > with_guesses  # the random guesses score worse
    expected = without_guesses if exclude_injected else with_guesses
    assert pf.last_w_avg == pytest.approx(expected, rel=1e-12)


def test_a_scan_with_no_hits_leaves_the_injection_rule_alone():
    pf = localised_filter()
    pf.update(np.full(32, np.inf), ANGLES)
    assert pf.last_w_avg is None and pf.rule.w_slow is None and pf.injected_total == 0


def test_no_injection_while_the_robot_is_localised():
    pf, rng, grid = localised_filter(), np.random.default_rng(7), demo_grid()
    for _ in range(30):
        pf.predict((0.0, 0.0, 0.0))
        pf.update(simulate_scan(grid, START, rng), ANGLES)
    assert pf.injection_steps == 0 and pf.injected_total == 0
    assert np.hypot(*(np.asarray(pf.estimate())[:2] - START[:2])) < 0.1


@pytest.mark.parametrize("kidnap_pose", [POSE_A, POSE_C])
def test_recovers_from_a_kidnap_in_most_runs(kidnap_pose):
    # Seeds 0-9 recover in 10/10 (pose A) and 9/10 (pose C) runs within 60
    # observations (8/10 and 9/10 with exclude_injected); a run that fails
    # locks onto a wrong but similar-looking place.
    recovered = 0
    for seed in range(10):
        pf = localised_filter(seed=seed)
        observations = run_kidnap(pf, kidnap_pose, steps=KIDNAP_STEP + 60, seed=seed)
        recovered += observations is not None
        assert pf.injection_steps > 0
    assert recovered >= 7


def test_the_default_is_table_8_3_and_leaving_out_fresh_particles_is_an_option():
    grid = demo_grid()
    assert AugmentedParticleFilter(grid, n_particles=50, seed=0).exclude_injected is False
    assert AugmentedParticleFilter(grid, n_particles=50, seed=0, exclude_injected=True).exclude_injected is True
    # by default the next w_avg is the mean over every particle, the random ones just injected too
    pf, rng = localised_filter(), np.random.default_rng(4)
    pf.update(simulate_scan(grid, START, rng), ANGLES)
    pf.inject_random(0.2)
    pf.predict((0.0, 0.0, 0.0))
    scan = simulate_scan(grid, START, rng)
    every_particle = average_likelihood(*scan_log_likelihoods(pf, scan, ANGLES, MAX_RANGE))
    pf.update(scan, ANGLES)
    assert pf.last_w_avg == pytest.approx(every_particle, rel=1e-12)


def test_leaving_out_fresh_particles_stops_injection_sooner_after_recovery():
    # Table 8.3 (the default) goes on injecting for a while after the robot has recovered, because the
    # random particles it injected score badly and hold w_avg down. The variant leaves them out of the
    # next w_avg: w_fast is back near w_slow within 20 steps, and fewer particles are injected in all.
    for seed in range(5):
        tail, total = {}, {}
        for exclude in (False, True):
            pf = localised_filter(seed=seed, exclude_injected=exclude)
            accurate, injected = kidnap_trace(pf, POSE_A, steps=KIDNAP_STEP + 80, seed=seed)
            end = recovery_step(accurate)
            assert end is not None
            tail[exclude], total[exclude] = sum(injected[end + 20:]), sum(injected)
        assert tail[True] == 0 < tail[False]
        assert total[True] < total[False]


def test_a_global_reset_starts_the_injection_averages_again():
    # After reset_global() the particles cover the whole map, so the next scan fits far worse than
    # the localised belief that set w_slow. Kept averages would read that as a fresh kidnap and
    # inject; restarted, they begin at the reset belief's own fit, as when the filter is made.
    pf, rng, grid = localised_filter(), np.random.default_rng(7), demo_grid()
    for step in range(KIDNAP_STEP + 10):
        truth = START if step < KIDNAP_STEP else np.asarray(POSE_A)
        pf.predict((0.0, 0.0, 0.0))
        pf.update(simulate_scan(grid, truth, rng), ANGLES)
    assert pf.rule.w_slow is not None and pf.injected_total > 0 and pf._fresh.any()
    pf.reset_global()
    assert pf.rule.w_slow is None and pf.rule.w_fast is None
    assert pf.last_w_avg is None and pf.last_injection_probability == 0.0
    assert not pf._fresh.any()  # every particle is new, none is left out of the next w_avg
    injected = pf.injected_total
    pf.predict((0.0, 0.0, 0.0))
    pf.update(simulate_scan(grid, np.asarray(POSE_A), rng), ANGLES)
    assert pf.rule.w_slow == pf.rule.w_fast == pf.last_w_avg
    assert pf.last_injection_probability == 0.0 and pf.injected_total == injected


def test_plain_mcl_stays_lost_and_never_injects():
    pf = localised_filter(random_injection=False)
    assert run_kidnap(pf, POSE_A) is None
    assert pf.injected_total == 0 and pf.injection_steps == 0


def test_losing_every_particle_reinjects_them_all():
    pf = localised_filter()
    pf.particles[:] = [-10.0, -10.0, 0.0]
    pf.update(simulate_scan(demo_grid(), START, np.random.default_rng(0)), ANGLES)
    assert pf.injection_steps == 1 and pf.injected_total == 500
    grid = demo_grid()
    assert all(grid.is_free(grid.world_to_cell(x, y)) for x, y, _ in pf.particles)


def test_losing_every_particle_without_injection_raises():
    pf = localised_filter(random_injection=False)
    pf.particles[:] = [-10.0, -10.0, 0.0]
    with pytest.raises(ValueError, match="all hypotheses lost"):
        pf.update(simulate_scan(demo_grid(), START, np.random.default_rng(0)), ANGLES)


def test_the_default_settings_are_the_documented_ones():
    # the kidnap results were made with these; every other rule test passes its own values
    cfg = InjectionConfig()
    assert (cfg.alpha_slow, cfg.alpha_fast, cfg.min_probability, cfg.max_fraction) == (0.001, 0.1, 0.05, 0.5)
