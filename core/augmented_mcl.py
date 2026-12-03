"""Augmented MCL: adaptive random-particle injection for kidnapped-robot recovery.

The team's ParticleFilter (core/particle_filter.py) replaces a fixed share of
its particles (injection_fraction, 5 %) with random free-space poses after
every update. That lets a kidnapped robot recover, but it spends those
particles on random guesses even when the robot is well localised, and it
cannot inject more when the robot is clearly lost.

AugmentedParticleFilter keeps that filter, its sensor model and its interface,
and changes only how many particles are injected after each update, following
Augmented MCL (Thrun, Burgard and Fox, Probabilistic Robotics, 2005, Table 8.3):

    w_avg   = average measurement likelihood of the particles for this scan
    w_slow += alpha_slow * (w_avg - w_slow)      long-term average
    w_fast += alpha_fast * (w_avg - w_fast)      short-term average
    inject a share p = max(0, 1 - w_fast / w_slow) of random particles

Nothing is injected while the scans fit the map about as well as they have
on average, as w_fast then stays close to w_slow. When a run of scans fits
worse, w_fast drops below w_slow and p rises. A kidnap does that, but so can a
stretch of scans that fit worse for another reason while the robot is still
localised; the random particles can then outscore the true pose and the filter
can lose track without any kidnap (the "lost without a kidnap" count in
experiments/results/kidnap_return/summary.md).

Deliberate differences from Table 8.3:
  * w_avg uses the per-beam geometric mean of each particle's likelihood,
    exp(log L / number of beams). The raw product over 30+ beams swings by many
    orders of magnitude between scans, which would make w_fast / w_slow jump
    while the robot is well localised.
  * p below min_probability counts as 0, because sensor noise alone moves
    w_fast a little. p is capped at max_fraction, so at least
    1 - max_fraction of the particles always come from the current belief,
    even while the robot is lost. (If a scan rules out every particle, the
    filter replaces all of them, as ParticleFilter does.)
  * As in ROS AMCL (pf.c), both averages start at the first w_avg instead of
    0, and a scan with w_avg = 0 (every particle ruled out) leaves them
    unchanged.
  * Table 8.3 draws each new particle at random with probability p. Here
    ceil(p * N) particles are replaced, a fixed number instead of a random one,
    in the same way as ParticleFilter.inject_random.

An option that is not part of Table 8.3, off by default: exclude_injected=True
(our variant) leaves the particles injected after one scan out of w_avg for
the next scan. They are random guesses that score badly and hold w_avg down,
so with them (Table 8.3) injection goes on for a while after the robot has
recovered. Leaving them out shortens that tail and roughly halves the number
of particles injected. In our runs it also relocalised slightly less often after
a kidnap, but not significantly once the paired tests are adjusted (Holm).
experiments/results/kidnap_return/summary.md compares the two (the augmented
and augmented_excl arms). ROS AMCL (pf.c) shortens the tail another way, by
resetting both averages after every injection; that is not implemented here.

AugmentedParticleFilter has the same constructor and methods as
ParticleFilter, so it is a drop-in replacement: predict(odom_delta),
update(scan_ranges, scan_angles), estimate(). random_injection=False gives
plain MCL with no injection, as in ParticleFilter. reset_global() also
restarts w_slow and w_fast, as ROS AMCL does. w_slow starts at the first
scan's w_avg, so start the filter localised (for example, particles around the
dock pose), or w_slow begins at a low value and takes a long time to reach the
healthy level. In a kidnapping test the teleport is never given to the filter.

Pure Python + numpy. No ROS imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.grid import FREE
from core.particle_filter import GridParticleFilter, ParticleFilter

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


class AugmentedParticleFilter(ParticleFilter):
    """ParticleFilter whose random injection follows Augmented MCL.

    After each update: last_w_avg, rule.w_slow, rule.w_fast,
    last_injection_probability (the share of particles replaced, 0 while the
    scans fit as well as they have on average), injected_total and
    injection_steps (particles injected by update, including a full
    re-injection when every particle is ruled out). The posterior getters
    (estimate, get_spread, ...) behave exactly as in ParticleFilter, because its
    own update computes them. exclude_injected=True selects our variant that
    leaves freshly injected particles out of w_avg (see the module docstring);
    the default, False, is Table 8.3.
    """

    def __init__(self, grid, n_particles: int = 500, random_injection: bool = True, seed=None,
                 config: InjectionConfig | None = None, exclude_injected: bool = False):
        super().__init__(grid, n_particles, random_injection, seed)
        self.rule = InjectionRule(config)
        self.exclude_injected = exclude_injected
        self.last_w_avg = None
        self.last_injection_probability = 0.0
        self.injected_total = 0
        self.injection_steps = 0
        self._fresh = np.zeros(len(self.weights), dtype=bool)  # injected after the last scan
        self._injected_this_update = 0

    def update(self, scan_ranges, scan_angles) -> None:
        """ParticleFilter.update, injecting the share the Augmented MCL rule gives.

        w_avg comes from the predicted particles before this scan reweights
        them (with exclude_injected, only those not injected after the previous
        scan). ParticleFilter.update then does the weighting, caches the
        posterior (pose, spread and anything it caches in future) before any
        resampling, and injects self.injection_fraction, which is set to the
        rule's share for the call. Its inject_random calls are counted and
        their particles marked by the override below.
        """
        ranges = np.asarray(scan_ranges, float)
        angles = np.asarray(scan_angles, float)
        if angles.ndim != 1 or angles.shape != ranges.shape:  # same check and message
            raise ValueError("angles and ranges must be matching 1D arrays")
        if not self.max_range > 0:
            raise ValueError("max_range must be positive")
        limit = np.finfo(float).max if math.isinf(self.max_range) else self.max_range

        # Table 8.3 averages every particle. The variant (exclude_injected) leaves out the random
        # guesses injected after the previous scan, unless every particle is one.
        loglik, n_beams = scan_log_likelihoods(self, ranges, angles, limit)
        fresh = self._fresh if self._fresh.shape == loglik.shape else np.zeros_like(loglik, bool)
        if self.exclude_injected and fresh.any() and not fresh.all():
            loglik = loglik[~fresh]
        self.last_w_avg = average_likelihood(loglik, n_beams)
        share = self.rule.share(self.last_w_avg) if self.random_injection else 0.0
        self.last_injection_probability = share

        self._injected_this_update = 0
        fixed_fraction = self.injection_fraction
        self.injection_fraction = share
        try:
            super().update(ranges, angles)
        finally:
            self.injection_fraction = fixed_fraction
        if share == 0:  # the update only resampled, so no particle is a fresh guess
            self._fresh = np.zeros(len(self.weights), dtype=bool)
        self.injected_total += self._injected_this_update
        self.injection_steps += int(self._injected_this_update > 0)

    def reset_global(self) -> None:
        """ParticleFilter.reset_global, also starting the injection averages again.

        The particles now cover the whole map, so the next scans fit far worse
        than the localised belief that set w_slow. Kept averages would read that
        as a fresh kidnap and inject up to max_fraction of the particles for many
        steps. Both averages restart at the next scan's w_avg, as when the filter
        is made; Nav2 AMCL's pf_init_model, which its global localisation calls,
        also sets both to 0, which its update reads as unset (nav2_amcl pf.c).
        """
        super().reset_global()
        self.rule.w_slow = self.rule.w_fast = None
        self.last_w_avg = None
        self.last_injection_probability = 0.0
        self._fresh = np.zeros(len(self.weights), dtype=bool)

    def inject_random(self, fraction) -> int:
        """ParticleFilter.inject_random, also counting and marking the new particles.

        The same steps and random draws: resample, then replace
        ceil(fraction * N) particles with random free-space poses. The new
        particles are remembered, so that with exclude_injected the next scan
        can leave them out of w_avg.
        """
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1")
        if fraction == 0:
            return 0
        self.resample()
        count = int(np.ceil(len(self.weights) * fraction))
        indices = self.rng.choice(len(self.weights), count, replace=False)
        self.particles[indices] = self._sample_free(count)
        self._fresh = np.zeros(len(self.weights), dtype=bool)
        self._fresh[indices] = True
        self._injected_this_update += count
        return count
