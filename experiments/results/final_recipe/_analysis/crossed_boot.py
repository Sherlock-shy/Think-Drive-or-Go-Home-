"""Shared statistics for the final-recipe analyses (added 27 Nov).

Every network (seed) plays the SAME maps, so maps are crossed with seeds, not nested in them. The crossed
bootstrap therefore draws, in each replicate, seeds with replacement AND one set of maps with replacement that is
shared by every seed. The earlier nested version (verdict_all.py, and the first wait_drive_stats.py) drew maps
separately for each seed. The independent review of the wait-or-drive test showed that this gives intervals that
are too narrow whenever a map's difference is shared across networks, most of all against a single rule run.

Also here: the random-effects standard error for a crossed seeds x maps table, used for the most cautious
interval (t with seeds - 1 degrees of freedom), and the exact McNemar test.
"""
import math

import numpy as np

N_BOOT = 4000
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


class Crossed:
    """Pre-drawn bootstrap weights for one set of n maps. Every comparison on the same maps reuses them (common
    random numbers), so mirrored comparisons get exactly mirrored intervals."""

    def __init__(self, n_maps, n_boot=N_BOOT, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n, self.b = n_maps, n_boot
        self.wm = self.rng.multinomial(n_maps, np.full(n_maps, 1.0 / n_maps), size=n_boot).T.astype(np.float64)
        self._ws = {}

    def _seed_weights(self, s):
        if s not in self._ws:
            self._ws[s] = self.rng.multinomial(s, np.full(s, 1.0 / s), size=self.b).astype(np.float64)  # b x s
        return self._ws[s]

    def interval(self, D, valid=None):
        """Mean over seeds of each seed's mean over maps. D: seeds x maps (one row for a single run).
        valid (0/1, same shape) restricts each seed's mean to its valid maps. Returns (point, lo, hi)."""
        D = np.atleast_2d(np.asarray(D, dtype=np.float64))
        V = np.ones_like(D) if valid is None else np.atleast_2d(np.asarray(valid, dtype=np.float64))
        assert D.shape == V.shape and D.shape[1] == self.n, (D.shape, self.n)
        DV = np.where(V > 0, D, 0.0)
        point = float(np.mean(DV.sum(axis=1) / np.maximum(V.sum(axis=1), 1e-12)))
        per_seed = (DV @ self.wm) / np.maximum(V @ self.wm, 1e-12)  # seeds x b
        S = D.shape[0]
        bs = per_seed[0] if S == 1 else (self._seed_weights(S) * per_seed.T).sum(axis=1) / S
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return point, float(lo), float(hi)


def nested_binary(D, rng, n_boot=N_BOOT):
    """The earlier (nested) method, kept only to show what changed: resample seeds, then each seed's maps
    separately (one multinomial per seed over the -1/0/+1 differences)."""
    d = [np.asarray(x) for x in np.atleast_2d(D)]
    n = len(d[0])
    probs = np.array([[np.mean(x == -1), np.mean(x == 0), np.mean(x == 1)] for x in d])
    point = float(np.mean([x.mean() for x in d]))
    idx = rng.integers(len(d), size=(n_boot, len(d)))
    counts = rng.multinomial(n, probs[idx])
    bs = ((counts[..., 2] - counts[..., 0]) / n).mean(axis=1)
    return point, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def anova_se(D):
    """Standard error of the grand mean of a seeds x maps table under crossed random effects (seeds random,
    maps random, one value per cell): sqrt((MS_seeds + MS_maps - MS_residual) / (seeds x maps)).

    The numerator is never taken below MS_residual (documented 28 Nov; the floor was in the code from the start).
    The formula can fall below the network-by-map noise alone, or below 0, when the seed and map mean squares are
    small. So the standard error is at least the one from that noise alone, which keeps the interval cautious."""
    D = np.atleast_2d(np.asarray(D, dtype=np.float64))
    S, n = D.shape
    if S == 1:
        return float(D[0].std(ddof=1) / math.sqrt(n))
    gm, rm, cm = D.mean(), D.mean(axis=1, keepdims=True), D.mean(axis=0, keepdims=True)
    ms_s = n * float(((rm - gm) ** 2).sum()) / (S - 1)
    ms_m = S * float(((cm - gm) ** 2).sum()) / (n - 1)
    ms_e = float(((D - rm - cm + gm) ** 2).sum()) / ((S - 1) * (n - 1))
    return math.sqrt(max(ms_s + ms_m - ms_e, ms_e) / (S * n))


def cautious(D):
    """The most cautious interval: mean +- t(0.975, seeds - 1) x the random-effects standard error (1.96 for a
    single run). With 5 seeds t = 2.776, so this is much wider than the bootstrap; it is a robustness check."""
    D = np.atleast_2d(np.asarray(D, dtype=np.float64))
    S = D.shape[0]
    t = T975.get(S - 1, 1.96) if S > 1 else 1.96
    p, se = float(D.mean()), anova_se(D)
    return p, p - t * se, p + t * se


def mcnemar_p(a, b):
    """Exact two-sided McNemar p-value for paired 0/1 outcomes."""
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
