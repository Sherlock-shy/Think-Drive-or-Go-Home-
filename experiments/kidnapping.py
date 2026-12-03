"""Kidnapped-robot experiment: no injection vs fixed 5 % vs Augmented MCL.

Run from the repo root:

    python -m experiments.kidnapping                       # 20 seeds, a few minutes
    python -m experiments.kidnapping --seeds 0 1 --steps 60 --particles 500   # quick check
    python -m experiments.kidnapping --workers 4 --plots   # parallel, with a figure

Scenario (the same as Kun_navigation/demo_recovery.py and batch_recovery.py):
a 22 x 32 grid at 0.25 m, a 32-beam lidar with 9 m range, the robot starts at
(1.4, 1.3, 0.08) with particles around that pose, and after observation 20 it
is teleported to pose A, B or C without any odometry. Sensor noise is 0.02 m or
0.05 m. Recovery means position error <= 0.3 m and heading error <= 15 degrees
for five observations in a row; the reported count includes those five.

Methods, all on the team's ParticleFilter with the same seeds and scans:
  none       ParticleFilter, random_injection=False (plain MCL)
  fixed      ParticleFilter, 5 % random particles after every update
  augmented  AugmentedParticleFilter (core/augmented_mcl.py)

The runs of one seed are not independent: every scenario of a seed uses the
same filter seed, starting particles and noise draws, so the three kidnap
poses of a noise level are the same run until the kidnap. The seed is
therefore the unit of the statistics. In a scenario (one run per seed) that
changes nothing; it matters for the rows that pool every scenario ("all").

Writes to --out (default experiments/results/kidnapping/):
  trials.csv   one row per method, pose, noise level and seed
  summary.csv  per method and scenario, and pooled over the scenarios ("all"):
               recovery rate with a 95 % Wilson interval (the number of seeds
               as n), median observations to recover with a 95 % bootstrap
               interval that resamples whole seeds, mean injected particles
               before and after the kidnap
  summary.md   the same as tables, plus a paired exact sign test over seeds
               of augmented vs fixed recovery on identical runs (with one run
               per seed, the exact McNemar test)
  config.json  the settings, so the run can be repeated exactly
  recovery.png fraction recovered within k observations (with --plots;
               needs matplotlib)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from core.augmented_mcl import AugmentedParticleFilter
from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter

METHODS = ("none", "fixed", "augmented")
POSES = {"A": (4.4, 3.4, 1.2), "B": (3.4, 1.3, 2.4), "C": (6.8, 3.4, -1.2)}
NOISES = (0.02, 0.05)
START = (1.4, 1.3, 0.08)
ANGLES = np.linspace(-np.pi, np.pi, 32, endpoint=False)
MAX_RANGE = 9.0
KIDNAP_STEP = 20
POSITION_TOL_M, HEADING_TOL_DEG, CONFIRM = 0.3, 15.0, 5
DEFAULT_OUT = Path("experiments/results/kidnapping")


@dataclass(frozen=True)
class Trial:
    method: str
    pose: str
    noise: float
    seed: int
    particles: int
    steps: int


def demo_grid() -> OccupancyGrid:
    data = np.zeros((22, 32), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    data[12:18, 5:10] = 100
    data[2:10, 23:26] = 100
    data[16:, 20:22] = 100
    return OccupancyGrid(data, resolution=0.25)


def simulate_scan(grid, pose, rng, noise):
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


def make_filter(trial: Trial, grid: OccupancyGrid):
    if trial.method == "augmented":
        pf = AugmentedParticleFilter(grid, n_particles=trial.particles, seed=trial.seed)
    elif trial.method in ("none", "fixed"):
        pf = ParticleFilter(grid, n_particles=trial.particles,
                            random_injection=trial.method == "fixed", seed=trial.seed)
    else:
        raise ValueError(f"unknown method {trial.method!r}")
    pf.max_range = MAX_RANGE
    init = np.asarray(START) + np.random.default_rng(trial.seed + 1000).normal(
        0.0, [0.05, 0.05, 0.03], (trial.particles, 3))
    init[:, 2] = (init[:, 2] + np.pi) % (2 * np.pi) - np.pi
    pf.particles[:] = init
    pf.weights[:] = 1.0 / trial.particles
    return pf


def run_trial(trial: Trial) -> dict:
    """One run: localised at START, kidnapped after KIDNAP_STEP observations."""
    if trial.steps < KIDNAP_STEP + CONFIRM:
        raise ValueError(f"steps must be at least {KIDNAP_STEP + CONFIRM}")
    grid = demo_grid()
    pf = make_filter(trial, grid)
    rng = np.random.default_rng(trial.seed + 2000)
    fixed_count = math.ceil(trial.particles * pf.injection_fraction)
    errors, accurate, injected = [], [], []
    for step in range(trial.steps):
        truth = np.asarray(START if step < KIDNAP_STEP else POSES[trial.pose])
        before = getattr(pf, "injected_total", 0)
        pf.predict((0.0, 0.0, 0.0))  # the teleport is never reported as odometry
        pf.update(simulate_scan(grid, truth, rng, trial.noise), ANGLES)
        x, y, theta = pf.estimate()
        error = math.hypot(x - truth[0], y - truth[1])
        heading = abs((theta - truth[2] + math.pi) % (2 * math.pi) - math.pi)
        errors.append(error)
        accurate.append(error <= POSITION_TOL_M and math.degrees(heading) <= HEADING_TOL_DEG)
        if trial.method == "augmented":
            injected.append(pf.injected_total - before)
        else:
            injected.append(fixed_count if trial.method == "fixed" else 0)
    end = next((e for e in range(KIDNAP_STEP + CONFIRM - 1, trial.steps)
                if all(accurate[e - CONFIRM + 1:e + 1])), None)
    return {
        **asdict(trial),
        "recovered": end is not None,
        "observations_to_recover": "" if end is None else end - KIDNAP_STEP + 1,
        "error_before_kidnap_m": round(float(np.mean(errors[KIDNAP_STEP - 5:KIDNAP_STEP])), 4),
        "final_error_m": round(errors[-1], 4),
        "injected_before_kidnap": int(sum(injected[:KIDNAP_STEP])),
        "injected_after_kidnap": int(sum(injected[KIDNAP_STEP:])),
        "injecting_steps_after_recovery": ""
        if end is None else sum(1 for n in injected[end + 1:] if n > 0),
    }


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def bootstrap_median(values, resamples: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval for the median."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, (resamples, len(values))), axis=1)
    return (float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5)))


def cluster_bootstrap_median(groups, resamples: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval for the median of every value in groups (one group per
    independent unit: a seed here, a building in kidnap_return.py), resampling whole groups, so the
    values of a unit are drawn together."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    if not groups:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(groups), size=(resamples, len(groups)))
    medians = [np.median(np.concatenate([groups[i] for i in pick])) for pick in picks]
    return (float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5)))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarise(rows: list[dict]) -> list[dict]:
    """Per method and scenario, and pooled over the scenarios ("all"), with the seed as the unit.

    The rate keeps its share of runs, but its Wilson interval takes the number
    of seeds as n, and the median's bootstrap resamples whole seeds. In a
    scenario, with one run per seed, both are the usual ones.
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        for key in ((row["method"], row["pose"], row["noise"]), (row["method"], "all", "all")):
            groups.setdefault(key, []).append(row)
    out = []
    for (method, pose, noise), group in groups.items():
        recovered = [r for r in group if r["recovered"]]
        times = [r["observations_to_recover"] for r in recovered]
        seeds = len({r["seed"] for r in group})
        low, high = wilson(len(recovered) * seeds / len(group), seeds)
        by_seed: dict = {}
        for r in recovered:
            by_seed.setdefault(r["seed"], []).append(r["observations_to_recover"])
        mlow, mhigh = cluster_bootstrap_median([by_seed[s] for s in sorted(by_seed)])
        out.append({
            "method": method, "pose": pose, "noise": noise, "runs": len(group),
            "recovered": len(recovered),
            "recovery_rate": round(len(recovered) / len(group), 3),
            "rate_ci_low": round(low, 3), "rate_ci_high": round(high, 3),
            "median_observations": float(np.median(times)) if times else "",
            "median_ci_low": "" if not times else mlow,
            "median_ci_high": "" if not times else mhigh,
            "mean_injected_before_kidnap": round(
                float(np.mean([r["injected_before_kidnap"] for r in group])), 1),
            "mean_injected_after_kidnap": round(
                float(np.mean([r["injected_after_kidnap"] for r in group])), 1),
        })
    order = {m: i for i, m in enumerate(METHODS)}
    return sorted(out, key=lambda s: (s["pose"] != "all", order[s["method"]],
                                      str(s["pose"]), str(s["noise"])))


def paired_test(rows: list[dict], a: str = "augmented", b: str = "fixed") -> dict:
    """Recovery of a vs b on identical runs, with the seed as the unit.

    Each seed gives its mean difference (a recovered minus b recovered) over its
    paired runs; an exact sign test then compares the seeds favouring each (with
    one run per seed, the exact McNemar test).
    """
    by_run = {}
    for row in rows:
        by_run.setdefault((row["pose"], row["noise"], row["seed"]), {})[row["method"]] = row
    per_seed: dict = {}
    for (_, _, seed), r in by_run.items():
        if a in r and b in r:
            per_seed.setdefault(seed, []).append(int(bool(r[a]["recovered"])) - int(bool(r[b]["recovered"])))
    means = [float(np.mean(d)) for d in per_seed.values()]
    better_a, better_b = sum(m > 0 for m in means), sum(m < 0 for m in means)
    return {"pairs": sum(len(d) for d in per_seed.values()), "seeds": len(per_seed),
            f"{a}_better": better_a, f"{b}_better": better_b, "p_value": mcnemar_exact(better_a, better_b)}


def write_markdown(path: Path, summary: list[dict], test: dict, config: dict) -> None:
    lines = ["# Kidnapped-robot recovery", "",
             f"{config['particles']} particles, {len(config['seeds'])} seeds per scenario, "
             f"{config['steps']} observations, kidnap after observation {KIDNAP_STEP}. "
             f"Git commit {config['git_commit']}.", "",
             "The scenarios of a seed share its filter, starting particles and noise draws until the kidnap, "
             "so the seed is the unit: a rate's 95 % interval is Wilson's with the number of seeds as n, and a "
             "median's is a bootstrap that resamples whole seeds (in one scenario, the usual ones).", "",
             "| Method | Pose | Noise (m) | Recovered | Rate [95 % CI] "
             "| Median obs. [95 % CI] | Injected before / after kidnap |",
             "|---|---|---|---|---|---|---|"]
    for s in summary:
        median = "-" if s["median_observations"] == "" else (
            f"{s['median_observations']:.1f} [{s['median_ci_low']:.1f}, {s['median_ci_high']:.1f}]")
        lines.append(
            f"| {s['method']} | {s['pose']} | {s['noise']} | {s['recovered']}/{s['runs']} "
            f"| {s['recovery_rate']:.2f} [{s['rate_ci_low']:.2f}, {s['rate_ci_high']:.2f}] "
            f"| {median} | {s['mean_injected_before_kidnap']:.0f} / "
            f"{s['mean_injected_after_kidnap']:.0f} |")
    lines += ["", f"Paired exact sign test over seeds, augmented vs fixed on the same {test['pairs']} "
              f"runs ({test['seeds']} seeds; each seed counts once, with its mean difference over its "
              f"runs): seeds favouring augmented {test['augmented_better']}, favouring fixed "
              f"{test['fixed_better']}, p = {test['p_value']:.3g}.", ""]
    path.write_text("\n".join(lines))


def plot(path: Path, rows: list[dict], steps: int) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    k = np.arange(1, steps - KIDNAP_STEP + 1)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        times = np.array([r["observations_to_recover"] for r in group if r["recovered"]])
        ax.step(k, [(times <= i).sum() / len(group) for i in k], where="post", label=method)
    ax.set_xlabel("Observations after the kidnap")
    ax.set_ylabel("Fraction recovered")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.kidnapping",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--particles", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--plots", action="store_true", help="also save recovery.png")
    args = parser.parse_args(argv)

    trials = [Trial(m, p, n, s, args.particles, args.steps)
              for m in METHODS for p in POSES for n in NOISES for s in args.seeds]
    if args.workers > 1:
        # spawn, not fork: forking a process that already runs threads (numpy's, torch's) can deadlock
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(run_trial, trials, chunksize=4))
    else:
        rows = [run_trial(t) for t in trials]

    config = {"seeds": args.seeds, "particles": args.particles, "steps": args.steps,
              "kidnap_step": KIDNAP_STEP, "poses": POSES, "noises": NOISES, "start": START,
              "methods": METHODS, "git_commit": git_commit()}
    summary = summarise(rows)
    test = paired_test(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("trials.csv", rows), ("summary.csv", summary)):
        with open(args.out / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (args.out / "config.json").write_text(json.dumps({**config, "paired_test": test}, indent=2))
    write_markdown(args.out / "summary.md", summary, test, config)
    if args.plots and not plot(args.out / "recovery.png", rows, args.steps):
        print("matplotlib is not installed, so recovery.png was not made")

    for s in summary:
        if s["pose"] == "all":
            print(f"{s['method']:>9}: recovered {s['recovered']}/{s['runs']} "
                  f"({s['rate_ci_low']:.2f}-{s['rate_ci_high']:.2f}), "
                  f"median {s['median_observations'] or '-'} observations, "
                  f"{s['mean_injected_after_kidnap']:.0f} particles injected after the kidnap")
    print(f"augmented vs fixed, paired sign test over seeds p = {test['p_value']:.3g}; results in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
