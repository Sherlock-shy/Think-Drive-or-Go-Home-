# Kidnapped on the way home: results

These are the results of the kidnapped-robot test in `experiments/kidnap_return.py`. The robot drives home, steering by its particle filter. Halfway home, it is moved to a random place on its map without being told. The script's docstring describes the method in full.

| File | What it holds |
|---|---|
| `summary.md` | every table: outcomes; recovery; extra energy and time; particle spread at the dock; runs without a kidnap (position error, runs that lost track, particles injected); paired tests |
| `summary.csv` | the same figures, per method and condition |
| `config.json` | the run's settings, versions, platform and git commit, and the paired tests |
| `outcomes.png`, `relocalised.png`, `error.png`, `extra_energy.png` | the figures |

`trials.csv` has one row per building, repeat, method and condition (about 1 MB). It is the raw data behind every count, interval and test in this folder, so they can be checked without the long run; the command below makes it again.

## Arms

Every arm runs on the same kidnaps, starting particles and noise, so the runs are paired.

- **none:** the team's `ParticleFilter` with no random particles (plain MCL).
- **fixed:** the team's `ParticleFilter`, replacing 5 % of the particles with random ones after every update.
- **augmented:** `AugmentedParticleFilter` (`core/augmented_mcl.py`), which is Augmented MCL after Thrun, Burgard and Fox, *Probabilistic Robotics*, Table 8.3. This is the filter's default. It differs from the table in four ways, which the module docstring explains:
  - the average likelihood uses each particle's per-beam geometric mean, not the raw product over the beams;
  - an injection share under 5 % counts as 0, so nothing is injected while the robot is localised (`summary.md`: 28 particles a run before the kidnap, against 2202 for fixed), and the share is capped at 50 %;
  - both averages start at the first scan's value instead of 0;
  - a fixed number of particles, ceil(share x N), is replaced after resampling, instead of a random number.
- **augmented_excl:** our variant of Augmented MCL (`exclude_injected=True`). The particles injected after a scan are left out of the next scan's average likelihood. Compared with Table 8.3:
  - injection stops sooner once the robot has recovered;
  - about half as many particles are injected;
  - the filter relocalised slightly less often (266 against 289 of 500 kidnaps; sign test p = 0.033, but 0.099 after Holm's adjustment, so not significant).

  Compare the two rows in `summary.md`, and the paired test `augmented_excl vs augmented`.
- **reset:** the augmented filter, told of the kidnap the moment it happens. It calls `reset_global()`, which also restarts the injection averages, as Nav2 AMCL does. This is one informed global reset. It is a reference rather than a recovery method, because a real robot is not told it was moved.

## How it was made

From the repo root, at the commit in `config.json`:

```
python -m experiments.kidnap_return --plots
```

- **Run:**
  - 100 buildings (sim2d test maps from 10000 on), 5 repeats each;
  - every arm both kidnapped and not kidnapped (reset kidnapped only);
  - 2000 particles.
- **Versions:** Python 3.12.14, numpy 2.5.4 and gymnasium 1.4.0 (`config.json`), with matplotlib 3.10.9 for the figures.
- **Platform:**
  - macOS 15.2 on Apple silicon (arm64);
  - one worker process per CPU core (the default);
  - one run of about 15 minutes.
- **Processes:**
  - The command runs its workers as spawned processes, not forked ones, on every platform.
  - The results do not depend on the number of workers or on how the processes are started, because every building run has its own seeds.
- **Checked on another platform:** the same code on Linux (aarch64), with Python 3.12.16 and numpy 1.26.4, gave:
  - the same counts, rates, confidence intervals and p-values;
  - 33 of the 264 numbers in `summary.csv` slightly different. These are means and medians of energy and error, and they differ by at most 2e-14 relative, from floating-point rounding.

## Reading the numbers

- **Units:** the repeats of a building are not independent, so the statistics use buildings as the units.
  - Rate intervals are Wilson's, with the number of buildings as n.
  - Median intervals resample whole buildings.
  - Paired tests take each building's mean difference over its repeats, then apply an exact sign test over buildings.
- **Holm's adjustment** covers every paired test that has paired runs. A comparison that has none is listed with "-" and is left out of the family. An example is the extra energy compared with plain MCL, which never docks after a kidnap.
- **What fixed stands for:** the fixed arm is the team's filter at its one setting, 5 %. Other fixed shares were not run, and after a kidnap the augmented arm injects about 3.7 times as many particles as the fixed arm (29707 against 8088 a run). So the result is that Augmented MCL beats fixed 5 % injection, not every fixed share.
- **Order of the runs:** the first run on these 100 buildings (commit `fa209cd`) had the variant, now `augmented_excl`, as its augmented arm. Table 8.3 then became the default and both arms were run. `augmented_excl` against fixed is not one of the paired tests: the variant docked in 256 of 500 runs against 208, and was better in 45 buildings and worse in 31 (sign test p = 0.135 before any adjustment, from that first run's `config.json`).
- **The reset arm is not an upper bound.** It docks less often than either augmented arm (96 of 500), because one global reset spreads the particles over the whole map and then injects almost nothing.
- **Kidnapped runs:** a kidnapped run that ended before the kidnap came is counted separately. Every other kidnapped figure is over the runs the kidnap actually happened to.
- **Lost track without a kidnap:** a run that was never kidnapped but whose position error went above 1 m at some scan, whatever its outcome. Random particles can make a filter that is still localised lose track. When a stretch of scans fits the map worse than usual, Augmented MCL starts injecting, and a random particle can then outscore the true pose.
- **Particles injected per run without a kidnap:** this is a mean.
  - fixed injects in every run.
  - In the augmented arms, most runs inject nothing, and the few runs that lost track account for almost all of the mean.
