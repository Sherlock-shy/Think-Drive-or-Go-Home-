# Kidnapped on the way home: results

The kidnapped-robot test of `experiments/kidnap_return.py`. The robot drives home steering by its particle filter, and halfway home it is moved to a random place on its map without being told. The script's docstring describes the method in full.

| File | What it holds |
|---|---|
| `summary.md` | every table: outcomes, recovery, extra energy and time, particle spread at the dock, runs without a kidnap, paired tests |
| `summary.csv` | the same figures per method and condition |
| `config.json` | the settings, versions, platform and git commit of the run, and the paired tests |
| `outcomes.png`, `relocalised.png`, `error.png`, `extra_energy.png` | the figures |

`trials.csv` (one row per building, repeat, method and condition, about 0.8 MB) stays out of git, like the per-episode files of the other results. The command below makes it again.

## How it was made

From the repo root, at the commit in `config.json`:

```
python -m experiments.kidnap_return --plots
```

- **Run:** 100 buildings (sim2d test maps from 10000 on), 5 repeats each, every method kidnapped and not, 2000 particles.
- **Versions:** Python 3.12, numpy 1.26.4 and gymnasium 1.4.0, with matplotlib 3.10.9 for the figures (as `experiments/results/README.md`).
- **Platform:** Linux on aarch64 (`config.json`), 4 processes, about 20 minutes. The machine stops any process after a few minutes, so the 500 building runs were made in parts and these files then written by the command's own `main()`. Every building run has its own seeds, so the parts change nothing: a 3-building run made both ways gave byte-identical files.
- **Other platforms:** the sim's floating-point maths can differ a little between platforms, so a run on another PC can differ slightly from these files.

## Reading the numbers

- **Units:** the repeats of a building are not independent, so the statistics use buildings as the units. Rate intervals are Wilson's with the number of buildings as n. Median intervals resample whole buildings. Paired tests take each building's mean difference over its repeats, then an exact sign test over buildings and Holm's adjustment.
- **Kidnapped runs:** a kidnapped run that ended before the kidnap came is counted apart (none did here). Every other kidnapped figure is over the runs the kidnap happened to.
- **reset:** the filter is told of the kidnap the moment it happens and calls `reset_global()`, which also restarts the injection averages, as Nav2 AMCL does. It is one informed global reset, a reference rather than a recovery method: a real robot is not told it was moved.
