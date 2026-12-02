# Kidnapped on the way home

100 sim2d buildings, 5 repeats each (test split from map 10000, medium battery; 125 episodes run to find them; returns left out because the robot could not have got home even knowing its pose: 2). Every repeat of a building has its own kidnap, starting particles and noise. 2000 particles, 72 beams, 3.5 m range, LDS-01 range noise, filter cells 0.25 m. Kidnapped after 50% of the planned path, to a free cell at least 3.0 m from its halfway cell. Git commit 92b84ec; Python 3.12.16, numpy 1.26.4, Linux-6.8.0-149-generic-aarch64-with-glibc2.35.

reset: told of the kidnap the moment it happens, the augmented filter calls reset_global(), which spreads its particles over the whole map and restarts its injection averages at that belief's poor fit, so it injects almost nothing afterwards (see the particles injected after the kidnap). It is one informed global reset, a reference rather than a recovery method: a real robot is not told it was moved.

Intervals are 95 %. The repeats of a building are not independent, so the buildings are the units: a rate's interval is Wilson's with the number of buildings as n, and a median's is a bootstrap that resamples whole buildings.

## Outcomes

A kidnapped run that ended before the kidnap came is counted apart, with how it ended; it is the same as its control run up to there (augmented's for reset), so a control row counts it too. Every other kidnapped figure is over the runs the kidnap happened to. Survivable: a robot that knows its pose gets home through the same kidnap on the battery left. Bumps: steps stopped by a wall.

| Method | Condition | Runs | Ended before the kidnap | Docked [95 % CI] | Docked, survivable kidnaps [95 % CI] | False dock | Battery dead | Filter failed | Timeout | Median bumps |
|---|---|---|---|---|---|---|---|---|---|---|
| none | kidnapped | 500 | 0 | 0/500 0.00 [0.00, 0.04] | 0/498 0.00 [0.00, 0.04] | 237 | 228 | 0 | 35 | 184 |
| none | control | 500 | - | 500/500 1.00 [0.96, 1.00] | - | 0 | 0 | 0 | 0 | 0 |
| fixed | kidnapped | 500 | 0 | 208/500 0.42 [0.32, 0.51] | 208/498 0.42 [0.33, 0.52] | 227 | 61 | 0 | 4 | 0 |
| fixed | control | 500 | - | 492/500 0.98 [0.94, 1.00] | - | 7 | 1 | 0 | 0 | 0 |
| augmented | kidnapped | 500 | 0 | 256/500 0.51 [0.42, 0.61] | 256/498 0.51 [0.42, 0.61] | 180 | 63 | 0 | 1 | 0 |
| augmented | control | 500 | - | 499/500 1.00 [0.96, 1.00] | - | 0 | 1 | 0 | 0 | 0 |
| reset (told of the kidnap) | kidnapped | 500 | 0 | 95/500 0.19 [0.13, 0.28] | 95/498 0.19 [0.13, 0.28] | 173 | 199 | 0 | 33 | 10 |

## After the kidnap

Relocalised: of the runs the kidnap happened to. Median scans: of the relocalised runs. Extra energy and time: what the robot used after the kidnap minus what a robot that knows its pose needs from the same place, docked runs only, so each method's median is over different runs (the paired tests compare the same ones). Shield margin: 0.15 Wh.

| Method | Relocalised [95 % CI] | Median scans to relocalise [95 % CI] | Median extra energy, Wh [95 % CI] | Median extra time, s | Extra energy > shield margin | Particles injected before / after the kidnap (mean) |
|---|---|---|---|---|---|---|
| none | 0/500 0.00 [0.00, 0.04] | - | - | - | - | 0 / 0 |
| fixed | 209/500 0.42 [0.33, 0.52] | 25.0 [21.0, 31.5] | 0.042 [0.022, 0.060] | 26 | 50/208 | 2202 / 8088 |
| augmented | 266/500 0.53 [0.43, 0.63] | 20.0 [17.0, 26.0] | 0.031 [0.025, 0.044] | 21 | 41/256 | 17 / 14975 |
| reset (told of the kidnap) | 93/500 0.19 [0.12, 0.27] | 8.0 [7.0, 9.0] | 0.007 [0.005, 0.008] | 5 | 0/95 | 17 / 9 |

## Stopping at the dock

Particle spread (position standard deviation, m) when the robot stopped where it believed the dock was. A robot could refuse to dock above 0.2 m (an assumption); the counts are the stops it would have refused.

| Method | Condition | Median spread, docked | Docks above | Median spread, false docks | False docks above |
|---|---|---|---|---|---|
| none | kidnapped | - | - | 0.051 | 0/237 |
| none | control | 0.046 | 0/500 | - | - |
| fixed | kidnapped | 0.046 | 2/208 | 0.059 | 23/227 |
| fixed | control | 0.045 | 0/492 | 0.071 | 2/7 |
| augmented | kidnapped | 0.045 | 2/256 | 0.064 | 29/180 |
| augmented | control | 0.046 | 0/499 | - | - |
| reset (told of the kidnap) | kidnapped | 0.045 | 1/95 | 0.057 | 10/173 |

## Without a kidnap

Position error: each run's mean, then the median over runs.

| Method | Median position error, m | Particles injected per run (mean) |
|---|---|---|
| none | 0.066 | 0 |
| fixed | 0.067 | 4450 |
| augmented | 0.066 | 1262 |

## Paired tests (kidnapped runs, same repeats of the same buildings)

First minus second, on the repeats where the kidnap happened to both runs. Each building counts once, with its mean difference over its repeats. Docked and relocalised: the difference in rates. Extra energy: runs where both docked, the median over buildings of the difference in Wh (negative: the first used less). Exact sign test over the buildings that favour one method; 95 % bootstrap intervals over buildings; Holm's adjustment over the 12 tests.

| Comparison | Buildings | Run pairs | Buildings favouring the first | Buildings favouring the second | Effect [95 % CI] | Exact p | Holm p |
|---|---|---|---|---|---|---|---|
| augmented vs fixed, docked | 100 | 500 | 45 | 31 | 0.10 [0.04, 0.15] | 0.135 | 0.542 |
| augmented vs fixed, relocalised | 100 | 500 | 49 | 21 | 0.11 [0.06, 0.17] | 0.00109 | 0.00547 |
| augmented vs fixed, extra_wh | 73 | 124 | 33 | 40 | 0.001 [-0.020, 0.013] | 0.483 | 1 |
| fixed vs none, docked | 100 | 500 | 90 | 0 | 0.42 [0.37, 0.46] | 1.62e-27 | 1.45e-26 |
| fixed vs none, relocalised | 100 | 500 | 91 | 0 | 0.42 [0.37, 0.46] | 8.08e-28 | 8.08e-27 |
| fixed vs none, extra_wh | 0 | 0 | 0 | 0 | - | 1 | 1 |
| augmented vs none, docked | 100 | 500 | 94 | 0 | 0.51 [0.46, 0.56] | 1.01e-28 | 1.11e-27 |
| augmented vs none, relocalised | 100 | 500 | 95 | 0 | 0.53 [0.48, 0.58] | 5.05e-29 | 6.06e-28 |
| augmented vs none, extra_wh | 0 | 0 | 0 | 0 | - | 1 | 1 |
| reset (told of the kidnap) vs augmented, docked | 100 | 500 | 6 | 77 | -0.32 [-0.38, -0.27] | 8.45e-17 | 5.91e-16 |
| reset (told of the kidnap) vs augmented, relocalised | 100 | 500 | 5 | 82 | -0.35 [-0.40, -0.29] | 5.08e-19 | 4.06e-18 |
| reset (told of the kidnap) vs augmented, extra_wh | 51 | 66 | 46 | 5 | -0.029 [-0.071, -0.012] | 2.33e-09 | 1.4e-08 |
