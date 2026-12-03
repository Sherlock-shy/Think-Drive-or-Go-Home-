# Kidnapped on the way home

100 sim2d buildings, 5 repeats each (test split from map 10000, medium battery; 125 episodes run to find them; returns left out because the robot could not have got home even knowing its pose: 2). Every repeat of a building has its own kidnap, starting particles and noise. 2000 particles, 72 beams, 3.5 m range, LDS-01 range noise, filter cells 0.25 m. Kidnapped after 50% of the planned path, to a free cell at least 3.0 m from its halfway cell. Git commit cb09c6e; Python 3.12.14, numpy 2.5.4, macOS-15.2-arm64-arm-64bit.

reset: told of the kidnap the moment it happens, the augmented filter calls reset_global(), which spreads its particles over the whole map and restarts its injection averages at that belief's poor fit, so it injects almost nothing afterwards (see the particles injected after the kidnap). It is one informed global reset, a reference rather than a recovery method: a real robot is not told it was moved.

augmented is Augmented MCL as in Probabilistic Robotics, Table 8.3. augmented_excl is our variant: the particles injected after a scan are left out of the next scan's average likelihood (exclude_injected=True), which shortens the injection after a recovery.

Intervals are 95 %. The repeats of a building are not independent, so the buildings are the units: a rate's interval is Wilson's with the number of buildings as n, and a median's is a bootstrap that resamples whole buildings.

## Outcomes

A kidnapped run that ended before the kidnap came is counted apart, with how it ended; it is the same as its control run up to there (augmented's for reset), so a control row counts it too. Every other kidnapped figure is over the runs the kidnap happened to. Survivable: a robot that knows its pose gets home through the same kidnap on the battery left. Bumps: steps stopped by a wall.

| Method | Condition | Runs | Ended before the kidnap | Docked [95 % CI] | Docked, survivable kidnaps [95 % CI] | False dock | Battery dead | Filter failed | Timeout | Median bumps |
|---|---|---|---|---|---|---|---|---|---|---|
| none | kidnapped | 500 | 0 | 0/500 0.00 [0.00, 0.04] | 0/498 0.00 [0.00, 0.04] | 237 | 228 | 0 | 35 | 184 |
| none | control | 500 | - | 500/500 1.00 [0.96, 1.00] | - | 0 | 0 | 0 | 0 | 0 |
| fixed | kidnapped | 500 | 0 | 208/500 0.42 [0.32, 0.51] | 208/498 0.42 [0.33, 0.52] | 227 | 61 | 0 | 4 | 0 |
| fixed | control | 500 | - | 492/500 0.98 [0.94, 1.00] | - | 7 | 1 | 0 | 0 | 0 |
| augmented | kidnapped | 500 | 0 | 273/500 0.55 [0.45, 0.64] | 273/498 0.55 [0.45, 0.64] | 164 | 61 | 0 | 2 | 0 |
| augmented | control | 500 | - | 497/500 0.99 [0.95, 1.00] | - | 2 | 1 | 0 | 0 | 0 |
| augmented_excl | kidnapped | 500 | 0 | 256/500 0.51 [0.42, 0.61] | 256/498 0.51 [0.42, 0.61] | 180 | 63 | 0 | 1 | 0 |
| augmented_excl | control | 500 | - | 499/500 1.00 [0.96, 1.00] | - | 0 | 1 | 0 | 0 | 0 |
| reset (told of the kidnap) | kidnapped | 500 | 0 | 96/500 0.19 [0.13, 0.28] | 96/498 0.19 [0.13, 0.28] | 172 | 198 | 0 | 34 | 12 |

## After the kidnap

Relocalised: of the runs the kidnap happened to. Median scans: of the relocalised runs. Extra energy and time: what the robot used after the kidnap minus what a robot that knows its pose needs from the same place, docked runs only, so each method's median is over different runs (the paired tests compare the same ones). Shield margin: 0.15 Wh.

| Method | Relocalised [95 % CI] | Median scans to relocalise [95 % CI] | Median extra energy, Wh [95 % CI] | Median extra time, s | Extra energy > shield margin | Particles injected before / after the kidnap (mean) |
|---|---|---|---|---|---|---|
| none | 0/500 0.00 [0.00, 0.04] | - | - | - | - | 0 / 0 |
| fixed | 209/500 0.42 [0.33, 0.52] | 25.0 [21.0, 31.5] | 0.042 [0.022, 0.060] | 26 | 50/208 | 2202 / 8088 |
| augmented | 289/500 0.58 [0.48, 0.67] | 24.0 [21.0, 30.5] | 0.044 [0.032, 0.058] | 28 | 54/273 | 28 / 29707 |
| augmented_excl | 266/500 0.53 [0.43, 0.63] | 20.0 [17.0, 26.0] | 0.031 [0.025, 0.044] | 21 | 41/256 | 17 / 14975 |
| reset (told of the kidnap) | 94/500 0.19 [0.12, 0.28] | 8.0 [7.0, 9.0] | 0.007 [0.006, 0.009] | 5 | 2/96 | 28 / 10 |

## Stopping at the dock

Particle spread (position standard deviation, m) when the robot stopped where it believed the dock was. A robot could refuse to dock above 0.2 m (an assumption); the counts are the stops it would have refused.

| Method | Condition | Median spread, docked | Docks above | Median spread, false docks | False docks above |
|---|---|---|---|---|---|
| none | kidnapped | - | - | 0.051 | 0/237 |
| none | control | 0.046 | 0/500 | - | - |
| fixed | kidnapped | 0.046 | 2/208 | 0.059 | 23/227 |
| fixed | control | 0.045 | 0/492 | 0.071 | 2/7 |
| augmented | kidnapped | 0.046 | 0/273 | 0.072 | 33/164 |
| augmented | control | 0.046 | 0/497 | 0.052 | 0/2 |
| augmented_excl | kidnapped | 0.045 | 2/256 | 0.064 | 29/180 |
| augmented_excl | control | 0.046 | 0/499 | - | - |
| reset (told of the kidnap) | kidnapped | 0.045 | 1/96 | 0.057 | 10/172 |

## Without a kidnap

Position error: each run's mean, then the median over runs. Lost track: runs whose position error went above 1.0 m at some scan, though the robot was never moved (95 % interval: Wilson's with the buildings as n).

| Method | Median position error, m | Lost track [95 % CI] | Particles injected per run (mean) |
|---|---|---|---|
| none | 0.066 | 0/500 0.00 [0.00, 0.04] | 0 |
| fixed | 0.067 | 20/500 0.04 [0.02, 0.10] | 4450 |
| augmented | 0.067 | 11/500 0.02 [0.01, 0.07] | 2267 |
| augmented_excl | 0.066 | 10/500 0.02 [0.01, 0.07] | 1262 |

## Paired tests (kidnapped runs, same repeats of the same buildings)

First minus second, on the repeats where the kidnap happened to both runs. Each building counts once, with its mean difference over its repeats. Docked and relocalised: the difference in rates. Extra energy: runs where both docked, the median over buildings of the difference in Wh (negative: the first used less). Exact sign test over the buildings that favour one method; 95 % bootstrap intervals over buildings; Holm's adjustment over the 13 tests with paired runs (a comparison without any, shown with -, is not a test).

| Comparison | Buildings | Run pairs | Buildings favouring the first | Buildings favouring the second | Effect [95 % CI] | Exact p | Holm p |
|---|---|---|---|---|---|---|---|
| augmented vs fixed, docked | 100 | 500 | 54 | 17 | 0.13 [0.08, 0.18] | 1.25e-05 | 6.26e-05 |
| augmented vs fixed, relocalised | 100 | 500 | 59 | 13 | 0.16 [0.11, 0.21] | 3.81e-08 | 2.67e-07 |
| augmented vs fixed, extra_wh | 76 | 145 | 34 | 42 | 0.003 [-0.017, 0.011] | 0.422 | 0.506 |
| augmented_excl vs augmented, docked | 100 | 500 | 26 | 36 | -0.03 [-0.08, 0.01] | 0.253 | 0.506 |
| augmented_excl vs augmented, relocalised | 100 | 500 | 20 | 37 | -0.05 [-0.09, -0.01] | 0.0331 | 0.0994 |
| augmented_excl vs augmented, extra_wh | 89 | 195 | 56 | 33 | -0.004 [-0.015, -0.001] | 0.0192 | 0.0767 |
| fixed vs none, docked | 100 | 500 | 90 | 0 | 0.42 [0.37, 0.46] | 1.62e-27 | 1.62e-26 |
| fixed vs none, relocalised | 100 | 500 | 91 | 0 | 0.42 [0.37, 0.46] | 8.08e-28 | 8.89e-27 |
| fixed vs none, extra_wh | 0 | 0 | 0 | 0 | - | - | - |
| augmented vs none, docked | 100 | 500 | 95 | 0 | 0.55 [0.50, 0.59] | 5.05e-29 | 6.06e-28 |
| augmented vs none, relocalised | 100 | 500 | 96 | 0 | 0.58 [0.53, 0.62] | 2.52e-29 | 3.28e-28 |
| augmented vs none, extra_wh | 0 | 0 | 0 | 0 | - | - | - |
| reset (told of the kidnap) vs augmented, docked | 100 | 500 | 6 | 81 | -0.35 [-0.41, -0.30] | 7.03e-18 | 5.63e-17 |
| reset (told of the kidnap) vs augmented, relocalised | 100 | 500 | 3 | 82 | -0.39 [-0.44, -0.34] | 5.3e-21 | 4.77e-20 |
| reset (told of the kidnap) vs augmented, extra_wh | 49 | 69 | 43 | 6 | -0.024 [-0.044, -0.015] | 5.73e-08 | 3.44e-07 |
