# Gazebo runs in 10 new buildings: 180 runs

## Small battery (1.1 Wh): 120 of 120 runs

| Robot | Success in Gazebo | 95% interval | 2D, same buildings | Endings in Gazebo |
|---|---|---|---|---|
| Rule (never asks) | 7 of 40 (18%) | 0 to 35% | 7 of 10 | 26 shield, 7 success, 5 home_no_object, 1 timeout, 1 lost |
| DQN + stand-in LLM | 6 of 40 (15%) | 0 to 32% | 7 of 10 | 28 home_no_object, 6 success, 5 shield, 1 timeout |
| DQN + live LLM | 3 of 40 (8%) | 0 to 15% | 7 of 10 | 27 home_no_object, 9 shield, 3 success, 1 battery_dead |
| (2D only) simple rule: ask at clear clues | | | 7 of 10 | |

| Building | Target | Rule (never asks) | DQN + stand-in LLM | DQN + live LLM | 2D: a | 2D: b | 2D: c | 2D: simple rule |
|---|---|---|---|---|---|---|---|---|
| 1000 | cushion | 2 of 4 | 1 of 4 | 1 of 4 | yes | yes | yes | yes |
| 1001 | cushion | 0 of 4 | 0 of 4 | 0 of 4 | no | no | no | no |
| 1002 | detergent | 3 of 4 | 0 of 4 | 0 of 4 | no | no | no | no |
| 1003 | laundry basket | 0 of 4 | 0 of 4 | 0 of 4 | yes | yes | yes | yes |
| 1004 | kettle | 0 of 4 | 0 of 4 | 0 of 4 | yes | yes | yes | yes |
| 1005 | towel | 0 of 4 | 3 of 4 | 0 of 4 | yes | yes | yes | yes |
| 1006 | detergent | 0 of 4 | 0 of 4 | 0 of 4 | no | yes | no | yes |
| 1007 | pillow | 0 of 4 | 0 of 4 | 0 of 4 | yes | no | yes | no |
| 1008 | mug | 0 of 4 | 2 of 4 | 1 of 4 | yes | yes | yes | yes |
| 1009 | alarm clock | 2 of 4 | 0 of 4 | 1 of 4 | yes | yes | yes | yes |

| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |
|---|---|---|---|---|---|---|
| Rule (never asks) | 441 s | 333 s | 13% | 64 | 0.0 | 27 of 40 |
| DQN + stand-in LLM | 432 s | 202 s | 14% | 61 | 0.0 | 5 of 40 |
| DQN + live LLM | 429 s | 264 s | 13% | 50 | 15.0 | 9 of 40 |

Live LLM: 560 questions, 559 answers, 0.38 s on average, 0.54 s at most, 0 failed.

Biggest position error at a check: 2.07 m. Times that A* found no path: 159.

## Medium battery (1.55 Wh): 30 of 30 runs

| Robot | Success in Gazebo | 95% interval | 2D, same buildings | Endings in Gazebo |
|---|---|---|---|---|
| Rule (never asks) | 3 of 10 (30%) | 11 to 60% | 10 of 10 | 6 home_no_object, 3 success, 1 timeout |
| DQN + stand-in LLM | 5 of 10 (50%) | 24 to 76% | 9 of 10 | 5 success, 5 home_no_object |
| DQN + live LLM | 2 of 10 (20%) | 6 to 51% | 9 of 10 | 5 home_no_object, 3 timeout, 2 success |
| (2D only) simple rule: ask at clear clues | | | 10 of 10 | |

| Building | Target | Rule (never asks) | DQN + stand-in LLM | DQN + live LLM | 2D: a | 2D: b | 2D: c | 2D: simple rule |
|---|---|---|---|---|---|---|---|---|
| 1000 | cushion | 1 of 1 | 1 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1001 | cushion | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1002 | detergent | 0 of 1 | 1 of 1 | 1 of 1 | yes | yes | no | yes |
| 1003 | laundry basket | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1004 | kettle | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1005 | towel | 1 of 1 | 1 of 1 | 1 of 1 | yes | yes | yes | yes |
| 1006 | detergent | 0 of 1 | 1 of 1 | 0 of 1 | yes | no | yes | yes |
| 1007 | pillow | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1008 | mug | 1 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1009 | alarm clock | 0 of 1 | 1 of 1 | 0 of 1 | yes | yes | yes | yes |

| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |
|---|---|---|---|---|---|---|
| Rule (never asks) | 631 s | 319 s | 13% | 94 | 0.0 | 0 of 10 |
| DQN + stand-in LLM | 454 s | 287 s | 27% | 58 | 3.5 | 0 of 10 |
| DQN + live LLM | 528 s | 523 s | 20% | 60 | 24.5 | 0 of 10 |

Live LLM: 229 questions, 229 answers, 0.39 s on average, 0.52 s at most, 0 failed.

Biggest position error at a check: 4.51 m. Times that A* found no path: 72.

## Large battery (2.4 Wh): 30 of 30 runs

| Robot | Success in Gazebo | 95% interval | 2D, same buildings | Endings in Gazebo |
|---|---|---|---|---|
| Rule (never asks) | 5 of 10 (50%) | 24 to 76% | 10 of 10 | 5 success, 3 timeout, 2 home_no_object |
| DQN + stand-in LLM | 2 of 10 (20%) | 6 to 51% | 10 of 10 | 4 timeout, 3 home_no_object, 2 success, 1 lost |
| DQN + live LLM | 5 of 10 (50%) | 24 to 76% | 10 of 10 | 5 success, 4 timeout, 1 home_no_object |
| (2D only) simple rule: ask at clear clues | | | 10 of 10 | |

| Building | Target | Rule (never asks) | DQN + stand-in LLM | DQN + live LLM | 2D: a | 2D: b | 2D: c | 2D: simple rule |
|---|---|---|---|---|---|---|---|---|
| 1000 | cushion | 1 of 1 | 0 of 1 | 1 of 1 | yes | yes | yes | yes |
| 1001 | cushion | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1002 | detergent | 1 of 1 | 1 of 1 | 1 of 1 | yes | yes | yes | yes |
| 1003 | laundry basket | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1004 | kettle | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1005 | towel | 0 of 1 | 0 of 1 | 1 of 1 | yes | yes | yes | yes |
| 1006 | detergent | 1 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1007 | pillow | 0 of 1 | 0 of 1 | 0 of 1 | yes | yes | yes | yes |
| 1008 | mug | 1 of 1 | 0 of 1 | 1 of 1 | yes | yes | yes | yes |
| 1009 | alarm clock | 1 of 1 | 1 of 1 | 1 of 1 | yes | yes | yes | yes |

| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |
|---|---|---|---|---|---|---|
| Rule (never asks) | 728 s | 374 s | 36% | 97 | 0.0 | 0 of 10 |
| DQN + stand-in LLM | 738 s | 485 s | 26% | 99 | 0.0 | 0 of 10 |
| DQN + live LLM | 712 s | 612 s | 28% | 69 | 60.5 | 2 of 10 |

Live LLM: 534 questions, 534 answers, 0.37 s on average, 0.53 s at most, 0 failed.

Biggest position error at a check: 1.74 m. Times that A* found no path: 100.

## Things to look at

- a_b1007_small_r4: no result row, stopped by the run script (position lost (more than 1 m off at 3 checks in a row)); counted as a failure
- b_b1007_large_r1: no result row, stopped by the run script (position lost (more than 1 m off at 3 checks in a row)); counted as a failure
