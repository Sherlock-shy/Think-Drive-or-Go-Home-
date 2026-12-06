# Gazebo runs in 10 new buildings: 120 runs so far (small battery)

| Robot | Success | Interval | Buildings where every run was a success | Endings |
|---|---|---|---|---|
| Rule (never asks) | 7 of 40 (18%) | 0 to 35% | 0 of 10 | 26 shield, 7 success, 5 home_no_object, 1 timeout, 1 no result: position lost (more than 1 m off at 3 checks in a row) |
| DQN + stand-in LLM | 6 of 40 (15%) | 0 to 32% | 0 of 10 | 28 home_no_object, 6 success, 5 shield, 1 timeout |
| DQN + live LLM | 3 of 40 (8%) | 0 to 15% | 0 of 10 | 27 home_no_object, 9 shield, 3 success, 1 battery_dead |

## Success per building, and the saved results of the 2D simulator in the same buildings

| Building | Target | Rule (never asks) | DQN + stand-in LLM | DQN + live LLM | 2D: never asks | 2D: simple rule |
|---|---|---|---|---|---|---|
| 1000 | cushion | 2 of 4 | 1 of 4 | 1 of 4 | yes | yes |
| 1001 | cushion | 0 of 4 | 0 of 4 | 0 of 4 | no | no |
| 1002 | detergent | 3 of 4 | 0 of 4 | 0 of 4 | no | no |
| 1003 | laundry basket | 0 of 4 | 0 of 4 | 0 of 4 | yes | yes |
| 1004 | kettle | 0 of 4 | 0 of 4 | 0 of 4 | yes | yes |
| 1005 | towel | 0 of 4 | 3 of 4 | 0 of 4 | yes | yes |
| 1006 | detergent | 0 of 4 | 0 of 4 | 0 of 4 | no | yes |
| 1007 | pillow | 0 of 4 | 0 of 4 | 0 of 4 | yes | no |
| 1008 | mug | 0 of 4 | 2 of 4 | 1 of 4 | yes | yes |
| 1009 | alarm clock | 2 of 4 | 0 of 4 | 1 of 4 | yes | yes |

## Middle values (median)

| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |
|---|---|---|---|---|---|---|
| Rule (never asks) | 441 s | 333 s | 13% | 64 | 0.0 | 27 of 40 |
| DQN + stand-in LLM | 432 s | 202 s | 14% | 61 | 0.0 | 5 of 40 |
| DQN + live LLM | 429 s | 264 s | 13% | 50 | 15.0 | 9 of 40 |

Live LLM: 560 questions, 559 answers, 0.38 s on average, 0.54 s at most, 0 failed.

Biggest position error at a check: 2.07 m. Times that A* found no path: 159.

## Things to look at

- a_b1007_small_r4: no result row (position lost (more than 1 m off at 3 checks in a row))
