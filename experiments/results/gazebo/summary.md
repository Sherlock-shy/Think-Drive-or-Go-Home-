# Gazebo results

Made by `collect.py` from the run folders in `runs/`. A success is the target found while searching and the robot back at its dock, as `mission_node` reports it (`success` in `gazebo_episodes.csv`). Everything else is a failure, also a run that the run script stopped: such a run has no row. In brackets: 95% intervals (Wilson).

## House: 90 runs, 4 and 5 December

3 robots x 3 battery sizes x 2 starts (bedroom, living room) x 5 repeats. 10 runs per cell.

| Robot | small | medium | large | all |
|---|---|---|---|---|
| a: rule | 6 of 10 | 10 of 10 | 10 of 10 | 26 of 30 [70 to 95%] |
| b: DQN + stand-in LLM | 6 of 10 | 10 of 10 | 10 of 10 | 26 of 30 [70 to 95%] |
| c: DQN + live LLM | 8 of 10 | 8 of 10 | 10 of 10 | 26 of 30 [70 to 95%] |
| all | 20 of 30 [49 to 81%] | 28 of 30 [79 to 98%] | 30 of 30 [89 to 100%] | 78 of 90 [78 to 92%] |

## Ten buildings of the 2D simulator: 180 runs, 5 December

Per building: 4 repeats per robot on the small battery, 1 on the medium and 1 on the large.

| Robot | small | medium | large | all |
|---|---|---|---|---|
| a: rule | 7 of 40 | 3 of 10 | 5 of 10 | 15 of 60 [16 to 37%] |
| b: DQN + stand-in LLM | 6 of 40 | 5 of 10 | 2 of 10 | 13 of 60 [13 to 34%] |
| c: DQN + live LLM | 3 of 40 | 2 of 10 | 5 of 10 | 10 of 60 [9 to 28%] |
| all | 16 of 120 [8 to 21%] | 10 of 30 [19 to 51%] | 12 of 30 [25 to 58%] | 38 of 180 [16 to 28%] |

| Building | target | small (robots a, b, c) | medium (a, b, c) | large (a, b, c) |
|---|---|---|---|---|
| 1000 | cushion | 2 of 4, 1 of 4, 1 of 4 | 1 of 1, 1 of 1, 0 of 1 | 1 of 1, 0 of 1, 1 of 1 |
| 1001 | cushion | 0 of 4, 0 of 4, 0 of 4 | 0 of 1, 0 of 1, 0 of 1 | 0 of 1, 0 of 1, 0 of 1 |
| 1002 | detergent | 3 of 4, 0 of 4, 0 of 4 | 0 of 1, 1 of 1, 1 of 1 | 1 of 1, 1 of 1, 1 of 1 |
| 1003 | laundry basket | 0 of 4, 0 of 4, 0 of 4 | 0 of 1, 0 of 1, 0 of 1 | 0 of 1, 0 of 1, 0 of 1 |
| 1004 | kettle | 0 of 4, 0 of 4, 0 of 4 | 0 of 1, 0 of 1, 0 of 1 | 0 of 1, 0 of 1, 0 of 1 |
| 1005 | towel | 0 of 4, 3 of 4, 0 of 4 | 1 of 1, 1 of 1, 1 of 1 | 0 of 1, 0 of 1, 1 of 1 |
| 1006 | detergent | 0 of 4, 0 of 4, 0 of 4 | 0 of 1, 1 of 1, 0 of 1 | 1 of 1, 0 of 1, 0 of 1 |
| 1007 | pillow | 0 of 4, 0 of 4, 0 of 4 | 0 of 1, 0 of 1, 0 of 1 | 0 of 1, 0 of 1, 0 of 1 |
| 1008 | mug | 0 of 4, 2 of 4, 1 of 4 | 1 of 1, 0 of 1, 0 of 1 | 1 of 1, 0 of 1, 1 of 1 |
| 1009 | alarm clock | 2 of 4, 0 of 4, 1 of 4 | 0 of 1, 1 of 1, 0 of 1 | 1 of 1, 1 of 1, 1 of 1 |

## First 12 runs: house, small battery, 4 December

One run per robot and start.

| Robot | office (6.3, 1.0) | office (3.0, 2.0) | living room (-2.0, 1.5) | bedroom (-6.0, 3.0) |
|---|---|---|---|---|
| a: rule | success | success | success | shield |
| b: DQN + stand-in LLM | success | success | home_no_object | success |
| c: DQN + live LLM | success | success | success | home_no_object |

## How the runs ended

| Runs | Battery | Endings |
|---|---|---|
| first12 | small | home_no_object: 2; shield: 1; success: 9 |
| house | small | home_no_object: 6; shield: 3; stopped by the run script (no new decision for 20 checks): 1; success: 20 |
| house | medium | home_no_object: 2; success: 28 |
| house | large | success: 30 |
| buildings | small | battery_dead: 1; home_no_object: 60; shield: 40; stopped by the run script (position lost (more than 1 m off at 3 checks in a row)): 1; success: 16; timeout: 2 |
| buildings | medium | home_no_object: 16; success: 10; timeout: 4 |
| buildings | large | home_no_object: 6; stopped by the run script (position lost (more than 1 m off at 3 checks in a row)): 1; success: 12; timeout: 11 |

## Safety shield

Runs in which the shield stepped in at least once (`shield_interventions` > 0), of all runs with a row.

| Runs | Robot | small | medium | large |
|---|---|---|---|---|
| first12 | a | 1 of 4 | - | - |
| first12 | b | 0 of 4 | - | - |
| first12 | c | 0 of 4 | - | - |
| house | a | 3 of 10 | 0 of 10 | 0 of 10 |
| house | b | 0 of 9 | 0 of 10 | 0 of 10 |
| house | c | 0 of 10 | 0 of 10 | 0 of 10 |
| buildings | a | 27 of 39 | 0 of 10 | 0 of 10 |
| buildings | b | 5 of 40 | 0 of 10 | 0 of 9 |
| buildings | c | 9 of 40 | 0 of 10 | 2 of 10 |

## The live LLM (robot c)

From the rows of robot c: `llm_queries`, `llm_answers`, `asks_without_query`, `mean_llm_latency_s` (weighted by answers), `max_llm_latency_s` and `llm_energy_wh`.

| Runs | Runs with a row | Questions in the rows | Answers | Asks counted as sending no question | Mean answer time | Longest answer | LLM energy |
|---|---|---|---|---|---|---|---|
| first12 | 4 | 46 | 46 | 0 | 0.37 s | 0.50 s | 0.0708 Wh |
| house | 30 | 484 | 484 | 9 | 0.38 s | 0.61 s | 0.7709 Wh |
| buildings | 60 | 1323 | 1322 | 2 | 0.38 s | 0.54 s | 2.0860 Wh |

Rows with more questions than answers:
- `buildings/c_b1004_small_r1`: 17 questions and 16 answers in the row. Its log has 1 warning(s) "llm_node not available, following the planner": the mission node did not send that question and followed the planner.

## The stand-in LLM (robot b)

| Runs | Runs with a row | Questions in the rows | Answers | Asks counted as sending no question | Mean answer time | Longest answer | LLM energy |
|---|---|---|---|---|---|---|---|
| first12 | 4 | 9 | 9 | 2 | 9.00 s | 9.00 s | 0.4500 Wh |
| house | 29 | 59 | 59 | 15 | 9.00 s | 9.00 s | 2.9500 Wh |
| buildings | 59 | 90 | 90 | 6 | 9.00 s | 9.00 s | 4.5000 Wh |

## Runs without a row

- `house/b4_small_r4`: no new decision for 20 checks
- `buildings/a_b1007_small_r4`: position lost (more than 1 m off at 3 checks in a row)
- `buildings/b_b1007_large_r1`: position lost (more than 1 m off at 3 checks in a row)
