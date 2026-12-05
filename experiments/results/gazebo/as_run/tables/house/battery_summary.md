# Gazebo runs with three battery sizes: 90 runs

## Success (mug found and back at the dock)

| Robot | small (1.1 Wh) | medium (1.55 Wh) | large (2.4 Wh) | all |
|---|---|---|---|---|
| Rule (never asks) | 6 of 10 [31 to 83%] | 10 of 10 [72 to 100%] | 10 of 10 [72 to 100%] | 26 of 30 [70 to 95%] |
| DQN + stand-in LLM | 6 of 10 [31 to 83%] | 10 of 10 [72 to 100%] | 10 of 10 [72 to 100%] | 26 of 30 [70 to 95%] |
| DQN + live LLM | 8 of 10 [49 to 94%] | 8 of 10 [49 to 94%] | 10 of 10 [72 to 100%] | 26 of 30 [70 to 95%] |
| all | 20 of 30 [49 to 81%] | 28 of 30 [79 to 98%] | 30 of 30 [89 to 100%] | 78 of 90 [78 to 92%] |

## By start

| Robot | Start | small | medium | large |
|---|---|---|---|---|
| Rule (never asks) | living room | 2 of 5 | 5 of 5 | 5 of 5 |
| Rule (never asks) | bedroom | 4 of 5 | 5 of 5 | 5 of 5 |
| DQN + stand-in LLM | living room | 2 of 5 | 5 of 5 | 5 of 5 |
| DQN + stand-in LLM | bedroom | 4 of 5 | 5 of 5 | 5 of 5 |
| DQN + live LLM | living room | 4 of 5 | 4 of 5 | 5 of 5 |
| DQN + live LLM | bedroom | 4 of 5 | 4 of 5 | 5 of 5 |

## How the runs ended, and their middle values (median)

| Robot | Battery | Endings | Shield stepped in | Time | Distance | Explored | Battery left | LLM questions |
|---|---|---|---|---|---|---|---|---|
| Rule (never asks) | small | 6 success, 3 shield, 1 home_no_object | 3 of 10 | 414 s | 79 m | 92 m2 | 18% | 0.0 |
| Rule (never asks) | medium | 10 success | 0 of 10 | 299 s | 61 m | 89 m2 | 58% | 0.0 |
| Rule (never asks) | large | 10 success | 0 of 10 | 364 s | 75 m | 100 m2 | 66% | 0.0 |
| DQN + stand-in LLM | small | 6 success, 3 home_no_object, 1 no result: no new decision for 20 checks | 0 of 10 | 339 s | 68 m | 90 m2 | 20% | 2.0 |
| DQN + stand-in LLM | medium | 10 success | 0 of 10 | 367 s | 74 m | 96 m2 | 39% | 1.5 |
| DQN + stand-in LLM | large | 10 success | 0 of 10 | 361 s | 71 m | 97 m2 | 65% | 2.0 |
| DQN + live LLM | small | 8 success, 2 home_no_object | 0 of 10 | 323 s | 64 m | 90 m2 | 33% | 13.5 |
| DQN + live LLM | medium | 8 success, 2 home_no_object | 0 of 10 | 318 s | 68 m | 85 m2 | 52% | 14.5 |
| DQN + live LLM | large | 10 success | 0 of 10 | 390 s | 80 m | 97 m2 | 62% | 20.0 |

Live LLM: 484 questions, 484 answers, 0.38 s on average, 0.61 s at most, 0 failed.

Biggest position error at a check: 0.31 m.

## Things to look at

- b4_small_r4: no result row (no new decision for 20 checks)
