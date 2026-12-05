# Recorded LLM answers

`llama3.2-3b.jsonl` holds llama3.2:3b's answers to the 10,645 distinct
questions the robot met in 20,000 sim2d training-split episodes with random
actions (seeded as the harness does, seed 0, medium battery), collected and
recorded by `experiments/record_llm.py`.

Training does not replay this file. sim2d trains with its simulated LLM
(`sim2d/llm_sim.py`), and `python -m experiments.record_llm analyse` fits the
numbers that set it from this file: latency, jitter, energy per call and
acc_clear (`sim_overrides.json`, the five LLM settings of
`experiments/results/real_llm_small/_analysis/cfg_real_llm.json`).
`core.llm.recorded.RecordedRanker` replays the file for `llm_node`'s recorded
backend in ROS, and `experiments/llm_agreement.py` asks a sample of its
questions again, live, to measure how live answers and latency differ from
the recorded ones.

`llama3.2-3b.runs.jsonl` logs the two recording runs, one line each: settings,
model digest, Ollama version, machine, git commit and query counts.

## How the answers were recorded

| | |
|---|---|
| Model | `llama3.2:3b`, digest `a80c4f17acd5...` (in full in every record), Ollama 0.40.16 |
| Prompt | version `frontier-rank-v1` (`core/llm/prompt.py`), temperature 0, seed 0, 30 s timeout |
| Machine | MacBook Air, Apple M2, 16 GB, macOS 15.2, Python 3.12.14, numpy 2.5.4 |
| Code | commit `efc6230` |
| Runs | 29 Nov 2026: a 300-question trial, then the other 10,345 (the recorder carries on where a run stopped) |
| Result | 10,463 valid replies, 182 repaired by the parser, 0 failed queries |

`latency_s` is the wall-clock time of one query, with the model already loaded.
`energy_wh` is 15 W x `latency_s`: an assumed power for an onboard Jetson Orin
Nano, not a measurement (`core/llm/live.py` gives the source and the 7 to 25 W
range).

## Using it

    from core.llm.recorded import RecordedRanker
    ranker = RecordedRanker("data/llm_cache/llama3.2-3b.jsonl")

A question that is not in the file gets the planner's order, with the mean
recorded latency and energy for that number of frontiers, and is counted in
`ranker.stats`. In new validation episodes the file answers about 92 % of the
decision points when the robot acts at random, and 86 to 87 % when it follows
the planner (the coverage table of `analyse` below).

## Checking and regenerating

The tables for the report (latency, each run's latency, energy, how often
the model follows the evidence, position bias, coverage) take about 30 s and
need no Ollama. They go to `experiments/results/llm_recording/`:

    python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl

Recording again needs Ollama with the same model build, and takes about 2 h 15
min on the M2. Use a new file, because the recorder carries on from an existing
one:

    python -m experiments.record_llm record --model llama3.2:3b --cache data/llm_cache/new-llama3.2-3b.jsonl

Latencies depend on the machine. Rankings should repeat with the same model
digest, temperature and seed, but Ollama does not promise that across versions
or hardware.

## Position bias

The model's first choice depends strongly on where a frontier stands in the
list. The list is the planner's order, nearest first, so the last position is
the farthest frontier shown. Valid replies with 3 frontiers, with 95 % Wilson
intervals (chance 0.333):

| Position | No cue near any frontier: chosen first | Exactly one clear cue, standing here: followed |
|---|---|---|
| 0 (nearest) | 427/5931 = 0.072 [0.066, 0.079] | 170/686 = 0.248 [0.217, 0.281] |
| 1 | 1499/5931 = 0.253 [0.242, 0.264] | 207/394 = 0.525 [0.476, 0.574] |
| 2 (farthest) | 4005/5931 = 0.675 [0.663, 0.687] | 364/384 = 0.948 [0.921, 0.966] |

With 2 frontiers the bias is small: with no cue the farther frontier comes
first in 201 of 361 answers (0.557 [0.505, 0.607], chance 0.5), and a single
clear cue is followed in 6 of 13 answers at the nearer position and 11 of 22
at the farther one.

So with 3 frontiers the model mostly picks the farthest frontier shown, and it
follows a clear cue at the planner's own choice only a quarter of the time.
sim2d's simulated LLM does not model this. It follows a clear cue with one
accuracy wherever the cue stands (acc_clear 0.506 in `cfg_real_llm.json`),
and with no cue it picks every frontier with the same chance, 1/3 with 3
frontiers, where the real model picks the nearest in 0.072 of its answers.
Results from sim2d with the measured settings therefore show the LLM choosing
the planner's frontier more often than the real model does.

The table is the "Position bias" table of `summary.md` (`position_bias` in
`summary.json`) made by

    python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl

## Limits

* The latency comes from a laptop, not the robot's computer, and it changed
  between the two recording runs. `analyse` prints each run's mean: the
  300-question trial run averaged 0.585 s (0.587 s with 3 frontiers), and the
  main run, which started 47 min after the trial ended, on the same machine
  with the same settings, 0.775 s (0.779 s with 3 frontiers), about a third
  slower. Over the file, answers with 3 frontiers also slowed from 0.73 s in
  the first quarter to 0.81 s in the last (about 11 %). The cause was not
  measured (the MacBook Air has no fan, so heat may play a part). Latencies
  from different runs can therefore differ by more than their confidence
  intervals suggest; keep that in mind when comparing them with live
  latencies.
* The energy is an assumed power times the latency, not a measurement.
* Every rate in this file counts each distinct question once, however often
  the robot met it. Questions the robot meets often therefore weigh no more
  than rare ones, and the rates for the questions a trained controller asks
  can differ from the ones here.
* Training and the sim2d results do not replay this file (see the top of this
  page). Only the `recorded` backend of the ROS `llm_node` does, and a
  question that is not in the file gets the planner's order there.
