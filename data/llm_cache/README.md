# Recorded LLM answers

`llama3.2-3b.jsonl` holds llama3.2:3b's answer to every distinct question the
robot asks in sim2d training: 10,645 questions, collected by
`experiments/record_llm.py` from 20,000 training-split episodes (seeded as the
harness does, seed 0, random actions, medium battery).
`core.llm.recorded.RecordedRanker` replays them, so training sees a real
model's rankings, latency and energy without running Ollama.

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

The tables for the report (latency, energy, how often the model follows the
evidence, coverage) take about 30 s and need no Ollama. They go to
`experiments/results/llm_recording/`:

    python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl

Recording again needs Ollama with the same model build, and takes about 2 h 15
min on the M2. Use a new file, because the recorder carries on from an existing
one:

    python -m experiments.record_llm record --model llama3.2:3b --cache data/llm_cache/new-llama3.2-3b.jsonl

Latencies depend on the machine. Rankings should repeat with the same model
digest, temperature and seed, but Ollama does not promise that across versions
or hardware.

## Limits

* The latency comes from a laptop, not the robot's computer. It also grew by
  about 11 % over the run (0.73 s in the first quarter, 0.81 s in the last,
  with 3 frontiers), probably as the MacBook Air, which has no fan, warmed up.
* The energy is an assumed power times the latency, not a measurement.
