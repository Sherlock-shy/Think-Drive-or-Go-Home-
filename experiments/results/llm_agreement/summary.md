# Live against recorded LLM answers

300 of the recorded questions in `data/llm_cache/llama3.2-3b.jsonl` (sample seed 0) asked again live, with the recording's model build, prompt and settings: llama3.2:3b (digest `a80c4f17acd5`), Ollama 0.40.16, prompt version `frontier-rank-v1`, temperature 0.0, seed 0. Machine: macOS-15.2-arm64-arm-64bit | Apple M2 | 16 GB. Git commit e7acb12. 95 % intervals: Wilson for rates, bootstrap for means.

Live queries: 294 valid, 6 repaired by the parser, 0 failed (left out below).

## Agreement

| Measure | Answered questions [95 % CI] |
|---|---|
| Same reply text | 300/300 = 1.000 [0.987, 1.000] |
| Same ranking | 300/300 = 1.000 [0.987, 1.000] |
| Same first choice | 300/300 = 1.000 [0.987, 1.000] |
| Same ranking, both replies valid | 294/294 = 1.000 [0.987, 1.000] |
| Same first choice, both replies valid | 294/294 = 1.000 [0.987, 1.000] |
| Kendall's tau, mean | 1.000 [1.000, 1.000] |

## Latency

| Answers | Mean, s [95 % CI] | Median, s | p95, s |
|---|---|---|---|
| Recorded | 0.767 [0.759, 0.776] | 0.771 | 0.883 |
| Live | 0.625 [0.618, 0.633] | 0.607 | 0.750 |

Live minus recorded, on the same questions: -0.142 s [-0.153, -0.131] per question; live mean / recorded mean = 0.81.

Failed queries, the slowest, are left out of both latencies. The recording ran for hours and slowed as it went (`python -m experiments.record_llm analyse` reports the drift), while this run takes minutes, so part of a latency difference can come from the machine's state rather than the model.

## Recording and this run

- Recording: Ollama 0.40.16; macOS-15.2-arm64-arm-64bit | Apple M2 | 16 GB.
- This run: Ollama 0.40.16; macOS-15.2-arm64-arm-64bit | Apple M2 | 16 GB.
