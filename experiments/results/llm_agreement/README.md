# Live against recorded LLM answers: results

These are the results of `experiments/llm_agreement.py`. It takes a random sample of the questions in `data/llm_cache/llama3.2-3b.jsonl`, asks each one again live, and compares the live reply, ranking and latency with the recorded ones. The model build, prompt version, temperature and seed are the recording's. The script's docstring describes the method in full.

The recorded answers are what sim2d's LLM settings are fitted from, and what `llm_node`'s recorded backend replays (`data/llm_cache/README.md`). This run measures how far they stand from the live model.

| File | What it holds |
|---|---|
| `summary.md` | the agreement rates (95 % Wilson intervals), Kendall's tau and the latency (95 % bootstrap intervals), with the run's settings |
| `summary.json` | the same numbers, with the model digest, Ollama version, machine, Python and numpy versions, and git commit |
| `pairs.csv` | one row per question: the recorded and live ranking, reply and latency |

## How it was made

From the repo root, at the commit in `summary.json` (`e7acb12`), with Ollama running and nothing heavy beside it:

```
python -m experiments.llm_agreement --cache data/llm_cache/llama3.2-3b.jsonl --n 300
```

- **Model:** llama3.2:3b, digest `a80c4f17acd5`, Ollama 0.40.16, prompt version `frontier-rank-v1`, temperature 0, seed 0. These are the recording's; the script checks them before the first question.
- **Machine:** MacBook Air, Apple M2, 16 GB, macOS 15.2, the machine the answers were recorded on.
- **Sample:** 300 of the 10,645 recorded questions, picked with seed 0 (286 with 3 frontiers, 14 with 2). One warm-up query, not counted, loads the model first.
- **Run:** 3 December 2026, about 3 minutes.

## Results

| Measure | 300 questions [95 % CI] |
|---|---|
| Same reply text | 300/300 = 1.000 [0.987, 1.000] |
| Same ranking | 300/300 = 1.000 [0.987, 1.000] |
| Same first choice | 300/300 = 1.000 [0.987, 1.000] |
| Kendall's tau, mean | 1.000 |
| Replies repaired by the parser | 6, live and recorded alike |
| Failed queries | 0 |

| Latency | Mean, s [95 % CI] | Median, s | p95, s |
|---|---|---|---|
| Recorded | 0.767 [0.759, 0.776] | 0.771 | 0.883 |
| Live | 0.625 [0.618, 0.633] | 0.607 | 0.750 |
| Live minus recorded, same questions | -0.142 [-0.153, -0.131] | | |

## Reading the numbers

- **Answers:** every live reply was the recorded reply, character for character. With temperature 0, a fixed seed, and the same model build, Ollama version and machine, the model answers the same question the same way. So on this setup the recorded file is an exact stand-in for the live model. With 300 questions, the 95 % Wilson interval's lower end is 98.7 %.
- **Repaired replies:** the 6 repaired replies were all `{"ranking": [2, 2, 0]}` to questions with 3 frontiers: index 2 twice and index 1 missing. The parser made each of them `[2, 0, 1]`, in the recording and live alike. That is 2.0 % of the sample; in the whole file it is 182 of 10,645 (1.7 %).
- **Latency:** the live answers were faster on 278 of the 300 questions, by 0.142 s on average (live mean / recorded mean = 0.81). The model is the same, so this comes from the machine's state. The recording's own two runs differed by more: the 300-question trial run averaged 0.585 s, and the main run, about 2 h 15 min long, 0.775 s, slowing as it went (`data/llm_cache/README.md`, from `record_llm analyse`). This run took 3 minutes on a rested machine. The cause of the slowdown was not measured; the MacBook Air has no fan, so heat may play a part. For a robot, this means an LLM's latency under sustained use can be higher than a short benchmark shows.

## What it does not show

- **Other hardware or Ollama versions.** Ollama does not promise the same replies across versions or hardware. A machine with a GPU may answer some questions differently, and its latency will differ. Running the same command there, with its own `--out` folder, would measure that.
- **Questions outside the file.** Gazebo's scenes mostly give questions the file does not hold, so the Gazebo runs ask the model live.
- **The robot's computer.** The latencies come from a laptop, not an onboard computer.
