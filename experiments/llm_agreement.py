"""Ask recorded LLM questions again, live, and compare the answers and the latency.

Training replays recorded answers (data/llm_cache, core/llm/recorded.py), while
the robot in Gazebo asks the model live. This measures how far the two differ
on the same questions, with the same model build, prompt version, temperature
and seed: how often the live reply is the recorded reply, gives the same
ranking or the same first choice, and how its latency compares. Run from the
repo root with Ollama running, the model pulled and nothing heavy beside it
(Gazebo or training would slow the model and change the latency):

    python -m experiments.llm_agreement --cache data/llm_cache/llama3.2-3b.jsonl --n 300

The questions are a random sample (--seed) of the recorded answers. Before the
first question the script checks that every sampled prompt can be rebuilt and
that the server has the recording's model build, temperature and seed, then
sends one warm-up query that is not counted, so loading the model is never in
a latency. The Ollama version and machine of the recording (<cache>.runs.jsonl)
are reported next to this run's, with a warning when they differ, since either
can change answers or latency. A live query that fails is counted and left out
of the agreement and latency figures; after 5 failures in a row the server is
taken to be down and the run stops without writing anything. Writes to --out
(default experiments/results/llm_agreement/):
  pairs.csv     one row per question: the recorded and live ranking, reply and latency
  summary.md    the agreement rates (95 % Wilson intervals), Kendall's tau and the
                latency (95 % bootstrap intervals), with the run's settings
  summary.json  the same numbers, with the model digest, Ollama version, machine
                and git commit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from core.llm.prompt import PROMPT_VERSION
from experiments.record_llm import (MAX_FAILURES_IN_A_ROW, WARM_UP, ServerError, _git_commit, _json_safe,
                                    _latency_stats, _load_answers, _machine, _now, _runs_log, make_live,
                                    mean_ci, parse_prompt, wilson)

DEFAULT_OUT = Path("experiments/results/llm_agreement")
DEFAULT_N = 300
RESAMPLES, BOOTSTRAP_SEED = 2000, 0
PAIR_FIELDS = ("index", "map_key", "n_frontiers", "recorded_outcome", "live_outcome", "recorded_ranking",
               "live_ranking",
               "same_reply", "same_ranking", "same_first", "kendall_tau", "recorded_latency_s",
               "live_latency_s", "recorded_reply", "live_reply")
MEASURES = (("same_reply", "Same reply text"), ("same_ranking", "Same ranking"),
            ("same_first", "Same first choice"))
OUTCOMES = ("ok", "bad_reply", "error")


def sample(answers: list[dict], n: int, seed: int = 0) -> list[tuple[int, dict]]:
    """n of the answers, picked at random without replacement (all of them when there are
    fewer), as (position in the file, record), in file order."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if len(answers) <= n:
        return list(enumerate(answers))
    picked = np.sort(np.random.default_rng(seed).choice(len(answers), n, replace=False))
    return [(int(i), answers[i]) for i in picked]


def kendall_tau(a, b) -> float:
    """Kendall's tau between two rankings of the same indices: 1 for the same order, -1 reversed."""
    if len(a) < 2 or sorted(a) != sorted(b) or len(set(a)) != len(a):
        raise ValueError("kendall_tau needs two rankings of the same two or more indices")
    where = {item: i for i, item in enumerate(b)}
    pairs = [(x, y) for i, x in enumerate(a) for y in a[i + 1:]]
    concordant = sum(where[x] < where[y] for x, y in pairs)
    return (2 * concordant - len(pairs)) / len(pairs)


def recorded_setup(cache_path) -> dict:
    """The Ollama versions and machines of the recording runs (<cache>.runs.jsonl); empty lists
    when there is no run log."""
    path = _runs_log(cache_path)
    runs = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            runs = [json.loads(line) for line in f if line.strip()]
    return {"ollama_versions": sorted({str(r.get("ollama_version")) for r in runs if r.get("ollama_version")}),
            "machines": sorted({str(r.get("machine")) for r in runs if r.get("machine")})}


def compare(sampled, live, progress=print) -> list[dict]:
    """Ask `live` each sampled (index, record) question again; one row per question (PAIR_FIELDS).

    The question is rebuilt from the recorded prompt (parse_prompt), so the live
    query sends exactly the recorded text. The agreement fields and the live
    latency are None when the live query failed. ServerError after
    MAX_FAILURES_IN_A_ROW failed queries in a row.
    """
    rows = []
    failed_in_a_row = 0
    every = max(1, len(sampled) // 20)
    for k, (index, record) in enumerate(sampled, start=1):
        question = parse_prompt(record["prompt"])
        if question is None:
            raise ValueError(f"answer {index} of the cache: its prompt cannot be rebuilt by build_prompt")
        live.rank(*question, record["map_key"])
        query = live.last
        if query.prompt != record["prompt"]:
            raise ValueError(f"answer {index} of the cache: the live prompt differs from the recorded one")
        answered = query.outcome != "error"
        failed_in_a_row = 0 if answered else failed_in_a_row + 1
        if failed_in_a_row >= MAX_FAILURES_IN_A_ROW:
            raise ServerError(f"{failed_in_a_row} live queries in a row failed (last: {query.error}); check "
                              "that Ollama is running, then run the same command again")
        recorded, now = list(record["ranking"]), list(query.ranking)
        rows.append({
            "index": index, "map_key": record["map_key"], "n_frontiers": record["n_frontiers"],
            "recorded_outcome": record["outcome"], "live_outcome": query.outcome, "recorded_ranking": recorded,
            "live_ranking": now if answered else None,
            "same_reply": query.raw_reply == record["raw_reply"] if answered else None,
            "same_ranking": now == recorded if answered else None,
            "same_first": now[0] == recorded[0] if answered else None,
            "kendall_tau": kendall_tau(recorded, now) if answered else None,
            "recorded_latency_s": float(record["latency_s"]),
            "live_latency_s": float(query.latency_s) if answered else None,
            "recorded_reply": record["raw_reply"], "live_reply": query.raw_reply,
        })
        if progress is not None and (k == 1 or k % every == 0 or k == len(sampled)):
            progress(f"{k}/{len(sampled)} questions asked again")
    return rows


def _agreement(rows: list[dict], key: str) -> dict:
    k, n = sum(bool(r[key]) for r in rows), len(rows)
    return {"count": k, "of": n, "rate": k / n if n else math.nan, "ci": list(wilson(k, n))}


def summarise(rows: list[dict], resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Agreement rates with 95 % Wilson intervals over the answered questions (and over those whose
    recorded and live replies were both valid, needing no repair), Kendall's tau and the latency
    (recorded, live, and live minus recorded on the same questions) with bootstrap intervals.
    Failed live queries are counted in live_outcomes only."""
    answered = [r for r in rows if r["live_outcome"] != "error"]
    n = len(answered)
    summary = {"questions": len(rows), "answered": n,
               "live_outcomes": {o: sum(r["live_outcome"] == o for r in rows) for o in OUTCOMES}}
    for key, _ in MEASURES:
        summary[key] = _agreement(answered, key)
    valid = [r for r in answered if r["live_outcome"] == "ok" and r["recorded_outcome"] == "ok"]
    summary["both_valid"] = {"of": len(valid), "same_ranking": _agreement(valid, "same_ranking"),
                             "same_first": _agreement(valid, "same_first")}
    if not answered:
        return summary
    taus = [r["kendall_tau"] for r in answered]
    recorded = [r["recorded_latency_s"] for r in answered]
    live = [r["live_latency_s"] for r in answered]
    diffs = [b - a for a, b in zip(recorded, live)]
    summary["kendall_tau"] = {"mean": float(np.mean(taus)), "ci": list(mean_ci(taus, resamples, seed))}
    summary["recorded_latency"] = _latency_stats(recorded)
    summary["live_latency"] = _latency_stats(live)
    summary["latency_difference"] = {"mean_s": float(np.mean(diffs)), "ci_s": list(mean_ci(diffs, resamples, seed)),
                                     "ratio_of_means": float(np.mean(live) / np.mean(recorded))}
    return summary


def _rate(entry) -> str:
    low, high = entry["ci"]
    return f"{entry['count']}/{entry['of']} = {entry['rate']:.3f} [{low:.3f}, {high:.3f}]"


def markdown(summary: dict, meta: dict) -> str:
    """summary.md: the agreement and latency tables, with the settings of the run."""
    s = summary
    lines = ["# Live against recorded LLM answers", "",
             f"{s['questions']} of the recorded questions in `{meta['cache']}` (sample seed {meta['sample_seed']}) "
             f"asked again live, with the recording's model build, prompt and settings: {meta['model']} "
             f"(digest `{meta['model_digest'][:12]}`), Ollama {meta['ollama_version']}, prompt version "
             f"`{meta['prompt_version']}`, temperature {meta['temperature']}, seed {meta['seed']}. "
             f"Machine: {meta['machine']}. Git commit {meta['git_commit']}. 95 % intervals: Wilson for rates, "
             f"bootstrap for means.", "",
             f"Live queries: {s['live_outcomes']['ok']} valid, {s['live_outcomes']['bad_reply']} repaired by the "
             f"parser, {s['live_outcomes']['error']} failed (left out below).", "",
             "## Agreement", "", "| Measure | Answered questions [95 % CI] |", "|---|---|"]
    lines += [f"| {label} | {_rate(s[key])} |" for key, label in MEASURES]
    lines += [f"| {label}, both replies valid | {_rate(s['both_valid'][key])} |"
              for key, label in MEASURES if key in s["both_valid"]]
    if "kendall_tau" in s:
        tau = s["kendall_tau"]
        lines.append(f"| Kendall's tau, mean | {tau['mean']:.3f} [{tau['ci'][0]:.3f}, {tau['ci'][1]:.3f}] |")
        lines += ["", "## Latency", "", "| Answers | Mean, s [95 % CI] | Median, s | p95, s |", "|---|---|---|---|"]
        for label, key in (("Recorded", "recorded_latency"), ("Live", "live_latency")):
            stats = s[key]
            lines.append(f"| {label} | {stats['mean_s']:.3f} [{stats['ci_s'][0]:.3f}, {stats['ci_s'][1]:.3f}] | "
                         f"{stats['median_s']:.3f} | {stats['p95_s']:.3f} |")
        d = s["latency_difference"]
        lines += ["", f"Live minus recorded, on the same questions: {d['mean_s']:+.3f} s [{d['ci_s'][0]:+.3f}, "
                      f"{d['ci_s'][1]:+.3f}] per question; live mean / recorded mean = {d['ratio_of_means']:.2f}.",
                  "", "Failed queries, the slowest, are left out of both latencies. The recording ran for hours "
                      "and slowed as it went (`python -m experiments.record_llm analyse` reports the drift), "
                      "while this run takes minutes, so part of a latency difference can come from the "
                      "machine's state rather than the model."]
    recorded = meta.get("recorded", {})
    lines += ["", "## Recording and this run", "",
              f"- Recording: Ollama {', '.join(recorded.get('ollama_versions') or ['unknown'])}; "
              f"{'; '.join(recorded.get('machines') or ['machine unknown'])}.",
              f"- This run: Ollama {meta['ollama_version']}; {meta['machine']}."]
    lines += [f"- **Warning:** {w}" for w in meta.get("warnings", [])]
    return "\n".join(lines) + "\n"


def write_results(out, rows: list[dict], summary: dict, meta: dict) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else ("" if v is None else v)
                             for k, v in row.items()})
    (out / "summary.json").write_text(json.dumps(_json_safe({"meta": meta, "summary": summary}), indent=2,
                                                 sort_keys=True) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(markdown(summary, meta), encoding="utf-8")
    return [out / "pairs.csv", out / "summary.md", out / "summary.json"]


def _stop(message: str) -> int:
    print(f"llm_agreement: {message}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m experiments.llm_agreement",
                                     description="Ask recorded LLM questions again, live, and compare.")
    parser.add_argument("--cache", required=True, help="the recorded answers (JSONL), e.g. "
                                                       "data/llm_cache/llama3.2-3b.jsonl")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help=f"questions to ask again (default {DEFAULT_N})")
    parser.add_argument("--seed", type=int, default=0, help="the sample's seed (default 0)")
    parser.add_argument("--host", default="http://localhost:11434", help="the Ollama server")
    parser.add_argument("--timeout", type=float, default=30.0, help="longest wait for one query, s")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"output folder (default {DEFAULT_OUT})")
    return parser


def main(argv=None, make_ranker=make_live) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be at least 1")
    try:
        answers = _load_answers(args.cache)
    except (OSError, ValueError) as error:
        return _stop(str(error))
    first = answers[0]
    sampled = sample(answers, args.n, args.seed)
    unreadable = [index for index, record in sampled if parse_prompt(record["prompt"]) is None]
    if unreadable:
        return _stop(f"{len(unreadable)} sampled prompts cannot be rebuilt by build_prompt (first: answer "
                     f"{unreadable[0]}); the prompt wording has changed since the recording")
    live = make_ranker(first["model"], host=args.host, timeout_s=args.timeout,
                       inference_power_w=first["inference_power_w"])
    if (live.temperature, live.seed) != (first["temperature"], first["seed"]):
        return _stop(f"the recording used temperature {first['temperature']} and seed {first['seed']}, "
                     f"the live ranker {live.temperature} and {live.seed}")
    version = live.server_version()
    if version is None:
        return _stop(f"no Ollama server answers at {live.host}: start it with 'ollama serve'")
    digest = live.model_digest()
    if digest is None:
        return _stop(f"model {live.model} is not on the server: run 'ollama pull {live.model}'")
    if digest != first["model_digest"]:
        return _stop(f"the server has another build of {live.model} (digest {digest[:12]}) than the "
                     f"recording ({first['model_digest'][:12]}), so its answers would not be comparable")
    live.rank(*WARM_UP)
    if live.last is None or live.last.outcome == "error":
        return _stop(f"the warm-up query failed ({live.last.error if live.last else 'no query'}); "
                     "check 'ollama ps' and try again")
    recorded, machine = recorded_setup(args.cache), _machine()
    warnings = []
    if recorded["ollama_versions"] and version not in recorded["ollama_versions"]:
        warnings.append(f"the recording used Ollama {', '.join(recorded['ollama_versions'])} and this run "
                        f"{version}; another Ollama version can change answers even with the same model build")
    if recorded["machines"] and machine not in recorded["machines"]:
        warnings.append(f"the recording ran on {'; '.join(recorded['machines'])} and this run on {machine}; "
                        "the latencies are not directly comparable")
    for warning in warnings:
        print(f"llm_agreement: warning: {warning}", file=sys.stderr)
    started = _now()
    try:
        rows = compare(sampled, live)
    except (ServerError, ValueError) as error:  # ValueError: a live prompt differs from the recorded one
        return _stop(f"{error} (nothing was written)")
    summary = summarise(rows)
    meta = {"cache": str(args.cache), "model": live.model, "model_digest": digest, "ollama_version": version,
            "prompt_version": PROMPT_VERSION, "temperature": live.temperature, "seed": live.seed,
            "sample_seed": args.seed, "n_requested": args.n, "n": len(rows), "host": live.host,
            "timeout_s": live.timeout_s, "machine": machine, "recorded": recorded, "warnings": warnings,
            "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
            "python": platform.python_version(), "numpy": np.__version__,
            "git_commit": _git_commit(), "started_at": started, "finished_at": _now()}
    paths = write_results(args.out, rows, summary, meta)
    print(f"{summary['answered']} of {summary['questions']} answered; same ranking "
          f"{summary['same_ranking']['rate']:.3f}, same first choice {summary['same_first']['rate']:.3f}; "
          f"written to {Path(args.out)}: " + ", ".join(p.name for p in paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
