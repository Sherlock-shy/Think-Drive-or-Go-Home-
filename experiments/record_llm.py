"""Record a real LLM's answers to the questions the robot asks in the 2D simulator, and analyse them.

Training runs thousands of episodes, far too many to ask a live model each
time, so every distinct question is asked once and the answer is saved (see
core/llm/recorded.py). This script makes those recordings on sim2d and turns
them into the numbers the report and the simulator need. Run from the repo root:

    python -m experiments.record_llm questions
    python -m experiments.record_llm record --model llama3.2:3b --cache data/llm_cache/llama3.2-3b.jsonl
    python -m experiments.record_llm record --model llama3.2:1b --cache data/llm_cache/llama3.2-1b.jsonl --limit 300
    python -m experiments.record_llm analyse --cache data/llm_cache/llama3.2-3b.jsonl --compare data/llm_cache/llama3.2-1b.jsonl

(On a Mac, put caffeinate -i in front of a long record command so the computer does not sleep.)

questions  Runs sim2d episodes and counts every distinct question the robot
           could send: the target and the objects seen near each frontier
           shown to the LLM, exactly what TDGHEnv._ask_llm sends. Episode i is
           reset with the harness's seed for episode i of the split, and the
           robot acts at random (seeded), so the questions cover states that a
           policy only passes through. No Ollama needed.
record     Asks a running Ollama server each question once (LiveRanker inside
           RecordingRanker) and appends the answers to the cache file. First
           it checks the server, the model, and that any answers already in
           the file come from the same model build and settings, then sends
           one warm-up question that is not a sim2d question and is not saved,
           so loading the model is never in a recorded latency. Stop it at any
           time with Ctrl+C: every answer so far is saved and the same command
           carries on where it stopped (a half-written last line, left when
           the computer died mid-write, is dropped). If 5 queries in a row
           fail, the run stops. Each run is logged in <cache>.runs.jsonl
           (model digest, Ollama version, machine, git commit, failures).
           --limit N records only the first N questions, which are the same
           for every model, so smaller models can be compared cheaply.
analyse    Reads the cache (no Ollama needed) and writes to --out:
           summary.md, summary.json  latency per number of frontiers (mean with
               95 % bootstrap CI, median, p95), slowdown over the run, energy
               per answer at 7 / 15 / 25 W, failed queries (from the run log)
               and repaired replies, how often a valid answer follows the
               evidence compared with the simulated LLM, position bias (per
               number of frontiers: where the first choice falls in the list
               when no frontier has a cue, and how often a single clear cue
               is followed at each list position), the mean latency of each
               recording run (from the run log), other models on the
               questions both answered, and the share of new episodes'
               questions the cache answers, per battery size;
           answers.csv  one row per answer;
           sim_overrides.json  the measured values as Sim2DConfig overrides
               (Sim2DConfig.from_dict, or the "sim" field of a training config).

Latency is the wall-clock time of one answered query on the machine that runs
Ollama, with the model already loaded; failed queries (timeouts) are counted
from the run log but have no latency in the cache. Energy is the recorder's inference power x that
latency; core/llm/live.py gives the reason for the 15 W default and the 7 to
25 W range.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.features import frontier_scores
from core.llm.live import DEFAULT_INFERENCE_POWER_W, DEFAULT_TIMEOUT_S, LiveRanker
from core.llm.prompt import PROMPT_VERSION, build_prompt
from core.llm.recorded import RecordingRanker, load_cache
from core.types import ACTION_SETS, Action, Frontier
from experiments.harness import SPLITS, episode_seed
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv
from sim2d.llm_sim import prompt_key

POLICIES = ("random", "planner")
POWER_LEVELS_W = (7.0, 15.0, 25.0)  # the Orin Nano power range of core/llm/live.py
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_OUT = Path("experiments/results/llm_recording")
N_ACTIONS = 4
Z95 = 1.959963984540054
MAX_FAILURES_IN_A_ROW = 5   # then the server is taken to be down and the run stops
MIN_ANSWERS_FOR_ACC = 30    # clear-cue answers needed before acc_clear is suggested
# Sent once before recording and never saved. No sim2d object or target is named here, so
# it is never one of the recorded questions (whose latency it would otherwise shorten).
WARM_UP = ([Frontier((0, 0), 1, ["chair"]), Frontier((1, 1), 1, ["table"])], "book")


# ------------------------------------------------------------------ questions from sim2d

@dataclass
class Question:
    """One distinct question: what TDGHEnv._ask_llm sends at a decision point."""
    prompt: str        # build_prompt(frontiers, target), the cache key
    frontiers: list    # the frontiers shown, in the planner's order
    target: str
    map_key: str       # sim2d.llm_sim.prompt_key, as the env passes it
    n: int             # number of frontiers shown
    count: int = 1     # decision points that produced this question


def question_at(env: TDGHEnv) -> Question | None:
    """The question the env would send if the policy asked now; None with fewer than 2 frontiers."""
    shown = list(env.frontiers[:env.cfg.llm_max_frontiers])
    if len(shown) < 2:
        return None
    target = env.plan.target_name
    return Question(build_prompt(shown, target), shown, target, prompt_key(shown, target), len(shown))


def collect_questions(episodes: int, *, split: str = "train", seed: int = 0, policy: str = "random",
                      battery_size: str = "medium", sim: dict | None = None) -> list[Question]:
    """Every distinct question in `episodes` sim2d episodes, in first-seen order.

    Episode i is reset with experiments.harness.episode_seed(seed, i, split).
    The robot acts at random ("random", generator seeded with `seed`) or always
    follows the planner ("planner"); the question is taken at every decision
    point whatever the action.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if episodes < 0:
        raise ValueError("episodes must be >= 0")
    env = TDGHEnv(Sim2DConfig.from_dict(sim or {}), n_actions=N_ACTIONS, battery_size=battery_size)
    follow = ACTION_SETS[N_ACTIONS].index(Action.FOLLOW_PLANNER)
    rng = np.random.default_rng(seed)
    found: dict[str, Question] = {}
    for i in range(episodes):
        env.reset(seed=episode_seed(seed, i, split))
        done = False
        while not done:
            question = question_at(env)
            if question is not None:
                if question.prompt in found:
                    found[question.prompt].count += 1
                else:
                    found[question.prompt] = question
            action = int(rng.integers(N_ACTIONS)) if policy == "random" else follow
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    return list(found.values())


_TARGET_LINE = re.compile(r"^Target object: (.+)$", re.MULTILINE)
_FRONTIER_LINE = re.compile(r"^(\d+): (.+)$", re.MULTILINE)
_NOTHING_SEEN = "nothing observed yet"


def parse_prompt(prompt: str) -> tuple[list[Frontier], str] | None:
    """(frontiers, target) that build_prompt turns back into exactly `prompt`, else None.

    Only the objects near each frontier reach the prompt, so the frontiers get
    placeholder centroids and sizes. The round trip guards against any change
    to the prompt's wording.
    """
    target = _TARGET_LINE.search(prompt)
    lines = _FRONTIER_LINE.findall(prompt)
    if target is None or len(lines) < 2 or [int(i) for i, _ in lines] != list(range(len(lines))):
        return None
    frontiers = [Frontier((0, 0), 1, [] if text == _NOTHING_SEEN else text.split(", "))
                 for _, text in lines]
    try:
        rebuilt = build_prompt(frontiers, target.group(1))
    except (ValueError, TypeError):
        return None
    return (frontiers, target.group(1)) if rebuilt == prompt else None


# ------------------------------------------------------------------ statistics

def wilson(k: int, n: int) -> tuple[float, float]:
    """95 % Wilson score interval for k successes in n trials; (nan, nan) when n is 0."""
    if n <= 0:
        return (math.nan, math.nan)
    p, z2 = k / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return (low, high)


def mean_ci(values, resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean; (nan, nan) for no values."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (math.nan, math.nan)
    if np.all(v == v[0]):
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    batch = max(1, 2_000_000 // v.size)  # bounded memory for long recordings
    means = np.concatenate([v[rng.integers(0, v.size, (min(batch, resamples - start), v.size))].mean(axis=1)
                            for start in range(0, resamples, batch)])
    low, high = np.percentile(means, [2.5, 97.5])
    return (float(low), float(high))


def fit_latency(ns, latencies) -> tuple[float, float]:
    """(base_s, per_frontier_s) of latency = base + per_frontier x n, both >= 0 (least squares).

    With one frontier count, or a latency that does not grow with n, the slope
    is 0 and the base is the mean; a line that would start below 0 s is
    fitted through the origin instead.
    """
    n, y = np.asarray(ns, dtype=float), np.asarray(latencies, dtype=float)
    if y.size == 0:
        return (math.nan, math.nan)
    if np.unique(n).size < 2:
        return (float(y.mean()), 0.0)
    slope = float(((n - n.mean()) * (y - y.mean())).sum() / ((n - n.mean()) ** 2).sum())
    if slope <= 0:
        return (float(y.mean()), 0.0)
    base = float(y.mean() - slope * n.mean())
    if base < 0:
        return (0.0, float((n @ y) / (n @ n)))
    return (base, slope)


# ------------------------------------------------------------------ recording

class ServerError(RuntimeError):
    """Ollama cannot answer: not running, model not pulled, or the warm-up query failed."""


def make_live(model: str, *, host: str, timeout_s: float, inference_power_w: float) -> LiveRanker:
    """The live ranker the record command uses."""
    return LiveRanker(model, host=host, timeout_s=timeout_s, inference_power_w=inference_power_w)


def record(questions, live: LiveRanker, cache_path, *, limit: int | None = None, progress=print,
           clock=time.monotonic, about: dict | None = None) -> dict:
    """Ask `live` every question that is not yet in the cache, once, and append the answers.

    Returns {"questions", "recorded", "cached", "not_recorded", "skipped"}.
    Before the first query the server and the model are checked and one
    warm-up query is sent and not saved; if any of that fails, ServerError is
    raised before anything is written. A failed query (a timeout, say) is not
    recorded and the next run asks it again. Every run that queries the server
    appends a line to <cache>.runs.jsonl, also when it is stopped (completed
    false). progress=None prints nothing; `about` is added to the run line.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    cache_path = Path(cache_path)
    todo = list(questions) if limit is None else list(questions)[:limit]
    if _drop_half_written_line(cache_path):
        _say(progress, f"dropped a half-written last line from {cache_path} (the run was cut off mid-write)")
    recorder = RecordingRanker(live, cache_path)  # refuses a cache made with another model or setting
    pending = [q for q in todo if q.prompt not in recorder.records]
    stats = {"questions": len(todo), "recorded": 0, "cached": len(todo) - len(pending),
             "not_recorded": 0, "skipped": 0}
    if not pending:
        _say(progress, f"all {len(todo)} questions are already recorded in {cache_path}")
        return stats

    digest = live.model_digest()
    version = live.server_version()
    if version is None:
        raise ServerError(f"no Ollama server answers at {live.host}: start it with 'ollama serve'")
    if digest is None:
        raise ServerError(f"model {live.model} is not on the server: run 'ollama pull {live.model}'")
    earlier = {r["model_digest"] for r in recorder.records.values()} - {digest}
    if earlier:
        raise ValueError(f"{cache_path} holds answers from another build of {live.model} (digest "
                         f"{sorted(earlier)[0][:12]}, the server now has {digest[:12]}): record into a new file")
    recorder.model_digest = digest
    live.rank(*WARM_UP)
    if live.last is None or live.last.outcome == "error":
        error = live.last.error if live.last is not None else "no query"
        raise ServerError(f"the warm-up query failed ({error}); check 'ollama ps' and try again")

    run = {"started_at": _now(), "model": live.model, "model_digest": digest, "ollama_version": version,
           "prompt_version": PROMPT_VERSION, "temperature": live.temperature, "seed": live.seed,
           "inference_power_w": live.inference_power_w, "timeout_s": live.timeout_s, "host": live.host,
           **(about or {})}
    _say(progress, f"recording {len(pending)} of {len(todo)} questions with {live.model} "
                   f"(digest {digest[:12]}, Ollama {version}); {stats['cached']} already recorded")
    every = max(1, len(pending) // 200)
    start, completed, failed_in_a_row = clock(), False, 0
    try:
        for i, question in enumerate(pending, start=1):
            recorder.rank(question.frontiers, question.target, question.map_key)
            failed_in_a_row = failed_in_a_row + 1 if live.last.outcome == "error" else 0
            if failed_in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise ServerError(f"{failed_in_a_row} queries in a row failed (last: {live.last.error}); "
                                  "check that Ollama is running, then run the same command again")
            if i == 1 or i % every == 0 or i == len(pending):
                spent = clock() - start
                left = spent / i * (len(pending) - i)
                _say(progress, f"{stats['cached'] + i}/{len(todo)} answered, {spent / i:.2f} s per "
                               f"question, about {_duration(left)} left")
        completed = True
    finally:
        stats["recorded"] = recorder.stats["recorded"]
        stats["not_recorded"] = recorder.stats["not_recorded"]
        stats["skipped"] = recorder.stats["skipped"]
        run.update(finished_at=_now(), completed=completed, **stats, live_stats=dict(live.stats),
                   git_commit=_git_commit(), machine=_machine(), python=platform.python_version(),
                   numpy=np.__version__)
        log = _runs_log(cache_path)
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(run, sort_keys=True) + "\n")
    _say(progress, f"finished {stats['cached'] + stats['recorded']}/{len(todo)}: {stats['recorded']} "
                   f"recorded, {stats['not_recorded']} failed (asked again next run), "
                   f"{stats['cached']} already recorded")
    return stats


def _runs_log(cache_path) -> Path:
    """<cache>.runs.jsonl next to the cache: answers.jsonl -> answers.runs.jsonl."""
    cache_path = Path(cache_path)
    stem = cache_path.name[:-len(".jsonl")] if cache_path.name.endswith(".jsonl") else cache_path.name
    return cache_path.with_name(stem + ".runs.jsonl")


def _drop_half_written_line(path: Path) -> bool:
    """Cut an unfinished last line (no newline) left when a run was killed mid-write; True if cut.

    Every complete answer ends with a newline, so only the unfinished tail is removed.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return False
    with open(path, "r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)
    return True


def _say(progress, message: str) -> None:
    if progress is not None:
        progress(message)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    return f"{seconds // 60} min" if seconds >= 60 else f"{seconds} s"


def _git_commit() -> str:
    """Short commit hash, with -dirty when tracked code differs from it."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                timeout=5, check=True, cwd=root).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                  "core", "sim2d", "experiments"], capture_output=True, text=True,
                                 timeout=5, check=True, cwd=root).stdout.strip()
        return (commit + ("-dirty" if changed else "")) or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _machine() -> str:
    """This computer, e.g. 'macOS-15.1-arm64-arm-64bit | Apple M2 | 16 GB'."""
    parts = [platform.platform()]
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.memsize"):
            try:
                value = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                       timeout=5, check=True).stdout.strip()
                parts.append(f"{int(value) / 2 ** 30:.0f} GB" if key == "hw.memsize" else value)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    else:
        parts.append(platform.processor() or platform.machine())
    return " | ".join(p for p in parts if p)


# ------------------------------------------------------------------ analysis

def _load_answers(cache_path) -> list[dict]:
    """The answers of a cache file in file order; ValueError if there are none.

    load_cache already refuses a file that mixes models or settings.
    """
    records, counts = load_cache(cache_path)
    if not records:
        other = counts["other_version"]
        raise ValueError(f"no recorded answers for prompt version {PROMPT_VERSION} in {cache_path}"
                         + (f" ({other} from another prompt version)" if other else ""))
    return list(records.values())


def _latency_stats(values) -> dict:
    v = np.asarray(values, dtype=float)
    low, high = mean_ci(v)
    return {"count": int(v.size), "mean_s": float(v.mean()), "ci_s": [low, high],
            "std_s": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "median_s": float(np.median(v)), "p95_s": float(np.percentile(v, 95)),
            "min_s": float(v.min()), "max_s": float(v.max())}


def _rate(k: int, n: int) -> tuple[float, list[float]]:
    return (k / n if n else math.nan), list(wilson(k, n))


def _describe(answers: list[dict]) -> dict:
    """Latency, energy, replies and evidence-following of a list of cache records.

    Evidence-following and position bias use valid replies only: a repaired
    reply's order may be the parser's fallback rather than the model's choice.
    """
    cfg = Sim2DConfig()
    ns = [a["n_frontiers"] for a in answers]
    latencies = [a["latency_s"] for a in answers]
    groups = {"clear": [], "shared": []}  # (follows, simulated rate, chance, tie share) per answer
    nothing = []  # (picks the first frontier, chance)
    positions: dict[int, dict] = {}  # n -> first choices with no cue, (cue position, followed) with one clear cue
    rows, unparsed = [], 0
    for index, a in enumerate(answers):
        n, top = a["n_frontiers"], a["ranking"][0]
        row = {"index": index, "n_frontiers": n, "latency_s": a["latency_s"], "energy_wh": a["energy_wh"],
               "outcome": a["outcome"], "top1": top, "best_score": "", "n_best": "", "follows": ""}
        parsed = parse_prompt(a["prompt"])
        if parsed is None:
            unparsed += 1
        else:
            scores = frontier_scores(*parsed)
            best = max(scores)
            tied = [i for i, s in enumerate(scores) if s == best]
            row.update(best_score=round(best, 6), n_best=len(tied))
            valid = a["outcome"] == "ok"
            if best > 0:
                follows = top in tied
                row["follows"] = int(follows)
                # The simulated ranker picks a best frontier with probability acc, else one of the
                # other frontiers at random, which is another best one in a tie (tie share).
                tie_share = (len(tied) - 1) / (n - 1)
                ambiguous = 1.0 / n if cfg.acc_ambiguous is None else cfg.acc_ambiguous
                acc = cfg.acc_clear + (ambiguous - cfg.acc_clear) * (1.0 - best)
                if valid:
                    groups["clear" if best >= 1.0 else "shared"].append(
                        (follows, acc + (1.0 - acc) * tie_share, len(tied) / n, tie_share))
            elif valid:
                nothing.append((top == 0, 1.0 / n))
            if valid:
                bias = positions.setdefault(n, {"no_cue": [], "one_clear_cue": []})
                if best <= 0:
                    bias["no_cue"].append(top)
                elif best >= 1.0 and len(tied) == 1:
                    bias["one_clear_cue"].append((tied[0], top == tied[0]))
        rows.append(row)

    outcomes = {"ok": 0, "bad_reply": 0}
    for a in answers:
        outcomes[a["outcome"]] = outcomes.get(a["outcome"], 0) + 1
    bad_rate, bad_ci = _rate(outcomes["bad_reply"], len(answers))
    latency = {"all": _latency_stats(latencies)}
    for n in sorted(set(ns)):
        latency[str(n)] = _latency_stats([t for t, k in zip(latencies, ns) if k == n])
    energy = {f"{power:g}": {key: power * stats["mean_s"] / 3600.0 for key, stats in latency.items()}
              for power in POWER_LEVELS_W}
    evidence = {}
    for name, items in groups.items():
        follows = sum(f for f, _, _, _ in items)
        rate, ci = _rate(follows, len(items))
        # acc as the simulated ranker means it: E[follows] = sum(acc + (1 - acc) * tie share).
        ties = sum(t for _, _, _, t in items)
        acc = min(max((follows - ties) / (len(items) - ties), 0.0), 1.0) if len(items) > ties else math.nan
        evidence[name] = {"answers": len(items), "follows": follows, "rate": rate, "ci": ci, "acc": acc,
                          "simulated": float(np.mean([s for _, s, _, _ in items])) if items else math.nan,
                          "chance": float(np.mean([c for _, _, c, _ in items])) if items else math.nan}
    first = sum(f for f, _ in nothing)
    first_rate, first_ci = _rate(first, len(nothing))
    return {"outcomes": outcomes, "bad_reply_rate": bad_rate, "bad_reply_ci": bad_ci, "latency": latency,
            "energy_wh": energy, "recorded_energy_mean_wh": float(np.mean([a["energy_wh"] for a in answers])),
            "evidence": evidence,
            "no_evidence": {"answers": len(nothing), "picks_first": first, "rate": first_rate,
                            "ci": first_ci,
                            "chance": float(np.mean([c for _, c in nothing])) if nothing else math.nan},
            "unparsed": unparsed, "rows": rows, "position_bias": _position_bias(positions)}


def _position_bias(positions: dict) -> dict:
    """Where the model's first choice falls in the list, per number of frontiers shown.

    The list is the planner's order, nearest first, so the last position is the
    farthest frontier shown. no_cue: valid answers to questions where no
    frontier has an object related to the target (the no_evidence group), with
    the share of first choices at each position. one_clear_cue: valid answers
    where exactly one frontier has the best score and it is a clear cue (the
    clear group without ties), with how often that frontier is chosen first,
    by its position. Rates have 95 % Wilson intervals; chance is 1 / n.
    """
    out = {}
    for n in sorted(positions):
        firsts, cues = positions[n]["no_cue"], positions[n]["one_clear_cue"]
        first_choice = []
        for position in range(n):
            count = sum(top == position for top in firsts)
            rate, ci = _rate(count, len(firsts))
            first_choice.append({"position": position, "count": count, "rate": rate, "ci": ci})
        by_position = []
        for position in range(n):
            followed = [f for p, f in cues if p == position]
            rate, ci = _rate(sum(followed), len(followed))
            by_position.append({"position": position, "answers": len(followed), "follows": sum(followed),
                                "rate": rate, "ci": ci})
        out[str(n)] = {"chance": 1.0 / n,
                       "no_cue": {"answers": len(firsts), "first_choice": first_choice},
                       "one_clear_cue": {"answers": len(cues), "by_position": by_position}}
    return out


def _latency_by_run(cache_path, answers: list[dict]) -> list[dict] | None:
    """Mean latency of the answers each run in <cache>.runs.jsonl recorded, or None without a run log.

    A run's answers are those recorded between its started_at and finished_at
    (UTC timestamps in the same format, so they compare as text).
    """
    log = _runs_log(cache_path)
    if not log.is_file():
        return None
    runs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for run in runs:
        start, end = str(run.get("started_at", "")), str(run.get("finished_at", ""))
        mine = [a for a in answers if start <= a["recorded_at"] <= end]
        by_n: dict[str, float] = {}
        for n in sorted({a["n_frontiers"] for a in mine}):
            by_n[str(n)] = float(np.mean([a["latency_s"] for a in mine if a["n_frontiers"] == n]))
        out.append({"started_at": start, "finished_at": end, "answers": len(mine),
                    "mean_s": float(np.mean([a["latency_s"] for a in mine])) if mine else math.nan,
                    "mean_by_frontiers_s": by_n})
    return out


def _drift(answers: list[dict]) -> dict:
    """Mean latency of the first and last quarter of the run, at the most common frontier count."""
    counts: dict[int, int] = {}
    for a in answers:
        counts[a["n_frontiers"]] = counts.get(a["n_frontiers"], 0) + 1
    n = max(counts, key=lambda k: (counts[k], k))
    values = [a["latency_s"] for a in answers if a["n_frontiers"] == n]
    k = max(1, len(values) // 4)
    first, last = float(np.mean(values[:k])), float(np.mean(values[-k:]))
    return {"n_frontiers": n, "answers": len(values), "first_quarter_mean_s": first,
            "last_quarter_mean_s": last, "ratio": last / first if first > 0 else math.nan}


def jitter_from_ratios(ratios) -> tuple[float, bool]:
    """(j, capped): the sim's latency jitter, actual = expected x U[1 - j, 1 + j], from actual/expected.

    U[1 - j, 1 + j] has its 5 % and 95 % quantiles at 1 -+ 0.9 j, so j = (q95 - q5) / 1.8; the
    middle 90 % ignores rare stalls. Capped at 0.95 (Sim2DConfig needs j < 1).
    """
    if len(ratios) == 0:
        return (0.0, False)
    low, high = np.percentile(np.asarray(ratios, dtype=float), [5, 95])
    j = float((high - low) / 1.8)
    return (0.95, True) if j > 0.95 else (j, False)


def _failures(cache_path) -> dict | None:
    """Failed queries over every run in <cache>.runs.jsonl, or None without a run log."""
    log = _runs_log(cache_path)
    if not log.is_file():
        return None
    runs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = sum(r["live_stats"].get("queries", 0) for r in runs)
    errors = sum(r["live_stats"].get("error", 0) for r in runs)
    kinds: dict[str, int] = {}
    for r in runs:
        for key, value in r["live_stats"].items():
            if key.startswith("error_") and value:
                kinds[key[len("error_"):]] = kinds.get(key[len("error_"):], 0) + value
    rate, ci = _rate(errors, queries)
    return {"runs": len(runs), "queries": queries, "errors": errors, "rate": rate, "ci": ci, "kinds": kinds,
            "timeout_s": max((r.get("timeout_s", math.nan) for r in runs), default=math.nan)}


def _coverage(questions, records: dict) -> dict:
    points = sum(q.count for q in questions)
    covered = sum(q.count for q in questions if q.prompt in records)
    distinct = sum(q.prompt in records for q in questions)
    return {"decision_points": points, "covered": covered / points if points else math.nan,
            "distinct": len(questions), "distinct_covered": distinct / len(questions) if questions else math.nan}


def analyse(cache_path, *, compare=(), coverage: dict | None = None) -> dict:
    """Everything the report needs from one model's cache (no Ollama needed).

    compare: caches of other models; each is compared with this one on the
    questions both answered (ValueError if there are none). coverage:
    {label: questions} of new episodes (collect_questions), reported as the
    share of their decision points and distinct questions the cache answers.
    The result's "rows" (one per answer) go to answers.csv. Raises ValueError
    when the cache holds no usable answers.
    """
    answers = _load_answers(cache_path)
    records = {a["prompt"]: a for a in answers}
    first = answers[0]
    summary = {"cache": str(cache_path), "model": first["model"], "model_digest": first["model_digest"],
               "prompt_version": PROMPT_VERSION, "temperature": first["temperature"], "seed": first["seed"],
               "inference_power_w": first["inference_power_w"], "answers": len(answers)}
    summary.update(_describe(answers))
    base, per_frontier = fit_latency([a["n_frontiers"] for a in answers], [a["latency_s"] for a in answers])
    ratios = [a["latency_s"] / (base + per_frontier * a["n_frontiers"]) for a in answers
              if base + per_frontier * a["n_frontiers"] > 0]
    jitter, capped = jitter_from_ratios(ratios)
    summary["fit"] = {"base_s": base, "per_frontier_s": per_frontier, "jitter": jitter, "jitter_capped": capped}
    summary["drift"] = _drift(answers)
    summary["failures"] = _failures(cache_path)
    summary["latency_by_run"] = _latency_by_run(cache_path, answers)
    summary["comparison"] = []
    for path in compare:
        other = _load_answers(path)
        shared = [a for a in other if a["prompt"] in records]
        if not shared:
            raise ValueError(f"{path} shares no question with {cache_path}: record both from the same "
                             "--episodes, --split, --seed, --policy and --battery")
        agree = sum(a["ranking"][0] == records[a["prompt"]]["ranking"][0] for a in shared)
        rate, ci = _rate(agree, len(shared))
        theirs, ours = _describe(shared), _describe([records[a["prompt"]] for a in shared])
        summary["comparison"].append({
            "cache": str(path), "model": other[0]["model"], "model_digest": other[0]["model_digest"],
            "answers": len(other), "shared": len(shared), "top1_agree": agree, "top1_agreement": rate,
            "top1_agreement_ci": ci, "latency": theirs["latency"], "main_latency": ours["latency"],
            "bad_reply_rate": theirs["bad_reply_rate"], "main_bad_reply_rate": ours["bad_reply_rate"],
            "evidence": theirs["evidence"], "main_evidence": ours["evidence"],
            "no_evidence": theirs["no_evidence"], "main_no_evidence": ours["no_evidence"]})
    summary["coverage"] = {label: _coverage(qs, records) for label, qs in (coverage or {}).items()}
    summary["sim_overrides"] = suggest_sim(summary)
    return summary


def suggest_sim(summary: dict, min_answers: int = MIN_ANSWERS_FOR_ACC) -> dict:
    """Sim2DConfig overrides from the measurements: latency model, jitter, call energy and acc_clear.

    acc_clear is the tie-corrected rate of valid clear-cue answers that chose a
    best frontier; it is left out with fewer than min_answers of them. The
    result always loads with Sim2DConfig.from_dict.
    """
    fit = summary["fit"]
    overrides = {"llm_latency_base_s": round(fit["base_s"], 3),
                 "llm_latency_per_frontier_s": round(fit["per_frontier_s"], 3),
                 "llm_latency_jitter": round(fit["jitter"], 3),
                 "llm_call_wh": round(summary["recorded_energy_mean_wh"], 6)}
    clear = summary["evidence"]["clear"]
    if clear["answers"] >= min_answers and math.isfinite(clear["acc"]):
        overrides["acc_clear"] = round(clear["acc"], 3)
    Sim2DConfig.from_dict(overrides)  # raises if a value is out of range
    return overrides


# ------------------------------------------------------------------ report

def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _f(value, digits: int = 3) -> str:
    return "-" if value is None or (isinstance(value, float) and not math.isfinite(value)) \
        else f"{value:.{digits}f}"


def _ci(pair, digits: int = 3) -> str:
    return f"[{_f(pair[0], digits)}, {_f(pair[1], digits)}]"


def markdown(summary: dict) -> str:
    """summary.md: the tables of the report section, with the method in one paragraph."""
    s, cfg = summary, Sim2DConfig()
    lines = [f"# Recorded LLM answers: {s['model']}", "",
             f"{s['answers']} answers in `{s['cache']}`: model `{s['model']}` (digest "
             f"`{str(s['model_digest'] or '')[:12]}`), prompt version `{s['prompt_version']}`, temperature "
             f"{s['temperature']}, seed {s['seed']}. Latency is the wall-clock time of one query on the "
             "machine that ran Ollama, with the model loaded (answered queries only). 95 % CIs: bootstrap "
             "for means, Wilson for rates.", "", "## Latency by number of frontiers", "",
             "| Frontiers | Answers | Mean s [95 % CI] | Std | Median | p95 | Min | Max |",
             "|---|---|---|---|---|---|---|---|"]
    for key, t in s["latency"].items():
        lines.append(f"| {key} | {t['count']} | {_f(t['mean_s'])} {_ci(t['ci_s'])} | {_f(t['std_s'])} | "
                     f"{_f(t['median_s'])} | {_f(t['p95_s'])} | {_f(t['min_s'])} | {_f(t['max_s'])} |")
    fit, drift = s["fit"], s["drift"]
    capped = " (capped)" if fit["jitter_capped"] else ""
    lines += ["", f"Fit: latency = {_f(fit['base_s'])} + {_f(fit['per_frontier_s'])} x frontiers s, "
                  f"jitter {_f(fit['jitter'])}{capped}. Over the run ({drift['answers']} answers with "
                  f"{drift['n_frontiers']} frontiers): first quarter {_f(drift['first_quarter_mean_s'])} s, "
                  f"last quarter {_f(drift['last_quarter_mean_s'])} s (x{_f(drift['ratio'], 2)})."]
    runs = s.get("latency_by_run")
    if runs:
        lines += ["", "Mean latency of each recording run (run log): " + "; ".join(
            f"run {i} (started {r['started_at']}, {r['answers']} answers) {_f(r['mean_s'])} s"
            + (" [" + ", ".join(f"{n} frontiers {_f(m)} s" for n, m in r["mean_by_frontiers_s"].items()) + "]"
               if r["mean_by_frontiers_s"] else "")
            for i, r in enumerate(runs, start=1)) + "."]
    lines += ["", "## Energy per answer", "", "Inference power x mean latency, in mWh.", "",
              "| Frontiers | " + " | ".join(f"{k} W" for k in s["energy_wh"]) + " |",
              "|---|" + "---|" * len(s["energy_wh"])]
    for key in s["latency"]:
        lines.append(f"| {key} | " + " | ".join(_f(e[key] * 1000, 3) for e in s["energy_wh"].values()) + " |")
    failures = s["failures"]
    failed = ("no run log, so failed queries are unknown" if failures is None else
              f"{failures['errors']} of {failures['queries']} queries failed over {failures['runs']} runs "
              f"(rate {_f(failures['rate'])} {_ci(failures['ci'])}; "
              + (", ".join(f"{k} {v}" for k, v in failures["kinds"].items()) or "none")
              + f"; timeout {_f(failures['timeout_s'], 0)} s). Failed queries are asked again on the "
              "next run and have no latency in the cache")
    lines += ["", "## Replies", "",
              f"{s['outcomes']['ok']} valid, {s['outcomes']['bad_reply']} repaired by the parser "
              f"(rate {_f(s['bad_reply_rate'])} {_ci(s['bad_reply_ci'])}); {failed}.",
              "", "## Follows the evidence", "",
              "Valid replies only. Evidence = the team's cue table (core/features.py). Simulated = what "
              f"sim2d's simulated LLM does with acc_clear {cfg.acc_clear} on the same questions; acc = the "
              "rate with ties taken out, the quantity acc_clear sets.", "",
              "| Cue near the best frontier | Answers | Follows | Rate [95 % CI] | acc | Simulated LLM | Chance |",
              "|---|---|---|---|---|---|---|"]
    names = {"clear": "only the target's room type has it", "shared": "several room types have it"}
    for key, e in s["evidence"].items():
        lines.append(f"| {names[key]} | {e['answers']} | {e['follows']} | {_f(e['rate'])} {_ci(e['ci'])} | "
                     f"{_f(e['acc'])} | {_f(e['simulated'])} | {_f(e['chance'])} |")
    nothing = s["no_evidence"]
    lines += ["", f"No related object seen: the answer puts the planner's first frontier first in "
                  f"{nothing['picks_first']} of {nothing['answers']} ({_f(nothing['rate'])} "
                  f"{_ci(nothing['ci'])}; chance {_f(nothing['chance'])}). Prompts that could not be "
                  f"read back: {s['unparsed']}."]
    bias = s.get("position_bias") or {}
    if bias:
        lines += ["", "## Position bias", "",
                  "Valid replies only. The frontiers are listed in the planner's order, nearest first, so the "
                  "last position is the farthest frontier shown. No cue: no frontier has an object related to "
                  "the target; the share of first choices at each position. One clear cue: exactly one "
                  "frontier has an object only the target's room type has; how often that frontier is chosen "
                  "first when it stands at this position. Chance is 1 / frontiers for both.", "",
                  "| Frontiers | Position | No cue: chosen first [95 % CI] | "
                  "One clear cue here: followed [95 % CI] | Chance |", "|---|---|---|---|---|"]
        for key, b in bias.items():
            n = int(key)
            for p in range(n):
                f, c = b["no_cue"]["first_choice"][p], b["one_clear_cue"]["by_position"][p]
                where = " (nearest)" if p == 0 else " (farthest)" if p == n - 1 else ""
                lines.append(f"| {n} | {p}{where} | {f['count']}/{b['no_cue']['answers']} = {_f(f['rate'])} "
                             f"{_ci(f['ci'])} | {c['follows']}/{c['answers']} = {_f(c['rate'])} "
                             f"{_ci(c['ci'])} | {_f(b['chance'])} |")
    if s["comparison"]:
        lines += ["", "## Other models on the same questions", "",
                  f"Each row compares a model with {s['model']} on the questions both answered.", "",
                  "| Model | Shared questions | Same first choice [95 % CI] | Mean latency s (model / "
                  f"{s['model']}) | Repaired | Follows a clear cue |", "|---|---|---|---|---|---|"]
        for c in s["comparison"]:
            lines.append(f"| {c['model']} | {c['shared']} | {_f(c['top1_agreement'])} "
                         f"{_ci(c['top1_agreement_ci'])} | {_f(c['latency']['all']['mean_s'])} / "
                         f"{_f(c['main_latency']['all']['mean_s'])} | {_f(c['bad_reply_rate'])} / "
                         f"{_f(c['main_bad_reply_rate'])} | {_f(c['evidence']['clear']['rate'])} / "
                         f"{_f(c['main_evidence']['clear']['rate'])} |")
    if s["coverage"]:
        lines += ["", "## Coverage of new episodes", "",
                  "| Robot's actions | Decision points | Answered from the cache | Distinct questions | "
                  "Distinct answered |", "|---|---|---|---|---|"]
        for label, c in s["coverage"].items():
            lines.append(f"| {label} | {c['decision_points']} | {_f(c['covered'])} | {c['distinct']} | "
                         f"{_f(c['distinct_covered'])} |")
    lines += ["", "## Suggested sim2d settings", "", "```json", json.dumps(s["sim_overrides"], indent=2),
              "```", "", f"Current sim2d defaults: latency {cfg.llm_latency_base_s} + "
                         f"{cfg.llm_latency_per_frontier_s} x frontiers s, jitter {cfg.llm_latency_jitter}, "
                         f"{cfg.llm_call_wh} Wh per call, acc_clear {cfg.acc_clear}.", ""]
    return "\n".join(lines)


def write_report(summary: dict, out_dir) -> list[Path]:
    """Write summary.json, summary.md, answers.csv and sim_overrides.json to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "summary.json", out / "summary.md", out / "answers.csv", out / "sim_overrides.json"]
    body = {k: v for k, v in summary.items() if k != "rows"}
    paths[0].write_text(json.dumps(_json_safe(body), indent=2) + "\n", encoding="utf-8")
    paths[1].write_text(markdown(summary), encoding="utf-8")
    with open(paths[2], "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["rows"][0]))
        writer.writeheader()
        writer.writerows(summary["rows"])
    paths[3].write_text(json.dumps(summary["sim_overrides"], indent=2) + "\n", encoding="utf-8")
    return paths


# ------------------------------------------------------------------ command line

def _episode_options(parser) -> None:
    parser.add_argument("--episodes", type=int, default=20000, help="sim2d episodes (default 20000)")
    parser.add_argument("--split", choices=sorted(SPLITS), default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=POLICIES, default="random", help="the robot's actions")
    parser.add_argument("--battery", default="medium", help="sim2d battery size (default medium)")


def _questions(args) -> list[Question]:
    return collect_questions(args.episodes, split=args.split, seed=args.seed, policy=args.policy,
                             battery_size=args.battery)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.record_llm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    count = commands.add_parser("questions", help="count the distinct questions (no Ollama)")
    _episode_options(count)
    rec = commands.add_parser("record", help="ask Ollama each question once and save the answers")
    _episode_options(rec)
    rec.add_argument("--model", required=True, help="Ollama model, e.g. llama3.2:3b")
    rec.add_argument("--cache", type=Path, required=True, help="JSONL file to append the answers to")
    rec.add_argument("--limit", type=int, help="record only the first N questions")
    rec.add_argument("--host", default=DEFAULT_HOST)
    rec.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per query")
    rec.add_argument("--power", type=float, default=DEFAULT_INFERENCE_POWER_W,
                     help="inference power in W for energy_wh (default %(default)s)")
    ana = commands.add_parser("analyse", help="tables and sim settings from a cache (no Ollama)")
    ana.add_argument("--cache", type=Path, required=True)
    ana.add_argument("--compare", type=Path, nargs="*", default=[], help="caches of other models")
    ana.add_argument("--coverage-episodes", type=int, default=300,
                     help="validation episodes per battery size and action rule for the coverage table "
                          "(0 = none)")
    ana.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if args.command == "questions":
        questions = _questions(args)
        by_n: dict[int, int] = {}
        for q in questions:
            by_n[q.n] = by_n.get(q.n, 0) + 1
        print(f"{args.episodes} {args.split} episodes, {args.policy} actions, {args.battery} battery")
        print(f"decision points with a choice: {sum(q.count for q in questions)}")
        print(f"distinct questions: {len(questions)}")
        print("by number of frontiers: " + ", ".join(f"{n}: {k}" for n, k in sorted(by_n.items())))
        return 0

    if args.command == "record":
        print(f"collecting questions from {args.episodes} {args.split} episodes ...")
        questions = _questions(args)
        live = make_live(args.model, host=args.host, timeout_s=args.timeout, inference_power_w=args.power)
        about = {"episodes": args.episodes, "split": args.split, "episode_seed": args.seed,
                 "policy": args.policy, "battery_size": args.battery, "limit": args.limit}
        try:
            record(questions, live, args.cache, limit=args.limit, about=about)
        except (ServerError, ValueError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\nstopped: every answer so far is saved; run the same command again to carry on")
            return 130
        return 0

    try:
        for path in [args.cache, *args.compare]:
            _load_answers(path)  # fail fast, before the coverage episodes
        coverage = {} if args.coverage_episodes <= 0 else {
            f"{policy} actions, {size} battery": collect_questions(args.coverage_episodes, split="valid",
                                                                    policy=policy, battery_size=size)
            for policy in POLICIES for size in Sim2DConfig().battery_wh}
        summary = analyse(args.cache, compare=args.compare, coverage=coverage)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    paths = write_report(summary, args.out)
    print(markdown(summary))
    print("wrote " + ", ".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
