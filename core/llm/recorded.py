"""Recorded LLM answers: replay them in training, and record them from a live model.

Training runs thousands of episodes, far too many to ask a live model every
time. So each distinct question is asked once, live, and the answer is saved:

    RecordingRanker(LiveRanker(model), path)   asks the live model the first
        time it sees a prompt and appends the answer to a JSONL cache file;
        later calls with the same prompt are answered from the file. It can be
        stopped and restarted at any time (the file is only ever appended to).
    RecordedRanker(path)                        replays the cache with no
        server: the same prompt gets the same ranking, latency and energy the
        live model gave when it was recorded.

The key is the prompt itself (core/llm/prompt.py) under the current
PROMPT_VERSION. The prompt holds everything the model is shown and nothing
else: the target name and the objects seen near each frontier, with the labels
normalised and sorted. So two map states that look the same to the model share
one answer, and an answer recorded with another prompt wording is never reused.
map_key is stored only as a note.

Each cache line is one JSON object with RECORD_FIELDS: the question
(prompt_version, prompt, n_frontiers), the answer (ranking, latency_s,
energy_wh, outcome, raw_reply) and how it was made (model, model_digest,
temperature, seed, inference_power_w, map_key, recorded_at).

A prompt that is not in the cache (a miss) never stops training: the answer is
the planner's order, charged the mean latency and energy of the recorded
answers with the same number of frontiers (else of all recorded answers), so a
miss is neither free nor a help. Misses are counted in .stats; pass
on_miss="error" to raise instead, for example in an evaluation that must use
recorded answers only.

Pure Python, no ROS imports.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.prompt import PROMPT_VERSION, build_prompt, fallback_ranking, normalise_label

LOG = logging.getLogger(__name__)

RECORD_FIELDS = ("prompt_version", "prompt", "n_frontiers", "ranking", "latency_s",
                 "energy_wh", "outcome", "raw_reply", "model", "model_digest", "temperature",
                 "seed", "inference_power_w", "map_key", "recorded_at")
REPLAY_STATS = ("hits", "misses", "skipped")
RECORD_STATS = ("recorded", "cached", "not_recorded", "skipped")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_record(record) -> None:
    """Raise ValueError if record is not a usable cache entry."""
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")
    missing = [name for name in RECORD_FIELDS if name not in record]
    if missing:
        raise ValueError(f"missing fields {missing}")
    for name in ("prompt_version", "prompt", "outcome", "raw_reply", "model", "map_key",
                 "recorded_at"):
        if not isinstance(record[name], str):
            raise ValueError(f"{name} must be a string")
    if not record["prompt"]:
        raise ValueError("prompt is empty")
    n = record["n_frontiers"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("n_frontiers must be an integer >= 2")
    ranking = record["ranking"]
    if (not isinstance(ranking, list) or any(type(i) is not int for i in ranking)
            or sorted(ranking) != list(range(n))):
        raise ValueError(f"ranking must list every index 0..{n - 1} once")
    for name in ("latency_s", "energy_wh"):
        if not _number(record[name]) or record[name] < 0:
            raise ValueError(f"{name} must be a finite number >= 0")


def load_cache(path) -> tuple[dict[str, dict], dict[str, int]]:
    """Read a cache file: ({prompt: record} for PROMPT_VERSION, counts).

    A missing file is an empty cache. A line that is not a valid record raises
    ValueError naming the line, because a damaged cache would silently change
    results. Records from another prompt version are skipped and counted; if a
    prompt appears twice, the first record is used and the repeat counted.
    """
    records: dict[str, dict] = {}
    counts = {"other_version": 0, "duplicates": 0}
    path = Path(path)
    if not path.exists():
        return records, counts
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                check_record(record)
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: {error}") from None
            if record["prompt_version"] != PROMPT_VERSION:
                counts["other_version"] += 1
            elif record["prompt"] in records:
                counts["duplicates"] += 1
            else:
                records[record["prompt"]] = record
    if counts["other_version"]:
        LOG.warning("%s: skipped %d answers recorded with another prompt version (current %s)",
                    path, counts["other_version"], PROMPT_VERSION)
    return records, counts


def _question(frontiers, target_object):
    """(frontiers as a list, prompt or None when fewer than two frontiers)."""
    frontiers = list(frontiers)
    if not normalise_label(target_object):
        raise ValueError("target_object is empty")
    return frontiers, (build_prompt(frontiers, target_object) if len(frontiers) >= 2 else None)


def _answer(record: dict) -> LLMAnswer:
    return LLMAnswer(ranking=list(record["ranking"]), latency_s=float(record["latency_s"]),
                     energy_wh=float(record["energy_wh"]))


class RecordedRanker(FrontierRanker):
    """Replays recorded answers. See the module docstring for keys and misses.

    .stats counts hits, misses and skipped calls (fewer than two frontiers, so
    nothing to ask, at no cost, as LiveRanker). .counts holds what load_cache
    skipped. Safe to call from several threads.
    """

    def __init__(self, cache_path, *, on_miss: str = "fallback"):
        if on_miss not in ("fallback", "error"):
            raise ValueError("on_miss must be 'fallback' or 'error'")
        self.cache_path = Path(cache_path)
        self.on_miss = on_miss
        self.records, self.counts = load_cache(self.cache_path)
        self._miss_cost = self._mean_costs(self.records.values())
        self._lock = threading.Lock()
        self.stats = dict.fromkeys(REPLAY_STATS, 0)

    @staticmethod
    def _mean_costs(records) -> dict:
        """{n_frontiers or None (all): (mean latency_s, mean energy_wh)}."""
        groups: dict = {}
        for record in records:
            for key in (record["n_frontiers"], None):
                groups.setdefault(key, []).append((record["latency_s"], record["energy_wh"]))
        return {key: (sum(v[0] for v in values) / len(values),
                      sum(v[1] for v in values) / len(values))
                for key, values in groups.items()}

    def rank(self, frontiers, target_object, map_key="") -> LLMAnswer:
        frontiers, prompt = _question(frontiers, target_object)
        n = len(frontiers)
        if prompt is None:
            self._count("skipped")
            return LLMAnswer(fallback_ranking(n), 0.0, 0.0)
        record = self.records.get(prompt)
        if record is not None:
            self._count("hits")
            return _answer(record)
        if self.on_miss == "error":
            raise KeyError(f"no recorded answer for this prompt [key={map_key}]")
        if self._count("misses") == 1:
            LOG.warning("first prompt with no recorded answer [key=%s]; the planner's order is "
                        "used and misses are counted in .stats", map_key)
        latency, energy = self._miss_cost.get(n, self._miss_cost.get(None, (0.0, 0.0)))
        return LLMAnswer(fallback_ranking(n), latency, energy)

    def _count(self, name: str) -> int:
        with self._lock:
            self.stats[name] += 1
            return self.stats[name]


class RecordingRanker(FrontierRanker):
    """Answers from the cache when it can, else asks `ranker` live and records the answer.

    ranker is a LiveRanker (or anything with the same rank(), .last QueryRecord
    and model settings). Answers from a failed query (outcome "error": timeout,
    no server, ...) are returned but not recorded, so a later run asks again.
    model_digest None means ask the server once, on the first recording.
    Calls are serialised, so it is safe but not faster with several threads.
    """

    def __init__(self, ranker, cache_path, *, model_digest: str | None = None):
        self.ranker = ranker
        self.cache_path = Path(cache_path)
        self.records, self.counts = load_cache(self.cache_path)
        self.model_digest = model_digest
        self._lock = threading.Lock()
        self.stats = dict.fromkeys(RECORD_STATS, 0)

    def rank(self, frontiers, target_object, map_key="") -> LLMAnswer:
        frontiers, prompt = _question(frontiers, target_object)
        with self._lock:
            if prompt is None:
                self.stats["skipped"] += 1
                return LLMAnswer(fallback_ranking(len(frontiers)), 0.0, 0.0)
            record = self.records.get(prompt)
            if record is not None:
                self.stats["cached"] += 1
                return _answer(record)
            answer = self.ranker.rank(frontiers, target_object, map_key)
            query = getattr(self.ranker, "last", None)
            if query is None or query.outcome == "error" or query.prompt != prompt:
                self.stats["not_recorded"] += 1
                return answer
            record = self._record(prompt, len(frontiers), answer, query, map_key)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            self.records[prompt] = record
            self.stats["recorded"] += 1
            return answer

    def _record(self, prompt, n, answer, query, map_key) -> dict:
        if self.model_digest is None and hasattr(self.ranker, "model_digest"):
            self.model_digest = self.ranker.model_digest() or ""
        record = {
            "prompt_version": PROMPT_VERSION, "prompt": prompt, "n_frontiers": n,
            "ranking": list(answer.ranking), "latency_s": float(answer.latency_s),
            "energy_wh": float(answer.energy_wh), "outcome": query.outcome,
            "raw_reply": query.raw_reply,
            "model": str(getattr(self.ranker, "model", "")),
            "model_digest": self.model_digest or "",
            "temperature": getattr(self.ranker, "temperature", None),
            "seed": getattr(self.ranker, "seed", None),
            "inference_power_w": getattr(self.ranker, "inference_power_w", None),
            "map_key": str(map_key),
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        check_record(record)
        return record
