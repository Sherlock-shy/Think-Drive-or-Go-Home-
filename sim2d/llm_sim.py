"""Simulated LLM frontier ranker, the training stand-in while core/llm/recorded.py is a stub.

SimulatedRanker sees exactly what the live prompt sees (core/llm/prompt.py):
the target name and, for each shown frontier, the names of the objects already
seen near it. It never sees coordinates, sizes or the true map, so it can never
know more than the evidence. It follows the evidence through the fixed table
in core.features, with an accuracy that falls from acc_clear (one clear cue) to
chance (no evidence) as the same score_ambiguity the policy sees rises.

Every answer carries a latency and an energy; the env charges both (the call
with Battery.drain_llm_call, plus idling or driving during the latency).
"""
from __future__ import annotations

import numpy as np

from core.features import expected_latency_s, frontier_scores, score_ambiguity
from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.prompt import normalise_label, observed_objects
from core.types import Frontier


def prompt_key(frontiers: list[Frontier], target_object: str) -> str:
    """map_key from the prompt's content: 'mug|fridge,sink|none|lamp'.

    The same prompt always gives the same key, so a RecordedRanker built from
    sim prompts could be injected later with TDGHEnv(..., ranker=...).
    """
    parts = [",".join(observed_objects(f)) or "none" for f in frontiers]
    return "|".join([normalise_label(target_object)] + parts)


class SimulatedRanker(FrontierRanker):
    """Follows the evidence: best-scoring frontier with probability acc, else a random other one.

    acc = acc_clear + (acc_ambiguous - acc_clear) * ambiguity, where
    acc_ambiguous None means chance (1 / number of frontiers shown). The env
    sets .rng to its own np_random at every reset, so answers are
    deterministic per seed and action sequence.
    """

    def __init__(self, acc_clear: float = 0.95, acc_ambiguous: float | None = None,
                 energy_wh: float = 0.05, latency_base_s: float = 6.0,
                 latency_per_frontier_s: float = 1.0, latency_jitter: float = 0.25,
                 latency_max_s: float = 30.0, rng: np.random.Generator | None = None):
        if not 0.0 <= acc_clear <= 1.0 or not (acc_ambiguous is None or 0.0 <= acc_ambiguous <= 1.0):
            raise ValueError("accuracies must be in [0, 1]")
        if not 0.0 <= latency_jitter < 1.0:
            raise ValueError("latency_jitter must be in [0, 1)")
        self.acc_clear, self.acc_ambiguous = float(acc_clear), acc_ambiguous
        self.energy_wh = float(energy_wh)
        self.latency_base_s = float(latency_base_s)
        self.latency_per_frontier_s = float(latency_per_frontier_s)
        self.latency_jitter, self.latency_max_s = float(latency_jitter), float(latency_max_s)
        self.rng = rng if rng is not None else np.random.default_rng()

    @classmethod
    def from_config(cls, cfg) -> "SimulatedRanker":
        return cls(acc_clear=cfg.acc_clear, acc_ambiguous=cfg.acc_ambiguous, energy_wh=cfg.llm_call_wh,
                   latency_base_s=cfg.llm_latency_base_s,
                   latency_per_frontier_s=cfg.llm_latency_per_frontier_s,
                   latency_jitter=cfg.llm_latency_jitter, latency_max_s=cfg.llm_latency_max_s)

    def expected_latency(self, n_shown: int) -> float:
        return expected_latency_s(n_shown, self.latency_base_s, self.latency_per_frontier_s,
                                  self.latency_max_s)

    def rank(self, frontiers: list[Frontier], target_object: str, map_key: str = "") -> LLMAnswer:
        frontiers = list(frontiers)
        n = len(frontiers)
        if n < 2:  # nothing to decide: no query, no time, no energy (as core/llm/live.py)
            return LLMAnswer(list(range(n)), 0.0, 0.0)
        rng = self.rng
        scores = frontier_scores(frontiers, target_object)
        ambiguity = score_ambiguity(scores)
        acc_ambiguous = 1.0 / n if self.acc_ambiguous is None else self.acc_ambiguous
        acc = self.acc_clear + (acc_ambiguous - self.acc_clear) * ambiguity
        top = max(scores)
        tied = [i for i, s in enumerate(scores) if s == top]
        best = tied[int(rng.integers(len(tied)))]
        if rng.random() >= acc:
            others = [i for i in range(n) if i != best]
            best = others[int(rng.integers(len(others)))]
        ranking = [best] + [i for i in range(n) if i != best]  # the rest in planner order
        jitter = rng.uniform(1.0 - self.latency_jitter, 1.0 + self.latency_jitter)
        latency = min(self.expected_latency(n) * jitter, self.latency_max_s)
        return LLMAnswer(ranking, float(latency), self.energy_wh)


class ForcedRanker(FrontierRanker):
    """Test ranker: always the same answer. Records every call in .calls.

    ranking None means the planner's order. A ranking longer than the
    frontiers shown is cut to the indices that exist.
    """

    def __init__(self, ranking: list[int] | None = None, latency_s: float = 10.0,
                 energy_wh: float = 0.05):
        self.ranking = None if ranking is None else [int(i) for i in ranking]
        self.latency_s, self.energy_wh = float(latency_s), float(energy_wh)
        self.calls: list[tuple[list[Frontier], str, str]] = []

    def rank(self, frontiers, target_object, map_key=""):
        frontiers = list(frontiers)
        self.calls.append((frontiers, target_object, map_key))
        n = len(frontiers)
        if self.ranking is None:
            ranking = list(range(n))
        else:
            ranking = [i for i in self.ranking if i < n]
            ranking += [i for i in range(n) if i not in ranking]
        return LLMAnswer(ranking, self.latency_s, self.energy_wh)
