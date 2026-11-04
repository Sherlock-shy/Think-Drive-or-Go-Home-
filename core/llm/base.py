"""LLM frontier-ranker interface."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from core.types import Frontier


@dataclass
class LLMAnswer:
    ranking: list   # frontier indices, best first
    latency_s: float  # measured
    energy_wh: float  # measured


class FrontierRanker(ABC):
    @abstractmethod
    def rank(self, frontiers: list[Frontier], target_object: str, map_key: str) -> LLMAnswer:
        ...
