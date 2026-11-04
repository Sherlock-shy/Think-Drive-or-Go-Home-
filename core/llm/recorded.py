"""Recorded-answer ranker (training). Cache keyed by map state."""
from core.llm.base import FrontierRanker


class RecordedRanker(FrontierRanker):
    def __init__(self, cache_path: str):
        self.cache_path = cache_path

    def rank(self, frontiers, target_object, map_key):
        raise NotImplementedError
