"""Live Ollama ranker (evaluation / Gazebo). temperature=0."""
from core.llm.base import FrontierRanker


class LiveRanker(FrontierRanker):
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model, self.host = model, host

    def rank(self, frontiers, target_object, map_key):
        raise NotImplementedError
