"""Controller interface shared by baselines and DQN."""
from abc import ABC, abstractmethod

from core.types import Action, Observation


class Policy(ABC):
    @abstractmethod
    def act(self, obs: Observation) -> Action:
        ...

    def reset(self) -> None:
        pass
