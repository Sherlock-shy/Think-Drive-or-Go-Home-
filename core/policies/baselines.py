"""Rule-based baselines."""
from core.policies.base import Policy


class NeverAsk(Policy):
    def act(self, obs):
        raise NotImplementedError


class AlwaysAskWait(Policy):
    def act(self, obs):
        raise NotImplementedError


class PeriodicAsk(Policy):
    def __init__(self, every_n: int):
        self.every_n = every_n

    def act(self, obs):
        raise NotImplementedError


class ConfidenceThreshold(Policy):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def act(self, obs):
        raise NotImplementedError


class HandTunedRule(Policy):
    """Tune on TRAINING maps only."""
    def act(self, obs):
        raise NotImplementedError


class AlwaysAskDrive(Policy):
    """RTNav-style: always drive while asking."""
    def act(self, obs):
        raise NotImplementedError
