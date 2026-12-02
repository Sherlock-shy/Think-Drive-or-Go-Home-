"""Pure ask/no-ask decisions; these functions do NOT call an LLM."""
from math import isfinite


def should_ask(policy, step, scores=(), period=3, threshold=0.1):
    """Higher scores are better. Threshold uses absolute top-two score gap.

    Steps are zero-based; periodic asks at 0, period, 2*period ... .
    Threshold asks at gap <= threshold; fewer than two choices means no ask.
    Score units/threshold must be agreed with the integrated controller.
    """
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError('step must be a non-negative integer')
    if policy == 'never':
        return False
    if policy == 'always':
        return True
    if policy == 'periodic':
        if not isinstance(period, int) or isinstance(period, bool) or period < 1:
            raise ValueError('period must be a positive integer')
        return step % period == 0
    if policy == 'threshold':
        values = sorted((float(x) for x in scores), reverse=True)
        if not isfinite(threshold) or threshold < 0 or not all(isfinite(x) for x in values):
            raise ValueError('finite scores and non-negative finite threshold required')
        return len(values) >= 2 and values[0] - values[1] <= threshold
    raise ValueError('unknown policy: ' + str(policy))


from core.policies.base import Policy
from core.types import Action, Observation


def _observation(obs):
    return obs if isinstance(obs, Observation) else Observation.from_array(obs)


class NeverAsk(Policy):
    def act(self, obs):
        return Action.FOLLOW_PLANNER


class AlwaysAskWait(Policy):
    def act(self, obs):
        return Action.ASK_WAIT


class PeriodicAsk(Policy):
    def __init__(self, every_n: int):
        if not isinstance(every_n, int) or isinstance(every_n, bool) or every_n < 1:
            raise ValueError("every_n must be a positive integer")
        self.every_n = every_n
        self.reset()

    def reset(self):
        self.step = 0

    def act(self, obs):
        ask = self.step % self.every_n == 0
        self.step += 1
        return Action.ASK_WAIT if ask else Action.FOLLOW_PLANNER


class ConfidenceThreshold(Policy):
    """Ask when normalized ambiguity >= threshold and a frontier exists."""
    def __init__(self, threshold: float):
        if not isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold

    def act(self, obs):
        obs = _observation(obs)
        if obs.frontier_count > 0 and obs.llm_score_ambiguity >= self.threshold:
            return Action.ASK_WAIT
        return Action.FOLLOW_PLANNER


class HandTunedRule(Policy):
    """Heuristic tuned on training scenarios only: normalized energy margin 0.15, ambiguity 0.75.

    The shared observation has no query energy cost. This heuristic cannot
    certify that an LLM call leaves sufficient return energy.
    """
    battery_margin = 0.15
    ambiguity_threshold = 0.75

    def act(self, obs):
        obs = _observation(obs)
        if obs.battery_frac <= obs.energy_to_dock + self.battery_margin or obs.frontier_count <= 0:
            return Action.RETURN_DOCK
        if obs.llm_score_ambiguity >= self.ambiguity_threshold:
            return Action.ASK_WAIT
        return Action.FOLLOW_PLANNER


class AlwaysAskDrive(Policy):
    def act(self, obs):
        return Action.ASK_DRIVE
