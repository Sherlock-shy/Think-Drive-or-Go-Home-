"""Gymnasium env on occupancy-grid floor plans; one step = one decision point."""
import gymnasium as gym


class TDGHEnv(gym.Env):
    def __init__(self, map_path, battery_params, ranker, shield, n_actions: int = 4, seed=None):
        raise NotImplementedError

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError

    def step(self, action):
        """info should include: shield_intervened, llm_calls, wasted_distance, failure_cause."""
        raise NotImplementedError
