"""Gymnasium env on occupancy-grid floor plans; one step = one decision point."""
import gymnasium as gym


class TDGHEnv(gym.Env):
    def __init__(self, map_path, battery_params, ranker, shield, n_actions: int = 4, seed=None):
        raise NotImplementedError

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError

    def step(self, action):
        """Return (obs, reward, terminated, truncated, info).

        obs: float32 vector in core.types.OBS_FIELDS order. info: core.types.StepInfo keys.
        reward: from core.reward (step_reward every step, terminal_reward on the last one).
        """
        raise NotImplementedError
