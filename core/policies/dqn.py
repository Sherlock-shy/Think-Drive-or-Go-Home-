"""DQN controller, own PyTorch implementation (no SB3)."""
from core.policies.base import Policy


class DQNPolicy(Policy):
    def __init__(self, obs_dim: int = 8, n_actions: int = 4, battery_blind: bool = False):
        self.obs_dim, self.n_actions, self.battery_blind = obs_dim, n_actions, battery_blind

    def act(self, obs):
        raise NotImplementedError
