"""DQN controller: our own PyTorch implementation (no Stable-Baselines3).

Ready and tested (tests/test_dqn.py): config, Q-network, replay buffer,
epsilon schedule, action selection, target sync, checkpoints and the Policy
wrapper. Your part: DQNAgent.compute_td_loss and DQNAgent.train_step are
stubs. The test_td_loss_* and test_train_step_* tests skip until you
implement them, then check them.
"""
import copy
import dataclasses
import json
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from core.policies.base import Policy
from core.types import ACTION_SETS, BATTERY_FIELDS, OBS_DIM, OBS_FIELDS, Action, Observation

# Keys of a sampled batch (ReplayBuffer.sample and DQNAgent.sample_batch).
BATCH_KEYS: tuple[str, ...] = ("obs", "actions", "rewards", "next_obs", "terminated", "discounts")
CHECKPOINT_FORMAT = 1


@dataclass
class DQNConfig:
    """DQN hyperparameters. Step counts are env steps (decision points)."""
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    hidden_sizes: tuple[int, ...] = (128, 128)
    double_dqn: bool = True
    huber_delta: float = 1.0
    grad_clip_norm: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    warmup_steps: int = 1_000          # no training until the buffer holds this many
    train_every: int = 1               # env steps between train_step calls
    target_update_every: int = 500     # env steps between hard target syncs
    time_scale_s: float | None = None  # None: gamma per step; else gamma ** (elapsed_s / time_scale_s)
    device: str = "cpu"

    def __post_init__(self):
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        self.device = str(self.device)
        checks = {
            "gamma must be in [0, 1]": 0.0 <= self.gamma <= 1.0,
            "lr must be > 0": self.lr > 0,
            "batch_size must be >= 1": self.batch_size >= 1,
            "hidden_sizes must all be >= 1": all(h >= 1 for h in self.hidden_sizes),
            "huber_delta must be > 0": self.huber_delta > 0,
            "grad_clip_norm must be > 0": self.grad_clip_norm > 0,
            "eps_start and eps_end must be in [0, 1]":
                0.0 <= self.eps_start <= 1.0 and 0.0 <= self.eps_end <= 1.0,
            "eps_decay_steps and warmup_steps must be >= 0":
                self.eps_decay_steps >= 0 and self.warmup_steps >= 0,
            "train_every and target_update_every must be >= 1":
                self.train_every >= 1 and self.target_update_every >= 1,
            "time_scale_s must be None or > 0": self.time_scale_s is None or self.time_scale_s > 0,
            "buffer_size must be >= max(batch_size, warmup_steps), or training never starts":
                self.buffer_size >= max(self.batch_size, self.warmup_steps),
        }
        bad = [msg for msg, ok in checks.items() if not ok]
        if bad:
            raise ValueError("DQNConfig: " + "; ".join(bad))

    def to_dict(self) -> dict:
        """JSON-safe dict (hidden_sizes as a list)."""
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DQNConfig":
        """Inverse of to_dict. Missing keys keep their defaults; unknown keys raise ValueError."""
        unknown = sorted(set(d) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown DQNConfig keys: {unknown}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def feature_indices(battery_blind: bool, obs_dim: int = OBS_DIM) -> np.ndarray:
    """Indices of the observation features the agent sees.

    battery_blind drops BATTERY_FIELDS (the ablation). That only makes sense
    for the task observation, so obs_dim must then be OBS_DIM.
    """
    if not battery_blind:
        return np.arange(obs_dim, dtype=np.int64)
    if obs_dim != OBS_DIM:
        raise ValueError(f"battery_blind needs the {OBS_DIM}-dim task observation, got obs_dim={obs_dim}")
    return np.array([i for i, name in enumerate(OBS_FIELDS) if name not in BATTERY_FIELDS], dtype=np.int64)


def make_features(obs, battery_blind: bool) -> np.ndarray:
    """Env observation vector -> float32 1-D feature vector for the agent (a copy)."""
    if isinstance(obs, Observation):
        obs = obs.to_array()
    x = np.array(obs, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D observation, got shape {x.shape}")
    return x[feature_indices(True, x.shape[0])] if battery_blind else x


class QNetwork(nn.Module):
    """MLP: obs [B, obs_dim] -> Q-values [B, n_actions]. ReLU between layers.

    body holds the hidden layers (empty for a linear Q), head is the last Linear.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(128, 128)):
        super().__init__()
        layers, width = [], obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class ReplayBuffer:
    """Fixed-size circular replay memory in numpy arrays.

    terminated: a true terminal state, so the target does not bootstrap.
    A time-limit truncation is NOT terminal. discount: the bootstrap
    multiplier for this transition (gamma, or gamma ** (elapsed_s / time_scale_s)).
    """

    def __init__(self, capacity: int, obs_dim: int, seed=None):
        if capacity < 1 or obs_dim < 1:
            raise ValueError("capacity and obs_dim must be >= 1")
        self.capacity, self.obs_dim = int(capacity), int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)  # 1.0 = terminal
        self.discounts = np.zeros(self.capacity, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self._next = 0  # slot written by the next add()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, obs, action, reward, next_obs, terminated, discount) -> None:
        """Store one transition, overwriting the oldest when full."""
        obs = np.asarray(obs, dtype=np.float32)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or next_obs.shape != (self.obs_dim,):
            raise ValueError(f"obs and next_obs must have shape ({self.obs_dim},), "
                             f"got {obs.shape} and {next_obs.shape}")
        if not 0.0 <= discount <= 1.0:
            raise ValueError(f"discount must be in [0, 1], got {discount}")
        i = self._next
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = 1.0 if terminated else 0.0
        self.discounts[i] = float(discount)
        self._next = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        """Uniform sample with replacement. Keys: BATCH_KEYS.

        obs, next_obs [B, D] float32; actions [B] int64; rewards, terminated,
        discounts [B] float32.
        """
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        idx = self.rng.integers(0, self._size, size=int(batch_size))
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
            "discounts": self.discounts[idx],
        }


@dataclass(frozen=True)
class EpsilonSchedule:
    """Linear from start to end over decay_steps, then flat at end."""
    start: float
    end: float
    decay_steps: int

    def value(self, step: int) -> float:
        if self.decay_steps <= 0 or step >= self.decay_steps:
            return float(self.end)
        frac = max(step, 0) / self.decay_steps
        return float(self.start + frac * (self.end - self.start))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, PurePath):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON-serialisable")


class DQNAgent:
    """DQN agent (double DQN by default) with replay and a hard-synced target net.

    Training loop: act -> env.step -> observe; train_step() every
    cfg.train_every env steps once ready_to_train(); sync_target() every
    cfg.target_update_every env steps.
    """

    def __init__(self, obs_dim: int, n_actions: int, config: DQNConfig | dict | None = None,
                 seed: int | None = None):
        if obs_dim < 1 or n_actions < 1:
            raise ValueError("obs_dim and n_actions must be >= 1")
        if isinstance(config, dict):
            config = DQNConfig.from_dict(config)
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.cfg = dataclasses.replace(config) if config is not None else DQNConfig()
        self.device = torch.device(self.cfg.device)
        self.seed = None if seed is None else int(seed)
        act_seed, buffer_seed = np.random.SeedSequence(self.seed).spawn(2)
        self.rng = np.random.default_rng(act_seed)
        if self.seed is None:
            online = QNetwork(self.obs_dim, self.n_actions, self.cfg.hidden_sizes)
        else:
            with torch.random.fork_rng(devices=[]):  # seeded init, global torch RNG untouched
                torch.manual_seed(self.seed)
                online = QNetwork(self.obs_dim, self.n_actions, self.cfg.hidden_sizes)
        self.online = online.to(self.device)
        self.target = copy.deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.cfg.lr)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, self.obs_dim, seed=buffer_seed)
        self.epsilon = EpsilonSchedule(self.cfg.eps_start, self.cfg.eps_end, self.cfg.eps_decay_steps)
        self.steps = 0    # transitions observed (env steps)
        self.updates = 0  # gradient updates done
        self.metadata: dict = {}  # saved with checkpoints; must be JSON-serialisable

    def discount(self, elapsed_s: float | None = None) -> float:
        """Bootstrap multiplier for one step: gamma, or gamma ** (elapsed_s / time_scale_s)."""
        if self.cfg.time_scale_s is None:
            return float(self.cfg.gamma)
        if elapsed_s is None or elapsed_s < 0:
            raise ValueError(f"time_scale_s is set, so discount() needs elapsed_s >= 0, got {elapsed_s}")
        return float(self.cfg.gamma ** (float(elapsed_s) / self.cfg.time_scale_s))

    def q_values(self, obs) -> np.ndarray:
        """Online-net Q-values for one feature vector, shape [n_actions]."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if tuple(x.shape) != (self.obs_dim,):
            raise ValueError(f"expected {self.obs_dim} features, got shape {tuple(x.shape)}")
        with torch.no_grad():
            return self.online(x.unsqueeze(0))[0].cpu().numpy()

    def act(self, obs, explore: bool = True) -> int:
        """Epsilon-greedy action index, epsilon = epsilon.value(steps).

        Greedy when explore is False. Ties go to the lowest index.
        """
        if explore and self.rng.random() < self.epsilon.value(self.steps):
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(obs)))

    def observe(self, obs, action, reward, next_obs, terminated, discount) -> None:
        """Store one transition (see ReplayBuffer), then steps += 1."""
        if not 0 <= int(action) < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}")
        self.buffer.add(obs, action, reward, next_obs, terminated, discount)
        self.steps += 1

    def ready_to_train(self) -> bool:
        return len(self.buffer) >= max(self.cfg.batch_size, self.cfg.warmup_steps)

    def sample_batch(self) -> dict[str, torch.Tensor]:
        """cfg.batch_size transitions as tensors on self.device (keys and dtypes as ReplayBuffer.sample)."""
        batch = self.buffer.sample(self.cfg.batch_size)
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}

    def compute_td_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """TD loss on one batch from sample_batch().

        - prediction: Q_online(s)[a], with s = batch["obs"], a = batch["actions"].
        - target: r + discount * (1 - terminated) * Q_next, with no gradient
          through the target. Use the stored per-transition batch["discounts"],
          not cfg.gamma. s' = batch["next_obs"].
        - Q_next: max over a' of Q_target(s')[a'] for plain DQN, or
          Q_target(s')[argmax over a' of Q_online(s')[a']] when cfg.double_dqn.
        - loss: Huber with delta = cfg.huber_delta, mean over the batch. With
          e = prediction - target: 0.5 * e**2 if |e| <= delta, else
          delta * (|e| - 0.5 * delta). (Smooth L1 with beta = delta is the
          same only when delta = 1.)
        Returns a 0-dim tensor whose gradient reaches self.online only.
        """
        scores = self.online(batch["obs"])
        actions = batch["actions"]
        prediction = scores.gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_scores = self.target(batch["next_obs"])
            if self.cfg.double_dqn:
                next_online = self.online(batch["next_obs"])
                columns = next_online.argmax(dim=1)
                q_next = next_scores.gather(1, columns.unsqueeze(1)).squeeze(1)
            else:
                q_next = next_scores.max(dim=1).values
            
            target = batch["rewards"] + batch["discounts"]*(1 - batch["terminated"])*q_next
        
        loss = F.huber_loss(prediction, target, delta=self.cfg.huber_delta)
        return loss

    def train_step(self) -> float:
        """One gradient update.

        sample_batch() -> compute_td_loss -> optimizer.zero_grad() ->
        backward() -> clip the grad norm of the online params to
        cfg.grad_clip_norm -> optimizer.step(); then self.updates += 1.
        Returns the loss as a Python float. Must not touch self.target (the
        training loop calls sync_target()) or self.steps.
        """
        

    def sync_target(self) -> None:
        """Hard copy: target <- online."""
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path) -> None:
        """Save networks, optimizer, counters, config and metadata (not the replay buffer)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            metadata = json.loads(json.dumps(self.metadata, default=_json_default))
        except TypeError as e:
            raise TypeError(f"agent.metadata must be JSON-serialisable: {e}") from e
        torch.save({
            "format": CHECKPOINT_FORMAT,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "seed": self.seed,
            "config": self.cfg.to_dict(),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "metadata": metadata,
        }, path)

    @classmethod
    def load(cls, path, device=None) -> "DQNAgent":
        """Load a checkpoint written by save().

        device overrides the saved cfg.device. With device=None, a checkpoint
        saved on CUDA loads on the CPU (with a warning) if CUDA is not available.
        """
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path} is not a DQNAgent checkpoint (format {CHECKPOINT_FORMAT})")
        cfg = DQNConfig.from_dict(ckpt["config"])
        if device is not None:
            cfg.device = str(device)
        elif torch.device(cfg.device).type == "cuda" and not torch.cuda.is_available():
            warnings.warn(f"{path} was saved on {cfg.device}, but CUDA is not available: loading on cpu")
            cfg.device = "cpu"
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], cfg, seed=ckpt["seed"])
        agent.online.load_state_dict(ckpt["online"])
        agent.target.load_state_dict(ckpt["target"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        agent.steps, agent.updates = int(ckpt["steps"]), int(ckpt["updates"])
        agent.metadata = dict(ckpt["metadata"])
        return agent


class DQNPolicy(Policy):
    """Greedy trained agent behind the Policy interface used by the baselines."""

    def __init__(self, agent: DQNAgent, n_actions: int | None = None, battery_blind: bool = False):
        n_actions = agent.n_actions if n_actions is None else int(n_actions)
        if n_actions != agent.n_actions:
            raise ValueError(f"n_actions={n_actions} but the agent has {agent.n_actions} actions")
        if n_actions not in ACTION_SETS:
            raise ValueError(f"no action set for {n_actions} actions (have {sorted(ACTION_SETS)})")
        n_features = len(feature_indices(battery_blind))
        if n_features != agent.obs_dim:
            raise ValueError(f"battery_blind={battery_blind} gives {n_features} features, "
                             f"but the agent expects {agent.obs_dim}")
        self.agent, self.n_actions, self.battery_blind = agent, n_actions, bool(battery_blind)
        self.actions = ACTION_SETS[n_actions]

    def act(self, obs: Observation) -> Action:
        x = make_features(obs.to_array() if isinstance(obs, Observation) else obs, self.battery_blind)
        return self.actions[self.agent.act(x, explore=False)]

    @classmethod
    def from_checkpoint(cls, path, battery_blind: bool | None = None, device=None) -> "DQNPolicy":
        """Load an agent; battery_blind and n_actions come from agent.metadata when not given.

        device as in DQNAgent.load: None keeps the saved device, or uses the
        CPU when that is CUDA and this machine has none.
        """
        agent = DQNAgent.load(path, device=device)
        meta = agent.metadata
        if battery_blind is None:
            # Older checkpoints without the key: infer from the feature count.
            battery_blind = meta.get("battery_blind", agent.obs_dim == OBS_DIM - len(BATTERY_FIELDS))
        return cls(agent, n_actions=meta.get("n_actions"), battery_blind=battery_blind)
