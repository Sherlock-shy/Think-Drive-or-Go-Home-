"""Training run configuration (TrainConfig) and its JSON loader.

A config file is a JSON object with TrainConfig keys, plus nested "dqn"
(DQNConfig fields), "mock" (MockEnvConfig overrides) and "sim" (Sim2DConfig
overrides, for env "tdgh"). Unknown keys raise ValueError at every level. See
experiments/configs/ for examples. A tdgh run's config.json holds every
Sim2DConfig field (resolve_sim), not only the overrides.
"""
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from core.policies.dqn import DQNConfig
from core.types import ACTION_SETS
from experiments.mock_env import MockEnvConfig
from sim2d.config import MIXED, Sim2DConfig

ENV_NAMES: tuple[str, ...] = ("mock", "cartpole", "tdgh")
TASK_ENVS: tuple[str, ...] = ("mock", "tdgh")  # envs with the 8-feature task observation


@dataclass
class TrainConfig:
    """One training run. Episode counts are episodes; DQN step counts are env steps."""
    env: str = "mock"                 # "mock" | "cartpole" | "tdgh"
    episodes: int = 3000
    seed: int = 0
    battery_size: str = "medium"      # task envs only; one size per run (not "mixed")
    battery_blind: bool = False       # ablation: drop the battery features (task envs only)
    n_actions: int = 4                # 3 or 4 (task envs; CartPole uses its own 2)
    eval_every: int = 250             # episodes between greedy evals; 0 = off
    eval_episodes: int = 50           # per eval, and for the final eval; 0 = no evals
    checkpoint_every: int = 1000      # episodes between checkpoints; 0 = final only
    solved_mean_return: float | None = None  # stop early when a greedy eval reaches it
    dqn: DQNConfig = field(default_factory=DQNConfig)
    mock: dict = field(default_factory=dict)  # MockEnvConfig overrides
    sim: dict = field(default_factory=dict)   # Sim2DConfig overrides (env "tdgh")

    def __post_init__(self):
        if isinstance(self.dqn, dict):
            self.dqn = DQNConfig.from_dict(self.dqn)
        if not isinstance(self.dqn, DQNConfig):
            raise ValueError("dqn must be a DQNConfig or a dict of its fields")
        if not isinstance(self.mock, dict):
            raise ValueError("mock must be a dict of MockEnvConfig overrides")
        if not isinstance(self.sim, dict):
            raise ValueError("sim must be a dict of Sim2DConfig overrides")
        self.mock = dict(self.mock)
        self.sim = dict(self.sim)
        for name in ("episodes", "seed", "n_actions", "eval_every", "eval_episodes",
                     "checkpoint_every"):
            setattr(self, name, int(getattr(self, name)))
        self.battery_blind = bool(self.battery_blind)
        if self.solved_mean_return is not None:
            self.solved_mean_return = float(self.solved_mean_return)

        checks = [
            (self.env in ENV_NAMES, f"env must be one of {ENV_NAMES}, got {self.env!r}"),
            (self.episodes >= 1, "episodes must be >= 1"),
            (self.seed >= 0, "seed must be >= 0"),
            (self.n_actions in ACTION_SETS, f"n_actions must be one of {sorted(ACTION_SETS)}"),
            (min(self.eval_every, self.eval_episodes, self.checkpoint_every) >= 0,
             "eval_every, eval_episodes and checkpoint_every must be >= 0"),
            (self.eval_every == 0 or self.eval_episodes >= 1,
             "eval_every > 0 needs eval_episodes >= 1"),
            (self.solved_mean_return is None or self.eval_every > 0,
             "solved_mean_return needs eval_every > 0 (it is checked at each eval)"),
            (not self.battery_blind or self.env in TASK_ENVS,
             f"battery_blind needs a task env {TASK_ENVS}, not {self.env!r}"),
            (self.dqn.time_scale_s is None or self.env in TASK_ENVS,
             f"dqn.time_scale_s needs an env that reports elapsed_s {TASK_ENVS}"),
            ("battery_size" not in self.mock,
             "set battery_size at the top level of the config, not in mock"),
            ("battery_size" not in self.sim,
             "set battery_size at the top level of the config, not in sim"),
        ]
        bad = [msg for ok, msg in checks if not ok]
        if bad:
            raise ValueError("TrainConfig: " + "; ".join(bad))
        mock_cfg = MockEnvConfig.from_dict(self.mock)  # unknown or bad keys raise ValueError
        if self.env == "mock" and self.battery_size not in mock_cfg.battery_wh:
            raise ValueError(f"TrainConfig: battery_size {self.battery_size!r} is not one of "
                             f"{sorted(mock_cfg.battery_wh)}")
        sim_cfg = Sim2DConfig.from_dict(self.sim)  # unknown or bad keys raise ValueError
        if self.env == "tdgh" and self.battery_size == MIXED:
            raise ValueError(
                f"TrainConfig: battery_size {MIXED!r} is for evaluation only. The observation divides "
                "energy by the capacity, so a policy trained on mixed sizes cannot tell them apart: the "
                "same observation is shielded on a small battery and allowed on a large one. Train one "
                f"run per size ({', '.join(sim_cfg.battery_wh)}).")
        if self.env == "tdgh" and self.battery_size not in sim_cfg.battery_wh:
            raise ValueError(f"TrainConfig: battery_size {self.battery_size!r} is not one of "
                             f"{sorted(sim_cfg.battery_wh)}")


def resolve_sim(overrides: dict) -> dict:
    """Every Sim2DConfig field, with these overrides applied, as plain JSON values.

    A tdgh run records this instead of the overrides alone: the defaults in
    sim2d/config.py are provisional (calibration and the team's LLM
    measurements change them), so a checkpoint must keep the exact world it
    was trained in. experiments/evaluate.py rebuilds that world from it.
    battery_size is left out: a run sets it at the top level of its config.
    """
    resolved = Sim2DConfig.from_dict(overrides).to_dict()
    del resolved["battery_size"]
    return json.loads(json.dumps(resolved))


def config_to_dict(cfg: TrainConfig) -> dict:
    """JSON-safe dict; load_config / config_from_dict read it back."""
    d = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
    d["dqn"] = cfg.dqn.to_dict()
    d["mock"] = json.loads(json.dumps(cfg.mock))
    d["sim"] = json.loads(json.dumps(cfg.sim))
    return d


def config_from_dict(d: dict) -> TrainConfig:
    """Build a TrainConfig from a dict like config_to_dict gives. Unknown keys raise ValueError."""
    if not isinstance(d, dict):
        raise ValueError(f"a config must be a JSON object, got {type(d).__name__}")
    unknown = sorted(set(d) - {f.name for f in dataclasses.fields(TrainConfig)})
    if unknown:
        raise ValueError(f"unknown TrainConfig keys: {unknown}")
    return TrainConfig(**d)


def merge_overrides(base: dict, overrides: dict | None) -> dict:
    """Top-level keys replace; "dqn", "mock" and "sim" dicts are merged one level deep."""
    out = dict(base)
    for key, value in (overrides or {}).items():
        if key in ("dqn", "mock", "sim") and isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def load_config(path=None, overrides: dict | None = None) -> TrainConfig:
    """TrainConfig from a JSON file (or the defaults when path is None), then overrides.

    Example: load_config("experiments/configs/dqn_mock.json", {"seed": 3, "dqn": {"device": "cuda"}})
    """
    data = {}
    if path is not None:
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"{path} must hold a JSON object")
    return config_from_dict(merge_overrides(data, overrides))
