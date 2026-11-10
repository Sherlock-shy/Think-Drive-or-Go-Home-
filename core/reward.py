"""Episode outcomes and rewards for the decision-level controller.

The 2D simulator and the mock env both call these functions, so the reward is
defined in one place. The RL side owns the values.

Required ordering (enforced by check_ordering):
    success > home without object > shield intervention > battery dead / collision / timeout
The shield penalty must stay above every real-failure penalty, or the agent
learns to fail before the shield can fire. Keep the per-step costs small, so
the ordering also holds for whole episodes.

Training rule for the shield: an intervention ends the episode with
Outcome.SHIELD, whether or not the object was found. Otherwise "shield fires,
then the robot finishes" (+10 - 5 = +5) would beat "home without object" and
break the ordering. In evaluation a shield intervention counts as a failure.
The shield can only save a robot that can still reach the dock. If the
reserve check fires when the dock is already out of reach, the episode ends
with Outcome.BATTERY_DEAD instead (not counted as an intervention), so
getting stranded never beats a battery failure.

Every Outcome is terminal: the step that reports info["outcome"] returns
terminated=True and truncated=False, so its terminal reward is not
bootstrapped. Use truncated only for limits that add no terminal reward.
"""
from dataclasses import dataclass
from enum import Enum


class Outcome(str, Enum):
    SUCCESS = "success"                # object found and back at the dock
    HOME_NO_OBJECT = "home_no_object"  # returned to the dock without the object
    SHIELD = "shield"                  # safety shield intervened
    BATTERY_DEAD = "battery_dead"
    COLLISION = "collision"
    TIMEOUT = "timeout"                # decision or time budget used up (terminated, not truncated)

    @property
    def is_success(self) -> bool:
        return self is Outcome.SUCCESS


@dataclass(frozen=True)
class RewardConfig:
    success: float = 10.0
    home_no_object: float = -1.0
    shield: float = -5.0
    battery_dead: float = -10.0
    collision: float = -10.0
    timeout: float = -10.0
    energy_cost_per_wh: float = 0.0  # optional per-step shaping, off by default
    time_cost_per_s: float = 0.0

    def __post_init__(self):
        check_ordering(self)


def check_ordering(cfg: RewardConfig) -> None:
    """Raise ValueError if the rewards break the required ordering."""
    worst_failure = max(cfg.battery_dead, cfg.collision, cfg.timeout)
    if not cfg.success > cfg.home_no_object > cfg.shield > worst_failure:
        raise ValueError(
            "reward ordering must be success > home_no_object > shield > "
            f"battery_dead/collision/timeout, got {cfg}")
    if cfg.energy_cost_per_wh < 0 or cfg.time_cost_per_s < 0:
        raise ValueError("step costs must be >= 0 (they are subtracted)")


def terminal_reward(outcome: Outcome, cfg: RewardConfig) -> float:
    """Reward added on the last step of an episode."""
    return {
        Outcome.SUCCESS: cfg.success,
        Outcome.HOME_NO_OBJECT: cfg.home_no_object,
        Outcome.SHIELD: cfg.shield,
        Outcome.BATTERY_DEAD: cfg.battery_dead,
        Outcome.COLLISION: cfg.collision,
        Outcome.TIMEOUT: cfg.timeout,
    }[Outcome(outcome)]


def step_reward(energy_wh: float, elapsed_s: float, cfg: RewardConfig) -> float:
    """Per-decision shaping reward (<= 0). Zero with the default config."""
    return -(cfg.energy_cost_per_wh * energy_wh + cfg.time_cost_per_s * elapsed_s)
