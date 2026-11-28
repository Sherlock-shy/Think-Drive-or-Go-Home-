"""Small pure functions of the 2D simulator, each testable on its own.

drive_path moves the robot along a path and pays for it;
finish_step turns a step's outcome into (reward, terminated, truncated).
sim2d/env.py calls both. Neither touches the env: everything comes in as an
argument and goes out as a return value.
"""
from __future__ import annotations

from typing import Callable

from core.battery import Battery
from core.reward import Outcome, RewardConfig, step_reward, terminal_reward
from core.types import Cell

EPS = 1e-9  # Wh; an exactly sufficient battery still makes the move

# Why drive_path stopped:
ARRIVED = "arrived"  # reached the end of the path
DEAD = "dead"        # the battery could not pay for the next cell (it is now empty)
FOUND = "found"      # look(cell) said the target is now visible
BUDGET = "budget"    # drove max_cells cells and stopped (the ASK_DRIVE lead)


def drive_path(path: list[Cell], battery: Battery, step_m: float, look: Callable[[Cell], bool],
               max_cells: int | None = None) -> tuple[str, Cell, float]:
    """Walk path[1:] one cell at a time, paying before each move.

    Return (reason, cell the robot ends on, metres driven). Per move: stop
    with BUDGET once max_cells cells were driven; stop with DEAD when the next
    cell costs more than is left (drain it anyway, which empties the battery);
    else pay, move, add the metres, and stop with FOUND if look(cell) is True.
    At the end of the path: ARRIVED.
    """
    cell, metres = path[0], 0.0
    for driven, nxt in enumerate(path[1:]):
        if max_cells is not None and driven >= max_cells:
            return BUDGET, cell, metres
        if battery.energy_for_distance(step_m) > battery.remaining_wh + EPS:
            battery.drain_drive(step_m)
            return DEAD, cell, metres
        battery.drain_drive(step_m)
        cell = nxt
        metres += step_m
        if look(cell):
            return FOUND, cell, metres
    return ARRIVED, cell, metres
            

def finish_step(outcome: Outcome | None, info: dict, reward_cfg: RewardConfig,
                path_length_m: float, optimal_path_m: float) -> tuple[float, bool, bool]:
    """Return (reward, terminated, truncated) for one step.

    reward: step_reward every step, plus terminal_reward on the last step.
    terminated: the task itself ended (any Outcome, TIMEOUT included), so the
    last reward is not bootstrapped. truncated would mean "cut off with no
    outcome", which never happens here, so it is always False. The last step
    also adds info["outcome"] (the Outcome's value), info["path_length_m"] and
    info["optimal_path_m"].
    """
    reward = step_reward(info["energy_wh"], info["elapsed_s"], reward_cfg)
    terminated = outcome is not None
    truncated = False
    if terminated: 
        reward += terminal_reward(outcome, reward_cfg)
        info["outcome"] = outcome.value
        info["path_length_m"] = float(path_length_m)
        info["optimal_path_m"] = float(optimal_path_m)
    return float(reward), terminated, truncated
