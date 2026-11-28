"""Shared types used across core modules. Pure Python, no ROS imports."""
from dataclasses import astuple, dataclass, field, fields
from enum import IntEnum
from typing import TypedDict

import numpy as np

Cell = tuple[int, int]  # (row, col) in the occupancy grid


class Action(IntEnum):
    FOLLOW_PLANNER = 0
    ASK_WAIT = 1
    ASK_DRIVE = 2
    RETURN_DOCK = 3


# Actions available to a controller, by size of its action space:
# index i of a Discrete(n) action space means ACTION_SETS[n][i].
ACTION_SETS: dict[int, tuple[Action, ...]] = {
    3: (Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.RETURN_DOCK),  # MVP
    4: (Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE, Action.RETURN_DOCK),
}


@dataclass
class Frontier:
    centroid: Cell
    size: int
    nearby_objects: list[str] = field(default_factory=list)


@dataclass
class Observation:
    """State fed to the controller at each decision point.

    Envs hand this to controllers as a float32 vector in field order
    (OBS_FIELDS, to_array). Every value should be scaled to roughly [0, 1]:
    energies as a fraction of battery capacity, counts and times divided by a
    configured maximum. Exact scaling is still to be agreed with the env side.

    There is no "object found" feature: once the object is found, the robot
    returns to the dock automatically, so the controller only decides during
    the search. Add a feature here if the team changes that.
    """
    battery_frac: float               # remaining energy / capacity
    energy_to_dock: float             # energy needed to reach the dock / capacity
    explored_frac: float              # explored share of the map
    frontier_count: float             # number of frontiers / configured maximum
    top_frontier_angle_spread: float  # angle between the top two frontiers / pi
    llm_score_ambiguity: float        # 0 = one frontier clearly best, 1 = they look alike
    expected_llm_latency: float       # expected LLM latency / configured maximum
    time_since_last_query: float      # time since the last LLM query / configured maximum

    def to_array(self) -> np.ndarray:
        return np.asarray(astuple(self), dtype=np.float32)

    @classmethod
    def from_array(cls, values) -> "Observation":
        values = [float(v) for v in values]
        if len(values) != len(fields(cls)):
            raise ValueError(f"expected {len(fields(cls))} values, got {len(values)}")
        return cls(*values)


OBS_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Observation))
OBS_DIM = len(OBS_FIELDS)
# Features removed for the battery-blind ablation.
BATTERY_FIELDS: tuple[str, ...] = ("battery_frac", "energy_to_dock")


class StepInfo(TypedDict, total=False):
    """Keys a decision-level env puts in the `info` dict returned by step()."""
    elapsed_s: float          # duration of this decision step (for gamma ** dt discounting)
    energy_wh: float          # energy used during this step
    llm_called: bool          # an LLM query was made this step
    llm_agreed: bool          # the LLM picked the planner's frontier (False without a query)
    shield_intervened: bool   # the shield overrode the action and ended the episode (Outcome.SHIELD)
    wasted_distance_m: float  # distance wasted on a wrong ASK_DRIVE gamble
    object_found: bool        # the target object has been found (so far)
    outcome: str              # last step only: an Outcome value from core/reward.py
    path_length_m: float      # last step only: total distance driven this episode
    optimal_path_m: float     # last step only: shortest find-and-return distance (SPL): mock dock ->
                              # object -> dock; sim2d 2 x dock -> nearest cell the object is seen from
