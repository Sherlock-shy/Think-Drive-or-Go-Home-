"""Shared types used across core modules. Pure Python, no ROS imports."""
from dataclasses import dataclass, field
from enum import IntEnum

Cell = tuple[int, int]  # (row, col) in the occupancy grid


class Action(IntEnum):
    FOLLOW_PLANNER = 0
    ASK_WAIT = 1
    ASK_DRIVE = 2
    RETURN_DOCK = 3


@dataclass
class Frontier:
    centroid: Cell
    size: int
    nearby_objects: list[str] = field(default_factory=list)


@dataclass
class Observation:
    """State fed to the controller at each decision point."""
    battery_frac: float
    energy_to_dock: float
    explored_frac: float
    frontier_count: int
    top_frontier_angle_spread: float
    llm_score_ambiguity: float
    expected_llm_latency: float
    time_since_last_query: float
