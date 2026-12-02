"""Placeholder behaviour for the ROS nodes until the matching core/ code exists.

Each node calls the real core/ function first and only falls back to these
when it raises NotImplementedError, logging a warning once. When a teammate
fills in core/, the node starts using it without any ROS changes.

No rclpy / ROS message imports here, so this module is unit-tested on the
host (tests/test_ros_fallbacks.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.grid import FREE, UNKNOWN
from core.types import Action, Frontier, Observation

# ---------------------------------------------------------------- grid / map


def cell_to_world(cell, resolution: float, origin) -> tuple[float, float]:
    """(row, col) -> (x, y) of the cell centre. Assumes an unrotated map origin."""
    r, c = cell
    return origin[0] + (c + 0.5) * resolution, origin[1] + (r + 0.5) * resolution


def world_to_cell(x: float, y: float, resolution: float, origin) -> tuple[int, int]:
    return int(math.floor((y - origin[1]) / resolution)), int(math.floor((x - origin[0]) / resolution))


def detect_frontiers(data: np.ndarray, min_size: int = 3, bin_cells: int = 10) -> list[Frontier]:
    """Crude frontier detection: free cells next to unknown, grouped into square bins.

    Good enough to drive the integration loop; Kun's / the shared
    core.frontier.detect_frontiers replaces it.
    """
    free = data == FREE
    unknown = data == UNKNOWN
    near_unknown = np.zeros_like(unknown)
    near_unknown[1:, :] |= unknown[:-1, :]
    near_unknown[:-1, :] |= unknown[1:, :]
    near_unknown[:, 1:] |= unknown[:, :-1]
    near_unknown[:, :-1] |= unknown[:, 1:]
    rows, cols = np.nonzero(free & near_unknown)
    if rows.size == 0:
        return []
    keys = (rows // bin_cells) * (data.shape[1] // bin_cells + 1) + cols // bin_cells
    out = []
    for k in np.unique(keys):
        m = keys == k
        if m.sum() < min_size:
            continue
        rr, cc = rows[m], cols[m]
        # centroid snapped to an actual frontier cell, so it is reachable
        i = int(np.argmin((rr - rr.mean()) ** 2 + (cc - cc.mean()) ** 2))
        out.append(Frontier(centroid=(int(rr[i]), int(cc[i])), size=int(m.sum())))
    return out


def straight_path(start_xy, goal_xy, step_m: float = 0.1) -> list[tuple[float, float]]:
    """Straight-line 'plan' used until core.planner.astar exists."""
    (x0, y0), (x1, y1) = start_xy, goal_xy
    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step_m))
    return [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n + 1)]


def polyline_length(points) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])))


# ---------------------------------------------------------------- battery


@dataclass
class SimpleBattery:
    """Linear battery with the same API as core.battery.Battery."""
    capacity_wh: float
    drive_wh_per_m: float
    idle_w: float
    llm_call_wh: float

    def __post_init__(self):
        self.remaining_wh = self.capacity_wh

    @property
    def fraction(self) -> float:
        return max(0.0, self.remaining_wh / self.capacity_wh)

    def drain_drive(self, metres: float) -> None:
        self.remaining_wh -= self.drive_wh_per_m * metres

    def drain_idle(self, seconds: float) -> None:
        self.remaining_wh -= self.idle_w * seconds / 3600.0

    def drain_llm_call(self) -> None:
        self.remaining_wh -= self.llm_call_wh

    def energy_for_distance(self, metres: float) -> float:
        return self.drive_wh_per_m * metres

    @property
    def depleted(self) -> bool:
        return self.remaining_wh <= 0


# ---------------------------------------------------------------- LLM / policy / shield


def rank_by_size(frontiers: list[Frontier]) -> list[int]:
    """Stub LLM answer: biggest frontier first."""
    return sorted(range(len(frontiers)), key=lambda i: -frontiers[i].size)


def rule_policy(obs: Observation, reserve_frac: float = 0.1) -> Action:
    """Stub policy: never ask; go home when the battery nears the dock cost."""
    if obs.battery_frac - obs.energy_to_dock <= reserve_frac:
        return Action.RETURN_DOCK
    return Action.FOLLOW_PLANNER


def shield_filter(action: Action, remaining_wh: float, energy_to_dock_wh: float,
                  margin_wh: float) -> tuple[Action, bool]:
    """Stub shield: force RETURN_DOCK when the reserve is about to be used."""
    if action != Action.RETURN_DOCK and remaining_wh - energy_to_dock_wh < margin_wh:
        return Action.RETURN_DOCK, True
    return action, False


def angle_spread(robot_xy, a_xy, b_xy) -> float:
    """Angle between the directions robot->a and robot->b, divided by pi (in [0, 1])."""
    ta = math.atan2(a_xy[1] - robot_xy[1], a_xy[0] - robot_xy[0])
    tb = math.atan2(b_xy[1] - robot_xy[1], b_xy[0] - robot_xy[0])
    d = abs((ta - tb + math.pi) % (2 * math.pi) - math.pi)
    return d / math.pi
