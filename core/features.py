"""Observation features and object semantics, shared by the 2D simulator and ROS.

The 2D simulator (sim2d/env.py) and the ROS mission node build the controller's
Observation with these functions, so a policy trained in the sim sees features
that mean the same thing in Gazebo.

Two of them, score_ambiguity and build_observation, were written by the RL
owner. Everything else here is scaffold.

Object semantics: a fixed table of room types, the cue objects found in each
type and the target objects that live there. It stands for general world
knowledge ("a fridge is in a kitchen, and so is a mug"), never for where this
episode's target is. Names are plain lower-case words, compared after
core.llm.prompt.normalise_label.

Pure Python and numpy, no ROS imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from core.llm.prompt import normalise_label
from core.types import Cell, Frontier, Observation

# ------------------------------------------------------------------ semantics

ROOM_CUES: dict[str, tuple[str, ...]] = {
    "kitchen": ("fridge", "oven", "sink"),
    "bathroom": ("bathtub", "toilet", "sink"),
    "bedroom": ("bed", "wardrobe", "lamp"),
    "office": ("desk", "bookshelf", "lamp"),
    "living room": ("sofa", "tv", "lamp"),
    "laundry": ("washing machine", "ironing board", "sink"),
}
# Target objects are never cue names.
ROOM_TARGETS: dict[str, tuple[str, ...]] = {
    "kitchen": ("mug", "kettle"),
    "bathroom": ("towel", "toothbrush"),
    "bedroom": ("pillow", "alarm clock"),
    "office": ("laptop", "stapler"),
    "living room": ("remote control", "cushion"),
    "laundry": ("detergent", "laundry basket"),
}
ROOM_TYPES: tuple[str, ...] = tuple(ROOM_CUES)
TARGET_ROOM: dict[str, str] = {name: room for room, names in ROOM_TARGETS.items() for name in names}
# How many room types list each cue name (sink and lamp appear in three).
_CUE_TYPES: dict[str, int] = {}
for _names in ROOM_CUES.values():
    for _name in _names:
        _CUE_TYPES[_name] = _CUE_TYPES.get(_name, 0) + 1


def target_room_type(target: str) -> str:
    """Room type of a target object. Unknown names raise ValueError (never a silent 'no evidence')."""
    name = normalise_label(target)
    if name not in TARGET_ROOM:
        raise ValueError(f"unknown target object {target!r}: add it to core.features.ROOM_TARGETS")
    return TARGET_ROOM[name]


def relatedness(name: str, target: str) -> float:
    """How strongly seeing object `name` points to the room of `target`, in [0, 1].

    1/k when the target's room type lists `name` as a cue, where k is the number
    of room types that list it (fridge -> mug 1.0, sink -> mug 1/3); else 0.
    """
    cue = normalise_label(name)
    if cue not in ROOM_CUES[target_room_type(target)]:
        return 0.0
    return 1.0 / _CUE_TYPES[cue]


def attach_nearby_objects(frontiers: list[Frontier], seen: list[tuple[str, Cell]],
                          radius_cells: float, max_per_frontier: int = 3) -> list[Frontier]:
    """Copies of `frontiers` whose nearby_objects hold the seen objects closest to them.

    Each seen object (name, cell) goes to its nearest frontier representative
    (straight line, ties to the lower index), and only when that distance is at
    most radius_cells. A frontier keeps at most max_per_frontier distinct names,
    nearest first. core.frontier.detect_frontiers always leaves nearby_objects
    empty; this fills them. The input frontiers are not changed.
    """
    if not frontiers:
        return []
    centres = np.array([f.centroid for f in frontiers], dtype=np.float64)
    attached: list[list[tuple[float, str]]] = [[] for _ in frontiers]
    for name, cell in seen:
        d2 = ((centres - np.asarray(cell, dtype=np.float64)) ** 2).sum(axis=1)
        j = int(np.argmin(d2))  # argmin keeps the first (lowest) index on ties
        if d2[j] <= radius_cells ** 2:
            attached[j].append((float(d2[j]), name))
    out = []
    for f, items in zip(frontiers, attached):
        names: list[str] = []
        for _, name in sorted(items):
            if name not in names and len(names) < max_per_frontier:
                names.append(name)
        out.append(replace(f, nearby_objects=names))
    return out


def frontier_scores(frontiers: list[Frontier], target: str) -> list[float]:
    """Per frontier, the highest relatedness of its nearby objects to the target (0 with none)."""
    return [max((relatedness(name, target) for name in f.nearby_objects), default=0.0)
            for f in frontiers]


def score_ambiguity(scores: list[float]) -> float:
    """Return how alike the shown frontiers look, as a Python float in [0, 1].

    1 - the best score: 0.0 = one frontier clearly has the evidence, 1.0 = none
    stands out. With fewer than 2 scores there is nothing to choose: return 0.0.
    Use the best score's VALUE (max), not its column number (argmax).
    """
    if len(scores) < 2:
        return 0.0
    best = max(scores)
    return float(1.0 - best)


# ------------------------------------------------------------------ geometry and timing

def nearest_first(frontiers: list[Frontier], cell: Cell) -> list[Frontier]:
    """The planner's order: straight-line distance from `cell`, then bigger groups, then (row, col).

    This is also the order ROS mission_node.candidate_frontiers uses, so
    frontiers[0] is the planner's pick and the LLM sees frontiers[:3].
    """
    def key(f):
        dr, dc = f.centroid[0] - cell[0], f.centroid[1] - cell[1]
        return (dr * dr + dc * dc, -f.size, tuple(f.centroid))
    return sorted(frontiers, key=key)


def angle_spread(cell: Cell, a: Cell, b: Cell) -> float:
    """Unsigned angle in radians, in [0, pi], between the directions cell -> a and cell -> b.

    The same formula as ROS fallbacks.angle_spread, before its division by pi.
    """
    ta = math.atan2(a[0] - cell[0], a[1] - cell[1])
    tb = math.atan2(b[0] - cell[0], b[1] - cell[1])
    return abs((ta - tb + math.pi) % (2.0 * math.pi) - math.pi)


def expected_latency_s(n_shown: int, base_s: float, per_frontier_s: float, max_s: float) -> float:
    """Expected LLM latency for a prompt with n_shown frontiers; 0 below 2 (no query is sent)."""
    if n_shown < 2:
        return 0.0
    return min(base_s + per_frontier_s * n_shown, max_s)


# ------------------------------------------------------------------ the observation

@dataclass(frozen=True)
class ObsScales:
    """The maxima each raw quantity is divided by, so features land in [0, 1]."""
    max_frontiers: int          # frontier count scale (ROS default 20)
    llm_latency_max_s: float    # latency scale (also the latency cap)
    time_norm_s: float          # time-since-query scale (ROS max_query_gap_s)
    building_area_m2: float     # the building's footprint; ROS must set map_area_m2 to it


@dataclass(frozen=True)
class DecisionState:
    """Raw quantities at a decision point, in their own units (Wh, m^2, s, rad)."""
    remaining_wh: float
    capacity_wh: float
    energy_to_dock_wh: float     # NaN means unknown: build_observation refuses it
    known_area_m2: float
    n_frontiers: int
    spread_rad: float            # angle between the two nearest frontiers, radians
    ambiguity: float             # score_ambiguity of the shown frontiers, already in [0, 1]
    expected_latency_s: float
    since_query_s: float | None  # None = never asked this episode


def build_observation(state: DecisionState, scales: ObsScales) -> Observation:
    """Return the Observation: every raw quantity divided by its own maximum.

    The maxima are in `state` (capacity_wh) and `scales`; observation_vector
    clips the results to [0, 1] afterwards. Never fake an unknown as 0: a NaN
    energy_to_dock_wh raises ValueError, and since_query_s None (never asked)
    becomes 1.0, "a long time ago".
    """
    if math.isnan(state.energy_to_dock_wh):
        raise ValueError("energy_to_dock_wh is unknown (NaN); wait for a dock path, never send 0")
    if state.since_query_s is None:
        since = 1
    else:
        since = state.since_query_s / scales.time_norm_s
    return Observation(
        battery_frac=state.remaining_wh / state.capacity_wh,
        energy_to_dock=state.energy_to_dock_wh / state.capacity_wh,
        explored_frac=state.known_area_m2 / scales.building_area_m2,
        frontier_count=state.n_frontiers / scales.max_frontiers,
        top_frontier_angle_spread=state.spread_rad / math.pi,
        llm_score_ambiguity=state.ambiguity,
        expected_llm_latency=state.expected_latency_s / scales.llm_latency_max_s,
        time_since_last_query=since,
    )


def observation_vector(obs: Observation) -> np.ndarray:
    """Observation -> float32 vector in OBS_FIELDS order, clipped to [0, 1].

    NaN raises ValueError. inf (for example a dock known to be out of reach)
    clips to 1.0, never to 0.
    """
    x = obs.to_array()
    if np.isnan(x).any():
        raise ValueError(f"observation has NaN values: {obs}")
    return np.clip(x, 0.0, 1.0).astype(np.float32)
