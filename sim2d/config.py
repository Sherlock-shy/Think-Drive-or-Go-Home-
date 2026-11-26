"""Settings of the 2D simulator (sim2d/env.py), with their defaults.

Energy and LLM numbers are placeholders until the team's measurements land
(the same rates as core.battery.BATTERY_PRESETS and experiments/mock_env.py).
The battery sizes and inner_objects_per_room were calibrated with
experiments/calibrate_sim.py (shield_margin_wh 0.15 strands about 1% of
NeverAsk episodes on the medium battery).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

from core.battery import BatteryParams
from core.features import ObsScales
from core.reward import RewardConfig

# battery_size that draws small, medium or large at every reset. For evaluation only: the observation
# divides energy by the capacity, so a policy cannot tell the sizes apart (TrainConfig refuses it).
MIXED = "mixed"


def _default_battery_wh() -> dict[str, float]:
    # Usable energy per episode, not the physical pack size (calibrate_sim.py).
    # NeverAsk energy need on train seeds (calibrate_sim.py --need): P60 0.96, P80 1.39, P99 2.04 Wh.
    # small = P60 + shield margin, medium = P80 + margin, large = 1.1 x P99 + margin (rounded to 0.05).
    return {"small": 1.1, "medium": 1.55, "large": 2.4}


@dataclass
class Sim2DConfig:
    """Every knob of the 2D simulator. from_dict / to_dict work like MockEnvConfig's."""
    # World (one new floor plan per episode, from the reset seed)
    resolution_m: float = 0.5
    building_m: tuple[float, float] = (20.0, 16.0)   # (width x, height y): 40 cols x 32 rows
    corridor_m: tuple[float, float] = (1.5, 2.5)     # corridor width range
    rooms_per_side: tuple[int, int] = (3, 4)
    min_room_width_m: float = 2.5
    door_m: float = 1.0
    second_door_prob: float = 0.3                     # door to the left neighbour (makes loops)
    min_target_path_m: float = 6.0                    # true-map A* distance dock -> target
    inner_objects_per_room: int = 2                   # extra cue objects inside rooms (calibration knob)
    # Robot and sensor
    speed_mps: float = 0.2
    sensor_range_m: float = 3.5
    n_rays: int = 72                                  # a multiple of 4, so the axis rays exist
    frontier_min_size: int = 1                        # core.frontier groups are 4-connected
    masked_frontiers: bool = True                     # exact speed-up, see TDGHEnv._frontiers
    nearby_radius_m: float = 3.0                      # objects attach to a frontier this close
    max_objects_per_frontier: int = 3
    llm_max_frontiers: int = 3                        # the LLM sees this many nearest frontiers
    max_frontiers: int = 20                           # frontier_count scale (ROS default)
    # Battery and energy
    battery_wh: dict[str, float] = field(default_factory=_default_battery_wh)
    battery_size: str = "medium"                      # a battery_wh key, or "mixed"
    drive_wh_per_m: float = 0.01
    idle_w: float = 4.0
    llm_call_wh: float = 0.05
    # Simulated LLM (sim2d/llm_sim.py)
    llm_latency_base_s: float = 6.0
    llm_latency_per_frontier_s: float = 1.0
    llm_latency_jitter: float = 0.25                  # actual = expected * U[1 - j, 1 + j]
    llm_latency_max_s: float = 30.0                   # cap, and the observation scale
    acc_clear: float = 0.95                           # follows clear evidence this often
    acc_ambiguous: float | None = None                # at ambiguity 1; None = chance (1/K)
    # Shield, limits, scaling
    shield_enabled: bool = True
    shield_margin_wh: float = 0.15
    min_obstacle_dist_m: float = 0.12
    max_decisions: int = 60                           # safety cap; Outcome.TIMEOUT
    time_norm_s: float = 300.0                        # scale for time_since_last_query
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self):
        if isinstance(self.reward, dict):
            self.reward = RewardConfig(**self.reward)
        self.building_m = tuple(float(v) for v in self.building_m)
        self.corridor_m = tuple(float(v) for v in self.corridor_m)
        self.rooms_per_side = tuple(int(v) for v in self.rooms_per_side)
        self.battery_wh = {str(k): float(v) for k, v in self.battery_wh.items()}
        res = self.resolution_m
        checks = [
            (math.isfinite(res) and res > 0, "resolution_m must be > 0"),
            (len(self.building_m) == 2 and min(self.building_m) > 0,
             "building_m must be (width, height) > 0"),
            (len(self.corridor_m) == 2 and 0 < self.corridor_m[0] <= self.corridor_m[1],
             "corridor_m must be (min, max) with 0 < min <= max"),
            (len(self.rooms_per_side) == 2 and 1 <= self.rooms_per_side[0] <= self.rooms_per_side[1],
             "rooms_per_side must be (min, max) with 1 <= min <= max"),
            (self.min_room_width_m > 0 and self.door_m > 0, "min_room_width_m and door_m must be > 0"),
            (0.0 <= self.second_door_prob <= 1.0, "second_door_prob must be in [0, 1]"),
            (self.min_target_path_m >= 0, "min_target_path_m must be >= 0"),
            (self.inner_objects_per_room >= 0, "inner_objects_per_room must be >= 0"),
            (self.speed_mps > 0 and self.sensor_range_m > 0, "speed_mps and sensor_range_m must be > 0"),
            (self.n_rays >= 4 and self.n_rays % 4 == 0, "n_rays must be a multiple of 4"),
            (isinstance(self.frontier_min_size, int) and self.frontier_min_size >= 1,
             "frontier_min_size must be an int >= 1"),
            (self.nearby_radius_m >= 0 and self.max_objects_per_frontier >= 0,
             "nearby_radius_m and max_objects_per_frontier must be >= 0"),
            (self.llm_max_frontiers >= 2, "llm_max_frontiers must be >= 2"),
            (self.max_frontiers >= 1, "max_frontiers must be >= 1"),
            (len(self.battery_wh) > 0 and all(v > 0 for v in self.battery_wh.values()),
             "battery_wh must hold sizes with capacity > 0"),
            (MIXED not in self.battery_wh, f"{MIXED!r} cannot be a battery size name"),
            (self.battery_size in self.battery_wh or self.battery_size == MIXED,
             f"battery_size {self.battery_size!r} not in battery_wh (or {MIXED!r})"),
            (min(self.drive_wh_per_m, self.idle_w, self.llm_call_wh, self.shield_margin_wh) >= 0,
             "energy parameters must be >= 0"),
            (min(self.llm_latency_base_s, self.llm_latency_per_frontier_s) >= 0,
             "latency parameters must be >= 0"),
            (0.0 <= self.llm_latency_jitter < 1.0, "llm_latency_jitter must be in [0, 1)"),
            (self.llm_latency_max_s > 0, "llm_latency_max_s must be > 0"),
            (0.0 <= self.acc_clear <= 1.0, "acc_clear must be in [0, 1]"),
            (self.acc_ambiguous is None or 0.0 <= self.acc_ambiguous <= 1.0,
             "acc_ambiguous must be None or in [0, 1]"),
            (self.min_obstacle_dist_m >= 0, "min_obstacle_dist_m must be >= 0"),
            (self.max_decisions >= 1, "max_decisions must be >= 1"),
            (self.time_norm_s > 0, "time_norm_s must be > 0"),
            (isinstance(self.reward, RewardConfig), "reward must be a RewardConfig"),
        ]
        bad = [msg for ok, msg in checks if not ok]
        if bad:
            raise ValueError("Sim2DConfig: " + "; ".join(bad))
        # The layout must fit: whole cells, rooms of the minimum width, rooms deeper than a door.
        cols, rows = self.grid_shape()[1], self.grid_shape()[0]
        door, min_w = self.cells(self.door_m), self.cells(self.min_room_width_m)
        corridor_max = self.cells(self.corridor_m[1])
        n_max = self.rooms_per_side[1]
        layout = [
            (all(abs(v / res - round(v / res)) < 1e-9 for v in self.building_m),
             "building_m must be whole cells at resolution_m"),
            (min_w >= door + 2, "min_room_width_m must leave room for a door plus a cell each side"),
            (n_max * min_w + (n_max - 1) <= cols - 2, "rooms_per_side[1] rooms do not fit in building_m[0]"),
            ((rows - 2 - corridor_max - 2) // 2 >= door + 2, "building_m[1] leaves rooms too shallow"),
            (self.cells(self.corridor_m[0]) >= 1, "corridor_m[0] must be at least one cell"),
        ]
        bad = [msg for ok, msg in layout if not ok]
        if bad:
            raise ValueError("Sim2DConfig: " + "; ".join(bad))

    # ---------------------------------------------------------------- helpers
    def cells(self, metres: float) -> int:
        """A length in whole cells (rounded)."""
        return int(round(metres / self.resolution_m))

    def grid_shape(self) -> tuple[int, int]:
        """(rows, cols) of the generated floor plans."""
        return (self.cells(self.building_m[1]), self.cells(self.building_m[0]))

    def battery_params(self, size: str) -> BatteryParams:
        """core.battery parameters of one battery size."""
        if size not in self.battery_wh:
            raise ValueError(f"unknown battery_size {size!r}, expected one of {sorted(self.battery_wh)}")
        return BatteryParams(capacity_wh=self.battery_wh[size], drive_wh_per_m=self.drive_wh_per_m,
                             idle_w=self.idle_w, llm_call_wh=self.llm_call_wh)

    def obs_scales(self) -> ObsScales:
        return ObsScales(max_frontiers=self.max_frontiers, llm_latency_max_s=self.llm_latency_max_s,
                         time_norm_s=self.time_norm_s,
                         building_area_m2=self.building_m[0] * self.building_m[1])

    def to_dict(self) -> dict:
        """JSON-safe dict; reward becomes a nested dict and tuples become lists."""
        d = asdict(self)
        for key in ("building_m", "corridor_m", "rooms_per_side"):
            d[key] = list(d[key])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Sim2DConfig":
        """Build from a dict of overrides (e.g. JSON). Unknown keys raise ValueError.

        "battery_wh" entries are merged into the default sizes; "reward" may be
        a dict of RewardConfig fields.
        """
        if not isinstance(d, dict):
            raise ValueError(f"sim overrides must be a dict, got {type(d).__name__}")
        d = dict(d)
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown Sim2DConfig keys: {sorted(unknown)}")
        if "battery_wh" in d:
            d["battery_wh"] = {**_default_battery_wh(), **d["battery_wh"]}
        if isinstance(d.get("reward"), dict):
            bad = set(d["reward"]) - {f.name for f in fields(RewardConfig)}
            if bad:
                raise ValueError(f"unknown RewardConfig keys: {sorted(bad)}")
        return cls(**d)
