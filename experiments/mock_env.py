"""Decision-level mock of the task, only for developing the RL controller.

Use it to build and test the DQN before the real 2D simulator (sim2d/env.py)
exists. It is NOT a replacement for sim2d: there are no maps, no SLAM and no
path planning. Rooms are points, paths are straight lines and the frontiers
are the unvisited rooms.

One step is one decision point (see MockTDGHEnv). All energy and latency
numbers in MockEnvConfig are placeholders until the measured ones arrive.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.reward import Outcome, RewardConfig, step_reward, terminal_reward
from core.types import ACTION_SETS, OBS_DIM, Action, Observation

RESET_OPTIONS = ("battery_size", "rooms", "object_room", "battery_wh")
_EPS = 1e-9  # Wh; an exactly sufficient battery still arrives


def _default_battery_wh() -> dict[str, float]:
    # Usable energy per episode, not the physical pack size.
    return {"small": 0.6, "medium": 0.8, "large": 1.2}


@dataclass
class MockEnvConfig:
    """Mock env parameters.

    Energy and latency values are placeholders until the measured ones arrive.
    The defaults were calibrated with scripted rules so that the small battery
    is a real decision problem: asking only when the LLM is clear beats both
    never asking and always asking, while on the large battery every rule
    usually succeeds.
    """
    # World
    n_rooms_min: int = 6
    n_rooms_max: int = 16
    area_m: float = 20.0                       # rooms are uniform in [0, area_m]^2
    dock_xy: tuple[float, float] = (0.0, 0.0)
    speed_mps: float = 0.2
    # Battery and energy
    battery_wh: dict[str, float] = field(default_factory=_default_battery_wh)
    battery_size: str = "medium"
    drive_wh_per_m: float = 0.01
    idle_w: float = 4.0
    llm_call_wh: float = 0.05
    # LLM
    llm_latency_base_s: float = 6.0
    llm_latency_per_room_s: float = 1.0  # longer prompt with more frontiers
    llm_latency_jitter: float = 0.25     # actual = expected * U[1 - j, 1 + j]
    llm_latency_max_s: float = 30.0      # cap, and the observation scale
    acc_clear: float = 0.95              # P(LLM picks the object's room) at ambiguity 0
    acc_ambiguous: float = 0.05          # the same at ambiguity 1
    # Shield, limits, scaling
    shield_enabled: bool = True
    shield_margin_wh: float = 0.05
    max_decisions: int = 30              # every step visits a room, so only a safety cap here
    time_norm_s: float = 300.0           # scale for time_since_last_query
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self):
        if isinstance(self.reward, dict):
            self.reward = RewardConfig(**self.reward)
        self.dock_xy = tuple(float(v) for v in self.dock_xy)
        self.battery_wh = {str(k): float(v) for k, v in self.battery_wh.items()}
        checks = [
            (1 <= self.n_rooms_min <= self.n_rooms_max, "need 1 <= n_rooms_min <= n_rooms_max"),
            (self.area_m > 0 and self.speed_mps > 0, "area_m and speed_mps must be > 0"),
            (len(self.dock_xy) == 2, "dock_xy must be (x, y)"),
            (self.battery_size in self.battery_wh,
             f"battery_size {self.battery_size!r} not in battery_wh"),
            (all(v > 0 for v in self.battery_wh.values()), "battery_wh values must be > 0"),
            (min(self.drive_wh_per_m, self.idle_w, self.llm_call_wh,
                 self.shield_margin_wh) >= 0, "energy parameters must be >= 0"),
            (min(self.llm_latency_base_s, self.llm_latency_per_room_s) >= 0,
             "latency parameters must be >= 0"),
            (0 <= self.llm_latency_jitter < 1, "llm_latency_jitter must be in [0, 1)"),
            (self.llm_latency_max_s > 0, "llm_latency_max_s must be > 0"),
            (0 <= self.acc_clear <= 1 and 0 <= self.acc_ambiguous <= 1,
             "LLM accuracies must be in [0, 1]"),
            (self.max_decisions >= 1, "max_decisions must be >= 1"),
            (self.time_norm_s > 0, "time_norm_s must be > 0"),
            (isinstance(self.reward, RewardConfig), "reward must be a RewardConfig"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)

    def to_dict(self) -> dict:
        """JSON-safe dict; reward becomes a nested dict."""
        d = asdict(self)
        d["dock_xy"] = list(self.dock_xy)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MockEnvConfig":
        """Build from a dict of overrides (e.g. JSON). Unknown keys raise ValueError.

        "battery_wh" entries are merged into the default sizes; "reward" may be
        a dict of RewardConfig fields.
        """
        d = dict(d)
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown MockEnvConfig keys: {sorted(unknown)}")
        if "battery_wh" in d:
            d["battery_wh"] = {**_default_battery_wh(), **d["battery_wh"]}
        if isinstance(d.get("reward"), dict):
            bad = set(d["reward"]) - {f.name for f in fields(RewardConfig)}
            if bad:
                raise ValueError(f"unknown RewardConfig keys: {sorted(bad)}")
        return cls(**d)


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class MockTDGHEnv(gym.Env):
    """Decision-level mock env; one step is one decision point.

    Action i means ACTION_SETS[n_actions][i]:
    - FOLLOW_PLANNER: drive to the nearest unvisited room (the planner's pick).
    - ASK_WAIT: one LLM call, idle for the latency, then drive to the LLM's room.
    - ASK_DRIVE: one LLM call, drive toward the planner's room during the
      latency; if the LLM disagrees, turn to its room from wherever the robot
      got to (wasted_distance_m = extra distance versus going straight there).
      If the robot reaches the planner's room before the answer, it looks there
      and then waits for the answer.
    - RETURN_DOCK: drive to the dock; ends with Outcome.HOME_NO_OBJECT.
    Reaching the object's room starts an automatic return to the dock in the
    same step: SUCCESS on arrival, BATTERY_DEAD if the energy runs out.

    The LLM picks the object's room with probability
    acc_clear + (acc_ambiguous - acc_clear) * a, else a random other unvisited
    room. The ambiguity a ~ U[0, 1] is drawn at every decision point and shown
    in the observation before the agent acts.

    Shield (if enabled): any action other than RETURN_DOCK taken with
    remaining_wh <= energy_to_dock_wh + shield_margin_wh ends the episode with
    Outcome.SHIELD and no movement (training rule in core/reward.py). If the
    dock is already out of reach, the shield cannot help: every action is
    treated as RETURN_DOCK, the battery dies on the way (Outcome.BATTERY_DEAD)
    and shield_intervened stays False.
    After max_decisions decisions the episode ends with Outcome.TIMEOUT.
    Every Outcome ends the episode with terminated=True; truncated is always False.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: MockEnvConfig | dict | None = None, n_actions: int = 4,
                 battery_size: str | None = None):
        if config is None:
            config = MockEnvConfig()
        elif isinstance(config, dict):
            config = MockEnvConfig.from_dict(config)
        if n_actions not in ACTION_SETS:
            raise ValueError(f"n_actions must be one of {sorted(ACTION_SETS)}, got {n_actions}")
        battery_size = battery_size or config.battery_size
        if battery_size not in config.battery_wh:
            raise ValueError(f"unknown battery_size {battery_size!r}")
        self.cfg = config
        self.n_actions = n_actions
        self.actions = ACTION_SETS[n_actions]
        self.battery_size = battery_size
        self.action_space = spaces.Discrete(n_actions)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.dock = np.array(config.dock_xy, dtype=np.float64)
        self._done = True

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        """Start an episode.

        options (all optional): "battery_size" (this episode only); for tests
        "rooms" (list of (x, y)), "object_room" (index) and "battery_wh"
        (starting energy, in (0, capacity of the battery size]).
        """
        super().reset(seed=seed)
        opts = dict(options or {})
        unknown = set(opts) - set(RESET_OPTIONS)
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        cfg, rng = self.cfg, self.np_random

        size = opts.get("battery_size", self.battery_size)
        if size not in cfg.battery_wh:
            raise ValueError(f"unknown battery_size {size!r}")
        self.capacity_wh = cfg.battery_wh[size]

        if "rooms" in opts:
            rooms = np.array(opts["rooms"], dtype=np.float64)
            if rooms.ndim != 2 or rooms.shape[1] != 2 or len(rooms) == 0:
                raise ValueError("rooms must be a non-empty list of (x, y)")
        else:
            n = int(rng.integers(cfg.n_rooms_min, cfg.n_rooms_max + 1))
            rooms = rng.uniform(0.0, cfg.area_m, size=(n, 2))
        if "object_room" in opts:
            obj = int(opts["object_room"])
            if not 0 <= obj < len(rooms):
                raise ValueError(f"object_room {obj} out of range")
        else:
            obj = int(rng.integers(len(rooms)))
        start_wh = float(opts.get("battery_wh", self.capacity_wh))
        if not 0.0 < start_wh <= self.capacity_wh:
            raise ValueError(f"battery_wh must be in (0, {self.capacity_wh}], got {start_wh}")

        self.rooms = rooms
        self.object_room = obj
        self.pos = self.dock.copy()
        self.remaining_wh = start_wh
        self.visited = np.zeros(len(rooms), dtype=bool)
        self.object_found = False
        self.time_s = 0.0
        self.path_length_m = 0.0
        self.decisions = 0
        self._last_query_s = None
        self._done = False
        self._new_decision_point()
        info = {"n_rooms": len(rooms), "battery_size": size, "capacity_wh": self.capacity_wh}
        return self._observation(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is over (or never started); call reset()")
        index = int(action)
        if not 0 <= index < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}")
        act = self.actions[index]
        cfg = self.cfg
        self._step_wh = 0.0
        self._step_s = 0.0
        self.decisions += 1
        llm_called = shield = False
        wasted = 0.0

        reserve_hit = (cfg.shield_enabled and act is not Action.RETURN_DOCK
                       and self.remaining_wh <= self.energy_to_dock_wh + cfg.shield_margin_wh)
        if reserve_hit and self.dock_in_reach:
            shield = True
            outcome = Outcome.SHIELD
        elif reserve_hit or act is Action.RETURN_DOCK:
            # reserve_hit here means stranded: the dock is out of reach, so heading home
            # runs the battery flat. That is a battery failure, not a shield intervention.
            outcome = Outcome.HOME_NO_OBJECT if self._drive_to(self.dock) else Outcome.BATTERY_DEAD
        elif act is Action.FOLLOW_PLANNER:
            outcome = self._go_to_room(self.planner_room)
        else:
            llm_called = True
            self._last_query_s = self.time_s
            if not self._use_energy(cfg.llm_call_wh, 0.0):
                outcome = Outcome.BATTERY_DEAD
            elif act is Action.ASK_WAIT:
                if self._use_energy(cfg.idle_w * self.latency_s / 3600.0, self.latency_s):
                    outcome = self._go_to_room(self.llm_room)
                else:
                    outcome = Outcome.BATTERY_DEAD
            else:
                outcome, wasted = self._ask_drive()

        if outcome is None and self.decisions >= cfg.max_decisions:
            outcome = Outcome.TIMEOUT
        terminated = outcome is not None
        reward = step_reward(self._step_wh, self._step_s, cfg.reward)
        info = {
            "elapsed_s": float(self._step_s),
            "energy_wh": float(self._step_wh),
            "llm_called": llm_called,
            "llm_agreed": llm_called and self.llm_room == self.planner_room,
            "shield_intervened": shield,
            "wasted_distance_m": float(wasted),
            "object_found": self.object_found,
        }
        if terminated:
            reward += terminal_reward(outcome, cfg.reward)
            info["outcome"] = outcome.value
            info["path_length_m"] = float(self.path_length_m)
            info["optimal_path_m"] = 2.0 * _dist(self.dock, self.rooms[self.object_room])
            self._done = True
        else:
            self._new_decision_point()
        return self._observation(), float(reward), terminated, False, info

    # ------------------------------------------------------------ state
    @property
    def energy_to_dock_wh(self) -> float:
        return self.cfg.drive_wh_per_m * _dist(self.pos, self.dock)

    @property
    def dock_in_reach(self) -> bool:
        """The remaining energy still gets the robot home (same tolerance as driving)."""
        return self.energy_to_dock_wh <= self.remaining_wh + _EPS

    @property
    def unvisited(self) -> np.ndarray:
        return np.flatnonzero(~self.visited)

    def _new_decision_point(self):
        """Draw this decision point's ambiguity, latency and (hidden) LLM answer."""
        cfg, rng = self.cfg, self.np_random
        unvisited = self.unvisited
        d = np.hypot(*(self.rooms[unvisited] - self.pos).T)
        self.planner_room = int(unvisited[np.argmin(d)])
        self.ambiguity = float(rng.uniform())
        expected = cfg.llm_latency_base_s + cfg.llm_latency_per_room_s * len(unvisited)
        self.expected_latency_s = min(expected, cfg.llm_latency_max_s)
        jitter = rng.uniform(1.0 - cfg.llm_latency_jitter, 1.0 + cfg.llm_latency_jitter)
        self.latency_s = min(self.expected_latency_s * jitter, cfg.llm_latency_max_s)
        acc = cfg.acc_clear + (cfg.acc_ambiguous - cfg.acc_clear) * self.ambiguity
        correct = rng.uniform() < acc
        others = unvisited[unvisited != self.object_room]
        if correct or len(others) == 0:
            self.llm_room = self.object_room
        else:
            self.llm_room = int(others[rng.integers(len(others))])

    def _observation(self) -> np.ndarray:
        cfg, unvisited = self.cfg, self.unvisited
        since = (1.0 if self._last_query_s is None
                 else (self.time_s - self._last_query_s) / cfg.time_norm_s)
        obs = Observation(
            battery_frac=self.remaining_wh / self.capacity_wh,
            energy_to_dock=self.energy_to_dock_wh / self.capacity_wh,
            explored_frac=float(self.visited.mean()),
            frontier_count=len(unvisited) / cfg.n_rooms_max,
            top_frontier_angle_spread=self._angle_spread(unvisited) / math.pi,
            llm_score_ambiguity=self.ambiguity,
            expected_llm_latency=self.expected_latency_s / cfg.llm_latency_max_s,
            time_since_last_query=since,
        )
        return np.clip(obs.to_array(), 0.0, 1.0).astype(np.float32)

    def _angle_spread(self, unvisited) -> float:
        """Angle (rad) between the directions to the two nearest unvisited rooms."""
        if len(unvisited) < 2:
            return 0.0
        vecs = self.rooms[unvisited] - self.pos
        d = np.hypot(vecs[:, 0], vecs[:, 1])
        i, j = np.argsort(d, kind="stable")[:2]
        if d[i] == 0.0 or d[j] == 0.0:
            return 0.0
        cos = float(np.dot(vecs[i], vecs[j]) / (d[i] * d[j]))
        return math.acos(min(1.0, max(-1.0, cos)))

    # ----------------------------------------------------------- motion
    def _use_energy(self, wh: float, seconds: float) -> bool:
        """Spend energy over a fixed time; False (and stop there) if the battery runs out."""
        if wh > self.remaining_wh + _EPS:
            seconds *= self.remaining_wh / wh
            wh = self.remaining_wh
            alive = False
        else:
            alive = True
        self.remaining_wh = max(self.remaining_wh - wh, 0.0)
        self._step_wh += wh
        self._step_s += seconds
        self.time_s += seconds
        return alive

    def _drive_to(self, target, max_m: float = math.inf) -> bool:
        """Drive straight toward target (at most max_m). False if the battery runs out."""
        full = _dist(self.pos, target)
        metres = min(full, max_m)
        need = self.cfg.drive_wh_per_m * metres
        alive = need <= self.remaining_wh + _EPS
        if not alive:
            metres *= self.remaining_wh / need
        if alive and metres >= full:
            new_pos = np.array(target, dtype=np.float64)
        else:
            new_pos = self.pos + (np.asarray(target) - self.pos) * (metres / full)
        self._use_energy(self.cfg.drive_wh_per_m * metres, metres / self.cfg.speed_mps)
        self.pos = new_pos
        self.path_length_m += metres
        return alive

    def _go_to_room(self, room: int):
        """Drive to a room and look there. Returns the outcome if the episode ends."""
        if not self._drive_to(self.rooms[room]):
            return Outcome.BATTERY_DEAD
        return self._look(room)

    def _look(self, room: int):
        """Mark a room visited; if it has the object, return to the dock."""
        self.visited[room] = True
        if room != self.object_room:
            return None
        self.object_found = True
        return Outcome.SUCCESS if self._drive_to(self.dock) else Outcome.BATTERY_DEAD

    def _ask_drive(self):
        """ASK_DRIVE after the call is paid. Returns (outcome or None, wasted metres)."""
        planner, target = self.planner_room, self.llm_room
        start = self.pos.copy()
        lead_m = self.cfg.speed_mps * self.latency_s  # driven before the answer arrives
        d_planner = _dist(start, self.rooms[planner])
        if not self._drive_to(self.rooms[planner], max_m=lead_m):
            return Outcome.BATTERY_DEAD, 0.0
        driven = min(lead_m, d_planner)
        if d_planner <= lead_m:  # reached the planner's room before the answer
            outcome = self._look(planner)
            if self.object_found:
                return outcome, 0.0
            wait_s = max(self.latency_s - d_planner / self.cfg.speed_mps, 0.0)
            if not self._use_energy(self.cfg.idle_w * wait_s / 3600.0, wait_s):
                return Outcome.BATTERY_DEAD, 0.0
            if target == planner:
                return None, 0.0
        elif target == planner:  # the LLM agrees: carry on
            return self._go_to_room(planner), 0.0
        wasted = driven + _dist(self.pos, self.rooms[target]) - _dist(start, self.rooms[target])
        return self._go_to_room(target), max(wasted, 0.0)
