"""Gymnasium env on occupancy-grid floor plans; one step = one decision point.

A drop-in replacement for experiments/mock_env.py: the same 8 Observation
features with the same meaning and scaling, the same StepInfo keys, the same
Outcome rules (shield, stranded, automatic return, ASK_DRIVE accounting) and
the same reward. What it adds: real floor plans (sim2d/floorplan.py), a robot
map that starts UNKNOWN and is revealed by a line-of-sight sensor
(sim2d/sensor.py), and the team's own algorithms on that map:
core.frontier.detect_frontiers, core.planner.astar, core.battery.Battery,
core.shield.SafetyShield and core.reward.

Action i means ACTION_SETS[n_actions][i]:
- FOLLOW_PLANNER: drive the A* path to the planner's frontier (frontiers[0],
  the straight-line nearest), scanning at every cell.
- ASK_WAIT: one LLM call, idle for its latency, then drive to its top frontier.
- ASK_DRIVE: one LLM call; drive toward the planner's frontier during the
  latency; if the LLM disagrees, turn to its frontier from wherever the robot
  got to (wasted_distance_m = extra distance versus going straight there).
- RETURN_DOCK: drive home without scanning; Outcome.HOME_NO_OBJECT.
With fewer than 2 frontiers an ASK sends no query and acts as FOLLOW_PLANNER.
The target counts as found when a scan reveals its cell; the robot then
returns to the dock in the same step (SUCCESS on arrival, BATTERY_DEAD if the
energy runs out). Every Outcome ends the episode with terminated=True;
truncated is always False.
"""
from __future__ import annotations

import math
import warnings

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.battery import Battery
from core.features import (DecisionState, angle_spread, attach_nearby_objects, build_observation,
                           expected_latency_s, frontier_scores, nearest_first, observation_vector,
                           score_ambiguity)
from core.frontier import detect_frontiers
from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid
from core.llm.base import FrontierRanker, LLMAnswer
from core.planner import astar, path_length
from core.reward import Outcome
from core.shield import SafetyShield
from core.types import ACTION_SETS, OBS_DIM, Action, Cell
from sim2d.config import MIXED, Sim2DConfig
from sim2d.floorplan import FloorPlan, make_floorplan, see_and_return_optimal_m
from sim2d.llm_sim import SimulatedRanker, prompt_key
from sim2d.logic import DEAD, EPS, FOUND, drive_path, finish_step
from sim2d.sensor import RaySensor

RESET_OPTIONS = ("battery_size", "floorplan", "battery_wh")
SHIELD_STUB_MESSAGE = ("core/shield.py SafetyShield.filter (issue #9) is not written yet; "
                       "set sim.shield_enabled=false to run without it")


def _never(cell) -> bool:
    return False


class TDGHEnv(gym.Env):
    """The 2D simulator. See the module docstring for the rules.

    TDGHEnv(config=None, n_actions=4, battery_size=None, *, ranker=None, shield=None):
    config is a Sim2DConfig or a dict of its fields; battery_size overrides
    config.battery_size ("mixed" draws a size at every reset: for evaluation,
    since the observation does not show the capacity); ranker defaults to a
    SimulatedRanker built from the config (a recorded or live ranker can be
    injected: each call is charged the latency and energy its answer reports);
    shield defaults to SafetyShield(shield_margin_wh, min_obstacle_dist_m).
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Sim2DConfig | dict | None = None, n_actions: int = 4,
                 battery_size: str | None = None, *, ranker: FrontierRanker | None = None,
                 shield: SafetyShield | None = None):
        if config is None:
            config = Sim2DConfig()
        elif isinstance(config, dict):
            config = Sim2DConfig.from_dict(config)
        if n_actions not in ACTION_SETS:
            raise ValueError(f"n_actions must be one of {sorted(ACTION_SETS)}, got {n_actions}")
        battery_size = battery_size or config.battery_size
        if battery_size != MIXED and battery_size not in config.battery_wh:
            raise ValueError(f"unknown battery_size {battery_size!r}")
        self.cfg = config
        self.n_actions = n_actions
        self.actions = ACTION_SETS[n_actions]
        self.battery_size = battery_size
        self.action_space = spaces.Discrete(n_actions)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        res = config.resolution_m
        self.sensor = RaySensor(config.sensor_range_m / res, config.n_rays, res)
        self.ranker = ranker if ranker is not None else SimulatedRanker.from_config(config)
        self.shield = shield if shield is not None else SafetyShield(config.shield_margin_wh,
                                                                     config.min_obstacle_dist_m)
        self.scales = config.obs_scales()
        self._done = True
        self._warned_call_energy = False

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        """Start an episode on a new floor plan drawn from the seed.

        options (all optional): "battery_size" (this episode only); for tests
        "floorplan" (a FloorPlan, e.g. from sim2d.floorplan.from_ascii) and
        "battery_wh" (starting energy, in (0, capacity of the battery size]).
        Every option is checked before the old episode is replaced (as in the
        mock), and a reset that raises leaves nothing to step: step() raises
        until a reset succeeds.
        """
        self._done = True
        super().reset(seed=seed)
        opts = dict(options or {})
        unknown = set(opts) - set(RESET_OPTIONS)
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        cfg, rng = self.cfg, self.np_random
        res = cfg.resolution_m
        plan = opts.get("floorplan")
        if plan is not None and not isinstance(plan, FloorPlan):
            raise ValueError("the floorplan option must be a sim2d.floorplan.FloorPlan")
        if plan is not None and abs(plan.resolution - res) > 1e-12:
            raise ValueError(f"floorplan resolution {plan.resolution} != resolution_m {res}")
        size = opts.get("battery_size", self.battery_size)
        if size != MIXED and size not in cfg.battery_wh:
            raise ValueError(f"unknown battery_size {size!r}")
        start_wh = float(opts["battery_wh"]) if "battery_wh" in opts else None

        # The plan comes first, so it depends only on the seed (not on the battery size).
        if plan is None:
            plan = make_floorplan(rng, cfg, self.sensor)
        elif plan.optimal_path_m is None:
            plan.optimal_path_m = see_and_return_optimal_m(plan.grid, res, plan.dock, plan.target_cell,
                                                           self.sensor)
        if size == MIXED:
            sizes = list(cfg.battery_wh)
            size = sizes[int(rng.integers(len(sizes)))]
        params = cfg.battery_params(size)
        if start_wh is not None and not 0.0 < start_wh <= params.capacity_wh:
            raise ValueError(f"battery_wh must be in (0, {params.capacity_wh}], got {start_wh}")

        # Every option is valid: from here on the new episode replaces the old one.
        self.battery = Battery(params)
        self.capacity_wh = params.capacity_wh
        if start_wh is not None:
            self._drain_wh(self.capacity_wh - start_wh)
        self.plan = plan
        self.dock: Cell = plan.dock
        self.pos: Cell = plan.dock
        self.known = OccupancyGrid(np.full(plan.grid.shape, UNKNOWN, dtype=np.int8), res)
        self._scratch = OccupancyGrid(np.full(plan.grid.shape, UNKNOWN, dtype=np.int8), res)
        self._obj_names = [name for name, _ in plan.objects]
        cells = np.array([cell for _, cell in plan.objects], dtype=np.int64).reshape(-1, 2)
        self._obj_rows, self._obj_cols = cells[:, 0], cells[:, 1]
        self.object_found = False
        self.time_s = 0.0
        self.path_length_m = 0.0
        self.decisions = 0
        self._last_query_s = None
        self._step_s = 0.0
        self._llm_called = self._llm_agreed = False
        self.end_cause: str | None = None  # diagnostic: why the episode ended (calibrate_sim.py)
        self.llm_energy_wh = 0.0  # diagnostic: the call energy the ranker's answers reported
        self._why_dead: str | None = None
        self._stranded = self._auto_home = False
        if hasattr(self.ranker, "rng"):
            self.ranker.rng = rng  # deterministic answers per seed and action sequence

        self._scan(self.pos)
        if self.object_found:
            raise ValueError("the target is visible from the dock; move it out of sight")
        frontiers = self._frontiers()
        if not frontiers:  # generated plans never get here (make_floorplan redraws such layouts)
            raise ValueError(f"the dock scan leaves no frontier of frontier_min_size="
                             f"{cfg.frontier_min_size} cells: nothing to explore")
        self._decision_point(frontiers)
        self._done = False
        info = {"battery_size": size, "capacity_wh": self.capacity_wh, "n_rooms": len(plan.rooms),
                "target_object": plan.target_name, "grid_shape": tuple(plan.grid.shape)}
        return self._obs.copy(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is over (or never started); call reset()")
        index = int(action)
        if not 0 <= index < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}")
        act = self.actions[index]
        if act in (Action.ASK_WAIT, Action.ASK_DRIVE) and len(self.frontiers) < 2:
            act = Action.FOLLOW_PLANNER  # nothing to rank: no query is sent (core/llm/live.py)
        before_wh = self.battery.remaining_wh
        self._step_s = 0.0
        self._llm_called = self._llm_agreed = False
        self.decisions += 1
        wasted = 0.0

        outcome, shielded, run = self._check_shield(act)
        if run:
            if act is Action.RETURN_DOCK:
                outcome = self._go_home(found=False)
            elif act is Action.FOLLOW_PLANNER:
                outcome = self._go_to(self.frontiers[0].centroid)
            elif act is Action.ASK_WAIT:
                outcome = self._ask_wait()
            else:
                outcome, wasted = self._ask_drive()
        if outcome is None:
            outcome = self._new_decision_point()
        if outcome is not None:
            self.end_cause = self._end_cause(outcome)

        info = {
            "elapsed_s": float(self._step_s),
            "energy_wh": float(before_wh - self.battery.remaining_wh),
            "llm_called": bool(self._llm_called),
            "llm_agreed": bool(self._llm_called and self._llm_agreed),
            "shield_intervened": bool(shielded),
            "wasted_distance_m": float(wasted),
            "object_found": bool(self.object_found),
        }
        reward, terminated, truncated = finish_step(outcome, info, self.cfg.reward,
                                                    self.path_length_m, self.plan.optimal_path_m)
        self._done = terminated
        return self._obs.copy(), reward, terminated, truncated, info

    # ------------------------------------------------------------ decision points
    def _new_decision_point(self) -> Outcome | None:
        """After a step without an outcome: end the episode here, or build the next observation."""
        if self.battery.depleted and self.pos != self.dock:
            self._why_dead = "empty"
            return Outcome.BATTERY_DEAD  # exactly empty away from the dock (ROS tick does the same)
        frontiers = self._frontiers()
        if not frontiers:
            self._auto_home = True
            return self._go_home(found=False)  # explored everything reachable (ROS: no frontiers left)
        if self.decisions >= self.cfg.max_decisions:
            return Outcome.TIMEOUT
        self._decision_point(frontiers)
        return None

    def _frontiers(self):
        """Frontiers on the robot map, in the planner's order (nearest first).

        core.frontier.frontier_groups loops in Python over every FREE cell
        (about 9 us each, 4 ms per call at 40 x 32 cells). Workaround: a
        scratch copy in which FREE cells with no UNKNOWN 4-neighbour are
        OCCUPIED gives exactly the same groups and representatives (only
        frontier cells stay FREE, and only they are grouped) about 6x faster.
        tests/test_sim2d.py checks the equivalence.
        """
        grid = self.known
        if self.cfg.masked_frontiers:
            data = self.known.data
            unknown = data == UNKNOWN
            near = np.zeros_like(unknown)
            near[1:, :] |= unknown[:-1, :]
            near[:-1, :] |= unknown[1:, :]
            near[:, 1:] |= unknown[:, :-1]
            near[:, :-1] |= unknown[:, 1:]
            scratch = self._scratch.data
            np.copyto(scratch, data)
            scratch[(data == FREE) & ~near] = OCCUPIED
            grid = self._scratch
        return nearest_first(detect_frontiers(grid, self.cfg.frontier_min_size), self.pos)

    def _decision_point(self, frontiers) -> None:
        """Attach seen objects, then build the observation the policy acts on."""
        cfg, b = self.cfg, self.battery
        res = cfg.resolution_m
        seen = self.known.data[self._obj_rows, self._obj_cols] != UNKNOWN
        objects = [(self._obj_names[i], (int(self._obj_rows[i]), int(self._obj_cols[i])))
                   for i in np.flatnonzero(seen)]
        self.frontiers = attach_nearby_objects(frontiers, objects, cfg.nearby_radius_m / res,
                                               cfg.max_objects_per_frontier)
        shown = self.frontiers[:cfg.llm_max_frontiers]
        self.ambiguity = score_ambiguity(frontier_scores(shown, self.plan.target_name))
        # Drive energy of the A* path home on the robot map: finite by the sensor's guarantee, 0 only
        # at the dock. Never a stand-in 0 for "unknown" (build_observation refuses NaN).
        self.e_dock_wh = b.energy_for_distance(path_length(self._path(self.pos, self.dock), res))
        self.expected_latency_s = expected_latency_s(len(shown), cfg.llm_latency_base_s,
                                                     cfg.llm_latency_per_frontier_s, cfg.llm_latency_max_s)
        if len(self.frontiers) >= 2:
            spread = angle_spread(self.pos, self.frontiers[0].centroid, self.frontiers[1].centroid)
        else:
            spread = 0.0
        since = None if self._last_query_s is None else self.time_s - self._last_query_s
        state = DecisionState(
            remaining_wh=b.remaining_wh, capacity_wh=b.p.capacity_wh, energy_to_dock_wh=self.e_dock_wh,
            known_area_m2=float(np.count_nonzero(self.known.data != UNKNOWN)) * res * res,
            n_frontiers=len(self.frontiers), spread_rad=spread, ambiguity=self.ambiguity,
            expected_latency_s=self.expected_latency_s, since_query_s=since)
        self._obs = observation_vector(build_observation(state, self.scales))

    def _end_cause(self, outcome: Outcome) -> str:
        """The outcome, with failure causes split out (for calibration tables, not the policy)."""
        if outcome is Outcome.BATTERY_DEAD:
            if self._stranded:
                return "stranded"
            if self.object_found:
                return "dead_with_object"  # on the automatic way home
            return f"dead_{self._why_dead}"
        if outcome is Outcome.HOME_NO_OBJECT and self._auto_home:
            return "no_frontier"
        return outcome.value

    def _check_shield(self, act):
        """(outcome, shield_intervened, run_the_action), once per decision point (mock_env.py:244-252).

        Training rule (core/reward.py): an intervention with the dock still in
        reach ends the episode at once as SHIELD (no movement, 0 Wh, 0 s); a
        collision stop (safe action None) is treated the same way. If the dock
        is already out of reach the shield cannot help: the robot heads home
        and runs flat, BATTERY_DEAD, not counted as an intervention.
        """
        if not self.cfg.shield_enabled:
            return None, False, True
        try:
            _, intervened = self.shield.filter(act, self.battery.remaining_wh, self.e_dock_wh,
                                               self.nearest_obstacle_m)
        except NotImplementedError as e:
            raise NotImplementedError(SHIELD_STUB_MESSAGE) from e
        if not intervened:
            return None, False, True
        if self.e_dock_wh <= self.battery.remaining_wh + EPS:
            return Outcome.SHIELD, True, False
        self._stranded = True
        return self._go_home(found=False), False, False

    # ------------------------------------------------------------ sensing and motion
    def _scan(self, cell: Cell) -> None:
        self.nearest_obstacle_m = self.sensor.scan(self.plan.grid, self.known.data, cell)
        if self.known.data[self.plan.target_cell] != UNKNOWN:
            self.object_found = True

    def _look(self, cell: Cell) -> bool:
        """Scan from the cell just reached; True once the target is visible."""
        self._scan(cell)
        return self.object_found

    def _path(self, start: Cell, goal: Cell) -> list[Cell]:
        """The team's A* on the robot map (unknown cells blocked)."""
        path = astar(self.known, start, goal)
        if path is None:  # the sensor guarantees every known FREE cell is reachable
            raise RuntimeError(f"A* found no path from {start} to {goal} on the robot map")
        return path

    def _path_m(self, start: Cell, goal: Cell) -> float:
        return path_length(self._path(start, goal), self.cfg.resolution_m)

    def _add_time(self, seconds: float) -> None:
        self._step_s += seconds
        self.time_s += seconds

    def _drive(self, path: list[Cell], sense: bool = True, max_cells: int | None = None) -> str:
        """Drive a path with sim2d.logic.drive_path; keeps pos, distance and time up to date."""
        reason, cell, metres = drive_path(path, self.battery, self.cfg.resolution_m,
                                          self._look if sense else _never, max_cells)
        self.pos = cell
        self.path_length_m += metres
        self._add_time(metres / self.cfg.speed_mps)
        if reason == DEAD:
            self._why_dead = "exploring" if sense else "going_home"
        return reason

    def _drain_wh(self, wh: float) -> None:
        """Use an arbitrary amount of energy (the battery_wh option, a ranker's own call energy).
        core.battery has no public drain for a Wh amount, so this drains it as driving; one drain
        keeps its total right (ask Jiayi for drain_llm_call(wh=None))."""
        if wh <= 0:
            return
        p = self.battery.p
        if p.drive_wh_per_m > 0:
            self.battery.drain_drive(wh / p.drive_wh_per_m)
        elif p.idle_w > 0:
            self.battery.drain_idle(wh * 3600.0 / p.idle_w)
        else:
            raise ValueError("the battery_wh option needs drive_wh_per_m > 0 or idle_w > 0")

    def _idle(self, seconds: float) -> bool:
        """Stand still for `seconds` at idle power. False (battery empty) if it cannot pay for all of it;
        then only the affordable share of the time passes (mock_env.py _use_energy)."""
        b = self.battery
        need = b.p.idle_w * seconds / 3600.0
        if need <= b.remaining_wh + EPS:
            b.drain_idle(seconds)
            self._add_time(seconds)
            return True
        affordable_s = seconds * b.remaining_wh / need
        b.drain_idle(seconds)  # more than is left: empties the battery
        self._add_time(affordable_s)
        self._why_dead = "waiting"
        return False

    def _ask_llm(self) -> LLMAnswer | None:
        """Send the query (planner order, at most llm_max_frontiers) and pay for the call.

        The call is charged the energy its answer reports (the simulated ranker
        reports llm_call_wh; a recorded or live ranker its measured energy). The
        caller charges the latency (idling or driving). Returns the answer, or
        None when the battery cannot pay (it is then empty): llm_call_wh is the
        "can I afford to ask" check before the query, the answer's own energy
        the charge after it. Sets llm_called, llm_agreed and the query time.
        """
        b = self.battery
        self._llm_called = True
        self._last_query_s = self.time_s  # the start of the call
        if b.p.llm_call_wh > b.remaining_wh + EPS:
            b.drain_llm_call()
            self._why_dead = "paying_call"
            return None
        shown = self.frontiers[:self.cfg.llm_max_frontiers]
        answer = self.ranker.rank(shown, self.plan.target_name, prompt_key(shown, self.plan.target_name))
        ranking = [int(i) for i in answer.ranking]
        if sorted(ranking) != list(range(len(shown))):
            raise ValueError(f"the ranker must return a permutation of range({len(shown)}), got {ranking}")
        latency_s, energy_wh = float(answer.latency_s), float(answer.energy_wh)
        if not all(math.isfinite(v) and v >= 0.0 for v in (latency_s, energy_wh)):
            raise ValueError(f"the ranker must report latency_s and energy_wh >= 0, got {latency_s}, {energy_wh}")
        self.llm_energy_wh += energy_wh
        if not self._pay_call(energy_wh):
            self._why_dead = "paying_call"
            return None
        self._llm_agreed = ranking[0] == 0
        return LLMAnswer(ranking, latency_s, energy_wh)

    def _pay_call(self, wh: float) -> bool:
        """Charge one call's energy; False (the battery is then empty) if it cannot be paid."""
        b = self.battery
        affordable = wh <= b.remaining_wh + EPS
        if wh == b.p.llm_call_wh:
            b.drain_llm_call()  # the team's fixed-cost drain: the simulated ranker's case
            return affordable
        if not self._warned_call_energy:
            self._warned_call_energy = True
            warnings.warn(f"the ranker reports {wh:.4g} Wh per call but sim llm_call_wh is "
                          f"{b.p.llm_call_wh:.4g} Wh: calls are charged what the ranker reports, and "
                          "llm_call_wh only decides whether a call is affordable. Set llm_call_wh to the "
                          "measured value.", RuntimeWarning, stacklevel=4)
        self._drain_wh(wh)
        return affordable

    def _go_to(self, goal: Cell) -> Outcome | None:
        """Explore toward goal along A*: None on arrival, else the episode's outcome."""
        reason = self._drive(self._path(self.pos, goal))
        if reason == DEAD:
            return Outcome.BATTERY_DEAD
        if reason == FOUND:
            return self._go_home(found=True)
        return None

    def _go_home(self, found: bool) -> Outcome:
        """Drive the A* path home without scanning (like the mock and ROS go_home)."""
        reason = self._drive(self._path(self.pos, self.dock), sense=False)
        if reason == DEAD:
            return Outcome.BATTERY_DEAD
        return Outcome.SUCCESS if found else Outcome.HOME_NO_OBJECT

    def _lead_drive(self, latency_s: float) -> Outcome | None:
        """ASK_DRIVE while the LLM thinks: drive toward the planner's frontier for latency_s,
        scanning every cell, then wait out the rest of the latency (if the frontier was reached
        first, or for the leftover of under one cell). The outcome if the episode ends, else None."""
        cfg = self.cfg
        max_cells = int(cfg.speed_mps * latency_s / cfg.resolution_m + 1e-9)
        start_m = self.path_length_m
        reason = self._drive(self._path(self.pos, self.frontiers[0].centroid), max_cells=max_cells)
        if reason == DEAD:
            return Outcome.BATTERY_DEAD
        if reason == FOUND:
            return self._go_home(found=True)
        driven_s = (self.path_length_m - start_m) / cfg.speed_mps
        if not self._idle(max(latency_s - driven_s, 0.0)):
            return Outcome.BATTERY_DEAD
        return None

    # ------------------------------------------------------------ the two asks
    def _ask_wait(self) -> Outcome | None:
        """ASK_WAIT: ask once, stand still for the answer's latency, then go to the LLM's top frontier.

        Return what self._go_to returns (None, or the Outcome if the episode
        ended), or Outcome.BATTERY_DEAD when the call or the wait cannot be paid.
        """
        answer = self._ask_llm()
        if answer is None:
            return Outcome.BATTERY_DEAD
        if not self._idle(answer.latency_s):
            return Outcome.BATTERY_DEAD
        goal = self.frontiers[answer.ranking[0]].centroid
        return self._go_to(goal)

    def _ask_drive(self) -> tuple[Outcome | None, float]:
        """ASK_DRIVE: keep driving toward the planner's frontier while the LLM thinks.

        Return (outcome or None, wasted metres). If the call or the lead ends
        the episode: (that outcome, 0.0). Agreeing costs nothing extra;
        disagreeing wastes (driven since the start + from here to the LLM's
        frontier - straight there from the start), never below 0.
        """
        answer = self._ask_llm()
        if answer is None:
            return Outcome.BATTERY_DEAD, 0.0
        choice = answer.ranking[0]
        llm_goal = self.frontiers[choice].centroid
        direct_m = self._path_m(self.pos, llm_goal)
        start_m = self.path_length_m
        outcome = self._lead_drive(answer.latency_s)
        if outcome is not None:
            return outcome, 0.0
        if choice == 0:
            return self._go_to(self.frontiers[0].centroid), 0.0
        wasted_m = self.path_length_m - start_m + self._path_m(self.pos, llm_goal) - direct_m
        return self._go_to(llm_goal), max(wasted_m, 0.0)