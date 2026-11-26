"""Tests for the 2D simulator: core/features.py, sim2d/ and its harness wiring.

TestScaffold checks the env end to end. A test that needs a function which
still raises NotImplementedError (see PARTS) is skipped with "<function> is
not implemented yet" instead of failing.

Most env scenarios run on LINE, a 1-cell corridor, where every number can be
worked out by hand: 0.5 m cells, 0.2 m/s (2.5 s per cell), 0.01 Wh/m (0.005 Wh
per cell), idle 4 W, 0.05 Wh per LLM call. The dock is at (1, 13); after the
dock scan the planner's frontiers, nearest first, are (1, 17), (1, 8), (1, 6),
(1, 20).
"""
import copy
import dataclasses
import functools
import hashlib
import json
import math
import time
import warnings
from collections import Counter, deque

import numpy as np
import pytest
from gymnasium.utils import seeding
from gymnasium.utils.env_checker import check_env

import experiments.config as experiment_config
import sim2d.config as sim_config
from core.battery import Battery, BatteryParams
from core.features import (ROOM_CUES, ROOM_TARGETS, TARGET_ROOM, DecisionState, ObsScales, angle_spread,
                           attach_nearby_objects, build_observation, expected_latency_s,
                           frontier_scores, nearest_first, observation_vector, relatedness,
                           score_ambiguity)
from core.frontier import detect_frontiers
from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid
from core.planner import astar, path_length
from core.policies.baselines import (AlwaysAskDrive, AlwaysAskWait, ConfidenceThreshold,
                                     HandTunedRule, NeverAsk, PeriodicAsk)
from core.policies.dqn import DQNAgent, make_features
from core.reward import Outcome, RewardConfig, step_reward, terminal_reward
from core.shield import SafetyShield
from core.types import (ACTION_SETS, BATTERY_FIELDS, OBS_DIM, OBS_FIELDS, Action, Frontier,
                        Observation, StepInfo)
from experiments import calibrate_sim, evaluate
from experiments.config import TrainConfig, config_to_dict, load_config, resolve_sim
from experiments.harness import episode_seed, evaluate_policy, make_env, run_episode, summarise, train
from experiments.mock_env import MockTDGHEnv
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv
from sim2d.floorplan import from_ascii, make_floorplan, see_and_return_optimal_m, to_ascii
from sim2d.llm_sim import ForcedRanker, SimulatedRanker, prompt_key
from sim2d.logic import ARRIVED, BUDGET, DEAD, FOUND, drive_path, finish_step
from sim2d.sensor import RaySensor

A4 = {a: ACTION_SETS[4].index(a) for a in ACTION_SETS[4]}  # Action -> index (4 actions)
LAST_STEP_KEYS = {"outcome", "path_length_m", "optimal_path_m"}
STEP_KEYS = set(StepInfo.__annotations__) - LAST_STEP_KEYS
CELL_WH, CELL_S = 0.005, 2.5      # one 0.5 m cell at 0.01 Wh/m and 0.2 m/s
CALL_WH, IDLE_WH_PER_S = 0.05, 4.0 / 3600.0
# sha256 of the first 20 test-split floor plans (seed 0), optimal_path_m included. If this fails, the
# generator changed (or numpy's random streams did): trained policies then see different "unseen" maps.
PINNED_TEST_PLANS = "283d5f3e00a82dd71640d8b4b5a639f817f4afd5a93b581520dd762d3c938d74"

PARTS = {0: "SafetyShield.filter", 1: "score_ambiguity", 2: "build_observation",
           3: "drive_path", 4: "finish_step", 5: "TDGHEnv._ask_wait", 6: "TDGHEnv._ask_drive"}


# ------------------------------------------------------------------ maps and envs

def line_plan(target_col=27, width=30, objects=None, target_name="mug"):
    """LINE: one row of free cells between walls, dock at (1, 13), target at (1, target_col)."""
    row = ["#"] + ["."] * (width - 2) + ["#"]
    row[13], row[target_col] = "D", "T"
    for col, letter in (objects or {}).items():
        row[col] = letter
    text = "\n".join(["#" * width, "".join(row), "#" * width])
    names = {"f": "fridge", "s": "sofa", "k": "sink", "b": "bed"}
    return from_ascii(text, objects=names, target_name=target_name)


def line_env(ranker=None, shield=None, n_actions=4, battery_wh=None, target_col=27, width=30,
             **overrides):
    """A TDGHEnv reset on LINE with a 2 Wh battery (or battery_wh to start lower)."""
    cfg = {"battery_wh": {"medium": 2.0}, **overrides}
    env = TDGHEnv(cfg, n_actions=n_actions, ranker=ranker, shield=shield)
    options = {"floorplan": line_plan(target_col, width)}
    if battery_wh is not None:
        options["battery_wh"] = battery_wh
    env.reset(seed=0, options=options)
    return env


def frontier_cells(env):
    return [f.centroid for f in env.frontiers]


@functools.lru_cache(maxsize=None)
def implemented(n: int) -> bool:
    """False while part n's function still raises NotImplementedError."""
    try:
        if n == 0:
            SafetyShield(0.1, 0.1).filter(Action.FOLLOW_PLANNER, 1.0, 0.0, 5.0)
        elif n == 1:
            score_ambiguity([0.0, 1.0])
        elif n == 2:
            build_observation(DecisionState(1.0, 1.0, 0.0, 1.0, 1, 0.0, 0.0, 0.0, None),
                              ObsScales(20, 30.0, 300.0, 320.0))
        elif n == 3:
            drive_path([(1, 1)], Battery(BatteryParams(1.0, 0.0, 0.0, 0.0)), 0.5, lambda c: False)
        elif n == 4:
            finish_step(None, {"energy_wh": 0.0, "elapsed_s": 0.0}, RewardConfig(), 0.0, 0.0)
        else:
            if not all(implemented(k) for k in (1, 2, 3, 4)):
                return False
            env = line_env(ranker=ForcedRanker([0, 1], latency_s=1.0), shield_enabled=False)
            env._ask_wait() if n == 5 else env._ask_drive()
    except NotImplementedError:
        return False
    return True


def require(*parts):
    for n in parts:
        if not implemented(n):
            pytest.skip(f"{PARTS[n]} is not implemented yet")


def require_env(shield=True):
    """Env tests need parts 1-4 (reset and step call them) and, with the default shield, part 0."""
    require(*((0,) if shield else ()), 1, 2, 3, 4)


def allowed_actions(n_actions):
    """Action indices whose code exists (ASK_WAIT needs part 5, ASK_DRIVE part 6)."""
    acts = ACTION_SETS[n_actions]
    skip = set()
    if not implemented(5):
        skip.add(Action.ASK_WAIT)
    if not implemented(6):
        skip.add(Action.ASK_DRIVE)
    return [i for i, a in enumerate(acts) if a not in skip]


class FakeShield:
    """Fires (RETURN_DOCK, True) for any other action while .on; RETURN_DOCK passes. Counts calls."""

    def __init__(self, on=True, stop=False):
        self.on, self.stop, self.calls = on, stop, 0

    def filter(self, action, remaining_wh, energy_to_dock_wh, nearest_obstacle_m):
        self.calls += 1
        if self.on and action != Action.RETURN_DOCK:
            return (None, True) if self.stop else (Action.RETURN_DOCK, True)
        return action, False


def plan_rng(seed):
    """The generator env.reset(seed=seed) uses."""
    return seeding.np_random(seed)[0]


# ------------------------------------------------------------------ scaffold

@pytest.fixture(scope="module")
def rollouts():
    """Random episodes on generated plans, every step recorded (shared by the invariant tests)."""
    if not all(implemented(k) for k in (0, 1, 2, 3, 4)):
        return None
    rng = np.random.default_rng(0)
    episodes = []
    sizes = ("small", "medium", "large", "mixed")
    for ep in range(80):
        n_actions = 3 if ep % 2 else 4
        env = TDGHEnv(n_actions=n_actions, battery_size=sizes[ep % 4])
        allowed = allowed_actions(n_actions)
        obs, info = env.reset(seed=1000 + ep)
        points = [dict(obs=obs, pos=env.pos, dock=env.dock, e_dock=env.e_dock_wh,
                       known=int(np.count_nonzero(env.known.data != UNKNOWN)))]
        steps, done = [], False
        capacity = env.capacity_wh
        while not done:
            before = env.battery.remaining_wh
            # Bias toward searching so episodes are long enough to test.
            action = int(rng.choice(allowed)) if rng.random() < 0.5 else 0
            obs, reward, terminated, truncated, info = env.step(action)
            steps.append(dict(obs=obs, reward=reward, terminated=terminated, truncated=truncated,
                              info=info, drop=before - env.battery.remaining_wh))
            done = terminated or truncated
            if not done:
                points.append(dict(obs=obs, pos=env.pos, dock=env.dock, e_dock=env.e_dock_wh,
                                   known=int(np.count_nonzero(env.known.data != UNKNOWN))))
        episodes.append(dict(steps=steps, points=points, capacity=capacity, remaining=env.battery.remaining_wh,
                             max_decisions=env.cfg.max_decisions, reset_info=dict(info)))
    return episodes


def need_rollouts(rollouts):
    if rollouts is None:
        require_env()
    return rollouts


class TestScaffold:
    # ---------------------------------------------------------------- features
    def test_cue_tables(self):
        cues = {name for names in ROOM_CUES.values() for name in names}
        targets = {name for names in ROOM_TARGETS.values() for name in names}
        assert set(ROOM_CUES) == set(ROOM_TARGETS) and not cues & targets

    def test_relatedness(self):
        assert relatedness("fridge", "mug") == 1.0
        assert relatedness("sink", "mug") == pytest.approx(1 / 3)
        assert relatedness("sofa", "mug") == 0.0
        assert relatedness("Fridge_2", "Mug") == 1.0  # names are normalised
        assert relatedness("teapot", "mug") == 0.0    # an unknown object is no evidence
        with pytest.raises(ValueError):
            relatedness("fridge", "chair")          # an unknown target is an error, not "no evidence"

    def test_attach_nearby_objects(self):
        frontiers = [Frontier((0, 0), 1), Frontier((0, 10), 3)]
        seen = [("fridge", (0, 2)), ("sofa", (0, 8)), ("bed", (0, 5)), ("sink", (0, 30)),
                ("oven", (1, 1)), ("tv", (0, 1)), ("lamp", (0, 3))]
        out = attach_nearby_objects(frontiers, seen, radius_cells=6.0, max_per_frontier=3)
        assert out[0].nearby_objects == ["tv", "oven", "fridge"]  # nearest first, at most 3
        assert out[1].nearby_objects == ["sofa"]                  # bed is a tie: the lower index
        assert frontiers[0].nearby_objects == [] and out[1].size == 3  # copies; input unchanged
        tie = attach_nearby_objects(frontiers, [("bed", (0, 5))], 6.0)
        assert tie[0].nearby_objects == ["bed"] and tie[1].nearby_objects == []
        assert attach_nearby_objects([], seen, 6.0) == []

    def test_frontier_scores(self):
        frontiers = [Frontier((0, 0), 1, ["sofa", "sink"]), Frontier((0, 9), 1, ["oven"]), Frontier((5, 5), 1)]
        assert frontier_scores(frontiers, "kettle") == pytest.approx([1 / 3, 1.0, 0.0])

    def test_nearest_first(self):
        fs = [Frontier((0, 5), 1), Frontier((5, 0), 4), Frontier((0, 2), 1), Frontier((0, -5), 1)]
        order = [f.centroid for f in nearest_first(fs, (0, 0))]
        assert order == [(0, 2), (5, 0), (0, -5), (0, 5)]  # ties: bigger group, then lower (row, col)

    def test_angle_spread_matches_the_ros_formula(self):
        def ros(robot_xy, a_xy, b_xy):  # tdgh_ros.fallbacks.angle_spread, already divided by pi
            ta = math.atan2(a_xy[1] - robot_xy[1], a_xy[0] - robot_xy[0])
            tb = math.atan2(b_xy[1] - robot_xy[1], b_xy[0] - robot_xy[0])
            return abs((ta - tb + math.pi) % (2 * math.pi) - math.pi) / math.pi
        rng = np.random.default_rng(0)
        for _ in range(200):
            p, a, b = (tuple(int(v) for v in rng.integers(-9, 10, 2)) for _ in range(3))
            if a == p or b == p:
                continue
            # (row, col) -> world (x = col, y = row), as core.grid.cell_to_world
            assert angle_spread(p, a, b) / math.pi == pytest.approx(ros(p[::-1], a[::-1], b[::-1]))
        assert angle_spread((0, 0), (0, 5), (5, 0)) == pytest.approx(math.pi / 2)
        assert angle_spread((0, 0), (0, 5), (0, -5)) == pytest.approx(math.pi)

    def test_expected_latency(self):
        assert expected_latency_s(1, 6.0, 1.0, 30.0) == 0.0
        assert expected_latency_s(3, 6.0, 1.0, 30.0) == 9.0
        assert expected_latency_s(50, 6.0, 1.0, 30.0) == 30.0

    def test_observation_vector(self):
        obs = Observation(1.5, -0.5, 0.2, 0.3, 0.4, 0.5, 0.6, math.inf)
        x = observation_vector(obs)
        assert x.dtype == np.float32 and x.tolist() == pytest.approx([1.0, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])
        with pytest.raises(ValueError):
            observation_vector(Observation(math.nan, 0, 0, 0, 0, 0, 0, 0))

    # ---------------------------------------------------------------- config
    def test_config_round_trip_and_validation(self):
        cfg = Sim2DConfig()
        assert Sim2DConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
        merged = Sim2DConfig.from_dict({"battery_wh": {"small": 0.5}, "reward": {"shield": -6.0}})
        assert merged.battery_wh == {**cfg.battery_wh, "small": 0.5} and merged.reward == RewardConfig(shield=-6.0)
        assert cfg.battery_params("small").capacity_wh == cfg.battery_wh["small"]
        assert cfg.obs_scales().building_area_m2 == 320.0 and cfg.grid_shape() == (32, 40)
        for bad in ({"bogus": 1}, {"reward": {"bogus": 1}}, {"n_rays": 70}, {"battery_size": "huge"},
                    {"acc_clear": 1.5}, {"llm_latency_jitter": 1.0}, {"speed_mps": 0.0},
                    {"rooms_per_side": [5, 9]}, {"building_m": [20.25, 16.0]}, {"reward": {"shield": -20.0}},
                    {"battery_wh": {"mixed": 1.0}}, {"llm_max_frontiers": 1}):
            with pytest.raises(ValueError):
                Sim2DConfig.from_dict(bad)
        assert Sim2DConfig(battery_size="mixed").battery_size == "mixed"

    def test_constructor_arguments(self):
        with pytest.raises(ValueError):
            TDGHEnv(n_actions=5)
        with pytest.raises(ValueError):
            TDGHEnv(battery_size="huge")
        env = TDGHEnv({"max_decisions": 7}, n_actions=3, battery_size="large")
        assert env.cfg.max_decisions == 7 and env.action_space.n == 3 and env.battery_size == "large"
        assert env.observation_space.shape == (OBS_DIM,) and env.observation_space.dtype == np.float32

    # ---------------------------------------------------------------- generator
    def test_same_seed_same_plan_and_border(self):
        cfg = Sim2DConfig()
        a, b = make_floorplan(plan_rng(5), cfg), make_floorplan(plan_rng(5), cfg)
        assert a.digest() == b.digest() and a.digest() != make_floorplan(plan_rng(6), cfg).digest()
        g = a.grid
        assert g.dtype == np.int8 and g.shape == cfg.grid_shape()
        assert (g[0] == OCCUPIED).all() and (g[-1] == OCCUPIED).all()
        assert (g[:, 0] == OCCUPIED).all() and (g[:, -1] == OCCUPIED).all()

    def test_generated_plans_follow_the_layout_rules(self):
        cfg = Sim2DConfig()
        sensor = RaySensor(7, 72)
        for seed in range(25):
            plan = make_floorplan(plan_rng(seed), cfg, sensor)
            g = plan.grid
            # every FREE cell is 4-connected to the dock
            seen, queue = {plan.dock}, deque([plan.dock])
            while queue:
                r, c = queue.popleft()
                for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if g[n] == FREE and n not in seen:
                        seen.add(n)
                        queue.append(n)
            assert len(seen) == int((g == FREE).sum())
            top = [room for room in plan.rooms if room.side == 0]
            bottom = [room for room in plan.rooms if room.side == 1]
            assert 3 <= len(top) <= 4 and 3 <= len(bottom) <= 4
            corridor = bottom[0].bounds[0] - (top[0].bounds[0] + top[0].bounds[2]) - 2  # minus both walls
            assert 3 <= corridor <= 5
            assert all(room.bounds[3] >= 5 for room in plan.rooms)
            assert all(len(door) == 2 and all(g[cell] == FREE for cell in door)
                       for room in plan.rooms for door in room.doors)
            types = [room.room_type for room in plan.rooms]
            target_type = plan.rooms[plan.target_room].room_type
            assert types.count(target_type) == 1 and plan.target_name in ROOM_TARGETS[target_type]
            assert plan.rooms[plan.target_room].contains(plan.target_cell)
            cue_cells = {cell for _, cell in plan.objects}
            for room in plan.rooms:
                for door in room.doors:  # a cue of the room's type just inside every door
                    inside = [n for n in ((door[0][0] + 1, door[0][1]), (door[0][0] - 1, door[0][1]),
                                          (door[0][0], door[0][1] + 1), (door[0][0], door[0][1] - 1))
                              if room.contains(n)]
                    assert any(name in ROOM_CUES[room.room_type] for name, cell in plan.objects
                               if cell == inside[0])
            assert plan.target_cell not in cue_cells and plan.target_name not in {n for n, _ in plan.objects}
            assert not sensor.visible(g, plan.dock, plan.target_cell)
            true_path = astar(OccupancyGrid(g, 0.5), plan.dock, plan.target_cell)
            assert path_length(true_path, 0.5) >= cfg.min_target_path_m
            assert 0.0 < plan.optimal_path_m <= 2.0 * path_length(true_path, 0.5)
            assert plan.optimal_path_m == see_and_return_optimal_m(g, 0.5, plan.dock, plan.target_cell, sensor)

    def test_optimal_path_is_the_see_and_return_optimum(self):
        sensor = RaySensor(7, 72)
        plan = line_plan(target_col=24)  # first seen from (1, 17): 4 cells out, 4 back
        assert see_and_return_optimal_m(plan.grid, 0.5, plan.dock, plan.target_cell, sensor) == 4.0

        def brute_force(p):  # 2 x the true-map distance to the nearest of ALL cells that see the target
            dist, queue = {p.dock: 0}, deque([p.dock])
            while queue:
                r, c = queue.popleft()
                for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if p.grid[n] == FREE and n not in dist:
                        dist[n] = dist[(r, c)] + 1
                        queue.append(n)
            return 2.0 * 0.5 * min(d for cell, d in dist.items() if sensor.visible(p.grid, cell, p.target_cell))

        for i in list(range(8)) + [44]:
            plan = make_floorplan(plan_rng(episode_seed(0, i, "test")), Sim2DConfig(), sensor)
            assert plan.optimal_path_m == brute_force(plan)
        # Test episode 44 sees the target 3 m from the dock, off the A* path to it, which first sees it
        # after 5 m: the old first-sight-along-A* optimum (10 m) inflated SPL x1.67 there.
        assert plan.optimal_path_m == 6.0
        walled = from_ascii("########\n#D..#T.#\n########")
        with pytest.raises(ValueError):
            see_and_return_optimal_m(walled.grid, 0.5, walled.dock, walled.target_cell, sensor)

    def test_a_frontier_min_size_wider_than_the_corridor_still_gives_plans(self):
        # core.frontier groups cells 4-connected, so at min_size 4 the dock scan of a 3-cell corridor can
        # leave no frontier (reset() used to raise on about 6% of plans). make_floorplan redraws such layouts.
        cfg, sensor = Sim2DConfig(frontier_min_size=4), RaySensor(7, 72)
        for k in range(40):  # k = 10 was the first train plan that raised
            plan = make_floorplan(plan_rng(episode_seed(0, k, "train")), cfg, sensor)
            known = np.full_like(plan.grid, UNKNOWN)
            sensor.scan(plan.grid, known, plan.dock)
            assert detect_frontiers(OccupancyGrid(known, 0.5), 4)
        with pytest.raises(RuntimeError, match="frontier_min_size"):
            make_floorplan(plan_rng(0), Sim2DConfig(frontier_min_size=500), sensor)

    def test_pinned_test_split_plans(self):
        cfg = Sim2DConfig()
        h = hashlib.sha256()
        for i in range(20):
            h.update(make_floorplan(plan_rng(episode_seed(0, i, "test")), cfg).digest().encode())
        assert h.hexdigest() == PINNED_TEST_PLANS, (
            "the first 20 test-split floor plans changed: the generator (or numpy's random streams) "
            "changed, so earlier results used different maps. Re-pin only on purpose.")

    def test_train_and_test_plans_differ(self):
        cfg = Sim2DConfig()
        sensor = RaySensor(7, 72)
        grids = [make_floorplan(plan_rng(episode_seed(0, i, split)), cfg, sensor).grid.tobytes()
                 for split, n in (("train", 300), ("test", 100)) for i in range(n)]
        assert len(set(grids)) == len(grids)

    def test_ascii_round_trip(self):
        text = "\n".join(["#######", "#D.f..#", "#...T.#", "#######"])
        plan = from_ascii(text, objects={"f": "fridge"}, target_name="kettle")
        assert plan.dock == (1, 1) and plan.target_cell == (2, 4) and plan.objects == [("fridge", (1, 3))]
        assert plan.grid[0, 0] == OCCUPIED and plan.grid[1, 2] == FREE and plan.rooms == []
        assert to_ascii(plan, legend={"fridge": "f"}) == text
        for bad in ("#####\n#D..#\n#####", "#####\n#DT.x\n#####", "#####\n.DT.#\n#####", "###\n#DT#\n###"):
            with pytest.raises(ValueError):
                from_ascii(bad)
        with pytest.raises(ValueError):
            from_ascii(text, objects={"f": "fridge"}, target_name="chair")

    # ---------------------------------------------------------------- sensor
    def test_sensor_rays(self):
        s = RaySensor(7, 72)
        for k, (dr, dc) in {0: (0, 1), 18: (1, 0), 36: (0, -1), 54: (-1, 0)}.items():
            assert s.dr[k].tolist() == [dr * i for i in range(1, 8)] + [dr * 7] * (s.dr.shape[1] - 7)
            assert s.dc[k].tolist() == [dc * i for i in range(1, 8)] + [dc * 7] * (s.dc.shape[1] - 7)
        steps = np.abs(np.diff(s.dr, axis=1)) + np.abs(np.diff(s.dc, axis=1))
        assert set(np.unique(steps)) <= {0, 1}  # consecutive cells share an edge
        assert s.dist.max() <= 7.0
        with pytest.raises(ValueError):
            RaySensor(7, 70)

    def test_walls_hide_what_is_behind_them_and_range_is_limited(self):
        g = np.full((21, 21), FREE, dtype=np.int8)
        g[0], g[-1], g[:, 0], g[:, -1] = OCCUPIED, OCCUPIED, OCCUPIED, OCCUPIED
        g[5:16, 13] = OCCUPIED  # a wall 3 cells right of the robot
        known = np.full_like(g, UNKNOWN)
        nearest = RaySensor(7, 72).scan(g, known, (10, 10))
        assert nearest == pytest.approx(1.25)  # entry distance 2.5 cells into the wall
        assert (known[8:13, 14:] == UNKNOWN).all()  # behind the wall
        assert known[10, 13] == OCCUPIED and known[10, 3] == FREE and known[10, 2] == UNKNOWN
        rows, cols = np.nonzero(known != UNKNOWN)
        assert np.hypot(rows - 10, cols - 10).max() <= 7.0 + math.sqrt(0.5)
        assert all(known[n] != UNKNOWN for n in ((9, 10), (11, 10), (10, 9), (10, 11)))

    def test_nearest_obstacle(self):
        g = np.full((41, 41), FREE, dtype=np.int8)
        g[0], g[-1], g[:, 0], g[:, -1] = OCCUPIED, OCCUPIED, OCCUPIED, OCCUPIED
        s = RaySensor(7, 72)
        assert s.scan(g, np.full_like(g, UNKNOWN), (20, 20)) == math.inf
        assert s.scan(g, np.full_like(g, UNKNOWN), (1, 20)) == pytest.approx(0.25)

    def test_revealed_free_cells_stay_connected_to_where_the_robot_was(self):
        require_env()
        env = TDGHEnv({"battery_wh": {"medium": 50.0}, "shield_enabled": False})
        for seed in range(6):
            env.reset(seed=seed)
            for _ in range(4):
                data = env.known.data
                free = {tuple(p) for p in np.argwhere(data == FREE)}
                reached, queue = {env.dock}, deque([env.dock])
                while queue:
                    r, c = queue.popleft()
                    for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if n in free and n not in reached:
                            reached.add(n)
                            queue.append(n)
                assert reached == free
                if env.step(0)[2]:
                    break

    def test_scan_speed(self):
        sensor = RaySensor(7, 72)
        plan = make_floorplan(plan_rng(0), Sim2DConfig(), sensor)
        known = np.full_like(plan.grid, UNKNOWN)
        t0 = time.perf_counter()
        for _ in range(500):
            sensor.scan(plan.grid, known, plan.dock)
        per_scan_ms = (time.perf_counter() - t0) / 500 * 1e3
        print(f"\nsensor scan: {per_scan_ms:.3f} ms")
        assert per_scan_ms < 0.2

    def test_masked_frontiers_match_core_detect_frontiers(self):
        require_env()
        env = TDGHEnv({"battery_wh": {"medium": 50.0}, "shield_enabled": False})
        compared = 0
        for seed in range(40):
            env.reset(seed=seed)
            done = False
            while not done and compared < 200:
                masked = [(f.centroid, f.size) for f in env._frontiers()]
                plain = [(f.centroid, f.size) for f in nearest_first(detect_frontiers(env.known, 1), env.pos)]
                assert masked == plain
                compared += 1
                done = env.step(0)[2]
        assert compared == 200

    # ---------------------------------------------------------------- simulated LLM
    def test_simulated_ranker_follows_clear_evidence(self):
        require(1)
        ranker = SimulatedRanker(rng=np.random.default_rng(0))
        frontiers = [Frontier((0, 1), 1, ["sofa"]), Frontier((0, 9), 1, ["fridge"]), Frontier((5, 5), 1)]
        picks = Counter()
        for _ in range(2000):
            answer = ranker.rank(frontiers, "mug", "")
            assert sorted(answer.ranking) == [0, 1, 2]
            assert answer.ranking[1:] == [i for i in range(3) if i != answer.ranking[0]]
            assert 0.75 * 9.0 <= answer.latency_s <= 1.25 * 9.0 and answer.energy_wh == 0.05
            picks[answer.ranking[0]] += 1
        assert picks[1] / 2000 == pytest.approx(0.95, abs=0.02)

    def test_simulated_ranker_is_uniform_without_evidence(self):
        require(1)
        ranker = SimulatedRanker(rng=np.random.default_rng(1))
        frontiers = [Frontier((0, 1), 1, ["sofa"]), Frontier((0, 9), 1), Frontier((5, 5), 1, ["bed"])]
        picks = Counter(ranker.rank(frontiers, "mug", "").ranking[0] for _ in range(3000))
        assert all(abs(picks[i] / 3000 - 1 / 3) < 0.04 for i in range(3))

    def test_simulated_ranker_details(self):
        require(1)
        frontiers = [Frontier((0, 1), 1, ["sink"]), Frontier((0, 9), 1)]
        a = [SimulatedRanker(rng=np.random.default_rng(7)).rank(frontiers, "mug", "k") for _ in range(2)]
        assert a[0] == a[1]  # seeded rng: same answer
        assert SimulatedRanker(latency_jitter=0.0).rank(frontiers * 20, "mug", "").latency_s == 30.0  # capped
        assert SimulatedRanker().rank(frontiers[:1], "mug", "").latency_s == 0.0  # no query for one frontier
        assert prompt_key([Frontier((0, 1), 1, ["Sink_2", "oven"]), Frontier((0, 9), 1)], "Mug") == "mug|oven,sink|none"
        forced = ForcedRanker([2, 0, 1], latency_s=3.0, energy_wh=0.2)
        answer = forced.rank(frontiers, "mug", "key")
        assert answer.ranking == [0, 1] and answer.latency_s == 3.0 and forced.calls[0][2] == "key"

    def test_each_call_is_charged_the_energy_its_answer_reports(self):
        # The simulated ranker reports llm_call_wh (Battery.drain_llm_call). An injected recorded or live
        # ranker reports its measured energy, and that is what the call costs; llm_call_wh is then only
        # the "can I afford to ask" check before the query.
        require_env(shield=False)
        env = line_env(ranker=ForcedRanker([1, 0], latency_s=10.0, energy_wh=0.2))
        before = env.battery.remaining_wh
        with pytest.warns(RuntimeWarning, match="llm_call_wh"):
            answer = env._ask_llm()
        assert answer.energy_wh == 0.2 and before - env.battery.remaining_wh == pytest.approx(0.2)
        assert env.llm_energy_wh == pytest.approx(0.2)
        ranker = ForcedRanker([1, 0], energy_wh=0.2)  # asked, but the answer costs more than is left
        env = line_env(ranker=ranker, battery_wh=0.1)
        with pytest.warns(RuntimeWarning):
            assert env._ask_llm() is None
        assert len(ranker.calls) == 1 and env.battery.remaining_wh == 0.0
        ranker = ForcedRanker([1, 0], energy_wh=0.01)  # llm_call_wh 0.05 > 0.04 left: never asked
        env = line_env(ranker=ranker, battery_wh=0.04)
        assert env._ask_llm() is None and ranker.calls == [] and env.battery.remaining_wh == 0.0
        env = line_env()  # the simulated ranker: exactly llm_call_wh, and no warning
        before = env.battery.remaining_wh
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert env._ask_llm() is not None
        assert before - env.battery.remaining_wh == pytest.approx(CALL_WH) == env.llm_energy_wh
        with pytest.raises(ValueError):
            line_env(ranker=ForcedRanker([1, 0], energy_wh=math.nan))._ask_llm()
        if implemented(5):  # through ASK_WAIT: call + 10 s idle + 5 cells
            env = line_env(ranker=ForcedRanker([1, 0], latency_s=10.0, energy_wh=0.2), shield_enabled=False)
            with pytest.warns(RuntimeWarning):
                info = env.step(A4[Action.ASK_WAIT])[4]
            assert info["energy_wh"] == pytest.approx(0.2 + 10.0 * IDLE_WH_PER_S + 5 * CELL_WH)

    # ---------------------------------------------------------------- env contract
    def test_reset(self):
        require_env()
        env = TDGHEnv()
        obs, info = env.reset(seed=3)
        assert obs.dtype == np.float32 and obs.shape == (OBS_DIM,) and obs in env.observation_space
        assert set(info) == {"battery_size", "capacity_wh", "n_rooms", "target_object", "grid_shape"}
        o = Observation.from_array(obs)
        assert o.battery_frac == 1.0 and o.energy_to_dock == 0.0 and o.time_since_last_query == 1.0
        assert 0.0 < o.explored_frac < 0.5 and o.frontier_count > 0
        _, info = env.reset(seed=3, options={"battery_size": "small"})
        assert info["battery_size"] == "small" and env.capacity_wh == env.cfg.battery_wh["small"]
        for bad in ({"bogus": 1}, {"battery_size": "huge"}, {"battery_wh": 0.0}, {"battery_wh": 99.0},
                    {"floorplan": "not a plan"}):
            with pytest.raises(ValueError):
                env.reset(seed=0, options=bad)

    def test_reset_rejects_bad_hand_made_maps(self):
        require_env()
        env = TDGHEnv()
        visible = from_ascii("#######\n#D..T.#\n#######")
        unreachable = from_ascii("########\n#D..#T.#\n########")
        for plan in (visible, unreachable):
            with pytest.raises(ValueError):
                env.reset(seed=0, options={"floorplan": plan})
        with pytest.raises(ValueError, match="no frontier"):  # nothing to explore (generated plans redraw)
            TDGHEnv({"frontier_min_size": 50}).reset(seed=0, options={"floorplan": line_plan()})

    def test_a_failed_reset_leaves_nothing_to_step(self):
        # Every option is checked before the old episode is replaced, and step() refuses until a reset
        # works: never the old episode on a refilled battery.
        require_env()
        env = line_env()
        env.step(A4[Action.FOLLOW_PLANNER])  # an episode under way, 4 cells out
        for bad in ({"battery_wh": 99.0}, {"battery_size": "huge"}, {"floorplan": "not a plan"}, {"bogus": 1},
                    {"floorplan": from_ascii("#######\n#D..T.#\n#######")}):
            with pytest.raises(ValueError):
                env.reset(seed=1, options=bad)
            with pytest.raises(RuntimeError):
                env.step(A4[Action.FOLLOW_PLANNER])
        env.reset(seed=0, options={"floorplan": line_plan()})
        assert env.battery.remaining_wh == 2.0 and env.pos == env.dock
        assert not env.step(A4[Action.FOLLOW_PLANNER])[2]

    def test_same_seed_same_episode(self):
        require_env()
        envs = [TDGHEnv(), TDGHEnv()]
        acts = allowed_actions(4)
        for seed in range(6):
            runs = []
            for env in envs:
                rng = np.random.default_rng(seed)
                obs, _ = env.reset(seed=seed)
                steps, done = [obs], False
                while not done:
                    obs, reward, done, truncated, info = env.step(int(rng.choice(acts)))
                    steps.append((obs.tolist(), reward, done, truncated, info))
                runs.append(steps)
            assert runs[0][0].tolist() == runs[1][0].tolist() and runs[0][1:] == runs[1][1:]

    def test_the_map_depends_on_the_seed_only(self):
        require_env()
        env = TDGHEnv(battery_size="mixed")
        env.reset(seed=11)
        digest = env.plan.digest()
        for action in allowed_actions(4):  # whatever the policy did before
            env.reset(seed=11)
            env.step(action)
            env.reset(seed=11, options={"battery_size": "large"})
            assert env.plan.digest() == digest

    def test_mixed_battery_draws_every_size(self):
        require_env()
        env = TDGHEnv(battery_size="mixed")
        sizes = Counter(env.reset(seed=s)[1]["battery_size"] for s in range(30))
        assert set(sizes) == {"small", "medium", "large"}

    def test_step_errors(self):
        require_env()
        env = TDGHEnv(n_actions=3)
        with pytest.raises(RuntimeError):
            env.step(0)
        env.reset(seed=0)
        with pytest.raises(ValueError):
            env.step(3)
        env.step(2)  # RETURN_DOCK at the dock ends the episode
        with pytest.raises(RuntimeError):
            env.step(0)

    def test_observations_are_float32_and_in_bounds(self, rollouts):
        for ep in need_rollouts(rollouts):
            for o in [p["obs"] for p in ep["points"]] + [s["obs"] for s in ep["steps"]]:
                assert o.dtype == np.float32 and o.shape == (OBS_DIM,) and np.isfinite(o).all()
                assert (o >= 0.0).all() and (o <= 1.0).all()

    def test_info_keys_and_termination(self, rollouts):
        outcomes = Counter()
        for ep in need_rollouts(rollouts):
            for i, s in enumerate(ep["steps"]):
                info, last = s["info"], i == len(ep["steps"]) - 1
                assert STEP_KEYS <= set(info) and not s["truncated"]
                assert s["terminated"] == last
                assert (LAST_STEP_KEYS <= set(info)) if last else not (LAST_STEP_KEYS & set(info))
                for key in ("elapsed_s", "energy_wh", "wasted_distance_m"):
                    assert type(info[key]) is float and info[key] >= 0.0
                for key in ("llm_called", "llm_agreed", "shield_intervened", "object_found"):
                    assert type(info[key]) is bool
                assert info["llm_called"] or not info["llm_agreed"]
                assert type(s["reward"]) is float
            outcomes[ep["steps"][-1]["info"]["outcome"]] += 1
        assert set(outcomes) <= {o.value for o in Outcome} and "success" in outcomes

    def test_energy_in_info_is_the_battery_drop(self, rollouts):
        for ep in need_rollouts(rollouts):
            for s in ep["steps"]:
                assert s["info"]["energy_wh"] == pytest.approx(s["drop"], abs=1e-12)
            total = sum(s["info"]["energy_wh"] for s in ep["steps"])
            assert total == pytest.approx(ep["capacity"] - ep["remaining"], abs=1e-9)

    def test_reward_is_step_plus_terminal(self):
        require_env()
        cfg = RewardConfig(energy_cost_per_wh=0.5, time_cost_per_s=0.001)
        env = TDGHEnv({"reward": {"energy_cost_per_wh": 0.5, "time_cost_per_s": 0.001}}, battery_size="small")
        rng = np.random.default_rng(2)
        for seed in range(8):
            env.reset(seed=seed)
            done = False
            while not done:
                _, reward, done, _, info = env.step(int(rng.choice(allowed_actions(4))))
                expected = step_reward(info["energy_wh"], info["elapsed_s"], cfg)
                if done:
                    expected += terminal_reward(info["outcome"], cfg)
                assert reward == pytest.approx(expected)

    def test_every_episode_makes_progress_and_ends(self, rollouts):
        for ep in need_rollouts(rollouts):
            known = [p["known"] for p in ep["points"]]
            assert all(b > a for a, b in zip(known, known[1:]))  # every non-terminal step reveals cells
            assert len(ep["steps"]) <= ep["max_decisions"]
            for p in ep["points"]:
                assert math.isfinite(p["e_dock"]) and p["e_dock"] >= 0.0
                assert (p["e_dock"] > 0.0) == (p["pos"] != p["dock"])

    def test_ask_heavy_rollouts_keep_the_map_and_frontiers_consistent(self):
        require_env()
        acts = allowed_actions(4)
        asks = ([a for a in acts if ACTION_SETS[4][a] in (Action.ASK_WAIT, Action.ASK_DRIVE)]
                or [A4[Action.FOLLOW_PLANNER]])  # before the asks exist: keep searching
        rng = np.random.default_rng(7)
        steps = 0
        for size in ("small", "medium", "large"):
            env = TDGHEnv(n_actions=4, battery_size=size)
            for k in range(15):
                env.reset(seed=episode_seed(5, k, "train"))
                done = False
                while not done:
                    before = env.known.data.copy()
                    for f in env.frontiers:  # every frontier is a known FREE cell the robot is not on
                        assert env.known.data[f.centroid] == FREE and f.centroid != env.pos
                    a = int(rng.choice(acts)) if rng.random() < 0.3 else int(rng.choice(asks))
                    _, _, done, truncated, info = env.step(a)
                    steps += 1
                    seen = before != UNKNOWN
                    assert (env.known.data[seen] == before[seen]).all()  # what was seen never changes
                    if not done:
                        assert np.count_nonzero(env.known.data != UNKNOWN) > np.count_nonzero(seen)
                    assert not truncated and set(info) == STEP_KEYS | (LAST_STEP_KEYS if done else set())
                    if info["wasted_distance_m"] > 0:  # only a lost ASK_DRIVE gamble wastes distance
                        assert env.actions[a] is Action.ASK_DRIVE and info["llm_called"] and not info["llm_agreed"]
        assert steps > 100

    def test_energy_to_dock_is_what_driving_home_costs(self):
        # The observation's energy_to_dock (and the shield's "dock in reach" test) is exactly what
        # RETURN_DOCK then drains: checked on a copy of the env at every decision point.
        require_env()
        rng = np.random.default_rng(3)
        checked = 0
        for size in ("small", "medium"):
            env = TDGHEnv(n_actions=4, battery_size=size)
            for k in range(12):
                env.reset(seed=episode_seed(9, k, "train"))
                done = False
                while not done:
                    probe = copy.deepcopy(env)
                    probe.cfg.shield_enabled = False
                    start = probe.battery.remaining_wh
                    info = probe.step(A4[Action.RETURN_DOCK])[4]
                    reached = info["outcome"] == Outcome.HOME_NO_OBJECT.value
                    assert reached == (env.e_dock_wh <= start + 1e-9)
                    if reached:
                        assert info["energy_wh"] == pytest.approx(env.e_dock_wh, abs=1e-12)
                    checked += 1
                    action = int(rng.choice(allowed_actions(4))) if rng.random() < 0.2 else 0
                    done = env.step(action)[2]
        assert checked > 50

    def test_energy_and_time_add_up(self):
        # Every Wh is driving, idling or an LLM call, and every second is driving or idling.
        require_env()
        for n_actions in (3, 4):
            env = TDGHEnv(n_actions=n_actions, battery_size="medium")
            cfg, acts, rng = env.cfg, allowed_actions(n_actions), np.random.default_rng(n_actions)
            for i in range(20):
                env.reset(seed=episode_seed(7, i, "train"))
                energy = seconds = 0.0
                calls, done = 0, False
                while not done:
                    _, _, done, _, info = env.step(int(rng.choice(acts)) if rng.random() < 0.6 else 0)
                    energy, seconds = energy + info["energy_wh"], seconds + info["elapsed_s"]
                    calls += info["llm_called"]
                if env.battery.remaining_wh > 0:  # an emptied battery paid only part of its last drain
                    metres = info["path_length_m"]
                    idle_s = seconds - metres / cfg.speed_mps
                    assert idle_s >= -1e-9
                    assert energy == pytest.approx(cfg.drive_wh_per_m * metres + cfg.idle_w * idle_s / 3600.0
                                                   + cfg.llm_call_wh * calls, abs=1e-9)

    def test_no_success_drives_less_than_the_optimum(self, rollouts):
        # optimal_path_m is the exact see-and-return optimum, a true lower bound, so SPL needs no cap.
        finals = [ep["steps"][-1]["info"] for ep in need_rollouts(rollouts)]
        successes = [(i["path_length_m"], i["optimal_path_m"]) for i in finals if i["outcome"] == "success"]
        env = TDGHEnv(battery_size="large")
        for i in range(25):  # never-ask on test-split maps
            record = run_episode(env, lambda obs: A4[Action.FOLLOW_PLANNER], seed=episode_seed(0, i, "test"))
            if record.success:
                successes.append((record.path_length_m, record.optimal_path_m))
        assert len(successes) > 20
        assert all(path >= optimal - 1e-9 for path, optimal in successes)

    # ---------------------------------------------------------------- scenarios on LINE
    def test_line_map_frontiers(self):
        require_env()
        env = line_env()
        assert env.dock == (1, 13) and frontier_cells(env) == [(1, 17), (1, 8), (1, 6), (1, 20)]
        assert env.e_dock_wh == 0.0 and env.nearest_obstacle_m == pytest.approx(0.25)

    def test_follow_to_the_target_succeeds(self):
        require_env()
        env = line_env(target_col=24)  # seen from (1, 17), 4 cells out, 4 cells home
        _, reward, terminated, truncated, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and not truncated and info["outcome"] == Outcome.SUCCESS.value
        assert reward == RewardConfig().success and info["object_found"] and not info["llm_called"]
        assert info["energy_wh"] == pytest.approx(8 * CELL_WH) and info["elapsed_s"] == pytest.approx(8 * CELL_S)
        assert info["path_length_m"] == 4.0 and info["optimal_path_m"] == 4.0 and env.pos == env.dock

    def test_follow_explores_and_scans(self):
        require_env()
        env = line_env()
        _, reward, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert not terminated and reward == 0.0 and env.pos == (1, 17)
        assert info["energy_wh"] == pytest.approx(4 * CELL_WH) and info["elapsed_s"] == pytest.approx(4 * CELL_S)
        assert env.known.data[1, 24] == FREE and env.known.data[1, 25] == UNKNOWN
        assert env.e_dock_wh == pytest.approx(4 * CELL_WH)

    def test_return_dock(self):
        require_env()
        env = line_env()
        env.step(A4[Action.FOLLOW_PLANNER])
        scans = []
        original = env.sensor.scan
        env.sensor.scan = lambda *a: scans.append(a[2]) or original(*a)
        _, reward, terminated, _, info = env.step(A4[Action.RETURN_DOCK])
        assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value
        assert reward == RewardConfig().home_no_object and scans == []  # no scanning on the way home
        assert info["energy_wh"] == pytest.approx(4 * CELL_WH) and info["path_length_m"] == 4.0
        env = line_env()  # at the dock it costs nothing
        _, _, terminated, _, info = env.step(A4[Action.RETURN_DOCK])
        assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value and info["energy_wh"] == 0.0

    def test_ask_with_one_frontier_sends_no_query(self):
        require_env()
        ranker = ForcedRanker([1, 0])
        env = line_env(ranker=ranker)
        env.frontiers = env.frontiers[:1]
        _, _, _, _, info = env.step(A4[Action.ASK_WAIT])
        assert ranker.calls == [] and not info["llm_called"] and env.pos == (1, 17)
        assert info["energy_wh"] == pytest.approx(4 * CELL_WH)

    def test_llm_sees_the_three_nearest_frontiers_with_their_objects(self):
        require_env()
        require(5)
        ranker = ForcedRanker([0, 1, 2], latency_s=1.0)
        env = TDGHEnv({"battery_wh": {"medium": 2.0}}, ranker=ranker)
        env.reset(seed=0, options={"floorplan": line_plan(objects={10: "f", 16: "s"})})
        env.step(A4[Action.ASK_WAIT])
        shown, target, key = ranker.calls[0]
        assert [f.centroid for f in shown] == [(1, 17), (1, 8), (1, 6)] and target == "mug"
        assert [f.nearby_objects for f in shown] == [["sofa"], ["fridge"], []]
        assert key == "mug|sofa|fridge|none"
        assert Observation.from_array(env.reset(seed=0, options={"floorplan": line_plan(objects={10: "f"})})[0]
                                      ).llm_score_ambiguity == 0.0

    def test_battery_dies_mid_drive(self):
        require_env()
        env = line_env(battery_wh=0.01, shield_enabled=False)
        _, reward, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and reward == RewardConfig().battery_dead
        assert info["path_length_m"] == 1.0 and env.battery.remaining_wh == 0.0 and env.end_cause == "dead_exploring"

    def test_exactly_empty_away_from_the_dock_ends_at_once(self):
        require_env()
        env = line_env(battery_wh=0.02, shield_enabled=False)  # exactly the 4 cells to (1, 17)
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and env.pos == (1, 17)
        assert env.end_cause == "dead_empty"

    def test_battery_dies_on_the_way_home_with_the_object(self):
        require_env()
        env = line_env(battery_wh=0.03, shield_enabled=False, target_col=24)
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and info["object_found"]
        assert info["path_length_m"] == pytest.approx(3.0) and env.end_cause == "dead_with_object"

    def test_timeout(self):
        require_env()
        env = line_env(max_decisions=1)
        _, reward, terminated, truncated, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and not truncated and info["outcome"] == Outcome.TIMEOUT.value
        assert reward == RewardConfig().timeout
        env = line_env(max_decisions=3, target_col=57, width=60)
        dones = [env.step(A4[Action.FOLLOW_PLANNER])[2] for _ in range(3)]
        assert dones == [False, False, True] and env.end_cause == "timeout"
        env = line_env(max_decisions=1, target_col=24)  # a step that ends by itself keeps its outcome
        assert env.step(A4[Action.FOLLOW_PLANNER])[4]["outcome"] == Outcome.SUCCESS.value

    def test_no_frontier_left_returns_home(self):
        require_env()
        env = line_env(frontier_min_size=2)  # after the first leg only 1-cell frontiers are left
        _, reward, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value and env.pos == env.dock
        assert info["energy_wh"] == pytest.approx(8 * CELL_WH) and env.end_cause == "no_frontier"

    # ---------------------------------------------------------------- shield
    @pytest.mark.parametrize("action", [Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE])
    def test_shield_ends_the_episode_without_moving(self, action):
        require_env(shield=False)
        shield = FakeShield()
        env = line_env(shield=shield)
        _, reward, terminated, truncated, info = env.step(A4[action])
        assert terminated and not truncated and info["shield_intervened"]
        assert info["outcome"] == Outcome.SHIELD.value and reward == RewardConfig().shield
        assert info["energy_wh"] == 0.0 and info["elapsed_s"] == 0.0 and not info["llm_called"]
        assert env.pos == env.dock and info["path_length_m"] == 0.0 and shield.calls == 1

    def test_return_dock_is_never_shielded_and_collision_stops(self):
        require_env(shield=False)
        env = line_env(shield=FakeShield())
        _, _, terminated, _, info = env.step(A4[Action.RETURN_DOCK])
        assert terminated and not info["shield_intervened"] and info["outcome"] == Outcome.HOME_NO_OBJECT.value
        env = line_env(shield=FakeShield(stop=True))
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["shield_intervened"] and info["outcome"] == Outcome.SHIELD.value

    def test_stranded_robot_runs_flat(self):
        require_env(shield=False)
        shield = FakeShield(on=False)
        env = line_env(shield=shield, battery_wh=0.03)
        env.step(A4[Action.FOLLOW_PLANNER])  # 4 cells out: 0.01 Wh left, 0.02 Wh needed to get home
        shield.on = True
        _, reward, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and reward == RewardConfig().battery_dead
        assert not info["shield_intervened"] and env.end_cause == "stranded"
        assert info["path_length_m"] == pytest.approx(3.0) and env.battery.remaining_wh == 0.0

    def test_exactly_enough_to_get_home_is_not_stranded(self):
        require_env(shield=False)
        shield = FakeShield(on=False)
        env = line_env(shield=shield, battery_wh=0.04)
        env.step(A4[Action.FOLLOW_PLANNER])  # 0.02 Wh left, exactly the 0.02 Wh home
        shield.on = True
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["shield_intervened"] and info["outcome"] == Outcome.SHIELD.value

    def test_shield_can_be_disabled(self):
        require_env(shield=False)
        shield = FakeShield()
        env = line_env(shield=shield, shield_enabled=False)
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert not info["shield_intervened"] and shield.calls == 0 and env.pos == (1, 17)

    def test_real_shield_fires_exactly_at_the_reserve(self):
        require_env()  # includes part 0, the real core/shield.py
        # Binary-exact numbers: 2^-8 Wh per cell, margin 2^-3 Wh.
        exact = dict(drive_wh_per_m=0.0078125, shield_margin_wh=0.125, battery_wh={"medium": 1.0})
        env = TDGHEnv(exact)
        env.reset(seed=0, options={"floorplan": line_plan(), "battery_wh": 0.15625})
        env.step(A4[Action.FOLLOW_PLANNER])  # 4 cells: 0.140625 left = 0.015625 home + 0.125 margin
        assert env.battery.remaining_wh == env.e_dock_wh + 0.125
        _, _, terminated, _, info = env.step(A4[Action.FOLLOW_PLANNER])
        assert terminated and info["shield_intervened"] and info["outcome"] == Outcome.SHIELD.value
        env.reset(seed=0, options={"floorplan": line_plan(), "battery_wh": 0.15625})
        env.step(A4[Action.FOLLOW_PLANNER])
        _, _, terminated, _, info = env.step(A4[Action.RETURN_DOCK])  # RETURN_DOCK passes the shield
        assert not info["shield_intervened"] and info["outcome"] == Outcome.HOME_NO_OBJECT.value
        env.reset(seed=0, options={"floorplan": line_plan(), "battery_wh": 0.15625 + 2 ** -10})
        env.step(A4[Action.FOLLOW_PLANNER])
        _, _, _, _, info = env.step(A4[Action.FOLLOW_PLANNER])  # just above the reserve: allowed
        assert not info["shield_intervened"]

    def test_stranded_matches_the_mock_with_the_real_shield(self):
        # Drop-in check against experiments/mock_env.py with the real core SafetyShield (margin 0): a robot
        # stranded 2 m out with 0.01 Wh left gives BATTERY_DEAD, not SHIELD, in both envs.
        require_env()
        sim = TDGHEnv({"shield_margin_wh": 0.0})
        sim.reset(seed=0, options={"floorplan": line_plan(), "battery_wh": 0.03})
        sim.step(A4[Action.FOLLOW_PLANNER])  # 4 cells: 0.01 Wh left, 0.02 Wh needed to get home
        mock = MockTDGHEnv({"shield_margin_wh": 0.0, "n_rooms_min": 2, "n_rooms_max": 2})
        mock.reset(seed=0, options={"rooms": [(2.0, 0.0), (2.5, 0.0)], "object_room": 1, "battery_wh": 0.03})
        mock.step(A4[Action.FOLLOW_PLANNER])  # 2 m to the first room: the same 0.01 Wh left
        for env in (sim, mock):
            _, reward, terminated, truncated, info = env.step(A4[Action.FOLLOW_PLANNER])
            assert (info["outcome"], info["shield_intervened"], reward, terminated, truncated) == (
                Outcome.BATTERY_DEAD.value, False, RewardConfig().battery_dead, True, False)
            assert info["energy_wh"] == pytest.approx(0.01)

    def test_collision_never_happens_on_the_grid(self, rollouts):
        # The robot stays on cell centres of known FREE cells: at least 0.25 m from any wall,
        # above min_obstacle_dist_m = 0.12 m, so Outcome.COLLISION cannot occur (tested in Gazebo).
        for ep in need_rollouts(rollouts):
            assert ep["steps"][-1]["info"]["outcome"] != Outcome.COLLISION.value
        env = line_env()
        assert env.nearest_obstacle_m >= 0.25 > env.cfg.min_obstacle_dist_m

    # ---------------------------------------------------------------- no leaks
    def test_moving_the_unseen_target_changes_nothing_until_it_is_seen(self):
        # Moved to a hidden cell of another room, the target changes no observation, info or LLM answer
        # until a scan reveals it: nothing about its true cell reaches the policy or the simulated LLM.
        require_env()
        cfg, sensor = Sim2DConfig(battery_wh={"medium": 50.0}), RaySensor(7, 72)
        acts = [a for a in allowed_actions(4) if a != A4[Action.RETURN_DOCK]]
        compared = 0
        for i in range(6):
            plan = make_floorplan(plan_rng(episode_seed(5, i, "train")), cfg, sensor)
            rng = np.random.default_rng(i)
            others = [room for room in plan.rooms if room.index != plan.target_room]
            room = others[int(rng.integers(len(others)))]
            hidden = [cell for cell in room.cells() if not sensor.visible(plan.grid, plan.dock, cell)
                      and all(cell != c for _, c in plan.objects)]
            moved = copy.deepcopy(plan)
            moved.target_cell, moved.optimal_path_m = hidden[int(rng.integers(len(hidden)))], None
            envs, answers = (TDGHEnv(cfg), TDGHEnv(cfg)), ([], [])
            for env, log in zip(envs, answers):
                env.ranker.rank = lambda *args, rank=env.ranker.rank, log=log: log.append(rank(*args)) or log[-1]
            o1, _ = envs[0].reset(seed=100 + i, options={"floorplan": plan})
            o2, _ = envs[1].reset(seed=100 + i, options={"floorplan": moved})
            assert o1.tolist() == o2.tolist()
            for _ in range(60):
                a = int(rng.choice(acts))
                s1, s2 = envs[0].step(a), envs[1].step(a)
                if s1[4]["object_found"] or s2[4]["object_found"] or s1[2] or s2[2]:
                    break
                assert s1[0].tolist() == s2[0].tolist() and s1[4] == s2[4] and answers[0] == answers[1]
                compared += 1
        assert compared > 10

    def test_targets_of_the_same_room_type_give_the_same_episode(self):
        # The target's name matters only through its room type in the fixed table.
        require_env()
        cfg = Sim2DConfig(battery_wh={"medium": 50.0})
        acts = allowed_actions(4)
        for i in range(5):
            plan = make_floorplan(plan_rng(episode_seed(6, i, "train")), cfg)
            synonym = copy.deepcopy(plan)
            synonym.target_name = next(name for name in ROOM_TARGETS[TARGET_ROOM[plan.target_name]]
                                       if name != plan.target_name)
            runs = []
            for p in (plan, synonym):
                env, rng = TDGHEnv(cfg), np.random.default_rng(i)
                obs, _ = env.reset(seed=i, options={"floorplan": p})
                trajectory, done = [obs.tolist()], False
                while not done:
                    obs, reward, done, _, info = env.step(int(rng.choice(acts)))
                    trajectory.append((obs.tolist(), reward, info))
                runs.append(trajectory)
            assert runs[0] == runs[1]

    def test_unseen_object_names_do_not_change_the_observation(self):
        require_env()
        plan = make_floorplan(plan_rng(2), Sim2DConfig())
        renamed = copy.deepcopy(plan)
        env = TDGHEnv()
        env.reset(seed=0, options={"floorplan": plan})
        unseen = [i for i, (_, cell) in enumerate(plan.objects) if env.known.data[cell] == UNKNOWN]
        assert unseen
        for i in unseen:
            renamed.objects[i] = ("fridge" if plan.objects[i][0] != "fridge" else "sofa", plan.objects[i][1])
        a = env.reset(seed=0, options={"floorplan": plan})[0]
        b = env.reset(seed=0, options={"floorplan": renamed})[0]
        assert a.tolist() == b.tolist()

    # ---------------------------------------------------------------- harness
    def test_make_env_builds_the_sim(self):
        env = make_env("tdgh", n_actions=3, battery_size="small", sim_overrides={"max_decisions": 9})
        assert isinstance(env, TDGHEnv) and env.cfg.max_decisions == 9 and env.battery_size == "small"
        assert env.action_space.n == 3
        with pytest.raises(ValueError):
            make_env("tdgh", sim_overrides={"bogus": 1})

    def test_train_config_sim_overrides(self, tmp_path):
        cfg = load_config(None, {"env": "tdgh", "battery_size": "small", "sim": {"max_decisions": 9}})
        path = tmp_path / "cfg.json"
        path.write_text(json.dumps(config_to_dict(cfg)), encoding="utf-8")
        assert load_config(path) == cfg and cfg.sim == {"max_decisions": 9}
        merged = load_config(path, {"sim": {"idle_w": 3.0}})
        assert merged.sim == {"max_decisions": 9, "idle_w": 3.0}  # merged one level deep
        for bad in ({"sim": {"bogus": 1}}, {"env": "tdgh", "sim": {"battery_size": "small"}},
                    {"env": "tdgh", "battery_size": "huge"}, {"env": "tdgh", "battery_size": "mixed"}):
            with pytest.raises(ValueError):
                load_config(None, bad)
        sim = load_config("experiments/configs/dqn_sim2d.json")
        assert sim.env == "tdgh" and sim.dqn.buffer_size >= sim.dqn.warmup_steps

    def test_runs_record_every_sim_setting(self, monkeypatch):
        # A tdgh run keeps the whole world (resolve_sim), not only its overrides, so recalibrating the
        # provisional defaults in sim2d/config.py later cannot silently change what evaluate.py rebuilds.
        trained = resolve_sim({"max_decisions": 9})
        # battery_size is set at the top level of a run's config, so it is not part of the world.
        assert set(trained) == {f.name for f in dataclasses.fields(Sim2DConfig)} - {"battery_size"}
        assert Sim2DConfig.from_dict(trained) == Sim2DConfig(max_decisions=9)
        assert json.loads(json.dumps(trained)) == trained
        assert evaluate.sim_note(resolve_sim({})) is None
        assert "max_decisions" in evaluate.sim_note(trained) and "older run" in evaluate.sim_note({})

        @dataclasses.dataclass
        class Recalibrated(Sim2DConfig):  # a later commit re-sets the defaults
            battery_wh: dict = dataclasses.field(
                default_factory=lambda: {"small": 0.8, "medium": 1.2, "large": 2.0})
            llm_call_wh: float = 0.02

        monkeypatch.setattr(sim_config, "Sim2DConfig", Recalibrated)  # what make_env builds from
        monkeypatch.setattr(experiment_config, "Sim2DConfig", Recalibrated)  # what resolve_sim builds from
        env = make_env("tdgh", battery_size="small", sim_overrides=trained)  # as evaluate.py builds it
        assert env.cfg.battery_wh == Sim2DConfig().battery_wh and env.cfg.llm_call_wh == Sim2DConfig().llm_call_wh
        drifted = make_env("tdgh", battery_size="small", sim_overrides={})  # overrides alone would drift
        assert drifted.cfg.battery_wh["small"] == 0.8 and drifted.cfg.llm_call_wh == 0.02
        note = evaluate.sim_note(trained)
        assert "battery_wh" in note and "llm_call_wh" in note

    def test_mixed_battery_is_for_evaluation_only(self):
        # The observation divides energy by the capacity, so it cannot show the battery size: at the dock
        # 0.1 of 1 Wh and 0.2 of 2 Wh look the same, yet the 0.15 Wh shield reserve fires on one only.
        # So training refuses "mixed" (one run per size); evaluation may still draw a size per episode.
        with pytest.raises(ValueError, match="evaluation only"):
            TrainConfig(env="tdgh", battery_size="mixed")
        assert make_env("tdgh", battery_size="mixed").battery_size == "mixed"
        require_env()
        env = TDGHEnv({"battery_wh": {"small": 1.0, "large": 2.0}, "shield_margin_wh": 0.15},
                      battery_size="mixed")
        seen = {}
        for size, wh in (("small", 0.1), ("large", 0.2)):
            obs, _ = env.reset(seed=0, options={"floorplan": line_plan(), "battery_size": size, "battery_wh": wh})
            seen[size] = (obs.tolist(), env.step(A4[Action.FOLLOW_PLANNER])[4]["shield_intervened"])
        assert seen["small"][0] == seen["large"][0] and (seen["small"][1], seen["large"][1]) == (True, False)

    def test_tiny_train_run_on_the_sim(self, tmp_path, capsys):
        require_env()
        dqn = dict(hidden_sizes=[16], batch_size=8, buffer_size=500, warmup_steps=16, eps_decay_steps=100,
                   target_update_every=20)
        cfg = TrainConfig(env="tdgh", episodes=4, eval_every=2, eval_episodes=2, checkpoint_every=2,
                          battery_size="small", n_actions=3 if not implemented(6) else 4, dqn=dqn,
                          sim={"max_decisions": 20})
        if not implemented(5):
            pytest.skip(f"{PARTS[5]} is not implemented yet")
        summary = train(cfg, tmp_path / "run", log=None)
        files = {p.name for p in (tmp_path / "run").iterdir()}
        assert {"config.json", "episodes.csv", "evals.csv", "summary.json", "final.pt"} <= files
        assert summary["episodes"] == 4 and summary["final_eval"]["episodes"] == 2
        capacity = Sim2DConfig().battery_wh["small"]
        assert (summary["capacity_wh"], summary["llm_call_wh"]) == (capacity, Sim2DConfig().llm_call_wh)
        recorded = resolve_sim({"max_decisions": 20})  # every setting, not just the override
        meta = DQNAgent.load(tmp_path / "run" / "final.pt").metadata
        assert meta["env"] == "tdgh" and meta["sim"] == recorded
        assert load_config(tmp_path / "run" / "config.json").sim == recorded
        out = tmp_path / "eval.json"
        assert evaluate.main(["--checkpoint", str(tmp_path / "run" / "final.pt"), "--episodes", "2",
                              "--out", str(out)]) == 0
        text = capsys.readouterr().out
        assert f"battery small ({capacity:g} Wh, LLM call" in text and "max_decisions" in text  # the note
        result = json.loads(out.read_text(encoding="utf-8"))
        assert result["metadata"]["sim"] == recorded and result["capacity_wh"] == capacity

    def test_all_baselines_run_on_the_sim(self):
        require_env()
        for n_actions in (3, 4):
            env = TDGHEnv(n_actions=n_actions, battery_size="small")
            policies = [NeverAsk(), AlwaysAskWait(), PeriodicAsk(every_n=3), ConfidenceThreshold(threshold=0.5),
                        HandTunedRule()] + ([AlwaysAskDrive()] if n_actions == 4 else [])
            needs = {AlwaysAskWait: 5, PeriodicAsk: 5, ConfidenceThreshold: 5, HandTunedRule: 5, AlwaysAskDrive: 6}
            for policy in policies:
                if not implemented(needs.get(type(policy), 1)):
                    continue
                s = summarise(evaluate_policy(policy, env, 3, seed=0))
                assert s["episodes"] == 3 and sum(s["outcomes"].values()) == 3
        obs, _ = TDGHEnv().reset(seed=0)
        blind = make_features(obs, battery_blind=True)
        assert blind.shape == (OBS_DIM - len(BATTERY_FIELDS),) and blind.dtype == np.float32

    def test_calibrate_sim_runs(self, capsys):
        require_env()
        require(5)
        assert calibrate_sim.main(["--episodes", "2", "--sizes", "small", "--workers", "1", "--policies",
                                   "NeverAsk", "AskWhenClear+return", "AskWhenClear+ideal"]) == 0
        out = capsys.readouterr().out
        assert "AskWhenClear+ideal" in out and "steps/s" in out and "llm_score_ambiguity" in out

    def test_speed(self):
        require_env()
        env = TDGHEnv(n_actions=4)
        acts = allowed_actions(4)
        rng = np.random.default_rng(0)
        steps, t0 = 0, time.perf_counter()
        for seed in range(200):
            env.reset(seed=seed)
            done = False
            while not done:
                done = env.step(int(rng.choice(acts)))[2]
                steps += 1
        rate = steps / (time.perf_counter() - t0)
        print(f"\nrandom policy: {rate:.0f} decision steps/s over 200 episodes ({steps} steps)")
        assert rate >= 50

    def test_speed_on_an_open_hall(self):
        # The team's A* expands the whole start-goal rectangle on ties, so an open hall is its worst case.
        require_env(shield=False)
        rows, cols = 32, 40
        lines = ["#" * cols] + ["#" + "." * (cols - 2) + "#" for _ in range(rows - 2)] + ["#" * cols]
        lines[16] = lines[16][:2] + "D" + lines[16][3:]
        lines[3] = lines[3][:37] + "T" + lines[3][38:]
        hall = from_ascii("\n".join(lines))
        env = TDGHEnv({"battery_wh": {"medium": 50.0}, "shield_enabled": False}, n_actions=4)
        acts = [a for a in allowed_actions(4) if a != A4[Action.RETURN_DOCK]]
        rng = np.random.default_rng(0)
        steps, t0 = 0, time.perf_counter()
        for k in range(10):
            env.reset(seed=k, options={"floorplan": hall})
            done = False
            while not done:
                done = env.step(int(rng.choice(acts)))[2]
                steps += 1
        rate = steps / (time.perf_counter() - t0)
        print(f"\nopen hall, random searching policy: {rate:.0f} decision steps/s ({steps} steps)")
        assert rate >= 50
