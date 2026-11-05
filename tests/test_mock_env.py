"""Tests for experiments/mock_env.py (decision-level mock used to develop the DQN)."""
import json
import math
import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from core.reward import Outcome, RewardConfig, step_reward, terminal_reward
from core.types import ACTION_SETS, OBS_DIM, OBS_FIELDS, Action, Observation, StepInfo
from experiments.mock_env import MockEnvConfig, MockTDGHEnv

A = {a: ACTION_SETS[4].index(a) for a in ACTION_SETS[4]}  # Action -> index (4 actions)
LAST_STEP_KEYS = {"outcome", "path_length_m", "optimal_path_m"}
STEP_KEYS = set(StepInfo.__annotations__) - LAST_STEP_KEYS


def make_env(n_actions=4, **overrides):
    """Env with round numbers: idle 3.6 W = 0.001 Wh/s, 0.5 m/s, fixed 10 s latency."""
    base = dict(
        drive_wh_per_m=0.01, idle_w=3.6, llm_call_wh=0.05, speed_mps=0.5,
        llm_latency_base_s=10.0, llm_latency_per_room_s=0.0, llm_latency_jitter=0.0,
        llm_latency_max_s=30.0, shield_margin_wh=0.05,
        battery_wh={"small": 1.0, "medium": 2.0, "large": 4.0},
    )
    base.update(overrides)
    return MockTDGHEnv(MockEnvConfig(**base), n_actions=n_actions)


def reset(env, rooms, object_room, **options):
    obs, _ = env.reset(seed=0, options={"rooms": rooms, "object_room": object_room, **options})
    return obs


def rollout(env, seed, actions_rng):
    """Random-action episode; returns a list of (obs, reward, terminated, truncated, info)."""
    out = []
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        step = env.step(int(actions_rng.integers(env.n_actions)))
        out.append(step)
        done = step[2] or step[3]
    return obs, out


# ---------------------------------------------------------------- API
@pytest.mark.parametrize("n_actions", [3, 4])
def test_check_env_passes(n_actions):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # gymnasium's checker warns with UserWarning
        check_env(MockTDGHEnv(n_actions=n_actions), skip_render_check=True)


def test_seeded_determinism():
    env1, env2 = MockTDGHEnv(), MockTDGHEnv()
    for seed in range(20):
        obs1, steps1 = rollout(env1, seed, np.random.default_rng(seed))
        obs2, steps2 = rollout(env2, seed, np.random.default_rng(seed))
        assert np.array_equal(obs1, obs2) and np.array_equal(env1.rooms, env2.rooms)
        assert len(steps1) == len(steps2)
        for (o1, r1, t1, u1, i1), (o2, r2, t2, u2, i2) in zip(steps1, steps2):
            assert np.array_equal(o1, o2) and (r1, t1, u1, i1) == (r2, t2, u2, i2)
    env1.reset(seed=1)
    rooms1 = env1.rooms.copy()
    env1.reset(seed=2)
    assert not np.array_equal(rooms1, env1.rooms)


def test_observations_in_bounds():
    rng = np.random.default_rng(0)
    for n_actions in (3, 4):
        for size in ("small", "medium", "large"):
            env = MockTDGHEnv(n_actions=n_actions, battery_size=size)
            for seed in range(30):
                obs, steps = rollout(env, seed, rng)
                for o in [obs] + [s[0] for s in steps]:
                    assert o.dtype == np.float32 and o.shape == (OBS_DIM,)
                    assert np.all(o >= 0.0) and np.all(o <= 1.0)
                    assert o in env.observation_space


def test_observation_values_in_obs_fields_order():
    env = make_env()
    obs = reset(env, [(10.0, 0.0), (0.0, 10.0), (20.0, 20.0)], object_room=2)
    o = Observation.from_array(obs)
    assert len(obs) == len(OBS_FIELDS)
    assert o.battery_frac == pytest.approx(1.0)
    assert o.energy_to_dock == pytest.approx(0.0)
    assert o.explored_frac == pytest.approx(0.0)
    assert o.frontier_count == pytest.approx(3 / 16)
    assert o.top_frontier_angle_spread == pytest.approx(0.5)  # rooms at 0 and 90 degrees
    assert o.llm_score_ambiguity == pytest.approx(env.ambiguity, abs=1e-6)
    assert o.expected_llm_latency == pytest.approx(10.0 / 30.0)
    assert o.time_since_last_query == pytest.approx(1.0)  # no call yet

    obs, *_ = env.step(A[Action.FOLLOW_PLANNER])  # tie at 10 m: lowest index, (10, 0)
    o = Observation.from_array(obs)
    assert o.battery_frac == pytest.approx((2.0 - 0.1) / 2.0)
    assert o.energy_to_dock == pytest.approx(0.1 / 2.0)
    assert o.explored_frac == pytest.approx(1 / 3)
    assert o.frontier_count == pytest.approx(2 / 16)
    spread = math.acos(1 / math.sqrt(10))  # from (10, 0) to (0, 10) and (20, 20)
    assert o.top_frontier_angle_spread == pytest.approx(spread / math.pi, abs=1e-6)

    env = make_env(acc_clear=0.0, acc_ambiguous=0.0)  # wrong answer, so the episode goes on
    reset(env, [(10.0, 0.0), (0.0, 10.0), (20.0, 20.0)], object_room=2)
    obs, _, terminated, _, info = env.step(A[Action.ASK_WAIT])
    assert not terminated
    o = Observation.from_array(obs)
    assert o.time_since_last_query == pytest.approx(info["elapsed_s"] / 300.0, abs=1e-6)


def test_observation_is_clipped():
    env = make_env(acc_clear=0.0, acc_ambiguous=0.0, time_norm_s=1.0)
    rooms = [(float(i), 1.0) for i in range(1, 21)]  # 20 rooms > n_rooms_max = 16
    obs = reset(env, rooms, object_room=19)
    assert Observation.from_array(obs).frontier_count == 1.0
    obs, _, terminated, _, _ = env.step(A[Action.ASK_WAIT])  # 30+ s since the call, scale 1 s
    assert not terminated
    assert Observation.from_array(obs).time_since_last_query == 1.0
    assert obs in env.observation_space


def test_three_action_mapping():
    env = make_env(n_actions=3)
    assert env.action_space.n == 3 and env.actions == ACTION_SETS[3]
    assert env.actions[2] is Action.RETURN_DOCK
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    _, _, terminated, _, info = env.step(0)  # FOLLOW_PLANNER to the empty room
    assert not terminated and not info["llm_called"]
    _, reward, terminated, _, info = env.step(2)  # index 2 = RETURN_DOCK
    assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value
    assert not info["llm_called"] and reward == RewardConfig().home_no_object
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    _, _, _, _, info = env.step(1)  # ASK_WAIT
    assert info["llm_called"]
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    with pytest.raises(ValueError):
        env.step(3)


def test_step_before_reset_or_after_end_raises():
    env = make_env()
    with pytest.raises(RuntimeError):
        env.step(0)
    reset(env, [(3.0, 4.0)], object_room=0)
    env.step(A[Action.RETURN_DOCK])
    with pytest.raises(RuntimeError):
        env.step(0)


# ---------------------------------------------------------- scenarios
def test_follow_to_object_room_succeeds_with_expected_energy():
    env = make_env()
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)  # 5 m, then 5 m more
    _, reward, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert not terminated and reward == 0.0
    assert info["energy_wh"] == pytest.approx(0.05) and info["elapsed_s"] == pytest.approx(10.0)
    assert not info["object_found"] and env.visited.tolist() == [True, False]
    _, reward, terminated, truncated, info = env.step(A[Action.FOLLOW_PLANNER])
    assert terminated and not truncated
    assert info["outcome"] == Outcome.SUCCESS.value and info["object_found"]
    assert reward == RewardConfig().success
    assert info["energy_wh"] == pytest.approx(0.05 + 0.10)  # 5 m out, 10 m back home
    assert info["elapsed_s"] == pytest.approx(30.0)
    assert info["path_length_m"] == pytest.approx(20.0)
    assert info["optimal_path_m"] == pytest.approx(20.0)
    assert env.remaining_wh == pytest.approx(2.0 - 0.2)


def test_return_dock_gives_home_no_object():
    env = make_env()
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    env.step(A[Action.FOLLOW_PLANNER])
    _, reward, terminated, _, info = env.step(A[Action.RETURN_DOCK])
    assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value
    assert info["energy_wh"] == pytest.approx(0.05) and info["path_length_m"] == pytest.approx(10.0)
    assert reward == RewardConfig().home_no_object
    reset(env, [(3.0, 4.0)], object_room=0)  # straight home from the dock costs nothing
    _, _, terminated, _, info = env.step(A[Action.RETURN_DOCK])
    assert terminated and info["outcome"] == Outcome.HOME_NO_OBJECT.value
    assert info["energy_wh"] == 0.0


def test_ask_wait_charges_call_and_idle_energy():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0)  # the LLM always finds the object
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    assert env.llm_room == 1 and env.planner_room == 0
    _, _, terminated, _, info = env.step(A[Action.ASK_WAIT])
    assert info["llm_called"] and terminated and info["outcome"] == Outcome.SUCCESS.value
    # call 0.05 + idle 10 s * 0.001 + 10 m out + 10 m back
    assert info["energy_wh"] == pytest.approx(0.05 + 0.01 + 0.10 + 0.10)
    assert info["elapsed_s"] == pytest.approx(10.0 + 20.0 + 20.0)
    assert info["wasted_distance_m"] == 0.0


def test_ask_wait_wrong_answer():
    env = make_env(acc_clear=0.0, acc_ambiguous=0.0)  # the LLM is always wrong
    reset(env, [(3.0, 4.0), (0.0, 10.0)], object_room=0)
    assert env.llm_room == 1  # the only other unvisited room
    obs, _, terminated, _, info = env.step(A[Action.ASK_WAIT])
    assert not terminated and info["llm_called"] and not info["object_found"]
    assert info["energy_wh"] == pytest.approx(0.05 + 0.01 + 0.10)
    assert info["elapsed_s"] == pytest.approx(30.0)
    assert Observation.from_array(obs).time_since_last_query == pytest.approx(30.0 / 300.0)


def test_ask_drive_no_waste_when_llm_agrees():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0)
    reset(env, [(6.0, 8.0), (0.0, 15.0)], object_room=0)  # object in the planner's room
    assert env.llm_room == env.planner_room == 0
    _, _, terminated, _, info = env.step(A[Action.ASK_DRIVE])
    assert terminated and info["outcome"] == Outcome.SUCCESS.value and info["llm_called"]
    assert info["llm_agreed"] and info["wasted_distance_m"] == 0.0
    assert info["energy_wh"] == pytest.approx(0.05 + 0.10 + 0.10)  # no idle energy
    assert info["elapsed_s"] == pytest.approx(40.0)


def test_ask_drive_waste_when_llm_disagrees():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0)
    reset(env, [(8.0, 0.0), (0.0, 10.0)], object_room=1)  # planner: room 0, LLM: room 1
    assert env.planner_room == 0 and env.llm_room == 1
    _, _, terminated, _, info = env.step(A[Action.ASK_DRIVE])
    assert info["llm_called"] and not info["llm_agreed"]
    # 10 s * 0.5 m/s = 5 m toward (8, 0), then from (5, 0) to (0, 10).
    turn = math.hypot(5.0, 10.0)
    assert info["wasted_distance_m"] == pytest.approx(5.0 + turn - 10.0)
    assert terminated and info["outcome"] == Outcome.SUCCESS.value
    assert info["energy_wh"] == pytest.approx(0.05 + 0.01 * (5.0 + turn) + 0.10)
    assert info["path_length_m"] == pytest.approx(5.0 + turn + 10.0)


def test_ask_drive_reaches_planner_room_before_the_answer():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0, llm_latency_base_s=30.0)  # 15 m lead
    reset(env, [(3.0, 4.0), (0.0, 10.0)], object_room=1)
    _, _, terminated, _, info = env.step(A[Action.ASK_DRIVE])
    # 5 m to room 0 (10 s), look, wait 20 s for the answer, then go to room 1.
    leg = math.hypot(3.0, 6.0)
    assert env.visited.tolist() == [True, True]
    assert info["wasted_distance_m"] == pytest.approx(5.0 + leg - 10.0)
    assert info["energy_wh"] == pytest.approx(0.05 + 0.05 + 0.02 + 0.01 * leg + 0.10)
    assert info["elapsed_s"] == pytest.approx(10.0 + 20.0 + 2.0 * leg + 20.0)
    assert terminated and info["outcome"] == Outcome.SUCCESS.value


def test_battery_dies_during_the_ask_drive_lead():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0)
    reset(env, [(8.0, 0.0), (0.0, 10.0)], object_room=1, battery_wh=0.07)  # call 0.05, then 2 m
    _, _, terminated, _, info = env.step(A[Action.ASK_DRIVE])
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and info["llm_called"]
    assert info["path_length_m"] == pytest.approx(2.0) and info["elapsed_s"] == pytest.approx(4.0)
    assert info["wasted_distance_m"] == 0.0 and env.remaining_wh == 0.0


def test_battery_dies_waiting_for_the_answer_in_the_planner_room():
    env = make_env(acc_clear=1.0, acc_ambiguous=1.0, llm_latency_base_s=30.0)  # 15 m lead
    reset(env, [(3.0, 4.0), (0.0, 10.0)], object_room=1, battery_wh=0.11)
    _, _, terminated, _, info = env.step(A[Action.ASK_DRIVE])
    # call 0.05 + 5 m (0.05 Wh, 10 s), then only 10 s of the 20 s wait are left (0.01 Wh)
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value
    assert env.visited.tolist() == [True, False] and info["wasted_distance_m"] == 0.0
    assert info["path_length_m"] == pytest.approx(5.0) and info["elapsed_s"] == pytest.approx(20.0)


def test_ask_actions_use_the_actual_latency_not_the_expected_one():
    # With jitter the actual latency (hidden) differs from the expected one (observed).
    env = make_env(llm_latency_jitter=0.5, acc_clear=1.0, acc_ambiguous=1.0)
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1)
    latency = env.latency_s
    assert env.expected_latency_s == 10.0 and abs(latency - 10.0) > 0.5
    _, _, terminated, _, info = env.step(A[Action.ASK_WAIT])
    assert terminated and info["outcome"] == Outcome.SUCCESS.value
    assert info["elapsed_s"] == pytest.approx(latency + 20.0 + 20.0)  # wait, 10 m out, 10 m back
    assert info["energy_wh"] == pytest.approx(0.05 + 0.001 * latency + 0.10 + 0.10)

    reset(env, [(8.0, 0.0), (0.0, 10.0)], object_room=1)  # planner: room 0, LLM: room 1
    latency = env.latency_s
    assert abs(latency - env.expected_latency_s) > 0.5
    lead = 0.5 * latency  # at most 7.5 m, so still on the way to room 0 when the answer comes
    _, _, _, _, info = env.step(A[Action.ASK_DRIVE])
    turn = math.hypot(lead, 10.0)
    assert info["wasted_distance_m"] == pytest.approx(lead + turn - 10.0)
    assert info["path_length_m"] == pytest.approx(lead + turn + 10.0)


def test_expected_latency_counts_the_unvisited_rooms():
    env = make_env(llm_latency_per_room_s=2.0)  # 10 s + 2 s per unvisited room, capped at 30 s
    obs = reset(env, [(3.0, 4.0), (6.0, 8.0), (9.0, 12.0)], object_room=2)
    assert Observation.from_array(obs).expected_llm_latency == pytest.approx(16.0 / 30.0)
    obs, *_ = env.step(A[Action.FOLLOW_PLANNER])
    assert Observation.from_array(obs).expected_llm_latency == pytest.approx(14.0 / 30.0)
    obs = reset(env, [(float(i), 1.0) for i in range(1, 21)], object_room=19)  # 50 s -> cap
    assert Observation.from_array(obs).expected_llm_latency == 1.0 and env.latency_s == 30.0


def test_planner_picks_the_room_nearest_the_robot():
    env = make_env()
    reset(env, [(10.0, 0.0), (0.0, 2.0), (0.0, 12.0)], object_room=0)
    assert env.planner_room == 1  # 2 m from the dock
    env.step(A[Action.FOLLOW_PLANNER])
    # From (0, 2) room 2 is 10 m away and room 0 10.2 m (from the dock, room 0 would be nearer).
    assert env.pos.tolist() == [0.0, 2.0] and env.planner_room == 2
    _, _, terminated, _, _ = env.step(A[Action.FOLLOW_PLANNER])
    assert not terminated and env.pos.tolist() == [0.0, 12.0]
    assert env.visited.tolist() == [False, True, True] and env.planner_room == 0


def test_decision_point_rules_hold_after_leaving_the_dock():
    """At every decision point: the planner's room is the unvisited room nearest the robot and a
    wrong LLM answer is another unvisited room. Every step that does not end the episode visits
    a new room."""
    env = make_env(acc_clear=0.3, acc_ambiguous=0.0)  # often wrong, so wrong answers get checked
    searching = [A[a] for a in (Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE)]
    rng = np.random.default_rng(3)
    wrong_answers_checked = 0
    for seed in range(60):
        env.reset(seed=seed, options={"battery_size": "large"})
        done = False
        while not done:
            unvisited = np.flatnonzero(~env.visited)
            nearest = unvisited[np.argmin(np.hypot(*(env.rooms[unvisited] - env.pos).T))]
            assert env.planner_room == nearest
            if env.llm_room != env.object_room:
                assert not env.visited[env.llm_room], "a wrong LLM answer must be an unvisited room"
                wrong_answers_checked += bool(env.visited.any())
            before = env.visited.sum()
            _, _, done, _, _ = env.step(int(rng.choice(searching)))
            assert done or env.visited.sum() > before
    assert wrong_answers_checked > 50


@pytest.mark.parametrize("action", [Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE])
def test_shield_fires_at_the_reserve(action):
    env = make_env()
    reset(env, [(6.0, 8.0), (12.0, 16.0)], object_room=1, battery_size="large", battery_wh=0.24)
    _, _, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])  # 0.10 Wh, 0.14 left
    assert not terminated and not info["shield_intervened"]
    assert env.remaining_wh <= env.energy_to_dock_wh + env.cfg.shield_margin_wh
    pos, path = env.pos.copy(), env.path_length_m
    _, reward, terminated, truncated, info = env.step(A[action])
    assert info["shield_intervened"] and terminated and not truncated
    assert info["outcome"] == Outcome.SHIELD.value and reward == RewardConfig().shield
    assert info["energy_wh"] == 0.0 and info["elapsed_s"] == 0.0 and not info["llm_called"]
    assert np.array_equal(env.pos, pos) and env.path_length_m == path  # no movement


def test_shield_never_fires_on_return_dock():
    env = make_env()
    reset(env, [(6.0, 8.0), (12.0, 16.0)], object_room=1, battery_size="large", battery_wh=0.24)
    env.step(A[Action.FOLLOW_PLANNER])
    _, _, terminated, _, info = env.step(A[Action.RETURN_DOCK])
    assert terminated and not info["shield_intervened"]
    assert info["outcome"] == Outcome.HOME_NO_OBJECT.value
    # Even when home is out of reach, RETURN_DOCK is not shielded: the battery dies.
    reset(env, [(30.0, 40.0), (0.0, 60.0)], object_room=1, battery_size="large", battery_wh=0.55)
    env.step(A[Action.FOLLOW_PLANNER])  # 50 m, 0.05 Wh left
    _, reward, terminated, _, info = env.step(A[Action.RETURN_DOCK])
    assert terminated and not info["shield_intervened"]
    assert info["outcome"] == Outcome.BATTERY_DEAD.value and reward == RewardConfig().battery_dead
    assert info["path_length_m"] == pytest.approx(55.0)


def test_shield_fires_exactly_at_the_reserve():
    env = make_env()
    reset(env, [(3.0, 4.0)], object_room=0, battery_wh=0.05)  # remaining == 0 Wh to dock + margin
    _, _, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert terminated and info["shield_intervened"] and info["outcome"] == Outcome.SHIELD.value


@pytest.mark.parametrize("action", list(Action))
def test_stranded_robot_runs_out_of_battery_whatever_it_does(action):
    # Once the dock is out of reach the shield cannot help, so no action earns the milder
    # shield penalty: every one ends like RETURN_DOCK, with the battery dying on the way.
    env = make_env()
    reset(env, [(30.0, 40.0), (0.0, 60.0)], object_room=1, battery_size="large", battery_wh=0.55)
    env.step(A[Action.FOLLOW_PLANNER])  # 50 m out: 0.05 Wh left, 0.5 Wh needed to get home
    assert not env.dock_in_reach
    _, reward, terminated, _, info = env.step(A[action])
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value
    assert reward == RewardConfig().battery_dead
    assert not info["shield_intervened"] and not info["llm_called"]
    assert info["path_length_m"] == pytest.approx(55.0) and env.remaining_wh == 0.0  # 5 m homeward


def test_exactly_enough_energy_to_get_home_is_not_stranded():
    env = make_env()
    reset(env, [(3.0, 4.0), (6.0, 8.0)], object_room=1, battery_wh=0.10)
    env.step(A[Action.FOLLOW_PLANNER])  # 5 m: 0.05 Wh left, exactly the 0.05 Wh needed to get home
    assert env.dock_in_reach
    _, reward, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert terminated and info["shield_intervened"] and info["outcome"] == Outcome.SHIELD.value
    assert reward == RewardConfig().shield


def test_shield_can_be_disabled():
    env = make_env(shield_enabled=False)
    reset(env, [(3.0, 4.0)], object_room=0, battery_wh=0.04)
    _, _, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert not info["shield_intervened"] and info["outcome"] == Outcome.BATTERY_DEAD.value


def test_battery_dies_mid_drive():
    env = make_env()
    reset(env, [(30.0, 40.0)], object_room=0, battery_size="large", battery_wh=0.3)
    _, reward, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])  # needs 0.5 Wh
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value
    assert reward == RewardConfig().battery_dead and not info["object_found"]
    assert info["energy_wh"] == pytest.approx(0.3) and env.remaining_wh == 0.0
    assert info["path_length_m"] == pytest.approx(30.0) and info["elapsed_s"] == pytest.approx(60.0)
    assert env.pos == pytest.approx([18.0, 24.0])  # stopped 30 m along the way


def test_battery_dies_on_the_way_home_with_the_object():
    env = make_env()
    reset(env, [(30.0, 40.0)], object_room=0, battery_size="large", battery_wh=0.8)
    _, _, terminated, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and info["object_found"]
    assert info["path_length_m"] == pytest.approx(80.0) and info["energy_wh"] == pytest.approx(0.8)


def test_battery_dies_while_waiting_for_the_llm():
    env = make_env()
    reset(env, [(3.0, 4.0)], object_room=0, battery_wh=0.055)  # call 0.05, then 5 s of idle
    _, _, terminated, _, info = env.step(A[Action.ASK_WAIT])
    assert terminated and info["outcome"] == Outcome.BATTERY_DEAD.value and info["llm_called"]
    assert info["energy_wh"] == pytest.approx(0.055) and info["elapsed_s"] == pytest.approx(5.0)
    assert info["path_length_m"] == 0.0


def test_timeout_after_max_decisions():
    env = make_env(max_decisions=2)
    reset(env, [(5.0, 0.0), (10.0, 0.0), (15.0, 0.0), (20.0, 0.0)], object_room=3)
    _, _, terminated, _, _ = env.step(A[Action.FOLLOW_PLANNER])
    assert not terminated
    _, reward, terminated, truncated, info = env.step(A[Action.FOLLOW_PLANNER])
    assert terminated and not truncated and info["outcome"] == Outcome.TIMEOUT.value
    assert reward == RewardConfig().timeout
    # A decision that ends the episode by itself keeps its own outcome.
    env = make_env(max_decisions=1)
    reset(env, [(3.0, 4.0)], object_room=0)
    _, _, _, _, info = env.step(A[Action.FOLLOW_PLANNER])
    assert info["outcome"] == Outcome.SUCCESS.value


def test_every_step_info_key_is_present():
    rng = np.random.default_rng(1)
    outcomes = set()
    for n_actions in (3, 4):
        env = MockTDGHEnv(n_actions=n_actions, battery_size="small")
        for seed in range(100):
            _, steps = rollout(env, seed, rng)
            for i, (_, _, terminated, truncated, info) in enumerate(steps):
                assert not truncated
                assert STEP_KEYS <= set(info)
                for key in ("elapsed_s", "energy_wh", "wasted_distance_m"):
                    assert isinstance(info[key], float) and info[key] >= 0.0
                for key in ("llm_called", "llm_agreed", "shield_intervened", "object_found"):
                    assert isinstance(info[key], bool)
                assert info["llm_called"] or not info["llm_agreed"]
                last = i == len(steps) - 1
                assert terminated == last
                assert (LAST_STEP_KEYS <= set(info)) if last else not (LAST_STEP_KEYS & set(info))
            outcomes.add(steps[-1][4]["outcome"])
            assert steps[-1][4]["optimal_path_m"] > 0.0
    assert outcomes <= {o.value for o in Outcome}
    assert {"success", "home_no_object", "shield"} <= outcomes


def test_final_reward_is_step_plus_terminal_reward():
    reward_cfg = RewardConfig(energy_cost_per_wh=0.5, time_cost_per_s=0.001)
    env = MockTDGHEnv(MockEnvConfig(reward=reward_cfg), battery_size="small")
    rng = np.random.default_rng(2)
    for seed in range(50):
        _, steps = rollout(env, seed, rng)
        for _, reward, terminated, _, info in steps:
            expected = step_reward(info["energy_wh"], info["elapsed_s"], reward_cfg)
            if terminated:
                expected += terminal_reward(info["outcome"], reward_cfg)
            assert reward == pytest.approx(expected)


def test_llm_accuracy_follows_ambiguity():
    env = MockTDGHEnv()  # acc_clear 0.95, acc_ambiguous 0.05
    clear, ambiguous = [], []
    for seed in range(4000):
        obs, _ = env.reset(seed=seed)
        assert obs[OBS_FIELDS.index("llm_score_ambiguity")] == pytest.approx(env.ambiguity, abs=1e-6)
        correct = env.llm_room == env.object_room
        if env.ambiguity < 0.2:
            clear.append(correct)
        elif env.ambiguity > 0.8:
            ambiguous.append(correct)
    assert np.mean(clear) == pytest.approx(0.95 - 0.9 * 0.1, abs=0.05)
    assert np.mean(ambiguous) == pytest.approx(0.95 - 0.9 * 0.9, abs=0.05)


# --------------------------------------------------- options and config
def test_reset_options():
    env = make_env()
    obs, info = env.reset(seed=0, options={"battery_size": "small"})
    assert env.capacity_wh == 1.0 and info["capacity_wh"] == 1.0
    assert Observation.from_array(obs).battery_frac == 1.0  # a fraction of this episode's battery
    _, info = env.reset(seed=0)  # the option lasts one episode
    assert env.capacity_wh == 2.0 and info["battery_size"] == "medium"
    for bad in ({"bogus": 1}, {"battery_size": "huge"}, {"battery_wh": 0.0},
                {"battery_wh": 2.5}, {"rooms": [(1.0, 2.0)], "object_room": 1},
                {"rooms": [1.0, 2.0]}, {"rooms": []}):
        with pytest.raises(ValueError):
            env.reset(seed=0, options=bad)


def test_constructor_arguments():
    with pytest.raises(ValueError):
        MockTDGHEnv(n_actions=5)
    with pytest.raises(ValueError):
        MockTDGHEnv(battery_size="huge")
    env = MockTDGHEnv({"n_rooms_min": 3, "n_rooms_max": 3}, battery_size="large")
    _, info = env.reset(seed=0)
    assert info["n_rooms"] == 3 and env.capacity_wh == env.cfg.battery_wh["large"]


def test_config_round_trip_and_validation():
    cfg = MockEnvConfig()
    d = json.loads(json.dumps(cfg.to_dict()))
    assert MockEnvConfig.from_dict(d) == cfg
    merged = MockEnvConfig.from_dict({"battery_wh": {"small": 0.5}, "reward": {"shield": -6.0}})
    assert merged.battery_wh == {**cfg.battery_wh, "small": 0.5}
    assert merged.reward == RewardConfig(shield=-6.0)
    for bad in ({"bogus": 1}, {"reward": {"bogus": 1}}, {"n_rooms_min": 9, "n_rooms_max": 8},
                {"battery_size": "huge"}, {"acc_clear": 1.5}, {"llm_latency_jitter": 1.0},
                {"speed_mps": 0.0}, {"reward": {"shield": -20.0}}):
        with pytest.raises(ValueError):
            MockEnvConfig.from_dict(bad)


# ------------------------------------------------------ calibration
def _success_rate(choose, episodes=400):
    """Scripted rule on the small battery with the calibration's return rule."""
    env = MockTDGHEnv(battery_size="small")
    cfg = env.cfg
    reserve_wh = cfg.shield_margin_wh + cfg.drive_wh_per_m * 10.0
    wins = 0
    for seed in range(episodes):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            spare_wh = (obs[0] - obs[1]) * env.capacity_wh
            action = Action.RETURN_DOCK if spare_wh < reserve_wh else choose(obs)
            obs, _, done, _, info = env.step(A[action])
        wins += info["outcome"] == Outcome.SUCCESS.value
    return wins / episodes


def test_small_battery_is_a_real_decision_problem():
    never_ask = _success_rate(lambda o: Action.FOLLOW_PLANNER)
    ask_when_clear = _success_rate(
        lambda o: Action.ASK_WAIT if o[5] < 0.4 else Action.FOLLOW_PLANNER)
    assert ask_when_clear - never_ask >= 0.10
    assert ask_when_clear < 0.95  # still not solved by a fixed rule
