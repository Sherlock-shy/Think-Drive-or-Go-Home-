"""Tests for core/reward.py: ordering, terminal and step rewards, shield rule."""
import dataclasses

import pytest

from core.reward import Outcome, RewardConfig, check_ordering, step_reward, terminal_reward
from core.types import ACTION_SETS, Action
from experiments.mock_env import MockEnvConfig, MockTDGHEnv


def test_default_config_is_valid():
    cfg = RewardConfig()
    check_ordering(cfg)
    assert cfg.success > cfg.home_no_object > cfg.shield
    assert cfg.shield > max(cfg.battery_dead, cfg.collision, cfg.timeout)


@pytest.mark.parametrize("bad", [
    {"success": -1.0},              # success not above home_no_object
    {"home_no_object": 10.0},       # equal to success
    {"home_no_object": -5.0},       # equal to shield
    {"shield": 0.0},                # shield above home_no_object
    {"shield": -10.0},              # shield equal to the real failures
    {"battery_dead": -4.0},         # a real failure above the shield
    {"collision": -5.0},
    {"timeout": -3.0},
    {"energy_cost_per_wh": -0.1},   # step costs must be >= 0
    {"time_cost_per_s": -0.1},
])
def test_bad_ordering_raises(bad):
    with pytest.raises(ValueError):
        RewardConfig(**bad)


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RewardConfig().shield = -20.0


def test_terminal_reward_for_every_outcome():
    cfg = RewardConfig(success=7.0, home_no_object=-2.0, shield=-4.0,
                       battery_dead=-11.0, collision=-12.0, timeout=-13.0)
    expected = {
        Outcome.SUCCESS: 7.0,
        Outcome.HOME_NO_OBJECT: -2.0,
        Outcome.SHIELD: -4.0,
        Outcome.BATTERY_DEAD: -11.0,
        Outcome.COLLISION: -12.0,
        Outcome.TIMEOUT: -13.0,
    }
    assert set(expected) == set(Outcome)
    for outcome, value in expected.items():
        assert terminal_reward(outcome, cfg) == value
        assert terminal_reward(outcome.value, cfg) == value  # plain strings from info dicts
    assert [o for o in Outcome if o.is_success] == [Outcome.SUCCESS]


def test_terminal_reward_rejects_unknown_outcome():
    with pytest.raises(ValueError):
        terminal_reward("crashed_into_wall", RewardConfig())


def test_step_reward_is_zero_by_default():
    assert step_reward(3.0, 120.0, RewardConfig()) == 0.0


def test_step_reward_is_a_cost():
    cfg = RewardConfig(energy_cost_per_wh=0.5, time_cost_per_s=0.01)
    assert step_reward(2.0, 30.0, cfg) == pytest.approx(-(0.5 * 2.0 + 0.01 * 30.0))
    assert step_reward(2.0, 30.0, cfg) < 0.0
    assert step_reward(0.0, 0.0, cfg) == 0.0


def test_shield_rule_is_needed():
    # If the episode went on after the shield, shield + success would beat going home.
    cfg = RewardConfig()
    assert cfg.shield + cfg.success > cfg.home_no_object


@pytest.mark.parametrize("cfg", [
    RewardConfig(),
    RewardConfig(success=1.0, home_no_object=0.5, shield=0.0, battery_dead=-0.1,
                 collision=-0.1, timeout=-0.1),
    RewardConfig(energy_cost_per_wh=1.0, time_cost_per_s=0.01),
])
def test_shield_then_success_cannot_beat_home_without_object(cfg):
    # The shield ends the episode, so a shielded episode earns the shield penalty
    # plus step costs (<= 0) and never the success reward.
    best_shielded = terminal_reward(Outcome.SHIELD, cfg) + step_reward(0.0, 0.0, cfg)
    assert best_shielded < terminal_reward(Outcome.HOME_NO_OBJECT, cfg)


def test_shield_ends_the_episode_in_the_mock_env():
    cfg = RewardConfig()
    env = MockTDGHEnv(MockEnvConfig(shield_margin_wh=0.05, reward=cfg), n_actions=4)
    follow = ACTION_SETS[4].index(Action.FOLLOW_PLANNER)
    # The object is in the only room, but the battery is already at the reserve.
    env.reset(seed=0, options={"rooms": [(3.0, 4.0)], "object_room": 0, "battery_wh": 0.04})
    _, reward, terminated, truncated, info = env.step(follow)
    assert info["shield_intervened"] and terminated and not truncated
    assert info["outcome"] == Outcome.SHIELD.value and not info["object_found"]
    assert reward == cfg.shield < cfg.home_no_object
    with pytest.raises(RuntimeError):  # nothing more to collect in this episode
        env.step(follow)
