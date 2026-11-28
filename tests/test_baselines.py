import pytest

from core.policies.baselines import (
    AlwaysAskDrive,
    AlwaysAskWait,
    ConfidenceThreshold,
    HandTunedRule,
    NeverAsk,
    PeriodicAsk,
)
from core.types import Action, Observation


def make_observation(**changes):
    values = {
        "battery_frac": 0.8,
        "energy_to_dock": 0.2,
        "explored_frac": 0.4,
        "frontier_count": 0.5,
        "top_frontier_angle_spread": 0.3,
        "llm_score_ambiguity": 0.2,
        "expected_llm_latency": 0.1,
        "time_since_last_query": 0.5,
    }
    values.update(changes)
    return Observation(**values)


@pytest.mark.parametrize(
    "policy_class, expected",
    [
        (NeverAsk, Action.FOLLOW_PLANNER),
        (AlwaysAskWait, Action.ASK_WAIT),
        (AlwaysAskDrive, Action.ASK_DRIVE),
    ],
)
def test_constant_policies(policy_class, expected):
    policy = policy_class()
    obs = make_observation()

    assert policy.act(obs) == expected
    assert policy.act(obs.to_array()) == expected


def test_periodic_ask_schedule():
    policy = PeriodicAsk(every_n=3)
    obs = make_observation()

    actions = [policy.act(obs) for _ in range(7)]

    assert actions == [
        Action.ASK_WAIT,
        Action.FOLLOW_PLANNER,
        Action.FOLLOW_PLANNER,
        Action.ASK_WAIT,
        Action.FOLLOW_PLANNER,
        Action.FOLLOW_PLANNER,
        Action.ASK_WAIT,
    ]


def test_periodic_reset_starts_new_episode():
    policy = PeriodicAsk(every_n=3)
    obs = make_observation()
    policy.act(obs)
    policy.act(obs)

    policy.reset()

    assert policy.act(obs) == Action.ASK_WAIT
    assert policy.act(obs) == Action.FOLLOW_PLANNER


@pytest.mark.parametrize("period", [0, -1, 1.5, True])
def test_periodic_rejects_invalid_period(period):
    with pytest.raises(ValueError):
        PeriodicAsk(every_n=period)


@pytest.mark.parametrize(
    "ambiguity, frontier_count, expected",
    [
        (0.49, 0.5, Action.FOLLOW_PLANNER),
        (0.50, 0.5, Action.ASK_WAIT),
        (0.90, 0.5, Action.ASK_WAIT),
        (0.90, 0.0, Action.FOLLOW_PLANNER),
    ],
)
def test_confidence_threshold(ambiguity, frontier_count, expected):
    policy = ConfidenceThreshold(threshold=0.5)
    obs = make_observation(
        llm_score_ambiguity=ambiguity,
        frontier_count=frontier_count,
    )

    assert policy.act(obs) == expected
    assert policy.act(obs.to_array()) == expected


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_confidence_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        ConfidenceThreshold(threshold=threshold)


@pytest.mark.parametrize(
    "changes, expected",
    [
        (
            {"battery_frac": 0.1, "llm_score_ambiguity": 0.9},
            Action.RETURN_DOCK,
        ),
        (
            {"battery_frac": 0.25, "energy_to_dock": 0.2},
            Action.RETURN_DOCK,
        ),
        (
            {"frontier_count": 0.0, "llm_score_ambiguity": 0.9},
            Action.RETURN_DOCK,
        ),
                (
            {"llm_score_ambiguity": 0.5},
            Action.FOLLOW_PLANNER,
        ),
        (
            {"llm_score_ambiguity": 0.749},
            Action.FOLLOW_PLANNER,
        ),
        (
            {"llm_score_ambiguity": 0.75},
            Action.ASK_WAIT,
        ),
        (
            {"llm_score_ambiguity": 0.9},
            Action.ASK_WAIT,
        ),
        (
            {"llm_score_ambiguity": 0.2},
            Action.FOLLOW_PLANNER,
        ),
    ],
)
def test_hand_tuned_rule_priorities(changes, expected):
    policy = HandTunedRule()
    obs = make_observation(**changes)

    assert policy.act(obs) == expected
    assert policy.act(obs.to_array()) == expected

@pytest.mark.parametrize(
    "battery_frac, expected",
    [
        (0.399, Action.RETURN_DOCK),
        (0.400, Action.RETURN_DOCK),
        (0.401, Action.ASK_WAIT),
    ],
)
def test_hand_tuned_rule_battery_margin(battery_frac, expected):
    policy = HandTunedRule()
    obs = make_observation(
        battery_frac=battery_frac,
        energy_to_dock=0.25,
        frontier_count=1.0,
        llm_score_ambiguity=0.9,
    )
    assert policy.act(obs) == expected


def test_hand_tuned_rule_selected_parameters():
    policy = HandTunedRule()
    assert policy.battery_margin == 0.15
    assert policy.ambiguity_threshold == 0.75
