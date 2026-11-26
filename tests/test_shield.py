"""Tests for the safety shield (core/shield.py), the spec for issue #9.

Rules (CLAUDE.md, "Safety shield"):
- Collision guard first: an obstacle closer than min_obstacle_dist_m means stop
  (safe_action None), whatever the action.
- Battery reserve: if remaining_wh <= energy_to_dock_wh + battery_margin_wh, any
  action other than RETURN_DOCK becomes RETURN_DOCK. An unknown (NaN)
  energy_to_dock_wh counts as low: unknown means be careful, never free.
- Choosing RETURN_DOCK yourself is never an intervention.
- filter() returns (safe_action, intervened) and counts every intervention.

The values are exact in binary, so the boundary tests do not depend on rounding.
"""
import importlib
import math

import pytest

from core.shield import SafetyShield
from core.types import Action

MARGIN_WH = 0.125
MIN_DIST_M = 0.25
FAR_M = 5.0  # no obstacle nearby
NOT_HOME = (Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE)


@pytest.fixture
def shield():
    return SafetyShield(battery_margin_wh=MARGIN_WH, min_obstacle_dist_m=MIN_DIST_M)


def test_module_imports():
    importlib.import_module("core.shield")


def test_starts_with_no_interventions(shield):
    assert shield.interventions == 0


@pytest.mark.parametrize("action", list(Action))
def test_safe_action_passes_through(shield, action):
    assert shield.filter(action, 1.0, 0.5, FAR_M) == (action, False)
    assert shield.interventions == 0


@pytest.mark.parametrize("action", NOT_HOME)
def test_low_battery_forces_return_dock(shield, action):
    assert shield.filter(action, 0.5, 0.5, FAR_M) == (Action.RETURN_DOCK, True)
    assert shield.interventions == 1


def test_reserve_boundary_counts_as_low(shield):
    # 0.625 == 0.5 + 0.125, and the rule is "remaining <= energy to dock + margin"
    assert shield.filter(Action.FOLLOW_PLANNER, 0.625, 0.5, FAR_M) == (Action.RETURN_DOCK, True)


def test_just_above_reserve_is_safe(shield):
    assert shield.filter(Action.FOLLOW_PLANNER, 0.75, 0.5, FAR_M) == (Action.FOLLOW_PLANNER, False)


def test_already_going_home_is_not_an_intervention(shield):
    assert shield.filter(Action.RETURN_DOCK, 0.25, 0.5, FAR_M) == (Action.RETURN_DOCK, False)
    assert shield.interventions == 0


@pytest.mark.parametrize("action", NOT_HOME)
def test_unknown_energy_to_dock_counts_as_low(shield, action):
    assert shield.filter(action, 1.0, math.nan, FAR_M) == (Action.RETURN_DOCK, True)


@pytest.mark.parametrize("action", list(Action))
def test_obstacle_too_close_stops(shield, action):
    assert shield.filter(action, 1.0, 0.5, 0.125) == (None, True)
    assert shield.interventions == 1


def test_obstacle_at_exactly_min_distance_is_allowed(shield):
    assert shield.filter(Action.FOLLOW_PLANNER, 1.0, 0.5, MIN_DIST_M) == (Action.FOLLOW_PLANNER, False)


def test_obstacle_check_comes_before_battery_check(shield):
    # both rules fire: stop first rather than drive home into the obstacle
    assert shield.filter(Action.FOLLOW_PLANNER, 0.25, 0.5, 0.125) == (None, True)
    assert shield.interventions == 1


def test_counts_every_intervention(shield):
    shield.filter(Action.FOLLOW_PLANNER, 0.25, 0.5, FAR_M)  # battery rule: counted
    shield.filter(Action.ASK_WAIT, 1.0, 0.5, 0.125)         # obstacle rule: counted
    shield.filter(Action.FOLLOW_PLANNER, 1.0, 0.5, FAR_M)   # safe: not counted
    shield.filter(Action.RETURN_DOCK, 0.25, 0.5, FAR_M)     # its own choice: not counted
    assert shield.interventions == 2
