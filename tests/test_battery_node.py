"""Tests for battery_node's LLM charge: each answer costs the energy llm_node reports.

No ROS install needed: the node is imported for real against the ROS stand-ins of
tests/test_semantic_ros.py, which build the tdgh_interfaces messages from the .msg files.
"""
import math
import re

import pytest

import test_semantic_ros as stand_ins

ros = stand_ins.ros  # the fixture that imports tdgh_ros nodes against the ROS stand-ins
CAPACITY_WH, LLM_CALL_WH = 20.0, 0.0032


def battery_node(ros):
    """A battery_node and the callback it runs for each /tdgh/energy_events message."""
    ros.params.update(capacity_wh=CAPACITY_WH, drive_wh_per_m=0.5, idle_w=5.0, llm_call_wh=LLM_CALL_WH)
    energy_events = ros.load("common").ENERGY_EVENTS
    node = ros.load("battery_node").BatteryNode()
    _, on_energy = node.subscriptions[energy_events]
    return node, on_energy


def event(ros, energy_wh, source=None, duration_s=0.8):
    EnergyEvent = ros.msg.EnergyEvent
    return EnergyEvent(source=EnergyEvent.SOURCE_LLM if source is None else source,
                       energy_wh=energy_wh, duration_s=duration_s)


def test_each_llm_answer_costs_the_energy_llm_node_measured(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, 0.0125))
    on_energy(event(ros, 0.0031))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - 0.0125 - 0.0031)


def test_an_answer_that_reports_no_energy_costs_llm_call_wh(ros):
    node, on_energy = battery_node(ros)  # the stub backend reports 0 (stub_energy_wh)
    on_energy(event(ros, 0.0))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - LLM_CALL_WH)


def test_an_answer_that_sent_no_query_costs_nothing(ros):
    node, on_energy = battery_node(ros)  # fewer than two frontiers: 0 Wh in 0 s
    on_energy(event(ros, 0.0, duration_s=0.0))
    assert node.battery.remaining_wh == CAPACITY_WH


def test_an_impossible_energy_costs_llm_call_wh_and_is_logged(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, math.nan))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - LLM_CALL_WH)
    assert "llm_call_wh" in str(node.get_logger().warning.call_args)


def test_without_tdgh_yaml_an_answer_that_reports_no_energy_costs_the_same(ros):
    config = (stand_ins.PKG / "config" / "tdgh.yaml").read_text()
    section = re.search(r"^battery_node:\n(.*?)(?=^[\w/]|\Z)", config, flags=re.M | re.S).group(1)
    in_yaml = float(re.search(r"^\s+llm_call_wh:\s*(\S+)", section, flags=re.M).group(1))
    node = ros.load("battery_node").BatteryNode()  # no parameters: the node's own defaults
    assert node.battery.p.llm_call_wh == in_yaml


def test_energy_from_another_source_is_ignored_and_logged(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, 0.5, source="motors"))
    assert node.battery.remaining_wh == CAPACITY_WH
    assert "motors" in str(node.get_logger().warning.call_args)
