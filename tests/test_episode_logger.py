"""Tests for episode_logger_node: one CSV row per Gazebo episode, for the results table.

No ROS install needed: the node is imported for real against the ROS stand-ins of
tests/test_semantic_ros.py, which build the tdgh_interfaces messages from the .msg files.
"""
import csv
import re
import sys
from pathlib import Path

import pytest

from core.reward import Outcome
from core.types import Action
import test_semantic_ros as stand_ins

ros = stand_ins.ros  # the fixture that imports tdgh_ros nodes against the ROS stand-ins
Bool, String = stand_ins.Bool, stand_ins.String
ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ros2_ws" / "src" / "tdgh_ros"
STOP = 255  # mission_node's executed action when the shield stops the robot


class Mission:
    """Feeds an episode_logger_node what the team's nodes publish, at chosen sim times."""

    def __init__(self, ros, path, **params):
        ros.params.update(csv_path=str(path), **params)
        self.common = ros.load("common")
        self.node = ros.load("episode_logger_node").EpisodeLoggerNode()
        self.msg, self.t = ros.msg, 0.0
        self.node.now_s = lambda: self.t
        self.callbacks = {topic: callback for topic, (_, callback) in self.node.subscriptions.items()}

    def at(self, t):
        self.t = t
        return self

    def send(self, topic, message):
        self.callbacks[topic](message)

    def battery(self, left, capacity=20.0):
        self.send(self.common.BATTERY, self.msg.BatteryStatus(capacity_wh=capacity, remaining_wh=left))

    def decision(self, executed, requested=None, shield=False, policy="dqn"):
        requested = executed if requested is None else requested
        self.send(self.common.DECISION, self.msg.Decision(requested_action=int(requested), action=int(executed),
                                                          shield_intervened=shield, policy=policy))

    def llm(self, latency_s, energy_wh, source=None):
        source = self.msg.EnergyEvent.SOURCE_LLM if source is None else source
        self.send(self.common.ENERGY_EVENTS, self.msg.EnergyEvent(source=source, energy_wh=energy_wh,
                                                                  duration_s=latency_s))

    def found(self, data=True):
        self.send(self.common.OBJECT_FOUND, Bool(data=data))

    def outcome(self, value):
        self.send(self.common.EPISODE_OUTCOME, String(data=value))


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_an_episode_is_one_row_with_its_outcome_time_energy_llm_use_and_shield(ros, tmp_path):
    path = tmp_path / "runs" / "episodes.csv"  # the folder is made when needed
    m = Mission(ros, path, run_label="dqn live 1", llm_backend="live", target_object="laptop")
    m.at(0.0).battery(20.0)  # Gazebo, SLAM and Nav2 starting up: not part of the episode
    m.at(5.0).battery(19.9)
    m.at(6.0).decision(Action.ASK_WAIT)
    m.at(7.0).llm(0.8, 0.003)
    m.at(8.0).decision(Action.FOLLOW_PLANNER)
    m.at(30.0).found()
    m.at(31.0).found()  # object_node says so on every map update
    m.at(31.0).decision(Action.ASK_DRIVE)
    m.at(32.0).llm(1.0, 0.004)
    m.at(33.0).decision(Action.RETURN_DOCK, requested=Action.FOLLOW_PLANNER, shield=True)
    m.at(60.0).battery(18.4)
    m.at(61.0).outcome(Outcome.SHIELD.value)
    [row] = rows(path)
    assert (row["run_label"], row["llm_backend"], row["target_object"], row["policy"]) == (
        "dqn live 1", "live", "laptop", "dqn")
    assert (row["episode"], row["outcome"], row["success"]) == ("1", "shield", "False")
    assert (row["decisions"], row["llm_queries"], row["ask_wait"], row["ask_drive"], row["return_dock"],
            row["shield_interventions"]) == ("4", "2", "1", "1", "1", "1")
    assert float(row["duration_s"]) == pytest.approx(55.0)  # from the first decision to the outcome
    assert float(row["time_to_target_s"]) == pytest.approx(24.0)
    assert float(row["energy_used_wh"]) == pytest.approx(1.5)  # 19.9 Wh at the first decision, 18.4 at the end
    assert (float(row["battery_left_wh"]), float(row["battery_capacity_wh"])) == pytest.approx((18.4, 20.0))
    assert row["llm_answers"] == "2" and float(row["llm_energy_wh"]) == pytest.approx(0.007)
    assert float(row["mean_llm_latency_s"]) == pytest.approx(0.9) and float(row["max_llm_latency_s"]) == 1.0
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", row["finished_at"])
    assert any(str(path) in str(call) for call in m.node.get_logger().info.call_args_list)


@pytest.mark.parametrize("outcome", [o.value for o in Outcome])
def test_only_a_success_counts_as_one(ros, tmp_path, outcome):
    # a shield intervention ends the episode as "shield" (core/reward.py), so a mission the shield
    # rescued is never a success here
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(Action.FOLLOW_PLANNER)
    m.at(2.0).outcome(outcome)
    assert rows(tmp_path / "e.csv")[0]["success"] == str(outcome == Outcome.SUCCESS.value)


def test_every_episode_starts_afresh_and_the_file_keeps_one_header(ros, tmp_path):
    path = tmp_path / "e.csv"
    m = Mission(ros, path, run_label="rule stub")
    m.at(0.0).battery(20.0)
    m.at(1.0).decision(Action.ASK_WAIT, policy="rule")
    m.at(2.0).llm(2.0, 0.0)
    m.at(3.0).found()
    m.at(9.0).outcome("success")
    m.at(10.0).battery(19.0)
    m.at(12.0).decision(Action.FOLLOW_PLANNER, policy="rule")
    m.at(20.0).battery(18.5)
    m.at(20.0).outcome("timeout")
    again = Mission(ros, path, run_label="rule stub")  # the next launch adds to the same table
    again.at(2.0).decision(Action.RETURN_DOCK, policy="rule")
    again.at(4.0).outcome("home_no_object")
    first, second, third = rows(path)
    assert path.read_text().count("episode,") == 1
    assert (first["episode"], second["episode"], third["episode"]) == ("1", "2", "1")
    assert (second["decisions"], second["llm_queries"], second["llm_answers"]) == ("1", "0", "0")
    assert float(second["duration_s"]) == pytest.approx(8.0)
    assert float(second["energy_used_wh"]) == pytest.approx(0.5)  # 19.0 Wh at its first decision
    assert second["time_to_target_s"] == "" and second["mean_llm_latency_s"] == ""
    assert third["return_dock"] == "1" and third["battery_left_wh"] == ""  # no battery reading yet


def test_an_episode_that_ends_before_its_first_decision_has_no_time_or_energy(ros, tmp_path):
    m = Mission(ros, tmp_path / "e.csv")
    m.at(0.0).battery(20.0)
    m.at(4.0).battery(0.0)
    m.at(4.0).outcome("battery_dead")
    [row] = rows(tmp_path / "e.csv")
    assert (row["decisions"], row["policy"], row["duration_s"], row["energy_used_wh"]) == ("0", "", "", "")
    assert float(row["battery_left_wh"]) == 0.0


def test_the_energy_at_the_start_is_the_first_reading_after_a_decision_that_came_first(ros, tmp_path):
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(Action.FOLLOW_PLANNER)
    m.at(1.5).battery(19.8)
    m.at(9.0).battery(19.0)
    m.at(9.0).outcome("timeout")
    assert float(rows(tmp_path / "e.csv")[0]["energy_used_wh"]) == pytest.approx(0.8)


def test_a_stop_by_the_shield_is_an_intervention_but_no_action(ros, tmp_path):
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(STOP, requested=Action.ASK_DRIVE, shield=True)
    m.at(1.0).outcome("shield")
    [row] = rows(tmp_path / "e.csv")
    assert (row["decisions"], row["shield_interventions"], row["llm_queries"], row["return_dock"]) == (
        "1", "1", "0", "0")


def test_an_ask_that_sent_no_query_is_neither_an_llm_query_nor_an_answer(ros, tmp_path):
    # with fewer than two frontiers an ask sends no query and llm_node reports 0 Wh in 0 s;
    # sim2d does not count it as an LLM call either (sim2d/env.py)
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(Action.ASK_WAIT)
    m.at(2.0).llm(0.8, 0.003)
    m.at(3.0).decision(Action.ASK_DRIVE)
    m.at(3.0).llm(0.0, 0.0)
    m.at(9.0).outcome("timeout")
    [row] = rows(tmp_path / "e.csv")
    assert (row["ask_wait"], row["ask_drive"], row["asks_without_query"], row["llm_queries"]) == (
        "1", "1", "1", "1")
    assert row["llm_answers"] == "1" and float(row["mean_llm_latency_s"]) == pytest.approx(0.8)
    assert float(row["max_llm_latency_s"]) == pytest.approx(0.8)


def test_an_episode_of_asks_that_sent_no_query_has_no_llm_latency(ros, tmp_path):
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(Action.ASK_WAIT)
    m.at(1.0).llm(0.0, 0.0)
    m.at(2.0).outcome("timeout")
    [row] = rows(tmp_path / "e.csv")
    assert (row["llm_queries"], row["asks_without_query"], row["llm_answers"]) == ("0", "1", "0")
    assert row["mean_llm_latency_s"] == "" and float(row["llm_energy_wh"]) == 0.0


def test_energy_events_from_other_sources_are_not_llm_answers(ros, tmp_path):
    m = Mission(ros, tmp_path / "e.csv")
    m.at(1.0).decision(Action.FOLLOW_PLANNER)
    m.at(2.0).llm(5.0, 1.0, source="drive")
    m.at(3.0).outcome("timeout")
    [row] = rows(tmp_path / "e.csv")
    assert row["llm_answers"] == "0" and float(row["llm_energy_wh"]) == 0.0


def test_the_logger_is_installed_and_launched_with_the_runs_labels():
    setup = (PKG / "setup.py").read_text()
    launch = (PKG / "launch" / "tdgh_nodes.launch.py").read_text()
    assert '"episode_logger_node"' in setup
    call = re.search(r'node\("episode_logger_node", \{(.*?)\}\)', launch, flags=re.S)
    assert call, "tdgh_nodes.launch.py does not start episode_logger_node"
    for param in ('"run_label": ParameterValue(lc("run_label"), value_type=str)',
                  '"llm_backend": lc("llm_backend")', '"target_object": lc("target_object")'):
        assert param in call.group(1)
    assert 'DeclareLaunchArgument("run_label", default_value=""' in launch
    # csv_path keeps its default in the node: set in tdgh.yaml, it would beat -p csv_path:=... too
    assert "csv_path" not in (PKG / "config" / "tdgh.yaml").read_text()


def test_the_logger_stops_without_a_traceback_when_ros_shuts_down(ros, monkeypatch):
    # Ctrl-C in ros2 launch shuts the context down: spin() ends with ExternalShutdownException,
    # and rclpy.shutdown() would raise as well, so both printed a traceback
    shutdowns = []

    def spin(node):
        raise stand_ins.ExternalShutdownException()

    monkeypatch.setattr(sys.modules["rclpy"], "spin", spin)
    monkeypatch.setattr(sys.modules["rclpy"], "try_shutdown", lambda: shutdowns.append(1))
    ros.load("episode_logger_node").main()
    assert shutdowns == [1]
