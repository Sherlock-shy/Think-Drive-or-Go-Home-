"""episode_logger_node: one CSV row per Gazebo episode, for the results table.

Owner: Abdulrahman.

Listens to what the team's nodes already publish, and appends one row to
csv_path when mission_node publishes the episode's outcome:

  /tdgh/decision         each decision: the policy, the executed action and
                         whether the safety shield intervened
  /tdgh/energy_events    each LLM answer: its latency and the energy llm_node
                         measured (0 with the stub backend); 0 Wh in 0 s means
                         the ask sent no query (fewer than two frontiers)
  /tdgh/battery          the battery left
  /tdgh/object_found     when the target was first seen
  /tdgh/episode_outcome  the outcome: ends the episode and writes its row

The episode starts at its first decision, so its time and energy leave out
Gazebo, SLAM and Nav2 starting up. Times are sim time, as mission_node's.
The LLM latencies are the answers' measured latencies (wall-clock seconds of
the computer running the model); llm_node holds each answer that long in sim
time, so the robot waits as in sim2d. ask_wait and ask_drive count the asks the
robot carried out; an ask with fewer than two frontiers sends no query
(asks_without_query), so llm_queries and the LLM answers leave it out, as sim2d
does. energy_used_wh is the battery_node's own account (each LLM answer costs the
energy it reports, or llm_call_wh when it reports 0, as the stub's answers
do). A shield intervention ends the episode as
"shield" (core/reward.py), so success counts only the missions the policy
completed itself, never one the shield rescued.

run_label, llm_backend and target_object label the row (tdgh_nodes.launch.py
gives the launch arguments). Rows are appended, with a header when the file is
new, so several launches make one table. csv_path (default gazebo_episodes.csv,
in the folder the node runs from) stays out of tdgh.yaml, so -p csv_path:=...
works with ros2 run.
"""
import csv
import os
from datetime import datetime

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

from core.reward import Outcome
from core.types import Action
from tdgh_interfaces.msg import BatteryStatus, Decision, EnergyEvent
from tdgh_ros import common

COLUMNS = ("episode", "finished_at", "run_label", "policy", "llm_backend", "target_object", "outcome", "success",
           "decisions", "llm_queries", "ask_wait", "ask_drive", "asks_without_query", "return_dock",
           "shield_interventions",
           "duration_s", "time_to_target_s", "energy_used_wh", "battery_left_wh", "battery_capacity_wh",
           "llm_answers", "llm_energy_wh", "mean_llm_latency_s", "max_llm_latency_s")
ACTIONS = {int(action) for action in Action}  # mission_node sends 255 when the shield stops the robot


class EpisodeLoggerNode(Node):
    def __init__(self):
        super().__init__("episode_logger_node")
        dp = self.declare_parameter
        self.csv_path = os.path.abspath(os.path.expanduser(dp("csv_path", "gazebo_episodes.csv").value))
        self.labels = {"run_label": dp("run_label", "").value, "llm_backend": dp("llm_backend", "stub").value,
                       "target_object": dp("target_object", "mug").value}
        self.episode = 0
        self.battery = None  # the latest BatteryStatus
        self.start_episode()

        self.create_subscription(Decision, common.DECISION, self.on_decision, 10)
        self.create_subscription(EnergyEvent, common.ENERGY_EVENTS, self.on_energy, 10)
        self.create_subscription(BatteryStatus, common.BATTERY, self.on_battery, 10)
        self.create_subscription(Bool, common.OBJECT_FOUND, self.on_object_found, 10)
        self.create_subscription(String, common.EPISODE_OUTCOME, self.on_outcome, 10)
        self.get_logger().info(f"logging every episode to {self.csv_path}")

    def start_episode(self):
        self.started_s = self.found_s = self.start_wh = None
        self.policy = ""
        self.decisions = self.interventions = 0
        self.executed = {action: 0 for action in Action}
        self.latencies, self.llm_wh = [], 0.0
        self.asks_without_query = 0

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_decision(self, msg: Decision):
        if self.started_s is None:
            self.started_s = self.now_s()
            self.start_wh = None if self.battery is None else float(self.battery.remaining_wh)
        self.decisions += 1
        self.policy = msg.policy
        self.interventions += bool(msg.shield_intervened)
        if msg.action in ACTIONS:
            self.executed[Action(msg.action)] += 1

    def on_energy(self, msg: EnergyEvent):
        if msg.source != EnergyEvent.SOURCE_LLM:
            return
        if msg.energy_wh == 0.0 and msg.duration_s == 0.0:  # fewer than two frontiers: no query was sent
            self.asks_without_query += 1
            return
        self.latencies.append(float(msg.duration_s))
        self.llm_wh += float(msg.energy_wh)

    def on_battery(self, msg: BatteryStatus):
        self.battery = msg
        if self.started_s is not None and self.start_wh is None:  # the first reading of the episode
            self.start_wh = float(msg.remaining_wh)

    def on_object_found(self, msg: Bool):
        if msg.data and self.found_s is None:
            self.found_s = self.now_s()

    def on_outcome(self, msg: String):
        self.episode += 1
        row = self.row(msg.data, self.now_s())
        self.write(row)
        self.get_logger().info(
            f"episode {row['episode']}: {row['outcome']} after {row['decisions']} decisions, "
            f"{row['llm_queries']} LLM queries, {row['shield_interventions']} shield interventions "
            f"(row added to {self.csv_path})")
        self.start_episode()

    def row(self, outcome: str, ended_s: float) -> dict:
        b, started = self.battery, self.started_s
        left = None if b is None else float(b.remaining_wh)
        found = None if self.found_s is None or started is None else max(0.0, self.found_s - started)
        asks = self.executed[Action.ASK_WAIT] + self.executed[Action.ASK_DRIVE]
        values = {
            "episode": self.episode, "finished_at": datetime.now().isoformat(timespec="seconds"), **self.labels,
            "policy": self.policy, "outcome": outcome, "success": outcome == Outcome.SUCCESS.value,
            "decisions": self.decisions,
            "llm_queries": max(0, asks - self.asks_without_query),
            "ask_wait": self.executed[Action.ASK_WAIT], "ask_drive": self.executed[Action.ASK_DRIVE],
            "asks_without_query": self.asks_without_query,
            "return_dock": self.executed[Action.RETURN_DOCK], "shield_interventions": self.interventions,
            "duration_s": None if started is None else ended_s - started, "time_to_target_s": found,
            "energy_used_wh": None if self.start_wh is None or left is None else self.start_wh - left,
            "battery_left_wh": left, "battery_capacity_wh": None if b is None else float(b.capacity_wh),
            "llm_answers": len(self.latencies), "llm_energy_wh": self.llm_wh,
            "mean_llm_latency_s": sum(self.latencies) / len(self.latencies) if self.latencies else None,
            "max_llm_latency_s": max(self.latencies) if self.latencies else None,
        }
        # 4 decimals: the battery's float32 readings carry noise beyond that
        return {k: "" if v is None else round(v, 4) if isinstance(v, float) else v for k, v in values.items()}

    def write(self, row: dict):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow(row)


def main():
    rclpy.init()
    node = EpisodeLoggerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C, or ros2 launch stopping the node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
