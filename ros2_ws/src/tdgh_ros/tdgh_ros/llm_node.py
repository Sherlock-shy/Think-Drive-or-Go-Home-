"""llm_node: frontier ranking by an LLM, as a ROS action.

Owner: Abdulrahman (core/llm/).

Action server /tdgh/rank_frontiers (tdgh_interfaces/action/RankFrontiers).
backend parameter:
  stub      - rank by frontier size after `stub_latency_s` (default; no LLM needed)
  live      - core.llm.live.LiveRanker against Ollama (OLLAMA_HOST env or `ollama_host`)
  recorded  - core.llm.recorded.RecordedRanker from `cache_path`
After every answer it publishes an EnergyEvent so battery_node drains the LLM cost.

The ranker call runs in a worker thread, so a cancel (e.g. ASK_DRIVE gave up)
returns at once; a slow live call finishes in the background and is dropped.
"""
import os
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from core.llm.base import LLMAnswer
from core.types import Frontier
from tdgh_interfaces.action import RankFrontiers
from tdgh_interfaces.msg import EnergyEvent
from tdgh_ros import common, fallbacks


class StubRanker:
    def __init__(self, latency_s: float, energy_wh: float):
        self.latency_s, self.energy_wh = latency_s, energy_wh

    def rank(self, frontiers, target_object, map_key):
        time.sleep(self.latency_s)
        return LLMAnswer(fallbacks.rank_by_size(frontiers), self.latency_s, self.energy_wh)


class LLMNode(Node):
    def __init__(self):
        super().__init__("llm_node")
        backend = self.declare_parameter("backend", "stub").value
        model = self.declare_parameter("model", "llama3.2:3b").value
        host = self.declare_parameter("ollama_host", os.environ.get("OLLAMA_HOST", "http://localhost:11434")).value
        cache = self.declare_parameter("cache_path", "").value
        latency = self.declare_parameter("stub_latency_s", 2.0).value
        energy = self.declare_parameter("stub_energy_wh", 0.0).value
        self.stub = StubRanker(latency, energy)
        if backend == "live":
            from core.llm.live import LiveRanker
            self.ranker = LiveRanker(model, host)
        elif backend == "recorded":
            from core.llm.recorded import RecordedRanker
            self.ranker = RecordedRanker(cache)
        else:
            self.ranker = self.stub
        self.get_logger().info(f"LLM backend: {backend}")

        self.energy_pub = self.create_publisher(EnergyEvent, common.ENERGY_EVENTS, 10)
        self.server = ActionServer(
            self, RankFrontiers, common.RANK_FRONTIERS, self.execute,
            goal_callback=lambda _: GoalResponse.ACCEPT,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())

    def _rank(self, frontiers, target, key):
        try:
            return self.ranker.rank(frontiers, target, key)
        except NotImplementedError:
            if self.ranker is not self.stub:
                self.get_logger().warning("ranker not implemented yet, using stub")
                self.ranker = self.stub
            return self.stub.rank(frontiers, target, key)

    def execute(self, goal_handle):
        g = goal_handle.request
        frontiers = [Frontier((f.row, f.col), f.size, list(f.nearby_objects)) for f in g.frontiers]
        box = {}
        worker = threading.Thread(
            target=lambda: box.setdefault("ans", self._rank(frontiers, g.target_object, g.map_key)),
            daemon=True)
        t0 = time.monotonic()
        worker.start()
        fb = RankFrontiers.Feedback()
        while worker.is_alive():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return RankFrontiers.Result(success=False, message="canceled")
            fb.elapsed_s = time.monotonic() - t0
            goal_handle.publish_feedback(fb)
            worker.join(timeout=0.2)

        ans = box.get("ans")
        res = RankFrontiers.Result()
        if ans is None:
            goal_handle.abort()
            res.message = "ranker failed (see log)"
            return res
        res.success = True
        res.ranking = [int(i) for i in ans.ranking]
        res.latency_s = float(ans.latency_s)
        res.energy_wh = float(ans.energy_wh)
        ev = EnergyEvent(source=EnergyEvent.SOURCE_LLM, energy_wh=res.energy_wh, duration_s=res.latency_s)
        ev.header.stamp = self.get_clock().now().to_msg()
        self.energy_pub.publish(ev)
        goal_handle.succeed()
        return res


def main():
    rclpy.init()
    node = LLMNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    rclpy.shutdown()
