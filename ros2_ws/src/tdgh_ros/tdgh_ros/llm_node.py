"""llm_node: frontier ranking by an LLM, as a ROS action.

Owner: Abdulrahman (core/llm/).

Action server /tdgh/rank_frontiers (tdgh_interfaces/action/RankFrontiers).
backend parameter:
  stub      - rank by frontier size, with latency `stub_latency_s` (default; no LLM needed)
  live      - core.llm.live.LiveRanker against Ollama (OLLAMA_HOST env or `ollama_host`)
  recorded  - core.llm.recorded.RecordedRanker from `cache_path` (launch argument llm_cache_path)
With fewer than two frontiers there is nothing to rank: every backend answers at
once with 0 s and 0 Wh, meaning no query was sent (as sim2d and core/llm do).
After every answer it publishes an EnergyEvent so battery_node drains the LLM cost.

An answer reaches mission_node latency_s after the question in this node's clock,
which is sim time in Gazebo (use_sim_time). The latency is measured in wall-clock
seconds (live) or was measured when recorded, and Gazebo runs slower than real
time, so a live answer is back after a fraction of its latency in sim time and a
recorded one at once. Holding each answer until its latency has passed makes the
robot wait, or drive meanwhile (ASK_DRIVE), for as long as in sim2d. A live call
that already took longer than its latency in sim time is not held further. A
question asked before the first /clock message (sim time still 0) counts from the
first clock reading after it.

The ranker call runs in a worker thread, so a cancel returns at once; a slow live
call finishes in the background and is dropped. A cancel while an answer is held
still leaves the answer's energy charged, since the computer has done the work.
The hold runs in the action's execute callback, so the node spins with several
threads: the /clock subscription and cancel requests need one of their own. Each
question in progress holds a thread until its answer is out, so the node takes at
most EXECUTOR_THREADS - 1 questions at a time and refuses more; with every thread
held, the clock would stop and no answer would be released. mission_node normally
has one question out, and treats a refused one like an unusable answer.
"""
import math
import os
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node

from core.llm.base import LLMAnswer
from core.types import Frontier
from tdgh_interfaces.action import RankFrontiers
from tdgh_interfaces.msg import EnergyEvent
from tdgh_ros import common, fallbacks


HOLD_POLL_S = 0.05  # wall-clock seconds between checks of the node's clock while an answer is held
EXECUTOR_THREADS = 4  # at least 2: one holds an answer while another receives /clock
MAX_QUESTIONS = EXECUTOR_THREADS - 1  # questions in progress at once; one thread stays free for /clock


class StubRanker:
    """Ranks by frontier size. The node holds its answers for latency_s, like any other."""

    def __init__(self, latency_s: float, energy_wh: float):
        self.latency_s, self.energy_wh = latency_s, energy_wh

    def rank(self, frontiers, target_object, map_key):
        if len(frontiers) < 2:  # nothing to rank, so no query (core/llm/live.py)
            return LLMAnswer(list(range(len(frontiers))), 0.0, 0.0)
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
        if not latency > 0:  # 0 s and 0 Wh would read as "no query was sent" (battery_node, episode logger)
            raise ValueError(f"stub_latency_s must be above 0 s, got {latency!r}")
        self.stub = StubRanker(latency, energy)
        if backend == "live":
            from core.llm.live import LiveRanker
            self.ranker = LiveRanker(model, host)
        elif backend == "recorded":
            if not cache:
                raise ValueError("llm_backend:=recorded needs the answer cache: add "
                                 "llm_cache_path:=<repo>/data/llm_cache/llama3.2-3b.jsonl")
            from core.llm.recorded import RecordedRanker
            self.ranker = RecordedRanker(cache)
        elif backend == "stub":
            self.ranker = self.stub
        else:  # a typing mistake such as llm_backend:=Live would otherwise run the stub under that name
            raise ValueError(f"unknown llm_backend {backend!r}: use stub, live or recorded")
        self.get_logger().info(f"LLM backend: {backend}")

        self.energy_pub = self.create_publisher(EnergyEvent, common.ENERGY_EVENTS, 10)
        self.questions = 0  # accepted and not answered yet
        self.questions_lock = threading.Lock()
        self.server = ActionServer(
            self, RankFrontiers, common.RANK_FRONTIERS, self.execute,
            goal_callback=self.on_goal,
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

    def on_goal(self, _request):
        """Takes a question only while a thread is left for /clock (module docstring)."""
        with self.questions_lock:
            if self.questions >= MAX_QUESTIONS:
                self.get_logger().warning(f"{self.questions} questions in progress already, refusing another")
                return GoalResponse.REJECT
            self.questions += 1
            return GoalResponse.ACCEPT

    def execute(self, goal_handle):
        try:
            return self.answer(goal_handle)
        finally:  # however the question ends, its thread is free again
            with self.questions_lock:
                self.questions -= 1

    def answer(self, goal_handle):
        g = goal_handle.request
        frontiers = [Frontier((f.row, f.col), f.size, list(f.nearby_objects)) for f in g.frontiers]
        box = {}
        worker = threading.Thread(
            target=lambda: box.setdefault("ans", self._rank(frontiers, g.target_object, g.map_key)),
            daemon=True)
        t0 = time.monotonic()
        asked_ns = self.get_clock().now().nanoseconds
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
        self.energy_pub.publish(ev)  # before the hold: a cancel while held still pays for the query

        hold_ns = int(round(float(ans.latency_s) * 1e9)) if math.isfinite(ans.latency_s) and ans.latency_s > 0 else 0
        while True:  # hold the answer until its latency has passed in this node's clock (sim time)
            now_ns = self.get_clock().now().nanoseconds
            if asked_ns == 0:  # asked before the first /clock message: count from the first clock reading
                asked_ns = now_ns
            if not asked_ns <= now_ns < asked_ns + hold_ns:  # due, or the clock went back (a Gazebo reset)
                break
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return RankFrontiers.Result(success=False, message="canceled")
            fb.elapsed_s = time.monotonic() - t0
            goal_handle.publish_feedback(fb)
            time.sleep(HOLD_POLL_S)
        goal_handle.succeed()
        return res


def main():
    rclpy.init()
    node = LLMNode()
    executor = MultiThreadedExecutor(num_threads=EXECUTOR_THREADS)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C, or ros2 launch stopping the node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
