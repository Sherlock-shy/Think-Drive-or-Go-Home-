"""Tests for llm_node: an LLM answer reaches the robot only after its latency, in the node's clock.

Gazebo runs slower than real time and the robot's clock is sim time, while an LLM's latency is
measured in wall-clock seconds. sim2d makes the robot wait (or drive) for the whole latency, so
llm_node holds each answer until that many seconds of its own clock have passed since the question.

No ROS install needed: the node is imported for real against the ROS stand-ins of
tests/test_semantic_ros.py, with the action-server parts added here.
"""
import sys
import time
from types import SimpleNamespace as NS

import pytest

from core.llm.base import LLMAnswer
from core.types import Frontier
import test_semantic_ros as stand_ins

ros = stand_ins.ros  # the fixture that imports tdgh_ros nodes against the ROS stand-ins
STEP_S = 0.2  # sim time that passes between two readings of the node's clock


class SimClock:
    """The node's clock (sim time): every reading moves it on by STEP_S."""

    def __init__(self, start_s=0.0):
        self.t = start_s

    def now(self):
        self.t += STEP_S
        return NS(nanoseconds=int(round(self.t * 1e9)), to_msg=lambda: None)


class LateClock(SimClock):
    """Sim time before /clock arrives reads 0; then it starts at start_s."""

    def __init__(self, zero_readings, start_s):
        super().__init__(start_s - STEP_S)
        self.zero_readings = zero_readings

    def now(self):
        if self.zero_readings:
            self.zero_readings -= 1
            return NS(nanoseconds=0, to_msg=lambda: None)
        return super().now()


class GoalHandle:
    """An accepted RankFrontiers goal; mission_node may ask to cancel it from cancel_at_s on."""

    def __init__(self, request, clock, cancel_at_s=None):
        self.request, self.clock, self.cancel_at_s = request, clock, cancel_at_s
        self.state = self.ended_at_s = None
        self.feedback = []

    @property
    def is_cancel_requested(self):
        return self.cancel_at_s is not None and self.clock.t >= self.cancel_at_s

    def publish_feedback(self, feedback):
        self.feedback.append(feedback.elapsed_s)

    def _end(self, state):
        self.state, self.ended_at_s = state, self.clock.t

    def succeed(self):
        self._end("succeeded")

    def canceled(self):
        self._end("canceled")

    def abort(self):
        self._end("aborted")


class Ranker:
    """Answers at once, or after `takes_s` of sim time (a live call at the real-time factor)."""

    def __init__(self, answer, clock, takes_s=0.0, then_clock_s=None):
        self.answer, self.clock, self.takes_s, self.then_clock_s = answer, clock, takes_s, then_clock_s

    def rank(self, frontiers, target_object, map_key):
        self.clock.t += self.takes_s
        if self.then_clock_s is not None:  # e.g. the Gazebo world was reset meanwhile
            self.clock.t = self.then_clock_s
        return self.answer


class Executor:
    """MultiThreadedExecutor stand-in that keeps its arguments."""
    made = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        Executor.made.append(self)

    def add_node(self, node):
        pass

    def spin(self):
        pass


@pytest.fixture
def llm(ros, monkeypatch):
    """ros, plus the rclpy action-server parts and the RankFrontiers action llm_node imports."""
    rank_frontiers = NS(Goal=stand_ins.anything, Feedback=stand_ins.msg("Feedback", elapsed_s=0.0),
                        Result=stand_ins.msg("Result", success=False, message="", ranking=[], latency_s=0.0,
                                             energy_wh=0.0))
    fakes = {
        "rclpy.action": stand_ins.module("rclpy.action", ActionClient=stand_ins.anything,
                                         ActionServer=stand_ins.anything, CancelResponse=NS(ACCEPT=2),
                                         GoalResponse=NS(ACCEPT=1)),
        "rclpy.callback_groups": stand_ins.module("rclpy.callback_groups",
                                                  ReentrantCallbackGroup=stand_ins.anything),
        "rclpy.executors": stand_ins.module("rclpy.executors", MultiThreadedExecutor=Executor),
        "tdgh_interfaces.action": stand_ins.module("tdgh_interfaces.action", RankFrontiers=rank_frontiers),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    return ros


def frontier_msgs(ros, n):
    return [ros.msg.Frontier(row=i, col=i, size=10 + i, nearby_objects=["sofa"]) for i in range(n)]


def ask(llm, answer, *, n_frontiers=3, takes_s=0.0, cancel_at_s=None, start_s=0.0, then_clock_s=None,
        clock=None):
    """Runs one RankFrontiers goal through llm_node; returns the node, the goal handle, the result and
    the sim time of the question (the node's first clock reading)."""
    node = llm.load("llm_node").LLMNode()
    clock = SimClock(start_s) if clock is None else clock
    node.get_clock = lambda: clock
    node.ranker = Ranker(answer, clock, takes_s, then_clock_s)
    request = NS(frontiers=frontier_msgs(llm, n_frontiers), target_object="mug", map_key="k")
    handle = GoalHandle(request, clock, cancel_at_s)
    result = node.execute(handle)
    return node, handle, result, start_s + STEP_S


def energy_events(llm, node):
    return node.publishers[llm.load("common").ENERGY_EVENTS].sent


def test_an_answer_reaches_the_robot_after_its_latency_in_sim_time(llm):
    # a recorded answer comes back at once, and a live one after a fraction of its latency in sim time
    node, handle, result, asked_s = ask(llm, LLMAnswer([2, 0, 1], 0.8, 0.0034))
    assert handle.state == "succeeded" and result.success and list(result.ranking) == [2, 0, 1]
    assert 0.8 <= handle.ended_at_s - asked_s <= 0.8 + 2 * STEP_S
    [event] = energy_events(llm, node)
    assert (event.energy_wh, event.duration_s) == pytest.approx((0.0034, 0.8))


def test_an_answer_that_took_its_latency_in_sim_time_already_is_not_held_longer(llm):
    _, handle, _, asked_s = ask(llm, LLMAnswer([1, 0, 2], 0.8, 0.0034), takes_s=0.8)  # real time
    assert handle.state == "succeeded"
    assert handle.ended_at_s - asked_s <= 0.8 + 3 * STEP_S


def test_an_ask_that_sent_no_query_is_answered_at_once(llm):
    node, handle, result, asked_s = ask(llm, LLMAnswer([0], 0.0, 0.0), n_frontiers=1)
    assert handle.state == "succeeded" and list(result.ranking) == [0]
    assert handle.ended_at_s - asked_s < 3 * STEP_S  # its question, energy stamp and one clock check
    [event] = energy_events(llm, node)
    assert (event.energy_wh, event.duration_s) == (0.0, 0.0)  # battery_node charges nothing for it


def test_feedback_keeps_coming_while_an_answer_is_held(llm):
    _, handle, _, _ = ask(llm, LLMAnswer([2, 0, 1], 1.0, 0.004))
    assert len(handle.feedback) >= 3


def test_a_cancel_while_the_answer_is_held_cancels_the_goal_and_the_query_is_still_paid_for(llm):
    node, handle, result, _ = ask(llm, LLMAnswer([2, 0, 1], 0.8, 0.0034), cancel_at_s=0.5)
    assert handle.state == "canceled" and not result.success
    [event] = energy_events(llm, node)  # the computer answered, so the battery pays for it
    assert event.energy_wh == pytest.approx(0.0034)


def test_the_hold_ends_when_the_sim_clock_goes_back(llm):
    # a Gazebo world reset sends sim time back to 0: waiting for the old due time would never end
    _, handle, _, _ = ask(llm, LLMAnswer([2, 0, 1], 0.8, 0.0034), start_s=100.0, then_clock_s=0.0)
    assert handle.state == "succeeded" and handle.ended_at_s < 1.0


def test_the_stub_answers_one_frontier_as_no_query_like_the_other_backends(llm):
    stub = llm.load("llm_node").StubRanker(latency_s=2.0, energy_wh=0.0)
    started = time.perf_counter()
    assert stub.rank([Frontier((0, 0), 5)], "mug", "k") == LLMAnswer([0], 0.0, 0.0)
    assert stub.rank([], "mug", "k") == LLMAnswer([], 0.0, 0.0)
    assert time.perf_counter() - started < 0.5


def test_the_stub_ranks_by_size_and_leaves_the_wait_to_the_node(llm):
    stub = llm.load("llm_node").StubRanker(latency_s=2.0, energy_wh=0.0)
    started = time.perf_counter()
    answer = stub.rank([Frontier((0, 0), 5), Frontier((1, 1), 9)], "mug", "k")
    assert answer == LLMAnswer([1, 0], 2.0, 0.0)
    assert time.perf_counter() - started < 0.5  # the node holds it for 2 s of sim time instead


def test_an_answer_asked_before_the_sim_clock_started_is_held_from_when_it_starts(llm):
    # sim time reads 0 until the first /clock message; the question then counts from the first real time
    clock = LateClock(zero_readings=2, start_s=100.0)
    _, handle, _, _ = ask(llm, LLMAnswer([2, 0, 1], 0.8, 0.0034), clock=clock)
    assert handle.state == "succeeded"
    assert 100.0 + 0.8 <= handle.ended_at_s <= 100.0 + 0.8 + 2 * STEP_S


@pytest.mark.parametrize("latency_s", [float("nan"), float("inf"), -1.0])
def test_an_answer_with_an_impossible_latency_is_not_held(llm, latency_s):
    _, handle, result, asked_s = ask(llm, LLMAnswer([2, 0, 1], latency_s, 0.0034))
    assert handle.state == "succeeded" and result.success
    assert handle.ended_at_s - asked_s < 3 * STEP_S


def test_the_stub_needs_a_latency_above_zero(llm):
    # an answer of 0 s and 0 Wh means "no query was sent", so a stub answering that way would vanish
    # from the battery and the episode log
    llm.params.update(stub_latency_s=0.0)
    with pytest.raises(ValueError, match="stub_latency_s"):
        llm.load("llm_node").LLMNode()


def test_the_node_spins_with_threads_to_spare_for_the_clock_while_an_answer_is_held(llm):
    # the hold runs in the action's execute callback; /clock and cancel requests need other threads
    Executor.made.clear()
    llm.load("llm_node").main()
    [executor] = Executor.made
    assert executor.kwargs.get("num_threads", 0) >= 2
