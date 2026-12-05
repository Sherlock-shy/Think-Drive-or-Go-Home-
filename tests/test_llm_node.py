"""Tests for llm_node: an LLM answer reaches the robot only after its latency, in the node's clock.

Gazebo runs slower than real time and the robot's clock is sim time, while an LLM's latency is
measured in wall-clock seconds. sim2d makes the robot wait (or drive) for the whole latency, so
llm_node holds each answer until that many seconds of its own clock have passed since the question.

No ROS install needed: the node is imported for real against the ROS stand-ins of
tests/test_semantic_ros.py, with the action-server parts added here.
"""
import re
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest

from core.llm.base import LLMAnswer
from core.llm.prompt import build_prompt
from core.types import Frontier
import test_llm_live as live_tests
import test_semantic_ros as stand_ins
from test_llm_recorded import record_line

ros = stand_ins.ros  # the fixture that imports tdgh_ros nodes against the ROS stand-ins
local_server = live_tests.local_server  # an Ollama stand-in on 127.0.0.1: answers {"ranking": [1, 0, 2]}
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


class BusyRanker:
    """A call still under way: answers once released, or after 2 s of wall-clock time."""

    def __init__(self, answer):
        self.answer, self.release, self.done = answer, threading.Event(), threading.Event()
        self.released = None

    def rank(self, frontiers, target_object, map_key):
        self.released = self.release.wait(timeout=2.0)
        self.done.set()
        return self.answer


class FailingRanker:
    def rank(self, frontiers, target_object, map_key):
        raise RuntimeError("the model runner crashed")


class Executor:
    """MultiThreadedExecutor stand-in that keeps its arguments; spin() raises `stop` when set."""
    made = []
    stop = None

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        Executor.made.append(self)

    def add_node(self, node):
        pass

    def spin(self):
        if Executor.stop is not None:
            raise Executor.stop


@pytest.fixture
def llm(ros, monkeypatch):
    """ros, plus the rclpy action-server parts and the RankFrontiers action llm_node imports."""
    rank_frontiers = NS(Goal=stand_ins.anything, Feedback=stand_ins.msg("Feedback", elapsed_s=0.0),
                        Result=stand_ins.msg("Result", success=False, message="", ranking=[], latency_s=0.0,
                                             energy_wh=0.0))
    fakes = {
        "rclpy.action": stand_ins.module("rclpy.action", ActionClient=stand_ins.anything,
                                         ActionServer=stand_ins.anything, CancelResponse=NS(REJECT=1, ACCEPT=2),
                                         GoalResponse=NS(REJECT=1, ACCEPT=2)),
        "rclpy.callback_groups": stand_ins.module("rclpy.callback_groups",
                                                  ReentrantCallbackGroup=stand_ins.anything),
        "rclpy.executors": stand_ins.module("rclpy.executors", MultiThreadedExecutor=Executor,
                                            ExternalShutdownException=stand_ins.ExternalShutdownException),
        "tdgh_interfaces.action": stand_ins.module("tdgh_interfaces.action", RankFrontiers=rank_frontiers),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    return ros


def frontier_msgs(ros, n):
    return [ros.msg.Frontier(row=i, col=i, size=10 + i, nearby_objects=["sofa"]) for i in range(n)]


def llm_node(llm, clock):
    """An llm_node with the backend its parameters name, on the given clock."""
    node = llm.load("llm_node").LLMNode()
    node.get_clock = lambda: clock
    return node


def goal(llm, clock, n_frontiers=3, cancel_at_s=None):
    request = NS(frontiers=frontier_msgs(llm, n_frontiers), target_object="mug", map_key="k")
    return GoalHandle(request, clock, cancel_at_s)


def ask(llm, answer, *, n_frontiers=3, takes_s=0.0, cancel_at_s=None, start_s=0.0, then_clock_s=None,
        clock=None):
    """Runs one RankFrontiers goal through llm_node; returns the node, the goal handle, the result and
    the sim time of the question (the node's first clock reading)."""
    clock = SimClock(start_s) if clock is None else clock
    node = llm_node(llm, clock)
    node.ranker = Ranker(answer, clock, takes_s, then_clock_s)
    handle = goal(llm, clock, n_frontiers, cancel_at_s)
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


@pytest.mark.parametrize("host_from", ["ollama_host", "OLLAMA_HOST"])
def test_the_live_backend_asks_the_ollama_it_is_given(llm, local_server, monkeypatch, host_from):
    host = local_server()
    if host_from == "ollama_host":  # the parameter beats the environment
        monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens there
        llm.params.update(ollama_host=host)
    else:
        monkeypatch.setenv("OLLAMA_HOST", host)
    llm.params.update(backend="live", model="qwen2.5:3b")
    clock = SimClock()
    node = llm_node(llm, clock)
    handle = goal(llm, clock)
    result = node.execute(handle)
    assert handle.state == "succeeded" and list(result.ranking) == [1, 0, 2]  # the stub's: [2, 1, 0]
    assert node.ranker.model == "qwen2.5:3b" and node.ranker.last.outcome == "ok"
    [event] = energy_events(llm, node)
    assert event.energy_wh > 0.0 and event.duration_s == result.latency_s > 0.0


def test_the_recorded_backend_replays_the_answer_recorded_for_the_question(llm, tmp_path):
    shown = [Frontier((f.row, f.col), f.size, list(f.nearby_objects)) for f in frontier_msgs(llm, 3)]
    cache = tmp_path / "answers.jsonl"
    recorded = record_line(build_prompt(shown, "mug"), [0, 2, 1], latency_s=0.8, energy_wh=0.0034)
    cache.write_text(recorded + "\n")
    llm.params.update(backend="recorded", cache_path=str(cache))
    clock = SimClock()
    node = llm_node(llm, clock)
    handle = goal(llm, clock)
    result = node.execute(handle)
    assert handle.state == "succeeded" and list(result.ranking) == [0, 2, 1]  # the stub's: [2, 1, 0]
    assert (result.latency_s, result.energy_wh) == (0.8, 0.0034) and node.ranker.stats["hits"] == 1


def test_the_recorded_backend_does_not_start_without_its_cache(llm):
    llm.params.update(backend="recorded")  # cache_path left empty: no answers to replay
    with pytest.raises(ValueError, match="llm_cache_path:="):  # and it says which launch argument gives it
        llm.load("llm_node").LLMNode()


@pytest.mark.parametrize("backend", ["Live", "lve", "ollama", ""])
def test_an_unknown_backend_does_not_start(llm, backend):
    # it used to run the stub, while the log and the episode CSV carried the name that was typed
    llm.params.update(backend=backend)
    with pytest.raises(ValueError, match="unknown llm_backend"):
        llm.load("llm_node").LLMNode()


def test_the_stub_backend_is_the_default(llm):
    node = llm.load("llm_node").LLMNode()
    assert node.ranker is node.stub


def test_the_recorded_backend_gets_its_cache_from_the_launch_command():
    # llm_backend:=recorded had no way to give llm_node its cache: tdgh.yaml's empty cache_path beat a
    # value given at launch (see test_launch_arguments_are_not_shadowed_by_tdgh_yaml), so llm_node
    # stopped at start-up and mission_node followed the planner on every ask
    launch = stand_ins.read("launch", "tdgh_nodes.launch.py")
    assert re.search(r'DeclareLaunchArgument\("llm_cache_path"', launch)
    call = re.search(r'node\("llm_node", \{(.*?)\}\)', launch, flags=re.S)
    # as a string, like checkpoint:=, so the empty default is a valid value
    assert '"cache_path": ParameterValue(lc("llm_cache_path"), value_type=str)' in call.group(1)


def test_feedback_keeps_coming_while_the_ranker_is_still_working(llm):
    clock = SimClock()
    node = llm_node(llm, clock)
    node.ranker = BusyRanker(LLMAnswer([2, 0, 1], 0.4, 0.002))
    handle = goal(llm, clock)
    record = handle.publish_feedback

    def publish_feedback(feedback):  # the model answers once mission_node has had two feedback messages
        record(feedback)
        if len(handle.feedback) == 2:
            node.ranker.release.set()

    handle.publish_feedback = publish_feedback
    result = node.execute(handle)
    assert node.ranker.released and handle.feedback[1] > handle.feedback[0]
    assert handle.state == "succeeded" and list(result.ranking) == [2, 0, 1]


def test_a_cancel_while_the_ranker_is_still_working_ends_the_goal_at_once_and_charges_nothing(llm):
    clock = SimClock()
    node = llm_node(llm, clock)
    node.ranker = BusyRanker(LLMAnswer([2, 0, 1], 0.8, 0.0034))
    handle = goal(llm, clock, cancel_at_s=0.0)  # mission_node cancels while the model still thinks
    result = node.execute(handle)
    working = not node.ranker.done.is_set()
    node.ranker.release.set()
    assert node.ranker.done.wait(timeout=2.0)
    assert working and handle.state == "canceled" and not result.success and result.message == "canceled"
    assert energy_events(llm, node) == []  # the call that was still running is dropped


def test_a_ranker_that_fails_aborts_the_goal_and_charges_nothing(llm, monkeypatch):
    errors = []
    monkeypatch.setattr(threading, "excepthook", errors.append)  # the worker thread reports the error
    clock = SimClock()
    node = llm_node(llm, clock)
    node.ranker = FailingRanker()
    handle = goal(llm, clock)
    result = node.execute(handle)
    assert handle.state == "aborted" and not result.success and result.message == "ranker failed (see log)"
    assert energy_events(llm, node) == []
    [error] = errors
    assert isinstance(error.exc_value, RuntimeError)


def test_the_node_spins_with_threads_to_spare_for_the_clock_while_an_answer_is_held(llm):
    # the hold runs in the action's execute callback; /clock and cancel requests need other threads
    Executor.made.clear()
    llm.load("llm_node").main()
    [executor] = Executor.made
    assert executor.kwargs.get("num_threads", 0) >= 2


def test_the_node_stops_without_a_traceback_when_ros_shuts_down(llm, monkeypatch):
    # Ctrl-C in ros2 launch shuts the context down: spin() ends with ExternalShutdownException,
    # and rclpy.shutdown() would raise as well, so both printed a traceback
    shutdowns = []
    monkeypatch.setattr(sys.modules["rclpy"], "try_shutdown", lambda: shutdowns.append(1))
    monkeypatch.setattr(Executor, "stop", stand_ins.ExternalShutdownException())
    llm.load("llm_node").main()
    assert shutdowns == [1]


def test_the_action_server_lets_the_node_decide_whether_to_take_a_question(llm, monkeypatch):
    servers = []
    monkeypatch.setattr(sys.modules["rclpy.action"], "ActionServer", lambda *a, **kw: servers.append(kw))
    node = llm.load("llm_node").LLMNode()
    [server] = servers
    assert server["goal_callback"] == node.on_goal


def test_a_question_is_refused_while_every_spare_thread_holds_an_answer(llm):
    # every question in progress holds one of the executor's threads until its answer is out; with all of
    # them held, /clock had no thread left, the node's clock stopped and no answer was ever released
    # (four questions at once on ROS 2 Jazzy). mission_node normally has one question out, and treats a
    # refused one like an unusable answer.
    node_module = llm.load("llm_node")
    node = llm_node(llm, SimClock())
    spare = node_module.EXECUTOR_THREADS - 1
    assert spare >= 1
    assert [node.on_goal(None) for _ in range(spare)] == [node_module.GoalResponse.ACCEPT] * spare
    assert node.on_goal(None) == node_module.GoalResponse.REJECT


@pytest.mark.parametrize("answer, cancel_at_s, state", [
    (LLMAnswer([2, 0, 1], 0.8, 0.0034), None, "succeeded"),
    (LLMAnswer([2, 0, 1], 0.8, 0.0034), 0.5, "canceled"),
    (None, None, "aborted"),  # the ranker gave nothing back
], ids=["answered", "canceled", "aborted"])
def test_a_question_frees_its_thread_however_it_ends(llm, answer, cancel_at_s, state):
    node_module = llm.load("llm_node")
    clock = SimClock()
    node = llm_node(llm, clock)
    node.ranker = Ranker(answer, clock)
    handle = goal(llm, clock, cancel_at_s=cancel_at_s)
    for _ in range(node_module.EXECUTOR_THREADS - 1):
        assert node.on_goal(handle.request) == node_module.GoalResponse.ACCEPT
    node.execute(handle)
    assert handle.state == state
    assert node.on_goal(handle.request) == node_module.GoalResponse.ACCEPT  # its thread is free again
    assert node.on_goal(handle.request) == node_module.GoalResponse.REJECT
