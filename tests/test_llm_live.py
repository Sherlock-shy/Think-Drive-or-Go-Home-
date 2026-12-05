"""Tests for core/llm/live.py (LiveRanker).

Most tests need no Ollama and no network: HTTP goes through a fake opener, or
through a real HTTP server on 127.0.0.1 to check the real urllib path. The
tests at the end talk to a real Ollama and are skipped when none is running.
"""
import http.client
import io
import json
import logging
import socket
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.live import (DEFAULT_INFERENCE_POWER_W, ERROR_KINDS, LOG, STAT_KEYS, LiveRanker,
                           num_predict_for, ranking_schema)
from core.llm.prompt import build_prompt
from core.types import Frontier

FRONTIERS = [Frontier((1, 1), 5, ["bed", "wardrobe"]), Frontier((2, 2), 6, ["sink", "fridge"]),
             Frontier((3, 3), 7, [])]


class FakeResponse:
    def __init__(self, payload):
        self.data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.closed = False

    def read(self, size=-1):
        return self.data if size is None or size < 0 else self.data[:size]

    def close(self):
        self.closed = True


class FakeOpener:
    """Stands in for urlopen: records each request, then returns or raises `result`."""

    def __init__(self, result, clock=None):
        self.result, self.clock = result, clock
        self.requests, self.responses = [], []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.clock is not None:
            self.clock.now += self.clock.step  # the call takes clock.step seconds
        if isinstance(self.result, BaseException):
            raise self.result
        response = FakeResponse(self.result)
        self.responses.append(response)
        return response


class FakeClock:
    def __init__(self, step):
        self.now, self.step = 100.0, step

    def __call__(self):
        return self.now


def reply(text, **extra):
    """A non-streaming /api/generate reply as Ollama sends it (durations in ns)."""
    return {"model": "m", "response": text, "done": True, "done_reason": "stop",
            "total_duration": 500_000_000, "load_duration": 1_000_000,
            "prompt_eval_count": 120, "prompt_eval_duration": 20_000_000,
            "eval_count": 12, "eval_duration": 400_000_000, **extra}


def make(result, seconds=2.0, **kwargs):
    clock = FakeClock(seconds)
    opener = FakeOpener(result, clock)
    return LiveRanker("llama3.2:3b", opener=opener, clock=clock, **kwargs), opener


def check_stats(r):
    s = r.stats
    assert set(s) == set(STAT_KEYS)
    assert s["queries"] == s["ok"] + s["bad_reply"] + s["error"]
    assert sum(s[f"error_{kind}"] for kind in ERROR_KINDS) == s["error"]


class WarningRecorder(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def live_warnings():
    """The warnings core.llm.live logs during a test, as a list of messages.

    The handler sits on the module's own logger, not on the root logger that
    pytest's caplog listens to. In the team's ROS 2 Docker image, ROS's launch
    pytest plugins make every new logger non-propagating, and pytest 7 only
    listens on the root logger, so caplog stays empty there.
    """
    recorder = WarningRecorder()
    old_level = LOG.level
    LOG.addHandler(recorder)
    LOG.setLevel(logging.WARNING)
    yield recorder.messages
    LOG.removeHandler(recorder)
    LOG.setLevel(old_level)


# ------------------------------------------------------------------ set-up

def test_keeps_the_stub_signature_and_defaults():
    r = LiveRanker("llama3.2:3b")
    assert isinstance(r, FrontierRanker)
    assert (r.model, r.host) == ("llama3.2:3b", "http://localhost:11434")
    assert r.temperature == 0.0 and r.seed == 0
    assert r.inference_power_w == DEFAULT_INFERENCE_POWER_W
    assert LiveRanker("m", "http://robot:11434/").host == "http://robot:11434"
    assert r.last is None and r.stats == dict.fromkeys(STAT_KEYS, 0)


@pytest.mark.parametrize("kwargs", [
    {"model": ""}, {"model": "  "}, {"model": None},
    {"host": "localhost:11434"}, {"host": "ftp://x"}, {"host": "http://"},
    {"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": float("inf")},
    {"inference_power_w": -1.0}, {"inference_power_w": float("nan")},
])
def test_rejects_bad_settings(kwargs):
    args = {"model": "m", **kwargs}
    with pytest.raises(ValueError):
        LiveRanker(**args)


def test_schema_and_token_cap():
    schema = ranking_schema(3)
    assert schema["required"] == ["ranking"]
    items = schema["properties"]["ranking"]
    assert items["items"] == {"type": "integer", "enum": [0, 1, 2]}
    assert items["minItems"] == items["maxItems"] == 3
    assert num_predict_for(3) < num_predict_for(16) == 96


# ------------------------------------------------------------------ success

def test_success_returns_the_model_ranking_with_latency_and_energy(live_warnings):
    r, opener = make(reply('{"ranking": [1, 0, 2]}'), seconds=2.0, inference_power_w=18.0)
    answer = r.rank(FRONTIERS, "mug", "map:abc")
    assert isinstance(answer, LLMAnswer)
    assert answer.ranking == [1, 0, 2]
    assert answer.latency_s == pytest.approx(2.0)
    assert answer.energy_wh == pytest.approx(18.0 * 2.0 / 3600.0)
    assert r.stats["queries"] == r.stats["ok"] == 1
    check_stats(r)
    assert opener.responses[0].closed
    rec = r.last
    assert rec.outcome == "ok" and rec.error == "" and rec.map_key == "map:abc"
    assert rec.raw_reply == '{"ranking": [1, 0, 2]}' and rec.parse.valid
    assert rec.server["eval_count"] == 12 and rec.server["done_reason"] == "stop"
    assert (rec.ranking, rec.latency_s, rec.energy_wh) == (
        answer.ranking, answer.latency_s, answer.energy_wh)
    assert live_warnings == []


def test_request_matches_the_ollama_api():
    r, opener = make(reply('{"ranking": [0, 1, 2]}'), seed=7, timeout_s=12.5, keep_alive="10m")
    r.rank(FRONTIERS, "mug", "k")
    request, timeout = opener.requests[0]
    assert request.full_url == "http://localhost:11434/api/generate"
    assert request.get_method() == "POST" and timeout == 12.5
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data.decode("utf-8")) == {
        "model": "llama3.2:3b",
        "prompt": build_prompt(FRONTIERS, "mug"),
        "stream": False,
        "format": ranking_schema(3),
        "options": {"temperature": 0.0, "seed": 7, "num_predict": num_predict_for(3),
                    "num_ctx": 4096},
        "keep_alive": "10m",
    }


def test_request_carries_no_geometry_or_map_key():
    frontiers = [Frontier((987, 654), 321, ["bed"]), Frontier((876, 543), 210, ["sink"])]
    r, opener = make(reply('{"ranking": [1, 0]}'))
    r.rank(frontiers, "mug", "office:deadbeef")
    sent = opener.requests[0][0].data.decode("utf-8")
    for leak in ("987", "654", "321", "876", "543", "210", "deadbeef", "office"):
        assert leak not in sent


# ------------------------------------------------------------------ bad replies

@pytest.mark.parametrize("text, ranking", [
    ("this is not json", [0, 1, 2]),
    ("", [0, 1, 2]),
    ('{"ranking": [2, 2, 9]}', [2, 0, 1]),
    ('Here you go: {"ranking": [2, 1, 0]}', [2, 1, 0]),
])
def test_bad_reply_is_repaired_and_keeps_latency_and_energy(text, ranking, live_warnings):
    r, _ = make(reply(text), seconds=1.5, inference_power_w=10.0)
    answer = r.rank(FRONTIERS, "mug", "k")
    assert answer.ranking == ranking
    assert answer.latency_s == pytest.approx(1.5)
    assert answer.energy_wh == pytest.approx(10.0 * 1.5 / 3600.0)
    assert r.stats["bad_reply"] == 1 and r.stats["ok"] == 0
    check_stats(r)
    assert r.last.outcome == "bad_reply" and r.last.raw_reply == text
    assert r.last.parse.problems and not r.last.parse.valid
    assert len(live_warnings) == 1 and "repaired" in live_warnings[0]


@pytest.mark.parametrize("payload, detail", [
    (b"<html>502</html>", "not JSON"),
    (b"\xff\xfe", "not JSON"),
    # short ids: pytest would build these from the payloads (100 kB and 1 MiB), too long for
    # the PYTEST_CURRENT_TEST environment variable on Windows
    pytest.param(b"[" * 100_000, "not JSON (RecursionError)", id="deeply-nested"),
    pytest.param(b" " * (1 << 20) + b"{}", "larger than 1 MiB", id="over-1-MiB"),
    ({"done": True}, "no 'response'"),
    ({"response": 5}, "no 'response'"),
    (["response"], "no 'response'"),
    ({"error": "model 'x' not found"}, "model 'x' not found"),
])
def test_unusable_server_reply_is_a_counted_error(payload, detail, live_warnings):
    r, _ = make(payload, seconds=0.25)
    answer = r.rank(FRONTIERS, "mug", "k")
    assert answer.ranking == [0, 1, 2] and answer.latency_s == pytest.approx(0.25)
    assert r.stats["error_bad_response"] == r.stats["error"] == 1
    check_stats(r)
    assert r.last.outcome == "error" and r.last.parse is None
    assert r.last.error.startswith("bad_response:") and detail in r.last.error
    assert len(live_warnings) == 1 and "failed" in live_warnings[0]


# ------------------------------------------------------------------ transport errors

def http_error(code, body=b'{"error": "model not found"}'):
    return urllib.error.HTTPError("http://x/api/generate", code, "err", {}, io.BytesIO(body))


@pytest.mark.parametrize("exc, kind", [
    (TimeoutError("timed out"), "timeout"),
    (socket.timeout("timed out"), "timeout"),
    (urllib.error.URLError(socket.timeout("timed out")), "timeout"),
    (urllib.error.URLError(ConnectionRefusedError(61, "Connection refused")), "connection"),
    (urllib.error.URLError("nodename nor servname provided"), "connection"),
    (ConnectionResetError(54, "reset"), "connection"),
    (http.client.RemoteDisconnected("closed"), "connection"),
    (RuntimeError("anything a transport might throw"), "connection"),
    (http_error(404), "http"),
    (http_error(500, b""), "http"),
])
def test_transport_errors_fall_back_and_are_counted(exc, kind, live_warnings):
    r, _ = make(exc, seconds=4.0, inference_power_w=9.0)
    answer = r.rank(FRONTIERS, "mug", "k")
    assert answer.ranking == [0, 1, 2]
    assert answer.latency_s == pytest.approx(4.0)
    assert answer.energy_wh == pytest.approx(9.0 * 4.0 / 3600.0)
    assert r.stats[f"error_{kind}"] == r.stats["error"] == 1
    check_stats(r)
    assert r.last.outcome == "error" and r.last.error.startswith(kind + ":")
    assert len(live_warnings) == 1 and "failed" in live_warnings[0]


def test_warnings_are_captured_when_the_logger_does_not_propagate(live_warnings, monkeypatch):
    monkeypatch.setattr(LOG, "propagate", False)  # what ROS 2's launch logger class does
    r, _ = make(reply("not json"))
    r.rank(FRONTIERS, "mug", "k")
    assert len(live_warnings) == 1 and "repaired" in live_warnings[0]


def test_http_error_keeps_the_server_message():
    r, _ = make(http_error(404))
    r.rank(FRONTIERS, "mug", "k")
    assert r.last.error.startswith("http: status 404") and "model not found" in r.last.error


# ------------------------------------------------------------------ no query

@pytest.mark.parametrize("frontiers, ranking", [([], []), (FRONTIERS[:1], [0])])
def test_fewer_than_two_frontiers_sends_no_query(frontiers, ranking):
    r, opener = make(reply('{"ranking": [0]}'))
    answer = r.rank(frontiers, "mug", "k")
    assert answer == LLMAnswer(ranking=ranking, latency_s=0.0, energy_wh=0.0)
    assert opener.requests == []
    assert r.stats["skipped"] == 1 and r.stats["queries"] == 0
    assert r.last.outcome == "skipped"


@pytest.mark.parametrize("target", ["", "  ", "_1"])
def test_empty_target_is_a_programming_error(target):
    r, opener = make(reply('{"ranking": [0, 1, 2]}'))
    with pytest.raises(ValueError):
        r.rank(FRONTIERS, target, "k")
    assert opener.requests == []


def test_counts_stay_right_with_several_threads():
    r, _ = make(reply('{"ranking": [2, 1, 0]}'), seconds=0.0)

    def work():
        for _ in range(25):
            r.rank(FRONTIERS, "mug", "k")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert r.stats["queries"] == r.stats["ok"] == 200
    check_stats(r)


# ------------------------------------------------------------------ server info

TAGS = {"models": [{"name": "llama3.2:3b", "model": "llama3.2:3b", "digest": "a" * 64},
                   {"name": "qwen2.5:3b", "model": "qwen2.5:3b", "digest": "b" * 64}]}


def test_model_digest_and_version():
    r, opener = make(TAGS)
    assert r.model_digest() == "a" * 64
    assert opener.requests[0][0].get_method() == "GET"
    assert opener.requests[0][1] == 3.0
    assert LiveRanker("llama3.2", opener=FakeOpener(
        {"models": [{"name": "llama3.2:latest", "digest": "c" * 64}]})).model_digest() == "c" * 64
    assert LiveRanker("missing", opener=FakeOpener(TAGS)).model_digest() is None
    assert LiveRanker("m", opener=FakeOpener({"version": "0.6.0"})).server_version() == "0.6.0"
    down = LiveRanker("m", opener=FakeOpener(urllib.error.URLError("refused")))
    assert down.model_digest() is None and not down.is_reachable()


# ------------------------------------------------------------------ real HTTP on 127.0.0.1

class _Handler(BaseHTTPRequestHandler):
    delay_s = 0.0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.delay_s)
        data = json.dumps(reply('{"ranking": [1, 0, 2]}', model=body["model"])).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:  # the client gave up first (timeout test)
            pass

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server():
    servers = []

    def start(delay_s=0.0):
        handler = type("Handler", (_Handler,), {"delay_s": delay_s})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_real_http_round_trip_ignores_proxy_settings(local_server, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    r = LiveRanker("llama3.2:3b", local_server())
    answer = r.rank(FRONTIERS, "mug", "k")
    assert answer.ranking == [1, 0, 2] and r.last.outcome == "ok"
    assert answer.latency_s > 0.0


def test_real_timeout_is_an_error_not_a_hang(local_server):
    r = LiveRanker("m", local_server(delay_s=2.0), timeout_s=0.3)
    start = time.perf_counter()
    answer = r.rank(FRONTIERS, "mug", "k")
    assert time.perf_counter() - start < 1.5
    assert answer.ranking == [0, 1, 2]
    assert r.stats["error_timeout"] == 1 and answer.latency_s >= 0.3


def test_refused_connection_is_an_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # Linux and macOS refuse at once, but Windows retries a refused connection for 2 s or more
    # before reporting it, so the timeout must be well above that
    r = LiveRanker("m", f"http://127.0.0.1:{port}", timeout_s=10.0)
    assert r.rank(FRONTIERS, "mug", "k").ranking == [0, 1, 2]
    assert r.stats["error_connection"] == 1 and not r.is_reachable()


# ------------------------------------------------------------------ real Ollama (optional)

LIVE_MODELS = ("llama3.2:3b", "llama3.2:1b", "qwen2.5:3b")  # the project's model first


@pytest.fixture(scope="module")
def live_model():
    """The first project model a local Ollama has; skips when there is none."""
    for model in LIVE_MODELS:
        if LiveRanker(model).model_digest():
            return model
    pytest.skip(f"no Ollama at localhost:11434 with one of {', '.join(LIVE_MODELS)}")


def test_live_query_returns_a_full_ranking(live_model):
    r = LiveRanker(live_model, timeout_s=120.0)
    answer = r.rank(FRONTIERS, "mug", "live-test")
    assert sorted(answer.ranking) == [0, 1, 2]
    assert r.last.outcome in ("ok", "bad_reply"), r.last
    assert answer.latency_s > 0.0 and r.last.server["eval_count"] > 0
    assert answer.energy_wh == pytest.approx(r.inference_power_w * answer.latency_s / 3600.0)


def test_live_same_seed_gives_the_same_reply(live_model):
    r = LiveRanker(live_model, timeout_s=120.0)
    replies = set()
    for _ in range(3):
        r.rank(FRONTIERS, "toothbrush", "live-repeat")
        replies.add(r.last.raw_reply)
    assert len(replies) == 1, replies


def test_live_missing_model_is_a_visible_error(live_model):
    r = LiveRanker("no-such-model:0b", timeout_s=30.0)
    assert r.rank(FRONTIERS, "mug", "live-missing").ranking == [0, 1, 2]
    assert r.stats["error_http"] == 1 and r.last.outcome == "error"
