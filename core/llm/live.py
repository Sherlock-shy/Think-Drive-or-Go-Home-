"""Live Ollama ranker (evaluation / Gazebo). temperature=0.

Sends the prompt from core/llm/prompt.py to a local Ollama server
(POST /api/generate) and turns the reply into a ranking with parse_ranking().
Standard library only (urllib and json), so nothing extra is installed.

The request is non-streaming, with temperature 0, a fixed seed, a cap on the
number of output tokens and a JSON schema in "format" (Ollama structured
outputs), which constrains the reply to {"ranking": [...]} with n whole
numbers in 0..n-1. The schema cannot forbid repeats, so the parser still
repairs.

What rank() guarantees
  * The ranking is always a full permutation of the frontier indices.
  * latency_s is the wall-clock time the robot waited for the server
    (time.perf_counter around the HTTP call), failed calls included.
  * energy_wh = inference_power_w * latency_s / 3600. This is the compute
    energy only; driving or idling during the wait is charged by the env.
  * It never raises at runtime. A timeout, refused connection, HTTP error or
    unusable server reply gives the fallback (the planner's order), keeps the
    measured latency and energy, logs a warning and is counted in .stats.
  * With fewer than two frontiers there is nothing to decide: no query is
    sent and the answer costs no time and no energy.

A fallback ranking is the planner's order, so it looks like "the LLM agreed
with the planner". Read .last.outcome to tell a real agreement from a failure.

Pure Python, no ROS imports.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.prompt import ParsedRanking, build_prompt, normalise_label, parse_ranking

LOG = logging.getLogger(__name__)

# ASSUMPTION: the model runs on an onboard NVIDIA Jetson Orin Nano 8GB, whose
# power modes run from 7 W to 25 W (NVIDIA, "JetPack 6.2 Brings Super Mode to
# NVIDIA Jetson Orin Nano and Jetson Orin NX Modules", Jan 2025). 15 W is the
# middle mode. It is the module's power budget, an upper bound rather than a
# measurement, so experiments should also try 7 W and 25 W.
DEFAULT_INFERENCE_POWER_W = 15.0
DEFAULT_TIMEOUT_S = 30.0  # the same cap as llm_latency_max_s in experiments/mock_env.py
METADATA_TIMEOUT_S = 3.0  # for /api/tags and /api/version
NUM_CTX = 4096            # context window, pinned so results do not depend on server defaults
MAX_REPLY_BYTES = 1 << 20  # a ranking reply is a few hundred bytes; never read more than 1 MiB

OUTCOMES = ("ok", "bad_reply", "error", "skipped")
ERROR_KINDS = ("timeout", "connection", "http", "bad_response")
STAT_KEYS = ("queries", *OUTCOMES, *(f"error_{kind}" for kind in ERROR_KINDS))


def ranking_schema(n_frontiers: int) -> dict:
    """JSON schema for the reply, sent in Ollama's "format" field."""
    ranking = {"type": "array", "items": {"type": "integer", "enum": list(range(n_frontiers))},
               "minItems": n_frontiers, "maxItems": n_frontiers}
    return {"type": "object", "properties": {"ranking": ranking}, "required": ["ranking"]}


def num_predict_for(n_frontiers: int) -> int:
    """Cap on output tokens. A ranking needs a few tokens per frontier; the cap
    leaves a wide margin and stops a model that rambles, which bounds latency."""
    return 32 + 4 * n_frontiers


def _no_proxy_open(request, timeout=None):
    """urlopen that ignores proxy settings.

    Without no_proxy set, urllib sends even localhost requests to a configured
    HTTP proxy, so every query to the local server would fail on a machine
    with http_proxy set. The ranker only ever talks to its own server.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(request, timeout=timeout)


@dataclass
class QueryRecord:
    """What happened in one rank() call.

    outcome  "ok"         the reply was exactly the requested JSON and was used as it is
             "bad_reply"  the server answered, but the reply needed repair
                          (parse.problems says what; with no usable JSON the
                          ranking is the planner's order)
             "error"      no usable answer from the server (see error): planner's order
             "skipped"    fewer than two frontiers, so no query was sent
    """
    map_key: str = ""
    outcome: str = "skipped"
    ranking: list = field(default_factory=list)
    prompt: str = ""
    raw_reply: str = ""
    parse: ParsedRanking | None = None
    error: str = ""            # "" or "<kind>: detail", kind in ERROR_KINDS
    latency_s: float = 0.0
    energy_wh: float = 0.0
    server: dict = field(default_factory=dict)  # Ollama's own timings (ns) and token counts


class LiveRanker(FrontierRanker):
    """Ranks frontiers with a model served by a local Ollama.

    model, host        as in the original stub. host must start with http:// or https://.
    timeout_s          longest wait for one query (connect, and each read).
    seed               fixed seed sent with every query, for reproducible answers.
    inference_power_w  power charged while the model runs (W), see DEFAULT_INFERENCE_POWER_W.
    keep_alive         how long Ollama keeps the model loaded after a query. A cold
                       start adds the model loading time to the next query's latency.
    opener, clock      for tests: opener(request, timeout=...) returns an object with
                       read(); clock() returns seconds.

    .stats counts the calls by outcome and error kind. .last is the QueryRecord
    of the latest call (None before the first). rank() may run in a worker
    thread (ask while driving), so both are updated under a lock at the end of
    each call.
    """

    def __init__(self, model: str, host: str = "http://localhost:11434", *,
                 timeout_s: float = DEFAULT_TIMEOUT_S, seed: int = 0,
                 inference_power_w: float = DEFAULT_INFERENCE_POWER_W,
                 keep_alive: str = "5m", opener=None, clock=None):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        parts = urllib.parse.urlsplit(host) if isinstance(host, str) else None
        if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"host must look like http://name:port, got {host!r}")
        if not (isinstance(timeout_s, (int, float)) and math.isfinite(timeout_s)
                and timeout_s > 0):
            raise ValueError("timeout_s must be a finite number > 0")
        if not (isinstance(inference_power_w, (int, float)) and math.isfinite(inference_power_w)
                and inference_power_w >= 0):
            raise ValueError("inference_power_w must be a finite number >= 0")
        self.model, self.host = model, host.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.seed = int(seed)
        self.temperature = 0.0
        self.inference_power_w = float(inference_power_w)
        self.keep_alive = keep_alive
        self._open = opener or _no_proxy_open
        self._clock = clock or time.perf_counter
        self._lock = threading.Lock()
        self.stats = dict.fromkeys(STAT_KEYS, 0)
        self.last: QueryRecord | None = None

    # ------------------------------------------------------------------ ranking

    def rank(self, frontiers, target_object, map_key="") -> LLMAnswer:
        """Ask the model to rank the frontiers, best first.

        Pass the frontiers in the planner's order of preference: any fallback
        then equals the planner's own choice. Raises only for a programming
        error, such as a target name that is not a non-empty string.
        """
        frontiers = list(frontiers)
        n = len(frontiers)
        if not normalise_label(target_object):
            raise ValueError("target_object is empty")
        record = QueryRecord(map_key=str(map_key), ranking=list(range(n)))
        if n < 2:
            return self._finish(record, query_sent=False)

        record.prompt = build_prompt(frontiers, target_object)
        body = {
            "model": self.model,
            "prompt": record.prompt,
            "stream": False,
            "format": ranking_schema(n),
            "options": {"temperature": self.temperature, "seed": self.seed,
                        "num_predict": num_predict_for(n), "num_ctx": NUM_CTX},
            "keep_alive": self.keep_alive,
        }
        start = self._clock()
        data, error = self._send("/api/generate", body, self.timeout_s)
        record.latency_s = max(self._clock() - start, 0.0)
        record.energy_wh = self.inference_power_w * record.latency_s / 3600.0

        if not error:
            error = self._check_generate_reply(data)
        if error:
            record.outcome, record.error = "error", error
            LOG.warning("LLM query failed (%s) after %.2f s; planner order used [model=%s key=%s]",
                        error, record.latency_s, self.model, map_key)
        else:
            record.raw_reply = data["response"]
            record.server = {k: data[k] for k in (
                "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
                "eval_count", "eval_duration", "done", "done_reason") if k in data}
            record.parse = parse_ranking(record.raw_reply, n)
            record.ranking = list(record.parse.ranking)
            record.outcome = "ok" if record.parse.valid else "bad_reply"
            if not record.parse.valid:
                LOG.warning("LLM reply repaired (%s): %r [model=%s key=%s]",
                            "; ".join(record.parse.problems), record.raw_reply[:200],
                            self.model, map_key)
        return self._finish(record, query_sent=True)

    def _finish(self, record: QueryRecord, query_sent: bool) -> LLMAnswer:
        with self._lock:
            if query_sent:
                self.stats["queries"] += 1
            self.stats[record.outcome] += 1
            if record.error:
                self.stats["error_" + record.error.split(":", 1)[0]] += 1
            self.last = record
        return LLMAnswer(ranking=list(record.ranking), latency_s=record.latency_s,
                         energy_wh=record.energy_wh)

    @staticmethod
    def _check_generate_reply(data) -> str:
        """Return "" for a usable /api/generate reply, else a "bad_response: ..." error."""
        if isinstance(data, dict) and data.get("error"):
            return f"bad_response: {str(data['error'])[:200]}"
        if not isinstance(data, dict) or not isinstance(data.get("response"), str):
            return "bad_response: no 'response' text in the server reply"
        return ""

    # ------------------------------------------------------------------ server info

    def server_version(self):
        """Ollama's version string, or None when the server does not answer."""
        data, error = self._send("/api/version", None, min(self.timeout_s, METADATA_TIMEOUT_S))
        return data.get("version") if not error and isinstance(data, dict) else None

    def is_reachable(self) -> bool:
        return self.server_version() is not None

    def model_digest(self):
        """SHA-256 digest of the model as listed by GET /api/tags, or None.

        Store it with every result so the result names the exact model build.
        """
        data, error = self._send("/api/tags", None, min(self.timeout_s, METADATA_TIMEOUT_S))
        if error or not isinstance(data, dict):
            return None
        wanted = {self.model, self.model + ":latest"}
        for entry in data.get("models") or []:
            if isinstance(entry, dict) and wanted & {entry.get("name"), entry.get("model")}:
                return entry.get("digest") or None
        return None

    # ------------------------------------------------------------------ HTTP

    def _send(self, path: str, body, timeout_s: float):
        """POST body as JSON (GET when body is None).

        Returns (decoded JSON, "") or (None, "<kind>: detail"). Never raises.
        """
        try:
            if body is None:
                request = urllib.request.Request(self.host + path, method="GET")
            else:
                request = urllib.request.Request(
                    self.host + path, data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
            response = self._open(request, timeout=timeout_s)
            try:
                raw = response.read(MAX_REPLY_BYTES + 1)
            finally:
                close = getattr(response, "close", None)
                if close:
                    close()
        except urllib.error.HTTPError as e:  # the server answered with an error status
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:200]
            except Exception:  # noqa: BLE001 - the body is optional detail only
                pass
            return None, f"http: status {e.code} {detail}".strip()
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                return None, f"timeout: no answer within {timeout_s:g} s"
            return None, f"connection: {e.reason}"
        except TimeoutError:  # socket.timeout is TimeoutError since Python 3.10
            return None, f"timeout: no answer within {timeout_s:g} s"
        except Exception as e:  # noqa: BLE001 - rank() must never raise at runtime
            # e.g. a reset or closed connection (OSError, http.client.HTTPException)
            return None, f"connection: {type(e).__name__}: {e}"
        if len(raw) > MAX_REPLY_BYTES:
            return None, "bad_response: server reply is larger than 1 MiB"
        try:
            return json.loads(raw.decode("utf-8")), ""
        except (ValueError, RecursionError) as e:
            return None, f"bad_response: server reply is not JSON ({type(e).__name__})"
