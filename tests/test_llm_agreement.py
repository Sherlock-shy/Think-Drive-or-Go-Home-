"""Tests for experiments/llm_agreement.py, live against recorded LLM answers. No Ollama needed.

The live ranker is the real core.llm.live.LiveRanker with a stand-in for the Ollama server (its
HTTP opener) and clock, so the whole path is the real one: the question rebuilt from the
recorded prompt, the query, the reply parsed, the comparison and the files written.
"""
import csv
import io
import json
import math
import urllib.error
import urllib.parse

import pytest

from core.llm import live as live_module
from core.llm.live import LiveRanker
from core.llm.prompt import PROMPT_VERSION, build_prompt
from core.types import Frontier
from experiments import llm_agreement as la
from experiments.record_llm import WARM_UP, mean_ci, wilson
from sim2d.llm_sim import prompt_key

MODEL = "llama3.2:3b"
DIGEST = "a80c4f17acd5" + "0" * 52


def reply(ranking):
    return json.dumps({"ranking": list(ranking)})


def cache_record(objects, ranking, latency_s=0.8, target="mug", raw_reply=None, outcome="ok"):
    """A cache record as experiments/record_llm.py writes one (core/llm/recorded.py RECORD_FIELDS)."""
    frontiers = [Frontier((0, 0), 1, list(o)) for o in objects]
    return {"prompt_version": PROMPT_VERSION, "prompt": build_prompt(frontiers, target),
            "n_frontiers": len(objects), "ranking": list(ranking), "latency_s": latency_s,
            "energy_wh": 15.0 * latency_s / 3600.0, "outcome": outcome,
            "raw_reply": reply(ranking) if raw_reply is None else raw_reply,
            "model": MODEL, "model_digest": DIGEST, "temperature": 0.0, "seed": 0, "inference_power_w": 15.0,
            "map_key": prompt_key(frontiers, target), "recorded_at": "2026-11-29T12:00:00+00:00"}


class Server:
    """Stands in for Ollama: /api/version, /api/tags and /api/generate, on a stand-in clock."""

    def __init__(self, replies=None, digest=DIGEST, up=True, time_out=(), generate_s=0.5, models=(MODEL,)):
        self.replies, self.digest, self.up, self.time_out = replies or {}, digest, up, set(time_out)
        self.generate_s, self.t, self.prompts, self.models = generate_s, 0.0, [], models

    def clock(self):
        return self.t

    def open(self, request, timeout=None):
        if not self.up:
            raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        path = urllib.parse.urlsplit(request.full_url).path
        if path == "/api/version":
            data = {"version": "0.40.16"}
        elif path == "/api/tags":
            data = {"models": [{"name": m, "model": m, "digest": self.digest} for m in self.models]}
        else:
            prompt = json.loads(request.data)["prompt"]
            self.prompts.append(prompt)
            self.t += self.generate_s
            if prompt in self.time_out:
                raise TimeoutError("timed out")
            data = {"response": self.replies.get(prompt, reply([0, 1])), "done": True}
        return io.BytesIO(json.dumps(data).encode("utf-8"))

    def ranker(self, model, **kwargs):
        return LiveRanker(model, opener=self.open, clock=self.clock, **kwargs)


# Four recorded questions: the live model repeats A exactly, changes B's order after the first
# choice (B's recorded reply had needed the parser's repair), gives C's ranking with other
# spacing, and times out on D.
A = cache_record([["fridge"], [], []], [0, 1, 2], latency_s=0.8)
B = cache_record([["desk"], ["sofa"], []], [2, 0, 1], latency_s=0.6, raw_reply="[2, 0, 1]", outcome="bad_reply")
C = cache_record([["bed"], ["sink"]], [1, 0], latency_s=0.7)
D = cache_record([["lamp"], ["tv"], ["oven"]], [2, 1, 0], latency_s=0.9)
LIVE = {A["prompt"]: reply([0, 1, 2]), B["prompt"]: reply([2, 1, 0]), C["prompt"]: '{"ranking":[1,0]}'}


def compared():
    server = Server(LIVE, time_out=[D["prompt"]])
    rows = la.compare(list(enumerate([A, B, C, D])), server.ranker(MODEL), progress=None)
    return server, rows


def test_kendall_tau_is_one_for_the_same_order_and_minus_one_reversed():
    assert la.kendall_tau([0, 1, 2], [0, 1, 2]) == 1.0
    assert la.kendall_tau([0, 1, 2], [2, 1, 0]) == -1.0
    assert la.kendall_tau([2, 0, 1], [2, 1, 0]) == pytest.approx(1 / 3)  # one of three pairs swapped
    assert la.kendall_tau([1, 0], [0, 1]) == -1.0
    with pytest.raises(ValueError):
        la.kendall_tau([0, 1, 2], [0, 1, 3])


def test_the_sample_is_seeded_without_repeats_and_in_file_order():
    answers = [{"i": i} for i in range(50)]
    first = la.sample(answers, 10, seed=3)
    assert first == la.sample(answers, 10, seed=3) != la.sample(answers, 10, seed=4)
    positions = [i for i, _ in first]
    assert positions == sorted(set(positions)) and len(positions) == 10
    assert all(record is answers[i] for i, record in first)
    assert la.sample(answers, 80) == list(enumerate(answers))  # fewer answers than asked: all of them
    with pytest.raises(ValueError):
        la.sample(answers, 0)


def test_each_question_is_asked_again_with_exactly_the_recorded_prompt():
    server, rows = compared()
    assert server.prompts == [A["prompt"], B["prompt"], C["prompt"], D["prompt"]]
    assert [r["index"] for r in rows] == [0, 1, 2, 3]


def test_agreement_is_judged_on_the_reply_the_ranking_and_the_first_choice():
    _, (a, b, c, d) = compared()
    assert (a["same_reply"], a["same_ranking"], a["same_first"], a["kendall_tau"]) == (True, True, True, 1.0)
    assert (b["same_reply"], b["same_ranking"], b["same_first"]) == (False, False, True)
    assert b["kendall_tau"] == pytest.approx(1 / 3) and b["live_ranking"] == [2, 1, 0]
    assert (c["same_reply"], c["same_ranking"], c["same_first"]) == (False, True, True)  # other spacing only
    assert (a["recorded_latency_s"], a["live_latency_s"]) == (0.8, 0.5)


def test_a_failed_live_query_is_kept_but_has_no_agreement_or_latency():
    _, rows = compared()
    d = rows[3]
    assert d["live_outcome"] == "error" and d["live_ranking"] is None and d["live_latency_s"] is None
    assert d["same_reply"] is d["same_ranking"] is d["same_first"] is d["kendall_tau"] is None


def test_a_prompt_that_cannot_be_rebuilt_is_refused():
    broken = dict(A, prompt=A["prompt"] + "Extra line.\n")
    with pytest.raises(ValueError, match="cannot be rebuilt"):
        la.compare([(7, broken)], Server().ranker(MODEL), progress=None)


def test_a_live_prompt_that_differs_from_the_recorded_one_is_refused(monkeypatch):
    # the live ranker words the question otherwise than the recording did (its prompt changed since):
    # its answer would be to another question, so the comparison stops at the first such question
    monkeypatch.setattr(live_module, "build_prompt",
                        lambda frontiers, target: build_prompt(frontiers, target) + "Answer briefly.\n")
    server = Server(LIVE)
    with pytest.raises(ValueError, match="answer 7 of the cache: the live prompt differs from the recorded one"):
        la.compare([(7, A), (8, C)], server.ranker(MODEL), progress=None)
    assert server.prompts == [A["prompt"] + "Answer briefly.\n"]


def test_the_summary_counts_failures_apart_and_gives_intervals():
    _, rows = compared()
    s = la.summarise(rows, resamples=200)
    assert (s["questions"], s["answered"]) == (4, 3)
    assert s["live_outcomes"] == {"ok": 3, "bad_reply": 0, "error": 1}
    assert (s["same_reply"]["count"], s["same_ranking"]["count"], s["same_first"]["count"]) == (1, 2, 3)
    assert s["same_ranking"]["of"] == 3 and s["same_ranking"]["ci"] == list(wilson(2, 3))
    assert s["kendall_tau"]["mean"] == pytest.approx(7 / 9)
    assert s["recorded_latency"]["mean_s"] == pytest.approx(0.7) and s["live_latency"]["mean_s"] == 0.5
    assert s["latency_difference"]["mean_s"] == pytest.approx(-0.2)  # live minus recorded, same questions
    assert s["latency_difference"]["ratio_of_means"] == pytest.approx(0.5 / 0.7)


def test_agreement_is_also_given_over_the_questions_with_both_replies_valid():
    _, rows = compared()
    s = la.summarise(rows, resamples=200)
    assert [r["recorded_outcome"] for r in rows] == ["ok", "bad_reply", "ok", "ok"]
    both = s["both_valid"]
    assert both["of"] == 2  # A and C: B's recorded reply was repaired, D's live query failed
    assert (both["same_ranking"]["count"], both["same_first"]["count"]) == (2, 2)


def test_with_every_live_query_failed_there_is_nothing_to_compare():
    server = Server(time_out=[A["prompt"]])
    s = la.summarise(la.compare([(0, A)], server.ranker(MODEL), progress=None))
    assert s["answered"] == 0 and math.isnan(s["same_ranking"]["rate"]) and "kendall_tau" not in s


def write_cache(path, records):
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    return str(path)


def test_main_writes_the_pairs_and_summary_with_the_run_settings(tmp_path, capsys):
    cache = write_cache(tmp_path / "cache.jsonl", [A, B, C])
    server = Server(LIVE)
    out = tmp_path / "out"
    assert la.main(["--cache", cache, "--n", "2", "--seed", "1", "--out", str(out)], make_ranker=server.ranker) == 0
    assert server.prompts[0] == build_prompt(*WARM_UP)  # the warm-up query first, not counted
    assert len(server.prompts) == 3
    data = json.loads((out / "summary.json").read_text())
    meta, summary = data["meta"], data["summary"]
    assert (meta["model"], meta["model_digest"], meta["ollama_version"]) == (MODEL, DIGEST, "0.40.16")
    assert (meta["prompt_version"], meta["temperature"], meta["seed"], meta["sample_seed"]) == (
        PROMPT_VERSION, 0.0, 0, 1)
    assert summary["questions"] == 2
    with open(out / "pairs.csv", newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 2 and json.loads(pairs[0]["recorded_ranking"])
    assert "Same first choice" in (out / "summary.md").read_text()
    assert str(out) in capsys.readouterr().out


def test_main_reports_the_recording_runs_and_warns_when_they_differ(tmp_path, capsys):
    cache = write_cache(tmp_path / "cache.jsonl", [A, B, C])
    (tmp_path / "cache.runs.jsonl").write_text(
        json.dumps({"ollama_version": "0.30.0", "machine": "another machine"}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    assert la.main(["--cache", cache, "--n", "9", "--out", str(out)], make_ranker=Server(LIVE).ranker) == 0
    meta = json.loads((out / "summary.json").read_text())["meta"]
    assert meta["recorded"] == {"ollama_versions": ["0.30.0"], "machines": ["another machine"]}
    assert len(meta["warnings"]) == 2 and "warning" in capsys.readouterr().err
    assert "**Warning:**" in (out / "summary.md").read_text()
    assert (meta["n_requested"], meta["n"]) == (9, 3)  # all three answers, fewer than asked


def test_main_gives_no_warning_when_the_recording_ran_on_the_same_setup(tmp_path, capsys):
    cache = write_cache(tmp_path / "cache.jsonl", [A, B])
    (tmp_path / "cache.runs.jsonl").write_text(
        json.dumps({"ollama_version": "0.40.16", "machine": la._machine()}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    assert la.main(["--cache", cache, "--out", str(out)], make_ranker=Server(LIVE).ranker) == 0
    assert json.loads((out / "summary.json").read_text())["meta"]["warnings"] == []
    assert "warning" not in capsys.readouterr().err


def test_main_stops_after_five_failed_queries_in_a_row_and_writes_nothing(tmp_path, capsys):
    records = [cache_record([[name], []], [0, 1]) for name in ("bed", "sink", "desk", "lamp", "sofa", "tv")]
    server = Server(time_out=[r["prompt"] for r in records])
    out = tmp_path / "out"
    assert la.main(["--cache", write_cache(tmp_path / "cache.jsonl", records), "--out", str(out)],
                   make_ranker=server.ranker) == 2
    assert "5 live queries in a row failed" in capsys.readouterr().err
    assert len(server.prompts) == 1 + 5 and not out.exists()  # the warm-up, then five failures


def test_main_checks_every_sampled_prompt_before_asking_anything(tmp_path, capsys):
    broken = dict(B, prompt=B["prompt"] + "Extra line.\n")
    server = Server(LIVE)
    assert la.main(["--cache", write_cache(tmp_path / "cache.jsonl", [A, broken]), "--out", str(tmp_path / "o")],
                   make_ranker=server.ranker) == 2
    assert "cannot be rebuilt" in capsys.readouterr().err and server.prompts == []


def test_main_stops_cleanly_when_the_live_prompt_differs_from_the_recorded_one(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(live_module, "build_prompt",
                        lambda frontiers, target: build_prompt(frontiers, target) + "Answer briefly.\n")
    out = tmp_path / "out"
    assert la.main(["--cache", write_cache(tmp_path / "cache.jsonl", [A, C]), "--out", str(out)],
                   make_ranker=Server(LIVE).ranker) == 2
    assert "the live prompt differs from the recorded one" in capsys.readouterr().err and not out.exists()


def test_main_stops_cleanly_on_a_damaged_cache(tmp_path, capsys):
    cache = tmp_path / "cache.jsonl"
    cache.write_text("not a record\n", encoding="utf-8")
    assert la.main(["--cache", str(cache)], make_ranker=Server().ranker) == 2
    assert "line 1" in capsys.readouterr().err


@pytest.mark.parametrize("server, message", [
    (Server(digest="f" * 64), "another build"),
    (Server(up=False), "ollama serve"),
    (Server(models=("llama3.2:1b",)), f"ollama pull {MODEL}"),
    (Server(time_out=[build_prompt(*WARM_UP)]), "warm-up"),
], ids=["other model build", "Ollama not running", "model not pulled", "warm-up fails"])
def test_main_stops_before_asking_when_the_server_cannot_give_comparable_answers(tmp_path, capsys, server,
                                                                                 message):
    cache = write_cache(tmp_path / "cache.jsonl", [A, B])
    out = tmp_path / "out"
    assert la.main(["--cache", cache, "--out", str(out)], make_ranker=server.ranker) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()
    assert A["prompt"] not in server.prompts


@pytest.mark.parametrize("setting, value, message", [
    ("seed", 7, "seed 7, the live ranker 0.0 and 0"),
    ("temperature", 0.5, "temperature 0.5 and seed 0, the live ranker 0.0 and 0"),
], ids=["another seed", "another temperature"])
def test_main_stops_before_asking_when_the_recording_used_another_seed_or_temperature(tmp_path, capsys, setting,
                                                                                     value, message):
    # the live ranker always asks with temperature 0 and seed 0, so it cannot repeat these answers
    cache = write_cache(tmp_path / "cache.jsonl", [dict(A, **{setting: value}), dict(B, **{setting: value})])
    server = Server(LIVE)
    out = tmp_path / "out"
    assert la.main(["--cache", cache, "--out", str(out)], make_ranker=server.ranker) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()
    assert server.prompts == []  # not even the warm-up


def test_main_refuses_a_sample_of_nothing(tmp_path):
    cache = write_cache(tmp_path / "cache.jsonl", [A])
    with pytest.raises(SystemExit):
        la.main(["--cache", cache, "--n", "0"], make_ranker=Server().ranker)


def test_main_samples_with_the_seed_it_is_given(tmp_path):
    records = [cache_record([[name], []], [0, 1]) for name in ("bed", "sink", "desk", "lamp", "sofa", "tv")]
    seeds = {seed: [i for i, _ in la.sample(records, 2, seed)] for seed in range(8)}
    seed = next(s for s in seeds if seeds[s] != seeds[0])
    out = tmp_path / "out"
    assert la.main(["--cache", write_cache(tmp_path / "cache.jsonl", records), "--n", "2", "--seed", str(seed),
                    "--out", str(out)], make_ranker=Server().ranker) == 0
    with open(out / "pairs.csv", newline="", encoding="utf-8") as f:
        assert [int(row["index"]) for row in csv.DictReader(f)] == seeds[seed]


def test_failed_live_queries_that_are_not_in_a_row_do_not_stop_the_run(tmp_path):
    names = ("bed", "sink", "desk", "lamp", "sofa", "tv", "oven", "fridge", "toilet", "bathtub")
    records = [cache_record([[name], []], [0, 1]) for name in names]
    server = Server(time_out=[r["prompt"] for r in records[::2]])  # 5 failures, never two in a row
    out = tmp_path / "out"
    assert la.main(["--cache", write_cache(tmp_path / "cache.jsonl", records), "--out", str(out)],
                   make_ranker=server.ranker) == 0
    summary = json.loads((out / "summary.json").read_text())["summary"]
    assert (summary["questions"], summary["answered"], summary["live_outcomes"]["error"]) == (10, 5, 5)


def test_the_latency_difference_interval_is_of_the_paired_differences():
    _, rows = compared()
    s = la.summarise(rows, resamples=200, seed=0)
    diffs = [r["live_latency_s"] - r["recorded_latency_s"] for r in rows if r["live_outcome"] != "error"]
    assert s["latency_difference"]["ci_s"] == list(mean_ci(diffs, 200, 0))
