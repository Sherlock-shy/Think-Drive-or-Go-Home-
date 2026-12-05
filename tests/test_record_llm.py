"""Tests for experiments/record_llm.py (recording real LLM answers on the 2D simulator).

No Ollama and no network: LiveRanker talks to a fake server through its opener,
as in tests/test_llm_recorded.py, and the fake clock makes every latency exact.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

import experiments.record_llm as rl
from core.features import frontier_scores
from core.llm.live import LiveRanker
from core.llm.prompt import PROMPT_VERSION, build_prompt
from core.llm.recorded import RECORD_FIELDS, load_cache
from core.types import ACTION_SETS, Action, Frontier
from experiments.harness import episode_seed
from experiments.record_llm import (Question, ServerError, analyse, collect_questions, fit_latency,
                                    jitter_from_ratios, main, mean_ci, parse_prompt, question_at, record,
                                    suggest_sim, wilson, write_report)
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv
from sim2d.llm_sim import ForcedRanker, SimulatedRanker

DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"


class FakeResponse:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode()

    def read(self, size=-1):
        return self.data if size is None or size < 0 else self.data[:size]

    def close(self):
        pass


class FakeOllama:
    """Stands in for urlopen. A query with n frontiers takes 0.2 + 0.1 n s on the fake clock
    and answers with the frontiers in reverse order. fail: generate calls that time out;
    interrupt_at: the generate call that raises KeyboardInterrupt (Ctrl+C). .prompts holds
    every prompt sent, in order."""

    def __init__(self, fail=(), interrupt_at=None, models=("llama3.2:3b",), down=False, digest=DIGEST):
        self.fail, self.interrupt_at, self.models, self.down = set(fail), interrupt_at, models, down
        self.digest, self.now, self.generate_calls, self.prompts = digest, 100.0, 0, []

    def clock(self):
        return self.now

    def __call__(self, request, timeout=None):
        if self.down:
            raise ConnectionRefusedError("connection refused")
        if request.full_url.endswith("/api/tags"):
            return FakeResponse({"models": [{"name": m, "digest": self.digest} for m in self.models]})
        if request.full_url.endswith("/api/version"):
            return FakeResponse({"version": "0.40.16"})
        self.generate_calls += 1
        if self.generate_calls == self.interrupt_at:
            raise KeyboardInterrupt
        body = json.loads(request.data)
        self.prompts.append(body["prompt"])
        n = body["format"]["properties"]["ranking"]["minItems"]
        self.now += 0.2 + 0.1 * n
        if self.generate_calls in self.fail:
            raise TimeoutError("timed out")
        return FakeResponse({"response": json.dumps({"ranking": list(range(n))[::-1]}), "done": True})


def fake_live(model="llama3.2:3b", power=15.0, **server_options):
    server = FakeOllama(**server_options)
    return LiveRanker(model, inference_power_w=power, opener=server, clock=server.clock), server


@pytest.fixture(scope="module")
def questions():
    found = collect_questions(3)
    assert len(found) >= 6  # enough for the limit and resume tests
    return found


# ------------------------------------------------------------------ questions from sim2d

def test_question_at_is_exactly_what_the_env_sends_when_it_asks():
    ranker = ForcedRanker()
    env = TDGHEnv(Sim2DConfig(), n_actions=4, battery_size="medium", ranker=ranker)
    ask = ACTION_SETS[4].index(Action.ASK_WAIT)
    checked = 0
    for seed in range(3):
        env.reset(seed=seed)
        done = False
        while not done:
            question = question_at(env)
            calls = len(ranker.calls)
            _, _, terminated, truncated, _ = env.step(ask)
            done = terminated or truncated
            if question is None:  # fewer than two frontiers: the env sends nothing
                assert len(ranker.calls) == calls
                continue
            frontiers, target, map_key = ranker.calls[-1]
            assert question.prompt == build_prompt(frontiers, target)
            assert (question.target, question.map_key, question.n) == (target, map_key, len(frontiers))
            checked += 1
    assert checked >= 3


def test_collecting_is_deterministic_and_keeps_first_seen_order(questions):
    assert collect_questions(3) == questions
    assert len({q.prompt for q in questions}) == len(questions)
    assert all(q.n in (2, 3) and q.count >= 1 for q in questions)
    first = collect_questions(2)
    assert [q.prompt for q in questions[:len(first)]] == [q.prompt for q in first]
    assert collect_questions(3, split="valid") != questions


def test_counts_add_up_to_every_decision_point_with_a_choice():
    env = TDGHEnv(Sim2DConfig(), n_actions=4, battery_size="medium")
    follow = ACTION_SETS[4].index(Action.FOLLOW_PLANNER)
    expected = 0
    for i in range(3):
        env.reset(seed=episode_seed(0, i, "train"))
        done = False
        while not done:
            expected += len(env.frontiers[:env.cfg.llm_max_frontiers]) >= 2
            _, _, terminated, truncated, _ = env.step(follow)
            done = terminated or truncated
    assert sum(q.count for q in collect_questions(3, policy="planner")) == expected


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="policy"):
        collect_questions(1, policy="greedy")


def test_parse_prompt_inverts_build_prompt(questions):
    for q in questions:
        frontiers, target = parse_prompt(q.prompt)
        assert build_prompt(frontiers, target) == q.prompt and target == q.target
    assert parse_prompt("not a prompt") is None
    assert parse_prompt(questions[0].prompt.replace("Target object:", "Target:")) is None
    assert parse_prompt(questions[0].prompt.replace("best first.", "best first!")) is None


# ------------------------------------------------------------------ statistics

def test_wilson_interval():
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert all(math.isnan(v) for v in wilson(0, 0))


def test_mean_ci_is_reproducible_and_brackets_the_mean():
    values = [1.0, 2.0, 3.0, 4.0, 10.0]
    low, high = mean_ci(values)
    assert (low, high) == mean_ci(values)
    assert low < 4.0 < high
    assert mean_ci([2.5]) == (2.5, 2.5)
    assert all(math.isnan(v) for v in mean_ci([]))


def test_mean_ci_of_a_long_recording_is_computed_in_chunks():
    values = np.random.default_rng(1).exponential(1.0, 3000)  # 666 resamples per chunk: 4 chunks
    low, high = mean_ci(values)
    half = 1.959964 * values.std(ddof=1) / len(values) ** 0.5
    assert low < values.mean() < high
    assert (high - low) / 2 == pytest.approx(half, rel=0.1)


def test_fit_latency():
    assert fit_latency([2, 3, 2, 3], [0.5, 0.7, 0.5, 0.7]) == pytest.approx((0.1, 0.2))
    assert fit_latency([3, 3], [0.6, 0.8]) == pytest.approx((0.7, 0.0))     # one frontier count
    assert fit_latency([2, 3], [0.9, 0.5]) == pytest.approx((0.7, 0.0))     # falling: no slope
    assert fit_latency([2, 3], [0.2, 1.0]) == pytest.approx((0.0, 3.4 / 13))  # through the origin


def test_jitter_is_read_from_the_spread_of_the_middle_90_percent():
    ratios = list(np.linspace(0.8, 1.2, 101))  # U[1 - j, 1 + j] with j = 0.2
    assert jitter_from_ratios(ratios) == (pytest.approx(0.2), False)
    assert jitter_from_ratios(ratios + [10.0])[0] == pytest.approx(0.2, abs=0.01)  # one stall
    assert jitter_from_ratios([0.1, 5.0]) == (0.95, True)  # capped below Sim2DConfig's limit of 1
    assert jitter_from_ratios([]) == (0.0, False)


# ------------------------------------------------------------------ recording

def test_record_asks_each_question_once_after_a_warm_up(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    live, server = fake_live()
    stats = record(questions, live, path, progress=None)
    records, _ = load_cache(path)
    assert list(records) == [q.prompt for q in questions]
    assert all(set(r) == set(RECORD_FIELDS) for r in records.values())
    first = records[questions[0].prompt]
    assert first["latency_s"] == pytest.approx(0.2 + 0.1 * questions[0].n)
    assert first["map_key"] == questions[0].map_key and first["model_digest"] == DIGEST
    assert server.generate_calls == len(questions) + 1  # the warm-up is asked but never saved
    assert stats == {"questions": len(questions), "recorded": len(questions), "cached": 0,
                     "not_recorded": 0, "skipped": 0}


def test_the_warm_up_question_is_never_one_that_gets_recorded(tmp_path, questions):
    live, server = fake_live()
    record(questions, live, tmp_path / "answers.jsonl", progress=None)
    assert "Target object: book" in server.prompts[0]
    assert server.prompts[1:] == [q.prompt for q in questions]


def test_every_run_is_logged_next_to_the_cache(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions, fake_live()[0], path, progress=None)
    (run,) = [json.loads(line) for line in (tmp_path / "answers.runs.jsonl").read_text().splitlines()]
    assert run["model"] == "llama3.2:3b" and run["model_digest"] == DIGEST
    assert run["ollama_version"] == "0.40.16" and run["prompt_version"] == PROMPT_VERSION
    assert (run["temperature"], run["seed"], run["inference_power_w"]) == (0.0, 0, 15.0)
    assert run["completed"] is True and run["recorded"] == len(questions)
    assert {"git_commit", "machine", "python", "numpy", "started_at", "finished_at"} <= set(run)


def test_a_cache_path_without_jsonl_keeps_its_own_run_log(tmp_path, questions):
    record(questions[:2], fake_live()[0], tmp_path / "llama3.2-3b", progress=None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["llama3.2-3b", "llama3.2-3b.runs.jsonl"]


def test_recording_again_resumes_where_it_stopped(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions, fake_live()[0], path, limit=3, progress=None)
    live, server = fake_live()
    stats = record(questions, live, path, progress=None)
    assert (stats["cached"], stats["recorded"]) == (3, len(questions) - 3)
    assert server.generate_calls == len(questions) - 3 + 1
    assert len(path.read_text().splitlines()) == len(questions)


def test_a_half_written_last_line_is_dropped_before_resuming(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions[:2], fake_live()[0], path, progress=None)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"prompt_version": "frontier-ra')  # the battery died mid-write
    lines = []
    stats = record(questions, fake_live()[0], path, progress=lines.append)
    assert "half-written" in lines[0] and stats["recorded"] == len(questions) - 2
    assert len(load_cache(path)[0]) == len(questions)


@pytest.mark.parametrize("model, power, message", [
    ("llama3.2:1b", 15.0, "llama3.2:3b"),  # recording one model into another model's file
    ("llama3.2:3b", 25.0, "inference power"),
])
def test_answers_made_another_way_are_never_mixed_in(tmp_path, questions, model, power, message):
    path = tmp_path / "answers.jsonl"
    record(questions[:2], fake_live()[0], path, progress=None)
    live, server = fake_live(model, power, models=("llama3.2:3b", "llama3.2:1b"))
    with pytest.raises(ValueError, match=message):
        record(questions, live, path, progress=None)
    assert server.generate_calls == 0 and len(path.read_text().splitlines()) == 2


def test_a_new_build_of_the_model_is_never_mixed_in(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions[:2], fake_live()[0], path, progress=None)
    live, server = fake_live(digest="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        record(questions, live, path, progress=None)
    assert server.generate_calls == 0


def test_nothing_left_to_record_needs_no_server(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions, fake_live()[0], path, progress=None)
    live, server = fake_live(down=True)
    assert record(questions, live, path, progress=None)["cached"] == len(questions)
    assert server.generate_calls == 0


def test_limit_records_the_first_questions(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    assert record(questions, fake_live()[0], path, limit=4, progress=None)["recorded"] == 4
    assert list(load_cache(path)[0]) == [q.prompt for q in questions[:4]]


@pytest.mark.parametrize("server_options, message", [
    ({"down": True}, "ollama serve"),
    ({"models": ("qwen2.5:3b",)}, "ollama pull llama3.2:3b"),
])
def test_no_server_or_no_model_stops_before_anything_is_written(tmp_path, questions,
                                                                  server_options, message):
    path = tmp_path / "answers.jsonl"
    live, server = fake_live(**server_options)
    with pytest.raises(ServerError, match=message):
        record(questions, live, path, progress=None)
    assert server.generate_calls == 0 and list(tmp_path.iterdir()) == []


def test_a_failed_warm_up_stops_the_run(tmp_path, questions):
    live, _ = fake_live(fail={1})
    with pytest.raises(ServerError, match="warm-up"):
        record(questions, live, tmp_path / "answers.jsonl", progress=None)
    assert list(tmp_path.iterdir()) == []


def test_timeouts_are_skipped_and_asked_again_next_run(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    stats = record(questions, fake_live(fail={3})[0], path, progress=None)
    assert (stats["recorded"], stats["not_recorded"]) == (len(questions) - 1, 1)
    assert questions[1].prompt not in load_cache(path)[0]  # call 3 = the second question
    assert record(questions, fake_live()[0], path, progress=None)["recorded"] == 1
    assert len(load_cache(path)[0]) == len(questions)


def test_a_server_that_stops_answering_ends_the_run(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    live, server = fake_live(fail=set(range(3, 1000)))  # answers the warm-up and one question
    with pytest.raises(ServerError, match="5 queries in a row failed"):
        record(questions, live, path, progress=None)
    assert server.generate_calls == 2 + 5 and len(load_cache(path)[0]) == 1
    (run,) = [json.loads(line) for line in (tmp_path / "answers.runs.jsonl").read_text().splitlines()]
    assert (run["completed"], run["recorded"], run["not_recorded"]) == (False, 1, 5)


def test_failures_that_are_not_in_a_row_do_not_stop_the_run(tmp_path, questions):
    assert len(questions) >= 10
    stats = record(questions, fake_live(fail={3, 5, 7, 9, 11})[0], tmp_path / "answers.jsonl", progress=None)
    assert (stats["recorded"], stats["not_recorded"]) == (len(questions) - 5, 5)


def test_progress_reports_the_rate_and_time_left(tmp_path, questions):
    lines = []
    record(questions, fake_live()[0], tmp_path / "answers.jsonl", progress=lines.append)
    assert lines and "left" in lines[1] and f"{len(questions)}/{len(questions)}" in lines[-1]


# ------------------------------------------------------------------ analysis

CLEAR = ([Frontier((1, 1), 4, ["fridge"]), Frontier((2, 2), 4, ["bed"]), Frontier((3, 3), 4, [])], "mug")
CLEAR_MISSED = ([Frontier((1, 1), 4, ["oven"]), Frontier((2, 2), 4, []), Frontier((3, 3), 4, ["sofa"])],
                "kettle")
SHARED = ([Frontier((1, 1), 4, ["lamp"]), Frontier((2, 2), 4, ["sink"]), Frontier((3, 3), 4, ["bed"])],
          "mug")
NOTHING_A = ([Frontier((1, 1), 4, ["bed"]), Frontier((2, 2), 4, [])], "mug")
NOTHING_B = ([Frontier((1, 1), 4, ["desk"]), Frontier((2, 2), 4, ["tv"])], "towel")
REPAIRED = ([Frontier((1, 1), 4, ["toilet"]), Frontier((2, 2), 4, ["bed"]), Frontier((3, 3), 4, [])], "towel")
TIED = ([Frontier((1, 1), 4, ["fridge"]), Frontier((2, 2), 4, ["oven"]), Frontier((3, 3), 4, ["bed"])], "mug")
ROWS = [(CLEAR, [0, 1, 2], 0.5, "ok"), (CLEAR_MISSED, [2, 0, 1], 0.5, "ok"),
        (SHARED, [1, 0, 2], 0.5, "ok"), (NOTHING_A, [0, 1], 0.4, "ok"), (NOTHING_B, [0, 1], 0.4, "ok"),
        (REPAIRED, [0, 1, 2], 0.5, "bad_reply")]  # a repaired reply is no evidence of a choice
MEAN = (0.5 * 4 + 0.4 * 2) / 6
TARGETS = ("mug", "kettle", "towel", "toothbrush", "pillow", "alarm clock", "laptop", "stapler")


def answer(scene, ranking, latency, outcome="ok", model="llama3.2:3b", power=15.0):
    frontiers, target = scene
    return {"prompt_version": PROMPT_VERSION, "prompt": build_prompt(frontiers, target),
            "n_frontiers": len(frontiers), "ranking": ranking, "latency_s": latency,
            "energy_wh": power * latency / 3600, "outcome": outcome,
            "raw_reply": json.dumps({"ranking": ranking}), "model": model, "model_digest": DIGEST,
            "temperature": 0.0, "seed": 0, "inference_power_w": power, "map_key": "",
            "recorded_at": "2026-11-28T12:00:00+00:00"}


def write_cache(path, rows, model="llama3.2:3b"):
    path.write_text("".join(json.dumps(answer(*row, model=model)) + "\n" for row in rows))
    return path


@pytest.fixture
def cache(tmp_path):
    return write_cache(tmp_path / "answers.jsonl", ROWS)


def test_latency_by_number_of_frontiers(cache):
    s = analyse(cache)
    assert (s["answers"], s["model"], s["model_digest"]) == (6, "llama3.2:3b", DIGEST)
    assert s["latency"]["3"]["count"] == 4 and s["latency"]["3"]["mean_s"] == pytest.approx(0.5)
    assert s["latency"]["2"]["mean_s"] == pytest.approx(0.4)
    assert s["latency"]["all"]["count"] == 6 and s["latency"]["all"]["mean_s"] == pytest.approx(MEAN)
    assert s["latency"]["all"]["median_s"] == pytest.approx(0.5)
    assert s["latency"]["all"]["p95_s"] == pytest.approx(0.5)
    assert s["fit"] == {"base_s": pytest.approx(0.2), "per_frontier_s": pytest.approx(0.1),
                        "jitter": pytest.approx(0.0), "jitter_capped": False}
    assert s["drift"] == {"n_frontiers": 3, "answers": 4, "first_quarter_mean_s": pytest.approx(0.5),
                          "last_quarter_mean_s": pytest.approx(0.5), "ratio": pytest.approx(1.0)}


def test_jitter_matches_a_uniform_spread_around_the_fit(tmp_path):
    rows = [((CLEAR[0], "mug"), [0, 1, 2], 0.4, "ok"), ((CLEAR[0], "kettle"), [0, 1, 2], 0.6, "ok")]
    fit = analyse(write_cache(tmp_path / "a.jsonl", rows))["fit"]
    assert (fit["base_s"], fit["per_frontier_s"]) == (pytest.approx(0.5), 0.0)
    assert (fit["jitter"], fit["jitter_capped"]) == (pytest.approx(0.2), False)  # ratios 0.8 and 1.2


def test_drift_compares_the_first_and_last_quarter_of_the_run(tmp_path):
    rows = [((CLEAR[0], target), [0, 1, 2], 0.4 if i < 4 else 0.8, "ok") for i, target in enumerate(TARGETS)]
    drift = analyse(write_cache(tmp_path / "a.jsonl", rows))["drift"]
    assert drift == {"n_frontiers": 3, "answers": 8, "first_quarter_mean_s": pytest.approx(0.4),
                     "last_quarter_mean_s": pytest.approx(0.8), "ratio": pytest.approx(2.0)}


def test_energy_per_answer_at_each_power_level(cache):
    energy = analyse(cache)["energy_wh"]
    assert set(energy) == {"7", "15", "25"}
    assert energy["15"]["3"] == pytest.approx(15 * 0.5 / 3600)
    assert energy["25"]["all"] == pytest.approx(25 * MEAN / 3600)


def test_repaired_replies_are_counted(cache):
    s = analyse(cache)
    assert s["outcomes"] == {"ok": 5, "bad_reply": 1}
    assert s["bad_reply_rate"] == pytest.approx(1 / 6)


def test_how_often_the_answer_follows_the_evidence(cache):
    s = analyse(cache)
    acc = Sim2DConfig().acc_clear
    clear, shared = s["evidence"]["clear"], s["evidence"]["shared"]
    assert (clear["answers"], clear["follows"], clear["rate"], clear["acc"]) == (2, 1, 0.5, 0.5)
    assert (clear["simulated"], clear["chance"]) == (pytest.approx(acc), pytest.approx(1 / 3))
    assert (shared["answers"], shared["follows"]) == (1, 1)
    assert shared["simulated"] == pytest.approx(acc + (1 / 3 - acc) * (2 / 3))
    nothing = s["no_evidence"]
    assert (nothing["answers"], nothing["picks_first"], nothing["chance"]) == (2, 2, pytest.approx(0.5))
    assert s["unparsed"] == 0


def test_a_tie_for_the_best_frontier_counts_either_choice(tmp_path):
    clear = analyse(write_cache(tmp_path / "a.jsonl", [(TIED, [1, 0, 2], 0.5, "ok")]))["evidence"]["clear"]
    acc = Sim2DConfig().acc_clear
    assert (clear["follows"], clear["chance"]) == (1, pytest.approx(2 / 3))
    assert clear["simulated"] == pytest.approx(acc + (1 - acc) / 2)  # a miss can still land on the tie
    assert clear["acc"] == 1.0  # the tie-corrected probability of choosing a best frontier


def test_acc_takes_the_lucky_misses_in_a_tie_out(tmp_path):
    rows = [(TIED, [1, 0, 2], 0.5, "ok"), ((TIED[0], "kettle"), [2, 0, 1], 0.5, "ok")]
    clear = analyse(write_cache(tmp_path / "a.jsonl", rows))["evidence"]["clear"]
    # 1 of 2 followed, but with a tie half of the misses land on a best frontier anyway:
    # follows = N acc + (N - N acc) / 2 gives acc = 0
    assert (clear["rate"], clear["acc"]) == (0.5, 0.0)


def test_repaired_replies_are_left_out_of_the_position_bias(tmp_path):
    rows = [(NOTHING_A, [1, 0], 0.4, "ok"), (NOTHING_B, [0, 1], 0.4, "bad_reply")]
    nothing = analyse(write_cache(tmp_path / "a.jsonl", rows))["no_evidence"]
    assert (nothing["answers"], nothing["picks_first"]) == (1, 0)


def test_position_bias_by_list_position(cache):
    bias = analyse(cache)["position_bias"]
    assert set(bias) == {"2", "3"} and (bias["2"]["chance"], bias["3"]["chance"]) == (0.5, pytest.approx(1 / 3))
    # no cue near any frontier: NOTHING_A and NOTHING_B, both answered with the nearest frontier
    no_cue = bias["2"]["no_cue"]
    assert no_cue["answers"] == 2
    assert [(c["position"], c["count"], c["rate"]) for c in no_cue["first_choice"]] == [(0, 2, 1.0), (1, 0, 0.0)]
    assert [c["ci"] for c in no_cue["first_choice"]] == [list(wilson(2, 2)), list(wilson(0, 2))]
    assert bias["3"]["no_cue"]["answers"] == 0
    assert all(math.isnan(c["rate"]) for c in bias["3"]["no_cue"]["first_choice"])
    # one clear cue: CLEAR (followed) and CLEAR_MISSED (not), both with the cue at position 0;
    # SHARED has no clear cue and REPAIRED is not a valid reply
    cue = bias["3"]["one_clear_cue"]
    assert cue["answers"] == 2
    assert [(c["position"], c["answers"], c["follows"]) for c in cue["by_position"]] == [(0, 2, 1), (1, 0, 0),
                                                                                         (2, 0, 0)]
    assert (cue["by_position"][0]["rate"], cue["by_position"][0]["ci"]) == (0.5, list(wilson(1, 2)))
    assert bias["2"]["one_clear_cue"]["answers"] == 0


def test_position_bias_counts_one_clear_cue_wherever_it_stands(tmp_path):
    far = ([Frontier((1, 1), 4, ["bed"]), Frontier((2, 2), 4, []), Frontier((3, 3), 4, ["fridge"])], "mug")
    rows = [(far, [2, 0, 1], 0.5, "ok"),
            ((far[0], "kettle"), [0, 1, 2], 0.5, "bad_reply"),  # a repaired reply is no choice
            (TIED, [0, 1, 2], 0.5, "ok"),  # two clear cues
            (SHARED, [1, 0, 2], 0.5, "ok")]  # no clear cue
    cue = analyse(write_cache(tmp_path / "a.jsonl", rows))["position_bias"]["3"]["one_clear_cue"]
    assert cue["answers"] == 1
    assert [(c["answers"], c["follows"]) for c in cue["by_position"]] == [(0, 0), (0, 0), (1, 1)]


def test_latency_of_each_recording_run_comes_from_the_run_log(tmp_path, cache):
    assert analyse(cache)["latency_by_run"] is None  # no run log
    rows = [((CLEAR[0], target), [0, 1, 2], 0.4 if i < 3 else 0.8, "ok") for i, target in enumerate(TARGETS)]
    rows.append((NOTHING_A, [0, 1], 0.6, "ok"))
    records = [answer(*row) for row in rows]
    for i, r in enumerate(records):
        r["recorded_at"] = f"2026-11-29T0{1 if i < 3 else 2}:{10 + i:02d}:00+00:00"
    path = tmp_path / "two_runs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "two_runs.runs.jsonl").write_text(
        json.dumps({"started_at": "2026-11-29T01:00:00+00:00", "finished_at": "2026-11-29T01:59:59+00:00",
                    "live_stats": {}}) + "\n"
        + json.dumps({"started_at": "2026-11-29T02:00:00+00:00", "finished_at": "2026-11-29T02:59:59+00:00",
                      "live_stats": {}}) + "\n")
    first, second = analyse(path)["latency_by_run"]
    assert (first["answers"], first["mean_s"], first["mean_by_frontiers_s"]) == (3, pytest.approx(0.4),
                                                                                 {"3": pytest.approx(0.4)})
    assert (second["answers"], second["mean_s"]) == (6, pytest.approx((0.8 * 5 + 0.6) / 6))
    assert second["mean_by_frontiers_s"] == {"2": pytest.approx(0.6), "3": pytest.approx(0.8)}


def assert_same_numbers(now, committed, where=""):
    """now == committed, except that floats need only agree to a relative 1e-9: a least-squares fit
    differs in its last digits between platforms (numpy's linear algebra), and the committed files
    were written on Windows."""
    if isinstance(committed, dict):
        assert isinstance(now, dict) and set(now) == set(committed), where
        for key in committed:
            assert_same_numbers(now[key], committed[key], f"{where}.{key}")
    elif isinstance(committed, list):
        assert isinstance(now, list) and len(now) == len(committed), where
        for index, (a, b) in enumerate(zip(now, committed)):
            assert_same_numbers(a, b, f"{where}[{index}]")
    elif isinstance(committed, float) and not isinstance(now, bool):
        assert now == pytest.approx(committed, rel=1e-9, abs=1e-12, nan_ok=True), where
    else:
        assert now == committed, where


def test_the_committed_recording_summary_is_reproduced_with_only_new_keys():
    # experiments/results/real_llm_small/_analysis holds the summary and sim settings the measured-LLM
    # runs used; analysing the committed cache must give every one of their numbers unchanged
    root = Path(rl.__file__).resolve().parents[1]
    results = root / "experiments" / "results" / "real_llm_small" / "_analysis"
    committed = json.loads((results / "recording_summary.json").read_text(encoding="utf-8"))
    summary = analyse(root / "data" / "llm_cache" / "llama3.2-3b.jsonl")
    now = json.loads(json.dumps(rl._json_safe({k: v for k, v in summary.items() if k != "rows"})))
    assert set(committed) <= set(now)
    assert set(now) - set(committed) <= {"position_bias", "latency_by_run"}
    for key in set(committed) - {"cache"}:  # the path was written on Windows
        assert_same_numbers(now[key], committed[key], key)
    sim = json.loads((results / "sim_overrides.json").read_text(encoding="utf-8"))
    assert_same_numbers(summary["sim_overrides"], sim, "sim_overrides")


def test_the_cache_readme_states_the_numbers_analyse_gives():
    root = Path(rl.__file__).resolve().parents[1]
    readme = (root / "data" / "llm_cache" / "README.md").read_text(encoding="utf-8")
    summary = analyse(root / "data" / "llm_cache" / "llama3.2-3b.jsonl")
    bias = summary["position_bias"]["3"]
    for p, label in enumerate(("0 (nearest)", "1", "2 (farthest)")):
        f, c = bias["no_cue"]["first_choice"][p], bias["one_clear_cue"]["by_position"][p]
        assert (f"| {label} | {f['count']}/{bias['no_cue']['answers']} = {f['rate']:.3f} "
                f"[{f['ci'][0]:.3f}, {f['ci'][1]:.3f}] | {c['follows']}/{c['answers']} = {c['rate']:.3f} "
                f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] |") in readme
    trial, main_run = summary["latency_by_run"]
    for run, words in ((trial, "averaged"), (main_run, "settings,")):
        assert (f"{words} {run['mean_s']:.3f} s ({run['mean_by_frontiers_s']['3']:.3f} s with 3 frontiers)"
                in " ".join(readme.split()))


@pytest.mark.parametrize("scene", [CLEAR, TIED, SHARED], ids=["clear", "tied", "shared"])
def test_the_simulated_rate_is_what_the_simulated_ranker_does(tmp_path, scene):
    frontiers, target = scene
    scores = frontier_scores(frontiers, target)
    best = [i for i, s in enumerate(scores) if s == max(scores)]
    ranker = SimulatedRanker.from_config(Sim2DConfig())
    ranker.rng = np.random.default_rng(0)
    draws = 10000
    measured = sum(ranker.rank(frontiers, target).ranking[0] in best for _ in range(draws)) / draws
    evidence = analyse(write_cache(tmp_path / "a.jsonl", [(scene, [0, 1, 2], 0.5, "ok")]))["evidence"]
    group = evidence["clear" if max(scores) >= 1 else "shared"]
    assert group["simulated"] == pytest.approx(measured, abs=0.02)


def test_other_models_are_compared_on_the_shared_questions_only(cache, tmp_path):
    unshared = ((NOTHING_A[0], "pillow"), [0, 1], 3.0, "ok")
    other = write_cache(tmp_path / "other.jsonl", [(CLEAR, [0, 2, 1], 0.9, "ok"), (SHARED, [2, 0, 1], 0.9, "ok"),
                                                   unshared], model="llama3.2:1b")
    (row,) = analyse(cache, compare=[other])["comparison"]
    assert (row["model"], row["answers"], row["shared"], row["top1_agree"]) == ("llama3.2:1b", 3, 2, 1)
    assert row["latency"]["all"]["mean_s"] == pytest.approx(0.9)  # the 3 s answer is not shared
    assert row["main_latency"]["all"]["mean_s"] == pytest.approx(0.5)
    assert (row["evidence"]["clear"]["follows"], row["main_evidence"]["clear"]["follows"]) == (1, 1)


def test_a_comparison_with_no_shared_question_is_an_error(cache, tmp_path):
    other = write_cache(tmp_path / "other.jsonl", [((NOTHING_A[0], "pillow"), [0, 1], 0.4, "ok")],
                        model="llama3.2:1b")
    with pytest.raises(ValueError, match="shares no question"):
        analyse(cache, compare=[other])


def test_coverage_counts_decision_points_and_distinct_questions(cache):
    seen = Question(build_prompt(*CLEAR), CLEAR[0], CLEAR[1], "", 3, count=3)
    unseen = Question("never asked", [], "mug", "", 2, count=1)
    assert analyse(cache, coverage={"random": [seen, unseen]})["coverage"]["random"] == {
        "decision_points": 4, "covered": pytest.approx(0.75), "distinct": 2,
        "distinct_covered": pytest.approx(0.5)}


def test_prompts_that_do_not_parse_still_count_for_latency(tmp_path):
    record_ = answer(CLEAR, [0, 1, 2], 0.5)
    record_["prompt"] = "a question in some other format"
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(record_) + "\n")
    s = analyse(path)
    assert (s["unparsed"], s["latency"]["all"]["count"], s["evidence"]["clear"]["answers"]) == (1, 1, 0)


def test_failed_queries_are_read_from_the_run_log(tmp_path, questions):
    path = tmp_path / "answers.jsonl"
    record(questions, fake_live(fail={3})[0], path, progress=None)
    record(questions, fake_live()[0], path, progress=None)
    failures = analyse(path)["failures"]
    queries = (len(questions) + 1) + (1 + 1)  # each run: a warm-up, then its questions
    assert (failures["runs"], failures["queries"], failures["errors"]) == (2, queries, 1)
    assert failures["rate"] == pytest.approx(1 / queries) and failures["kinds"] == {"timeout": 1}
    assert failures["timeout_s"] == 30.0
    assert analyse(write_cache(tmp_path / "b.jsonl", ROWS))["failures"] is None  # no run log


def test_no_answers_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no recorded answers"):
        analyse(tmp_path / "missing.jsonl")
    old = answer(CLEAR, [0, 1, 2], 0.5)
    old["prompt_version"] = "frontier-rank-v0"
    (tmp_path / "old.jsonl").write_text(json.dumps(old) + "\n")
    with pytest.raises(ValueError, match="1 from another prompt version"):
        analyse(tmp_path / "old.jsonl")


def test_suggested_sim_settings_match_the_measurements_and_load(cache):
    s = analyse(cache)
    overrides = suggest_sim(s, min_answers=1)
    assert overrides == {"llm_latency_base_s": pytest.approx(0.2),
                         "llm_latency_per_frontier_s": pytest.approx(0.1),
                         "llm_latency_jitter": pytest.approx(0.0),
                         "llm_call_wh": pytest.approx(15 * MEAN / 3600, rel=1e-3),
                         "acc_clear": pytest.approx(0.5)}
    Sim2DConfig.from_dict(overrides)
    # two clear answers are too few to set acc_clear by default (30 needed)
    assert s["sim_overrides"] == {k: v for k, v in overrides.items() if k != "acc_clear"}


def strict_json(path):
    def refuse(name):
        raise ValueError(f"{name} in {path.name}")
    return json.loads(path.read_text(), parse_constant=refuse)


def test_no_clear_cue_leaves_acc_clear_alone_and_the_report_stays_valid_json(tmp_path):
    rows = [(NOTHING_A, [0, 1], 0.4, "ok"), (NOTHING_B, [1, 0], 0.4, "ok")]
    summary = analyse(write_cache(tmp_path / "a.jsonl", rows))
    assert "acc_clear" not in suggest_sim(summary, min_answers=1)
    write_report(summary, tmp_path / "out")
    assert strict_json(tmp_path / "out" / "summary.json")["evidence"]["clear"]["rate"] is None


@pytest.mark.parametrize("field, value, message", [
    ("model", "qwen2.5:3b", "mixes models"),
    ("model_digest", "0" * 64, "mixes model digests"),
    ("inference_power_w", 25.0, "mixes inference powers"),
])
def test_a_cache_mixing_models_or_settings_is_refused(tmp_path, field, value, message):
    second = answer(SHARED, [1, 0, 2], 0.5)
    second[field] = value
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(answer(CLEAR, [0, 1, 2], 0.5)) + "\n" + json.dumps(second) + "\n")
    with pytest.raises(ValueError, match=message):
        analyse(path)


def test_report_files(cache, tmp_path):
    out = tmp_path / "report"
    paths = write_report(analyse(cache), out)
    assert sorted(p.name for p in paths) == ["answers.csv", "sim_overrides.json", "summary.json",
                                             "summary.md"]
    summary = strict_json(out / "summary.json")
    assert summary["answers"] == 6 and "rows" not in summary
    text = (out / "summary.md").read_text()
    for heading in ("Latency by number of frontiers", "Energy per answer", "Follows the evidence",
                    "Position bias", "Suggested sim2d settings"):
        assert heading in text
    assert "nearest first, so the last position is the farthest frontier shown" in text
    assert "| 2 | 0 (nearest) | 2/2 = 1.000 [0.342, 1.000] | 0/0 = - [-, -] | 0.500 |" in text
    assert "| 3 | 0 (nearest) | 0/0 = - [-, -] | 1/2 = 0.500 [0.095, 0.905] | 0.333 |" in text
    assert "| 3 | 2 (farthest) |" in text
    with open(out / "answers.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and rows[0]["follows"] == "1" and rows[3]["follows"] == ""
    assert Sim2DConfig.from_dict(json.loads((out / "sim_overrides.json").read_text()))


# ------------------------------------------------------------------ command line

def patch_live(monkeypatch, **server_options):
    servers = []

    def make_live(model, *, host, timeout_s, inference_power_w):
        options = dict(server_options)
        if servers:
            options.pop("interrupt_at", None)  # only the first run is interrupted
        server = FakeOllama(**options)
        servers.append(server)
        return LiveRanker(model, host=host, timeout_s=timeout_s, inference_power_w=inference_power_w,
                          opener=server, clock=server.clock)

    monkeypatch.setattr(rl, "make_live", make_live)
    return servers


def test_cli_questions_prints_the_counts(capsys, questions):
    assert main(["questions", "--episodes", "3"]) == 0
    assert f"distinct questions: {len(questions)}" in capsys.readouterr().out


def test_cli_record_survives_ctrl_c_then_analyses(tmp_path, monkeypatch, capsys, questions):
    patch_live(monkeypatch, interrupt_at=3)
    cache = tmp_path / "data" / "answers.jsonl"
    args = ["record", "--model", "llama3.2:3b", "--cache", str(cache), "--episodes", "3"]
    assert main(args) == 130
    assert "run the same command again" in capsys.readouterr().out
    assert len(cache.read_text().splitlines()) == 1
    assert main(args) == 0
    assert list(load_cache(cache)[0]) == [q.prompt for q in questions]
    runs = [json.loads(line) for line in cache.with_name("answers.runs.jsonl").read_text().splitlines()]
    assert [r["completed"] for r in runs] == [False, True]
    out = tmp_path / "results"
    assert main(["analyse", "--cache", str(cache), "--coverage-episodes", "2", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["coverage"]) == 6  # random and planner actions, three battery sizes
    assert "Suggested sim2d settings" in capsys.readouterr().out


def test_cli_record_without_ollama_says_what_to_do(tmp_path, monkeypatch, capsys):
    patch_live(monkeypatch, down=True)
    assert main(["record", "--model", "llama3.2:3b", "--cache", str(tmp_path / "a.jsonl"),
                 "--episodes", "1"]) == 2
    assert "ollama serve" in capsys.readouterr().err


def test_cli_analyse_without_answers_fails_cleanly(tmp_path, capsys):
    assert main(["analyse", "--cache", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "o")]) == 2
    assert "no recorded answers" in capsys.readouterr().err


def test_cli_analyse_checks_every_cache_before_the_slow_part(tmp_path, monkeypatch, capsys):
    def too_late(*args, **kwargs):
        raise AssertionError("coverage episodes ran before the caches were checked")

    monkeypatch.setattr(rl, "collect_questions", too_late)
    cache = write_cache(tmp_path / "answers.jsonl", ROWS)
    assert main(["analyse", "--cache", str(cache), "--compare", str(tmp_path / "missing.jsonl"),
                 "--out", str(tmp_path / "o")]) == 2
    assert "no recorded answers" in capsys.readouterr().err


def test_cli_record_reports_a_file_problem_without_a_traceback(tmp_path, monkeypatch, capsys):
    patch_live(monkeypatch)
    assert main(["record", "--model", "llama3.2:3b", "--cache", str(tmp_path), "--episodes", "1"]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_an_answer_stamped_at_a_runs_last_second_belongs_to_that_run(tmp_path):
    records = [answer((CLEAR[0], target), [0, 1, 2], 0.5) for target in TARGETS[:2]]
    records[0]["recorded_at"], records[1]["recorded_at"] = "2026-11-29T01:00:00+00:00", "2026-11-29T01:44:16+00:00"
    path = tmp_path / "a.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "a.runs.jsonl").write_text(json.dumps(
        {"started_at": "2026-11-29T01:00:00+00:00", "finished_at": "2026-11-29T01:44:16+00:00",
         "live_stats": {}}) + "\n")
    (run,) = analyse(path)["latency_by_run"]
    assert run["answers"] == 2


def test_the_coverage_check_uses_validation_episodes_never_the_recorded_training_ones(tmp_path, monkeypatch):
    splits = []

    def spy(episodes, *, split="train", **kwargs):
        splits.append(split)
        return []

    monkeypatch.setattr(rl, "collect_questions", spy)
    cache = write_cache(tmp_path / "answers.jsonl", ROWS)
    assert main(["analyse", "--cache", str(cache), "--coverage-episodes", "2", "--out", str(tmp_path / "o")]) == 0
    assert splits and set(splits) == {"valid"}
