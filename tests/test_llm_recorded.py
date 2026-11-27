"""Tests for core/llm/recorded.py (RecordedRanker and RecordingRanker).

No Ollama and no network: the live ranker is a real LiveRanker whose HTTP goes
through a fake opener, as in tests/test_llm_live.py.
"""
import json
import urllib.error

import pytest

from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.live import LiveRanker
from core.llm.prompt import PROMPT_VERSION, build_prompt
from core.llm.recorded import (RECORD_FIELDS, RecordedRanker, RecordingRanker, check_record,
                               load_cache)
from core.types import Frontier

KITCHEN = [Frontier((1, 1), 5, ["bed", "wardrobe"]), Frontier((2, 2), 6, ["sink", "fridge"])]
HALL = [Frontier((3, 3), 4, ["sofa"]), Frontier((4, 4), 4, []), Frontier((5, 5), 4, ["desk"])]
DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"


class FakeResponse:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode()

    def read(self, size=-1):
        return self.data if size is None or size < 0 else self.data[:size]

    def close(self):
        pass


class FakeOllama:
    """Stands in for urlopen. Each generate call takes `seconds` on the fake clock."""

    def __init__(self, replies, seconds=2.0, error=None):
        self.replies, self.seconds, self.error = list(replies), seconds, error
        self.now, self.generate_calls, self.tags_calls = 100.0, 0, 0

    def clock(self):
        return self.now

    def __call__(self, request, timeout=None):
        if request.full_url.endswith("/api/tags"):
            self.tags_calls += 1
            return FakeResponse({"models": [{"name": "llama3.2:3b", "digest": DIGEST}]})
        self.generate_calls += 1
        self.now += self.seconds
        if self.error is not None:
            raise self.error
        return FakeResponse({"response": self.replies.pop(0), "done": True})


def live(replies, seconds=2.0, error=None):
    server = FakeOllama(replies, seconds, error)
    return LiveRanker("llama3.2:3b", opener=server, clock=server.clock), server


def record_line(prompt, ranking, **changes):
    record = {"prompt_version": PROMPT_VERSION, "prompt": prompt, "n_frontiers": len(ranking),
              "ranking": ranking, "latency_s": 1.0, "energy_wh": 0.004, "outcome": "ok",
              "raw_reply": "", "model": "m", "model_digest": "", "temperature": 0.0, "seed": 0,
              "inference_power_w": 15.0, "map_key": "", "recorded_at": "2026-11-27T12:00:00+00:00"}
    record.update(changes)
    return json.dumps(record)


# ------------------------------------------------------------------ recording

def test_records_each_new_prompt_once_with_its_provenance(tmp_path):
    path = tmp_path / "answers.jsonl"
    ranker, server = live(['{"ranking": [1, 0]}', '{"ranking": [2, 0, 1]}'], seconds=1.5)
    recorder = RecordingRanker(ranker, path)

    first = recorder.rank(KITCHEN, "mug", "mug|bed,wardrobe|fridge,sink")
    again = recorder.rank(KITCHEN, "mug", "same prompt again")
    other = recorder.rank(HALL, "laptop")

    assert first == again == LLMAnswer([1, 0], 1.5, pytest.approx(15.0 * 1.5 / 3600))
    assert other.ranking == [2, 0, 1]
    assert server.generate_calls == 2 and server.tags_calls == 1
    assert recorder.stats == {"recorded": 2, "cached": 1, "not_recorded": 0, "skipped": 0}

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2 and all(set(line) == set(RECORD_FIELDS) for line in lines)
    kitchen = lines[0]
    assert kitchen["prompt"] == build_prompt(KITCHEN, "mug")
    assert kitchen["prompt_version"] == PROMPT_VERSION and kitchen["outcome"] == "ok"
    assert (kitchen["model"], kitchen["model_digest"]) == ("llama3.2:3b", DIGEST)
    assert (kitchen["temperature"], kitchen["seed"]) == (0.0, 0)
    assert kitchen["raw_reply"] == '{"ranking": [1, 0]}'
    assert kitchen["map_key"] == "mug|bed,wardrobe|fridge,sink"


def test_recording_resumes_from_an_existing_file(tmp_path):
    path = tmp_path / "answers.jsonl"
    RecordingRanker(live(['{"ranking": [1, 0]}'])[0], path).rank(KITCHEN, "mug")
    ranker, server = live(['{"ranking": [0, 2, 1]}'])
    recorder = RecordingRanker(ranker, path)

    assert recorder.rank(KITCHEN, "mug").ranking == [1, 0]  # from the file, no query
    assert recorder.rank(HALL, "laptop").ranking == [0, 2, 1]
    assert server.generate_calls == 1
    assert len(path.read_text().splitlines()) == 2  # appended, never rewritten


def test_failed_queries_are_returned_but_not_recorded(tmp_path):
    path = tmp_path / "answers.jsonl"
    ranker, _ = live([], error=urllib.error.URLError("connection refused"))
    recorder = RecordingRanker(ranker, path, model_digest=DIGEST)

    answer = recorder.rank(KITCHEN, "mug")

    assert answer.ranking == [0, 1] and answer.latency_s > 0  # the planner's order, time spent
    assert recorder.stats["not_recorded"] == 1 and not path.exists()


def test_repaired_replies_are_recorded_with_their_outcome(tmp_path):
    path = tmp_path / "answers.jsonl"
    recorder = RecordingRanker(live(['Sure: {"ranking": [1]}'])[0], path, model_digest=DIGEST)

    assert recorder.rank(KITCHEN, "mug").ranking == [1, 0]
    assert json.loads(path.read_text())["outcome"] == "bad_reply"


def test_recording_asks_nothing_for_fewer_than_two_frontiers(tmp_path):
    ranker, server = live([])
    recorder = RecordingRanker(ranker, tmp_path / "answers.jsonl")
    assert recorder.rank(KITCHEN[:1], "mug") == LLMAnswer([0], 0.0, 0.0)
    assert server.generate_calls == 0 and recorder.stats["skipped"] == 1


# ------------------------------------------------------------------ replay

@pytest.fixture
def recorded(tmp_path):
    path = tmp_path / "answers.jsonl"
    recorder = RecordingRanker(live(['{"ranking": [1, 0]}', '{"ranking": [2, 1, 0]}'],
                                    seconds=3.0)[0], path, model_digest=DIGEST)
    recorder.rank(KITCHEN, "mug")
    recorder.rank(HALL, "laptop")
    return path


def test_replays_the_recorded_answer_without_a_server(recorded):
    replay = RecordedRanker(recorded)
    assert isinstance(replay, FrontierRanker)
    assert replay.rank(KITCHEN, "mug") == LLMAnswer([1, 0], 3.0, pytest.approx(15.0 * 3 / 3600))
    assert replay.rank(HALL, "laptop").ranking == [2, 1, 0]
    assert replay.stats == {"hits": 2, "misses": 0, "skipped": 0}


def test_the_same_scene_finds_the_answer_whatever_the_label_order_or_coordinates(recorded):
    scene = [Frontier((40, 7), 99, ["Wardrobe_2", "bed"]), Frontier((9, 9), 1, ["fridge", "sink"])]
    assert RecordedRanker(recorded).rank(scene, "Mug").ranking == [1, 0]


def test_a_miss_uses_the_planner_order_at_the_cost_of_answers_of_that_size(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line("p2", [1, 0], latency_s=1.0, energy_wh=0.001) + "\n"
                    + record_line("p3", [0, 1, 2], latency_s=3.0, energy_wh=0.003) + "\n")
    replay = RecordedRanker(path)
    unseen = [Frontier((1, 1), 5, ["oven"]), Frontier((2, 2), 5, ["bath"])]
    assert replay.rank(unseen, "mug", "mug|oven|bath") == LLMAnswer([0, 1], 1.0, 0.001)
    assert replay.stats["misses"] == 1


def test_a_miss_with_no_answer_of_that_size_uses_the_mean_of_all(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line("p2", [1, 0], latency_s=1.0, energy_wh=0.001) + "\n"
                    + record_line("p3", [0, 1, 2], latency_s=3.0, energy_wh=0.003) + "\n")
    four = [Frontier((i, i), 1, [f"room{i}"]) for i in range(4)]
    answer = RecordedRanker(path).rank(four, "mug")
    assert answer == LLMAnswer([0, 1, 2, 3], 2.0, pytest.approx(0.002))


def test_a_miss_can_be_an_error(recorded):
    with pytest.raises(KeyError):
        RecordedRanker(recorded, on_miss="error").rank(HALL[:2], "mug")


def test_an_empty_or_missing_cache_misses_at_no_cost(tmp_path):
    replay = RecordedRanker(tmp_path / "missing.jsonl")
    assert replay.rank(KITCHEN, "mug") == LLMAnswer([0, 1], 0.0, 0.0)


def test_fewer_than_two_frontiers_need_no_answer(recorded):
    replay = RecordedRanker(recorded, on_miss="error")
    assert replay.rank([], "mug") == LLMAnswer([], 0.0, 0.0)
    assert replay.rank(KITCHEN[:1], "mug") == LLMAnswer([0], 0.0, 0.0)
    assert replay.stats["skipped"] == 2


@pytest.mark.parametrize("ranker_cls", [RecordedRanker, RecordingRanker])
def test_an_empty_target_is_a_programming_error(tmp_path, ranker_cls):
    path = tmp_path / "answers.jsonl"
    ranker = RecordedRanker(path) if ranker_cls is RecordedRanker else RecordingRanker(
        live([])[0], path)
    with pytest.raises(ValueError):
        ranker.rank(KITCHEN, " ")


# ------------------------------------------------------------------ cache file

def test_answers_from_another_prompt_version_are_never_used(tmp_path):
    path = tmp_path / "answers.jsonl"
    prompt = build_prompt(KITCHEN, "mug")
    path.write_text(record_line(prompt, [1, 0], prompt_version="frontier-rank-v0") + "\n")
    replay = RecordedRanker(path)
    assert replay.counts["other_version"] == 1
    assert replay.rank(KITCHEN, "mug").ranking == [0, 1] and replay.stats["misses"] == 1


def test_a_repeated_prompt_keeps_the_first_answer(tmp_path):
    path = tmp_path / "answers.jsonl"
    prompt = build_prompt(KITCHEN, "mug")
    path.write_text(record_line(prompt, [1, 0]) + "\n\n" + record_line(prompt, [0, 1]) + "\n")
    records, counts = load_cache(path)
    assert records[prompt]["ranking"] == [1, 0] and counts["duplicates"] == 1


@pytest.mark.parametrize("line", [
    "not json",
    "[1, 2]",
    record_line("p", [1, 1]),
    record_line("p", [1, True]),
    record_line("p", [0]),
    record_line("p", [1, 0], latency_s=-1.0),
    record_line("p", [1, 0], energy_wh=float("nan")),
    record_line("", [1, 0]),
    json.dumps({"prompt": "p", "ranking": [1, 0]}),
])
def test_a_damaged_cache_line_is_reported_with_its_line_number(tmp_path, line):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line("fine", [0, 1]) + "\n" + line + "\n")
    with pytest.raises(ValueError, match="line 2"):
        RecordedRanker(path)


def test_check_record_accepts_a_recorded_line():
    check_record(json.loads(record_line("p", [2, 0, 1])))


def test_rejects_an_unknown_miss_policy(tmp_path):
    with pytest.raises(ValueError):
        RecordedRanker(tmp_path / "answers.jsonl", on_miss="ignore")
