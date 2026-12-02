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
NEW_BUILD = "0" * 64


class FakeResponse:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode()

    def read(self, size=-1):
        return self.data if size is None or size < 0 else self.data[:size]

    def close(self):
        pass


class FakeOllama:
    """Stands in for urlopen. Each generate call takes `seconds` on the fake clock.

    digest is what /api/tags reports for llama3.2:3b; None makes /api/tags fail."""

    def __init__(self, replies, seconds=2.0, error=None, digest=DIGEST):
        self.replies, self.seconds, self.error, self.digest = list(replies), seconds, error, digest
        self.now, self.generate_calls, self.tags_calls = 100.0, 0, 0

    def clock(self):
        return self.now

    def __call__(self, request, timeout=None):
        if request.full_url.endswith("/api/tags"):
            self.tags_calls += 1
            if self.digest is None:
                raise urllib.error.URLError("connection reset")
            return FakeResponse({"models": [{"name": "llama3.2:3b", "digest": self.digest}]})
        self.generate_calls += 1
        self.now += self.seconds
        if self.error is not None:
            raise self.error
        return FakeResponse({"response": self.replies.pop(0), "done": True})


def live(replies, seconds=2.0, error=None, digest=DIGEST, model="llama3.2:3b", power=15.0, seed=0):
    server = FakeOllama(replies, seconds, error, digest)
    ranker = LiveRanker(model, seed=seed, inference_power_w=power, opener=server, clock=server.clock)
    return ranker, server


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


@pytest.mark.parametrize("model, power, seed, message", [
    ("llama3.2:1b", 15.0, 0, "model 'llama3.2:3b', not 'llama3.2:1b'"),  # another model's file
    ("llama3.2:3b", 25.0, 0, "inference power 15.0, not 25.0"),
    ("llama3.2:3b", 15.0, 7, "seed 0, not 7"),
])
def test_recording_never_mixes_another_model_or_setting_into_a_cache(tmp_path, model, power, seed, message):
    path = tmp_path / "answers.jsonl"
    RecordingRanker(live(['{"ranking": [1, 0]}'])[0], path).rank(KITCHEN, "mug")
    ranker, server = live(['{"ranking": [2, 0, 1]}'], model=model, power=power, seed=seed)
    with pytest.raises(ValueError, match=message):
        RecordingRanker(ranker, path)
    assert len(path.read_text().splitlines()) == 1


def test_recording_never_mixes_a_temperature_or_a_setting_changed_mid_run(tmp_path):
    path = tmp_path / "answers.jsonl"
    ranker, server = live(['{"ranking": [1, 0]}', '{"ranking": [2, 0, 1]}'])
    recorder = RecordingRanker(ranker, path)
    recorder.rank(KITCHEN, "mug")
    ranker.inference_power_w = 25.0  # changed after the recorder was made
    with pytest.raises(ValueError, match="inference power 15.0, not 25.0"):
        recorder.rank(HALL, "laptop")
    assert server.generate_calls == 1 and len(path.read_text().splitlines()) == 1
    other, _ = live([])
    other.temperature = 0.7
    with pytest.raises(ValueError, match="temperature 0.0, not 0.7"):
        RecordingRanker(other, path)


def test_recording_never_mixes_another_build_of_the_model_into_a_cache(tmp_path):
    path = tmp_path / "answers.jsonl"
    RecordingRanker(live(['{"ranking": [1, 0]}'])[0], path).rank(KITCHEN, "mug")
    ranker, server = live(['{"ranking": [2, 0, 1]}'], digest=NEW_BUILD)  # the model was pulled again
    recorder = RecordingRanker(ranker, path)

    assert recorder.rank(KITCHEN, "mug").ranking == [1, 0]  # reading old answers is fine
    with pytest.raises(ValueError, match="another build of llama3.2:3b"):
        recorder.rank(HALL, "laptop")
    assert server.generate_calls == 0 and len(path.read_text().splitlines()) == 1


@pytest.mark.parametrize("earlier", [False, True], ids=["new file", "file with answers"])
def test_nothing_is_recorded_without_a_known_model_digest(tmp_path, earlier):
    path = tmp_path / "answers.jsonl"
    if earlier:
        RecordingRanker(live(['{"ranking": [1, 0]}'])[0], path).rank(KITCHEN, "mug")
    before = path.read_text() if earlier else None
    ranker, server = live(['{"ranking": [2, 0, 1]}'], digest=None)  # /api/tags is not answering
    recorder = RecordingRanker(ranker, path)
    with pytest.raises(ValueError, match="no model digest is known"):
        recorder.rank(HALL, "laptop")
    assert server.generate_calls == 0
    assert (path.read_text() == before) if earlier else (not path.exists())
    server.digest = DIGEST  # the server answers again: the same recorder carries on
    assert recorder.rank(HALL, "laptop").ranking == [2, 0, 1]
    assert server.tags_calls == 2 and json.loads(path.read_text().splitlines()[-1])["model_digest"] == DIGEST


def test_answers_saved_without_a_digest_are_never_extended(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line(build_prompt(KITCHEN, "mug"), [1, 0], model="llama3.2:3b") + "\n")
    ranker, server = live(['{"ranking": [2, 0, 1]}'])
    with pytest.raises(ValueError, match="have no model digest"):
        RecordingRanker(ranker, path).rank(HALL, "laptop")
    assert server.generate_calls == 0 and len(path.read_text().splitlines()) == 1


def test_a_given_digest_needs_no_lookup(tmp_path):
    path = tmp_path / "answers.jsonl"
    ranker, server = live(['{"ranking": [1, 0]}'])
    RecordingRanker(ranker, path, model_digest=DIGEST).rank(KITCHEN, "mug")
    assert server.tags_calls == 0 and json.loads(path.read_text())["model_digest"] == DIGEST


def test_an_empty_given_digest_counts_as_unknown(tmp_path):
    path = tmp_path / "answers.jsonl"
    ranker, server = live(['{"ranking": [1, 0]}'])
    RecordingRanker(ranker, path, model_digest="").rank(KITCHEN, "mug")
    assert server.tags_calls == 1 and json.loads(path.read_text())["model_digest"] == DIGEST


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


def test_a_replay_says_which_model_and_settings_it_holds_and_how_often_it_misses(recorded):
    replay = RecordedRanker(recorded)
    assert replay.setup == {"model": "llama3.2:3b", "model_digest": DIGEST, "temperature": 0.0, "seed": 0,
                            "inference_power_w": 15.0}
    assert replay.miss_rate == 0.0
    replay.rank(KITCHEN, "mug")
    replay.rank(HALL[:2], "laptop")  # never recorded
    replay.rank(KITCHEN[:1], "mug")  # one frontier: nothing to ask, not a miss
    assert replay.miss_rate == 0.5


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


def test_a_missing_cache_file_is_an_error_not_free_answers(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.jsonl.*free"):
        RecordedRanker(tmp_path / "missing.jsonl")  # a typo in the path must never mean free LLM calls
    with pytest.raises(ValueError, match="cache_path is empty"):
        RecordedRanker("")  # the ROS node's default cache_path
    with pytest.raises(IsADirectoryError, match="folder"):
        RecordedRanker(tmp_path)


@pytest.mark.parametrize("content, message", [
    ("", "no answers for prompt version"),
    ("\n\n", "no answers for prompt version"),
    (record_line("p", [1, 0], prompt_version="frontier-rank-v0") + "\n", "1 recorded with another prompt version"),
])
def test_a_cache_without_usable_answers_is_an_error(tmp_path, content, message):
    path = tmp_path / "answers.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        RecordedRanker(path)


def test_fewer_than_two_frontiers_need_no_answer(recorded):
    replay = RecordedRanker(recorded, on_miss="error")
    assert replay.rank([], "mug") == LLMAnswer([], 0.0, 0.0)
    assert replay.rank(KITCHEN[:1], "mug") == LLMAnswer([0], 0.0, 0.0)
    assert replay.stats["skipped"] == 2


@pytest.mark.parametrize("ranker_cls", [RecordedRanker, RecordingRanker])
def test_an_empty_target_is_a_programming_error(recorded, ranker_cls):
    ranker = RecordedRanker(recorded) if ranker_cls is RecordedRanker else RecordingRanker(
        live([])[0], recorded)
    with pytest.raises(ValueError):
        ranker.rank(KITCHEN, " ")


# ------------------------------------------------------------------ cache file

def test_answers_from_another_prompt_version_are_never_used(tmp_path):
    path = tmp_path / "answers.jsonl"
    prompt = build_prompt(KITCHEN, "mug")
    path.write_text(record_line(prompt, [1, 0], prompt_version="frontier-rank-v0") + "\n"
                    + record_line("another question", [0, 1]) + "\n")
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


@pytest.mark.parametrize("field, value, label", [
    ("model", "qwen2.5:3b", "models"),
    ("model_digest", NEW_BUILD, "model digests"),
    ("temperature", 0.7, "temperatures"),
    ("seed", 1, "seeds"),
    ("inference_power_w", 25.0, "inference powers"),
])
def test_a_cache_mixing_models_or_settings_is_refused(tmp_path, field, value, label):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line("p1", [1, 0]) + "\n" + record_line("p2", [0, 1], **{field: value}) + "\n")
    with pytest.raises(ValueError, match=f"line 2: mixes {label}"):
        load_cache(path)
    with pytest.raises(ValueError, match=f"mixes {label}"):
        RecordedRanker(path)


def test_answers_of_an_old_prompt_version_never_count_as_mixing(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(record_line("old", [1, 0], prompt_version="frontier-rank-v0", model="other") + "\n"
                    + record_line("new", [0, 1]) + "\n")
    records, counts = load_cache(path)
    assert list(records) == ["new"] and counts["other_version"] == 1


def test_check_record_accepts_a_recorded_line():
    check_record(json.loads(record_line("p", [2, 0, 1])))


@pytest.mark.parametrize("changes, field", [
    ({"model": ""}, "model is empty"),
    ({"model_digest": None}, "model_digest must be a string"),
    ({"seed": None}, "seed must be an integer"),
    ({"seed": True}, "seed must be an integer"),
    ({"temperature": "0"}, "temperature must be"),
    ({"inference_power_w": float("nan")}, "inference_power_w must be"),
    ({"inference_power_w": -1.0}, "inference_power_w must be"),
])
def test_check_record_refuses_a_bad_model_or_setting(changes, field):
    with pytest.raises(ValueError, match=field):
        check_record(json.loads(record_line("p", [1, 0], **changes)))


def test_rejects_an_unknown_miss_policy(tmp_path):
    with pytest.raises(ValueError):
        RecordedRanker(tmp_path / "answers.jsonl", on_miss="ignore")
