"""Tests for core/llm: the frontier-ranking prompt and the reply parser."""
import importlib
import itertools
import random

import pytest

from core.llm.prompt import (NOTHING_SEEN, ParsedRanking, build_prompt, fallback_ranking,
                             normalise_label, observed_objects, parse_ranking)
from core.types import Frontier


def test_module_imports():
    importlib.import_module("core.llm.recorded")


def frontier(*objects, centroid=(0, 0), size=10):
    return Frontier(centroid=centroid, size=size, nearby_objects=list(objects))


# ------------------------------------------------------------------ labels

@pytest.mark.parametrize("raw, expected", [
    ("Coffee_Mug_2", "coffee mug"),
    ("KitchenTable", "kitchen table"),
    ("TVStand", "tv stand"),
    ("kitchen-table", "kitchen table"),
    ("chair.001", "chair"),
    ("  TV  ", "tv"),
    ("sofa 1 2", "sofa"),
    ("_3", ""),
    ("", ""),
])
def test_normalise_label(raw, expected):
    assert normalise_label(raw) == expected


def test_normalise_label_rejects_non_strings():
    with pytest.raises(TypeError):
        normalise_label(None)


def test_observed_objects_are_sorted_unique_and_plain():
    f = frontier("Sink", "fridge", "Fridge_2", "_1", "kitchen-table")
    assert observed_objects(f) == ["fridge", "kitchen table", "sink"]


# ------------------------------------------------------------------ prompt

def test_prompt_lists_every_frontier_in_order():
    prompt = build_prompt([frontier("Bed", "Wardrobe"), frontier(), frontier("Sink")], "Mug")
    lines = prompt.splitlines()
    assert "Target object: mug" in lines
    assert "0: bed, wardrobe" in lines
    assert f"1: {NOTHING_SEEN}" in lines
    assert "2: sink" in lines
    assert "Rank all 3 frontiers" in prompt
    assert "from 0 to 2 exactly once" in prompt
    assert '{"ranking": [...]}' in prompt


def test_prompt_with_one_frontier():
    prompt = build_prompt([frontier("sofa")], "remote")
    assert "Rank all 1 frontier from" in prompt
    assert "from 0 to 0 exactly once" in prompt


def test_prompt_gives_no_geometry():
    prompt = build_prompt([frontier("sofa", centroid=(37, 91), size=123)], "remote")
    for number in ("37", "91", "123"):
        assert number not in prompt


def test_prompt_is_deterministic_and_ignores_label_order():
    a = build_prompt([frontier("sink", "fridge"), frontier("bed")], "mug")
    b = build_prompt([frontier("Fridge", "sink", "fridge_2"), frontier("Bed")], "Mug")
    assert a == b


def test_target_appears_only_on_its_own_line():
    prompt = build_prompt([frontier("sink"), frontier("bed")], "Coffee_Mug")
    assert [line for line in prompt.splitlines() if "coffee mug" in line] == [
        "Target object: coffee mug"]


@pytest.mark.parametrize("frontiers, target", [([], "mug"), ([frontier()], "  "),
                                               ([frontier()], "_1")])
def test_prompt_rejects_bad_input(frontiers, target):
    with pytest.raises(ValueError):
        build_prompt(frontiers, target)


# ------------------------------------------------------------------ parser

def test_parse_valid_reply():
    assert parse_ranking('{"ranking": [2, 0, 1]}', 3) == ParsedRanking([2, 0, 1], True, ())


def test_parse_json_inside_text_or_code_fence():
    for reply in ('Sure! {"ranking": [1, 0]} Hope this helps.',
                  '```json\n{"ranking": [1, 0]}\n```'):
        parsed = parse_ranking(reply, 2)
        assert parsed.ranking == [1, 0]
        assert not parsed.valid
        assert parsed.problems == ("extra text around JSON",)


@pytest.mark.parametrize("reply", [None, "", "frontier 2 looks best", '{"answer": 2}',
                                   "42", '{"ranking": "2,0,1"}'])
def test_parse_falls_back_to_planner_order(reply):
    parsed = parse_ranking(reply, 3)
    assert parsed.ranking == fallback_ranking(3) == [0, 1, 2]
    assert not parsed.valid
    assert parsed.problems


def test_parse_repairs_out_of_range_duplicate_and_missing():
    parsed = parse_ranking('{"ranking": [2, 7, 2, -1]}', 4)
    assert parsed.ranking == [2, 0, 1, 3]
    assert not parsed.valid
    assert parsed.problems == ("out-of-range index 7", "duplicate index 2",
                               "out-of-range index -1", "missing indices [0, 1, 3]")


def test_parse_empty_ranking_is_not_valid():
    parsed = parse_ranking('{"ranking": []}', 2)
    assert parsed.ranking == [0, 1]
    assert parsed.problems == ("missing indices [0, 1]",)


def test_parse_accepts_whole_numbers_in_other_forms():
    parsed = parse_ranking('{"ranking": ["2", 0.0, " 1 "]}', 3)
    assert parsed.ranking == [2, 0, 1]
    assert parsed.valid


@pytest.mark.parametrize("entry", ["true", "1.5", '"one"', "null", r'"\u00b2"'])
def test_parse_drops_non_integer_entries(entry):
    parsed = parse_ranking(f'{{"ranking": [{entry}, 1, 0]}}', 2)
    assert parsed.ranking == [1, 0]
    assert not parsed.valid
    assert parsed.problems[0].startswith("non-integer entry")


def test_parse_bare_list():
    parsed = parse_ranking("[1, 0, 2]", 3)
    assert parsed.ranking == [1, 0, 2]
    assert parsed.problems == ('bare list instead of {"ranking": [...]}',)


def test_parse_always_returns_a_permutation():
    rng = random.Random(0)
    pieces = ["0", "1", "2", "3", "9", "-2", "true", '"x"', "1.0", "2.5", "null"]
    for n in range(1, 5):
        for _ in range(200):
            items = ", ".join(rng.choice(pieces) for _ in range(rng.randint(0, 6)))
            reply = rng.choice([f'{{"ranking": [{items}]}}', f"[{items}]",
                                f'text {{"ranking": [{items}]}}', items])
            parsed = parse_ranking(reply, n)
            assert sorted(parsed.ranking) == list(range(n)), reply
            assert parsed.valid == (not parsed.problems)


@pytest.mark.parametrize("reply", [
    "[" * 5000,                                          # nested deeper than json allows
    '{"ranking": [' + "9" * 5000 + ", 0]}",              # an integer too long to convert
    'Answer: {"ranking": [' + "9" * 5000 + ", 0]}",
    '{"ranking": ["' + "9" * 5000 + '", 0]}',            # the same as a string entry
])
def test_parse_never_raises_on_pathological_replies(reply):
    parsed = parse_ranking(reply, 2)
    assert sorted(parsed.ranking) == [0, 1]
    assert not parsed.valid


def test_parse_prefers_the_requested_object_over_an_earlier_list():
    parsed = parse_ranking('I compared [1, 2] and chose {"ranking": [2, 0, 1]}', 3)
    assert parsed.ranking == [2, 0, 1]
    assert parsed.problems == ("extra text around JSON",)


def test_parse_keeps_problem_messages_short():
    parsed = parse_ranking('{"ranking": ["' + "x" * 1000 + '", ' + "7" * 300 + ", 1, 0]}", 2)
    assert parsed.ranking == [1, 0]
    assert len(parsed.problems) == 2 and max(len(p) for p in parsed.problems) <= 80


def test_parse_every_exact_permutation_is_valid():
    for perm in itertools.permutations(range(4)):
        parsed = parse_ranking(f'{{"ranking": {list(perm)}}}', 4)
        assert parsed == ParsedRanking(list(perm), True, ())


def test_parse_with_no_frontiers():
    assert parse_ranking("anything", 0) == ParsedRanking([], True, ())
    with pytest.raises(ValueError):
        parse_ranking("[]", -1)
