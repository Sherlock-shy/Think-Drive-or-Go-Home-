"""Tests for core/llm: the frontier-ranking prompt."""
import importlib

import pytest

from core.llm.prompt import NOTHING_SEEN, build_prompt, normalise_label, observed_objects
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
