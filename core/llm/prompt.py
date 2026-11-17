"""Prompt building for the LLM frontier ranker.

This module fixes exactly what the LLM is told, so the live ranker
(core/llm/live.py) and the recorded ranker (core/llm/recorded.py) use one
controlled format.

What the LLM receives, and nothing else:
  * the name of the target object;
  * for each candidate frontier, the names of the objects the robot has already
    observed near it (Frontier.nearby_objects).

What the LLM never receives:
  * the target's true location, or any object the robot has not observed;
  * frontier coordinates or sizes. Geometry is the planner's job, and raw
    coordinates give a language model no basis for semantic reasoning.

What the LLM must return: JSON of the form {"ranking": [2, 0, 1]}, listing
every frontier index exactly once, most promising first.

The same state always gives the same prompt, so recorded answers can be
looked up by it. Change PROMPT_VERSION whenever the prompt text changes, so
answers recorded with an older prompt are never reused.

Pure Python, no ROS imports.
"""
from __future__ import annotations

import re

from core.types import Frontier

PROMPT_VERSION = "frontier-rank-v1"
NOTHING_SEEN = "nothing observed yet"

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEPARATORS = re.compile(r"[\s_.\-]+")
_INSTANCE_SUFFIX = re.compile(r"(?:(?:^|\s)[0-9]+)+$")


def normalise_label(label: str) -> str:
    """Turn a simulator object name into plain lower-case words.

    "Coffee_Mug_2" -> "coffee mug", "KitchenTable" -> "kitchen table",
    "TVStand" -> "tv stand". Splits camel case, turns underscores, dots,
    hyphens and whitespace into single spaces, and drops trailing instance
    numbers. Returns "" if nothing is left (e.g. for "_3").
    """
    if not isinstance(label, str):
        raise TypeError(f"object label must be a str, got {type(label).__name__}")
    words = _SEPARATORS.sub(" ", _CAMEL_BOUNDARY.sub(" ", label)).strip().lower()
    return _INSTANCE_SUFFIX.sub("", words).strip()


def observed_objects(frontier: Frontier) -> list[str]:
    """Plain names of the objects seen near a frontier, sorted and de-duplicated.

    Sorting makes the prompt independent of the order the labels arrive in
    (for example from a set), so recorded answers are found again.
    """
    names = {normalise_label(obj) for obj in frontier.nearby_objects}
    names.discard("")
    return sorted(names)


def build_prompt(frontiers: list[Frontier], target_object: str) -> str:
    """Build the ranking prompt for the given frontiers and target object."""
    target = normalise_label(target_object)
    if not target:
        raise ValueError("target_object is empty")
    if not frontiers:
        raise ValueError("need at least one frontier to rank")

    n = len(frontiers)
    plural = "s" if n != 1 else ""
    lines = [
        "A mobile robot is searching an unknown indoor building for one object.",
        f"Target object: {target}",
        "",
        "Candidate frontiers (edges between mapped and unexplored space), with the "
        "objects the robot has already seen near each one:",
    ]
    for index, frontier in enumerate(frontiers):
        seen = observed_objects(frontier)
        lines.append(f"{index}: {', '.join(seen) if seen else NOTHING_SEEN}")
    lines += [
        "",
        f"Rank all {n} frontier{plural} from most to least likely to lead to the "
        "target object, using common sense about where such objects are usually found.",
        'Reply with JSON only, in exactly this form: {"ranking": [...]}, '
        f"listing every number from 0 to {n - 1} exactly once, best first.",
    ]
    return "\n".join(lines)
