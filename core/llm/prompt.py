"""Prompt building and reply parsing for the LLM frontier ranker.

This module fixes exactly what the LLM is told and what it must reply, so the
live ranker (core/llm/live.py) and the recorded ranker (core/llm/recorded.py)
use one controlled format.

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

parse_ranking() turns any reply into a full ranking. Missing indices are
appended in index order, so callers should pass the frontiers in the planner's
order of preference (best first). Then a bad reply falls back to the planner's
own choice, and StepInfo["llm_agreed"] is simply ranking[0] == 0.

The same state always gives the same prompt, so recorded answers can be
looked up by it. Change PROMPT_VERSION whenever the prompt text changes, so
answers recorded with an older prompt are never reused.

Pure Python, no ROS imports.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from core.types import Frontier

PROMPT_VERSION = "frontier-rank-v1"
NOTHING_SEEN = "nothing observed yet"

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEPARATORS = re.compile(r"[\s_.\-]+")
_INSTANCE_SUFFIX = re.compile(r"(?:(?:^|\s)[0-9]+)+$")
_INTEGER = re.compile(r"-?[0-9]+")
_JSON_DECODER = json.JSONDecoder()
_MAX_DECODE_ATTEMPTS = 200  # places tried inside text; a real reply has only a few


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


@dataclass(frozen=True)
class ParsedRanking:
    """Result of parsing an LLM reply.

    ranking:  always a full permutation of 0..n-1, best first.
    valid:    True only if the reply was exactly the requested JSON with a
              complete, correct ranking (used to report format compliance).
    problems: what was wrong with the reply, in the order found (empty if valid).
    """
    ranking: list[int]
    valid: bool
    problems: tuple[str, ...]


def fallback_ranking(n_frontiers: int) -> list[int]:
    """Index order, i.e. the planner's order when frontiers are passed best first."""
    return list(range(n_frontiers))


def _find_json(reply: str):
    """Return (decoded JSON value or None, True if there was other text around it).

    Inside other text, an object with a "ranking" key is preferred over a bare
    list, wherever it appears; only the first _MAX_DECODE_ATTEMPTS brackets are
    tried, so the time stays bounded. ValueError and RecursionError cover
    replies the json module cannot decode: nesting too deep, or an integer
    with more digits than Python converts.
    """
    text = reply.strip()
    try:
        return json.loads(text), False
    except (ValueError, RecursionError):
        pass
    first_list = None
    starts = [i for i, char in enumerate(text) if char in "{["][:_MAX_DECODE_ATTEMPTS]
    for start in starts:
        try:
            value, _ = _JSON_DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and "ranking" in value:
            return value, True
        if isinstance(value, list) and first_list is None:
            first_list = value
    return (first_list, True) if first_list is not None else (None, False)


def _as_index(item):
    """Return item as an int, or None if it is not a whole number."""
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item
    if isinstance(item, float) and item.is_integer():
        return int(item)
    if isinstance(item, str) and _INTEGER.fullmatch(item.strip()):
        try:
            return int(item.strip())
        except ValueError:  # more digits than Python converts
            return None
    return None


def _short(item, limit: int = 40) -> str:
    """repr(item), cut to limit characters, for problem messages and logs."""
    text = repr(item)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def parse_ranking(reply: str | None, n_frontiers: int) -> ParsedRanking:
    """Turn an LLM reply into a full ranking of n_frontiers frontiers.

    Never raises on a bad reply. Entries that are not whole numbers, are out of
    range or are repeated are dropped, and any index the reply left out is
    appended in index order.
    """
    if n_frontiers < 0:
        raise ValueError("n_frontiers must be >= 0")
    if n_frontiers == 0:
        return ParsedRanking([], True, ())

    problems: list[str] = []
    value, extra_text = _find_json(reply or "")
    if extra_text:
        problems.append("extra text around JSON")

    got_list = True
    if isinstance(value, dict):
        items = value.get("ranking")
        if not isinstance(items, list):
            problems.append("'ranking' is not a list")
            items, got_list = [], False
    elif isinstance(value, list):
        problems.append('bare list instead of {"ranking": [...]}')
        items = value
    else:
        problems.append("no JSON ranking found")
        items, got_list = [], False

    ranking: list[int] = []
    for item in items:
        index = _as_index(item)
        if index is None:
            problems.append(f"non-integer entry {_short(item)}")
        elif not 0 <= index < n_frontiers:
            problems.append(f"out-of-range index {_short(index)}")
        elif index in ranking:
            problems.append(f"duplicate index {index}")
        else:
            ranking.append(index)

    missing = [i for i in range(n_frontiers) if i not in ranking]
    if missing and got_list:
        problems.append(f"missing indices {missing}")
    ranking.extend(missing)

    return ParsedRanking(ranking, not problems, tuple(problems))
