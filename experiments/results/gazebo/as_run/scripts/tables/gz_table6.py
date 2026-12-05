"""Tables of the Gazebo runs in the 10 new buildings, all three battery sizes (5 Dec, written by Claude).

    python gz_table6.py     reads ../buildings/<label>/, writes ../buildings/building_runs_all.csv and building_summary_all.md
A label is <robot>_b<building>_<size>_r<round>, for example b_b1003_medium_r1. The rules for what counts are in
REPORT_NOTES.md, section 4 ("Gazebo in 10 other buildings" and "Gazebo in the 10 buildings with the medium and large
battery"): every run that started counts, a run the run script stopped is a failure, and only "success" is a success.
Intervals (95%): small battery (4 rounds per building): the buildings drawn again at random (10,000 times), because runs
in the same building are not independent, as in gz_table5.py; medium and large (one run per building): Wilson.
2D columns: the saved per-building results of the 2D simulator on the same test maps 1000-1009. Robot a's own policy in 2D
is never asking; robot b's network was scored in final_recipe/_analysis/eval_fresh3000.json, robot c's in
gazebo_runs/robot_c_2d/eval_robot_c_1000.json (added after the plan, see REPORT_NOTES).
"""
import csv
import json
import math
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

GR = Path(__file__).resolve().parents[1]
B = GR / "buildings"
REPO = GR.parents[2]
ROBOT = {"a": "Rule (never asks)", "b": "DQN + stand-in LLM", "c": "DQN + live LLM"}
SIZES = {"small": 1.1, "medium": 1.55, "large": 2.4}
PLANNED = {"small": 120, "medium": 30, "large": 30}
MAPS = range(1000, 1010)

saved = {e["label"]: [bool(v) for v in e["per_map_success"][:10]] for e in
         json.load(open(REPO / "experiments/results/final_recipe/_analysis/eval_fresh3000.json", encoding="utf-8"))}
assert all(e["first_map"] == 1000 for e in json.load(open(REPO / "experiments/results/final_recipe/_analysis/eval_fresh3000.json", encoding="utf-8")))
c2d = {e["label"]: [bool(v) for v in e["per_map_success"]] for e in
       json.load(open(GR / "robot_c_2d/eval_robot_c_1000.json", encoding="utf-8"))}
B_NET = {"small": "small_full_seed3@sel", "medium": "medium_full_seed4@sel", "large": "large_full_seed1@sel"}
TWO_D = {s: {"a": saved[f"{s}:NeverAsk"], "b": saved[B_NET[s]], "c": c2d[f"c_{s}"], "rule": saved[f"{s}:AskWhenClear"]}
         for s in SIZES}

rows, bad = [], []
for f in sorted(p for p in B.iterdir() if re.fullmatch(r"[abc]_b10\d\d_(small|medium|large)_r\d", p.name)):
    robot, building, size, rnd = re.fullmatch(r"([abc])_b(\d+)_(\w+)_r(\d)", f.name).groups()
    cap = SIZES[size]

    def text(name):
        return (f / name).read_text(encoding="utf-8", errors="replace") if (f / name).exists() else ""
    prog, log = text("progress.txt"), text("tdgh_nodes.log")
    why = (re.findall(r"stopped at [\d:]+: (.+)", prog) or ["?"])[-1]
    off = [float(x) for x in re.findall(r"off by ([\d.]+) m", prog)]
    row = {"run": f.name, "robot": robot, "building": int(building), "size": size, "round": int(rnd)}
    if (f / "gazebo_episodes.csv").exists():
        data = list(csv.DictReader(open(f / "gazebo_episodes.csv", encoding="utf-8")))
        r = data[-1]
        if len(data) != 1:
            bad.append(f"{f.name}: {len(data)} result rows")
        if abs(float(r["battery_capacity_wh"]) - cap) > 1e-6:
            bad.append(f"{f.name}: battery {r['battery_capacity_wh']} Wh, expected {cap}")
        row.update(outcome=r["outcome"], success=int(r["success"] == "True"), target=r["target_object"], decisions=int(r["decisions"]),
                   llm_questions=int(r["llm_queries"]), time_s=round(float(r["duration_s"]), 1),
                   found_after_s=round(float(r["time_to_target_s"]), 1) if r["time_to_target_s"] else "",
                   battery_left_pct=round(100 * float(r["battery_left_wh"]) / cap, 1), shield_interventions=int(r["shield_interventions"]),
                   llm_answers=int(r["llm_answers"]), llm_mean_s=r["mean_llm_latency_s"], llm_max_s=r["max_llm_latency_s"])
    else:
        kind = "lost" if why.startswith("position lost") else "stuck" if why.startswith("no new decision") else "no result"
        row.update(outcome=kind, success=0)
        bad.append(f"{f.name}: no result row, stopped by the run script ({why}); counted as a failure")
    row.update(max_position_error_m=max(off) if off else "", no_path=log.count("A* found no path"), llm_failed=log.count("LLM query failed"),
               stopped_because=why)
    rows.append(row)
if not rows:
    sys.exit("no runs yet")

cols = list(dict.fromkeys(c for r in rows for c in r))
with open(B / "building_runs_all.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


def some(size, robot, building=None):
    return [r for r in rows if r["size"] == size and r["robot"] == robot and building in (None, r["building"])]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def interval(size, robot):
    rs = some(size, robot)
    if max(Counter(r["building"] for r in rs).values()) == 1:
        return wilson(sum(r["success"] for r in rs), len(rs))
    per = [(sum(r["success"] for r in g), len(g)) for g in (some(size, robot, m) for m in MAPS) if g]
    k, n = np.array(per).T
    pick = np.random.default_rng(0).integers(0, len(per), (10000, len(per)))
    return tuple(np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5]) * 100)


out = [f"# Gazebo runs in 10 new buildings: {len(rows)} runs", ""]
for size in SIZES:
    n_size = sum(len(some(size, k)) for k in ROBOT)
    if not n_size:
        continue
    two = TWO_D[size]
    out += [f"## {size.capitalize()} battery ({SIZES[size]} Wh): {n_size} of {PLANNED[size]} runs", "",
            "| Robot | Success in Gazebo | 95% interval | 2D, same buildings | Endings in Gazebo |", "|---|---|---|---|---|"]
    for key, name in ROBOT.items():
        rs = some(size, key)
        if not rs:
            continue
        k = sum(r["success"] for r in rs)
        lo, hi = interval(size, key)
        ends = ", ".join(f"{v} {o}" for o, v in Counter(r["outcome"] for r in rs).most_common())
        out.append(f"| {name} | {k} of {len(rs)} ({100 * k / len(rs):.0f}%) | {lo:.0f} to {hi:.0f}% | {sum(two[key])} of 10 | {ends} |")
    out += [f"| (2D only) simple rule: ask at clear clues | | | {sum(two['rule'])} of 10 | |", "",
            "| Building | Target | " + " | ".join(ROBOT.values()) + " | 2D: a | 2D: b | 2D: c | 2D: simple rule |",
            "|---|---|" + "---|" * (len(ROBOT) + 4)]
    for i, m in enumerate(MAPS):
        cells = [f"{sum(r['success'] for r in some(size, k, m))} of {len(some(size, k, m))}" if some(size, k, m) else "-" for k in ROBOT]
        target = next((r["target"] for r in rows if r["building"] == m and r.get("target")), "")
        out.append(f"| {m} | {target} | " + " | ".join(cells) + " | " + " | ".join("yes" if two[k][i] else "no" for k in ("a", "b", "c", "rule")) + " |")
    out += ["", "| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |", "|---|---|---|---|---|---|---|"]
    for key, name in ROBOT.items():
        rs = some(size, key)

        def med(col, unit, nd=0):
            v = [r[col] for r in rs if r.get(col) not in (None, "")]
            return f"{st.median(v):.{nd}f}{unit}" if v else "-"
        if rs:
            out.append(f"| {name} | {med('time_s', ' s')} | {med('found_after_s', ' s')} | {med('battery_left_pct', '%')} | {med('decisions', '')} | "
                       f"{med('llm_questions', '', 1)} | {sum(r.get('shield_interventions', 0) > 0 for r in rs)} of {len(rs)} |")
    live = [r for r in some(size, "c") if r.get("llm_answers") not in (None, "")]
    if live:
        q, n = sum(r["llm_questions"] for r in live), sum(r["llm_answers"] for r in live)
        mean = sum(r["llm_answers"] * float(r["llm_mean_s"]) for r in live if r["llm_answers"]) / n if n else float("nan")
        out += ["", f"Live LLM: {q} questions, {n} answers, {mean:.2f} s on average, "
                f"{max(float(r['llm_max_s']) for r in live if r['llm_max_s']):.2f} s at most, {sum(r['llm_failed'] for r in some(size, 'c'))} failed."]
    in_size = [r for r in rows if r["size"] == size]
    out += ["", f"Biggest position error at a check: {max([r['max_position_error_m'] for r in in_size if r['max_position_error_m'] != ''], default=0)} m. "
            f"Times that A* found no path: {sum(r['no_path'] for r in in_size)}.", ""]
out += ["## Things to look at", ""] + ([f"- {b}" for b in bad] or ["- nothing"])
(B / "building_summary_all.md").write_text("\n".join(out) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
