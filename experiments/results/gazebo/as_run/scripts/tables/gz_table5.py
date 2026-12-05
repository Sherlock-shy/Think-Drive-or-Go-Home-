"""Table of the Gazebo runs in the 10 new buildings (5 Dec, written by Claude).

    python gz_table5.py            reads ../buildings/<label>/, writes ../buildings/building_runs.csv and building_summary.md
A label is <robot>_b<building>_small_r<round>, for example b_b1003_small_r2. The rules for what counts are in REPORT_NOTES.md,
section 4, "Gazebo in 10 other buildings": every run that started counts, and only "success" is a success.
Intervals: the buildings are drawn again at random (10,000 times), because runs in the same building are not independent.
"""
import csv
import json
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
MAPS = range(1000, 1010)
CAP = 1.1
saved = {e["label"]: e["per_map_success"][:10] for e in
         json.load(open(REPO / "experiments/results/final_recipe/_analysis/eval_fresh3000.json", encoding="utf-8"))}
TWO_D = {"never asks": saved["small:NeverAsk"], "simple rule": saved["small:AskWhenClear"]}

rows, bad = [], []
for f in sorted(p for p in B.iterdir() if re.fullmatch(r"[abc]_b10\d\d_small_r\d", p.name)):
    robot, building, rnd = re.fullmatch(r"([abc])_b(\d+)_small_r(\d)", f.name).groups()

    def text(name):
        return (f / name).read_text(encoding="utf-8", errors="replace") if (f / name).exists() else ""
    prog, log = text("progress.txt"), text("tdgh_nodes.log")
    why = (re.findall(r"stopped at [\d:]+: (.+)", prog) or ["?"])[-1]
    off = [float(x) for x in re.findall(r"off by ([\d.]+) m", prog)]
    row = {"run": f.name, "robot": robot, "building": int(building), "round": int(rnd)}
    if (f / "gazebo_episodes.csv").exists():
        data = list(csv.DictReader(open(f / "gazebo_episodes.csv", encoding="utf-8")))
        r = data[-1]
        if len(data) != 1:
            bad.append(f"{f.name}: {len(data)} result rows")
        if abs(float(r["battery_capacity_wh"]) - CAP) > 1e-6:
            bad.append(f"{f.name}: battery {r['battery_capacity_wh']} Wh, expected {CAP}")
        row.update(outcome=r["outcome"], success=int(r["success"] == "True"), target=r["target_object"], decisions=int(r["decisions"]),
                   llm_questions=int(r["llm_queries"]), time_s=round(float(r["duration_s"]), 1),
                   found_after_s=round(float(r["time_to_target_s"]), 1) if r["time_to_target_s"] else "",
                   battery_left_pct=round(100 * float(r["battery_left_wh"]) / CAP, 1), shield_interventions=int(r["shield_interventions"]),
                   llm_answers=int(r["llm_answers"]), llm_mean_s=r["mean_llm_latency_s"], llm_max_s=r["max_llm_latency_s"])
    else:
        row.update(outcome=f"no result: {why}", success=0)
        bad.append(f"{f.name}: no result row ({why})")
    row.update(max_position_error_m=max(off) if off else "", no_path=log.count("A* found no path"), llm_failed=log.count("LLM query failed"),
               stopped_because=why)
    rows.append(row)
if not rows:
    sys.exit("no runs yet")

cols = list(dict.fromkeys(c for r in rows for c in r))
with open(B / "building_runs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


def some(robot, building=None):
    return [r for r in rows if r["robot"] == robot and building in (None, r["building"])]


def interval(robot):
    """95% interval of the success rate, the buildings drawn again at random."""
    per = [(sum(r["success"] for r in rs), len(rs)) for rs in (some(robot, m) for m in MAPS) if rs]
    k, n = np.array(per).T
    pick = np.random.default_rng(0).integers(0, len(per), (10000, len(per)))
    return np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5]) * 100


out = [f"# Gazebo runs in 10 new buildings: {len(rows)} runs so far (small battery)", "",
       "| Robot | Success | Interval | Buildings where every run was a success | Endings |", "|---|---|---|---|---|"]
for key, name in ROBOT.items():
    rs = some(key)
    if not rs:
        continue
    k, (lo, hi) = sum(r["success"] for r in rs), interval(key)
    done = [m for m in MAPS if some(key, m)]
    full = sum(all(r["success"] for r in some(key, m)) for m in done)
    ends = ", ".join(f"{v} {o}" for o, v in Counter(r["outcome"] for r in rs).most_common())
    out.append(f"| {name} | {k} of {len(rs)} ({100 * k / len(rs):.0f}%) | {lo:.0f} to {hi:.0f}% | {full} of {len(done)} | {ends} |")

out += ["", "## Success per building, and the saved results of the 2D simulator in the same buildings", "",
        "| Building | Target | " + " | ".join(ROBOT.values()) + " | 2D: " + " | 2D: ".join(TWO_D) + " |",
        "|---|---|" + "---|" * (len(ROBOT) + len(TWO_D))]
for i, m in enumerate(MAPS):
    cells = [f"{sum(r['success'] for r in some(k, m))} of {len(some(k, m))}" if some(k, m) else "-" for k in ROBOT]
    target = next((r["target"] for r in rows if r["building"] == m and r.get("target")), "")
    out.append(f"| {m} | {target} | " + " | ".join(cells) + " | " + " | ".join("yes" if v[i] else "no" for v in TWO_D.values()) + " |")

out += ["", "## Middle values (median)", "", "| Robot | Time | Found after | Battery left | Decisions | LLM questions | Shield stepped in |", "|---|---|---|---|---|---|---|"]
for key, name in ROBOT.items():
    rs = some(key)

    def med(col, unit, nd=0):
        v = [r[col] for r in rs if r.get(col) not in (None, "")]
        return f"{st.median(v):.{nd}f}{unit}" if v else "-"
    if rs:
        out.append(f"| {name} | {med('time_s', ' s')} | {med('found_after_s', ' s')} | {med('battery_left_pct', '%')} | {med('decisions', '')} | "
                   f"{med('llm_questions', '', 1)} | {sum(r.get('shield_interventions', 0) > 0 for r in rs)} of {len(rs)} |")
live = [r for r in some("c") if r.get("llm_answers")]
if live:
    n = sum(r["llm_answers"] for r in live)
    out += ["", f"Live LLM: {sum(r['llm_questions'] for r in live)} questions, {n} answers, "
            f"{sum(r['llm_answers'] * float(r['llm_mean_s']) for r in live) / n:.2f} s on average, {max(float(r['llm_max_s']) for r in live):.2f} s at most, "
            f"{sum(r['llm_failed'] for r in some('c'))} failed."]
out += ["", f"Biggest position error at a check: {max([r['max_position_error_m'] for r in rows if r['max_position_error_m'] != ''], default=0)} m. "
        f"Times that A* found no path: {sum(r['no_path'] for r in rows)}."]
out += ["", "## Things to look at", ""] + ([f"- {b}" for b in bad] or ["- nothing"])
(B / "building_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
