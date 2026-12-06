"""Table of the Gazebo runs with three battery sizes (night of 4 Dec, written by Claude).

    python gz_table3.py            reads ../battery/<label>/, writes ../battery/battery_runs.csv and battery_summary.md
A label is <robot><start>_<battery>_r<repeat>, for example b4_medium_r2. The rules for what counts are in REPORT_NOTES.md,
section 4, "Gazebo with three battery sizes": every run that started counts, and only "success" is a success.
Explored area: the known cells of the last SLAM map before the end of the run.
"""
import csv
import math
import pickle
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

GR = Path(__file__).resolve().parents[1]
B = GR / "battery"
ROBOT = {"a": "Rule (never asks)", "b": "DQN + stand-in LLM", "c": "DQN + live LLM"}
START = {"3": "living room", "4": "bedroom"}
SIZES = ("small", "medium", "large")
CAP = {"small": 1.1, "medium": 1.55, "large": 2.4}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


rows, bad = [], []
for f in sorted(p for p in B.iterdir() if re.fullmatch(r"[abc][34]_(small|medium|large)_r\d", p.name)):
    robot, start, size, rep = re.fullmatch(r"([abc])([34])_(\w+)_r(\d)", f.name).groups()
    prog = (f / "progress.txt").read_text(encoding="utf-8", errors="replace") if (f / "progress.txt").exists() else ""
    why = (re.findall(r"stopped at [\d:]+: (.+)", prog) or ["?"])[-1]
    params = (f / "params.txt").read_text(encoding="utf-8", errors="replace") if (f / "params.txt").exists() else ""
    row = {"run": f.name, "robot": ROBOT[robot], "start": START[start], "battery": size, "repeat": int(rep)}
    off = [float(x) for x in re.findall(r"off by ([\d.]+) m", prog)]
    log = (f / "tdgh_nodes.log").read_text(encoding="utf-8", errors="replace") if (f / "tdgh_nodes.log").exists() else ""
    if (f / "gazebo_episodes.csv").exists():
        data = list(csv.DictReader(open(f / "gazebo_episodes.csv", encoding="utf-8")))
        if len(data) != 1:
            bad.append(f"{f.name}: {len(data)} result rows")
        r = data[-1]
        if abs(float(r["battery_capacity_wh"]) - CAP[size]) > 1e-6:
            bad.append(f"{f.name}: battery {r['battery_capacity_wh']} Wh, expected {CAP[size]}")
        row.update({"outcome": r["outcome"], "success": int(r["success"] == "True"), "decisions": int(r["decisions"]),
                    "llm_questions": int(r["llm_queries"]), "time_s": round(float(r["duration_s"]), 1),
                    "mug_after_s": round(float(r["time_to_target_s"]), 1) if r["time_to_target_s"] else "",
                    "battery_left_pct": round(100 * float(r["battery_left_wh"]) / float(r["battery_capacity_wh"]), 1),
                    "energy_wh": float(r["energy_used_wh"]), "shield_interventions": int(r["shield_interventions"]),
                    "llm_answers": int(r["llm_answers"]), "llm_mean_s": r["mean_llm_latency_s"], "llm_max_s": r["max_llm_latency_s"]})
        if row["success"] != int(r["outcome"] == "success"):
            bad.append(f"{f.name}: outcome {r['outcome']} but success {r['success']}")
    else:
        row.update({"outcome": f"no result: {why}", "success": 0})
        bad.append(f"{f.name}: no result row ({why})")
    if (f / "extract.pkl").exists():
        d = pickle.load(open(f / "extract.pkl", "rb"))
        end = d["outcome"][0] if d["outcome"] else 1e9
        p = d["pose"]
        p = p[p[:, 0] <= end + 1]
        row["distance_m"] = round(float(np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])).sum()), 1)
        m = [x for x in d["maps"] if x[0] <= end + 1]
        if m:
            row["explored_m2"] = round(float((np.asarray(m[-1][6]) >= 0).sum()) * float(m[-1][3]) ** 2, 1)
    row.update({"max_position_error_m": max(off) if off else "", "no_path": log.count("A* found no path"),
                "llm_failed": log.count("LLM query failed"), "stopped_because": why, "params": " ".join(re.findall(r"[\d.]+", params))})
    rows.append(row)

cols = []
for r in rows:
    cols += [c for c in r if c not in cols]
with open(B / "battery_runs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


def cell(rs):
    k, n = sum(r["success"] for r in rs), len(rs)
    return f"{k} of {n}" if n else "-"


out = [f"# Gazebo runs with three battery sizes: {len(rows)} runs", ""]
out += ["## Success (mug found and back at the dock)", "", "| Robot | " + " | ".join(f"{s} ({CAP[s]} Wh)" for s in SIZES) + " | all |",
        "|---|---|---|---|---|"]
by = defaultdict(list)
for r in rows:
    by[(r["robot"], r["battery"])].append(r)
    by[(r["robot"], "all")].append(r)
    by[("all", r["battery"])].append(r)
    by[("all", "all")].append(r)
    by[(r["robot"], r["battery"], r["start"])].append(r)
for robot in list(ROBOT.values()) + ["all"]:
    c = []
    for s in SIZES + ("all",):
        rs = by[(robot, s)]
        lo, hi = wilson(sum(r["success"] for r in rs), len(rs))
        c.append(f"{cell(rs)} [{100*lo:.0f} to {100*hi:.0f}%]" if rs else "-")
    out.append(f"| {robot} | " + " | ".join(c) + " |")
out += ["", "## By start", "", "| Robot | Start | " + " | ".join(SIZES) + " |", "|---|---|---|---|---|"]
for robot in ROBOT.values():
    for s in START.values():
        out.append(f"| {robot} | {s} | " + " | ".join(cell(by[(robot, b, s)]) for b in SIZES) + " |")
out += ["", "## How the runs ended, and their middle values (median)", "",
        "| Robot | Battery | Endings | Shield stepped in | Time | Distance | Explored | Battery left | LLM questions |", "|---|---|---|---|---|---|---|---|---|"]
for robot in ROBOT.values():
    for s in SIZES:
        rs = by[(robot, s)]
        if not rs:
            continue
        e = ", ".join(f"{v} {k}" for k, v in Counter(r["outcome"] for r in rs).most_common())
        ok = [r for r in rs if "time_s" in r]

        def med(key, unit, nd=0):
            v = [r[key] for r in ok if r.get(key) not in (None, "")]
            return f"{st.median(v):.{nd}f}{unit}" if v else "-"
        out.append(f"| {robot} | {s} | {e} | {sum(r.get('shield_interventions', 0) > 0 for r in rs)} of {len(rs)} | {med('time_s', ' s')} | "
                   f"{med('distance_m', ' m')} | {med('explored_m2', ' m2')} | {med('battery_left_pct', '%')} | {med('llm_questions', '', 1)} |")
live = [r for r in rows if r["robot"] == ROBOT["c"] and r.get("llm_answers")]
if live:
    n = sum(r["llm_answers"] for r in live)
    mean = sum(r["llm_answers"] * float(r["llm_mean_s"]) for r in live) / n
    out += ["", f"Live LLM: {sum(r['llm_questions'] for r in live)} questions, {n} answers, {mean:.2f} s on average, "
            f"{max(float(r['llm_max_s']) for r in live):.2f} s at most, {sum(r['llm_failed'] for r in live)} failed."]
out += ["", f"Biggest position error at a check: {max([r['max_position_error_m'] for r in rows if r['max_position_error_m'] != ''], default=0)} m."]
out += ["", "## Things to look at", ""] + ([f"- {b}" for b in bad] or ["- nothing"])
(B / "battery_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
