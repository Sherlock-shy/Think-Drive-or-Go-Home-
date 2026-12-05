"""Results table of the Gazebo runs (Markdown on screen, CSV beside the copies of the results).
Usage: python gz_table.py [run folder ...]   (default: every run_<a|b|c><1-4> folder)"""
import csv
import pickle
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
KEEP = Path(r"<repo>/experiments/results/gazebo_runs")
POLICY = {"a": "rule-based, never asks", "b": "DQN + slow stub LLM", "c": "DQN + live llama3.2:3b"}
START = {"1": "office (6.3, 1.0)", "2": "office west (3.0, 2.0)", "3": "living room (-2.0, 1.5)", "4": "bedroom (-6.0, 3.0)"}
folders = [Path(a) for a in sys.argv[1:]] or sorted(p for p in HERE.glob("run_*") if re.fullmatch(r"run_[abc]\d", p.name))
folders = [p if p.is_absolute() else HERE / p for p in folders]

rows = []
for f in sorted(folders, key=lambda p: (p.name[5:6], p.name[4:5])):
    label = f.name[4:]
    if not (f / "gazebo_episodes.csv").exists():
        rows.append({"run": label, "start": START.get(label[1:2], ""), "policy": POLICY.get(label[0], ""), "outcome": "no result row"})
        continue
    r = list(csv.DictReader(open(f / "gazebo_episodes.csv", encoding="utf-8")))[-1]
    dist = ""
    if (f / "extract.pkl").exists():
        d = pickle.load(open(f / "extract.pkl", "rb"))
        p = d["pose"]; p = p[p[:, 0] <= (d["outcome"][0] if d["outcome"] else 1e9) + 1]
        dist = round(float(np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])).sum()), 1)
    prog = (f / "progress.txt").read_text(encoding="utf-8", errors="replace") if (f / "progress.txt").exists() else ""
    off = [float(x) for x in re.findall(r"off by ([\d.]+) m", prog)]
    log = (f / "tdgh_nodes.log").read_text(encoding="utf-8", errors="replace") if (f / "tdgh_nodes.log").exists() else ""
    rows.append({
        "run": label, "start": START.get(label[1:2], ""), "policy": POLICY.get(label[0], ""), "outcome": r["outcome"],
        "decisions": r["decisions"], "llm_questions": r["llm_queries"], "llm_answers": r["llm_answers"],
        "llm_mean_s": r["mean_llm_latency_s"], "time_s": round(float(r["duration_s"])),
        "mug_found_after_s": round(float(r["time_to_target_s"])) if r["time_to_target_s"] else "",
        "distance_m": dist, "battery_left_pct": round(100 * float(r["battery_left_wh"]) / float(r["battery_capacity_wh"])),
        "shield_interventions": r["shield_interventions"], "max_position_error_m": max(off) if off else "",
        "no_path": log.count("A* found no path"), "llm_failed": log.count("LLM query failed"),
    })

cols = list(max(rows, key=len)) if rows else []
KEEP.mkdir(parents=True, exist_ok=True)
with open(KEEP / "results_table.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
