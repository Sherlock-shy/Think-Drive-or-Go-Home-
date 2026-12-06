"""Check every finished Gazebo run against its own logs (5 Dec, written by Claude; reads only).

python check_runs.py   -> one line per run, then the problems. Looks at battery/<label>/ and buildings/<label>/.
A success only counts if the robot's own object_node logged "found the target '<target>'" and the mission
node then logged "object found" and "episode finished: success", in that order.
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
GR = Path("<repo>/experiments/results/gazebo_runs")
CAP = {"small": 1.1, "medium": 1.55, "large": 2.4}
TS = r"\[(\d+\.\d+)\]"

problems, notes, combos, stopped_runs = [], [], defaultdict(Counter), []
counts = Counter()
for group in ("battery", "buildings"):
    for f in sorted(p for p in (GR / group).iterdir() if re.fullmatch(r"[abc]\w*_r\d", p.name)):
        name = f.name
        robot = name[0]
        size = re.search(r"_(small|medium|large)_", name).group(1)
        if not (f / "gazebo_episodes.csv").exists():  # stopped by the run script (position lost / no new decision)
            log = (f / "tdgh_nodes.log").read_text(encoding="utf-8", errors="replace")
            prog = (f / "progress.txt").read_text(encoding="utf-8", errors="replace")
            why = (re.findall(r"stopped at [\d:]+: (.+)", prog) or ["?"])[-1]
            started = len(re.findall(r"\[mission_node\]: all inputs ready, starting episode", log))
            finished = len(re.findall(r"\[mission_node\]: episode finished", log))
            sim = (re.findall(r"^\d+ (\d+\.\d+) ", prog, re.M) or ["?"])[-1]
            counts[(group, "stopped")] += 1
            stopped_runs.append((group, name, why, started, finished, sim))
            if started != 1 or finished != 0 or not why.startswith(("position lost", "no new decision")):
                problems.append(f"{name}: no result row; {started} episode starts, {finished} ends, stopped: {why}")
            print(f"{group[:4]} {name:22s} STOPPED ({why}) after {sim} s sim, episode started: {started == 1}")
            continue
        rows = list(csv.DictReader(open(f / "gazebo_episodes.csv", encoding="utf-8")))
        if len(rows) != 1:
            problems.append(f"{name}: {len(rows)} result rows")
            continue
        r = rows[0]
        log = (f / "tdgh_nodes.log").read_text(encoding="utf-8", errors="replace")
        prog = (f / "progress.txt").read_text(encoding="utf-8", errors="replace")
        target = r["target_object"]
        looking = re.findall(r"\[object_node\]: looking for '([^']+)'", log)
        seen = [float(t) for t in re.findall(TS + r" \[object_node\]: found the target '" + re.escape(target) + "'", log)]
        seen_any = re.findall(r"\[object_node\]: found the target '([^']+)'", log)
        found = [float(t) for t in re.findall(TS + r" \[mission_node\]: object found", log)]
        fin = re.findall(TS + r" \[mission_node\]: episode finished: (\w+) after (\d+) decisions", log)
        start = re.findall(TS + r" \[mission_node\]: all inputs ready, starting episode", log)
        shield_steps = len(re.findall(r"executed=\w+ shield=True", log))
        steps = len(re.findall(r"\[mission_node\]: step \d+: policy=", log))
        stopped = (re.findall(r"stopped at [\d:]+: (.+)", prog) or ["?"])[-1]
        combos[robot][(r["policy"], r["llm_backend"])] += 1
        counts[(group, r["outcome"])] += 1

        def bad(msg):
            problems.append(f"{name}: {msg}")

        if looking != [target]:
            bad(f"object_node looked for {looking}, the result says {target!r}")
        if abs(float(r["battery_capacity_wh"]) - CAP[size]) > 1e-6:
            bad(f"battery {r['battery_capacity_wh']} Wh for a {size} run")
        if len(start) != 1:
            bad(f"{len(start)} episode starts in the log")
        if len(fin) != 1:
            bad(f"{len(fin)} 'episode finished' lines in the log")
        else:
            t_fin, outcome, n = float(fin[0][0]), fin[0][1], int(fin[0][2])
            if outcome != r["outcome"]:
                bad(f"log ends {outcome}, result row says {r['outcome']}")
            if n != int(r["decisions"]):
                bad(f"log says {n} decisions, result row {r['decisions']}")
            if steps != n:
                bad(f"{steps} step lines for {n} decisions")
        success = r["success"] == "True"
        if success != (r["outcome"] == "success"):
            bad(f"outcome {r['outcome']} with success {r['success']}")
        if success:
            if len(seen) != 1 or len(found) != 1:
                bad(f"success, but {len(seen)} 'found the target' and {len(found)} 'object found' lines")
            elif not (start and float(start[0][0]) <= seen[0] <= found[0] <= float(fin[0][0])):
                bad("success, but the events are out of order")
            if not r["time_to_target_s"]:
                bad("success without a time to target")
        else:
            if seen or found:
                notes.append(f"{name}: found the {target} but ended {r['outcome']}")
            if seen_any and set(seen_any) != {target}:
                bad(f"object_node reported other targets {seen_any}")
        if robot == "a" and int(r["llm_queries"]) != 0:
            bad(f"rule robot asked {r['llm_queries']} questions")
        if robot in "bc" and int(r["llm_answers"]) != int(r["llm_queries"]):
            bad(f"{r['llm_queries']} questions but {r['llm_answers']} answers")
        if log.count("LLM query failed"):
            bad(f"{log.count('LLM query failed')} failed LLM questions")
        if r["outcome"] == "shield" and int(r["shield_interventions"]) < 1:
            bad("shield ending without a shield intervention")
        if shield_steps != int(r["shield_interventions"]):
            notes.append(f"{name}: {shield_steps} shield=True steps, result row {r['shield_interventions']} interventions")
        if float(r["duration_s"]) > 900.5 and r["outcome"] != "timeout":
            bad(f"{r['duration_s']} s without a timeout")
        if stopped != "episode finished":
            bad(f"the run script stopped with: {stopped}")
        if "Traceback" in log.split("episode finished")[0]:
            notes.append(f"{name}: a Python error before the end of the episode")
        print(f"{group[:4]} {name:22s} {r['outcome']:15s} dec {r['decisions']:>3} ask {r['llm_queries']:>3} "
              f"shield {r['shield_interventions']} t {float(r['duration_s']):6.1f}")

print("\nrobot -> (policy, LLM):", {k: dict(v) for k, v in combos.items()})
print("endings:", dict(counts))
print("\nSTOPPED BY THE RUN SCRIPT (count as failures):", len(stopped_runs))
for s in stopped_runs:
    print("  ", s)
print("\nPROBLEMS:", len(problems))
print("\n".join(problems) or "none")
print("\nNOTES:", len(notes))
print("\n".join(notes) or "none")
