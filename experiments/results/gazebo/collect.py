"""Put our Gazebo runs together (5 December 2026).

    python3 collect.py

Reads every run folder in runs/ and the job lists and building files in as_run/scripts/, and writes next to this file:
  gazebo_episodes.csv  every row that episode_logger_node wrote, copied byte for byte (one per run that has one)
  runs.csv             one line per run: its settings and how it ended
  summary.md           success, how the runs ended, the safety shield and the LLM
  maps.png             the SLAM maps of 13 runs (needs numpy, matplotlib and pillow; skipped without them)
Only the standard library is needed for the first three.
"""
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
SCRIPTS = HERE / "as_run" / "scripts"
COUNTED = ("first12", "house", "buildings")   # runs/house_interrupted: 3 runs killed by our mistake, not counted
BATTERIES = ("small", "medium", "large")
CAPACITY = {"small": 1.1, "medium": 1.55, "large": 2.4}
ROBOTS = {"a": "rule", "b": "DQN + stand-in LLM", "c": "DQN + live LLM"}
POLICY = {"a": "rule", "b": "dqn", "c": "dqn"}
PLACES = {(6.3, 1.0): "office", (3.0, 2.0): "office", (-2.0, 1.5): "living room", (-6.0, 3.0): "bedroom"}
LABEL = {
    "first12": re.compile(r"^(?P<robot>[abc])(?P<start>[1-4])$"),
    "house": re.compile(r"^(?P<robot>[abc])(?P<start>[34])_(?P<battery>small|medium|large)_r(?P<rep>[1-5])$"),
    "buildings": re.compile(r"^(?P<robot>[abc])_b(?P<building>\d{4})_(?P<battery>small|medium|large)_r(?P<rep>\d)$"),
}
LABEL["house_interrupted"] = LABEL["house"]
COLUMNS = ["group", "label", "robot", "controller", "policy", "battery", "capacity_wh", "place", "x", "y", "building",
           "target", "repeat", "checkpoint", "llm_backend", "llm_latency_base_s", "map_area_m2", "result_row",
           "outcome", "success", "decisions", "llm_queries", "llm_answers", "shield_interventions", "duration_s",
           "run_script_stop", "container"]


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def house_starts():
    """label -> (x, y) of the house runs, from the job lists that started them."""
    pos = {}

    def put(label, xy):
        assert pos.get(label, xy) == xy, f"{label}: two different starts in the job lists"
        pos[label] = xy

    for line in lines(SCRIPTS / "first12" / "batch2.txt"):      # label robot x y
        p = line.split()
        if len(p) == 4:
            put(p[0], (float(p[2]), float(p[3])))
    for name in ("jobs.txt", "jobs4.txt"):                       # label robot x y battery
        for line in lines(SCRIPTS / "house" / name):
            p = line.split()
            if len(p) == 5:
                put(p[0], (float(p[2]), float(p[3])))
    for line in lines(SCRIPTS / "buildings" / "jobs6.txt"):      # house label robot x y battery | building ...
        p = line.split()
        if len(p) == 6 and p[0] == "house":
            put(p[1], (float(p[3]), float(p[4])))
    return pos


def building(number):
    """PX, PY, AREA and TARGET of a building, from its .env file."""
    text = (SCRIPTS / "buildings" / "worlds" / f"building_{number}.env").read_text(encoding="utf-8")
    return {k: (q if q else v) for k, q, v in re.findall(r"(\w+)=(?:'([^']*)'|(\S+))", text)}


def episode_row(folder):
    """(header bytes, row bytes, row as a dict) of the run's gazebo_episodes.csv, or Nones if it has none."""
    path = folder / "gazebo_episodes.csv"
    if not path.exists():
        return None, None, None
    parts = [p for p in path.read_bytes().split(b"\n") if p.strip()]
    assert len(parts) == 2, f"{path}: expected a header and one row, found {len(parts)} lines"
    header, row = parts
    values = next(csv.reader([row.decode("utf-8").rstrip("\r")]))
    names = next(csv.reader([header.decode("utf-8").rstrip("\r")]))
    return header, row, dict(zip(names, values))


def read_run(group, folder):
    m = LABEL[group].match(folder.name)
    assert m, f"unexpected run folder {group}/{folder.name}"
    g = m.groupdict()
    r = {c: "" for c in COLUMNS}
    r.update(group=group, label=folder.name, robot=g["robot"], controller=ROBOTS[g["robot"]],
             policy=POLICY[g["robot"]], battery=g.get("battery") or "small", repeat=g.get("rep") or "1")
    if group == "buildings":
        b = building(g["building"])
        r.update(building=g["building"], place=f"building {g['building']}", x=b["PX"], y=b["PY"],
                 target=b["TARGET"])
    else:
        x, y = STARTS[folder.name]
        r.update(place=PLACES[(x, y)], x=x, y=y, target="mug")
    params = folder / "params.txt"
    if params.exists():
        vals = re.findall(r"Double value is: ([-0-9.eE]+)", params.read_text(encoding="utf-8"))
        if len(vals) == 3:
            r.update(llm_latency_base_s=vals[0], map_area_m2=vals[1], capacity_wh=vals[2])
    log = folder / "tdgh_nodes.log"
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="replace")
        ck = re.search(r"loaded DQN \(\d+ actions\) from (\S+)", text)
        r["checkpoint"] = ck.group(1).replace("/ws/repo/experiments/results/", "") if ck else "-"
        be = re.search(r"LLM backend: (\w+)", text)
        r["llm_backend"] = be.group(1) if be else ""
    progress = folder / "progress.txt"
    if progress.exists():
        stops = re.findall(r"^stopped at [0-9:]+: (.*)$", progress.read_text(encoding="utf-8"), re.M)
        r["run_script_stop"] = stops[0].strip() if stops else ""
    cont = folder / "container.txt"
    if cont.exists():
        r["container"] = cont.read_text(encoding="utf-8").strip()
    header, row, d = episode_row(folder)
    if d is None:
        r.update(result_row="no", outcome="stopped by the run script", success="False")
    else:
        r.update(result_row="yes", outcome=d["outcome"], success=d["success"], decisions=d["decisions"],
                 llm_queries=d["llm_queries"], llm_answers=d["llm_answers"],
                 shield_interventions=d["shield_interventions"], duration_s=d["duration_s"])
        if d["llm_backend"] != r["llm_backend"]:
            print(f"note: {folder.name}: llm_backend {d['llm_backend']} in the row, {r['llm_backend']} in the log")
    if r["capacity_wh"] and float(r["capacity_wh"]) != CAPACITY[r["battery"]]:
        print(f"note: {folder.name}: capacity {r['capacity_wh']} Wh for the {r['battery']} battery")
    return r, header, row, d


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def rate(runs, interval=False):
    k, n = sum(r["success"] == "True" for r in runs), len(runs)
    if not n:
        return "-"
    if not interval:
        return f"{k} of {n}"
    lo, hi = wilson(k, n)
    return f"{k} of {n} [{lo * 100:.0f} to {hi * 100:.0f}%]"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def llm_lines(runs, rows):
    """Questions, answers, answer times and energy of the runs that asked."""
    out = []
    for group in COUNTED:
        g = [rows[r["label"]] for r in runs if r["group"] == group and rows.get(r["label"])]
        if not g:
            continue
        q = sum(int(d["llm_queries"]) for d in g)
        a = sum(int(d["llm_answers"]) for d in g)
        no_q = sum(int(d["asks_without_query"]) for d in g)
        timed = [(num(d["mean_llm_latency_s"]), int(d["llm_answers"])) for d in g
                 if int(d["llm_answers"]) > 0 and num(d["mean_llm_latency_s"]) is not None]
        mean = sum(m * n for m, n in timed) / sum(n for _, n in timed) if timed else float("nan")
        longest = max((num(d["max_llm_latency_s"]) or 0.0) for d in g)
        energy = sum(num(d["llm_energy_wh"]) or 0.0 for d in g)
        out.append(f"| {group} | {len(g)} | {q} | {a} | {no_q} | {mean:.2f} s | {longest:.2f} s | {energy:.4f} Wh |")
    return out


def summary(runs, rows):
    md = ["# Gazebo results", "",
          "Made by `collect.py` from the run folders in `runs/`. A success is the target found while searching and "
          "the robot back at its dock, as `mission_node` reports it (`success` in `gazebo_episodes.csv`). Everything "
          "else is a failure, also a run that the run script stopped: such a run has no row. In brackets: 95% "
          "intervals (Wilson).", ""]
    house = [r for r in runs if r["group"] == "house"]
    md += ["## House: 90 runs, 4 and 5 December", "",
           "3 robots x 3 battery sizes x 2 starts (bedroom, living room) x 5 repeats. 10 runs per cell.", "",
           "| Robot | small | medium | large | all |", "|---|---|---|---|---|"]
    for rb in "abc":
        cells = [rate([r for r in house if r["robot"] == rb and r["battery"] == b]) for b in BATTERIES]
        md.append(f"| {rb}: {ROBOTS[rb]} | " + " | ".join(cells) + f" | {rate([r for r in house if r['robot'] == rb], True)} |")
    md.append("| all | " + " | ".join(rate([r for r in house if r["battery"] == b], True) for b in BATTERIES)
              + f" | {rate(house, True)} |")
    bl = [r for r in runs if r["group"] == "buildings"]
    md += ["", "## Ten buildings of the 2D simulator: 180 runs, 5 December", "",
           "Per building: 4 repeats per robot on the small battery, 1 on the medium and 1 on the large.", "",
           "| Robot | small | medium | large | all |", "|---|---|---|---|---|"]
    for rb in "abc":
        cells = [rate([r for r in bl if r["robot"] == rb and r["battery"] == b]) for b in BATTERIES]
        md.append(f"| {rb}: {ROBOTS[rb]} | " + " | ".join(cells) + f" | {rate([r for r in bl if r['robot'] == rb], True)} |")
    md.append("| all | " + " | ".join(rate([r for r in bl if r["battery"] == b], True) for b in BATTERIES)
              + f" | {rate(bl, True)} |")
    md += ["", "| Building | target | small (robots a, b, c) | medium (a, b, c) | large (a, b, c) |", "|---|---|---|---|---|"]
    for number in sorted({r["building"] for r in bl}):
        here = [r for r in bl if r["building"] == number]
        cells = []
        for b in BATTERIES:
            cells.append(", ".join(rate([r for r in here if r["battery"] == b and r["robot"] == rb]) for rb in "abc"))
        md.append(f"| {number} | {here[0]['target']} | " + " | ".join(cells) + " |")
    f12 = [r for r in runs if r["group"] == "first12"]
    md += ["", "## First 12 runs: house, small battery, 4 December", "",
           "One run per robot and start.", "", "| Robot | " + " | ".join(
               f"{PLACES[xy]} ({xy[0]}, {xy[1]})" for xy in PLACES) + " |", "|---|---|---|---|---|"]
    for rb in "abc":
        cells = []
        for xy in PLACES:
            r = [r for r in f12 if r["robot"] == rb and (float(r["x"]), float(r["y"])) == xy]
            cells.append(r[0]["outcome"] if r else "-")
        md.append(f"| {rb}: {ROBOTS[rb]} | " + " | ".join(cells) + " |")
    md += ["", "## How the runs ended", "", "| Runs | Battery | Endings |", "|---|---|---|"]
    for group in COUNTED:
        for b in BATTERIES:
            these = [r for r in runs if r["group"] == group and r["battery"] == b]
            if these:
                c = Counter(r["outcome"] if r["result_row"] == "yes" else f"stopped by the run script "
                            f"({r['run_script_stop']})" for r in these)
                md.append(f"| {group} | {b} | " + "; ".join(f"{k}: {v}" for k, v in sorted(c.items())) + " |")
    md += ["", "## Safety shield", "",
           "Runs in which the shield stepped in at least once (`shield_interventions` > 0), of all runs with a row.", "",
           "| Runs | Robot | small | medium | large |", "|---|---|---|---|---|"]
    for group in COUNTED:
        for rb in "abc":
            cells = []
            for b in BATTERIES:
                these = [r for r in runs if r["group"] == group and r["robot"] == rb and r["battery"] == b
                         and r["result_row"] == "yes"]
                cells.append(f"{sum(int(r['shield_interventions']) > 0 for r in these)} of {len(these)}"
                             if these else "-")
            md.append(f"| {group} | {rb} | " + " | ".join(cells) + " |")
    head = ["| Runs | Runs with a row | Questions in the rows | Answers | Asks counted as sending no question "
            "| Mean answer time | Longest answer | LLM energy |", "|---|---|---|---|---|---|---|---|"]
    md += ["", "## The live LLM (robot c)", "",
           "From the rows of robot c: `llm_queries`, `llm_answers`, `asks_without_query`, `mean_llm_latency_s` "
           "(weighted by answers), `max_llm_latency_s` and `llm_energy_wh`.", ""] + head
    md += llm_lines([r for r in runs if r["robot"] == "c"], rows)
    odd = [r for r in runs if r["result_row"] == "yes" and r["llm_queries"] != r["llm_answers"]]
    md += ["", "Rows with more questions than answers:"]
    for r in odd:
        log = (RUNS / r["group"] / r["label"] / "tdgh_nodes.log").read_text(encoding="utf-8", errors="replace")
        n = log.count("llm_node not available, following the planner")
        md.append(f"- `{r['group']}/{r['label']}`: {r['llm_queries']} questions and {r['llm_answers']} answers in the "
                  f"row. Its log has {n} warning(s) \"llm_node not available, following the planner\": the mission "
                  f"node did not send that question and followed the planner.")
    if not odd:
        md.append("- none")
    md += ["", "## The stand-in LLM (robot b)", ""] + head
    md += llm_lines([r for r in runs if r["robot"] == "b"], rows)
    none = [r for r in runs if r["result_row"] == "no"]
    md += ["", "## Runs without a row", ""]
    md += [f"- `{r['group']}/{r['label']}`: {r['run_script_stop']}" for r in none] or ["None."]
    return "\n".join(md) + "\n"


def draw_maps(runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from PIL import Image
    except ImportError:
        print("maps.png skipped: it needs numpy, matplotlib and pillow")
        return
    outcome = {(r["group"], r["label"]): r["outcome"] for r in runs}
    picks = [("house", f"{rb}4_small_r1") for rb in "abc"] + \
            [("buildings", f"c_b{n}_small_r1") for n in range(1000, 1010)]
    fig, axes = plt.subplots(4, 4, figsize=(13, 13))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (group, label) in zip(axes.flat, picks):
        folder = RUNS / group / label
        if not (folder / "map.pgm").exists():
            continue
        img = np.array(Image.open(folder / "map.pgm"))
        meta = (folder / "map.yaml").read_text(encoding="utf-8")
        res = float(re.search(r"resolution:\s*([-0-9.eE]+)", meta).group(1))
        ox, oy = [float(v) for v in re.search(r"origin:\s*\[([^\]]*)\]", meta).group(1).split(",")[:2]]
        known = np.argwhere(img != 205)
        (r0, c0), (r1, c1) = known.min(0) - 10, known.max(0) + 11
        r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, img.shape[0]), min(c1, img.shape[1])
        ax.imshow(img[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=255)
        dock_col, dock_row = (0.0 - ox) / res, img.shape[0] - 1 - (0.0 - oy) / res
        ax.plot(dock_col - c0, dock_row - r0, marker="s", color="tab:red", markersize=6)
        ax.set_title(f"{group}/{label}\n{outcome[(group, label)]}", fontsize=9)
    fig.suptitle("SLAM maps saved at the end of 13 runs (map_saver_cli). Red square: the dock, where the robot "
                 "started.\nWhite: free, black: walls, grey: never seen.", fontsize=11)
    fig.savefig(HERE / "maps.png", dpi=80, bbox_inches="tight")
    print("wrote maps.png")


STARTS = house_starts()


def main():
    runs, rows, header, out_rows = [], {}, None, []
    for group in ("first12", "house", "house_interrupted", "buildings"):
        for folder in sorted(p for p in (RUNS / group).iterdir() if p.is_dir()):
            r, h, row, d = read_run(group, folder)
            if group == "house_interrupted":
                continue
            runs.append(r)
            if row is not None:
                assert header in (None, h), f"{folder}: another header"
                header = h
                out_rows.append(row)
                rows[r["label"]] = d
    (HERE / "gazebo_episodes.csv").write_bytes(b"\n".join([header] + out_rows) + b"\n")
    with open(HERE / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(runs)
    (HERE / "summary.md").write_text(summary(runs, rows), encoding="utf-8", newline="\n")
    counts = Counter(r["group"] for r in runs)
    print(f"runs: {dict(counts)}, rows in gazebo_episodes.csv: {len(out_rows)}; wrote runs.csv and summary.md")
    draw_maps(runs)


if __name__ == "__main__":
    main()
