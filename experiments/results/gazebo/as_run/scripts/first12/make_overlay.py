"""Make a SCRATCH copy of the tdgh_ros package for one Gazebo run. The repo is only read, never written.
The copy = the repo's working tree (main e017267 with fixes A, B, C, D, G) + driving_edits.py + the run's own tdgh.yaml values.
Usage: python make_overlay.py <a|b|c> <folder to create>"""
import difflib
import shutil
import sys
from pathlib import Path

from driving_edits import CHANGES, edit

HERE = Path(__file__).parent
REPO = Path(r"<repo>")
run, out = sys.argv[1], Path(sys.argv[2])

src = (HERE / "apply_fixes_repo.py").read_text(encoding="utf-8")
ns = {}
exec(src[src.index("BATTERY = ["):src.index("\n\ndef git(")], ns)  # the run values (plain literals)
yaml_edits = ns["BATTERY"] + ns["RUN"][run]

if out.exists():
    shutil.rmtree(out)
shutil.copytree(REPO / "ros2_ws/src/tdgh_ros", out / "tdgh_ros",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
if "map_area_m2: 108.0" not in (out / "tdgh_ros/config/tdgh.yaml").read_text(encoding="utf-8"):
    yaml_edits = yaml_edits + [ns["MAP_AREA"]]

if "--far-goals" in sys.argv:
    far = CHANGES["tdgh_ros/planner_node.py"]
    CHANGES["tdgh_ros/planner_node.py"] = lambda t: edit(far(t), [
        ("g = nearest_free(reachable(plan, s), data, goal, 2 * radius)", "g = nearest_free(reachable(plan, s), data, goal, 4 * radius)"),
        ("return None  # nowhere within 2 robot radii of the goal can be reached", "return None  # nowhere within 4 robot radii of the goal can be reached"),
        ("nb not in seen and raw[nb] == FREE:", "nb not in seen and raw[nb] != OCCUPIED:"),
        ("searching through raw free cells only (never through a wall).", "never searching through a known wall."),
    ], "far")
for rel, change in {**CHANGES, "config/tdgh.yaml": lambda t: edit(t, yaml_edits, "tdgh.yaml")}.items():
    path = out / "tdgh_ros" / rel
    before = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    text = change(before)
    path.write_bytes(text.encode("utf-8"))
    sys.stdout.writelines(difflib.unified_diff(before.splitlines(True), text.splitlines(True), f"a/{rel}", f"b/{rel}", n=0))
print(f"\nscratch copy ready: {out / 'tdgh_ros'}")
