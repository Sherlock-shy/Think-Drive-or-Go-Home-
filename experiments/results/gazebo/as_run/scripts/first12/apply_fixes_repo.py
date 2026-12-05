"""Apply the Gazebo fixes A, B, C, D, G to the REAL repo (Ho asked on 4 Dec: "yes please do"), or one run's
temporary tdgh.yaml values. Written by Claude. The fix texts come from apply_fixes_v2.py, which was tested on
scratch copies of PR #46 (= main e017267). Keeps each file's CRLF line endings and prints a unified diff.

Usage: python apply_fixes_repo.py code          fixes A, B, C, D, G (planner_node.py, mission_node.py, slam_params.yaml)
       python apply_fixes_repo.py yaml a|b|c    one run's uncommitted tdgh.yaml values (tdgh.yaml must be clean)
"""
import difflib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = Path(r"<repo>")
YAML = "ros2_ws/src/tdgh_ros/config/tdgh.yaml"

src = (HERE / "apply_fixes_v2.py").read_text(encoding="utf-8")
ns = {}
exec(src[src.index("A_FUNCS = '''"):src.index("\nYAML_E = {")], ns)  # only A_FUNCS and PATCHES (plain literals)
PATCHES = ns["PATCHES"]

BATTERY = [  # sim2d's small battery; every number with a decimal point (an integer kills a node at start-up)
    ("    capacity_wh: 20.0\n", "    capacity_wh: 1.1\n"),
    ("    drive_wh_per_m: 0.5\n", "    drive_wh_per_m: 0.01\n"),
    ("    idle_w: 5.0\n", "    idle_w: 4.0\n"),
    ("    shield_margin_wh: 1.0\n", "    shield_margin_wh: 0.15\n"),
]
MAP_AREA = ("    map_area_m2: 0.0 ", "    map_area_m2: 108.0 ")  # skipped once PR #48 (108.0) is on main
RUN = {
    "a": [],  # rule policy: it never asks, so the LLM values do not matter
    "b": [("    stub_latency_s: 2.0\n", "    stub_latency_s: 9.0\n"),  # placeholder world; 6.0/1.0 stay
          ("    stub_energy_wh: 0.0 ", "    stub_energy_wh: 0.05 ")],
    "c": [("    llm_latency_base_s: 6.0\n", "    llm_latency_base_s: 0.49\n"),  # measured-LLM network
          ("    llm_latency_per_frontier_s: 1.0\n", "    llm_latency_per_frontier_s: 0.095\n")],
}


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def apply(patches):
    for rel, edits in patches.items():
        path = REPO / rel
        raw = path.read_bytes()
        crlf = b"\r\n" in raw
        assert not crlf or raw.count(b"\n") == raw.count(b"\r\n"), f"{rel}: mixed line endings"
        before = raw.decode("utf-8").replace("\r\n", "\n")
        text = before
        for old, new in edits:
            n = text.count(old)
            assert n == 1, f"{rel}: expected 1 match, found {n}: {old[:70]!r}"
            text = text.replace(old, new)
        path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
        sys.stdout.writelines(difflib.unified_diff(
            before.splitlines(True), text.splitlines(True), f"a/{rel}", f"b/{rel}", n=1))


assert git("rev-parse", "--abbrev-ref", "HEAD").strip() == "gazebo-final-fixes"
mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "code":
    assert git("status", "--porcelain", "--", *PATCHES) == "", "the fix files already have local changes"
    apply(PATCHES)
elif mode == "yaml" and len(sys.argv) == 3 and sys.argv[2] in RUN:
    assert git("status", "--porcelain", "--", YAML) == "", "tdgh.yaml already has local changes: git restore it first"
    edits = BATTERY + RUN[sys.argv[2]]
    if "map_area_m2: 108.0" not in (REPO / YAML).read_text(encoding="utf-8"):
        edits.append(MAP_AREA)
    apply({YAML: edits})
else:
    sys.exit(__doc__)
