"""gz_run5.sh = gz_run4.sh for a building of the 2D simulator. Every change is one checked replacement, so nothing else differs."""
import json
from pathlib import Path

SP = Path("<scratch>")
for j in (SP / "bld/worlds").glob("building_*.json"):  # what the run script needs, as shell variables
    b = json.loads(j.read_text(encoding="utf-8"))
    j.with_suffix(".env").write_text(f"PX={b['start'][0]} PY={b['start'][1]} AREA={b['map_area_m2']} TARGET='{b['target']}'\n",
                                     encoding="utf-8", newline="\n")

t = (SP / "bat/gz_run4.sh").read_text(encoding="utf-8")


def sub(old, new, n=1):
    global t
    assert t.count(old) == n, (t.count(old), old)
    t = t.replace(old, new)


sub("LABEL=$1; RUN=$2; PX=$3; PY=$4; BATT=$5; CONT=$6\n",
    "# gz_run5.sh: the same, in a building of the 2D simulator (5 Dec): <label> <a|b|c> <map number> <battery> <container>\n"
    "LABEL=$1; RUN=$2; MAP=$3; BATT=$4; CONT=$5\n"
    f'BLD="{(SP / "bld").as_posix()}"; J="$BLD/worlds/building_$MAP"\n'
    'source "$J.env" || { echo "no building $MAP"; exit 2; }\n')
sub("map_area_m2: 108.0", "map_area_m2: $AREA", 3)
sub('SPAWN="x_pose:=$PX y_pose:=$PY"', 'SPAWN="world:=/tmp/bld/building_$MAP.world x_pose:=$PX y_pose:=$PY"')
sub(r'sed -i "s/^    capacity_wh: 1\.1\$/    capacity_wh: $CAP/" "$SP/ovl_$LABEL/tdgh_ros/config/tdgh.yaml"' + "\n",
    '<conda-env>/python.exe -s "$BLD/set_building.py" "$SP/ovl_$LABEL/tdgh_ros/config/tdgh.yaml" "$J.json" "$CAP" || exit 2\n'
    'docker exec "$CONT" mkdir -p /tmp/bld && docker cp "$J.world" "$CONT":/tmp/bld/ > /dev/null || exit 2\n')
sub('docker cp "$SP/house_feet.py" "$CONT":/tmp/house_feet.py >/dev/null 2>&1; X "python3 /tmp/house_feet.py off" '
    '|| { echo "table feet not changed; stopping"; exit 1; }', "# (not here: the house's tables are not in this world)")
sub("target_object:=mug", "target_object:='$TARGET'")
sub("usage: gz_run4.sh <label> <a|b|c> <x> <y> <small|medium|large> <container>",
    "usage: gz_run5.sh <label> <a|b|c> <map number> <small|medium|large> <container>")
(SP / "bld/gz_run5.sh").write_text(t, encoding="utf-8", newline="\n")
print("gz_run5.sh written")
