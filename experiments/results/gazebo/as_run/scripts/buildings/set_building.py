"""Put a building's objects, floor area and the battery into a copy of tdgh.yaml. Usage: set_building.py <tdgh.yaml> <building.json> <capacity>"""
import json, re, sys
path, info, capacity = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3]
text = open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")
def sub(pattern, new):
    global text
    text, n = re.subn(pattern, lambda m: new, text, flags=re.M)
    assert n == 1, (n, pattern)
sub(r"^    capacity_wh: \S+$", f"    capacity_wh: {capacity}")
sub(r"^    objects_world: turtlebot3_house\b.*$", f"    objects_world: {info['name']}")
sub(r"^    map_area_m2: 108\.0\b.*$", f"    map_area_m2: {info['map_area_m2']}")
sub(r"^    objects:\n(?:      .*\n)+", "    objects:\n" + "".join(f'      - "{o}"\n' for o in info["objects"]))
open(path, "w", encoding="utf-8", newline="\n").write(text)
