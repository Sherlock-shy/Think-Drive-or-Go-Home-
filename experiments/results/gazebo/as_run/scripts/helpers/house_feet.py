"""Run in the container: take the solid, 4 cm high feet off the two kitchen cafe tables (the laser, 18 cm up, cannot see them).
A backup of the house model is kept in /tmp/house_model.sdf.orig. Usage: python3 house_feet.py off | on"""
import re, shutil, sys
from pathlib import Path
F = Path("/opt/ros/jazzy/share/turtlebot3_gazebo/models/turtlebot3_house/model.sdf"); B = Path("/tmp/house_model.sdf.orig")
if sys.argv[1] == "on":
    if B.exists(): shutil.copy(B, F)
    print("house model as shipped:", F.read_text().count("<collision name='base'>"), "solid table feet")
else:
    if not B.exists(): shutil.copy(F, B)
    s = B.read_text(); t, n = re.subn(r"\n\s*<collision name='base'>.*?</collision>", "", s, flags=re.S)
    assert n == 2 and len(s) - len(t) < 800, (n, len(s) - len(t))
    F.write_bytes(t.encode()); print("table feet made passable:", n)
