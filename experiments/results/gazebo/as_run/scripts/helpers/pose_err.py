"""How far is the robot's believed position from its true one in Gazebo, at the same sim time? Prints one line.
Runs in the container. Usage: python3 pose_err.py <spawn x> <spawn y>"""
import math
import re
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

sx, sy = float(sys.argv[1]), float(sys.argv[2])
rclpy.init()
n = Node("pose_err", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
buf = Buffer(); TransformListener(buf, n)
stop = threading.Event()
def spin():
    while not stop.is_set():
        rclpy.spin_once(n, timeout_sec=0.05)
th = threading.Thread(target=spin, daemon=True); th.start()
t_end = time.time() + 12
while time.time() < t_end:  # wait until the transforms arrive, then a little longer so the buffer covers Gazebo's stamp
    try:
        buf.lookup_transform("map", "base_footprint", Time()); break
    except Exception:
        time.sleep(0.1)
time.sleep(1.0)
msg = subprocess.run(["gz", "topic", "-e", "-n", "1", "-t", "/world/default/dynamic_pose/info"],
                     capture_output=True, text=True, timeout=15).stdout
sec = re.search(r"stamp\s*\{\s*(?:sec:\s*(\d+))?\s*(?:nsec:\s*(\d+))?", msg)
t_gz = int(sec.group(1) or 0) * 10**9 + int(sec.group(2) or 0)
body = next(p for p in msg.split("pose {")[1:] if '"waffle"' in p)
num = lambda part, key: float((re.search(rf"\b{key}:\s*(-?[\d.e+-]+)", part) or [0, "0"])[1])
pos, ori = body.split("orientation {")[0], body.split("orientation {")[1]
tx, ty = num(pos, "x"), num(pos, "y")
ta = 2 * math.atan2(num(ori, "z"), num(ori, "w"))
t, end = None, time.time() + 6
while t is None and time.time() < end:
    try:
        t = buf.lookup_transform("map", "base_footprint", Time(nanoseconds=t_gz))
    except Exception:
        time.sleep(0.1)
stop.set()
if t is None:
    print(f"true ({tx:.2f}, {ty:.2f}) believed: unknown at sim time {t_gz / 1e9:.1f}")
else:
    q = t.transform.rotation
    bx, by, ba = t.transform.translation.x + sx, t.transform.translation.y + sy, 2 * math.atan2(q.z, q.w)
    da = (ba - ta + math.pi) % (2 * math.pi) - math.pi
    print(f"true ({tx:.2f}, {ty:.2f}) believed ({bx:.2f}, {by:.2f}) off by {math.hypot(bx - tx, by - ty):.2f} m, {math.degrees(da):+.0f} deg")
sys.stdout.flush()
import os; os._exit(0)  # no waiting for the spin thread
