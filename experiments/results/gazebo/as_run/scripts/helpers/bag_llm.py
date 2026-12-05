"""Summarise a live-LLM Gazebo run from its rosbag (run inside the container, ROS sourced).

Prints, in sim time: every decision (requested and executed action, shield, Q-values, the 8 inputs),
every LLM energy event (duration and energy), every WARN/ERROR and our nodes' INFO lines on /rosout,
then totals: actions, asks, LLM latency and energy, battery, distance driven, outcome.
Usage: python3 bag_llm.py /tmp/testrun4_bag
"""
import math
import statistics
import sys
from collections import Counter

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

ACT = {0: "FOLLOW", 1: "ASK_WAIT", 2: "ASK_DRIVE", 3: "RETURN_DOCK", 255: "STOP"}
LEVEL = {10: "DEBUG", 20: "INFO", 30: "WARN", 40: "ERROR", 50: "FATAL"}
OURS = ("mission_node", "llm_node", "policy_node", "planner_node", "battery_node", "object_node",
        "frontier_node", "episode_logger_node", "localization_node")
INPUTS = ("bat", "dock", "expl", "nfront", "angle", "ambig", "lat", "gap")

reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="mcap"),
            rosbag2_py.ConverterOptions("", ""))
types = {t.name: t.type for t in reader.get_all_topics_and_types()}
want = [t for t in ("/rosout", "/tdgh/decision", "/tdgh/energy_events", "/tdgh/battery",
                    "/tdgh/episode_outcome", "/tdgh/object_found", "/odom") if t in types]
reader.set_filter(rosbag2_py.StorageFilter(topics=want))
cls = {t: get_message(types[t]) for t in want}

lines, decisions, events, battery, odom = [], [], [], [], []
outcome, found_at = None, None
while reader.has_next():
    topic, data, stamp = reader.read_next()
    t = stamp / 1e9
    m = deserialize_message(data, cls[topic])
    if topic == "/rosout":
        name = m.name.split(".")[-1]
        if m.level >= 30 or (m.level == 20 and name in OURS):
            lines.append((t, f"{LEVEL.get(m.level, m.level):5} {name}: {m.msg[:230]}"))
    elif topic == "/tdgh/decision":
        decisions.append(m)
        obs = " ".join(f"{k}={v:.3f}" for k, v in zip(INPUTS, m.observation))
        q = " ".join(f"{v:.2f}" for v in m.q_values)
        lines.append((t, f"DECISION step {m.step}: {ACT.get(m.requested_action)} -> {ACT.get(m.action)}"
                         f" shield={m.shield_intervened} policy={m.policy} q=[{q}] | {obs}"))
    elif topic == "/tdgh/energy_events":
        events.append((t, m))
        lines.append((t, f"ENERGY {m.source}: {m.duration_s:.3f} s, {m.energy_wh * 1000:.3f} mWh"))
    elif topic == "/tdgh/battery":
        battery.append((t, m))
    elif topic == "/tdgh/episode_outcome":
        outcome = (t, m.data)
        lines.append((t, f"OUTCOME {m.data}"))
    elif topic == "/tdgh/object_found" and m.data and found_at is None:
        found_at = t
        lines.append((t, "OBJECT FOUND"))
    elif topic == "/odom":
        odom.append((t, m.pose.pose.position.x, m.pose.pose.position.y))

t0 = min([t for t, _ in lines] + [t for t, *_ in odom] or [0.0])
print("=== timeline (sim s since the first message) ===")
for t, text in sorted(lines, key=lambda x: x[0]):
    print(f"{t - t0:8.1f}  {text}")

print("\n=== totals ===")
print("decisions:", len(decisions), "| executed:", dict(Counter(ACT.get(d.action) for d in decisions)),
      "| requested:", dict(Counter(ACT.get(d.requested_action) for d in decisions)),
      "| shield interventions:", sum(d.shield_intervened for d in decisions))
asks = [d for d in decisions if d.action in (1, 2)]
print("asks executed:", len(asks), "| LLM energy events:", len(events))
if events:
    dur = [m.duration_s for _, m in events]
    print(f"LLM latency s: min {min(dur):.3f} median {statistics.median(dur):.3f} max {max(dur):.3f}"
          f" | energy total {sum(m.energy_wh for _, m in events) * 1000:.3f} mWh")
if decisions:
    lat_in = [d.observation[6] for d in decisions if len(d.observation) > 6]
    print("latency input (x 30 s):", " ".join(f"{v * 30:.2f}" for v in lat_in))
if battery:
    (ta, a), (tb, b) = battery[0], battery[-1]
    print(f"battery: {a.remaining_wh:.4f} of {a.capacity_wh:.2f} Wh at start -> {b.remaining_wh:.4f} Wh"
          f" ({b.fraction:.3f}) at the end, depleted={b.depleted}")
if len(odom) > 1:
    dist = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1), (_, x2, y2) in zip(odom, odom[1:]))
    print(f"distance driven (odom): {dist:.2f} m over {odom[-1][0] - odom[0][0]:.0f} sim s")
print("object found at:", f"{found_at - t0:.1f} s" if found_at else "never",
      "| outcome:", f"{outcome[1]} at {outcome[0] - t0:.1f} s" if outcome else "none")
