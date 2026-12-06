"""Read a Gazebo run's rosbag (inside the container) and save what the figure and the video need as a pickle.

Positions are in the map frame, times in sim seconds. Usage: python3 bag_extract.py <bag folder> <out.pkl>
"""
import bisect
import math
import pickle
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

TOPICS = ("/tf", "/tf_static", "/scan", "/map", "/plan", "/received_global_plan", "/tdgh/frontiers", "/tdgh/planned_path",
          "/tdgh/object_markers", "/tdgh/object_found", "/tdgh/battery", "/tdgh/decision", "/tdgh/energy_events",
          "/tdgh/episode_outcome", "/rosout")


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def se2(tr):
    return np.array([tr.translation.x, tr.translation.y, yaw(tr.rotation)])


def mul(a, b):  # pose a, then b in a's frame
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
types = {t.name: t.type for t in reader.get_all_topics_and_types()}
want = [t for t in TOPICS if t in types]
reader.set_filter(rosbag2_py.StorageFilter(topics=want))
cls = {t: get_message(types[t]) for t in want}

m2o, o2b, static = [], [], {}
out = {k: [] for k in ("maps", "frontiers", "paths", "battery", "decisions", "llm", "objects", "scans", "log")}
out["found_t"] = None
out["outcome"] = None
last_scan = -1e9
while reader.has_next():
    topic, data, stamp = reader.read_next()
    t = stamp / 1e9
    m = deserialize_message(data, cls[topic])
    if topic == "/tf":
        for tr in m.transforms:
            key = (tr.header.frame_id.strip("/"), tr.child_frame_id.strip("/"))
            if key == ("map", "odom"):
                m2o.append((t, se2(tr.transform)))
            elif key == ("odom", "base_footprint"):
                o2b.append((t, se2(tr.transform)))
    elif topic == "/tf_static":
        for tr in m.transforms:
            static[(tr.header.frame_id.strip("/"), tr.child_frame_id.strip("/"))] = se2(tr.transform)
    elif topic == "/map":
        out["maps"].append((t, m.info.width, m.info.height, m.info.resolution, m.info.origin.position.x,
                            m.info.origin.position.y, np.array(m.data, dtype=np.int8)))
    elif topic == "/scan":
        if t - last_scan >= 0.45:
            last_scan = t
            out["scans"].append((t, m.angle_min, m.angle_increment, m.range_max, np.array(m.ranges, dtype=np.float32)))
    elif topic == "/tdgh/frontiers":
        out["frontiers"].append((t, [(f.centroid.x, f.centroid.y, f.size) for f in m.frontiers]))
    elif topic in ("/tdgh/planned_path", "/received_global_plan"):
        out["paths"].append((t, topic, np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses]).reshape(-1, 2)))
    elif topic == "/tdgh/battery":
        out["battery"].append((t, m.fraction, m.remaining_wh, m.capacity_wh))
    elif topic == "/tdgh/decision":
        out["decisions"].append((t, m.step, m.requested_action, m.action, m.shield_intervened, list(m.observation),
                                 list(m.q_values), m.policy))
    elif topic == "/tdgh/energy_events":
        out["llm"].append((t, m.source, m.duration_s, m.energy_wh))
    elif topic == "/tdgh/object_markers":
        for k in m.markers:
            out["objects"].append((t, k.ns, k.id, k.type, k.action, k.header.frame_id, k.pose.position.x, k.pose.position.y, k.text))
    elif topic == "/tdgh/object_found":
        if m.data and out["found_t"] is None:
            out["found_t"] = t
    elif topic == "/tdgh/episode_outcome":
        out["outcome"] = (t, m.data)
    elif topic == "/rosout":
        name = m.name.split(".")[-1]
        if name in ("mission_node", "llm_node", "planner_node", "battery_node", "object_node") or m.level >= 30:
            out["log"].append((t, m.level, name, m.msg[:300]))

# robot pose in the map frame: the latest map->odom before each odom->base
pose = []
times = [t for t, _ in m2o]
for t, b in o2b:
    i = bisect.bisect_right(times, t) - 1
    if i >= 0:
        pose.append((t, *mul(m2o[i][1], b)))
out["pose"] = np.array(pose)
out["static"] = static
out["types"] = {k: types[k] for k in want}
pickle.dump(out, open(sys.argv[2], "wb"), protocol=4)
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in out.items() if k not in ("static", "types")})
print("static:", {f"{a}->{b}": v.round(3).tolist() for (a, b), v in static.items()})
