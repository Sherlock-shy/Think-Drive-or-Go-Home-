"""Put the settings of the 12 Gazebo runs into a copy of the repo: the small battery in tdgh.yaml, and a start inside the house in the
README's and the setup guide's launch command. Also corrects an outdated comment in dqn.py. Goes on top of apply_driving_fixes.py. Keeps each file's line endings.
Usage: python apply_run_settings.py <repo root>      (the real repo only after Ho's OK)"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
START = "x_pose:=6.3 y_pose:=1.0"
EDITS = {
    "ros2_ws/src/tdgh_ros/config/tdgh.yaml": [
        ('''    # PLACEHOLDER numbers until Jiayi's model is calibrated
    capacity_wh: 20.0
    drive_wh_per_m: 0.5
    idle_w: 5.0
''', '''    # sim2d's small battery (sim2d/config.py), which the networks were trained with
    capacity_wh: 1.1
    drive_wh_per_m: 0.01
    idle_w: 4.0
'''),
        ("    shield_margin_wh: 1.0\n", "    shield_margin_wh: 0.15   # as in sim2d\n"),
    ],
    "README.md": [
        ("ros2 launch tdgh_ros bringup.launch.py      # GUI at http://localhost:6080/vnc.html\n",
         f"ros2 launch tdgh_ros bringup.launch.py {START}      # starts in the office; GUI at http://localhost:6080/vnc.html\n"),
    ],
    "docs/ros_setup.md": [
        ('''source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py
```
''', f'''source install/setup.bash && cd ..
ros2 launch tdgh_ros bringup.launch.py {START}
```

The robot starts in the office and looks for the mug. Without `x_pose` and `y_pose` it starts outside the house.
'''),
    ],
    "core/policies/dqn.py": [
        ('''Ready and tested (tests/test_dqn.py): config, Q-network, replay buffer,
epsilon schedule, action selection, target sync, checkpoints and the Policy
wrapper. Your part: DQNAgent.compute_td_loss and DQNAgent.train_step are
stubs. The test_td_loss_* and test_train_step_* tests skip until you
implement them, then check them.
''', '''Config, Q-network, replay buffer, epsilon schedule, action selection, the
learning step (DQNAgent.compute_td_loss and DQNAgent.train_step), target sync,
checkpoints and the Policy wrapper. Tests: tests/test_dqn.py.
'''),
    ],
}

for rel, edits in EDITS.items():
    path = ROOT / rel
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    for old, new in edits:
        assert text.count(old) == 1, (rel, text.count(old), old)
        text = text.replace(old, new)
    path.write_bytes(text.replace("\n", "\r\n" if crlf else "\n").encode("utf-8"))
    print("changed", rel)
