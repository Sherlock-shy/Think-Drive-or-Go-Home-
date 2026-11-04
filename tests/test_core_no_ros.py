"""Architecture rule: core/ must never import ROS."""
import pathlib


def test_core_has_no_ros_imports():
    core = pathlib.Path(__file__).resolve().parents[1] / "core"
    bad = [p for p in core.rglob("*.py") if "import rclpy" in p.read_text(encoding="utf-8")]
    assert not bad, bad
