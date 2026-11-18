"""Nav2 navigation servers for SLAM-time navigation (no AMCL, no map_server).

We start the servers ourselves instead of nav2_bringup/navigation_launch.py:
in Nav2 1.3.13 that file also starts route_server and docking_server, which
the TurtleBot3 params do not configure, and the lifecycle manager would then
fail to bring the stack up. Remappings mirror navigation_launch.py.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml

LIFECYCLE_NODES = [
    # (package, executable, extra remappings)
    ("nav2_controller", "controller_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_velocity_smoother", "velocity_smoother", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_collision_monitor", "collision_monitor", []),
    ("nav2_bt_navigator", "bt_navigator", []),
]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("tdgh_ros"), "config", "nav2_params.yaml")
    use_sim_time = LaunchConfiguration("use_sim_time")
    params = ParameterFile(
        RewrittenYaml(source_file=LaunchConfiguration("params_file"), root_key="",
                      param_rewrites={"use_sim_time": use_sim_time}, convert_types=True),
        allow_substs=True)
    tf_remaps = [("/tf", "tf"), ("/tf_static", "tf_static")]

    nodes = [
        Node(package=pkg, executable=exe, name=exe, output="screen",
             parameters=[params], remappings=tf_remaps + extra)
        for pkg, exe, extra in LIFECYCLE_NODES
    ]
    return LaunchDescription([
        SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("params_file", default_value=default_params),
        *nodes,
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", output="screen",
             parameters=[{"use_sim_time": use_sim_time, "autostart": True,
                          "node_names": [exe for _, exe, _ in LIFECYCLE_NODES]}]),
    ])
