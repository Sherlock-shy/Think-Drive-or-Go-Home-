"""Nav2 servers for SLAM-time navigation (no AMCL, no map_server).

We start the servers ourselves because Nav2 1.3.13's navigation_launch.py also
starts route_server and docking_server, which the TurtleBot3 params don't
configure, so the lifecycle manager would fail. Remappings mirror that file.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml

# (package, executable, extra remappings)
LIFECYCLE_NODES = [
    ("nav2_controller", "controller_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_velocity_smoother", "velocity_smoother", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_collision_monitor", "collision_monitor", []),
    ("nav2_bt_navigator", "bt_navigator", []),
]
NODE_NAMES = [exe for _, exe, _ in LIFECYCLE_NODES]
TF_REMAPS = [("/tf", "tf"), ("/tf_static", "tf_static")]


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    default_params = os.path.join(get_package_share_directory("tdgh_ros"), "config", "nav2_params.yaml")
    params = ParameterFile(
        RewrittenYaml(source_file=LaunchConfiguration("params_file"), root_key="",
                      param_rewrites={"use_sim_time": use_sim_time}, convert_types=True),
        allow_substs=True)

    nodes = [
        Node(package=pkg, executable=exe, name=exe, output="screen",
             parameters=[params], remappings=TF_REMAPS + extra)
        for pkg, exe, extra in LIFECYCLE_NODES
    ]
    lifecycle_manager = Node(
        package="nav2_lifecycle_manager", executable="lifecycle_manager",
        name="lifecycle_manager_navigation", output="screen",
        parameters=[{"use_sim_time": use_sim_time, "autostart": True, "node_names": NODE_NAMES}])

    return LaunchDescription([
        SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("params_file", default_value=default_params),
        SetParameter(name="use_sim_time", value=use_sim_time),  # reaches every node below
        *nodes,
        lifecycle_manager,
    ])