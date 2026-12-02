"""Gazebo Harmonic + TurtleBot3 (waffle) + ROS bridge.

  ros2 launch tdgh_ros sim.launch.py world:=turtlebot3_house gui:=false

world: a name in turtlebot3_gazebo/worlds (without .world) or an absolute path.
Built from turtlebot3_gazebo's own pieces, but with a `gui` switch and a
world argument (the upstream world launch files always open the GUI).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _world_path(context):
    w = LaunchConfiguration("world").perform(context)
    if os.path.isabs(w):
        return w
    return os.path.join(get_package_share_directory("turtlebot3_gazebo"), "worlds", w + ".world")


def _gz_server(context):
    ros_gz_sim = get_package_share_directory("ros_gz_sim")
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": f"-r -s -v2 {_world_path(context)}",
                          "on_exit_shutdown": "true"}.items())]


def generate_launch_description():
    tb3_launch = os.path.join(get_package_share_directory("turtlebot3_gazebo"), "launch")
    ros_gz_sim = get_package_share_directory("ros_gz_sim")
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="turtlebot3_house"),
        DeclareLaunchArgument("gui", default_value="true", description="open the Gazebo GUI"),
        DeclareLaunchArgument("x_pose", default_value="-2.0"),
        DeclareLaunchArgument("y_pose", default_value="-0.5"),
        SetEnvironmentVariable("TURTLEBOT3_MODEL", os.environ.get("TURTLEBOT3_MODEL", "waffle")),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH",
                                  os.path.join(get_package_share_directory("turtlebot3_gazebo"), "models")),
        OpaqueFunction(function=_gz_server),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": "-g -v2", "on_exit_shutdown": "true"}.items(),
            condition=IfCondition(LaunchConfiguration("gui"))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3_launch, "robot_state_publisher.launch.py")),
            launch_arguments={"use_sim_time": "true"}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3_launch, "spawn_turtlebot3.launch.py")),
            launch_arguments={"x_pose": LaunchConfiguration("x_pose"),
                              "y_pose": LaunchConfiguration("y_pose")}.items()),
    ])
