"""Everything: Gazebo + TurtleBot3 + slam_toolbox + Nav2 + RViz (+ our nodes).

  ros2 launch tdgh_ros bringup.launch.py                       # full stack, stub components
  ros2 launch tdgh_ros bringup.launch.py tdgh:=false           # sim + SLAM + Nav2 only
  ros2 launch tdgh_ros bringup.launch.py gui:=false rviz:=false  # headless

Other arguments are passed through to sim.launch.py and tdgh_nodes.launch.py.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    here = os.path.join(get_package_share_directory("tdgh_ros"), "launch")
    rviz_cfg = os.path.join(get_package_share_directory("nav2_bringup"), "rviz", "nav2_default_view.rviz")

    def include(name, **kw):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(here, name)), **kw)

    return LaunchDescription([
        DeclareLaunchArgument("tdgh", default_value="true", description="start our nodes"),
        DeclareLaunchArgument("rviz", default_value="true"),
        include("sim.launch.py"),
        include("slam.launch.py"),
        # Nav2 needs map->odom from SLAM before its costmaps can activate.
        TimerAction(period=5.0, actions=[include("nav2.launch.py")]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz_cfg],
             parameters=[{"use_sim_time": True}], output="log",
             condition=IfCondition(LaunchConfiguration("rviz"))),
        TimerAction(period=10.0, actions=[include("tdgh_nodes.launch.py",
                                                  condition=IfCondition(LaunchConfiguration("tdgh")))]),
    ])
