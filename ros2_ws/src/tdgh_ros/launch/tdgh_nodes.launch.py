"""Our nodes: frontier, planner (A*), localization (PF), battery, LLM, policy, mission.

  ros2 launch tdgh_ros tdgh_nodes.launch.py policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("tdgh_ros"), "config", "tdgh.yaml")
    lc = LaunchConfiguration
    sim = {"use_sim_time": lc("use_sim_time")}

    def node(name, overrides=None):
        return Node(package="tdgh_ros", executable=name, name=name, output="screen",
                    parameters=[cfg, sim, overrides or {}])

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("policy", default_value="rule",
                              description="rule | dqn | never_ask | always_ask_wait | always_ask_drive | hand_tuned"),
        DeclareLaunchArgument("checkpoint", default_value="", description="DQN checkpoint (policy:=dqn)"),
        DeclareLaunchArgument("llm_backend", default_value="stub", description="stub | live | recorded"),
        DeclareLaunchArgument("use_custom_planner", default_value="false",
                              description="drive A* paths via Nav2 FollowPath instead of NavigateToPose"),
        DeclareLaunchArgument("target_object", default_value="chair"),
        node("frontier_node"),
        node("planner_node"),
        node("localization_node"),
        node("battery_node"),
        node("llm_node", {"backend": lc("llm_backend")}),
        node("policy_node", {"policy": lc("policy"),
                             "checkpoint": ParameterValue(lc("checkpoint"), value_type=str)}),
        node("mission_node", {"use_custom_planner": ParameterValue(lc("use_custom_planner"), value_type=bool),
                              "target_object": lc("target_object")}),
    ])
