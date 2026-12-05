"""Our nodes: frontier, object, planner (A*), localization (PF), battery, LLM, policy, mission,
and the episode logger.

  ros2 launch tdgh_ros tdgh_nodes.launch.py policy:=dqn checkpoint:=/ws/repo/experiments/results/<run>/final.pt
  ros2 launch tdgh_ros tdgh_nodes.launch.py target_object:=laptop
  ros2 launch tdgh_ros tdgh_nodes.launch.py policy:=dqn llm_backend:=live run_label:=dqn_live_1
  ros2 launch tdgh_ros tdgh_nodes.launch.py llm_backend:=recorded llm_cache_path:=/ws/repo/data/llm_cache/llama3.2-3b.jsonl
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
        DeclareLaunchArgument("llm_cache_path", default_value="",
                              description="answer cache to replay (llm_backend:=recorded)"),
        DeclareLaunchArgument("use_custom_planner", default_value="true",
                              description="drive own A* paths via Nav2 FollowPath; false: Nav2's own planner"),
        DeclareLaunchArgument("target_object", default_value="mug",
                              description="what to find: a target in object_node's objects (tdgh.yaml)"),
        DeclareLaunchArgument("world", default_value="turtlebot3_house",
                              description="Gazebo world, as in sim.launch.py; object_node's list must label it"),
        DeclareLaunchArgument("x_pose", default_value="-2.0",
                              description="Gazebo spawn x, as in sim.launch.py (the map frame starts there)"),
        DeclareLaunchArgument("y_pose", default_value="-0.5",
                              description="Gazebo spawn y, as in sim.launch.py"),
        DeclareLaunchArgument("run_label", default_value="",
                              description="a name for this run in the episode log (episode_logger_node)"),
        node("frontier_node"),
        node("object_node", {"target_object": lc("target_object"), "world": lc("world"),
                             "spawn_x": ParameterValue(lc("x_pose"), value_type=float),
                             "spawn_y": ParameterValue(lc("y_pose"), value_type=float)}),
        node("planner_node"),
        node("localization_node"),
        node("battery_node"),
        node("llm_node", {"backend": lc("llm_backend"),
                          "cache_path": ParameterValue(lc("llm_cache_path"), value_type=str)}),
        node("policy_node", {"policy": lc("policy"),
                             "checkpoint": ParameterValue(lc("checkpoint"), value_type=str)}),
        node("mission_node", {"use_custom_planner": ParameterValue(lc("use_custom_planner"), value_type=bool),
                              "target_object": lc("target_object")}),
        node("episode_logger_node", {"run_label": ParameterValue(lc("run_label"), value_type=str),
                                     "llm_backend": lc("llm_backend"), "target_object": lc("target_object")}),
    ])
