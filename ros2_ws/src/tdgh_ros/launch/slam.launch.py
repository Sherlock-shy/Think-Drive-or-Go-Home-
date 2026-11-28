"""slam_toolbox (online async mapping) with our pinned params.

Publishes /map and the map->odom transform. Dock = map origin = spawn pose.

slam_toolbox is a "lifecycle node" in ROS 2 Jazzy. It starts in the
'unconfigured' state and does nothing until it is moved through two steps:

    unconfigured --configure--> inactive --activate--> active (mapping)

This file performs both steps automatically (autostart:=true), so the
node starts mapping as soon as you launch it.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, RegisterEventHandler
from launch.conditions import IfCondition
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    # --- Launch settings (can be overridden on the command line) -------------
    # Example: ros2 launch tdgh_ros slam.launch.py use_sim_time:=false
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    slam_params_file = LaunchConfiguration("slam_params_file")

    default_params_path = os.path.join(
        get_package_share_directory("tdgh_ros"), "config", "slam_params.yaml"
    )

    declare_use_sim_time = DeclareLaunchArgument("use_sim_time", default_value="true")
    declare_autostart = DeclareLaunchArgument("autostart", default_value="true")
    declare_params_file = DeclareLaunchArgument("slam_params_file", default_value=default_params_path)

    # --- The slam_toolbox node ------------------------------------------------
    slam_node = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace="",
        output="screen",
        parameters=[
            slam_params_file,
            {"use_sim_time": use_sim_time, "use_lifecycle_manager": False},
        ],
    )

    # --- Step 1: configure (unconfigured -> inactive) ---------------------------
    configure_slam = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(slam_node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        ),
        condition=IfCondition(autostart),
    )

    # --- Step 2: activate (inactive -> active) ----------------------------------
    # This only runs once step 1 has finished: it waits for the node to arrive
    # in the 'inactive' state, then asks it to activate.
    activate_slam = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(slam_node),
            transition_id=Transition.TRANSITION_ACTIVATE,
        )
    )
    activate_after_configure = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=slam_node,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                LogInfo(msg="slam_toolbox configured, activating"),
                activate_slam,
            ],
        ),
        condition=IfCondition(autostart),
    )

    # --- Put everything together ------------------------------------------------
    return LaunchDescription([
        declare_use_sim_time,
        declare_autostart,
        declare_params_file,
        slam_node,
        activate_after_configure,  # must be registered before configure runs
        configure_slam,
    ])