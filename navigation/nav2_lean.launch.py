"""nav2_lean.launch.py - the part of Nav2 the dashboard uses, and nothing else (used by autonomy.launch.py with nav2:=true).

Same nodes, parameters and remappings as nav2_bringup's navigation_launch.py, but without
  waypoint_follower  (nav2_supervisor.py sends NavigateToPose goals itself; mission.py is not used with the dashboard)
  behavior_server    (navigate_to_pose_no_recovery.xml has no recovery behaviours)
  smoother_server    (Smac's own smoothing is on, the tree never calls the smoother)
That is three processes and their lifecycle bonds less on a Jetson that was at 100 % CPU (measured 21 Dec 2026).
Planner (Smac Hybrid-A*) and controller (Regulated Pure Pursuit) are untouched: they come from nav2_params.yaml.
mission.py and the plain Nav2 mode still use the full navigation_launch.py.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml

LEAN_NODES = ["controller_server", "planner_server", "bt_navigator", "velocity_smoother"]


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    params_file = LaunchConfiguration("params_file")
    log_level = LaunchConfiguration("log_level")
    remappings = [("/tf", "tf"), ("/tf_static", "tf_static")]
    configured_params = ParameterFile(
        RewrittenYaml(source_file=params_file, root_key="",
                      param_rewrites={"use_sim_time": use_sim_time, "autostart": autostart}, convert_types=True),
        allow_substs=True)
    args = ["--ros-args", "--log-level", log_level]

    return LaunchDescription([
        SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("autostart", default_value="true"),
        DeclareLaunchArgument("params_file", default_value=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nav2_params.yaml")),
        DeclareLaunchArgument("use_composition", default_value="False", description="ignored: kept so the arguments of navigation_launch.py work"),
        DeclareLaunchArgument("log_level", default_value="info"),
        Node(package="nav2_controller", executable="controller_server", output="screen", parameters=[configured_params],
             arguments=args, remappings=remappings + [("cmd_vel", "cmd_vel_nav")]),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen",
             parameters=[configured_params], arguments=args, remappings=remappings),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen",
             parameters=[configured_params], arguments=args, remappings=remappings),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother", output="screen",
             parameters=[configured_params], arguments=args,
             remappings=remappings + [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", arguments=args,
             parameters=[{"use_sim_time": use_sim_time}, {"autostart": autostart}, {"node_names": LEAN_NODES}]),
    ])
