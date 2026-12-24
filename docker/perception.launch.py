"""Starts everything that used to need three terminals:
   1. the perception node (live ZED camera or an SVO recording)
   2. the static TF  zed_camera_link -> zed_left_camera_optical_frame
   3. RViz2 with rviz/perception.rviz
When the perception node exits (Ctrl+C, or end of an SVO file) everything stops.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

APP = os.environ.get("APP_DIR", "/app")


def perception(context):
    mode = LaunchConfiguration("mode").perform(context)
    if mode == "svo":
        svo = LaunchConfiguration("svo_file").perform(context)
        cmd = ["python3", "-u", f"{APP}/scripts/svo_integrated_ros.py", svo]
    else:
        cmd = ["python3", "-u", f"{APP}/scripts/live_integrated_ros_v2.py"]
    proc = ExecuteProcess(cmd=cmd, name="perception", output="screen", emulate_tty=True)
    stop_all = RegisterEventHandler(OnProcessExit(target_action=proc, on_exit=[EmitEvent(event=Shutdown())]))
    return [proc, stop_all]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="live", description="live | svo"),
        DeclareLaunchArgument("svo_file", default_value=""),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="zed_optical_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--roll", "-1.57079632679", "--pitch", "0", "--yaw", "-1.57079632679",
                       "--frame-id", "zed_camera_link", "--child-frame-id", "zed_left_camera_optical_frame"],
        ),
        Node(
            package="rviz2", executable="rviz2", name="rviz2", output="log",
            arguments=["-d", f"{APP}/rviz/perception.rviz"],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
        OpaqueFunction(function=perception),
    ])
