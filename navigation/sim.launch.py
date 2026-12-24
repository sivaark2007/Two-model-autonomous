"""sim.launch.py - the same Nav2 + safety gate as autonomy.launch.py, but with a simulated buggy
(fake_vehicle.py) on the real ~/maps/loop1_2d map. No camera, no vehicle needed.

  ros2 launch sim.launch.py                  # buggy starts at waypoint A
  ros2 launch sim.launch.py start:=C rviz:=false
Then:  python3 mission.py

Or the driving rules in place of mission.py (no camera here, so it sees nobody: keep-left, turns and the stop
at the end can be watched in RViz):
  ros2 launch sim.launch.py behaviour:=true route:=A,B,C,D
  ros2 topic pub --once /behaviour/go std_msgs/Bool "data: true"
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

HERE = os.path.dirname(os.path.abspath(__file__))


def gate_and_behaviour(context):
    """Safety gate; with behaviour:=true also behaviour_planner.py, which then drives in place of Nav2 + mission.py."""
    get = lambda name: LaunchConfiguration(name).perform(context)      # noqa: E731
    behaviour = get("behaviour").lower() == "true"
    nav2 = get("nav2").lower() == "true"
    if nav2 and behaviour:
        raise RuntimeError("nav2:=true and behaviour:=true cannot be used together: both would drive")
    acts = [ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "safety_gate.py"), "--ros-args",
                                "-p", "require_perception:=false",
                                "-p", f"cmd_topic:={'/cmd_vel_nav2' if nav2 else '/cmd_vel_behaviour' if behaviour else '/cmd_vel'}"],
                           name="safety_gate", output="screen")]
    if nav2:        # the dashboard's link to Nav2; the simulation has no RTAB-Map, so the map position is taken as it is
        acts.append(ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "nav2_supervisor.py"), "--ros-args",
                                        "-p", "require_localized:=false", "-p", f"params:={get('params')}"],
                                   name="nav2_supervisor", output="screen"))
    if behaviour:
        cmd = ["python3", "-u", os.path.join(HERE, "behaviour_planner.py"), "--ros-args", "-p", "require_camera:=false",
               "-p", f"waypoints:={get('route_waypoints')}"]
        for arg, param in (("route", "route"), ("route_line", "route_line")):
            if get(arg):
                cmd += ["-p", f"{param}:={get(arg)}"]
        acts.append(ExecuteProcess(cmd=cmd, name="behaviour_planner", output="screen"))
    return acts


def generate_launch_description():
    L = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=os.path.expanduser("~/maps/loop1_2d_nav.yaml")),
        DeclareLaunchArgument("params", default_value=os.path.join(HERE, "nav2_params.yaml")),
        DeclareLaunchArgument("start", default_value="A"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("behaviour", default_value="false",
                              description="true = behaviour_planner.py drives the waypoints (start: /behaviour/go), not mission.py"),
        DeclareLaunchArgument("nav2", default_value="false",
                              description="true = nav2_supervisor.py: destination from the dashboard (python3 dashboard.py), Nav2 plans and steers"),
        DeclareLaunchArgument("route_waypoints", default_value=os.path.expanduser("~/maps/waypoints.yaml")),
        DeclareLaunchArgument("route", default_value="", description="waypoint names in driving order, e.g. A,B,C,D"),
        DeclareLaunchArgument("route_line", default_value="", description="left_lane | road_middle"),
        # perfect localization in simulation: map == odom
        Node(package="tf2_ros", executable="static_transform_publisher", name="sim_map_odom",
             arguments=["--frame-id", "map", "--child-frame-id", "odom"]),
        ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "fake_vehicle.py"),
                            "--ros-args", "-p", ["start:=", L("start")]],
                       name="fake_vehicle", output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[{"yaml_filename": L("map")}]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_map",
             parameters=[{"autostart": True, "node_names": ["map_server"]}]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare("nav2_bringup"), "launch", "navigation_launch.py"])),
            launch_arguments={"params_file": L("params"), "use_sim_time": "false",
                              "autostart": "true", "use_composition": "False"}.items()),
        # no camera -> perception is not required; fake distances can be published by hand
        OpaqueFunction(function=gate_and_behaviour),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
             arguments=["-d", PathJoinSubstitution(
                 [FindPackageShare("nav2_bringup"), "rviz", "nav2_default_view.rviz"])],
             condition=IfCondition(L("rviz"))),
    ])
