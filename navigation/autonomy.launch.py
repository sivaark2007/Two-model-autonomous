"""autonomy.launch.py - host side of the full autonomous stack (ROS 2 Humble, Jetson).

Starts, in one launch:
  1. ZED 2i wrapper (live camera or SVO)  -> images, depth, point cloud, odom -> zed_camera_link
  2. static TF  zed_camera_link -> base_link  (rear axle centre, ground level)
  3. RTAB-Map in LOCALIZATION mode on ~/maps/loop1.db -> map -> odom
  4. map_server with ~/maps/loop1_2d.yaml -> /map  (Nav2 global costmap)   [not with behaviour:=true]
  5. Nav2 [not with behaviour:=true: that saves a lot of Jetson load] (planner, pure-pursuit controller, BT navigator, waypoint follower, velocity smoother)
  6. safety_gate.py  /cmd_vel + perception distances -> /cmd_vel_safe (what the vehicle obeys)
     lane:=assist | follow  puts lane_follower.py between Nav2 and the safety gate (see navigation/README.md)
  7. bridge:=true    vehicle_bridge.py sends /cmd_vel_safe and the steering angle to the STM32 boards
  7b. nav2:=true     nav2_supervisor.py: the destination comes from the dashboard, Nav2 plans and steers, and its command
                     reaches the safety gate only while the position on the map is trusted (in place of mission.py)
  8. behaviour:=true behaviour_planner.py drives the route by the driving rules, in place of Nav2 + mission.py
                     live:=true = no map route at all: the road is built live from the camera's lane estimate
                     (route_waypoints:=..., route:=A,B,C, route_line:=left_lane|road_middle, passing:=true)
  7. RViz (Nav2 default view)

The perception node (YOLO + TwinLiteNet) runs in the Docker container and only subscribes to the
ZED topics published here, see start_autonomy.sh.

  ros2 launch autonomy.launch.py                                  # live camera
  ros2 launch autonomy.launch.py svo_path:=$HOME/svo/loop1.svo2   # replay a recording
  ros2 launch autonomy.launch.py lane:=assist                     # Nav2 route + lane centring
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
MAPS = os.path.expanduser("~/maps")

# Camera position relative to base_link (rear axle centre, ground): defaults are a guess until measured.
# Set once with the launch arguments cam_x / cam_z (start_autonomy.sh: CAM_X, CAM_HEIGHT); used by the base_link TF
# and by the behaviour planner, so they cannot disagree.
CAM_X, CAM_Z = 1.85, 1.10

# ZED settings that lower the load (zed_tune:=light). 30 Hz grab: pictures are ~35 ms fresher than at 15 Hz (measured
# 2026-12-18: picture -> gate 226 -> 160 ms) and perception FPS did not drop; the point cloud stays at 5 Hz. Names as in the stereolabs wrapper; the wrapper's own
# "param_overrides" argument takes name:=value pairs separated by ";".
ZED_LIGHT = ["general.grab_frame_rate:=30", "general.pub_frame_rate:=30.0", "depth.point_cloud_freq:=5.0",
             # RTAB-Map does the loop closing and owns map -> odom: the ZED must not reset or jump its own odometry
             "pos_tracking.area_memory:=false", "pos_tracking.reset_odom_with_loop_closure:=false"]
ZED_FLAT = ["pos_tracking.two_d_mode:=true", "pos_tracking.fixed_z_value:=0.0"]       # zed_tune:=flat adds this: no Z drift


def behaviour_node(context):
    """behaviour_planner.py with the route options that were given (empty ones keep the node's own defaults)."""
    get = lambda name: LaunchConfiguration(name).perform(context)      # noqa: E731
    cmd = ["python3", "-u", os.path.join(HERE, "behaviour_planner.py"), "--ros-args",
           "-p", f"allow_passing:={'true' if get('passing').lower() == 'true' else 'false'}",
           "-p", f"live:={'true' if get('live').lower() == 'true' else 'false'}",
           "-p", f"cam_x:={get('cam_x')}"]
    if get("autostart").lower() == "true":
        cmd += ["-p", "autostart:=true"]
    if get("nav").lower() == "true":
        cmd += ["-p", "nav:=true", "-p", "require_localized:=true"]       # the map position is trusted only while LOCALIZED
    for arg, param in (("route_waypoints", "waypoints"), ("route", "route"), ("route_line", "route_line"), ("route_file", "route_file")):
        if get(arg):
            cmd += ["-p", f"{param}:={get(arg)}"]
    return cmd


BEHAVIOUR_ARGS = [
    DeclareLaunchArgument("behaviour", default_value="false",
                          description="true = behaviour_planner.py drives the route by the driving rules (not Nav2 / mission.py)"),
    DeclareLaunchArgument("passing", default_value="false", description="true = it may pass a standing vehicle on the right"),
    DeclareLaunchArgument("live", default_value="false",
                          description="true = no map route: the road comes live from the lane estimate (needs perception and the camera odometry)"),
    DeclareLaunchArgument("autostart", default_value="false",
                          description="true = the behaviour planner decides at once, without /behaviour/go (watch-only dashboard)"),
    DeclareLaunchArgument("nav", default_value="false",
                          description="true = navigator.py plans the route to a destination chosen on the dashboard (behaviour:=true, live:=false)"),
    DeclareLaunchArgument("nav2", default_value="false",
                          description="true = nav2_supervisor.py: destination from the dashboard, Nav2 plans and steers (behaviour:=false, lane:=off)"),
    DeclareLaunchArgument("mapping", default_value="false",
                          description="true = RTAB-Map BUILDS the map db (make_map.sh): only ZED, base_link and RTAB-Map start; the file must not exist"),
    DeclareLaunchArgument("map_waypoints", default_value="",
                          description="waypoint file of the map for the dashboard's roads (empty = ~/maps/waypoints_nav.yaml)"),
    DeclareLaunchArgument("localize", default_value="true",
                          description="false = no RTAB-Map; only with behaviour:=true live:=true, which need no map"),
    DeclareLaunchArgument("cam_x", default_value=str(CAM_X), description="camera distance in front of the rear axle (m)"),
    DeclareLaunchArgument("cam_z", default_value=str(CAM_Z), description="camera lens height above the ground (m)"),
    DeclareLaunchArgument("zed_tune", default_value="none",
                          description="none | light (15 Hz, point cloud 5 Hz) | flat (light + ZED position kept on a plane: no Z drift)"),
    DeclareLaunchArgument("rtab_sync", default_value="0.05",
                          description="RTAB-Map approx_sync_max_interval (s): pictures further apart than this are not paired"),
    DeclareLaunchArgument("rtab_qos", default_value="",
                          description="RTAB-Map image subscription QoS: empty = launch default, 1 reliable, 2 best effort"),
    DeclareLaunchArgument("zed_extra", default_value="",
                          description="extra ZED wrapper settings for experiments: name:=value pairs separated by ';'"),
    DeclareLaunchArgument("rtab_extra", default_value="",
                          description="extra RTAB-Map arguments for experiments, e.g. '--Rtabmap/DetectionRate 0.5'"),
    DeclareLaunchArgument("rtab_3dof", default_value="false", description="true = RTAB-Map registers in 2D only (Reg/Force3DoF)"),
    DeclareLaunchArgument("route_waypoints", default_value="", description="waypoint file of the map, e.g. ~/maps/waypoints_nav.yaml"),
    DeclareLaunchArgument("route", default_value="", description="waypoint names in driving order, e.g. A,B,C,D (empty = file order)"),
    DeclareLaunchArgument("route_line", default_value="", description="left_lane | road_middle: what the route points lie on"),
    DeclareLaunchArgument("route_file", default_value="", description="a route .json file, used when route_waypoints is empty"),
]


def wp_args(context):
    """-p waypoints:=<file> for navigator.py / nav2_supervisor.py when the map has its own waypoint file."""
    wp = LaunchConfiguration("map_waypoints").perform(context)
    return ["-p", f"waypoints:={wp}"] if wp else []


def gate_and_lane(context):
    """Safety gate, plus lane_follower.py in front of it when lane:=assist or lane:=follow."""
    lane = LaunchConfiguration("lane").perform(context)
    if lane not in ("off", "assist", "follow"):
        raise RuntimeError(f"lane:={lane} is not valid, use off | assist | follow")
    req = LaunchConfiguration("require_perception").perform(context)
    behaviour = LaunchConfiguration("behaviour").perform(context).lower() == "true"
    if behaviour and lane != "off":
        raise RuntimeError("behaviour:=true and lane:=assist/follow cannot be used together: both would drive")
    nav2 = LaunchConfiguration("nav2").perform(context).lower() == "true"
    if nav2 and (behaviour or lane != "off"):
        raise RuntimeError("nav2:=true needs behaviour:=false and lane:=off: Nav2 alone plans and steers")
    cmd_topic = "/cmd_vel_nav2" if nav2 else "/cmd_vel_behaviour" if behaviour else "/cmd_vel" if lane == "off" else "/cmd_vel_lane"
    acts = [ExecuteProcess(
        cmd=["python3", "-u", os.path.join(HERE, "safety_gate.py"), "--ros-args",
             "-p", f"require_perception:={req}", "-p", f"cmd_topic:={cmd_topic}"],
        name="safety_gate", output="screen")]
    if lane != "off":
        acts.append(ExecuteProcess(
            cmd=["python3", "-u", os.path.join(HERE, "lane_follower.py"), "--ros-args", "-p", f"mode:={lane}"],
            name="lane_follower", output="screen"))
    if behaviour:
        acts.append(ExecuteProcess(cmd=behaviour_node(context), name="behaviour_planner", output="screen"))
    if LaunchConfiguration("nav").perform(context).lower() == "true":
        if not behaviour or LaunchConfiguration("live").perform(context).lower() == "true":
            raise RuntimeError("nav:=true needs behaviour:=true and live:=false (the route is on the map)")
        acts.append(ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "navigator.py")] + (["--ros-args"] + wp_args(context) if wp_args(context) else []),
                                   name="navigator", output="screen"))
    if nav2:        # Nav2's /cmd_vel goes through the supervisor (localized or not) before the gate sees it
        acts.append(ExecuteProcess(
            cmd=["python3", "-u", os.path.join(HERE, "nav2_supervisor.py"), "--ros-args",
                 "-p", f"params:={LaunchConfiguration('params').perform(context)}"] + wp_args(context),
            name="nav2_supervisor", output="screen"))
    if LaunchConfiguration("bridge").perform(context).lower() == "true":     # talk to the three STM32 boards
        acts.append(ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "vehicle_bridge.py")],
                                   name="vehicle_bridge", output="screen"))
    return acts


def zed_overrides(context):
    tune = LaunchConfiguration("zed_tune").perform(context)
    if tune not in ("none", "light", "flat"):
        raise RuntimeError(f"zed_tune:={tune} is not valid, use none | light | flat")
    pairs = ["svo.use_svo_timestamps:=false"]      # recordings: publish with today's clock (else TF/RTAB-Map/Nav2 mismatch)
    if tune in ("light", "flat"):
        pairs += ZED_LIGHT
    if tune == "flat":
        pairs += ZED_FLAT
    pairs += [p.strip() for p in LaunchConfiguration("zed_extra").perform(context).split(";") if p.strip()]
    return pairs


def host_stack(context):
    """ZED, base_link, RTAB-Map - and, when no behaviour planner drives, the map server and Nav2."""
    L = LaunchConfiguration
    get = lambda name: L(name).perform(context)        # noqa: E731
    behaviour = get("behaviour").lower() == "true"
    acts = []

    # 1. ZED wrapper. publish_map_tf=false: RTAB-Map owns map -> odom (two publishers = jumping TF).
    acts.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("zed_wrapper"), "launch", "zed_camera.launch.py"])),
        launch_arguments={"camera_model": "zed2i", "svo_path": get("svo_path"),
                          "publish_tf": "true", "publish_map_tf": "false",
                          "param_overrides": ";".join(zed_overrides(context))}.items()))

    # 2. base_link hangs below/behind the camera.
    acts.append(Node(
        package="tf2_ros", executable="static_transform_publisher", name="camera_to_base_link",
        arguments=["--x", str(-float(get("cam_x"))), "--y", "0", "--z", str(-float(get("cam_z"))),
                   "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "zed_camera_link", "--child-frame-id", "base_link"]))

    mapping = get("mapping").lower() == "true"
    if mapping and os.path.exists(get("db")):
        raise RuntimeError(f"mapping:=true would erase {get('db')}: choose a new MAP_NAME")
    if get("localize").lower() == "false" and not mapping:
        if not (behaviour and get("live").lower() == "true"):
            raise RuntimeError("localize:=false works only with behaviour:=true live:=true")
        return acts

    # 3. RTAB-Map localization (same settings as ~/buggy_slam/buggy_slam.launch.py).
    rtab = {
        "rgb_topic": "/zed/zed_node/rgb/color/rect/image",
        "depth_topic": "/zed/zed_node/depth/depth_registered",
        "camera_info_topic": "/zed/zed_node/rgb/color/rect/camera_info",
        "odom_topic": "/zed/zed_node/odom",
        "frame_id": "zed_camera_link", "visual_odometry": "false",
        "approx_sync": "true", "approx_sync_max_interval": get("rtab_sync"), "database_path": get("db"),
        "localization": "false" if mapping else "true", "publish_tf_map": "true",
        "map_topic": "/rtabmap/grid_map",   # /map comes from map_server (fixed, same frame)
        "rtabmap_viz": "false", "rviz": "false",
    }
    if get("rtab_qos"):
        rtab["qos"] = get("rtab_qos")
    args = ["--delete_db_on_start"] if mapping else []      # (the db does not exist: checked above)
    if get("rtab_3dof").lower() == "true":
        args.append("--Reg/Force3DoF true")
    if get("rtab_extra").strip():
        args.append(get("rtab_extra").strip())
    if args:
        rtab["rtabmap_args"] = " ".join(args)
    acts.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("rtabmap_launch"), "launch", "rtabmap.launch.py"])),
        launch_arguments=rtab.items()))

    if mapping:
        return acts
    if not behaviour:       # the behaviour planner needs neither the 2D map nor Nav2: that is a lot of load saved
        acts.append(Node(
            package="nav2_map_server", executable="map_server", name="map_server", output="screen",
            parameters=[{"yaml_filename": get("map"), "use_sim_time": False}]))
        acts.append(Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_map",
            output="screen", parameters=[{"autostart": True, "node_names": ["map_server"], "use_sim_time": False}]))
        if get("nav2").lower() == "true":       # the dashboard: only the planner, the controller and the tree (nav2_lean.launch.py)
            nav2_launch = PathJoinSubstitution([HERE, "nav2_lean.launch.py"])
        else:                                   # mission.py needs the waypoint follower too: the full Nav2
            nav2_launch = PathJoinSubstitution([FindPackageShare("nav2_bringup"), "launch", "navigation_launch.py"])
        acts.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav2_launch),
            launch_arguments={"params_file": get("params"), "use_sim_time": "false",
                              "autostart": "true", "use_composition": "False"}.items()))
    return acts


def generate_launch_description():
    L = LaunchConfiguration
    args = [
        DeclareLaunchArgument("svo_path", default_value="live"),
        DeclareLaunchArgument("db", default_value=os.path.join(MAPS, "loop1.db")),
        DeclareLaunchArgument("map", default_value=os.path.join(MAPS, "loop1_2d_nav.yaml")),
        DeclareLaunchArgument("params", default_value=os.path.join(HERE, "nav2_params.yaml")),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("require_perception", default_value="true",
                              description="safety gate stops the buggy if perception goes silent"),
        DeclareLaunchArgument("lane", default_value="off",
                              description="off | assist (Nav2 + lane centring) | follow (lane only, no route)"),
        DeclareLaunchArgument("bridge", default_value="false",
                              description="true = start vehicle_bridge.py (commands to the steering/throttle/brake boards)"),
    ] + BEHAVIOUR_ARGS

    stack = OpaqueFunction(function=host_stack)

    # 6. Safety gate between Nav2 and the vehicle (and the optional lane follower in front of it).
    gate = OpaqueFunction(function=gate_and_lane)

    # 7. RViz
    rviz = Node(
        package="rviz2", executable="rviz2", name="rviz2", output="log",
        arguments=["-d", os.path.join(HERE, "autonomy.rviz")],   # map + path + camera/lanes/depth + 3D objects
        condition=IfCondition(L("rviz")))

    return LaunchDescription(args + [stack, gate, rviz])
