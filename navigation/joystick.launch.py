"""joystick.launch.py - drive by hand with a PlayStation controller.

  ros2 launch joystick.launch.py                              # joystick -> safety gate -> vehicle bridge -> boards
  ros2 launch joystick.launch.py direct:=true                 # bench: joystick -> vehicle bridge (no safety gate)
  ros2 launch joystick.launch.py bridge:=false                # no boards: with sim.launch.py, or only to watch topics
  ros2 launch joystick.launch.py max_speed:=0.5 allow_reverse:=true
  ros2 launch joystick.launch.py require_perception:=true     # refuse to move unless the perception node is running
  ros2 launch joystick.launch.py axis_steer:=3                # steer with another stick axis (see below)

Steering with the RIGHT stick (for a controller whose left stick does not read "middle" left/right): the axis
number depends on the joystick driver. With joy_node and a PlayStation controller it is normally 3 (2 is the
L2 trigger); with game_controller_node or pygame it is 2. Check on /joy_drive/state: with a wrong number the
drive stays in CENTRE and never starts.

Controls: hold X = may move | left stick = speed and steering | O = stop | Square / Triangle = ready again.
Check first, with the drive wheels off the ground:  ros2 topic echo /joy_drive/state

Needs: sudo apt install ros-humble-joy   (and python3-serial for the bridge).
Do not run this together with autonomy.launch.py: both start a safety gate and a vehicle bridge.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def nodes(context):
    get = lambda name: LaunchConfiguration(name).perform(context)      # noqa: E731
    direct = get("direct").lower() == "true"
    reverse = "true" if get("allow_reverse").lower() == "true" else "false"
    py = lambda script, *params: ExecuteProcess(                         # noqa: E731
        cmd=["python3", "-u", os.path.join(HERE, script), "--ros-args"] + [x for p in params for x in ("-p", p)],
        name=script[:-3], output="screen")
    acts = [
        Node(package="joy", executable="joy_node", name="joy_node", output="screen",
             parameters=[{"autorepeat_rate": 20.0, "deadzone": 0.05}]),
        py("joy_drive.py", f"direct:={'true' if direct else 'false'}", f"max_speed:={float(get('max_speed'))}",
           f"allow_reverse:={reverse}", f"axis_steer:={int(get('axis_steer'))}", f"axis_speed:={int(get('axis_speed'))}"),
    ]
    if not direct:
        acts.append(py("safety_gate.py", "cmd_topic:=/cmd_vel_joy",
                       f"require_perception:={'true' if get('require_perception').lower() == 'true' else 'false'}"))
    if get("bridge").lower() == "true":
        acts.append(py("vehicle_bridge.py", f"allow_reverse:={reverse}"))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("direct", default_value="false",
                              description="true = joystick straight to the vehicle bridge, no safety gate (bench tests)"),
        DeclareLaunchArgument("bridge", default_value="true",
                              description="false = do not start vehicle_bridge.py (no boards connected)"),
        DeclareLaunchArgument("require_perception", default_value="false",
                              description="true = the safety gate stops when the perception node is not running"),
        DeclareLaunchArgument("max_speed", default_value="1.0", description="m/s at full stick"),
        DeclareLaunchArgument("allow_reverse", default_value="false", description="true = stick down drives backwards"),
        DeclareLaunchArgument("axis_steer", default_value="0", description="joystick axis for steering (0 = left stick)"),
        DeclareLaunchArgument("axis_speed", default_value="1", description="joystick axis for speed (1 = left stick)"),
        OpaqueFunction(function=nodes),
    ])
