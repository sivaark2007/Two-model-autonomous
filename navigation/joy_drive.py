#!/usr/bin/env python3
"""joy_drive.py - drive the vehicle by hand with a PlayStation controller (logic and controls: joy_core.py).

    hold X = may move | left stick = speed and steering | O = stop and stay stopped | Square / Triangle = ready again

  in : /joy                          sensor_msgs/Joy from "ros2 run joy joy_node"
  out, normal (through the safety gate, which must run with cmd_topic:=/cmd_vel_joy):
       /cmd_vel_joy                  Twist   speed and turning rate for the safety gate
       /safety/estop                 Bool    true when O is pressed, false when it is cleared
  out, direct:=true (straight to vehicle_bridge.py; the safety gate must NOT run):
       /cmd_vel_safe                 Twist   speed
       /vehicle/steering_angle_cmd   Float32 front wheel angle, rad (works at standstill too)
       /safety/state                 String  OK, or ESTOP while O is latched
  always:
       /joy_drive/state              String  "DRIVING: following the stick | buttons pressed [0]  stick: forward 0.40"

  ros2 launch joystick.launch.py                    # joystick + safety gate + vehicle bridge
  ros2 launch joystick.launch.py direct:=true       # bench: joystick + vehicle bridge only
  ros2 topic echo /joy_drive/state                  # check the buttons and stick directions before the first drive

Through the safety gate the steering only follows while the vehicle moves (the gate works out the wheel
angle from speed and turning rate). To turn the wheel at standstill use direct:=true.
"""
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float32, String

from joy_core import JoyConfig, JoyCore


class JoyDrive(Node):
    def __init__(self):
        super().__init__("joy_drive")
        d = self.declare_parameter
        defaults = JoyConfig()
        self.core = JoyCore(JoyConfig(**{k: d(k, v).value for k, v in vars(defaults).items()}))
        self.direct = bool(d("direct", False).value)
        self.clock = time.monotonic                              # replaced by a pretend clock in the tests
        self.estop_sent = False
        self.create_subscription(Joy, "/joy", self.on_joy, 10)
        self.p_state = self.create_publisher(String, "/joy_drive/state", 10)
        if self.direct:
            self.p_cmd = self.create_publisher(Twist, "/cmd_vel_safe", 10)
            self.p_steer = self.create_publisher(Float32, "/vehicle/steering_angle_cmd", 10)
            self.p_safety = self.create_publisher(String, "/safety/state", 10)
        else:
            self.p_cmd = self.create_publisher(Twist, "/cmd_vel_joy", 10)
            self.p_estop = self.create_publisher(Bool, "/safety/estop", 10)
        self.create_timer(0.05, self.tick)
        c = self.core.cfg
        self.get_logger().info(
            f"joystick drive: {'DIRECT to the vehicle bridge (no safety gate)' if self.direct else 'through the safety gate'}, "
            f"max {c.max_speed} m/s, reverse {'max ' + str(c.max_reverse) + ' m/s' if c.allow_reverse else 'off'}. "
            f"Hold button {c.enable_button} (X) to drive, button {c.stop_button} (O) stops.")

    def on_joy(self, m):
        self.core.update(m.axes, m.buttons, self.clock())

    def tick(self):
        core = self.core
        speed, steer, stop = core.output(self.clock())
        cmd = Twist()
        cmd.linear.x = float(speed)
        cmd.angular.z = float(core.turning_rate(speed, steer))
        self.p_cmd.publish(cmd)
        if self.direct:
            self.p_steer.publish(Float32(data=float(steer)))
            self.p_safety.publish(String(data="ESTOP" if stop else "OK"))
        elif stop != self.estop_sent:                            # only on a change: the gate remembers it
            self.estop_sent = stop
            self.p_estop.publish(Bool(data=bool(stop)))
        for text in core.events:
            self.get_logger().info(text)
        core.events.clear()
        self.p_state.publish(String(data=f"{core.state}: {core.reason} | {core.describe()}"))

    def stop_now(self):
        """On shutdown: leave a stop command behind."""
        self.p_cmd.publish(Twist())


def main():
    rclpy.init()
    node = JoyDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.stop_now()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
