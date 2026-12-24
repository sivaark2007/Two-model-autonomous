#!/usr/bin/env python3
"""vehicle_bridge.py - connects the driving commands to the three STM32 boards (docs/interface.md).

  in : /cmd_vel_safe                Twist    speed from the safety gate (linear.x, m/s)
       /vehicle/steering_angle_cmd  Float32  front wheel angle from the safety gate (rad, + = left)
       /safety/state                String   OK / SLOW / STOP_... / ESTOP: anything but OK and SLOW means full brake
       /vehicle/rearm               Bool     true = a person has looked at the vehicle, arm the boards again
  out: /vehicle/state               String   "DRIVING: following the command", "LOCKED: ..." (see bridge_core.py)
       /vehicle/steering_angle      Float32  measured front wheel angle (rad)
       /vehicle/speed               Float32  measured wheel speed (m/s, negative in reverse)
       /vehicle/brake_level         Float32  measured brake (0..100 %)
       /vehicle/odom                Odometry speed, yaw rate and the position worked out from them (odom -> base_link)
       /vehicle/report              String   everything about the three boards as JSON, twice a second

  python3 vehicle_bridge.py                                               # the three boards on /dev/ttyACM*
  python3 vehicle_bridge.py --ros-args -p ports:="[/dev/pts/3, /dev/pts/4, /dev/pts/5]"     # fake_boards.py
  ros2 topic pub --once /vehicle/rearm std_msgs/Bool "data: true"

All decisions are made in bridge_core.py, which is tested without ROS (tests/test_bridge.py). This file
only moves bytes between the serial ports and that logic, and values between it and the ROS topics.
Needs pyserial:  sudo apt install python3-serial
"""
import glob
import json
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32, String

import board_protocol as bp
from bridge_core import BridgeConfig, BridgeCore


class VehicleBridge(Node):
    def __init__(self):
        super().__init__("vehicle_bridge")
        d = self.declare_parameter
        self.port_names = list(d("ports", [""]).value)          # [""] = find /dev/ttyACM* by itself
        self.port_names = [p for p in self.port_names if p]
        self.auto_ports = not self.port_names
        defaults = BridgeConfig()
        self.cfg = BridgeConfig(**{k: d(k, v).value for k, v in vars(defaults).items()})
        self.clock = time.monotonic                              # replaced by a pretend clock in the tests
        self.core, self.ports, self.t_open = None, [], -1e9
        self.steer_cmd = 0.0
        self.x = self.y = self.yaw = 0.0
        self.last_distance, self.t_report = 0.0, -1e9

        self.create_subscription(Twist, "/cmd_vel_safe", self.on_cmd, 10)
        self.create_subscription(Float32, "/vehicle/steering_angle_cmd", self.on_steer, 10)
        self.create_subscription(String, "/safety/state", self.on_safety, 10)
        self.create_subscription(Bool, "/vehicle/rearm", self.on_rearm, 10)
        self.p_state = self.create_publisher(String, "/vehicle/state", 10)
        self.p_steer = self.create_publisher(Float32, "/vehicle/steering_angle", 10)
        self.p_speed = self.create_publisher(Float32, "/vehicle/speed", 10)
        self.p_brake = self.create_publisher(Float32, "/vehicle/brake_level", 10)
        self.p_odom = self.create_publisher(Odometry, "/vehicle/odom", 10)
        self.p_report = self.create_publisher(String, "/vehicle/report", 10)
        self.create_timer(0.01, self.poll)                       # read the serial ports
        self.create_timer(bp.COMMAND_PERIOD, self.tick)          # 20 Hz: commands out, state out
        self.get_logger().info("vehicle bridge: looking for the steering, throttle and brake boards ...")

    # ------------------------------------------------------------------ ROS inputs
    def on_steer(self, m):
        self.steer_cmd = float(m.data)

    def on_cmd(self, m):
        if self.core is not None:
            self.core.set_command(m.linear.x, self.steer_cmd, self.clock())

    def on_safety(self, m):
        if self.core is not None:
            self.core.set_safety_state(m.data, self.clock())

    def on_rearm(self, m):
        if m.data and self.core is not None:
            self.get_logger().warn("re-arm asked for")
            self.core.rearm()

    # ------------------------------------------------------------------ serial ports
    def open_ports(self, now):
        """(Re)open what is closed, at most once a second. Three ports are needed before anything starts."""
        if now - self.t_open < 1.0:
            return
        self.t_open = now
        try:
            import serial                                        # pyserial
        except ImportError:
            self.get_logger().error("pyserial is missing: sudo apt install python3-serial", throttle_duration_sec=5.0)
            return
        if self.core is None:
            names = sorted(glob.glob("/dev/ttyACM*")) if self.auto_ports else self.port_names
            if len(names) < 3:
                self.get_logger().warn(f"need 3 serial ports, found {len(names)}: {names}", throttle_duration_sec=5.0)
                return
            self.port_names, self.ports = names, [None] * len(names)
            self.core = BridgeCore(len(names), self.cfg)
        for i, name in enumerate(self.port_names):
            if self.ports[i] is None:
                try:
                    self.ports[i] = serial.Serial(name, bp.BAUD, timeout=0, write_timeout=0)
                    self.get_logger().info(f"opened {name}")
                except Exception as e:                           # noqa: BLE001 - unplugged, no permission, ...
                    self.get_logger().warn(f"cannot open {name}: {e}", throttle_duration_sec=5.0)

    def drop(self, i, e):
        self.get_logger().error(f"{self.port_names[i]}: {e} - closing, will try again")
        try:
            self.ports[i].close()
        except Exception:                                        # noqa: BLE001
            pass
        self.ports[i] = None

    def poll(self):
        if self.core is None:
            return
        now = self.clock()
        for i, port in enumerate(self.ports):
            if port is None:
                continue
            try:
                data = port.read(4096)
            except Exception as e:                               # noqa: BLE001
                self.drop(i, e)
                continue
            if data:
                self.core.receive(i, data, now)

    # ------------------------------------------------------------------ the 50 ms step
    def tick(self):
        now = self.clock()
        if self.core is None or None in self.ports:
            self.open_ports(now)
        if self.core is None:
            self.p_state.publish(String(data="WAITING: fewer than 3 serial ports"))
            return
        core = self.core
        for i, data in core.tick(now):
            if self.ports[i] is not None:
                try:
                    self.ports[i].write(data)
                except Exception as e:                           # noqa: BLE001
                    self.drop(i, e)
        for text in core.events:
            self.get_logger().info(text)
        core.events.clear()

        self.p_state.publish(String(data=f"{core.state}: {core.reason}"))
        self.p_steer.publish(Float32(data=float(core.steer_rad)))
        self.p_speed.publish(Float32(data=float(core.speed)))
        self.p_brake.publish(Float32(data=float(core.brake_level)))
        # position from the distance travelled and the measured steering angle (bicycle model)
        step, self.last_distance = core.distance - self.last_distance, core.distance
        self.yaw += step * math.tan(core.steer_rad) / self.cfg.wheelbase
        self.x += step * math.cos(self.yaw)
        self.y += step * math.sin(self.yaw)
        od = Odometry()
        od.header.frame_id, od.child_frame_id = "odom", "base_link"
        od.header.stamp = self.get_clock().now().to_msg()
        od.pose.pose.position.x, od.pose.pose.position.y = self.x, self.y
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        od.twist.twist.linear.x, od.twist.twist.angular.z = float(core.speed), float(core.yaw_rate())
        self.p_odom.publish(od)
        if now - self.t_report >= 0.5:
            self.t_report = now
            self.p_report.publish(String(data=json.dumps(core.report(now))))

    def stop_now(self):
        """On shutdown: tell every board to go safe at once (they would do it by themselves after 0.3 s)."""
        if self.core is None:
            return
        for link, text in ((self.core.board("STEERING"), bp.steer_cmd(0, 0.0, 0)),
                           (self.core.board("THROTTLE"), bp.throttle_cmd(0, 0.0, "N", 0)),
                           (self.core.board("BRAKE"), bp.brake_cmd(0, 100, 0))):
            if link is not None and self.ports[link.index] is not None:
                try:
                    self.ports[link.index].write((text + "\n").encode("ascii"))
                except Exception:                                # noqa: BLE001
                    pass


def main():
    rclpy.init()
    node = VehicleBridge()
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
