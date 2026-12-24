#!/usr/bin/env python3
"""fake_vehicle.py - simulated Ackermann buggy for testing without the real vehicle.

Obeys /cmd_vel_safe exactly like the real motor driver should, moves with a bicycle model
(wheelbase 1.95 m, max steer from 3 m turn radius, accel/decel limits) and publishes what the
ZED camera would: TF odom -> base_link and /zed/zed_node/odom.

  python3 fake_vehicle.py --ros-args -p start:=A        # start on waypoint A, facing the next one
"""
import math
import os

import rclpy
import yaml
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class FakeVehicle(Node):
    def __init__(self):
        super().__init__("fake_vehicle")
        d = self.declare_parameter
        self.L = d("wheelbase", 1.95).value
        self.max_steer = d("max_steer", math.atan(1.95 / 3.0)).value
        self.acc, self.dec = d("max_accel", 0.5).value, d("max_decel", 1.0).value
        start = d("start", "A").value
        wp_file = d("waypoints", os.path.expanduser("~/maps/waypoints.yaml")).value

        wps = yaml.safe_load(open(wp_file))
        names = list(wps)
        i = names.index(start)
        nxt = wps[names[(i + 1) % len(names)]]
        self.x, self.y = wps[start]["x"], wps[start]["y"]
        self.yaw = math.atan2(nxt["y"] - self.y, nxt["x"] - self.x)
        self.v = self.w = 0.0
        self.cmd = Twist()

        self.create_subscription(Twist, "/cmd_vel_safe", self.on_cmd, 10)
        self.p_odom = self.create_publisher(Odometry, "/zed/zed_node/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.dt = 0.02
        self.create_timer(self.dt, self.step)
        self.get_logger().info(f"fake buggy at {start} x={self.x:.1f} y={self.y:.1f} yaw={math.degrees(self.yaw):.0f} deg")

    def on_cmd(self, m):
        self.cmd = m

    def step(self):
        dt = self.dt
        tv = max(0.0, self.cmd.linear.x)                       # no reverse
        a = max(-self.dec, min(self.acc, (tv - self.v) / dt))
        self.v += a * dt
        steer = 0.0
        if self.cmd.linear.x > 0.05:
            steer = math.atan(self.L * self.cmd.angular.z / self.cmd.linear.x)
        steer = max(-self.max_steer, min(self.max_steer, steer))
        self.w = self.v * math.tan(steer) / self.L
        self.yaw += self.w * dt
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt

        now = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = now, "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y = self.x, self.y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.tf.sendTransform(t)

        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = now, "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation = t.transform.rotation
        o.twist.twist.linear.x, o.twist.twist.angular.z = self.v, self.w
        self.p_odom.publish(o)


def main():
    rclpy.init()
    rclpy.spin(FakeVehicle())


if __name__ == "__main__":
    main()
