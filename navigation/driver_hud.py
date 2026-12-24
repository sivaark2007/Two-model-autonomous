#!/usr/bin/env python3
"""driver_hud.py - "human as the motor" display for live tests without a drivable vehicle.

Mount the ZED on a trolley / push cart / cycle at ~1.1 m height, run the live stack + mission.py,
and push the cart the way this screen says. It shows what the real motor driver would receive.

  python3 driver_hud.py
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float32, Float32MultiArray, String


class Hud(Node):
    def __init__(self):
        super().__init__("driver_hud")
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.cmd, self.steer, self.state = Twist(), 0.0, "-"
        self.vru = self.obs = 99.0
        self.speed = 0.0
        self.t_cmd = self.t_perc = 0.0
        self.lane_conf, self.lane_steer, self.lane_blocked, self.t_lane = 0.0, 0.0, 0.0, 0.0
        self.create_subscription(Twist, "/cmd_vel_safe", self.on_cmd, 10)
        self.create_subscription(Float32, "/vehicle/steering_angle_cmd", lambda m: setattr(self, "steer", m.data), 10)
        self.create_subscription(String, "/safety/state", lambda m: setattr(self, "state", m.data), 10)
        self.create_subscription(Float32, "/perception/nearest_vru", self.on_vru, be)
        self.create_subscription(Float32, "/perception/nearest_obstacle", self.on_obs, be)
        self.create_subscription(Odometry, "/zed/zed_node/odom", lambda m: setattr(self, "speed", m.twist.twist.linear.x), be)
        self.create_subscription(Float32MultiArray, "/lane/guidance", self.on_lane, be)
        self.behaviour, self.t_behaviour = "", 0.0
        self.create_subscription(String, "/behaviour/state", self.on_behaviour, 10)
        self.create_timer(0.2, self.show)

    def on_cmd(self, m):
        self.cmd, self.t_cmd = m, time.monotonic()

    def on_vru(self, m):
        self.vru, self.t_perc = m.data, time.monotonic()

    def on_obs(self, m):
        self.obs, self.t_perc = m.data, time.monotonic()

    def on_lane(self, m):
        if len(m.data) >= 2:
            self.lane_conf, self.lane_steer, self.t_lane = m.data[0], m.data[1], time.monotonic()
            self.lane_blocked = m.data[7] if len(m.data) > 7 else 0.0

    def on_behaviour(self, m):
        self.behaviour, self.t_behaviour = m.data, time.monotonic()

    def show(self):
        v = self.cmd.linear.x
        deg = math.degrees(self.steer)
        if abs(deg) < 3:
            turn = "   STRAIGHT   "
        else:
            bar = ">" * min(5, int(abs(deg) / 6) + 1)
            turn = f"RIGHT {bar:<5} {abs(deg):3.0f}" if deg < 0 else f"LEFT  {bar:<5} {abs(deg):3.0f}"
        go = "STOP" if v < 0.05 else f"GO {v:3.1f} m/s"
        perc = "perception OK" if time.monotonic() - self.t_perc < 1.0 else "perception SILENT"
        if time.monotonic() - self.t_lane <= 1.0 and self.lane_blocked > 0.0:
            lane = f"lane BLOCKED {self.lane_blocked:2.0f} m"
        elif time.monotonic() - self.t_lane > 1.0 or self.lane_conf <= 0.0:
            lane = "lane --"
        else:       # what the lane alone would steer: compare it with the steering Nav2 asks for
            lane = f"lane {self.lane_conf:3.2f} {'L' if self.lane_steer > 0 else 'R'}{abs(math.degrees(self.lane_steer)):2.0f}"
        plan = f" | {self.behaviour[:46]}" if time.monotonic() - self.t_behaviour < 1.0 else ""     # what the driving rules are doing
        print(f"\r{go:<11} | steer {turn} deg | you: {self.speed:3.1f} m/s | {self.state:<18} "
              f"| person {self.vru:4.1f} m  object {self.obs:4.1f} m | {lane} | {perc}{plan}   ", end="", flush=True)


def main():
    rclpy.init()
    try:
        rclpy.spin(Hud())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
