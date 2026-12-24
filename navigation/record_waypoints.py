#!/usr/bin/env python3
"""record_waypoints.py - click the destinations on the map in RViz ("Publish Point" tool), in driving order: A, B, C, D, then P5 ...
Copy of ~/buggy_slam/record_waypoints.py that writes where you say (that one always wrote ~/maps/waypoints.yaml).

  python3 record_waypoints.py --out ~/maps/loop2_waypoints.yaml
"""
import argparse
import os

import rclpy
import yaml
from geometry_msgs.msg import PointStamped
from rclpy.node import Node

NAMES = ["A", "B", "C", "D"]


class Recorder(Node):
    def __init__(self, out):
        super().__init__("waypoint_recorder")
        self.out, self.pts = out, {}
        self.create_subscription(PointStamped, "/clicked_point", self.cb, 10)
        self.get_logger().info(f"Ready. Click point {self.next_name()} in RViz (saved to {out})")

    def next_name(self):
        i = len(self.pts)
        return NAMES[i] if i < len(NAMES) else f"P{i + 1}"

    def cb(self, msg):
        name = self.next_name()
        self.pts[name] = {"x": round(msg.point.x, 2), "y": round(msg.point.y, 2)}
        with open(self.out, "w") as f:
            yaml.safe_dump(self.pts, f, sort_keys=False)
        p = self.pts[name]
        self.get_logger().info(f"{name}: x={p['x']} y={p['y']} saved. Next: {self.next_name()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    rclpy.spin(Recorder(os.path.expanduser(a.out)))


if __name__ == "__main__":
    main()
