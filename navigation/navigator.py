#!/usr/bin/env python3
"""navigator.py - where are we on the map, the way to the chosen destination, and what to tell the driver.

  in : TF map -> base_link          our position (RTAB-Map localization on ~/maps/loop1.db + ZED odometry)
       /info (or /rtabmap/info)     when the camera last recognised a place of the map
       /navigation/goal   String    "C" (a waypoint), "40.5,-12.0" (a point on a road, map frame) or "" (cancel)
  out: /navigation/route  String    JSON {"goal", "length", "points": [[x, y]...], "turns": [{"s", "turn", "at"}]}
                                    (latched; behaviour_planner.py nav:=true drives it)
       /navigation/graph  String    JSON road network, for the dashboard (latched)
       /navigation/instruction String  JSON, twice a second: {"status", "pose", "goal", "to_go", "next", "in", "error"}

Roads: ~/maps/roads.yaml if it exists, else ~/maps/waypoints_nav.yaml as one loop (see route_graph.py).
The route goes the way the vehicle faces. Leaving the route by more than off_route metres plans again.
"""
import json
import math
import os
import time

import rclpy
import rclpy.time
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from route_graph import RoadGraph

MATCH_FRESH = 10.0       # s: a place recognised within this time = LOCALIZED, later = WEAK (odometry only)
JUMP = 1.0               # m: a correction of map -> odom bigger than this is shown as a JUMP


def localization_status(now, have_pose, info_seen, t_match, t_jump):
    if not have_pose:
        return "NOT LOCALIZED"
    if now - t_jump < 3.0:
        return "JUMP"
    if not info_seen:
        return "POSITION (match unknown)"
    if t_match is None:
        return "NOT LOCALIZED"
    return "LOCALIZED" if now - t_match <= MATCH_FRESH else "WEAK"


class Navigator(Node):
    def __init__(self):
        super().__init__("navigator")
        d = self.declare_parameter
        roads = os.path.expanduser(d("roads", "~/maps/roads.yaml").value)
        wps = os.path.expanduser(d("waypoints", "~/maps/waypoints_nav.yaml").value)
        self.map_frame = d("map_frame", "map").value
        self.base_frame = d("base_frame", "base_link").value
        self.off_route = d("off_route", 5.0).value
        self.graph = RoadGraph.load(roads, wps)
        self.plan, self.goal, self.error = None, None, ""
        self.pose, self.t_pose = None, 0.0
        self.info_seen, self.t_match, self.t_jump, self.last_mo = False, None, -1e9, None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.p_route = self.create_publisher(String, "/navigation/route", latched)
        self.p_graph = self.create_publisher(String, "/navigation/graph", latched)
        self.p_inst = self.create_publisher(String, "/navigation/instruction", 5)
        self.create_subscription(String, "/navigation/goal", self.on_goal, 5)
        try:
            from rtabmap_msgs.msg import Info
            # rtabmap.launch.py without a namespace publishes /info; with the default namespace /rtabmap/info. Listen to both
            # (found 18 Dec 2026: only /rtabmap/info was listened to, nobody publishes it here, so the status never left
            # "match unknown" and could never become LOCALIZED).
            for topic in str(d("info_topics", "/info,/rtabmap/info").value).split(","):
                self.create_subscription(Info, topic.strip(), self.on_info, 5)
        except ImportError:
            self.get_logger().warn("rtabmap_msgs not found: localization shown without match information")
        self.p_graph.publish(String(data=json.dumps(self.graph.as_dict())))
        self.create_timer(0.5, self.tick)
        self.get_logger().info(f"navigator: roads from {roads if os.path.exists(roads) else wps}, "
                               f"destinations {', '.join(self.graph.nodes)}")

    def on_info(self, m):
        self.info_seen = True
        if m.loop_closure_id > 0 or m.proximity_detection_id > 0:
            self.t_match = time.monotonic()

    def lookup(self, parent, child):
        try:
            t = self.tf_buffer.lookup_transform(parent, child, rclpy.time.Time())
        except Exception:                                           # noqa: BLE001 - not there (yet)
            return None
        q, p = t.transform.rotation, t.transform.translation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return float(p.x), float(p.y), yaw

    def on_goal(self, m):
        text = m.data.strip()
        if not text:
            self.goal, self.plan, self.error = None, None, ""
            self.p_route.publish(String(data=json.dumps({"goal": None, "points": []})))
            self.get_logger().info("destination cleared")
            return
        try:
            goal = tuple(float(v) for v in text.split(",")) if "," in text else text
            if isinstance(goal, tuple) and len(goal) != 2:
                raise ValueError("a point needs x,y")
        except ValueError as e:
            self.error = f"bad destination {text!r}: {e}"
            return
        self.goal = goal
        self.make_plan()

    def make_plan(self):
        if self.pose is None:
            self.plan, self.error = None, "position not known yet: cannot plan"
            return
        try:
            self.plan = self.graph.plan(*self.pose, self.goal)
            self.error = ""
        except ValueError as e:
            self.plan, self.error = None, str(e)
            self.p_route.publish(String(data=json.dumps({"goal": None, "points": []})))
            return
        self.p_route.publish(String(data=json.dumps(self.plan.as_dict())))
        self.get_logger().info(f"route to {self.plan.goal}: {self.plan.length:.0f} m, "
                               + (", ".join(f"{t['turn']} at {t['at']}" for t in self.plan.turns) or "no turns"))

    def tick(self):
        now = time.monotonic()
        pose = self.lookup(self.map_frame, self.base_frame)
        if pose is not None:
            self.pose = pose
        mo = self.lookup(self.map_frame, "odom")
        if mo is not None:
            if self.last_mo is not None and math.hypot(mo[0] - self.last_mo[0], mo[1] - self.last_mo[1]) > JUMP:
                self.t_jump = now
            self.last_mo = mo
        out = {"status": localization_status(now, pose is not None, self.info_seen, self.t_match, self.t_jump),
               "pose": None if self.pose is None else [round(self.pose[0], 2), round(self.pose[1], 2), round(self.pose[2], 3)],
               "goal": None, "to_go": None, "next": "", "in": None, "error": self.error}
        if self.goal is not None and self.plan is None and self.pose is not None and not self.error.startswith("bad"):
            self.make_plan()                                         # chosen before the position was known
        if self.plan is not None and self.pose is not None:
            s, off = self.plan.where(self.pose[0], self.pose[1])
            if off > self.off_route and self.plan.length - s > 5.0:
                self.get_logger().warn(f"{off:.1f} m off the route: planning again")
                self.make_plan()
            if self.plan is not None:
                out.update(self.plan.instruction(self.plan.where(self.pose[0], self.pose[1])[0]))
        self.p_inst.publish(String(data=json.dumps(out)))


def main():
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
