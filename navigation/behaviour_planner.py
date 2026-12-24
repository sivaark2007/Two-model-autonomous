#!/usr/bin/env python3
"""behaviour_planner.py - drives the route by the rules of behaviour_core.py (keep left, slow for turns, wait
for people, follow or pass vehicles, stop at the end). It takes the place of Nav2 + mission.py for the route.

  in : TF map -> base_link            where the vehicle is (RTAB-Map localization + camera odometry)
       /perception/objects            String, JSON list of detected objects from perception_node.py
       /vehicle/speed                 Float32 measured speed from vehicle_bridge.py (or the camera odometry)
       /behaviour/go                  Bool: true = start driving the route, false = stop
  out: /cmd_vel_behaviour             Twist for the safety gate (start it with cmd_topic:=/cmd_vel_behaviour)
       /behaviour/state               String "WAIT_PERSON: person ahead: waiting"
       /behaviour/path                Path, the line it means to drive in the next 25 m (for RViz)

  BEHAVIOUR=true ./start_autonomy.sh                                        # with the rest of the stack
  ros2 topic pub --once /behaviour/go std_msgs/Bool "data: true"            # start
  ros2 topic pub --once /behaviour/go std_msgs/Bool "data: false"           # stop
  ros2 topic echo /behaviour/state

The route comes from one of two files:
  waypoints:=~/maps/waypoints_nav.yaml route:=A,B,C,D     the map's waypoints, in this order (route:="" = file order)
  route_file:=route_block49.json                          points typed in by hand (the default file holds GUESSES)
route_line says what the points lie on: left_lane = the line to drive on (default for waypoints),
road_middle = the middle of the road (the vehicle then keeps keep_left metres from the left kerb).

LIVE ROAD (live:=true): no route and no map. The road ahead is rebuilt from the camera's lane estimate
(/lane/estimate from perception_node.py, 10 times a second), and the position is the camera odometry only
(odom_frame, default "odom"). The vehicle keeps the lane the lane model chooses (keep_left from the left kerb,
the middle of a narrow road), slows for bends, waits for people and follows vehicles by the same rules, and
stops when the lane is lost for road_timeout seconds (1 s) or the visible road ends. Passing needs 20 m of
road beyond the vehicle, which the camera does not show, so a standing vehicle is waited for.

Passing a standing vehicle is OFF here unless allow_passing:=true is given: the camera measures only 15 m ahead.
Every number of behaviour_core.BehaviourConfig can be set the same way, for example cruise_speed:=0.8.
"""
import json
import math
import os
import time

import rclpy
import rclpy.time
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float32, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener

from behaviour_core import BehaviourConfig, BehaviourPlanner, LaneShape, LiveRoad, Route, load_route

HERE = os.path.dirname(os.path.abspath(__file__))


class BehaviourNode(Node):
    def __init__(self):
        super().__init__("behaviour_planner")
        d = self.declare_parameter
        defaults = BehaviourConfig(allow_passing=False)             # on the vehicle passing must be asked for
        cfg = BehaviourConfig(**{k: d(k, v).value for k, v in vars(defaults).items()
                                 if isinstance(v, (bool, int, float, str))})    # "risk" (a RiskConfig) is no ROS parameter
        waypoints = os.path.expanduser(str(d("waypoints", "").value))
        names = [n.strip() for n in str(d("route", "").value).split(",") if n.strip()]
        route_file = os.path.expanduser(str(d("route_file", os.path.join(HERE, "route_block49.json")).value))
        line = str(d("route_line", "").value) or None
        width = float(d("road_width", 0.0).value) or None
        self.live = bool(d("live", False).value)
        # nav: the route comes from navigator.py (/navigation/route) each time a destination is chosen on the dashboard
        self.nav = bool(d("nav", False).value) and not self.live
        self.route_width = width or 6.8
        self.new_route = None
        self.map_frame = str(d("odom_frame", "odom").value) if self.live else str(d("map_frame", "map").value)
        self.base_frame = d("base_frame", "base_link").value
        self.require_camera = bool(d("require_camera", True).value)
        self.compensate = bool(d("latency_compensation", True).value)   # allow for the distance driven since the picture was taken
        self.max_picture_age = float(d("max_picture_age", 0.6).value)   # s: older pictures are not used (= no camera)
        # with a map: drive only while navigator.py says LOCALIZED (a place of ~/maps was recognised in the camera picture
        # within 10 s). WEAK (no match for 10 s, odometry only) is allowed at weak_speed for weak_max seconds, then stop.
        self.require_localized = bool(d("require_localized", False).value) and not self.live
        self.weak_speed = float(d("weak_speed", 0.5).value)
        self.weak_max = float(d("weak_max", 30.0).value)
        self.instr_timeout = float(d("instruction_timeout", 2.0).value)   # s: no /navigation/instruction = navigator is down
        self.loc_status, self.t_instr, self.t_localized = "", -1e9, -1e9
        self.new_stamp, self.picture_age = None, 0.0
        self.new_lane, self.lane_road_width = None, None
        if self.live:                                               # no route: the road comes from /lane/estimate
            route, source = None, "the live lane estimate"
            self.plan = BehaviourPlanner(None, cfg)
            self.live_road = LiveRoad(cam_x=float(d("cam_x", 1.85).value), cam_y=float(d("cam_y", 0.0).value),
                                      keep_left=cfg.keep_left, default_width=width or 6.8)
        elif self.nav:
            route, source = None, "/navigation/route (navigator.py)"
            self.plan = BehaviourPlanner(None, cfg)
            self.plan.no_route = "no route: choose a destination"
        else:
            source = waypoints or route_file
            route = load_route(source, names or None, line, width, cfg.keep_left)
            self.plan = BehaviourPlanner(route, cfg)
        self.clock = time.monotonic                                 # replaced by a pretend clock in the tests
        self.new_objects, self.t_objects = None, None
        self.speed_bridge, self.speed_odom, self.last_pose = (0.0, -1e9), (0.0, -1e9), None
        self.t_path = -1e9

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(String, "/perception/objects", self.on_objects, 5)
        if self.live:
            self.create_subscription(Float32MultiArray, "/lane/estimate", self.on_lane, 5)
        if self.nav:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy     # latched: the last route is kept
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, "/navigation/route", self.on_route, latched)
        if self.require_localized:
            self.create_subscription(String, "/navigation/instruction", self.on_instruction, 5)
        self.create_subscription(Float32, "/vehicle/speed", self.on_bridge_speed, 10)
        self.create_subscription(Odometry, str(d("odom_topic", "/zed/zed_node/odom").value), self.on_odom, 10)
        self.create_subscription(Bool, "/behaviour/go", self.on_go, 10)
        self.p_cmd = self.create_publisher(Twist, "/cmd_vel_behaviour", 10)
        self.p_state = self.create_publisher(String, "/behaviour/state", 10)
        self.p_path = self.create_publisher(Path, "/behaviour/path", 2)
        # event-driven: a new camera result is acted on AT ONCE (before: up to 50 ms wait for the next tick). The 20 Hz
        # timer stays, for the ramps and for when the camera is silent
        self.event_driven = bool(d("event_driven", True).value)
        self._t_tick = 0.0
        self.create_timer(0.05, self.tick)
        if self.live:
            self.get_logger().info(
                f"behaviour planner LIVE: road from {source}, position in the {self.map_frame} frame (no map, no route), "
                f"cruise {cfg.cruise_speed} m/s, passing {'ON' if cfg.allow_passing else 'off'}. Waiting for /behaviour/go.")
        elif self.nav:
            self.get_logger().info(f"behaviour planner NAV: the route comes from {source}, cruise {cfg.cruise_speed} m/s. "
                                   "Waiting for a destination and /behaviour/go.")
        else:
            turns = ", ".join(f"{side} at {s0:.0f} m" for s0, _, side in route.turns) or "none"
            self.get_logger().info(
                f"behaviour planner: route from {source}, {route.length:.0f} m, turns: {turns}. Lane {self.plan.lane_d:+.2f} m "
                f"left of the route line, cruise {cfg.cruise_speed} m/s, passing {'ON' if cfg.allow_passing else 'off'}. "
                "Waiting for /behaviour/go.")
        if bool(d("autostart", False).value):
            self.plan.start()

    # ------------------------------------------------------------------ inputs
    def on_objects(self, m):
        try:
            data = json.loads(m.data)
            objs = data["objects"]
            stamp = data.get("stamp")
            self.new_stamp = float(stamp) if stamp else None            # missing or 0 = no picture time
            self.new_objects = [{"cls": str(o["cls"]), "x": float(o["x"]), "y_left": float(o["y_left"]), "y_right": float(o["y_right"])}
                                for o in objs]
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f"cannot read /perception/objects: {e!r}", throttle_duration_sec=5.0)
            return
        if self.event_driven and time.monotonic() - self._t_tick >= 0.005:
            self.tick()

    def on_lane(self, m):
        """/lane/estimate: [valid, confidence, c0, c1, c2, z_min, z_max, road_width or -1]"""
        v = list(m.data)
        if len(v) < 8:
            self.get_logger().warn(f"/lane/estimate has {len(v)} numbers, expected 8", throttle_duration_sec=5.0)
            return
        self.new_lane = LaneShape(v[0] > 0.5, float(v[1]), (float(v[2]), float(v[3]), float(v[4])), float(v[5]), float(v[6]))
        self.lane_road_width = float(v[7]) if v[7] > 0 else None

    def on_route(self, m):
        """/navigation/route: {"goal": "C", "points": [[x, y], ...], ...}; no points = no route."""
        try:
            body = json.loads(m.data)
            pts = body.get("points") or []
            self.new_route = Route(pts, self.route_width, 6.0, left_edge=self.plan.cfg.keep_left) if len(pts) >= 2 else False
            self.get_logger().info(f"new route to {body.get('goal')}: {body.get('length', 0)} m" if pts else "route cleared")
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f"cannot use /navigation/route: {e!r}")

    def on_instruction(self, m):
        try:
            self.loc_status = str(json.loads(m.data).get("status", ""))
        except (ValueError, AttributeError):
            self.loc_status = ""
        self.t_instr = self.clock()
        if self.loc_status == "LOCALIZED":
            self.t_localized = self.t_instr

    def localization(self, now):
        """(may we drive on the map, speed cap or None, text). Not localized = the map position cannot be trusted."""
        if not self.require_localized:
            return True, None, ""
        if now - self.t_instr > self.instr_timeout:
            return False, None, "navigator is not running: position on the map unknown"
        if self.loc_status == "LOCALIZED":
            return True, None, ""
        if self.loc_status == "WEAK" and now - self.t_localized <= self.weak_max:
            return True, self.weak_speed, ""
        return False, None, f"not localized on the map ({self.loc_status.lower() or 'no status'}): drive by hand"

    def on_bridge_speed(self, m):
        self.speed_bridge = (abs(float(m.data)), self.clock())

    def on_odom(self, m):
        self.speed_odom = (abs(float(m.twist.twist.linear.x)), self.clock())

    def on_go(self, m):
        if m.data:
            self.get_logger().info("start asked for")
            self.plan.start()
        else:
            self.get_logger().warn("stop asked for")
            self.plan.stop()

    def pose(self):
        """(x, y, yaw) of the rear axle in the map, or None when the position is missing or old."""
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
        except Exception:                                           # noqa: BLE001 - not localized yet, frames missing, ...
            return None
        age = self.get_clock().now().nanoseconds * 1e-9 - (t.header.stamp.sec + t.header.stamp.nanosec * 1e-9)
        if age > self.plan.cfg.pose_timeout:
            return None
        q, p = t.transform.rotation, t.transform.translation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return float(p.x), float(p.y), yaw

    def speed(self, pose, now):
        """Measured speed: from the vehicle bridge if it is running, else the camera odometry, else from the position."""
        for value, t in (self.speed_bridge, self.speed_odom):
            if now - t < 0.5:
                return value
        v = 0.0
        if pose is not None and self.last_pose is not None and now > self.last_pose[1]:
            v = math.hypot(pose[0] - self.last_pose[0][0], pose[1] - self.last_pose[0][1]) / (now - self.last_pose[1])
        if pose is not None:
            self.last_pose = (pose, now)
        return v

    # ------------------------------------------------------------------ the 50 ms step
    def tick(self):
        self._t_tick = time.monotonic()
        now, plan = self.clock(), self.plan
        pose = self.pose()
        speed = self.speed(pose, now)
        objects, self.new_objects = self.new_objects, None
        stamp, self.new_stamp = self.new_stamp, None
        if objects is not None and stamp is not None:               # how old is the picture these objects come from?
            self.picture_age = max(0.0, self.get_clock().now().nanoseconds * 1e-9 - stamp)
            if self.picture_age > self.max_picture_age:
                self.get_logger().warn(f"camera result is {self.picture_age:.2f} s old: not used", throttle_duration_sec=5.0)
                objects = None
            elif self.compensate and self.picture_age > 0.02:       # the vehicle has moved on since: things are closer now
                shift = speed * self.picture_age
                objects = [dict(o, x=o["x"] - shift) for o in objects]
            if self.picture_age > 0.3:
                self.get_logger().warn(f"camera results are {self.picture_age:.2f} s late", throttle_duration_sec=5.0)
        if objects is None and not self.require_camera:
            objects = []                                            # no camera wanted (simulation): nothing is ever seen
        if self.new_route is not None:                              # navigator.py: new destination or re-plan
            plan.set_route(self.new_route or None)
            self.new_route = None
        if self.live:                                               # rebuild the road ahead from the newest lane estimate
            lane, self.new_lane = self.new_lane, None
            plan.route = self.live_road.update(now, pose, lane, self.lane_road_width)
        loc_ok, cap, loc_text = self.localization(now)
        if not loc_ok:
            pose = None                                             # a position that is not the map's must not move the route state
        v, steer = plan.update(now, pose, speed, objects)
        if not loc_ok:
            v, steer = 0.0, 0.0
        elif cap is not None:
            v = min(v, cap)
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v * math.tan(steer) / plan.cfg.wheelbase)
        self.p_cmd.publish(cmd)
        self.p_state.publish(String(data=f"STOP_NOT_LOCALIZED: {loc_text}" if not loc_ok else f"{plan.state}: {plan.reason}"))
        for text in plan.events:
            self.get_logger().info(text)
        plan.events.clear()
        if now - self.t_path >= 0.5 and plan.pose is not None and plan.route is not None:
            self.t_path = now
            self.p_path.publish(self.path())

    def path(self):
        plan, msg = self.plan, Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        for k in range(0, 26):
            s = plan.s + k
            if s > plan.route.length:
                break
            d = plan.d_ref + max(-plan.rate * k, min(plan.rate * k, plan.d_goal - plan.d_ref))
            ps = PoseStamped()
            ps.header.frame_id = self.map_frame
            ps.pose.position.x, ps.pose.position.y = plan.route.point(s, d)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        return msg

    def stop_now(self):
        """On shutdown: leave a stop command behind."""
        self.p_cmd.publish(Twist())


def main():
    rclpy.init()
    node = BehaviourNode()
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
