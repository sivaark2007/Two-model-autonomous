#!/usr/bin/env python3
"""nav2_supervisor.py - the dashboard's link to Nav2: the destination goes to Nav2, Nav2's plan and command come back.

Nav2 decides the way and the steering (nav2_params.yaml: planner_server = Smac Hybrid-A*, controller_server =
Regulated Pure Pursuit). This node adds nothing to that; it only
  - sends the destination chosen on the page to Nav2 (one NavigateToPose goal per leg of the road network),
  - passes Nav2's /cmd_vel on to the safety gate ONLY while the position on the map can be trusted
    (LOCALIZED; WEAK = at most 0.5 m/s for 30 s; else zero), nav2_core.permission,
  - tells the page what Nav2 does: the global path, the command, the look-ahead point.

  in : /navigation/goal        String "C", "x,y" or "" (dashboard)       /behaviour/go   Bool (GO / STOP buttons)
       /cmd_vel                Twist, Nav2's command (after its velocity smoother)
       /plan                   Path, Nav2's global path                  /lookahead_point  the controller's target
       /info, /rtabmap/info    RTAB-Map: when a place of the map was last recognised
  out: /cmd_vel_nav2           Twist for the safety gate (cmd_topic:=/cmd_vel_nav2)
       /nav2/state             String, JSON: state, reason, speeds, steering, path length ... (dashboard)
       /navigation/instruction, /navigation/route, /navigation/graph      as navigator.py (map panel of the page)

  MAP=true ./start_dashboard.sh                       # camera + RTAB-Map + Nav2 + this node + page (nothing moves)
  ros2 launch sim.launch.py nav2:=true rviz:=false    # the same with a pretend vehicle, no camera
"""
import json
import math
import os
import time

import rclpy
import rclpy.time
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener

import nav2_core as core
from navigator import JUMP, localization_status
from route_graph import RoadGraph



def plugin_names(params_file):
    """(global planner, controller) as written in the Nav2 parameter file, for the page."""
    try:
        with open(params_file) as f:
            p = yaml.safe_load(f)
        planner = p["planner_server"]["ros__parameters"]["GridBased"]["plugin"]
        controller = p["controller_server"]["ros__parameters"]["FollowPath"]["plugin"]
        desired = float(p["controller_server"]["ros__parameters"]["FollowPath"].get("desired_linear_vel", 1.0))
        return planner.split("/")[-1].split("::")[-1], controller.split("::")[-1], desired
    except Exception:                                               # noqa: BLE001 - the names are for display only
        return "planner_server", "controller_server", 1.0


class Nav2Supervisor(Node):
    def __init__(self):
        super().__init__("nav2_supervisor")
        d = self.declare_parameter
        roads = os.path.expanduser(d("roads", "~/maps/roads.yaml").value)
        wps = os.path.expanduser(d("waypoints", "~/maps/waypoints_nav.yaml").value)
        here = os.path.dirname(os.path.abspath(__file__))
        self.planner_name, self.controller_name, self.desired = plugin_names(
            os.path.expanduser(d("params", os.path.join(here, "nav2_params.yaml")).value))
        self.map_frame = d("map_frame", "map").value
        self.base_frame = d("base_frame", "base_link").value
        self.require_localized = bool(d("require_localized", True).value)
        self.weak_speed = float(d("weak_speed", 0.5).value)
        self.weak_max = float(d("weak_max", 30.0).value)
        self.via_radius = float(d("via_radius", 4.0).value)       # m: this close to a corner point = go on to the next leg
        self.arrive_radius = float(d("arrive_radius", 2.0).value) # m: "goal reached" from Nav2 counts only this close to the goal
        self.wheelbase = float(d("wheelbase", 1.95).value)
        self.graph = RoadGraph.load(roads, wps)

        self.goal, self.go, self.arrived, self.error = None, False, False, ""
        self.plan, self.legs, self.leg_i, self.attempt = None, None, 0, 0
        self.status, self.t_status, self.seq, self.goal_handle = "none", 0.0, 0, None
        self.nav2_ready, self.t_plan_try = False, -1e9
        self.pose, self.have_pose = None, False
        self.info_seen, self.t_match, self.t_jump, self.last_mo = False, None, -1e9, None
        self.perm = (False, None, "no position on the map yet")
        self.loc = "NOT LOCALIZED"
        self.cmd, self.t_cmd, self.out = (0.0, 0.0), None, (0.0, 0.0)
        self.path, self.t_path, self.look = [], None, None
        self.n = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.p_cmd = self.create_publisher(Twist, str(d("cmd_out", "/cmd_vel_nav2").value), 10)
        self.p_state = self.create_publisher(String, "/nav2/state", 5)
        self.p_route = self.create_publisher(String, "/navigation/route", latched)
        self.p_graph = self.create_publisher(String, "/navigation/graph", latched)
        self.p_inst = self.create_publisher(String, "/navigation/instruction", 5)
        self.create_subscription(String, "/navigation/goal", self.on_goal, 5)
        self.create_subscription(Bool, "/behaviour/go", self.on_go, 10)
        self.create_subscription(Twist, str(d("cmd_in", "/cmd_vel").value), self.on_cmd, 10)
        self.create_subscription(Path, "/plan", self.on_plan, 5)
        self.create_subscription(PointStamped, "/lookahead_point", self.on_look, 5)
        try:
            from rtabmap_msgs.msg import Info
            for topic in str(d("info_topics", "/info,/rtabmap/info").value).split(","):
                self.create_subscription(Info, topic.strip(), self.on_info, 5)
        except ImportError:
            self.get_logger().warn("rtabmap_msgs not found: localization shown without match information")
        self.p_graph.publish(String(data=json.dumps(self.graph.as_dict())))
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f"nav2 supervisor: global planner {self.planner_name}, controller {self.controller_name}, "
            f"destinations {', '.join(self.graph.nodes)}, require_localized={self.require_localized}")

    # ------------------------------------------------------------------ inputs
    def on_info(self, m):
        self.info_seen = True
        if m.loop_closure_id > 0 or m.proximity_detection_id > 0:
            self.t_match = time.monotonic()

    def on_cmd(self, m):
        """Nav2's command: passed on at once when Nav2 may drive, else the timer sends zero."""
        self.cmd, self.t_cmd = (float(m.linear.x), float(m.angular.z)), time.monotonic()
        if self.go and self.perm[0]:
            self.send_cmd(*core.limit(self.cmd[0], self.cmd[1], self.perm[1]))

    def send_cmd(self, v, w):
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        self.out = (float(v), float(w))
        self.p_cmd.publish(out)

    def on_plan(self, m):
        if not self.go or m.header.frame_id not in ("", self.map_frame):
            return
        self.path = [(float(p.pose.position.x), float(p.pose.position.y)) for p in m.poses]
        self.t_path = time.monotonic()
        self.publish_route()

    def on_look(self, m):
        """The controller's look-ahead point, in the map frame (it is published in the vehicle's frame)."""
        x, y = float(m.point.x), float(m.point.y)
        if m.header.frame_id == self.map_frame:
            self.look = (x, y, time.monotonic())
        elif m.header.frame_id == self.base_frame and self.pose is not None:
            px, py, yaw = self.pose
            self.look = (px + math.cos(yaw) * x - math.sin(yaw) * y, py + math.sin(yaw) * x + math.cos(yaw) * y,
                         time.monotonic())

    def on_goal(self, m):
        text = m.data.strip()
        self.cancel()
        self.plan, self.legs, self.arrived, self.error, self.path = None, None, False, "", []
        if not text:
            self.goal = None
            self.publish_route()
            return
        try:
            goal = tuple(float(v) for v in text.split(",")) if "," in text else text
            if isinstance(goal, tuple) and len(goal) != 2:
                raise ValueError("a point needs x,y")
            if isinstance(goal, str) and goal not in self.graph.nodes:
                raise ValueError("known: " + ", ".join(self.graph.nodes))
        except ValueError as e:
            self.goal, self.error = None, f"bad destination {text!r}: {e}"
            return
        self.goal = goal
        self.publish_route()
        self.get_logger().info(f"destination {text}")

    def on_go(self, m):
        self.go = bool(m.data)
        self.cancel()
        self.legs, self.arrived, self.attempt, self.path = None, False, 0, []    # planned again from where we are now
        if not self.go:
            self.send_cmd(0.0, 0.0)
        self.publish_route()
        self.get_logger().info("GO" if self.go else "STOP")

    # ------------------------------------------------------------------ Nav2 goals
    def cancel(self):
        self.seq += 1                                  # results of older goals are ignored from here on
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
        self.status, self.t_status = "none", time.monotonic()

    def send_goal(self, now):
        name, x, y, yaws = self.legs[self.leg_i]
        yaw = yaws[self.attempt % len(yaws)]              # a heading the planner refused: the next one (nav2_core.via_poses)
        p = PoseStamped()
        p.header.frame_id, p.header.stamp = self.map_frame, self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.seq += 1
        seq = self.seq
        self.status, self.t_status, self.goal_handle = "sending", now, None
        fut = self.client.send_goal_async(NavigateToPose.Goal(pose=p))
        fut.add_done_callback(lambda f: self.on_accepted(f, seq))
        self.get_logger().info(f"Nav2 goal {name} ({self.leg_i + 1}/{len(self.legs)}): x={x:.1f} y={y:.1f} "
                               f"heading {math.degrees(yaw):.0f} deg")

    def on_accepted(self, fut, seq):
        if seq != self.seq:
            return
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.status, self.t_status = "rejected", time.monotonic()
            self.attempt += 1
            return
        self.goal_handle, self.status, self.t_status = handle, "active", time.monotonic()
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, seq))

    def on_result(self, fut, seq):
        if seq != self.seq:
            return
        status = fut.result().status
        self.goal_handle, self.t_status = None, time.monotonic()
        if status == GoalStatus.STATUS_SUCCEEDED:
            name, x, y, _ = self.legs[self.leg_i]
            if not core.reached(self.pose, x, y, self.arrive_radius):
                # Nav2 followed an older path to its end (the new plan failed): not there, try the next heading
                self.status = "aborted"
                self.attempt += 1
                self.get_logger().warn(f"Nav2 reported {name} reached, but we are not there: sending the goal again")
                return
            self.attempt = 0
            if self.leg_i >= len(self.legs) - 1:
                self.arrived, self.go, self.status = True, False, "none"
                self.send_cmd(0.0, 0.0)
                self.get_logger().info("arrived")
            else:
                self.leg_i, self.status = self.leg_i + 1, "none"
        elif status == GoalStatus.STATUS_CANCELED:
            self.status = "none"
        else:
            self.status = "aborted"
            self.attempt += 1
            self.get_logger().warn("Nav2 gave the goal up (no path, or no progress): trying again")

    def manage(self, now, ok):
        """Plans the legs and keeps one Nav2 goal alive while GO is on and the position is trusted."""
        if not self.go or self.goal is None or self.arrived or self.pose is None or not ok:
            return
        self.nav2_ready = self.client.server_is_ready()
        if not self.nav2_ready:
            return
        if self.legs is None:
            if now - self.t_plan_try < 1.0:
                return
            self.t_plan_try = now
            try:
                plan = self.graph.plan(self.pose[0], self.pose[1], self.pose[2], self.goal)
            except ValueError as e:
                self.error = str(e)
                return
            stops = [(t["at"], self.graph.nodes[t["at"]]) for t in plan.turns if t["at"] in self.graph.nodes]
            stops.append((plan.goal, plan.points[-1]))
            self.plan, self.legs, self.leg_i, self.attempt, self.error = plan, core.via_poses(plan.points, stops), 0, 0, ""
            self.status = "none"
        if self.status == "none" or (self.status in ("aborted", "rejected") and now - self.t_status > 1.0):
            self.send_goal(now)
        elif self.status == "active" and self.leg_i < len(self.legs) - 1:
            _, x, y, _ = self.legs[self.leg_i]
            if math.hypot(self.pose[0] - x, self.pose[1] - y) < self.via_radius:   # at the corner: on to the next leg
                self.leg_i, self.attempt = self.leg_i + 1, 0
                self.send_goal(now)

    # ------------------------------------------------------------------ outputs
    def lookup(self, parent, child):
        try:
            t = self.tf_buffer.lookup_transform(parent, child, rclpy.time.Time())
        except Exception:                                           # noqa: BLE001 - not there (yet)
            return None
        q, p = t.transform.rotation, t.transform.translation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return float(p.x), float(p.y), yaw

    def label(self):
        if self.goal is None:
            return None
        return self.goal if isinstance(self.goal, str) else "the chosen point"

    def publish_route(self):
        """The line on the page's map: Nav2's global path (nothing before Nav2 has planned)."""
        pts = core.thin(self.path) if self.go else []
        self.p_route.publish(String(data=json.dumps(
            {"goal": self.label(), "points": [[round(x, 2), round(y, 2)] for x, y in pts], "source": "nav2"})))

    def tick(self):
        now = time.monotonic()
        self.n += 1
        pose = self.lookup(self.map_frame, self.base_frame)
        self.have_pose = pose is not None
        if pose is not None:
            self.pose = pose
        mo = self.lookup(self.map_frame, "odom")
        if mo is not None:
            if self.last_mo is not None and math.hypot(mo[0] - self.last_mo[0], mo[1] - self.last_mo[1]) > JUMP:
                self.t_jump = now
            self.last_mo = mo
        self.loc = localization_status(now, self.have_pose, self.info_seen, self.t_match, self.t_jump)
        since = None if self.t_match is None else now - self.t_match
        ok, cap, why = core.permission(self.loc, since, self.require_localized, self.weak_speed, self.weak_max)
        if not self.have_pose:
            ok, cap, why = False, None, "no position on the map yet"
        self.perm = (ok, cap, why)
        self.manage(now, ok)

        cmd_age = None if self.t_cmd is None else now - self.t_cmd
        if not (self.go and ok and cmd_age is not None and cmd_age < 0.5):
            self.send_cmd(0.0, 0.0)                   # Nav2 silent, held or stopped: the gate still gets a command

        if self.n % 2 == 0:
            self.publish_state(now, cmd_age)
        if self.n % 5 == 0:
            self.publish_instruction()

    def publish_state(self, now, cmd_age):
        ok, cap, why = self.perm
        leg = ""
        if self.legs:
            leg = "%s (leg %d of %d)" % (self.legs[self.leg_i][0], self.leg_i + 1, len(self.legs))
        v, w = self.cmd if (cmd_age is not None and cmd_age < 1.0) else (0.0, 0.0)
        state, reason = core.describe(self.go, self.goal is not None, self.arrived, ok, why, self.nav2_ready, self.error,
                                      self.status, cmd_age if self.go else None, v, self.desired, cap, leg or "the destination")
        if not self.go and self.error:
            state, reason = "IDLE", self.error
        look = None
        if self.look is not None and now - self.look[2] < 1.0 and self.pose is not None:
            look = [round(self.look[0], 2), round(self.look[1], 2),
                    round(math.hypot(self.look[0] - self.pose[0], self.look[1] - self.pose[1]), 1)]
        path_m = core.remaining(self.path, self.pose[0], self.pose[1]) if (self.path and self.pose) else None
        steer = core.steer_deg(v, w, self.wheelbase)
        self.p_state.publish(String(data=json.dumps({
            "state": state, "reason": reason, "planner": self.planner_name, "controller": self.controller_name,
            "goal_status": self.status, "leg": leg, "localization": self.loc,
            "path_m": None if path_m is None else round(path_m, 1),
            "path_age": None if self.t_path is None else round(now - self.t_path, 1),
            "v": round(v, 2), "w": round(w, 3), "steer_deg": None if steer is None else round(steer, 1),
            "v_out": round(self.out[0], 2), "cap": cap, "desired": self.desired, "lookahead": look})))

    def publish_instruction(self):
        out = {"status": self.loc,
               "pose": None if self.pose is None else [round(self.pose[0], 2), round(self.pose[1], 2), round(self.pose[2], 3)],
               "goal": self.label(), "to_go": None, "next": "", "in": None, "error": self.error}
        if self.goal is not None and self.arrived:
            out.update({"to_go": 0.0, "next": "arrived at %s" % self.label()})
        elif self.plan is not None and self.pose is not None and self.go:
            out.update(self.plan.instruction(self.plan.where(self.pose[0], self.pose[1])[0]))
        elif self.goal is not None:
            out["next"] = "press GO"
        self.p_inst.publish(String(data=json.dumps(out)))


def main():
    rclpy.init()
    node = Nav2Supervisor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
