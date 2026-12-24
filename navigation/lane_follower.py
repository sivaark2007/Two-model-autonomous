#!/usr/bin/env python3
"""lane_follower.py - uses the lane detection for driving.

perception_node.py publishes /lane/guidance (where the lane centre is and the steering angle that
follows it). This node turns that into a velocity command, in one of two modes:

  mode:=assist  Nav2 still decides the route and the speed. On straight / gently curved road the
                steering is nudged towards the lane centre (at most max_correction_deg). At junctions
                and sharp turns (Nav2 steering > nav_turn_limit_deg) and whenever the lane is not
                seen clearly, the Nav2 command passes through unchanged.
  mode:=follow  No map, no Nav2, no waypoints: drive along the road at `speed`, steering by the lane
                only. Stops when the lane is lost or blocked. Does NOT move until it is told to:
                    ros2 topic pub --once /lane/go std_msgs/Bool "data: true"     (false = stop)

  in : /lane/guidance        Float32MultiArray [confidence, steering, lateral_error, heading_error,
                                                curvature, lane_width, lookahead, blocked]
       /cmd_vel              Twist from Nav2 (assist mode only)
       /lane/go              Bool (follow mode only)
  out: /cmd_vel_lane         Twist -> safety_gate.py (run it with  -p cmd_topic:=/cmd_vel_lane)
       /lane/follower_state  String: ASSIST / NAV_TURN / NAV_ONLY   or
                                     LANE_FOLLOW / LANE_WAIT / LANE_LOST / LANE_BLOCKED / LANE_IDLE

The safety gate stays the last stage: people / obstacles / e-stop / silent perception stop the vehicle
exactly as before, whatever this node says.
"""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Float32MultiArray, String


class LaneFollower(Node):
    def __init__(self):
        super().__init__("lane_follower")
        d = self.declare_parameter
        self.mode = d("mode", "assist").value                   # assist | follow
        self.speed = d("speed", 0.8).value                      # m/s on a straight road (follow mode)
        self.min_speed = d("min_speed", 0.3).value
        self.curve_slowdown = d("curve_slowdown", 0.5).value    # 0.5 = half speed at full steering lock
        self.min_conf = d("min_confidence", 0.5).value
        self.timeout = d("guidance_timeout", 0.5).value         # s without /lane/guidance = lane lost
        self.start_delay = d("start_delay", 1.0).value          # s the lane must be seen before moving
        self.blocked_stop = d("blocked_stop", 6.0).value        # m: stop when the lane is blocked closer than this
        self.max_correction = math.radians(d("max_correction_deg", 5.0).value)
        self.nav_turn_limit = math.radians(d("nav_turn_limit_deg", 12.0).value)
        self.assist_gain = d("assist_gain", 0.7).value
        self.wheelbase = d("wheelbase", 1.95).value
        self.max_steer = d("max_steer", math.atan(1.95 / 3.0)).value
        self.go = d("autostart", False).value                   # follow mode: move without waiting for /lane/go

        self.conf, self.steer, self.blocked = 0.0, 0.0, 0.0
        self.t_guid = -1e9          # time of the last /lane/guidance
        self.t_good = None          # since when the lane has been seen well without a break
        self.state = ""

        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Float32MultiArray, "/lane/guidance", self.on_guidance, be)
        self.p_cmd = self.create_publisher(Twist, "/cmd_vel_lane", 10)
        self.p_state = self.create_publisher(String, "/lane/follower_state", 10)
        if self.mode == "follow":
            self.create_subscription(Bool, "/lane/go", self.on_go, 10)
            self.create_timer(0.05, self.tick)                   # 20 Hz, like the safety gate
        else:
            self.create_subscription(Twist, "/cmd_vel", self.on_nav, 10)
        self.get_logger().info(f"lane follower: mode={self.mode}"
                               + (f", speed={self.speed} m/s, waiting for /lane/go" if self.mode == "follow" else
                                  f", max correction {math.degrees(self.max_correction):.0f} deg"))

    # ------------------------------------------------------------------ inputs
    def on_guidance(self, m, now=None):
        now = time.monotonic() if now is None else now
        if len(m.data) < 2:
            return
        fresh_before = now - self.t_guid <= self.timeout
        self.conf, self.steer, self.t_guid = float(m.data[0]), float(m.data[1]), now
        self.blocked = float(m.data[7]) if len(m.data) > 7 else 0.0
        if self.conf >= self.min_conf:
            if self.t_good is None or not fresh_before:
                self.t_good = now
        else:
            self.t_good = None

    def on_go(self, m):
        self.go = bool(m.data)
        self.get_logger().warn(f"lane follow {'GO' if self.go else 'STOP'}")

    def lane_blocked(self, now):
        """Something stands in the lane closer than blocked_stop (people, a parked car, a barrier)."""
        return now - self.t_guid <= self.timeout and 0.0 < self.blocked <= self.blocked_stop

    def lane_ok(self, now):
        if now - self.t_guid > self.timeout:
            self.t_good = None
            return False
        return self.conf >= self.min_conf

    # ------------------------------------------------------------------ decisions (no ROS inside: tests/test_lane.py)
    def follow(self, now):
        """Returns (v, w, state) for follow mode."""
        if not self.go:
            return 0.0, 0.0, "LANE_IDLE"
        if self.lane_blocked(now):
            return 0.0, 0.0, "LANE_BLOCKED"
        if not self.lane_ok(now):
            return 0.0, 0.0, "LANE_LOST"
        if now - self.t_good < self.start_delay:
            return 0.0, 0.0, "LANE_WAIT"
        steer = max(-self.max_steer, min(self.max_steer, self.steer))
        v = max(self.min_speed, self.speed * (1.0 - self.curve_slowdown * abs(steer) / self.max_steer))
        return v, v * math.tan(steer) / self.wheelbase, "LANE_FOLLOW"

    def assist(self, v, w, now):
        """Nav2 command (v, w) -> (v, w, state) with the steering nudged towards the lane centre."""
        if v <= 0.05 or not self.lane_ok(now) or self.lane_blocked(now):
            return v, w, "NAV_ONLY"         # blocked lane: Nav2 plans around it, the safety gate stops for it
        nav_steer = math.atan(self.wheelbase * w / v)
        if abs(nav_steer) > self.nav_turn_limit:                # Nav2 is taking a turn: the route wins
            return v, w, "NAV_TURN"
        corr = self.assist_gain * (self.steer - nav_steer)
        corr = max(-self.max_correction, min(self.max_correction, corr))
        steer = max(-self.max_steer, min(self.max_steer, nav_steer + corr))
        return v, v * math.tan(steer) / self.wheelbase, "ASSIST"

    # ------------------------------------------------------------------ outputs
    def publish(self, v, w, state):
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        self.p_cmd.publish(out)
        self.p_state.publish(String(data=state))
        if state != self.state:
            self.get_logger().info(f"{state}  (lane confidence {self.conf:.2f}, lane steering {math.degrees(self.steer):+.1f} deg)")
            self.state = state

    def tick(self):                     # follow mode
        self.publish(*self.follow(time.monotonic()))

    def on_nav(self, m):                # assist mode: one output per Nav2 message, so the gate's NO_CMD timeout still works
        self.publish(*self.assist(m.linear.x, m.angular.z, time.monotonic()))


def main():
    rclpy.init()
    node = LaneFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.p_cmd.publish(Twist())   # leave a stop command behind
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
