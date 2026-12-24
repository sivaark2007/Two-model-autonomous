#!/usr/bin/env python3
"""safety_gate.py - last check between Nav2 and the vehicle.

  in : /cmd_vel                       Twist from Nav2 (velocity_smoother output)
                                      (parameter cmd_topic; /cmd_vel_lane when lane_follower.py is used,
                                      /cmd_vel_joy when joy_drive.py is used)
       /perception/nearest_vru        Float32 m, person/bicycle/animal in the driving corridor (99 = none)
       /perception/nearest_obstacle   Float32 m, any detected object in the corridor (99 = none)
       /perception/risk_speed         Float32 m/s, speed limit from the prediction of the objects (99 = none), risk_core.py
       /safety/estop                  Bool, true = stop and stay stopped until false (manual e-stop)
  out: /cmd_vel_safe                  Twist the vehicle driver must follow
       /vehicle/steering_angle_cmd    Float32 rad, front-wheel angle for the Ackermann buggy
       /safety/state                  String: OK / SLOW / RISK / STOP_RISK / STOP_VRU / STOP_OBSTACLE /
                                      STOP_NO_PERCEPTION / ESTOP / NO_CMD

Distances from perception are measured from the CAMERA, which sits about 0.37 m behind the front bumper.
The camera is the only sensor (the LiDAR was removed from the project on 18 Dec 2026).
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Float32, String

from stopping import StopCfg, distance_scale


class SafetyGate(Node):
    def __init__(self):
        super().__init__("safety_gate")
        d = self.declare_parameter
        self.stop_vru = d("stop_vru", 6.0).value            # m, stop for people/animals closer than this
        self.stop_obs = d("stop_obstacle", 3.0).value        # m, stop for any object closer than this
        self.slow_dist = d("slow_distance", 12.0).value      # m, start slowing down from here
        self.min_scale = d("min_speed_scale", 0.3).value
        # the stop distances grow with speed: v * delay + v^2 / (2 * decel) + margin (stopping.py); the numbers above are the minimum
        self.stopcfg = StopCfg(self.stop_vru, self.stop_obs, self.slow_dist, self.min_scale,
                               delay=d("stop_delay", 0.8).value, decel=d("stop_decel", 1.2).value,
                               margin=d("stop_margin", 1.0).value, vru_extra=d("stop_vru_extra", 3.0).value,
                               dynamic=d("dynamic_stop", True).value)
        self.speed_meas, self.t_speed = 0.0, -1e9               # /vehicle/speed from the bridge, when it runs
        self.hold = d("resume_delay", 2.0).value             # s the path must stay clear before moving again
        self.use_risk = d("use_risk", True).value            # speed limit from the prediction of the objects (risk_core.py, via perception_node)
        self.risk_timeout = d("risk_timeout", 0.6).value     # s: an older risk message is ignored (the distance rules still hold)
        self.risk_stop = d("risk_stop_below", 0.2).value     # m/s: a limit below this is a stop
        self.blind_below = d("depth_blind_below", 0.3).value        # /safety/depth_quality under this = the depth is blind (covered lens, glare, dark)
        self.blind_speed = d("depth_blind_speed", 0.4).value        # m/s: the most we drive then. "Nothing seen" is not "free" when blind
        self.depth_timeout = d("depth_timeout", 1.0).value          # s: an older quality message is ignored
        self.depth_q, self.t_depth = 1.0, -1e9
        self.require_perception = d("require_perception", True).value
        self.perc_timeout = d("perception_timeout", 1.0).value
        self.cmd_timeout = d("cmd_timeout", 0.5).value
        self.cmd_topic = d("cmd_topic", "/cmd_vel").value    # /cmd_vel_lane when lane_follower.py sits in between
        self.wheelbase = d("wheelbase", 1.95).value
        self.max_steer = d("max_steer", math.atan(1.95 / 3.0)).value   # from 3.0 m min turn radius

        self.vru = self.obs = 99.0
        self.risk = 99.0
        self.t_risk = -1e9
        self.t_perc = 0.0
        self.t_cmd = 0.0
        self.t_blocked = 0.0
        self.why = "STOP_OBSTACLE"
        self.estop = False
        self.cmd = Twist()
        self.steer = 0.0
        self.state = ""

        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Twist, self.cmd_topic, self.on_cmd, 10)
        self.create_subscription(Float32, "/perception/nearest_vru", self.on_vru, be)
        self.create_subscription(Float32, "/perception/nearest_obstacle", self.on_obs, be)
        self.create_subscription(Float32, "/perception/risk_speed", self.on_risk, be)
        self.create_subscription(Float32, "/vehicle/speed", self.on_speed, be)
        self.create_subscription(Float32, "/safety/depth_quality", self.on_depth_quality, be)
        self.create_subscription(Bool, "/safety/estop", self.on_estop, 10)
        self.p_cmd = self.create_publisher(Twist, "/cmd_vel_safe", 10)
        self.p_steer = self.create_publisher(Float32, "/vehicle/steering_angle_cmd", 10)
        self.p_state = self.create_publisher(String, "/safety/state", 10)
        self.event_driven = bool(d("event_driven", True).value)
        self.create_timer(0.05, self.tick)   # 20 Hz output (watchdog), also when Nav2 is silent
        self.get_logger().info(
            f"safety gate: stop VRU<{self.stop_vru} m, obstacle<{self.stop_obs} m, "
            f"slow<{self.slow_dist} m, require_perception={self.require_perception}, input={self.cmd_topic}")

    # event-driven: every new command or distance is checked and passed on AT ONCE (before: up to 50 ms wait for the
    # next 20 Hz tick). The timer stays as the watchdog (no command / no perception -> stop).
    def _now(self):
        if self.event_driven:
            self.tick()

    def on_cmd(self, m):
        self.cmd, self.t_cmd = m, time.monotonic()
        self._now()

    def on_vru(self, m):
        self.vru, self.t_perc = m.data, time.monotonic()
        self._now()

    def on_obs(self, m):
        self.obs, self.t_perc = m.data, time.monotonic()
        self._now()

    def on_speed(self, m):
        self.speed_meas, self.t_speed = abs(m.data), time.monotonic()

    def on_risk(self, m):
        self.risk, self.t_risk = m.data, time.monotonic()
        self._now()

    def on_depth_quality(self, m):
        self.depth_q, self.t_depth = m.data, time.monotonic()
        self._now()

    def on_estop(self, m):
        self.estop = m.data
        self.get_logger().warn(f"E-STOP {'ON' if m.data else 'released'}")

    def decide(self, now):
        """Returns (speed scale 0..1, state)."""
        if self.estop:
            return 0.0, "ESTOP"
        if now - self.t_cmd > self.cmd_timeout:
            return 0.0, "NO_CMD"
        if now - self.t_perc > self.perc_timeout:
            if self.require_perception:
                return 0.0, "STOP_NO_PERCEPTION"
            self.vru = self.obs = 99.0           # forget stale distances

        # the stop distances belong to the speed we are asked for (or drive, if that is more): see stopping.py
        v_now = max(abs(self.cmd.linear.x), self.speed_meas if now - self.t_speed < 0.5 else 0.0)
        scale, state = distance_scale(self.vru, self.obs, v_now, self.stopcfg)
        if state.startswith("STOP"):
            self.t_blocked, self.why = now, state
            return 0.0, state
        if now - self.t_blocked < self.hold:        # path must stay clear for resume_delay seconds
            return 0.0, self.why
        # prediction (risk_core.py): somebody who will walk into our way, a vehicle that cuts in: a speed limit in m/s,
        # also when they are further away than the distance rules look. Only ever lowers the speed.
        if self.use_risk and now - self.t_risk <= self.risk_timeout and self.risk < 90.0:
            if self.risk < self.risk_stop:
                return 0.0, "STOP_RISK"
            v = abs(self.cmd.linear.x)
            if v > self.risk and self.risk / v < scale:
                scale, state = self.risk / v, "RISK"
        # the depth cannot see (lens covered, glare, dark): the distances above say "99 m = clear" without knowing.
        # Crawl at depth_blind_speed so a stop is still short.
        if now - self.t_depth <= self.depth_timeout and self.depth_q < self.blind_below:
            v = abs(self.cmd.linear.x)
            if v > self.blind_speed and self.blind_speed / v < scale:
                scale, state = self.blind_speed / v, "SLOW"
        return scale, state

    def tick(self):
        now = time.monotonic()
        scale, state = self.decide(now)
        out = Twist()
        v, w = self.cmd.linear.x, self.cmd.angular.z
        if scale > 0.0:
            out.linear.x = v * scale
            out.angular.z = w * scale          # same path curvature at the lower speed
        if abs(v) > 0.05:                      # Ackermann: tan(delta) = L * w / v (curvature is speed independent;
                                               # true in reverse too, where w and v both change sign)
            self.steer = max(-self.max_steer, min(self.max_steer, math.atan(self.wheelbase * w / v)))
        self.p_cmd.publish(out)
        self.p_steer.publish(Float32(data=float(self.steer)))
        self.p_state.publish(String(data=state))
        if state != self.state:
            text = f"{state}  (vru={self.vru:.1f} m, obstacle={self.obs:.1f} m)"
            if state in ("OK", "SLOW", "RISK"):      # rclpy forbids one call site logging at two severities
                self.get_logger().info(text)
            else:
                self.get_logger().warn(text)
            self.state = state


def main():
    rclpy.init()
    node = SafetyGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.p_cmd.publish(Twist())   # leave the vehicle with a stop command
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
