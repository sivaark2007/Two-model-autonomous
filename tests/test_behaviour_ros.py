#!/usr/bin/env python3
"""test_behaviour_ros.py - the driving rules running as REAL node files, all the way down to the pretend boards:

    behaviour_planner.py -> safety_gate.py -> vehicle_bridge.py -> pretend steering / throttle / brake boards

ROS is replaced by a small stand-in that passes messages between the nodes by topic name. The world (the loop
round block 49, people, vehicles, what the camera reports) is that of navigation/behaviour_sim.py, but here the
vehicle moves as the pretend boards make it move: the brake needs 4 s for its full travel, the throttle picks
up slowly, the steering turns at 60 degrees a second. No ROS, no hardware. Takes about a minute.

  python3 tests/test_behaviour_ros.py          # run everything, prints a list
  pytest tests/test_behaviour_ros.py           # works too
"""
import json
import math
import os
import sys
import types

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from behaviour_sim import LANE, Actor, Sim  # noqa: E402
from fake_boards import FakeVehicle  # noqa: E402

DT = 0.005
PASSING = ("PASS_OUT", "PASS_ALONG", "PASS_RETURN")


class Vector3:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class Twist:
    def __init__(self):
        self.linear, self.angular = Vector3(), Vector3()


def _data(default):
    class M:
        def __init__(self, data=default):
            self.data = data
    return M


class Auto:
    """A message whose fields appear when they are used."""

    def __getattr__(self, name):
        self.__dict__[name] = Auto()
        return self.__dict__[name]


class Path:
    def __init__(self):
        self.header, self.poses = Auto(), []


class Stack:
    """The three real nodes, the pretend boards and the pretend world, with simulated time."""

    NODE_FILES = ("behaviour_planner", "safety_gate", "vehicle_bridge")

    def __init__(self, actors=(), start_s=0.0, world=None, **behaviour_params):
        self.world = world or Sim(actors, start_s=start_s)          # position, people, vehicles, camera model
        self.live = hasattr(self.world, "lane_estimate")            # a LiveSim: the planner gets the road from /lane/estimate
        self.veh = FakeVehicle()                                    # the three boards and what they do to the vehicle
        self.t, self.n = 0.0, 0
        self.subs, self.last, self.timers, self.log_lines = {}, {}, [], []
        self.camera_on, self.position_on, self.position_frozen, self.lane_on = True, True, None, True
        self.camera_delay, self.camera_stamped, self.late = 0.0, True, []      # late: (deliver at, message) of a slow camera
        self.rows = []                                              # (t, s, d, v, behaviour state)
        self.min_clear, self.min_gap = {}, {}
        self.params = {"behaviour_planner": dict(behaviour_params),
                       "safety_gate": {"cmd_topic": "/cmd_vel_behaviour"},
                       "vehicle_bridge": {"ports": ["fake0", "fake1", "fake2"]}}
        stack, ns = self, types.SimpleNamespace

        class Node:
            def __init__(self, name):
                self.node_name = name

            def declare_parameter(self, name, default):
                return ns(value=stack.params[self.node_name].get(name, default))

            def create_subscription(self, typ, topic, callback, qos):
                stack.subs.setdefault(topic, []).append(callback)

            def create_publisher(self, typ, topic, qos):
                return ns(publish=lambda m, topic=topic: stack.publish(topic, m))

            def create_timer(self, period, callback):
                stack.timers.append([period, callback, 0.0])

            def get_logger(self):
                say = lambda text, **kw: stack.log_lines.append(f"{self.node_name}: {text}")       # noqa: E731
                return ns(info=say, warn=say, error=say)

            def get_clock(self):
                return ns(now=lambda: ns(to_msg=lambda: 0, nanoseconds=int(stack.t * 1e9)))

            def destroy_node(self):
                pass

        class Buffer:                                               # tf2: where the localization says the vehicle is
            def lookup_transform(self, target, source, when):
                if not stack.position_on or (target, source) != ("odom" if stack.live else "map", "base_link"):
                    raise RuntimeError("no transform")
                w = stack.world
                t, x, y, yaw = stack.position_frozen or (stack.t, w.x, w.y, w.yaw)     # frozen = the localization hangs
                stamp = ns(sec=int(t), nanosec=int((t % 1.0) * 1e9))
                return ns(header=ns(stamp=stamp), transform=ns(
                    translation=ns(x=x, y=y, z=0.0), rotation=ns(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))

        class Serial:                                               # pyserial: port "fakeN" is pretend board N
            def __init__(self, name, baud, timeout=None, write_timeout=None):
                self.board = stack.veh.ports[int(name[-1])]

            def read(self, n):
                return self.board.take()

            def write(self, data):
                self.board.feed(data)

            def close(self):
                pass

        std = ns(Bool=_data(False), Float32=_data(0.0), Float32MultiArray=_data([]), String=_data(""))
        rtime = ns(Time=lambda *a, **k: None)
        fakes = {
            "rclpy": ns(time=rtime), "rclpy.time": rtime, "rclpy.node": ns(Node=Node),
            "rclpy.qos": ns(QoSProfile=lambda **kw: kw, ReliabilityPolicy=ns(BEST_EFFORT=1), HistoryPolicy=ns(KEEP_LAST=1)),
            "geometry_msgs": ns(), "geometry_msgs.msg": ns(Twist=Twist, PoseStamped=Auto),
            "nav_msgs": ns(), "nav_msgs.msg": ns(Odometry=Auto, Path=Path), "std_msgs": ns(), "std_msgs.msg": std,
            "tf2_ros": ns(Buffer=Buffer, TransformListener=lambda buffer, node: None), "serial": ns(Serial=Serial),
        }
        saved = {k: sys.modules.get(k) for k in list(fakes) + list(self.NODE_FILES)}
        sys.modules.update(fakes)
        for k in self.NODE_FILES:
            sys.modules.pop(k, None)
        try:
            import behaviour_planner
            import safety_gate
            import vehicle_bridge
            safety_gate.time = ns(monotonic=lambda: stack.t)        # the gate reads the clock directly
            self.planner = behaviour_planner.BehaviourNode()
            self.gate = safety_gate.SafetyGate()
            self.bridge = vehicle_bridge.VehicleBridge()
            self.planner.clock = self.bridge.clock = lambda: stack.t
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.std, self.fake_serial = std, fakes["serial"]

    def publish(self, topic, msg):
        self.last[topic] = msg
        for callback in self.subs.get(topic, []):
            callback(msg)

    def go(self, on=True):
        self.publish("/behaviour/go", self.std.Bool(on))
        return self

    @property
    def state(self):
        return self.last["/behaviour/state"].data.split(":")[0]

    @property
    def reason(self):
        return self.last["/behaviour/state"].data

    def run(self, seconds=None, until=None, limit=400.0):
        w, veh, cfg = self.world, self.veh, self.world.cfg
        real_serial = sys.modules.get("serial")                     # the bridge imports pyserial when it opens a port
        sys.modules["serial"] = self.fake_serial
        end = self.t + (seconds if seconds is not None else limit)
        try:
            while self.t < end - 1e-9:
                if self.n % 20 == 0:                                # the perception node: 10 results a second
                    shapes = [(a, a.outline(w.route)) for a in w.actors]
                    seen, vru, obs = w.camera(shapes)
                    if self.live and self.position_on:              # perception_node.py: the lane shape, same 10 results a second
                        est = w.lane_estimate()
                        if est is not None and self.lane_on:
                            self.publish("/lane/estimate", self.std.Float32MultiArray(
                                [1.0, est.confidence, *est.coef, est.z_min, est.z_max, w.route.road_width]))
                    if self.camera_on:
                        body = {"objects": seen}
                        if self.camera_stamped:
                            body["stamp"] = self.t                  # the picture is taken now ...
                        self.late.append((self.t + self.camera_delay, json.dumps(body)))      # ... and arrives camera_delay later
                        self.publish("/perception/nearest_vru", self.std.Float32(vru))
                        self.publish("/perception/nearest_obstacle", self.std.Float32(obs))
                while self.late and self.late[0][0] <= self.t + 1e-9:
                    self.publish("/perception/objects", self.std.String(self.late.pop(0)[1]))
                for timer in self.timers:
                    if self.t >= timer[2] - 1e-9:
                        timer[2] += timer[0]
                        timer[1]()
                veh.step(DT)                                        # the boards move the actuators ...
                v = veh.speed if veh.direction != "R" else -veh.speed
                w.x += v * math.cos(w.yaw) * DT                     # ... and the vehicle moves with them
                w.y += v * math.sin(w.yaw) * DT
                w.yaw += v * math.tan(math.radians(veh.steer_angle)) / cfg.wheelbase * DT
                if self.n % 10 == 0:                                # every 50 ms: the others move, distances are measured
                    self._measure(shapes if self.n % 20 == 0 else [(a, a.outline(w.route)) for a in w.actors])
                self.t += DT
                self.n += 1
                if until is not None and self.n % 10 == 0 and until(self):
                    break
        finally:
            if real_serial is None:
                sys.modules.pop("serial", None)
            else:
                sys.modules["serial"] = real_serial
        return self

    def _measure(self, shapes):
        w, cfg = self.world, self.world.cfg
        c, s = math.cos(w.yaw), math.sin(w.yaw)
        body = np.stack([w.x + c * w.body[:, 0] - s * w.body[:, 1], w.y + s * w.body[:, 0] + c * w.body[:, 1]], axis=1)
        s_now, d_now = w.route.locate(w.x, w.y, w.s_true)
        w.s_true, self.s, self.d = s_now, s_now, d_now
        for i, (a, pts) in enumerate(shapes):
            clear = 99.0
            if abs(a.s - s_now) < 25.0:
                clear = float(np.sqrt(((body[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)).min())
                self.min_clear[i] = min(self.min_clear.get(i, 99.0), clear)
                ahead = (a.s - a.length / 2) - (s_now + cfg.front)
                if ahead > 0 and abs(a.d - d_now) < a.width / 2 + cfg.half_width:
                    self.min_gap[i] = min(self.min_gap.get(i, 99.0), ahead)
            a.step(self.t, 0.05, blocked=clear < 5.0)
        self.rows.append((self.t, s_now, d_now, self.veh.speed, self.state if "/behaviour/state" in self.last else ""))

    def col(self, name, since=0.0):
        i = ("t", "s", "d", "v", "state").index(name)
        return [r[i] for r in self.rows if r[0] >= since]

    def states(self):
        out = []
        for st in self.col("state"):
            if st and (not out or out[-1] != st):
                out.append(st)
        return out


def started(actors=(), start_s=0.0, **params):
    """The stack with the boards armed (that takes them a few seconds) and the route started."""
    st = Stack(actors, start_s, **params).run(8.0)
    assert st.last["/vehicle/state"].data.startswith("READY"), st.last["/vehicle/state"].data
    assert st.state == "IDLE" and st.veh.speed == 0.0
    return st.go()


# ----------------------------------------------------------------- the tests
def test_first_road_and_first_turn_through_the_whole_chain():
    st = started()
    st.run(until=lambda x: x.s > 92.0, limit=200.0)
    s, d, v = np.array(st.col("s")), np.array(st.col("d")), np.array(st.col("v"))
    lane, route = st.planner.plan.lane_d, st.world.route
    turn = np.array([route.in_turn(x) for x in s])
    near = np.array([route.in_turn(x, before=3.0, after=8.0) for x in s])
    assert st.s > 92.0, f"got only to {st.s:.0f} m: {st.reason} / {st.last['/vehicle/state'].data}"
    assert np.abs(d[~near & (s > 4)] - lane).max() < 0.2, "does not hold the lane on the straight"
    assert d.min() > 0.9 and d.max() < 2.6, f"turn not in the left lane: d from {d.min():.2f} to {d.max():.2f}"
    assert v.max() <= 1.05 and v[turn].max() <= 0.68, f"{v.max():.2f} m/s, {v[turn].max():.2f} m/s in the turn"
    assert st.states()[:4] == ["IDLE", "DRIVE", "TURN", "DRIVE"], st.states()
    assert st.last["/vehicle/state"].data == "DRIVING: following the command" and st.veh.together == 0
    path = st.last["/behaviour/path"]
    assert len(path.poses) == 26 and path.header.frame_id == "map"


def test_stops_at_the_end_of_the_route():
    length = Sim().route.length
    st = started(start_s=length - 30.0)
    st.run(until=lambda x: x.state == "ARRIVED" and x.veh.speed == 0.0, limit=120.0).run(8.0)
    assert st.state == "ARRIVED" and st.veh.speed == 0.0
    assert abs(st.s - length) < 0.8, f"stopped {st.s - length:+.2f} m from the end"
    assert st.veh.brake_level > 55 and st.last["/vehicle/state"].data.startswith("READY")


def test_person_in_the_lane_through_the_whole_chain():
    st = started([Actor("person", 32.0, LANE, plan=[(60.0, 0.0, 0.8), (64.0, 0.0, 0.0)])])
    st.run(55.0)
    assert st.state == "WAIT_PERSON" and st.veh.speed == 0.0, st.reason
    assert st.min_gap[0] >= 5.5, f"stopped only {st.min_gap[0]:.1f} m before the person"
    st.run(until=lambda x: x.s > 45.0, limit=60.0)
    assert st.s > 45.0 and not set(PASSING) & set(st.states())

def _stop_gap_with_a_slow_camera(delay, **params):
    st = Stack([Actor("person", 32.0, LANE, plan=[(60.0, 0.0, 0.8), (64.0, 0.0, 0.0)])], **params).run(8.0)
    assert st.last["/vehicle/state"].data.startswith("READY")
    st.camera_delay = delay
    st.go().run(55.0)
    return st


def test_a_slow_camera_is_allowed_for_by_the_picture_time():
    """The camera results arrive 0.4 s after the picture was taken. The planner knows the picture time and the
    speed, so it still stops as far from the person as with a fast camera (the gate sees the same delay)."""
    fast = _stop_gap_with_a_slow_camera(0.0)
    slow = _stop_gap_with_a_slow_camera(0.4)
    blind = _stop_gap_with_a_slow_camera(0.4, latency_compensation=False)
    assert fast.state == slow.state == "WAIT_PERSON", (fast.state, slow.state)
    assert slow.min_gap[0] >= 5.5, f"slow camera: stopped only {slow.min_gap[0]:.1f} m before the person"
    assert slow.min_gap[0] >= blind.min_gap[0] - 0.05, f"allowing for the delay must not be worse: {slow.min_gap[0]:.2f} vs {blind.min_gap[0]:.2f}"
    assert abs(slow.min_gap[0] - fast.min_gap[0]) < 1.0, f"{slow.min_gap[0]:.1f} m with a slow camera, {fast.min_gap[0]:.1f} m with a fast one"


def test_pictures_older_than_the_limit_count_as_no_camera():
    st = started()
    st.run(20.0)
    assert st.veh.speed > 0.5
    st.camera_delay = 0.9                                          # every result is 0.9 s old when it arrives
    st.run(6.0)
    assert st.state == "STOP_NO_CAMERA" and st.veh.speed == 0.0, (st.state, st.reason)
    st.camera_delay = 0.05
    st.run(5.0)
    assert st.state != "STOP_NO_CAMERA", "must go on when the camera is fast again"


def test_results_without_a_picture_time_still_work():
    st = started()
    st.camera_stamped = False
    st.run(15.0)
    assert st.veh.speed > 0.5 and st.state in ("DRIVE", "SLOWING", "TURN")


def test_passing_is_off_unless_asked_for():
    st = started([Actor("car", 32.0, LANE)])
    st.run(75.0)
    assert st.state == "WAIT_VEHICLE" and "switched off" in st.reason and st.veh.speed == 0.0, st.reason
    assert st.min_clear[0] >= 5.0 and not set(PASSING) & set(st.states())


def test_parked_car_is_passed_when_passing_is_on():
    st = started([Actor("car", 32.0, LANE)], allow_passing=True)
    st.run(until=lambda x: x.s > 52.0 and x.planner.plan.mode == "LANE", limit=160.0)
    assert [x for x in st.states() if x in PASSING] == list(PASSING), (st.states(), st.reason)
    assert st.min_clear[0] >= 0.45, f"only {st.min_clear[0]:.2f} m from the parked car"
    assert abs(st.d - st.planner.plan.lane_d) < 0.35 and st.state == "DRIVE"
    d = np.array(st.col("d"))
    assert d.min() - st.world.cfg.half_width > st.world.route.right_edge + 0.3
    assert st.veh.together == 0, "throttle and brake were on together"


def test_stop_command_lost_camera_and_lost_position():
    st = started()
    st.run(15.0)
    assert st.veh.speed > 0.8
    st.go(False).run(5.0)
    assert st.state == "IDLE" and st.veh.speed == 0.0
    st.go().run(10.0)
    assert st.veh.speed > 0.8
    st.camera_on = False
    st.run(5.0)
    assert st.veh.speed == 0.0 and st.state == "STOP_NO_CAMERA", st.reason
    st.camera_on = True
    st.run(10.0)
    assert st.veh.speed > 0.8
    st.position_on = False
    st.run(5.0)
    assert st.veh.speed == 0.0 and st.state == "STOP_NO_POSITION", st.reason
    st.position_on = True
    st.run(10.0)
    assert st.veh.speed > 0.8
    w = st.world
    st.position_frozen = (st.t, w.x, w.y, w.yaw)                    # the localization hangs: the same old position again and again
    st.run(5.0)
    assert st.veh.speed == 0.0 and st.state == "STOP_NO_POSITION", "an old position must not be used"


# ----------------------------------------------------------------- the live road (no map, no route)
def live_stack(actors=(), seed=3, **params):
    from live_sim import LiveSim, random_road
    road = random_road(seed, curvy=False)
    world = LiveSim(road, actors, paint=True, seed=seed)
    st = Stack(world=world, live=True, **params).run(8.0)
    assert st.last["/vehicle/state"].data.startswith("READY"), st.last["/vehicle/state"].data
    assert st.veh.speed == 0.0
    return st.go()


def test_live_road_is_driven_through_the_whole_chain_without_a_map():
    st = live_stack()
    st.run(until=lambda x: x.s > 120.0, limit=250.0)
    s, d, v = np.array(st.col("s")), np.array(st.col("d")), np.array(st.col("v"))
    target = st.world.target_d
    assert st.s > 120.0, f"got only to {st.s:.0f} m: {st.reason} / {st.last['/vehicle/state'].data}"
    assert np.abs(d[s > 6] - target).max() < 0.45, f"off the lane by {np.abs(d[s > 6] - target).max():.2f} m"
    assert v.max() < 1.15, f"too fast: {v.max():.2f} m/s"
    assert st.planner.plan.route.live and "LIVE" in " ".join(st.log_lines)


def test_live_road_person_in_the_lane_through_the_whole_chain():
    from live_sim import random_road
    lane = random_road(3, curvy=False).road_width / 2 - 1.75
    st = live_stack([Actor("person", 60.0, lane, plan=[(40.0, 0.0, 0.0), (80.0, 0.0, 0.8), (84.0, 0.0, 0.0)])])
    st.run(until=lambda x: x.s > 85.0 or x.t > 200.0, limit=300.0)
    assert 6.0 <= st.min_gap.get(0, 99.0) <= 9.0, f"stopped {st.min_gap.get(0, 99.0):.1f} m before the person"
    assert "WAIT_PERSON" in st.states() and st.s > 85.0, (st.states(), st.s)


def test_live_road_stops_when_the_lane_is_lost_and_goes_on_when_it_is_back():
    st = live_stack()
    st.run(until=lambda x: x.s > 30.0, limit=120.0)
    st.lane_on = False
    st.run(until=lambda x: x.veh.speed < 0.01 and x.t > 0, limit=30.0)
    s_stop = st.s
    assert st.state in ("STOP_NO_ROAD", "SLOWING", "DRIVE") and st.veh.speed < 0.01, (st.state, st.veh.speed)
    st.run(3.0)
    assert st.state == "STOP_NO_ROAD", st.reason
    st.lane_on = True
    st.run(until=lambda x: x.s > s_stop + 10.0, limit=60.0)
    assert st.s > s_stop + 10.0, f"did not drive on: {st.reason}"


def test_live_lane_message_is_read_correctly():
    st = live_stack()
    node, M = st.planner, st.std.Float32MultiArray
    st.publish("/lane/estimate", M([0.0, 0.9, 0.1, 0.2, 0.03, 2.5, 14.0, -1.0]))      # "no lane", width unknown
    assert node.new_lane.valid is False and node.lane_road_width is None
    st.publish("/lane/estimate", M([1.0, 0.8, 0.1, 0.2, 0.03, 2.5, 14.0, 5.5]))
    lane = node.new_lane
    assert lane.valid and abs(lane.confidence - 0.8) < 1e-6 and lane.z_max == 14.0 and node.lane_road_width == 5.5
    assert abs(lane.right_at(10.0) - (np.float32(0.1) + np.float32(0.2) * 10 + np.float32(0.03) * 100)) < 1e-4
    node.new_lane = None
    st.publish("/lane/estimate", M([1.0, 0.8, 0.1]))                                  # too short: ignored
    assert node.new_lane is None


def test_planner_drives_the_map_only_while_localized():
    """require_localized: no /navigation/instruction or a status other than LOCALIZED = stand still (and do not touch the route state);
    LOCALIZED = drive; WEAK = crawl for weak_max seconds, then stop."""
    st = Stack(require_localized=True, instruction_timeout=1e9).run(8.0)
    assert st.last["/vehicle/state"].data.startswith("READY")
    st.go().run(5.0)
    assert st.state == "STOP_NOT_LOCALIZED" and st.veh.speed == 0.0 and "navigator is not running" in st.reason
    st.publish("/navigation/instruction", st.std.String('{"status": "NOT LOCALIZED"}'))
    st.run(3.0)
    assert st.state == "STOP_NOT_LOCALIZED" and "not localized" in st.reason and st.s < 1.0
    st.publish("/navigation/instruction", st.std.String('{"status": "LOCALIZED"}'))
    st.run(until=lambda x: x.s > 15.0, limit=60.0)
    assert st.s > 15.0 and st.state in ("DRIVE", "SLOWING", "TURN"), (st.s, st.reason)
    st.publish("/navigation/instruction", st.std.String('{"status": "JUMP"}'))        # the map position just moved by over 1 m
    st.run(6.0)
    assert st.state == "STOP_NOT_LOCALIZED" and st.veh.speed < 0.05
    node, now = st.planner, st.planner.clock()
    node.loc_status, node.t_instr, node.t_localized = "WEAK", now, now - 5.0
    assert node.localization(now) == (True, 0.5, "")
    node.t_localized = now - 40.0
    assert node.localization(now)[0] is False


def test_safety_gate_stops_earlier_when_it_is_fast():
    st = Stack()
    gate = st.gate
    st.t = 10.0
    gate.t_cmd = gate.t_perc = 10.0
    gate.vru, gate.obs = 99.0, 3.6
    gate.cmd.linear.x = 1.0
    assert gate.decide(10.0)[1] == "SLOW"                        # 3.6 m at 1 m/s: still allowed (crawling)
    gate.cmd.linear.x = 2.0
    assert gate.decide(10.0) == (0.0, "STOP_OBSTACLE")           # the same 3.6 m at 2 m/s: no room left to stop
    gate.t_blocked = -1e9
    gate.cmd.linear.x = 1.0
    gate.t_speed, gate.speed_meas = 10.0, 2.0                    # the bridge says we really do 2 m/s (downhill)
    st.t = 10.0
    assert gate.decide(10.0)[1] == "STOP_OBSTACLE"


def test_safety_gate_crawls_when_the_depth_is_blind():
    """Depth quality under 0.3 (covered lens, glare) = 99 m can mean "blind": the speed is capped, never raised, and an old message is ignored."""
    st = Stack()
    gate = st.gate
    st.t = 10.0
    gate.t_cmd = gate.t_perc = 10.0
    gate.vru = gate.obs = 99.0
    gate.cmd.linear.x = 1.0
    gate.on_depth_quality(st.std.Float32(0.9))
    assert gate.decide(10.0) == (1.0, "OK")
    gate.on_depth_quality(st.std.Float32(0.1))
    scale, state = gate.decide(10.0)
    assert state == "SLOW" and abs(scale - 0.4) < 1e-9, (scale, state)
    gate.cmd.linear.x = 0.3                                      # already slower: untouched
    assert gate.decide(10.0) == (1.0, "OK")
    gate.cmd.linear.x = 1.0
    gate.vru = 4.0                                               # a person is still a stop
    assert gate.decide(10.0)[1] == "STOP_VRU"
    gate.vru = 99.0
    gate.t_cmd = gate.t_perc = 12.0
    assert gate.decide(12.0) == (1.0, "OK"), "a quality message older than 1 s is ignored"


def test_safety_gate_follows_the_risk_speed_limit():
    """/perception/risk_speed (from risk_core via perception_node) can only LOWER the speed, never raise it, and a stale message is ignored."""
    st = Stack()
    gate = st.gate
    st.t = 10.0
    gate.t_cmd = gate.t_perc = 10.0
    gate.vru = gate.obs = 99.0
    gate.cmd.linear.x = 1.0
    assert gate.decide(10.0) == (1.0, "OK")
    gate.on_risk(st.std.Float32(0.5))                           # prediction says: at most 0.5 m/s
    scale, state = gate.decide(10.0)
    assert state == "RISK" and abs(scale - 0.5) < 1e-9, (scale, state)
    gate.cmd.linear.x = 0.3                                      # already slower than the limit: untouched
    assert gate.decide(10.0) == (1.0, "OK")
    gate.cmd.linear.x = 1.0
    gate.on_risk(st.std.Float32(0.1))                            # below 0.2 m/s: stop
    assert gate.decide(10.0) == (0.0, "STOP_RISK")
    gate.on_risk(st.std.Float32(99.0))                           # no limit
    assert gate.decide(10.0) == (1.0, "OK")
    gate.on_risk(st.std.Float32(0.1))
    gate.t_cmd = gate.t_perc = 11.0
    assert gate.decide(11.0)[1] == "OK", "a risk message older than 0.6 s is ignored (the distance rules still hold)"
    gate.t_risk, gate.vru = 10.9, 4.0                            # the distance rule is stricter: it wins
    gate.risk = 0.9
    assert gate.decide(11.0)[1] == "STOP_VRU"
    gate.vru, gate.use_risk, gate.t_blocked = 99.0, False, -1e9
    assert gate.decide(11.0) == (1.0, "OK"), "switched off by parameter"


TESTS = [test_first_road_and_first_turn_through_the_whole_chain, test_stops_at_the_end_of_the_route,
         test_person_in_the_lane_through_the_whole_chain, test_passing_is_off_unless_asked_for,
         test_parked_car_is_passed_when_passing_is_on, test_stop_command_lost_camera_and_lost_position,
         test_live_road_is_driven_through_the_whole_chain_without_a_map, test_live_road_person_in_the_lane_through_the_whole_chain,
         test_live_road_stops_when_the_lane_is_lost_and_goes_on_when_it_is_back,
         test_live_lane_message_is_read_correctly, test_a_slow_camera_is_allowed_for_by_the_picture_time,
         test_pictures_older_than_the_limit_count_as_no_camera, test_results_without_a_picture_time_still_work, test_safety_gate_follows_the_risk_speed_limit,
         test_safety_gate_crawls_when_the_depth_is_blind, test_safety_gate_stops_earlier_when_it_is_fast,
         test_planner_drives_the_map_only_while_localized]

if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("  PASS ", fn.__name__[5:].replace("_", " "))
        except Exception as e:                                      # noqa: BLE001 - a crash is a failure too
            failed += 1
            print("  FAIL ", fn.__name__[5:].replace("_", " "), "-", type(e).__name__, e)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
