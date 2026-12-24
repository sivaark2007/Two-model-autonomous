#!/usr/bin/env python3
"""test_bridge.py - tests for the vehicle bridge that need NO boards, NO serial port and NO ROS.

The bridge logic (navigation/bridge_core.py) is connected to three pretend boards and a pretend vehicle
(navigation/fake_boards.py). Time is simulated, so 60 seconds of driving take a moment.

  python3 tests/test_bridge.py          # run everything, prints a list
  pytest tests/test_bridge.py           # works too
"""
import math
import os
import random
import re
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

import board_protocol as bp  # noqa: E402
from board_protocol import ACTIVE, FAULT, SAFE  # noqa: E402
from bridge_core import BridgeConfig, BridgeCore  # noqa: E402
from fake_boards import PULSES_PER_METRE, FakeVehicle  # noqa: E402

DT = 0.005


class Rig:
    """The bridge, the three fake boards and the fake vehicle, wired together."""

    def __init__(self, cfg=None, noise=0.0, seed=1):
        self.veh, self.core = FakeVehicle(), BridgeCore(3, cfg)
        self.t, self.n = 0.0, 0
        self.jetson_on = True           # False = the Jetson has crashed: nothing is sent or read
        self.cmd = None                 # (speed m/s, steering rad) sent with every tick, None = no commands
        self.safety = "OK"              # /safety/state, None = never published (bench)
        self.noise, self.rng = noise, random.Random(seed)
        self.sent = []                  # every line the bridge sent: (time, port, text)

    def damage(self, data):
        if self.noise and data and self.rng.random() < self.noise:
            i = self.rng.randrange(len(data))
            data = data[:i] + bytes([self.rng.choice(b"0123456789,$*AXZ\n")]) + data[i + 1:]
        return data

    def run(self, seconds):
        for _ in range(int(round(seconds / DT))):
            if self.jetson_on and self.n % 10 == 0:                 # every 50 ms
                if self.cmd is not None:
                    self.core.set_command(self.cmd[0], self.cmd[1], self.t)
                if self.safety is not None:
                    self.core.set_safety_state(self.safety, self.t)
                for i, data in self.core.tick(self.t):
                    self.sent.append((self.t, i, data.decode().strip()))
                    self.veh.ports[i].feed(self.damage(data))
            self.veh.step(DT)
            for i, port in enumerate(self.veh.ports):
                data = port.take()
                if data and self.jetson_on:
                    self.core.receive(i, self.damage(data), self.t)
            self.t += DT
            self.n += 1
        return self

    def drive(self, speed, steer_deg=0.0, seconds=1.0):
        self.cmd = (speed, math.radians(steer_deg))
        return self.run(seconds)

    def board(self, role):
        return self.veh.boards[role]

    def states(self):
        return tuple(self.board(r).state for r in bp.ROLES)


def ready_rig(**kw):
    rig = Rig(**kw)
    rig.drive(0.0, 0.0, 2.0)
    assert rig.core.state == "READY", (rig.core.state, rig.core.reason)
    return rig


# ----------------------------------------------------------------- the interface page as code
def test_protocol_matches_the_interface_page():
    page = ["$STR,57,12.5,1*52", "$STS,57,1,A,11.8,35,0,0*1A", "$THR,57,0.80,F,1*2D", "$THS,57,1,A,0.76,2.41,F,18342,0*71",
            "$BRK,57,0,1*74", "$BRS,57,1,A,2,1,0*02", "$ID?*32", "$ID,STEERING,1.0,1*2A"]
    for text in page:
        assert bp.parse(text) is not None, text
    assert bp.steer_cmd(57, 12.5, 1) == page[0] and bp.throttle_cmd(57, 0.8, "F", 1) == page[2] and bp.brake_cmd(57, 0, 1) == page[4]
    st = bp.parse_status(page[3])
    assert (st.role, st.seq, st.state, st.mode, st.speed, st.volts, st.dir, st.ticks, st.faults) == \
           ("THROTTLE", 57, ACTIVE, "A", 0.76, 2.41, "F", 18342, 0)
    assert bp.parse_id(page[7]) == ("STEERING", "1.0", "1")
    for bad in ("$STR,57,12.5,1*53",            # wrong checksum
                "$STR,57,72.5,1*52",            # one character damaged on the wire
                bp.line("STR", 57, "12.5"),     # a field missing
                bp.line("XYZ", 1, 2, 3),        # unknown name
                bp.line("STS", *(["1"] * 7)) + "x",
                "$" + "A" * 70 + "*00"):        # too long
        assert bp.parse(bad) is None, bad
    assert bp.parse("noise$STR,57,12.5,1*52\r") == ("STR", ["57", "12.5", "1"])       # junk before '$' is ignored
    assert bp.parse_status(bp.line("STS", 1, 7, "A", "0.0", 0, 0, 0)) is None         # state 7 does not exist
    # every example line written in docs/interface.md must be accepted by this code
    path = os.path.join(ROOT, "docs", "interface.md")
    if os.path.exists(path):
        lines = re.findall(r"\$[A-Z?][A-Za-z0-9?,.\-]*\*[0-9A-F]{2}", open(path, encoding="utf-8").read())
        assert len(lines) >= 25
        for text in lines:
            assert (bp.parse(text) is None) == text.endswith("1*00"), text            # the one deliberately bad line


def test_fake_boards_follow_the_interface_page():
    veh = FakeVehicle()
    s, t, b = (veh.boards[r] for r in bp.ROLES)

    def ask(board, text, wait=0.0):
        board.take()
        board.feed((text + "\n").encode())
        for _ in range(int(wait / DT)):
            veh.step(DT)
        return board.take().decode().strip()

    assert bp.parse_id(s.take().decode().strip())[0] == "STEERING"              # says who it is after power-up
    assert bp.parse_id(ask(t, "$ID?*32"))[0] == "THROTTLE"
    assert bp.parse_status(ask(s, bp.steer_cmd(1, 0, 1))).state == SAFE         # enable 1 alone does not arm
    assert bp.parse_status(ask(s, bp.steer_cmd(2, 0, 0))).state == SAFE
    assert bp.parse_status(ask(s, bp.steer_cmd(3, 0, 1))).state == ACTIVE       # 0 then 1 arms
    st = bp.parse_status(ask(s, bp.steer_cmd(4, 80.0, 1)))
    assert st.faults == bp.F_RANGE_WARNING and s.target == 50.0                 # limited, with a warning
    assert ask(s, "$STR,5,10.0,1*00") == ""                                     # wrong checksum: no reply
    assert ask(s, bp.brake_cmd(6, 50, 1)) == ""                                 # a brake command to the steering board
    # timeout: commands every 50 ms keep it alive, 0.3 s of silence makes it safe
    for k in range(20):
        ask(s, bp.steer_cmd(10 + k, 10.0, 1), 0.05)
    assert s.state == ACTIVE and abs(veh.steer_angle - 10.0) < 0.5
    for _ in range(int(0.35 / DT)):
        veh.step(DT)
    st = bp.parse_status(ask(s, bp.steer_cmd(40, 10.0, 1)))
    assert st.state == SAFE and st.faults == bp.F_TIMEOUT                       # and enable 1 does not bring it back
    # brake: full in Auto when safe, released in Manual
    for _ in range(int(5.0 / DT)):
        veh.step(DT)
    assert b.state == SAFE and veh.brake_level > 99
    veh.switch = "M"
    for _ in range(int(5.0 / DT)):
        veh.step(DT)
    assert veh.brake_level < 1 and bp.parse_status(ask(b, bp.brake_cmd(1, 100, 1))).mode == "M"
    assert bp.parse_status(ask(t, bp.throttle_cmd(1, 0, "N", 0))).mode == "M"
    veh.switch = "O"
    assert bp.parse_status(ask(t, bp.throttle_cmd(2, 0, "N", 0))).mode == "O"
    assert bp.parse_status(ask(b, bp.brake_cmd(2, 0, 0))).mode == "M"           # brake board only knows "not Auto"
    # restart while enable 1 keeps arriving: stays safe
    veh.switch = "A"
    ask(b, bp.brake_cmd(3, 100, 0)); ask(b, bp.brake_cmd(4, 100, 1))
    assert b.state == ACTIVE
    b.power_up()
    assert bp.parse_id(b.take().decode().strip())[0] == "BRAKE"
    assert bp.parse_status(ask(b, bp.brake_cmd(5, 0, 1))).state == SAFE


# ----------------------------------------------------------------- bridge + boards + vehicle
def test_finds_the_boards_and_arms_them():
    rig = Rig().run(6.0)                                            # no command at all yet
    core = rig.core
    assert [l.role for l in core.links] == ["BRAKE", "STEERING", "THROTTLE"]      # the order the ports came up in
    assert core.state == "READY" and rig.states() == (ACTIVE, ACTIVE, ACTIVE)
    assert rig.veh.brake_level > 99 and rig.veh.speed == 0.0                      # no command: full brake
    assert core.rearms == 0


def test_drives_steers_and_stops():
    rig = ready_rig()
    rig.drive(1.0, 10.0, 12.0)
    v = rig.veh
    assert rig.core.state == "DRIVING" and abs(v.speed - 1.0) < 0.05 and abs(v.steer_angle - 10.0) < 0.3
    assert v.brake_level < 1.0
    assert abs(rig.core.speed - v.speed) < 0.02 and abs(math.degrees(rig.core.steer_rad) - v.steer_angle) < 0.2
    d = v.distance
    rig.drive(0.0, 10.0, 8.0)
    assert rig.core.state == "READY" and v.speed == 0.0 and abs(v.brake_level - 60) < 1    # standing: brake held
    assert v.together == 0, "throttle and brake were on together"
    assert abs(rig.core.distance - v.distance) < 0.3 and v.distance > d                   # odometry from speed * time


def test_throttle_waits_for_the_brake_to_release():
    rig = ready_rig()                                               # brake is full here
    rig.drive(1.0, 0.0, 1.0)
    assert rig.veh.speed == 0.0 and rig.core.reason == "waiting for the brake to release"
    rig.run(4.0)
    assert rig.veh.speed > 0.2 and rig.veh.together == 0


def test_steering_command_is_limited():
    rig = ready_rig()
    rig.drive(0.5, 60.0, 4.0)
    assert abs(rig.veh.steer_angle - 33.0) < 0.3                    # the navigation limit, not the 50 of the board
    rig.drive(0.5, -60.0, 4.0)
    assert abs(rig.veh.steer_angle + 33.0) < 0.3


def test_no_command_stops_the_vehicle():
    rig = ready_rig().drive(1.5, 0.0, 12.0)
    assert rig.veh.speed > 1.4
    rig.cmd = None                                                  # Nav2 / the gate went silent
    rig.run(0.7)
    assert rig.core.reason == "no driving command" and not rig.veh.driving()
    rig.run(6.0)
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99 and rig.states() == (ACTIVE, ACTIVE, ACTIVE)


def test_safety_gate_stop_means_full_brake():
    rig = ready_rig().drive(1.0, 0.0, 10.0)
    rig.safety = "STOP_VRU"
    rig.drive(1.0, 0.0, 6.0)                                        # the speed command is still 1.0
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99 and rig.core.reason == "safety gate: STOP_VRU"
    rig.safety = "OK"
    rig.drive(1.0, 0.0, 10.0)
    assert rig.veh.speed > 0.9 and rig.veh.together == 0


def test_risk_slows_but_is_not_a_stop():
    """The gate says RISK while it caps the speed: the bridge must keep driving, not brake with 100 %."""
    rig = ready_rig().drive(1.0, 0.0, 10.0)
    rig.safety = "RISK"
    rig.drive(0.6, 0.0, 6.0)
    assert rig.veh.speed > 0.5 and rig.veh.brake_level < 10 and "safety gate" not in rig.core.reason


def test_a_gate_that_goes_silent_stops_the_vehicle():
    """Heard from the gate and then nothing for over 1 s = stop. Never heard from one (bench) = drive."""
    rig = ready_rig().drive(1.0, 0.0, 10.0)
    rig.safety = None                                               # the gate has died: no more /safety/state
    rig.drive(1.0, 0.0, 6.0)
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99 and rig.core.reason == "safety gate: SILENT"
    bench = Rig()
    bench.safety = None
    bench.run(3.0)
    bench.drive(1.0, 0.0, 12.0)
    assert bench.veh.speed > 0.9


def test_downhill_overspeed_is_braked():
    rig = ready_rig().drive(0.8, 0.0, 10.0)
    rig.veh.slope_accel = 0.6                                       # steep enough to run away with the throttle off
    rig.run(20.0)
    assert rig.veh.speed < 0.8 + 0.45, f"ran away to {rig.veh.speed:.2f} m/s"
    assert rig.veh.together == 0


def test_reverse_only_when_allowed():
    rig = ready_rig().drive(-0.4, 0.0, 6.0)
    assert rig.veh.speed == 0.0                                     # navigation default: never reverse
    rig = ready_rig(cfg=BridgeConfig(allow_reverse=True)).drive(-0.4, 0.0, 8.0)
    assert rig.veh.direction == "R" and abs(rig.veh.speed - 0.4) < 0.05 and rig.core.speed < -0.3 and rig.veh.distance < -0.5
    rig.drive(0.6, 0.0, 12.0)                                       # forward again: stops first, then changes direction
    assert rig.veh.direction == "F" and abs(rig.veh.speed - 0.6) < 0.05 and rig.veh.together == 0


def test_distance_from_wheel_pulses():
    rig = ready_rig(cfg=BridgeConfig(pulses_per_metre=PULSES_PER_METRE)).drive(1.0, 0.0, 15.0)
    assert rig.veh.distance > 8.0 and abs(rig.core.distance - rig.veh.distance) < 0.1


# ----------------------------------------------------------------- things going wrong
def test_jetson_dies_and_the_boards_stop_the_vehicle():
    rig = ready_rig().drive(1.5, 15.0, 12.0)
    rig.jetson_on = False                                           # crash, or the USB hub lost power
    rig.run(0.35)
    assert rig.states() == (SAFE, SAFE, SAFE) and not rig.veh.driving()
    assert all(rig.board(r).faults == bp.F_TIMEOUT for r in bp.ROLES)
    angle = rig.veh.steer_angle
    rig.run(6.0)
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99 and abs(rig.veh.steer_angle - angle) < 0.1
    rig.jetson_on = True                                            # the Jetson comes back: arms again, at standstill
    rig.drive(0.0, 0.0, 3.0)
    assert rig.core.state == "READY" and rig.core.rearms == 1


def test_a_silent_board_stops_the_vehicle():
    for role in bp.ROLES:
        rig = ready_rig().drive(1.2, 5.0, 10.0)
        rig.board(role).silent = True                               # its USB cable fell out
        rig.run(0.45)
        assert rig.core.state == "STOPPING" and role.lower() in rig.core.reason, (role, rig.core.state, rig.core.reason)
        rig.run(8.0)
        assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99, role
        assert rig.core.state == "WAITING"
        rig.board(role).silent = False                              # plugged in again
        rig.drive(0.0, 0.0, 3.0)
        assert rig.core.state == "READY" and rig.core.rearms == 1, (role, rig.core.state, rig.core.reason)


def test_stuck_steering_stops_and_waits_for_a_person():
    rig = ready_rig().drive(1.0, 0.0, 8.0)
    rig.board("STEERING").stuck = True
    x0 = rig.veh.distance
    rig.drive(1.0, 20.0, 2.5)                                       # asks for 20 degrees, nothing moves
    assert rig.board("STEERING").state == FAULT and rig.board("STEERING").faults & bp.F_NOT_FOLLOWING
    assert rig.core.state == "STOPPING"
    rig.drive(1.0, 20.0, 30.0)                                      # the command keeps coming
    assert rig.core.state == "LOCKED" and "not following" in rig.core.reason and rig.core.rearms == 0
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99
    assert rig.veh.distance - x0 < 3.5, "it must not start again by itself with a steering fault"
    rig.board("STEERING").stuck = False                             # repaired, and a person says so
    rig.core.rearm()
    rig.drive(1.0, 20.0, 10.0)
    assert rig.core.state == "DRIVING" and abs(rig.veh.steer_angle - 20.0) < 0.5


def test_a_board_that_keeps_restarting_locks_after_three_re_arms():
    rig = ready_rig()
    for expected in (1, 2, 3):
        rig.drive(1.0, 0.0, 10.0)
        assert rig.core.state == "DRIVING" and rig.core.rearms == expected - 1
        rig.board("BRAKE").power_up()                               # loose power connector
        rig.drive(1.0, 0.0, 6.0)
        assert rig.core.rearms == expected and rig.core.state in ("READY", "DRIVING"), (rig.core.state, rig.core.reason)
    rig.drive(1.0, 0.0, 10.0)
    rig.board("BRAKE").power_up()
    rig.drive(1.0, 0.0, 10.0)
    assert rig.core.state == "LOCKED" and "re-armed 3 times" in rig.core.reason
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99


def test_a_board_that_restarts_does_not_jump_back():
    rig = ready_rig().drive(1.0, 0.0, 8.0)
    rig.board("THROTTLE").power_up()                                # brown-out reset while driving
    rig.run(0.15)
    assert rig.board("THROTTLE").state == SAFE and not rig.veh.driving()
    assert rig.core.state == "STOPPING"
    rig.run(8.0)
    assert rig.core.state == "DRIVING" and rig.core.rearms == 1 and rig.core.links[2].restarts == 1
    assert rig.veh.together == 0


def test_manual_switch_hands_over_to_the_rider():
    rig = ready_rig().drive(1.0, 0.0, 8.0)
    rig.veh.switch = "M"
    rig.run(6.0)
    assert rig.core.state == "MANUAL" and rig.states() == (SAFE, SAFE, SAFE)
    assert rig.veh.brake_level < 1.0, "the brake must be released for the rider"
    assert [x for x in rig.sent[-3:] if not x[2].split("*")[0].endswith(",0")] == []      # only enable 0 is sent
    assert abs(rig.core.speed - rig.veh.speed) < 0.02                                    # still measuring
    rig.veh.switch = "A"
    rig.drive(1.0, 0.0, 12.0)
    assert rig.core.state == "DRIVING" and rig.veh.speed > 0.9 and rig.core.rearms == 0


def test_emergency_stop_chain():
    rig = ready_rig().drive(1.0, 0.0, 8.0)
    rig.veh.estop_open = True
    rig.run(6.0)
    assert rig.veh.speed == 0.0 and rig.veh.brake_level > 99 and "emergency stop" in rig.core.last_problem
    assert rig.core.state in ("STOPPING", "ARMING", "LOCKED")
    rig.veh.estop_open = False
    rig.core.rearm()
    rig.drive(1.0, 0.0, 12.0)
    assert rig.core.state == "DRIVING"


def test_noisy_wires_do_not_matter():
    rig = Rig(noise=0.05)                                           # one line in twenty is damaged, both ways
    rig.drive(0.0, 0.0, 3.0).drive(1.0, 8.0, 20.0)
    assert rig.core.state == "DRIVING" and abs(rig.veh.speed - 1.0) < 0.05 and abs(rig.veh.steer_angle - 8.0) < 0.5
    assert sum(l.bad_lines for l in rig.core.links) > 5 and rig.veh.together == 0
    assert rig.veh.steer_angle < 34.0 and rig.veh.speed < 1.1       # a damaged line never became a wrong command


# ----------------------------------------------------------------- the ROS node, with ROS and pyserial replaced
def test_ros_node_moves_values_between_topics_and_boards():
    """Runs the real navigation/vehicle_bridge.py. rclpy and pyserial are replaced by small stand-ins,
    the serial ports are the fake boards. Checks the topics it publishes."""
    import types
    ns = types.SimpleNamespace
    published, veh, clock = {}, FakeVehicle(), [0.0]

    class Msg:
        def __init__(self, **kw): self.__dict__.update(kw)
        def __getattr__(self, name):
            self.__dict__[name] = Msg()
            return self.__dict__[name]

    class _Node:
        def __init__(self, *a, **k): pass
        def declare_parameter(self, n, v): return ns(value=["fake0", "fake1", "fake2"] if n == "ports" else v)
        def create_subscription(self, *a, **k): pass
        def create_publisher(self, typ, topic, qos): return ns(publish=lambda m: published.__setitem__(topic, m))
        def create_timer(self, *a, **k): pass
        def get_logger(self): return ns(info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None)
        def get_clock(self): return ns(now=lambda: ns(to_msg=lambda: 0))

    class _Serial:                                              # pyserial stand-in: port "fakeN" is fake board N
        def __init__(self, name, baud, timeout=None, write_timeout=None):
            assert baud == 115200 and timeout == 0
            self.board = veh.ports[int(name[-1])]
        def read(self, n): return self.board.take()
        def write(self, data): self.board.feed(data)
        def close(self): pass

    msgs = ns(Twist=Msg, Odometry=Msg, Bool=Msg, Float32=Msg, String=Msg)
    saved = {k: sys.modules.get(k) for k in ("rclpy", "rclpy.node", "geometry_msgs", "geometry_msgs.msg", "nav_msgs",
                                              "nav_msgs.msg", "std_msgs", "std_msgs.msg", "serial", "vehicle_bridge")}
    sys.modules.update({"rclpy": ns(), "rclpy.node": ns(Node=_Node), "geometry_msgs": ns(), "geometry_msgs.msg": msgs,
                        "nav_msgs": ns(), "nav_msgs.msg": msgs, "std_msgs": ns(), "std_msgs.msg": msgs,
                        "serial": ns(Serial=_Serial)})
    sys.modules.pop("vehicle_bridge", None)
    try:
        import vehicle_bridge
        node = vehicle_bridge.VehicleBridge()
        node.clock = lambda: clock[0]

        def run(seconds, speed=None, steer=0.0, safety="OK"):
            for k in range(int(round(seconds / DT))):
                if k % 10 == 0:
                    if speed is not None:
                        node.on_steer(Msg(data=steer))
                        node.on_cmd(Msg(linear=Msg(x=speed)))
                        node.on_safety(Msg(data=safety))
                    node.tick()
                veh.step(DT)
                node.poll()
                clock[0] += DT

        run(8.0)
        assert published["/vehicle/state"].data == "READY: no driving command", published["/vehicle/state"].data
        assert published["/vehicle/brake_level"].data > 99.0
        run(15.0, speed=1.0, steer=math.radians(10.0))
        assert published["/vehicle/state"].data == "DRIVING: following the command"
        assert abs(published["/vehicle/speed"].data - 1.0) < 0.05 and abs(veh.speed - 1.0) < 0.05
        assert abs(math.degrees(published["/vehicle/steering_angle"].data) - 10.0) < 0.5
        od = published["/vehicle/odom"]
        assert abs(od.twist.twist.linear.x - 1.0) < 0.05 and od.twist.twist.angular.z > 0.05       # turning left
        assert od.pose.pose.position.x > 3.0 and od.pose.pose.position.y > 0.5 and od.header.frame_id == "odom"
        import json
        rep = json.loads(published["/vehicle/report"].data)
        assert rep["boards"]["steering"]["state"] == "ACTIVE" and rep["boards"]["brake"]["delay_ms"] < 20
        run(6.0, speed=1.0, safety="STOP_OBSTACLE")
        assert veh.speed == 0.0 and published["/vehicle/state"].data == "READY: safety gate: STOP_OBSTACLE"
        veh.boards["STEERING"].sensor_dead = True                 # a fault a person has to look at
        run(8.0, speed=1.0)
        assert published["/vehicle/state"].data.startswith("LOCKED: a person must look: steering board: sensor fault")
        veh.boards["STEERING"].sensor_dead = False
        node.on_rearm(Msg(data=True))
        run(12.0, speed=1.0)
        assert published["/vehicle/state"].data == "DRIVING: following the command" and veh.together == 0
        node.stop_now()                                           # Ctrl+C: every board is told to go safe at once
        assert all(b.state == SAFE for b in veh.boards.values())
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


TESTS = [test_protocol_matches_the_interface_page, test_fake_boards_follow_the_interface_page,
         test_finds_the_boards_and_arms_them, test_drives_steers_and_stops, test_throttle_waits_for_the_brake_to_release,
         test_steering_command_is_limited, test_no_command_stops_the_vehicle, test_safety_gate_stop_means_full_brake,
         test_risk_slows_but_is_not_a_stop, test_a_gate_that_goes_silent_stops_the_vehicle,
         test_downhill_overspeed_is_braked, test_reverse_only_when_allowed, test_distance_from_wheel_pulses,
         test_jetson_dies_and_the_boards_stop_the_vehicle, test_a_silent_board_stops_the_vehicle,
         test_stuck_steering_stops_and_waits_for_a_person, test_a_board_that_keeps_restarting_locks_after_three_re_arms,
         test_a_board_that_restarts_does_not_jump_back,
         test_manual_switch_hands_over_to_the_rider, test_emergency_stop_chain, test_noisy_wires_do_not_matter,
         test_ros_node_moves_values_between_topics_and_boards]

if __name__ == "__main__":
    failed = []
    for fn in TESTS:
        try:
            fn()
            print("  PASS ", fn.__name__[5:].replace("_", " "))
        except AssertionError as e:
            failed.append(fn.__name__)
            print("  FAIL ", fn.__name__[5:].replace("_", " "), "->", e)
    print("ALL PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)
