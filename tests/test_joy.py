#!/usr/bin/env python3
"""test_joy.py - tests for the joystick drive that need NO joystick, NO boards and NO ROS.

Part 1 tests the joystick logic alone (navigation/joy_core.py).
Part 2 runs the REAL node files joy_drive.py, safety_gate.py and vehicle_bridge.py together. ROS is replaced by
a small stand-in that passes messages between them by topic name, the serial ports are the pretend boards of
fake_boards.py, and time is simulated. So it also checks that the nodes use the same topic names.

  python3 tests/test_joy.py          # run everything, prints a list
  pytest tests/test_joy.py           # works too
"""
import math
import os
import sys
import types

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from fake_boards import FakeVehicle  # noqa: E402
from joy_core import JoyConfig, JoyCore  # noqa: E402

DT = 0.005
X, O, SQUARE, TRIANGLE = 0, 1, 2, 3          # button numbers
FULL = 33.0                                  # degrees of steering at full stick


def pad(*pressed, up=0.0, left=0.0, n_axes=6, n_buttons=13):
    """A joystick message: (axes, buttons). up and left are the left stick, -1..1."""
    axes, buttons = [0.0] * n_axes, [0] * n_buttons
    axes[0], axes[1] = left, up
    for b in pressed:
        buttons[b] = 1
    return axes, buttons


# ----------------------------------------------------------------- part 1: the logic alone
class Hand:
    """Feeds JoyCore like a joystick node does: one message every 50 ms."""

    def __init__(self, **cfg):
        self.core, self.t = JoyCore(JoyConfig(**cfg)), 0.0
        self.out = (0.0, 0.0, False)

    def hold(self, sample, seconds=0.2):
        for _ in range(int(round(seconds / 0.05))):
            if sample is not None:
                self.core.update(sample[0], sample[1], self.t)
            self.out = self.core.output(self.t)
            self.t += 0.05
        return self.out

    @property
    def speed(self):
        return self.out[0]

    @property
    def steer_deg(self):
        return math.degrees(self.out[1])


def test_nothing_moves_without_the_hold_button():
    h = Hand()
    assert h.hold(None) == (0.0, 0.0, False) and h.core.state == "NO_JOYSTICK"
    h.hold(pad(up=1.0, left=1.0), 1.0)                              # stick pushed, X not held
    assert h.out == (0.0, 0.0, False) and h.core.state == "READY"
    for other in range(1, 13):                                      # no other button lets it drive
        h.hold(pad(), 0.1)
        h.hold(pad(TRIANGLE), 0.1)                                  # clears a stop from button 1
        h.hold(pad(other, up=1.0), 0.2)
        assert h.speed == 0.0, other


def test_hold_x_and_push_the_stick():
    h = Hand()
    h.hold(pad())
    h.hold(pad(X))
    assert h.core.state == "DRIVING" and h.speed == 0.0
    h.hold(pad(X, up=1.0))
    assert abs(h.speed - 1.0) < 1e-9 and h.steer_deg == 0.0
    h.hold(pad(X, up=0.56))                                         # half way between dead zone and full
    assert abs(h.speed - 0.5) < 1e-9
    h.hold(pad(X, up=0.1, left=0.1))                                # inside the dead zone
    assert h.speed == 0.0 and h.steer_deg == 0.0
    h.hold(pad(X, up=0.5, left=1.0))
    assert abs(h.steer_deg - FULL) < 1e-6, "stick left = positive angle = left"
    h.hold(pad(X, up=0.5, left=-1.0))
    assert abs(h.steer_deg + FULL) < 1e-6
    h.hold(pad(X, up=7.0, left=-9.0))                               # nonsense values are limited
    assert abs(h.speed - 1.0) < 1e-9 and abs(h.steer_deg + FULL) < 1e-6
    h.hold(pad(up=1.0, left=-1.0), 0.05)                            # let go of X: speed 0 in the same message
    assert h.speed == 0.0 and abs(h.steer_deg + FULL) < 1e-6, "the steering stays where it was"


def test_a_button_held_at_the_start_does_not_drive():
    h = Hand()
    h.hold(pad(X, up=1.0), 2.0)                                     # X stuck, or the wrong button number
    assert h.speed == 0.0 and h.core.state == "LET_GO"
    h.hold(pad(up=1.0))
    h.hold(pad(X, up=1.0), 1.0)                                     # pressed with the stick already pushed
    assert h.speed == 0.0 and h.core.state == "CENTRE"
    h.hold(pad(X))
    h.hold(pad(X, up=1.0))
    assert h.speed == 1.0 and h.core.state == "DRIVING"


def test_a_stick_that_does_not_read_middle_cannot_drive():
    """Seen on a real DualSense: left/right axis reads +1.0 with the stick let go."""
    h = Hand()
    h.hold(pad(left=1.0))
    h.hold(pad(X, left=1.0), 2.0)
    assert h.out == (0.0, 0.0, False) and h.core.state == "CENTRE" and "steering" in h.core.reason
    h.hold(pad(X, up=1.0, left=1.0), 2.0)                           # pushing forward does not help
    assert h.out == (0.0, 0.0, False), "no speed and no steering command with a stick that is off centre"
    h = Hand(axis_steer=2)                                          # steering moved to a healthy axis
    worn = lambda *b, up=0.0, steer=0.0: ([1.0, up, steer, 0.0, 1.0, 1.0], pad(*b)[1])      # noqa: E731
    h.hold(worn())
    h.hold(worn(X))
    h.hold(worn(X, up=1.0, steer=-1.0))
    assert h.speed == 1.0 and abs(h.steer_deg + FULL) < 1e-6


def test_losing_the_joystick_stops():
    h = Hand()
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=1.0))
    assert h.speed == 1.0
    h.hold(None, 0.45)
    assert h.speed == 1.0, "0.45 s without a message is still accepted"
    h.hold(None, 0.15)
    assert h.speed == 0.0 and h.core.state == "NO_JOYSTICK"
    h.hold(pad(X, up=1.0), 1.0)                                     # it comes back with everything still held
    assert h.speed == 0.0 and h.core.state == "LET_GO"
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=1.0))
    assert h.speed == 1.0


def test_o_stops_and_stays_stopped():
    h = Hand()
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=1.0))
    h.hold(pad(X, O, up=1.0), 0.05)
    assert h.out[0] == 0.0 and h.out[2] is True and h.core.state == "STOPPED"
    h.hold(pad(X, up=1.0), 1.0)                                     # O released: still stopped
    assert h.speed == 0.0 and h.out[2] is True
    h.hold(pad(X, SQUARE), 0.5)                                     # clearing with X held does nothing
    assert h.out[2] is True
    h.hold(pad(SQUARE), 0.05)
    assert h.out[2] is False and h.core.state == "READY"
    h.hold(pad(X))
    h.hold(pad(X, up=1.0))
    assert h.speed == 1.0
    h.hold(pad(O))
    h.hold(pad(TRIANGLE))                                           # the other clear button works too
    assert h.out[2] is False


def test_reverse_only_when_allowed():
    h = Hand()
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=-1.0))
    assert h.speed == 0.0 and h.core.state == "DRIVING"
    h = Hand(allow_reverse=True)
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=-1.0))
    assert abs(h.speed + 0.5) < 1e-9, "reverse is limited to 0.5 m/s"


def test_broken_messages_do_not_drive():
    h = Hand()
    h.hold(pad())
    for bad in (([], []), ([0.0], [1]), ([float("nan"), float("nan")], [1, 0]), (["x", None], ["y"]),
                ([0.0, float("inf")], [1])):
        h.hold(pad())
        h.hold(bad, 0.3)
        assert h.speed == 0.0 and math.isfinite(h.out[1]), bad
    h = Hand(enable_button=40)                                      # a button the joystick does not have
    h.hold(pad())
    h.hold(pad(X, up=1.0), 1.0)
    assert h.speed == 0.0


def test_stick_direction_can_be_turned_round():
    h = Hand(speed_sign=-1.0, steer_sign=-1.0)                      # a driver that reports up and left as negative
    h.hold(pad())
    h.hold(pad(X))
    h.hold(pad(X, up=-1.0, left=-1.0))
    assert h.speed == 1.0 and abs(h.steer_deg - FULL) < 1e-6
    assert "forward 1.00" in h.core.describe() and "left 1.00" in h.core.describe() and "[0]" in h.core.describe()


# ----------------------------------------------------------------- part 2: the real node files together
class Vector3:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class Twist:
    def __init__(self):
        self.linear, self.angular = Vector3(), Vector3()


def _data_msg(default):
    class M:
        def __init__(self, data=default):
            self.data = data
    return M


class Joy:
    def __init__(self, axes=(), buttons=()):
        self.axes, self.buttons = list(axes), list(buttons)


class AnyMsg:
    """A message whose fields appear when they are used (for Odometry)."""

    def __getattr__(self, name):
        self.__dict__[name] = AnyMsg()
        return self.__dict__[name]


class World:
    """Stand-in for ROS, the serial ports and the clock. Starts the real node files and lets time pass."""

    NODE_FILES = ("joy_drive", "safety_gate", "vehicle_bridge")

    def __init__(self, direct=False, reverse=False, max_speed=1.0):
        self.t, self.n = 0.0, 0
        self.veh = FakeVehicle()
        self.subs, self.last, self.timers, self.log = {}, {}, [], []
        self.params = {
            "joy_drive": {"direct": direct, "allow_reverse": reverse, "max_speed": max_speed},
            "safety_gate": {"cmd_topic": "/cmd_vel_joy", "require_perception": False},
            "vehicle_bridge": {"ports": ["fake0", "fake1", "fake2"], "allow_reverse": reverse},
        }
        self.joy_msg = None             # what the joystick node repeats 20 times a second; None = joystick gone
        self.person_at = None           # m: the perception node reports a person at this distance
        world, ns = self, types.SimpleNamespace

        class Node:
            def __init__(self, name):
                self.node_name = name

            def declare_parameter(self, name, default):
                return ns(value=world.params[self.node_name].get(name, default))

            def create_subscription(self, typ, topic, callback, qos):
                world.subs.setdefault(topic, []).append(callback)

            def create_publisher(self, typ, topic, qos):
                return ns(publish=lambda m, topic=topic: world.publish(topic, m))

            def create_timer(self, period, callback):
                world.timers.append([period, callback, 0.0])

            def get_logger(self):
                say = lambda text, **kw: world.log.append(f"{self.node_name}: {text}")      # noqa: E731
                return ns(info=say, warn=say, error=say)

            def get_clock(self):
                return ns(now=lambda: ns(to_msg=lambda: 0, nanoseconds=int(world.t * 1e9)))

            def destroy_node(self):
                pass

        class Serial:                                           # pyserial stand-in: port "fakeN" is fake board N
            def __init__(self, name, baud, timeout=None, write_timeout=None):
                self.board = world.veh.ports[int(name[-1])]

            def read(self, n):
                return self.board.take()

            def write(self, data):
                self.board.feed(data)

            def close(self):
                pass

        std = ns(Bool=_data_msg(False), Float32=_data_msg(0.0), String=_data_msg(""))
        fakes = {
            "rclpy": ns(), "rclpy.node": ns(Node=Node),
            "rclpy.qos": ns(QoSProfile=lambda **kw: kw, ReliabilityPolicy=ns(BEST_EFFORT=1), HistoryPolicy=ns(KEEP_LAST=1)),
            "geometry_msgs": ns(), "geometry_msgs.msg": ns(Twist=Twist), "sensor_msgs": ns(), "sensor_msgs.msg": ns(Joy=Joy),
            "nav_msgs": ns(), "nav_msgs.msg": ns(Odometry=AnyMsg), "std_msgs": ns(), "std_msgs.msg": std,
            "serial": ns(Serial=Serial),
        }
        names = list(fakes) + list(self.NODE_FILES)
        saved = {k: sys.modules.get(k) for k in names}
        sys.modules.update(fakes)
        for k in self.NODE_FILES:
            sys.modules.pop(k, None)
        try:
            import joy_drive
            import vehicle_bridge
            self.joy = joy_drive.JoyDrive()
            self.joy.clock = lambda: world.t
            self.gate = None
            if not direct:
                import safety_gate
                safety_gate.time = ns(monotonic=lambda: world.t)     # the gate reads the clock directly
                self.gate = safety_gate.SafetyGate()
            self.bridge = vehicle_bridge.VehicleBridge()
            self.bridge.clock = lambda: world.t
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.Float32, self.fake_serial = std.Float32, fakes["serial"]

    def publish(self, topic, msg):
        self.last[topic] = msg
        for callback in self.subs.get(topic, []):
            callback(msg)

    def run(self, seconds, sample="same"):
        """Let time pass. sample = (axes, buttons) the joystick sends from now on, None = joystick gone."""
        if sample != "same":
            self.joy_msg = sample
        real_serial = sys.modules.get("serial")                     # the bridge imports pyserial when it opens a port
        sys.modules["serial"] = self.fake_serial
        try:
            for _ in range(int(round(seconds / DT))):
                if self.n % 10 == 0 and self.joy_msg is not None:    # the joystick node: 20 messages a second
                    self.publish("/joy", Joy(*self.joy_msg))
                if self.n % 20 == 0 and self.person_at is not None:  # the perception node: 10 messages a second
                    self.publish("/perception/nearest_vru", self.Float32(self.person_at))
                    self.publish("/perception/nearest_obstacle", self.Float32(99.0))
                for timer in self.timers:
                    if self.t >= timer[2] - 1e-9:
                        timer[2] += timer[0]
                        timer[1]()
                self.veh.step(DT)
                self.t += DT
                self.n += 1
        finally:
            if real_serial is None:
                sys.modules.pop("serial", None)
            else:
                sys.modules["serial"] = real_serial
        return self

    @property
    def state(self):
        return self.last["/vehicle/state"].data

    def text(self, topic):
        return self.last[topic].data


def started(**kw):
    w = World(**kw).run(8.0, pad())
    assert w.state == "READY: standing", w.state
    assert w.text("/joy_drive/state").startswith("READY: hold X to drive")
    return w


def test_joystick_through_the_safety_gate_to_the_vehicle():
    w = started()
    assert w.text("/safety/state") == "OK" and w.veh.brake_level > 55
    w.run(0.5, pad(X)).run(12.0, pad(X, up=1.0, left=0.56))
    assert w.state == "DRIVING: following the command", w.state
    assert abs(w.veh.speed - 1.0) < 0.05 and abs(w.last["/vehicle/speed"].data - 1.0) < 0.05
    assert abs(w.veh.steer_angle - FULL / 2) < 0.6, f"half stick left = {FULL / 2} degrees left, got {w.veh.steer_angle}"
    assert w.last["/vehicle/odom"].twist.twist.angular.z > 0.05
    w.run(0.05, pad(up=1.0, left=0.56))                             # thumb off X
    assert w.last["/cmd_vel_joy"].linear.x == 0.0
    x0 = w.veh.distance
    w.run(4.0)
    assert w.veh.speed == 0.0 and w.veh.distance - x0 < 0.8 and w.veh.brake_level > 55
    assert w.veh.together == 0, "throttle and brake must never be on together"


def test_o_button_is_an_emergency_stop_through_the_gate():
    w = started()
    w.run(0.5, pad(X)).run(8.0, pad(X, up=1.0))
    assert abs(w.veh.speed - 1.0) < 0.05
    w.run(0.2, pad(X, O, up=1.0))
    assert w.last["/safety/estop"].data is True and w.text("/safety/state") == "ESTOP"
    w.run(6.0, pad(X, up=1.0))                                      # O released, X and stick still held
    assert w.veh.speed == 0.0 and w.veh.brake_level > 99 and w.state == "READY: safety gate: ESTOP"
    w.run(0.3, pad(SQUARE))
    assert w.last["/safety/estop"].data is False and w.text("/safety/state") == "OK"
    w.run(0.3, pad(X)).run(8.0, pad(X, up=1.0))
    assert abs(w.veh.speed - 1.0) < 0.05


def test_joystick_lost_while_driving():
    w = started()
    w.run(0.5, pad(X)).run(8.0, pad(X, up=1.0))
    x0 = w.veh.distance
    w.run(5.0, None)                                                # battery empty / cable pulled
    assert w.text("/joy_drive/state").startswith("NO_JOYSTICK") and w.veh.speed == 0.0
    assert w.veh.distance - x0 < 1.5, f"rolled {w.veh.distance - x0:.2f} m after the joystick was lost"
    w.run(5.0, pad(X, up=1.0))                                      # back, with everything still held
    assert w.veh.speed == 0.0 and w.text("/joy_drive/state").startswith("LET_GO")


def test_safety_gate_still_stops_for_a_person():
    w = started()
    w.person_at = 20.0
    w.run(0.5, pad(X)).run(8.0, pad(X, up=1.0))
    assert abs(w.veh.speed - 1.0) < 0.05 and w.text("/safety/state") == "OK"
    w.person_at = 9.0                                               # between 6 and 12 m: slower
    w.run(5.0)
    assert w.text("/safety/state") == "SLOW" and 0.25 < w.veh.speed < 0.8
    w.person_at = 4.0                                               # closer than 6 m: stop, whatever the stick says
    w.run(5.0)
    assert w.text("/safety/state") == "STOP_VRU" and w.veh.speed == 0.0 and w.veh.brake_level > 99
    w.person_at = 30.0
    w.run(8.0)
    assert abs(w.veh.speed - 1.0) < 0.05


def test_reverse_through_the_gate_steers_the_right_way():
    w = started(reverse=True)
    w.run(0.5, pad(X)).run(10.0, pad(X, up=-1.0, left=1.0))
    assert w.veh.direction == "R" and abs(w.veh.speed - 0.5) < 0.05
    assert abs(w.veh.steer_angle - FULL) < 0.6, f"stick left must still turn the wheel left in reverse: {w.veh.steer_angle}"
    w = started()                                                   # not allowed: stick down does nothing
    w.run(0.5, pad(X)).run(6.0, pad(X, up=-1.0))
    assert w.veh.speed == 0.0 and w.veh.distance == 0.0


def test_direct_mode_for_the_bench():
    w = started(direct=True)
    assert w.gate is None and "/cmd_vel_joy" not in w.last
    w.run(0.5, pad(X)).run(3.0, pad(X, left=-1.0))                  # steering alone, vehicle standing
    assert abs(w.veh.steer_angle + FULL) < 0.6 and w.veh.speed == 0.0 and w.veh.distance == 0.0
    w.run(10.0, pad(X, up=0.56))
    assert abs(w.veh.speed - 0.5) < 0.05 and abs(w.veh.steer_angle) < 0.6
    w.run(0.2, pad(X, O, up=0.56))
    assert w.text("/safety/state") == "ESTOP"
    w.run(5.0, pad(X, up=0.56))
    assert w.veh.speed == 0.0 and w.veh.brake_level > 99 and w.state == "READY: safety gate: ESTOP"
    w.joy.stop_now()
    assert w.last["/cmd_vel_safe"].linear.x == 0.0


def test_laptop_demo_wiring():
    """navigation/joy_demo.py with a scripted joystick in place of pygame."""
    import joy_demo
    demo = joy_demo.Demo(max_speed=1.0)
    script = [(8.0, pad()), (0.5, pad(X)), (10.0, pad(X, up=1.0, left=-1.0)), (5.0, pad(up=1.0))]
    seen = []
    for seconds, sample in script:
        for _ in range(int(round(seconds / joy_demo.STEP))):
            demo.step(lambda: sample)
        seen.append((demo.joy.state, demo.core.state, round(demo.veh.speed, 2), round(demo.veh.steer_angle)))
    assert seen[0][:2] == ("READY", "READY") and seen[2] == ("DRIVING", "DRIVING", 1.0, -33), seen
    assert seen[3][2] == 0.0 and "READY" in demo.line()
    for _ in range(400):                                            # controller unplugged: read() gives None
        demo.step(lambda: None)
    assert demo.joy.state == "NO_JOYSTICK"


TESTS = [test_nothing_moves_without_the_hold_button, test_hold_x_and_push_the_stick,
         test_a_button_held_at_the_start_does_not_drive, test_a_stick_that_does_not_read_middle_cannot_drive,
         test_losing_the_joystick_stops, test_o_stops_and_stays_stopped,
         test_reverse_only_when_allowed, test_broken_messages_do_not_drive, test_stick_direction_can_be_turned_round,
         test_joystick_through_the_safety_gate_to_the_vehicle, test_o_button_is_an_emergency_stop_through_the_gate,
         test_joystick_lost_while_driving, test_safety_gate_still_stops_for_a_person,
         test_reverse_through_the_gate_steers_the_right_way, test_direct_mode_for_the_bench, test_laptop_demo_wiring]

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
