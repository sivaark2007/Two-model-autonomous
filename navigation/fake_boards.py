#!/usr/bin/env python3
"""fake_boards.py - three pretend STM32 boards (steering, throttle, brake) and a pretend vehicle.

They follow docs/interface.md, so the vehicle bridge can be developed and tested before the real boards
exist. The same file is also a reference for the firmware: FakeBoard.handle() and FakeBoard.step() are the
rules of the interface page in about 150 lines.

  In the tests (any computer, no serial port):   FakeVehicle() and its .ports, see tests/test_bridge.py
  On Linux, as three serial ports for the real bridge node:
      python3 fake_boards.py          -> prints three /dev/pts/N names, then
      python3 vehicle_bridge.py --ros-args -p ports:="[/dev/pts/3, /dev/pts/4, /dev/pts/5]"

The physics is rough on purpose (steering 60 deg/s, speed +0.5 m/s per second, brake 4 s from 0 to 100%):
good enough to test the logic, not to tune anything.
"""
import sys

import board_protocol as bp
from board_protocol import ACTIVE, FAULT, SAFE

PULSES_PER_METRE = 40.0
THROTTLE_IDLE_V, THROTTLE_MIN_V, THROTTLE_MAX_V = 0.90, 1.20, 4.30


class FakeBoard:
    """One board. feed() takes bytes from the Jetson, take() gives back the bytes the board sends."""

    def __init__(self, role, vehicle, firmware="fake-1.0"):
        self.role, self.v, self.firmware = role, vehicle, firmware
        self.rx, self.out = bp.LineBuffer(), b""
        self.silent = False             # test switch: USB cable pulled (the board itself keeps running)
        self.dead = False               # test switch: board without power (nothing moves, nothing is sent)
        self.stuck = False              # test switch: the actuator does not move
        self.sensor_dead = False        # test switch: AS5600 / wheel sensor gives nothing
        self.t = 0.0
        self.power_up()

    # ------------------------------------------------------------------ interface page, section 5 and 6
    def power_up(self):
        """Power-up or reset: SAFE, not armed, say who we are once."""
        self.state, self.faults, self.seen_disable = SAFE, 0, False
        self.t_cmd = -1e9               # time of the last accepted command
        self.t_bad = None               # since when the actuator has not been following
        self.hold_until = -1e9          # steering: hold the angle until this time after a timeout
        self.target = self.safe_target()
        self.dir_cmd, self.t_idle = "N", self.t
        self.send(bp.line("ID", self.role, self.firmware, bp.PROTOCOL))

    def mode(self):
        """Throttle board reads all three switch positions, the others only 'Auto or not'."""
        sw = self.v.switch
        return sw if self.role == "THROTTLE" else ("A" if sw == "A" else "M")

    def live_faults(self):
        """Faults that are reported only while they are true (bits 1 and 2)."""
        return (bp.F_ESTOP if self.v.estop_open else 0) | (bp.F_SUPPLY if self.v.supply_low else 0)

    def safe_target(self):
        if self.role == "STEERING":
            return self.v.steer_angle                       # stay where we are
        if self.role == "THROTTLE":
            return 0.0                                      # throttle at idle
        return 100.0 if self.v.switch == "A" else 0.0       # brake: full in Auto, released for a rider

    def go_safe(self, new_state, fault=0):
        self.state, self.faults = new_state, self.faults | fault
        self.target = self.safe_target()
        self.t_bad = None

    def send(self, text):
        if not self.silent and not self.dead:
            self.out += (text + "\n").encode("ascii")

    def feed(self, data):
        if self.silent or self.dead:
            return
        for text in self.rx.feed(data):
            self.handle(text)

    def take(self):
        data, self.out = self.out, b""
        return data

    def handle(self, text):
        msg = bp.parse(text)
        if msg is None:                                     # bad checksum, unknown name, wrong field count
            return
        name, f = msg
        if name == "ID?":
            self.send(bp.line("ID", self.role, self.firmware, bp.PROTOCOL))
            return                                          # does not restart the timeout
        mine = {"STEERING": ("STR",), "THROTTLE": ("THR", "THP"), "BRAKE": ("BRK",)}[self.role]
        if name not in mine:
            return
        try:
            seq, value, enable = int(f[0]), float(f[1]), int(f[-1])
        except ValueError:
            return
        direction = f[2] if self.role == "THROTTLE" else None
        if not 0 <= seq <= 65535 or enable not in (0, 1) or (direction is not None and direction not in ("F", "N", "R")):
            return
        self.t_cmd = self.t
        warning = 0

        # ---- state: section 6 ----
        if self.mode() != "A":
            if self.state == ACTIVE:
                self.go_safe(SAFE)
            self.seen_disable = False
        elif enable == 0:
            self.seen_disable = True
            if self.state == ACTIVE:
                self.go_safe(SAFE)
            self.hold_until = -1e9                          # en = 0: steering driver off at once
        elif self.state != ACTIVE and self.seen_disable and not self.live_faults() and not self.broken():
            self.state, self.faults, self.seen_disable, self.t_bad = ACTIVE, 0, False, None    # armed

        # ---- the command itself ----
        if self.state == ACTIVE:
            if self.role == "STEERING":
                lim = bp.STEER_LIMIT
            elif self.role == "BRAKE":
                lim = 100.0
            elif name == "THP":
                lim, value = 100.0, max(0.0, value)
            else:
                lim = bp.SPEED_LIMIT_REV if direction == "R" else bp.SPEED_LIMIT_FWD
            lo = -lim if self.role == "STEERING" else 0.0
            if not lo <= value <= lim:
                value, warning = min(max(value, lo), lim), bp.F_RANGE_WARNING
            if name == "THP":
                value = value / 100.0 * bp.SPEED_LIMIT_FWD  # bench: percent of the throttle window
            self.target = value
            if direction is not None:
                self.dir_cmd = direction
        self.reply(seq, warning)

    def broken(self):
        """A fault cause that is still there (arming must fail)."""
        return self.sensor_dead

    def reply(self, seq, warning=0):
        st, md, fl = self.state, self.mode(), self.faults | self.live_faults() | warning
        if self.role == "STEERING":
            err = self.target - self.v.steer_angle
            effort = 0 if not self.driver_on() else int(max(-100, min(100, err * 20)))
            limits = (1 if self.v.steer_angle >= 52.0 else 0) | (2 if self.v.steer_angle <= -52.0 else 0)
            self.send(bp.line("STS", seq, st, md, f"{self.v.steer_angle:.1f}", effort, limits, fl))
        elif self.role == "THROTTLE":
            speed = 0.0 if self.sensor_dead else self.v.speed
            self.send(bp.line("THS", seq, st, md, f"{speed:.2f}", f"{self.v.throttle_volts():.2f}", self.v.direction,
                              int(self.v.ticks) % 2 ** 32, fl))
        else:
            limits = (1 if self.v.brake_level <= 1.0 else 0) | (2 if self.v.brake_level >= 99.0 else 0)
            self.send(bp.line("BRS", seq, st, md, int(round(self.v.brake_level)), limits, fl))

    def driver_on(self):
        return not self.dead and (self.state == ACTIVE or self.t < self.hold_until)

    def step(self, dt):
        self.t += dt
        if self.dead:
            return
        if self.mode() != "A" and self.state == ACTIVE:
            self.go_safe(SAFE)
        if self.state == ACTIVE and self.live_faults():
            self.go_safe(SAFE)
        if self.state == ACTIVE and self.t - self.t_cmd > bp.TIMEOUT:      # the Jetson is gone
            self.go_safe(SAFE, bp.F_TIMEOUT)
            if self.role == "STEERING":
                self.hold_until = self.t + 5.0
        if self.state != ACTIVE:
            self.target = self.safe_target()
        if self.state == ACTIVE and self.sensor_dead and self.role != "THROTTLE":
            self.go_safe(FAULT, bp.F_SENSOR)
        # "actuator not following" (section 8)
        if self.state == ACTIVE:
            if self.role == "STEERING":
                bad, limit = abs(self.target - self.v.steer_angle) > 5.0, 2.0
            elif self.role == "BRAKE":
                bad, limit = abs(self.target - self.v.brake_level) > 15.0, 8.0
            else:
                bad, limit = self.v.throttle_volts() > 0.5 * (THROTTLE_MIN_V + THROTTLE_MAX_V) and self.sensor_dead, 3.0
            self.t_bad = (self.t_bad if self.t_bad is not None else self.t) if bad else None
            if bad and self.t - self.t_bad > limit:
                self.go_safe(FAULT, bp.F_NOT_FOLLOWING)


class FakeVehicle:
    """The three boards and the vehicle they move. step(dt) advances everything."""

    def __init__(self):
        self.switch = "A"               # Manual / Off / Auto switch: "A", "M" or "O"
        self.estop_open = False
        self.supply_low = False
        self.slope_accel = 0.0          # m/s^2 pushing the vehicle forward (downhill), for the overspeed test
        self.steer_angle = 0.0          # degrees, + = left
        self.speed = 0.0                # m/s, always >= 0
        self.direction = "N"            # where the relays are: F / N / R
        self.brake_level = 0.0          # percent
        self.ticks = 0.0
        self.distance = 0.0             # m, signed
        self.boards = {r: FakeBoard(r, self) for r in bp.ROLES}
        self.ports = [self.boards[r] for r in ("BRAKE", "STEERING", "THROTTLE")]    # not in the "natural" order
        self.together = 0               # how often throttle and brake were on at the same time (must stay 0)

    def driving(self):
        """Throttle above idle: the board is active, the relays are in the wanted direction, target above 0."""
        t = self.boards["THROTTLE"]
        return (not t.dead and t.state == ACTIVE and self.direction in ("F", "R") and t.dir_cmd == self.direction
                and t.target > 0.0)

    def throttle_volts(self):
        if not self.driving():
            return THROTTLE_IDLE_V
        t = self.boards["THROTTLE"]
        want = min(1.0, max(0.0, t.target / bp.SPEED_LIMIT_FWD + 0.5 * (t.target - self.speed)))
        return THROTTLE_MIN_V + (THROTTLE_MAX_V - THROTTLE_MIN_V) * want

    def step(self, dt):
        for b in self.boards.values():
            b.step(dt)
        s, t, b = (self.boards[r] for r in bp.ROLES)
        # steering: 60 deg/s towards the target while the driver is on
        if s.driver_on() and not s.stuck:
            d = s.target - self.steer_angle
            self.steer_angle += max(-60.0 * dt, min(60.0 * dt, d))
        # brake: 25 %/s towards the target (the actuator is self-locking: it moves only when driven)
        if not b.stuck and not b.dead:
            d = b.target - self.brake_level
            self.brake_level += max(-25.0 * dt, min(25.0 * dt, d))
        # direction relays: change only when standing with the throttle at idle for 0.5 s
        if t.state != ACTIVE:
            t.dir_cmd = "N"
        if self.driving() or self.speed >= 0.05:
            t.t_idle = t.t
        if t.dir_cmd != self.direction and t.t - t.t_idle >= 0.5 and not t.dead:
            self.direction = t.dir_cmd
        # speed
        brake_decel = 3.0 * self.brake_level / 100.0
        driving = self.driving()
        if driving and self.brake_level > 10.0:
            self.together += 1
        accel = self.slope_accel - brake_decel
        if driving and self.speed < t.target:
            accel += 0.5
        else:
            accel -= 0.3                                    # rolling resistance: coasts down slowly
        new = max(0.0, self.speed + accel * dt)
        if driving and self.speed <= t.target < new and self.slope_accel <= 0.3:
            new = t.target                                  # the speed loop holds the target
        self.speed = new
        sign = -1.0 if self.direction == "R" else 1.0
        self.distance += sign * self.speed * dt
        self.ticks += self.speed * dt * PULSES_PER_METRE


def main():
    """Linux only: offer the three boards as serial ports (pseudo-terminals) for the real bridge node."""
    try:
        import os
        import pty
        import select
        import time
        import tty
    except ImportError:
        sys.exit("fake_boards.py as a program needs Linux (pseudo-terminals). The tests run everywhere: tests/test_bridge.py")
    veh = FakeVehicle()
    pairs, names, keep = [], [], []
    for board in veh.ports:
        master, slave = pty.openpty()
        tty.setraw(master)
        tty.setraw(slave)
        pairs.append((master, board))
        keep.append(slave)                                  # keep the port open while nobody is connected
        names.append(os.ttyname(slave))
        print(f"{board.role:9s} -> {names[-1]}")
    print('start the bridge with:  python3 vehicle_bridge.py --ros-args -p ports:="[' + ", ".join(names) + ']"')
    last, shown = time.monotonic(), 0.0
    while True:
        ready, _, _ = select.select([m for m, _ in pairs], [], [], 0.005)
        for master, board in pairs:
            if master in ready:
                board.feed(os.read(master, 4096))
        now = time.monotonic()
        veh.step(now - last)
        last = now
        for master, board in pairs:
            data = board.take()
            if data:
                os.write(master, data)
        if now - shown > 1.0:
            shown = now
            b = veh.boards
            print(f"\rsteer {veh.steer_angle:+6.1f} deg ({bp.STATE_NAMES[b['STEERING'].state]:6s}) | speed {veh.speed:4.2f} m/s "
                  f"{veh.direction} ({bp.STATE_NAMES[b['THROTTLE'].state]:6s}) | brake {veh.brake_level:3.0f}% "
                  f"({bp.STATE_NAMES[b['BRAKE'].state]:6s})   ", end="", flush=True)


if __name__ == "__main__":
    main()
