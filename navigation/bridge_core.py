"""bridge_core.py - the thinking part of the vehicle bridge (no ROS, no serial port: see vehicle_bridge.py).

It turns "drive at 0.8 m/s, steer 5 degrees left" into the three board messages of docs/interface.md and
watches that the boards really do it.

    core = BridgeCore(n_ports=3)
    core.set_command(speed, steer_rad, now)          # from /cmd_vel_safe and /vehicle/steering_angle_cmd
    core.set_safety_state("OK", now)                 # from /safety/state
    core.receive(port, data, now)                    # bytes that arrived on a serial port
    for port, data in core.tick(now):                # every 50 ms: bytes to write to each port
        ...

States (core.state, with core.reason in words):
  WAITING    not all three boards have answered yet, or one has gone silent
  MANUAL     the Manual / Off / Auto switch is not on Auto: a person drives, the bridge only watches
  ARMING     switching the boards on (enable 0, then 1), only while the vehicle stands
  READY      armed and standing, brake on
  DRIVING    following the speed and steering commands
  STOPPING   something went wrong while driving: throttle off, full brake, steering held
  LOCKED     a person must look at the vehicle (then: switch to Manual and back, or rearm()). Reached after a
             fault that does not go away by itself (sensor, actuator not following, limit switch, motor driver,
             relays, emergency stop), or when the boards had to be re-armed max_rearm times in a row

Rules it keeps:
  - throttle and brake are never applied together: the throttle only starts when the brake is measured released;
  - no command for 0.5 s, or a stop from the safety gate -> speed 0 and full brake;
  - a board that is silent for 0.3 s, not ACTIVE or reporting a fault -> stop with the boards that still answer;
  - boards are re-armed only at standstill, only after a timeout / restart / lost cable, and at most
    max_rearm times in a row. Everything else waits for a person.
"""
import math
from dataclasses import dataclass

import board_protocol as bp
from board_protocol import ACTIVE


@dataclass
class BridgeConfig:
    max_steer_deg: float = 33.0     # what the navigation is allowed to ask for (the board itself allows 50)
    max_speed: float = 2.0          # m/s forward
    max_reverse: float = 0.5        # m/s
    allow_reverse: bool = False     # the navigation never reverses; a joystick may
    cmd_timeout: float = 0.5        # s without a driving command -> stop
    safety_timeout: float = 1.0     # s: an older /safety/state is ignored
    hold_brake: int = 60            # % brake while standing in normal operation
    stop_brake: int = 100           # % brake for every kind of forced stop
    release_below: float = 8.0      # % measured brake below which the throttle may start
    overspeed_on: float = 0.3       # m/s faster than commanded (downhill) -> brake
    overspeed_off: float = 0.1
    overspeed_brake: int = 40       # %
    standstill: float = 0.05        # m/s: below this the vehicle counts as standing
    standstill_time: float = 0.5    # s
    blind_stop_time: float = 6.0    # s to wait after a stop when the wheel speed is not known
    arm_timeout: float = 1.0        # s for the boards to become ACTIVE
    max_rearm: int = 3              # re-arms after faults before a person has to look
    rearm_forget: float = 60.0      # s of fault-free driving after which the count starts again
    wheelbase: float = 1.95         # m, for the yaw rate in the odometry
    pulses_per_metre: float = 0.0   # wheel sensor; 0 = not measured yet (distance from speed * time instead)


class Link:
    """One serial port and the board behind it."""

    def __init__(self, index):
        self.index = index
        self.rx = bp.LineBuffer()
        self.role = None
        self.firmware = ""
        self.status = None              # last bp.Status
        self.t_status = -1e9            # when it arrived
        self.t_ask = -1e9               # when we last asked "who are you"
        self.seq = 0
        self.sent = {}                  # seq -> time sent (for the delay)
        self.delay = 0.0                # s, last command -> reply
        self.restarts = 0
        self.bad_lines = 0


class BridgeCore:
    def __init__(self, n_ports=3, cfg=None):
        self.cfg = cfg or BridgeConfig()
        self.links = [Link(i) for i in range(n_ports)]
        self.state, self.reason = "WAITING", "no board has answered yet"
        self.cmd_speed, self.cmd_steer, self.t_cmd = 0.0, 0.0, -1e9
        self.safety, self.t_safety, self.safety_seen = "", -1e9, False
        self.direction = "F"
        self.steer_target = 0.0         # degrees sent to the steering board
        self.overspeed = False
        self.rearms, self.t_clean = 0, None
        self.faulted, self.last_problem = False, ""     # a fault stop happened since the last successful arming
        self.hard = False               # ... and it was a fault a person has to look at
        self.arm_phase, self.t_arm, self.t_retry = 0, 0.0, -1e9
        self.t_slow = None              # since when the vehicle has been standing (STOPPING)
        self.t_stop = 0.0
        self.rearm_request = False
        # measured values
        self.steer_rad, self.speed, self.brake_level, self.distance = 0.0, 0.0, 0.0, 0.0
        self.last_ticks, self.t_odom = None, None
        self.events = []                # text lines for the log (the ROS node prints and clears them)

    # ------------------------------------------------------------------ inputs
    def set_command(self, speed, steer_rad, now):
        self.cmd_speed, self.cmd_steer, self.t_cmd = float(speed), float(steer_rad), now

    def set_safety_state(self, text, now):
        self.safety, self.t_safety, self.safety_seen = text, now, True

    def rearm(self):
        """A person has looked at the vehicle: allow arming again after LOCKED."""
        self.rearm_request = True

    def receive(self, index, data, now):
        link = self.links[index]
        for text in link.rx.feed(data):
            ident = bp.parse_id(text)
            if ident is not None:
                if link.role is not None and link.status is not None:
                    link.restarts += 1
                    self.events.append(f"{ident[0]} board restarted")
                link.role, link.firmware = ident[0], ident[1]
                if ident[2] != bp.PROTOCOL:
                    self.events.append(f"{ident[0]} board speaks interface version {ident[2]}, the bridge version {bp.PROTOCOL}")
                continue
            st = bp.parse_status(text)
            if st is None or st.role != link.role:
                link.bad_lines += 1
                continue
            link.status, link.t_status = st, now
            if st.seq in link.sent:
                link.delay = now - link.sent.pop(st.seq)
            self._measure(st, now)

    def _measure(self, st, now):
        if st.role == "STEERING":
            self.steer_rad = math.radians(st.angle)
        elif st.role == "BRAKE":
            self.brake_level = float(st.level)
        else:
            sign = -1.0 if st.dir == "R" else 1.0
            self.speed = sign * st.speed
            ppm = self.cfg.pulses_per_metre
            if ppm > 0 and self.last_ticks is not None:
                self.distance += sign * ((st.ticks - self.last_ticks) % 2 ** 32) / ppm
            elif ppm <= 0 and self.t_odom is not None:
                self.distance += self.speed * (now - self.t_odom)
            self.last_ticks, self.t_odom = st.ticks, now

    # ------------------------------------------------------------------ helpers
    def board(self, role):
        for link in self.links:
            if link.role == role:
                return link
        return None

    def alive(self, link, now):
        return link is not None and link.status is not None and now - link.t_status <= bp.TIMEOUT

    def yaw_rate(self):
        return self.speed * math.tan(self.steer_rad) / self.cfg.wheelbase

    def _stop(self, reason, now):
        """Something is wrong: throttle off, full brake, steering held, until the vehicle stands."""
        self._set("STOPPING", reason)
        self.t_stop, self.t_slow, self.t_clean = now, None, None
        self.faulted, self.last_problem = True, reason

    def _arm(self, now):
        """Start switching the boards on, unless a person has to look first."""
        if self.faulted:
            if self.hard:
                self._set("LOCKED", f"a person must look: {self.last_problem}")
                return
            if self.rearms >= self.cfg.max_rearm:
                self._set("LOCKED", f"re-armed {self.rearms} times, a person must look. Last problem: {self.last_problem}")
                return
            self.rearms += 1
        self._set("ARMING", "first time" if self.rearms == 0 else f"re-arm {self.rearms} of {self.cfg.max_rearm}")
        self.arm_phase, self.t_arm = 0, now

    def _set(self, state, reason):
        if (state, reason) != (self.state, self.reason):
            self.events.append(f"{state}: {reason}")
        self.state, self.reason = state, reason

    def _problem(self, now):
        """First thing that is wrong with the boards in Auto, in words, or None."""
        for role in bp.ROLES:
            link = self.board(role)
            if link is None:
                return f"{role.lower()} board not found"
            if not self.alive(link, now):
                return f"{role.lower()} board is silent"
            st = link.status
            if st.faults & bp.F_NEEDS_A_PERSON:
                self.hard = True
            if st.faults & ~bp.F_RANGE_WARNING:
                return f"{role.lower()} board: {bp.fault_text(role, st.faults & ~bp.F_RANGE_WARNING)}"
            if st.state != ACTIVE:
                return f"{role.lower()} board is {bp.STATE_NAMES[st.state]}"
        return None

    # ------------------------------------------------------------------ the 50 ms step
    def tick(self, now):
        cfg, out = self.cfg, []
        steer, thr, brk = (self.board(r) for r in bp.ROLES)
        roles = [l.role for l in self.links if l.role]
        for link in self.links:                                 # who are you? (unknown boards, every 0.2 s)
            if link.role is None and now - link.t_ask >= 0.2:
                link.t_ask = now
                out.append((link.index, bp.line("ID?")))
        everyone = all(self.alive(l, now) for l in (steer, thr, brk))
        manual = any(l is not None and l.status is not None and self.alive(l, now) and l.status.mode != "A"
                     for l in (steer, thr, brk))
        problem = self._problem(now)
        standing = abs(self.speed) < cfg.standstill
        if self.rearm_request:                                  # a person has looked: count from zero again
            self.rearm_request, self.rearms, self.faulted, self.hard = False, 0, False, False
            if self.state == "LOCKED":
                self._set("WAITING", "re-arm asked for")

        # ---- which state are we in ----
        if len(set(roles)) != len(roles):
            self._set("WAITING", "two boards report the same role: check the firmware")
        elif manual:
            self.rearms, self.faulted, self.hard, self.arm_phase = 0, False, False, 0   # a person is there
            self._set("MANUAL", "switch is not on Auto")
        elif self.state in ("READY", "DRIVING"):
            if problem:
                self._stop(problem, now)
            elif self.t_clean is not None and now - self.t_clean > cfg.rearm_forget:
                self.rearms = 0
        elif self.state == "STOPPING":
            known = self.alive(thr, now)
            self.t_slow = (self.t_slow if self.t_slow is not None else now) if (known and standing) else None
            stopped = (self.t_slow is not None and now - self.t_slow >= cfg.standstill_time) or \
                      (not known and now - self.t_stop >= cfg.blind_stop_time)
            if stopped and not everyone:
                self._set("WAITING", problem or "a board is silent")
            elif stopped and now >= self.t_retry:
                self._arm(now)
        elif self.state == "ARMING":
            if not everyone:
                self._stop(problem or "a board is silent", now)
            elif problem is None:
                self._set("READY", "armed")
                self.t_clean, self.faulted, self.hard = now, False, False
            elif self.arm_phase > 3 and now - self.t_arm > cfg.arm_timeout:
                self.t_retry = now + 1.0
                self._stop(f"arming failed: {problem}", now)
        elif self.state == "LOCKED":
            pass
        else:                                                   # WAITING or MANUAL
            if not everyone:
                self._set("WAITING", problem or "a board is silent")
            elif standing:
                self._arm(now)
            else:
                self._stop("boards ready while the vehicle is moving", now)

        # ---- what to send in this state ----
        angle_now = math.degrees(self.steer_rad)
        if self.state in ("READY", "DRIVING"):
            s_cmd, t_cmd, b_cmd = self._drive(now, angle_now)
        elif self.state == "ARMING":
            self.arm_phase += 1
            en = 0 if self.arm_phase <= 3 else 1                # three commands with enable 0, then enable 1
            if self.arm_phase == 4:
                self.t_arm = now
            self.steer_target = angle_now
            s_cmd, t_cmd, b_cmd = (angle_now, en), (0.0, self.direction, en), (cfg.stop_brake, en)
        elif self.state == "MANUAL":
            self.steer_target = angle_now
            s_cmd, t_cmd, b_cmd = (angle_now, 0), (0.0, "N", 0), (0, 0)
        elif self.state == "LOCKED":
            s_cmd, t_cmd, b_cmd = (angle_now, 0), (0.0, "N", 0), (cfg.stop_brake, 0)
        else:                                                   # WAITING, STOPPING: stop with whatever still answers
            self.steer_target = angle_now
            s_cmd, t_cmd, b_cmd = (angle_now, 1), (0.0, self.direction, 0), (cfg.stop_brake, 1)

        for link, build, args in ((steer, bp.steer_cmd, s_cmd), (thr, bp.throttle_cmd, t_cmd), (brk, bp.brake_cmd, b_cmd)):
            if link is None:
                continue
            link.seq = (link.seq + 1) % 65536
            link.sent[link.seq] = now
            if len(link.sent) > 40:
                link.sent.pop(next(iter(link.sent)))
            out.append((link.index, build(link.seq, *args)))
        return [(i, (text + "\n").encode("ascii")) for i, text in out]

    def _drive(self, now, angle_now):
        """Commands while armed. Returns (angle, en), (speed, dir, en), (brake, en)."""
        cfg = self.cfg
        fresh = now - self.t_cmd <= cfg.cmd_timeout
        if now - self.t_safety <= cfg.safety_timeout:
            gate = self.safety
        else:                                   # never heard from a gate = bench without one; heard, then silent = stop
            gate = "SILENT" if self.safety_seen else ""
        forced = (not fresh) or (gate not in ("", "OK", "SLOW", "RISK"))      # RISK = the gate slowed us, not stopped us
        v = self.cmd_speed if fresh and not forced else 0.0
        if v < 0 and not cfg.allow_reverse:
            v = 0.0
        v = max(-cfg.max_reverse, min(cfg.max_speed, v))
        if fresh:                                               # no command: keep the wheel where it was told to be
            self.steer_target = max(-cfg.max_steer_deg, min(cfg.max_steer_deg, math.degrees(self.cmd_steer)))
        speed_out, brake = 0.0, 0
        if abs(v) < 0.02:
            self.overspeed = False
            brake = cfg.stop_brake if forced else cfg.hold_brake
            why = ("no driving command" if not fresh else f"safety gate: {gate}") if forced else "standing"
            self._set("READY", why)
        else:
            want = "F" if v > 0 else "R"
            if want != self.direction and abs(self.speed) >= cfg.standstill:
                brake = cfg.hold_brake                          # stop first, then change direction
                self._set("DRIVING", "stopping to change direction")
            else:
                self.direction = want
                over = abs(self.speed) - abs(v)
                self.overspeed = over > (cfg.overspeed_off if self.overspeed else cfg.overspeed_on)
                if self.overspeed:
                    brake = cfg.overspeed_brake
                    self._set("DRIVING", "faster than commanded: braking")
                elif self.brake_level > cfg.release_below:
                    self._set("DRIVING", "waiting for the brake to release")
                else:
                    speed_out = abs(v)
                    self._set("DRIVING", "following the command")
        return (self.steer_target, 1), (speed_out, self.direction, 1), (brake, 1)

    # ------------------------------------------------------------------ outputs
    def report(self, now):
        """Everything worth showing, as a plain dict (the ROS node publishes it as JSON)."""
        boards = {}
        for role in bp.ROLES:
            link = self.board(role)
            if link is None or link.status is None:
                boards[role.lower()] = {"found": link is not None}
                continue
            st = link.status
            boards[role.lower()] = {
                "found": True, "alive": self.alive(link, now), "state": bp.STATE_NAMES[st.state], "mode": st.mode,
                "faults": st.faults, "fault_text": bp.fault_text(role, st.faults), "delay_ms": round(link.delay * 1000, 1),
                "restarts": link.restarts, "firmware": link.firmware}
        return {"state": self.state, "reason": self.reason, "speed": round(self.speed, 3),
                "steering_deg": round(math.degrees(self.steer_rad), 1), "brake": round(self.brake_level),
                "distance": round(self.distance, 2), "rearms": self.rearms, "boards": boards}
