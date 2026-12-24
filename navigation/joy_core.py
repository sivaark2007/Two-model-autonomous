"""joy_core.py - the thinking part of the joystick drive (no ROS: see joy_drive.py; laptop demo: joy_demo.py).

PlayStation controller (DualShock 4 / DualSense), default controls:

    hold  X (Cross)        the vehicle may move only while this is held ("hold to run")
    left stick up / down   speed (down = reverse, only when reverse is allowed)
    left stick left/right  steering
    O (Circle)             STOP and stay stopped
    Square or Triangle     ready again after O

These buttons and axes were chosen because they have the same numbers in every driver looked at
(ROS joy_node, ROS game_controller_node, pygame): X = button 0, O = button 1, Square/Triangle = 2 and 3,
left stick = axes 0 and 1. L1 and the right stick do NOT: their numbers differ between drivers.

    core = JoyCore()
    core.update(axes, buttons, now)              # every joystick message (ROS convention: up and left are +)
    speed, steer_rad, stop = core.output(now)    # 20 times a second

States (core.state, with core.reason in words):
  NO_JOYSTICK  no joystick message for joy_timeout seconds
  LET_GO       X was already held when it should not have been: let go of it once
  READY        waiting for X
  CENTRE       X is held but the stick is not in the middle (speed or steering): centre the stick
  DRIVING      following the stick
  STOPPED      O was pressed: press Square or Triangle (with X released) to go on

Rules it keeps:
  - nothing moves unless X is held, and X must have been seen released first (after a start, after the
    joystick was lost and after O): a button that is stuck or wrongly numbered cannot start the vehicle;
  - driving starts only with the stick in the middle, for speed AND steering, so the vehicle never jumps off
    and a worn stick (or a wrong axis number) that does not read "middle" at rest cannot drive at all;
  - letting go of X, losing the joystick or a broken message gives speed 0 at once; the steering stays where it is.
"""
import math
from dataclasses import dataclass


@dataclass
class JoyConfig:
    enable_button: int = 0          # X (Cross): hold to run
    stop_button: int = 1            # O (Circle): stop and stay stopped
    clear_button_a: int = 2         # Square in some drivers, Triangle in others: ready again
    clear_button_b: int = 3
    axis_speed: int = 1             # left stick up / down
    axis_steer: int = 0             # left stick left / right
    speed_sign: float = 1.0         # +1 when stick UP gives a positive number (ROS joy); -1 to turn it round
    steer_sign: float = 1.0         # +1 when stick LEFT gives a positive number (ROS joy)
    max_speed: float = 1.0          # m/s at full stick
    max_reverse: float = 0.5        # m/s
    allow_reverse: bool = False
    max_steer_deg: float = 33.0     # at full stick
    deadzone: float = 0.12          # stick values smaller than this count as the middle
    joy_timeout: float = 0.5        # s without a joystick message -> stop
    wheelbase: float = 1.95         # m, for the turning rate sent to the safety gate


def _value(values, index):
    """Element of a joystick list as a float; anything missing or not a number is 0."""
    try:
        x = float(values[index])
    except (IndexError, TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) else 0.0


class JoyCore:
    def __init__(self, cfg=None):
        self.cfg = cfg or JoyConfig()
        self.axes, self.buttons, self.t_joy = [], [], None
        self.seen_released = False      # X has been seen released since the last start / loss / stop
        self.driving = False
        self.stopped = False            # O was pressed
        self.steer = 0.0                # last steering command, rad
        self.state, self.reason = "NO_JOYSTICK", "no joystick message yet"
        self.events = []                # text lines for the log

    def _set(self, state, reason):
        if (state, reason) != (self.state, self.reason):
            self.state, self.reason = state, reason
            self.events.append(f"{state}: {reason}")

    def update(self, axes, buttons, now):
        self.axes, self.buttons, self.t_joy = list(axes), list(buttons), now

    def stick(self, index, sign):
        """Stick position -1..1 with the dead zone taken out (so it starts from 0 at the edge of the zone)."""
        x = max(-1.0, min(1.0, _value(self.axes, index) * sign))
        dz = self.cfg.deadzone
        if abs(x) <= dz:
            return 0.0
        return math.copysign((abs(x) - dz) / (1.0 - dz), x)

    def pressed(self, index):
        return _value(self.buttons, index) > 0.5

    def output(self, now):
        """Returns (speed m/s, steering rad, stop). stop = True while O is latched (full brake wanted)."""
        cfg = self.cfg
        if self.t_joy is None or now - self.t_joy > cfg.joy_timeout:
            self.driving, self.seen_released = False, False
            self._set("NO_JOYSTICK", "no joystick message yet" if self.t_joy is None else "joystick is silent")
            return 0.0, self.steer, self.stopped
        enable = self.pressed(cfg.enable_button)
        if self.pressed(cfg.stop_button):
            self.stopped = True
        if self.stopped:
            self.driving, self.seen_released = False, False
            clear = self.pressed(cfg.clear_button_a) or self.pressed(cfg.clear_button_b)
            if clear and not enable and not self.pressed(cfg.stop_button):
                self.stopped = False
            else:
                self._set("STOPPED", "O was pressed: let go of X, then press Square or Triangle")
                return 0.0, self.steer, True
        if not enable:
            self.seen_released, self.driving = True, False
            self._set("READY", "hold X to drive")
            return 0.0, self.steer, False
        if not self.seen_released:
            self._set("LET_GO", "X is already held: let go of it once")
            return 0.0, self.steer, False
        speed_stick = self.stick(cfg.axis_speed, cfg.speed_sign)
        steer_stick = self.stick(cfg.axis_steer, cfg.steer_sign)
        if not self.driving:
            if speed_stick != 0.0 or steer_stick != 0.0:
                off = "speed" if speed_stick != 0.0 else "steering"
                self._set("CENTRE", f"put the stick in the middle to start ({off} reads {speed_stick or steer_stick:+.2f})")
                return 0.0, self.steer, False
            self.driving = True
        if speed_stick >= 0.0:
            speed = speed_stick * cfg.max_speed
        else:
            speed = speed_stick * cfg.max_reverse if cfg.allow_reverse else 0.0
        self.steer = math.radians(steer_stick * cfg.max_steer_deg)
        self._set("DRIVING", "following the stick")
        return speed, self.steer, False

    def turning_rate(self, speed, steer):
        """Yaw rate (rad/s) that goes with this speed and wheel angle: what a Twist message carries."""
        return speed * math.tan(steer) / self.cfg.wheelbase

    def describe(self):
        """One line showing what the joystick is doing now, for checking the button numbers."""
        cfg = self.cfg
        down = [i for i in range(len(self.buttons)) if self.pressed(i)]
        up, left = self.stick(cfg.axis_speed, cfg.speed_sign), self.stick(cfg.axis_steer, cfg.steer_sign)
        words = []
        if up:
            words.append(f"{'forward' if up > 0 else 'back'} {abs(up):.2f}")
        if left:
            words.append(f"{'left' if left > 0 else 'right'} {abs(left):.2f}")
        return f"buttons pressed {down}  stick: {', '.join(words) or 'middle'}"
