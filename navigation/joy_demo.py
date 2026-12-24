#!/usr/bin/env python3
"""joy_demo.py - try the joystick drive on a laptop: real PlayStation controller, pretend vehicle. No ROS.

The controller is read with pygame. Its values go through the same code as on the vehicle
(joy_core.py -> bridge_core.py) and then to the three pretend boards and the pretend vehicle of fake_boards.py.

  pip install pygame
  python navigation/joy_demo.py              # hold X and push the left stick; O = stop; Square/Triangle = ready
  python navigation/joy_demo.py --show       # only show which buttons and axes the controller sends
  python navigation/joy_demo.py --reverse    # allow reversing
  python navigation/joy_demo.py --max-speed 2
  python navigation/joy_demo.py --steer-axis 2   # steer with another axis (pygame: 2 = right stick left/right)

Ctrl+C ends it. What is printed, 5 times a second:
  joystick state | bridge state | speed | wheel angle | brake | distance
"""
import argparse
import math
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bridge_core import BridgeConfig, BridgeCore  # noqa: E402
from fake_boards import FakeVehicle  # noqa: E402
from joy_core import JoyConfig, JoyCore  # noqa: E402

STEP = 0.005        # s, pretend vehicle time step
TICK = 10           # every 10 steps = 50 ms: joystick read, commands out


class Demo:
    """Joystick logic, bridge logic, pretend boards and pretend vehicle wired together (also used by the tests)."""

    def __init__(self, max_speed=1.0, reverse=False, steer_axis=0, speed_axis=1):
        self.joy = JoyCore(JoyConfig(max_speed=max_speed, allow_reverse=reverse, axis_steer=steer_axis, axis_speed=speed_axis))
        self.core = BridgeCore(3, BridgeConfig(allow_reverse=reverse))
        self.veh = FakeVehicle()
        self.t, self.n = 0.0, 0

    def step(self, read):
        """One 5 ms step. read() returns (axes, buttons) in the ROS convention, or None when there is no joystick."""
        if self.n % TICK == 0:
            sample = read()
            if sample is not None:
                self.joy.update(sample[0], sample[1], self.t)
            speed, steer, stop = self.joy.output(self.t)
            self.core.set_command(speed, steer, self.t)
            self.core.set_safety_state("ESTOP" if stop else "OK", self.t)
            for i, data in self.core.tick(self.t):
                self.veh.ports[i].feed(data)
        self.veh.step(STEP)
        for i, port in enumerate(self.veh.ports):
            data = port.take()
            if data:
                self.core.receive(i, data, self.t)
        self.t += STEP
        self.n += 1

    def line(self):
        v = self.veh
        why = self.joy.reason if self.joy.state in ("CENTRE", "LET_GO", "STOPPED") else self.core.reason
        return (f"{self.joy.state:11s} | {self.core.state:8s} {why[:34]:34s} | {v.speed:4.2f} m/s {v.direction} | "
                f"wheel {v.steer_angle:+5.1f} deg | brake {v.brake_level:3.0f}% | {v.distance:6.1f} m")


def pygame_reader():
    """Opens the first controller. Returns (name, read) where read() gives (axes, buttons) or None if unplugged."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")     # works when the window is not in front
    try:
        import pygame
    except ImportError:
        sys.exit("pygame is not installed. Run:  pip install pygame")
    pygame.display.init()               # needed for the controller events; no window is opened
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        sys.exit("No controller found. Connect the PlayStation controller with its USB cable (or pair it by "
                 "Bluetooth), check that the computer lists it as a game controller, and start again.")
    stick = pygame.joystick.Joystick(0)
    stick.init()

    def read():
        pygame.event.pump()
        if pygame.joystick.get_count() == 0:
            return None
        try:
            # pygame gives left and up as negative numbers; ROS joy gives them as positive. Use the ROS way.
            axes = [-stick.get_axis(i) for i in range(stick.get_numaxes())]
            buttons = [stick.get_button(i) for i in range(stick.get_numbuttons())]
        except pygame.error:
            return None
        return axes, buttons

    return stick.get_name(), read


def show(read):
    """Print the raw buttons and axes whenever they change, to check the numbers against joy_core.py."""
    print("Press buttons and move the sticks. Expected: X = button 0, O = button 1, Square and Triangle = 2 and 3,\n"
          "left stick left = axis 0 positive, left stick up = axis 1 positive. Ctrl+C ends.")
    last, started, warned = None, time.monotonic(), False
    while True:
        if not warned and time.monotonic() - started > 1.5 and last is not None:
            warned = True                                        # hands off for the first moment: sticks must read 0
            off = [i for i in (0, 1) if i < len(last[1]) and abs(last[1][i]) > 0.15]
            if off and not last[0]:
                print(f"WARNING: left stick axis {off} does not read 0.0 with the stick let go. "
                      "The joystick drive will refuse to start with this axis.")
        sample = read()
        if sample is None:
            print("controller lost")
            return
        axes = [round(a, 1) + 0.0 for a in sample[0]]
        seen = ([i for i, b in enumerate(sample[1]) if b], axes)
        if seen != last:
            last = seen
            print(f"buttons pressed {seen[0]}   axes {' '.join(f'{i}:{a:+.1f}' for i, a in enumerate(axes))}")
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(description="Joystick drive with a pretend vehicle (no ROS, no hardware).")
    ap.add_argument("--show", action="store_true", help="only show the controller's buttons and axes")
    ap.add_argument("--reverse", action="store_true", help="allow reversing (stick down)")
    ap.add_argument("--max-speed", type=float, default=1.0, help="m/s at full stick (default 1.0)")
    ap.add_argument("--steer-axis", type=int, default=0, help="axis number for steering (default 0, left stick)")
    ap.add_argument("--speed-axis", type=int, default=1, help="axis number for speed (default 1, left stick)")
    args = ap.parse_args()
    name, read = pygame_reader()
    print(f"controller: {name}")
    try:
        if args.show:
            show(read)
            return
        print("hold X and push the left stick | O = stop | Square or Triangle = ready again | Ctrl+C ends")
        demo = Demo(args.max_speed, args.reverse, args.steer_axis, args.speed_axis)
        start = time.monotonic()
        while True:
            demo.step(read)
            if demo.n % 40 == 0:                                 # 5 times a second
                print("\r" + demo.line(), end="", flush=True)
            wait = start + demo.t - time.monotonic()             # keep pretend time in step with real time
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
