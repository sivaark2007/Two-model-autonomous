#!/usr/bin/env python3
"""behaviour_sim.py - a pretend world for behaviour_core.py: the loop round block 49, a pretend vehicle,
people and other vehicles, what the camera would see of them, and the safety gate. No ROS, no hardware.

  python navigation/behaviour_sim.py                  # list of scenarios
  python navigation/behaviour_sim.py parked_car       # run one, print what happened
  python navigation/behaviour_sim.py all --plot       # run all, write tests/out/behaviour_*.png  (needs matplotlib)

The road lengths in route_block49.json are GUESSES taken from the photo of the campus model. Replace them
with measured values, or with the waypoints of the real map; nothing else depends on them.
"""
import math
import os
import sys
import textwrap
from dataclasses import dataclass, field

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from behaviour_core import BehaviourConfig, BehaviourPlanner, load_route  # noqa: E402

# The route: middle line of the road, metres, x = east, y = north. Start on the west road going north, then
# three right turns (clockwise round block 49), end on the south road.
ROUTE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_block49.json")
ROAD_WIDTH = 6.8            # m kerb to kerb, as in the route file (read from the phone video, camera height estimated)

GATE_VRU = {"person", "bicycle", "motorcycle", "dog", "cat", "cow", "horse", "sheep"}   # as in perception_node.py
CAM_X = 1.85                # m, camera ahead of the rear axle
SIZE = {"person": (0.5, 0.5), "dog": (0.8, 0.4), "car": (4.6, 1.8), "bus": (11.0, 2.5), "truck": (7.0, 2.3),
        "motorcycle": (2.1, 0.8), "bicycle": (1.8, 0.6)}


def block49_route():
    return load_route(ROUTE_FILE)


@dataclass
class Actor:
    """A person or vehicle. s = its middle along the road, d = its middle, metres left of the road's middle line.
    plan = [(from time, speed along the road, speed across the road), ...]"""
    cls: str
    s: float
    d: float
    plan: list = field(default_factory=list)
    v_s: float = 0.0
    v_d: float = 0.0
    length: float = 0.0
    width: float = 0.0
    polite: bool = False        # a driver who stops instead of driving into us

    def __post_init__(self):
        if not self.length:
            self.length, self.width = SIZE[self.cls]

    def step(self, t, dt, blocked=False):
        for t0, v_s, v_d in self.plan:
            if t >= t0:
                self.v_s, self.v_d = v_s, v_d
        if not (blocked and self.polite):
            self.s += self.v_s * dt
            self.d += self.v_d * dt

    def outline(self, route):
        """Points round its edge, in the map."""
        n_l, n_w = max(2, int(self.length / 0.15)), max(2, int(self.width / 0.15))
        ss = np.concatenate([np.linspace(-0.5, 0.5, n_l), np.full(n_w, 0.5), np.linspace(0.5, -0.5, n_l), np.full(n_w, -0.5)])
        dd = np.concatenate([np.full(n_l, -0.5), np.linspace(-0.5, 0.5, n_w), np.full(n_l, 0.5), np.linspace(0.5, -0.5, n_w)])
        return np.array([route.point(self.s + a * self.length, self.d + b * self.width) for a, b in zip(ss, dd)])


class Sim:
    """Planner + vehicle + world, 20 steps a second."""

    DT = 0.05

    def __init__(self, actors=(), cfg=None, route=None, seed=1, gate=True, start_s=0.0, noise=True):
        self.route = route or block49_route()
        self.plan = BehaviourPlanner(self.route, cfg)
        self.cfg = self.plan.cfg
        self.actors = list(actors)
        self.rng = np.random.default_rng(seed)
        self.use_gate, self.noise = gate, noise
        x, y = self.route.point(start_s, self.plan.lane_d)
        self.x, self.y, self.yaw = x, y, self.route.at(start_s)[2]
        self.s_true = start_s            # where the vehicle really is on the world's route (the planner's own s may differ)
        self.v, self.steer_angle = 0.0, 0.0
        self.t, self.n = 0.0, 0
        self.camera_on, self.position_on = True, True
        self.steer_rate = 60.0          # degrees per second the steering can turn
        self.gate_blocked, self.gate_why, self.gate_scale = -1e9, "", 1.0
        self.log = []                   # one row per step
        self.min_clear = {}             # actor index -> smallest distance between it and our body
        self.min_gap = {}               # actor index -> smallest distance from our front bumper while it was in front of us
        c = self.cfg
        self.body = np.array([(px, py) for px in np.arange(-c.rear, c.front + 0.01, 0.1) for py in (-c.half_width, c.half_width)]
                             + [(px, py) for px in (-c.rear, c.front) for py in np.arange(-c.half_width, c.half_width + 0.01, 0.1)])

    # ---------------------------------------------------------------- what the sensors give
    def to_vehicle(self, pts):
        dx, dy = pts[:, 0] - self.x, pts[:, 1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)

    def camera(self, shapes):
        """What the object detection would report: the nearest point and the sideways extent of what is in view."""
        out, vru, obs = [], 99.0, 99.0
        for actor, pts in shapes:
            p = self.to_vehicle(pts)
            cx, cy = p[:, 0] - CAM_X, p[:, 1]
            dist = np.hypot(cx, cy)
            seen = (cx > 0.5) & (dist < self.cfg.sensor_range) & (np.abs(np.arctan2(cy, cx)) < math.radians(50))
            if seen.sum() < 2:
                continue
            x, yl, yr = float(p[seen, 0].min()), float(cy[seen].max()), float(cy[seen].min())
            in_gate = seen & (np.abs(cy) < 0.9)                 # the safety gate's straight strip, from the camera
            if in_gate.any():
                z = float(cx[in_gate].min())
                obs = min(obs, z)
                if actor.cls in GATE_VRU:
                    vru = min(vru, z)
            if self.noise:
                if self.rng.random() < 0.05:
                    continue                                    # a missed detection
                r = 0.03 + 0.01 * x
                x, yl, yr = x + self.rng.normal(0, r), yl + self.rng.normal(0, 0.04), yr + self.rng.normal(0, 0.04)
            out.append({"cls": actor.cls, "x": x, "y_left": yl, "y_right": yr})
        return out, vru, obs

    def gate(self, vru, obs):
        """The rule of navigation/safety_gate.py: returns the speed scale 0..1."""
        if vru < 6.0:
            self.gate_blocked, self.gate_why = self.t, "STOP_VRU"
            return 0.0
        if obs < 3.0:
            self.gate_blocked, self.gate_why = self.t, "STOP_OBSTACLE"
            return 0.0
        if self.t - self.gate_blocked < 2.0:
            return 0.0
        near, span = min(vru - 6.0, obs - 3.0), 12.0 - 3.0
        return max(0.3, near / span) if near < span else 1.0

    rear_clear = None               # what a rear sensor would say: None (none), True, False, or a function of the Sim

    def _plan_update(self, pose, objects):
        rear = self.rear_clear(self) if callable(self.rear_clear) else self.rear_clear
        return self.plan.update(self.t, pose, self.v, objects, rear_clear=rear)

    # ---------------------------------------------------------------- one step
    def step(self):
        dt, cfg = self.DT, self.cfg
        shapes = [(a, a.outline(self.route)) for a in self.actors]
        objects = None
        if self.n % 2 == 0:                                     # camera results 10 times a second
            seen, self.vru, self.obs = self.camera(shapes)
            objects = seen if self.camera_on else None
        pose = None
        if self.position_on:
            k = 1.0 if self.noise else 0.0
            pose = (self.x + k * self.rng.normal(0, 0.02), self.y + k * self.rng.normal(0, 0.02), self.yaw + k * self.rng.normal(0, 0.005))
        speed_cmd, steer_cmd = self._plan_update(pose, objects)
        self.gate_scale = self.gate(self.vru, self.obs) if self.use_gate else 1.0
        speed_cmd *= self.gate_scale
        # the vehicle: steering 60 deg/s, speeding up 0.5 m/s2, braking up to 1.5 m/s2
        rate = math.radians(self.steer_rate) * dt
        self.steer_angle += max(-rate, min(rate, steer_cmd - self.steer_angle))
        self.v += max(-1.5 * dt, min(0.5 * dt, speed_cmd - self.v))
        self.v = max(0.0, self.v)
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += self.v * math.tan(self.steer_angle) / cfg.wheelbase * dt
        # the others move; a polite driver stops when we are close in front of them
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        body = np.stack([self.x + c * self.body[:, 0] - s * self.body[:, 1], self.y + s * self.body[:, 0] + c * self.body[:, 1]], axis=1)
        s_now, d_now = self.route.locate(self.x, self.y, self.s_true)
        self.s_true = s_now
        clears = []
        for i, (a, pts) in enumerate(shapes):
            near = abs(a.s - s_now) < 25.0
            clear = 99.0
            if near:
                diff = body[:, None, :] - pts[None, :, :]
                clear = float(np.sqrt((diff ** 2).sum(axis=2)).min())
                self.min_clear[i] = min(self.min_clear.get(i, 99.0), clear)
                ahead = (a.s - a.length / 2) - (s_now + cfg.front)
                if ahead > 0 and abs(a.d - d_now) < a.width / 2 + cfg.half_width:
                    self.min_gap[i] = min(self.min_gap.get(i, 99.0), ahead)
            a.step(self.t, dt, blocked=clear < 5.0)
            clears.append(clear)
        self.log.append((self.t, self.x, self.y, s_now, d_now, self.v, self.plan.state, self.gate_scale, math.degrees(self.steer_angle),
                         tuple(clears)))
        self.t += dt
        self.n += 1

    def run(self, seconds=None, until=None, limit=900.0):
        """Run for `seconds`, or until until(sim) is true (at most `limit` seconds)."""
        end = self.t + (seconds if seconds is not None else limit)
        while self.t < end - 1e-9:
            self.step()
            if until is not None and until(self):
                break
        return self

    # ---------------------------------------------------------------- reading the result
    def col(self, name, since=0.0):
        i = ("t", "x", "y", "s", "d", "v", "state", "scale", "steer", "clear").index(name)
        return [row[i] for row in self.log if row[0] >= since]

    def states(self):
        """The states in the order they happened, without repeats."""
        out = []
        for st in self.col("state"):
            if not out or out[-1] != st:
                out.append(st)
        return out

    def summary(self):
        s, d = self.col("s"), np.array(self.col("d"))
        text = [f"time {self.t:.0f} s, drove {s[-1] - s[0]:.0f} m, ended in {self.plan.state}: {self.plan.reason}",
                f"states: {' > '.join(self.states())}",
                f"furthest right: {d.min():+.2f} m from the road middle (lane middle is {self.plan.lane_d:+.2f}, right kerb {-self.route.road_width / 2:+.2f})"]
        for i, a in enumerate(self.actors):
            if i in self.min_clear:
                text.append(f"closest to the {a.cls}: {self.min_clear[i]:.2f} m"
                            + (f" (smallest gap while it was in front of us: {self.min_gap[i]:.1f} m)" if i in self.min_gap else ""))
        return "\n".join(text)


# ============================================================================================ scenarios
LANE = ROAD_WIDTH / 2 - 1.75        # middle of our lane
OTHER = -ROAD_WIDTH / 4             # middle of the other lane


def _rear(sim, value):
    sim.rear_clear = value
    return sim


def scenarios():
    """name -> (what it shows, function that builds the Sim, function saying when it is over)"""
    past = lambda s_end: (lambda sim: sim.plan.s > s_end and sim.plan.mode == "LANE")       # noqa: E731
    return {
        "empty_loop": ("the whole route with nobody on it",
                       lambda: Sim(), lambda sim: sim.plan.state == "ARRIVED" and sim.v == 0.0),
        "person_standing": ("a person stands in our lane, walks off the road after 40 s",
                            lambda: Sim([Actor("person", 30.0, LANE, plan=[(40.0, 0.0, 0.8), (44.0, 0.0, 0.0)])]), past(45.0)),
        "person_crossing": ("a person crosses the road from the right",
                            lambda: Sim([Actor("person", 28.0, -5.0, plan=[(14.0, 0.0, 1.0), (24.0, 0.0, 0.0)])]), past(40.0)),
        "person_walks_in": ("at 2 m/s a person on the left footpath, still out of our way, starts to walk across the road",
                            lambda: Sim([Actor("person", 34.0, 7.0, plan=[(13.0, 0.0, -1.3), (25.0, 0.0, 0.0)])],
                                        cfg=BehaviourConfig(cruise_speed=2.0)), past(60.0)),
        "person_at_kerb": ("a person stands at the left kerb, not in the way",
                           lambda: Sim([Actor("person", 30.0, ROAD_WIDTH / 2 - 0.15)]), past(40.0)),
        "slow_vehicle": ("a car drives ahead of us at 0.5 m/s",
                         lambda: Sim([Actor("car", 14.0, LANE, plan=[(0.0, 0.5, 0.0)])]), lambda sim: sim.t > 80.0),
        "stop_and_go": ("the car ahead stops for 6 s and drives on",
                        lambda: Sim([Actor("car", 14.0, LANE, plan=[(0.0, 0.6, 0.0), (20.0, 0.0, 0.0), (26.0, 0.6, 0.0)])]),
                        lambda sim: sim.t > 70.0),
        "parked_car": ("a car is parked in our lane, the right side is free",
                       lambda: Sim([Actor("car", 30.0, LANE)]), past(48.0)),
        "parked_car_no_room": ("a bus stands in the middle of the road: no room on the right",
                               lambda: Sim([Actor("bus", 34.0, -0.3)]), lambda sim: sim.t > 60.0),
        "parked_bus": ("a bus stands half in our lane: a wide move to the right",
                       lambda: Sim([Actor("bus", 34.0, 0.9)]), past(58.0)),
        "stopped_then_parked": ("the car we follow stops for good: pass it from the short following distance",
                                lambda: Sim([Actor("car", 14.0, LANE, plan=[(0.0, 0.6, 0.0), (22.0, 0.0, 0.0)])]), past(50.0)),
        "stopped_wide_of_the_kerb": ("the car we follow stops for good, further from the kerb: the sharpest move over",
                                     lambda: Sim([Actor("car", 14.0, LANE - 0.5, plan=[(0.0, 0.6, 0.0), (22.0, 0.0, 0.0)])]), past(50.0)),
        "followed_bus_parks": ("the bus we follow stops for good: too close behind it to get round, so wait",
                               lambda: Sim([Actor("bus", 18.0, 0.9, plan=[(0.0, 0.6, 0.0), (22.0, 0.0, 0.0)])]), lambda sim: sim.t > 80.0),
        "parked_car_oncoming": ("a parked car, and a car coming the other way: wait for it, then pass",
                                lambda: Sim([Actor("car", 30.0, LANE), Actor("car", 62.0, OTHER, plan=[(0.0, -1.5, 0.0)])]), past(48.0)),
        "parked_car_near_turn": ("a car is parked just before a turn: wait, do not pass",
                                 lambda: Sim([Actor("car", 58.0, LANE)]), lambda sim: sim.t > 110.0),
        "two_parked_cars": ("two cars parked one after the other: one pass round both",
                            lambda: Sim([Actor("car", 28.0, LANE), Actor("car", 38.0, LANE + 0.2)]), past(56.0)),
        "person_during_pass": ("a person steps into the right half while we pass",
                               lambda: Sim([Actor("car", 30.0, LANE), Actor("person", 40.0, -6.0, plan=[(52.0, 0.0, 1.0), (56.5, 0.0, 0.0), (75.0, 0.0, -1.0)])]),
                               past(50.0)),
        "narrow_stands_inside_lane": ("a motorcycle stands at the left kerb and a car stands in the other lane: the pass stays in our lane, no waiting",
                                      lambda: Sim([Actor("motorcycle", 30.0, ROAD_WIDTH / 2 - 0.6), Actor("car", 38.0, OTHER)]),
                                      lambda sim: sim.t > 70.0),
        "rear_vehicle_coming": ("a parked car, the rear sensor reports a vehicle behind: do not cross the middle line",
                                lambda: _rear(Sim([Actor("car", 30.0, LANE)]), False), lambda sim: sim.t > 80.0),
        "rear_unknown_crosses": ("a parked car, nothing checks the rear (no sensor today): crosses when the front is clear",
                                 lambda: Sim([Actor("car", 30.0, LANE)]), past(48.0)),
        "oncoming_appears_early": ("a car comes round the other way while we are still moving out: go back into our lane, wait, then pass",
                                   lambda: Sim([Actor("car", 30.0, LANE), Actor("car", 52.0, OTHER, plan=[(0.0, 0.0, 0.0), (17.0, -1.5, 0.0)])]),
                                   past(60.0)),
        "oncoming_during_pass": ("a car comes the other way after the pass has started: stop and wait",
                                 lambda: Sim([Actor("car", 30.0, LANE), Actor("car", 62.0, OTHER, plan=[(38.0, -1.5, 0.0)], polite=True)]),
                                 lambda sim: sim.t > 110.0),
    }


def draw(sims, path):
    """One picture: a top view of each run, coloured by what the planner was doing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"DRIVE": "#2a78d6", "SLOWING": "#5dade2", "TURN": "#8e44ad", "FOLLOW": "#16a085", "WAIT_PERSON": "#e67e22", "WAIT_VEHICLE": "#c0392b",
               "PASS_OUT": "#d4ac0d", "PASS_ALONG": "#d4ac0d", "PASS_RETURN": "#d4ac0d", "PASS_WAIT": "#c0392b", "PASS_STUCK": "#000000"}
    n = len(sims)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, (name, what, sim) in zip(axes.ravel(), sims):
        r = sim.route
        ss = np.arange(0.0, r.length, 0.5)
        for d, style in ((r.road_width / 2, "k-"), (-r.road_width / 2, "k-"), (0.0, "k:")):
            p = np.array([r.point(s, d) for s in ss])
            ax.plot(p[:, 0], p[:, 1], style, lw=0.8)
        t, x, y, st = sim.col("t"), np.array(sim.col("x")), np.array(sim.col("y")), sim.col("state")
        for state, colour in colours.items():
            m = np.array([s == state for s in st])
            if m.any():
                ax.plot(x[m], y[m], ".", ms=2.5, color=colour, label=state)
        for a in sim.actors:
            p = a.outline(r)
            ax.fill(p[:, 0], p[:, 1], color="#555555" if a.cls not in ("person", "dog") else "#e74c3c", alpha=0.8)
        whole = name == "empty_loop"
        if not whole:
            s_lo, s_hi = min(sim.col("s")) - 3.0, max(sim.col("s")) + 8.0
            p = np.array([r.point(s, d) for s in (s_lo, s_hi) for d in (-6.0, 6.0)])
            ax.set_xlim(p[:, 0].min() - 3, p[:, 0].max() + 3)
            ax.set_ylim(p[:, 1].min(), p[:, 1].max())
        ax.set_aspect("equal")
        ax.set_title(f"{name}\n" + "\n".join(textwrap.wrap(what, 46)), fontsize=9)
        ax.legend(fontsize=7, loc="lower right" if whole else "best", markerscale=4)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    table = scenarios()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("scenarios:")
        for name, (what, _, _) in table.items():
            print(f"  {name:22s} {what}")
        print("run one:  python navigation/behaviour_sim.py parked_car      all of them with a picture:  ... all --plot")
        return
    names = list(table) if args[0] == "all" else args
    done = []
    for name in names:
        what, build, over = table[name]
        sim = build()
        sim.plan.start()
        sim.run(until=over)
        print(f"\n== {name}: {what}\n{sim.summary()}")
        for line in sim.plan.events:
            print("   ", line)
        done.append((name, what, sim))
    if "--plot" in sys.argv:
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "out", "behaviour.png")
        draw(done, out)
        print("\npicture:", out)


if __name__ == "__main__":
    main()
