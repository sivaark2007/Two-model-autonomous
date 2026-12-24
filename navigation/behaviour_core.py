"""behaviour_core.py - decides HOW to drive the route: keep left, slow for turns, wait for people, follow or
pass other vehicles, stop at the end. No ROS here (simulation: behaviour_sim.py, tests: tests/test_behaviour.py).

    route = Route(corners, road_width=6.8)                 # the middle line of the roads, in map metres
    plan = BehaviourPlanner(route)
    plan.start()
    speed, steer = plan.update(now, (x, y, yaw), measured_speed, objects)      # 20 times a second
    plan.state, plan.reason                                # "WAIT_PERSON", "person ahead: waiting"

objects = what the camera sees now, a list of dicts in the VEHICLE frame (x forward from the rear axle,
y to the left, metres):  {"cls": "car", "x": 9.2, "y_left": 0.6, "y_right": -1.2}
Pass None when there is no new camera result in this step.

Positions along the road are written as s (metres from the start, along the middle line of the road) and
d (metres to the LEFT of that middle line; negative = right half of the road).

The rules, in the order they win:
  1. No position, no camera result, or far off the route  -> stop.
  2. End of the route                                     -> stop there and stay.
  3. A person or animal in the way, or walking towards it -> stop 7 m before (state SLOWING, then WAIT_PERSON),
     wait until clear for 2 s.
     Never driven around. People beside the path are passed slowly.
  4. A vehicle in the way, moving the same way            -> follow with a gap, never pass.
     Coming towards us in our lane                        -> stop.
     Standing for 8 s                                     -> pass on the right ONLY if: passing is allowed,
        the road is straight far enough, there is room between it and the right kerb, and nothing else is
        seen on the right side for 3 s. Otherwise wait behind it.
  5. Turns                                                -> slow down before, stay in the left lane of the new road.
  6. Otherwise                                            -> drive in the left lane at the cruise speed.

The safety gate stays behind this as the last check: the planner is meant to stop earlier and more gently.
"""
import json
import math
import os
import sys
from collections import deque
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from risk_core import RiskConfig, assess as assess_risk  # noqa: E402  (scripts/ is shared with the perception container)
from path_chooser import ChooserConfig, ChooserMemory, choose as choose_path  # noqa: E402  (same folder)

LIVING = {"person", "dog", "cat", "cow", "horse", "sheep", "bird"}                     # never driven around
LENGTH = {"car": 4.6, "truck": 8.0, "bus": 12.0, "motorcycle": 2.2, "bicycle": 1.9}    # m, when seen from behind
DEFAULT_LENGTH = 5.0
OBJECT_LENGTH = dict(LENGTH, structure=3.0)                                            # m; any other class: a small thing
SMALL_THING = 1.0


@dataclass
class BehaviourConfig:
    # speeds (m/s) and how fast they change (m/s per second)
    cruise_speed: float = 1.0
    turn_speed: float = 0.6
    pass_speed: float = 0.6
    beside_person_speed: float = 0.6
    accel: float = 0.4
    decel: float = 0.25                 # planned slowing down: gentle enough that taking the throttle off does it
                                        # (the bridge only brakes for speed 0 or when 0.3 m/s too fast)
    # the vehicle, measured from the middle of the rear axle
    wheelbase: float = 1.95
    half_width: float = 0.49
    front: float = 2.4                  # to the front bumper
    rear: float = 0.5                   # to the back end
    max_steer_deg: float = 33.0
    lookahead: float = 3.0              # m, the point on the path that is steered at
    # lane
    keep_left: float = 1.75             # m from the left road edge to the middle of the vehicle
    corridor: float = 1.1               # m each side of the path that must be free (a little wider than the safety gate's 0.9)
    # people
    person_stop_gap: float = 7.0        # m between the front bumper and a person in the way
    person_side: float = 1.5            # m: a person this close to the path AND walking towards it counts as in the way
    resume_gap: float = 2.0             # m of extra room needed before driving on after a stop
    resume_delay: float = 2.0           # s the way must stay clear before driving on
    # other vehicles
    vehicle_stop_gap: float = 7.0       # m behind a standing vehicle, at least (more when it is wide: room to pull out)
    follow_gap: float = 6.0             # m behind a moving vehicle, plus ...
    follow_time_gap: float = 2.0        # ... this many seconds of our own speed
    moving_speed: float = 0.3           # m/s: slower than this counts as standing
    static_time: float = 8.0            # s a vehicle must stand before it may be passed
    # passing a standing vehicle on the right
    allow_passing: bool = True
    pass_clearance: float = 0.6         # m between our side and the vehicle
    kerb_clearance: float = 0.4         # m between our other side and the right road edge
    pass_clear_time: float = 3.0        # s the right side must be seen empty
    pass_room_after: float = 20.0       # m of straight road needed beyond the vehicle
    pass_margin: float = 2.0            # m our back end must be past its (estimated) front before moving back
    pass_join: float = 12.0             # m: another standing vehicle this close behind the first is passed in one go
    cross_tolerance: float = 0.1        # m our right side may go past the road middle line and still count as "inside our lane"
    abort_range: float = 15.0           # m ahead: something new this close in the oncoming lane while we are still behind the vehicle -> go back
    abort_margin: float = 0.8           # m sideways: how close to our passing strip something must be to count as a threat
    require_rear_clear: bool = False    # True: crossing the middle line needs rear_clear == True. False: it is done when
                                        # the rear is unknown (no rear sensor yet), but never when it is False (something seen behind)
    shift_rate: float = 0.35            # m sideways for every metre forward, normally
    max_shift_rate: float = 0.5         # the most the vehicle can do (3 m turning circle); needed when close behind
    # prediction and collision risk (risk_core.py): where the objects will be in the next seconds
    use_risk: bool = True               # False = only the rules below (position now), as before 15 Dec
    risk: RiskConfig = field(default_factory=RiskConfig)
    # the path chooser (planner "paths", path_chooser.py): many candidate paths, throw away the unsafe, take the cheapest
    planner: str = "rules"              # "rules" = the rule list above; "paths" = path_chooser.py (a few principles, any situation)
    chooser: ChooserConfig = field(default_factory=ChooserConfig)
    choose_every: float = 0.1           # s between two choices (the last one is steered in between)
    stuck_time: float = 20.0            # s standing still with no safe way before the state is STUCK (a human decides)
    override_time: float = 60.0         # s a human's "pass" lasts
    override_relax: float = 0.6         # clearances x this while a human's "pass" lasts (never below 0.5 m sideways)
    sight: float = 12.0                 # m the camera sees ahead (reliably about 12-15 m): crossing needs the other lane seen empty
    memory_gap: float = 8.0             # m: an object that drops out of the picture this close ahead / beside us is remembered
    # faults
    off_route: float = 1.2              # m away from the planned line -> stop
    live_off_lane: float = 2.0          # live road: m away from the lane middle -> stop (and drive on when back)
    road_timeout: float = 1.0           # live road: s without a good lane -> stop
    pose_timeout: float = 0.5           # s without a position -> stop
    objects_timeout: float = 0.6        # s without a camera result -> stop
    sensor_range: float = 15.0          # m the camera measures distance


# ============================================================================================ the route
class Route:
    """A line along the roads from start to end: straight pieces joined by round corners.

    Normally the line is the MIDDLE of the road: the left kerb is road_width / 2 to its left. If the points
    were recorded while driving in the left lane, give left_edge = the distance from that line to the left
    kerb (the keep_left distance): the vehicle then drives exactly on the recorded line."""

    def __init__(self, corners, road_width=6.8, corner_radius=6.0, step=0.25, left_edge=None):
        pts = [np.asarray(c, dtype=float) for c in corners]
        pts = [p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 0.05]
        if len(pts) < 2:
            raise ValueError("a route needs at least two different points")
        self.road_width, self.step = float(road_width), step
        self.left_edge = self.road_width / 2 if left_edge is None else float(left_edge)     # d of the left kerb
        self.right_edge = self.left_edge - self.road_width                                  # d of the right kerb
        out = [pts[0]]
        for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
            u1, u2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
            cross = u1[0] * u2[1] - u1[1] * u2[0]
            angle = math.acos(max(-1.0, min(1.0, float(u1 @ u2))))
            if angle < 1e-3:
                continue
            # the round corner must fit into the two pieces of road it joins (points close together: smaller radius)
            room = 0.45 * min(np.linalg.norm(b - a), np.linalg.norm(c - b))
            radius = min(corner_radius, room / math.tan(angle / 2))
            t = radius * math.tan(angle / 2)
            p_in = b - u1 * t
            side = 1.0 if cross > 0 else -1.0                     # +1 = left turn
            centre = p_in + side * radius * np.array([-u1[1], u1[0]])
            a0 = math.atan2(p_in[1] - centre[1], p_in[0] - centre[0])
            self._line(out, p_in)
            n = max(2, int(radius * angle / step))
            for k in range(1, n + 1):
                th = a0 + side * angle * k / n
                out.append(centre + radius * np.array([math.cos(th), math.sin(th)]))
        self._line(out, pts[-1])
        self._set_line(np.array(out))

    live = False                    # True: a road seen by the camera just now (LiveRoute), not a recorded route

    def _set_line(self, xy, s0=0.0, bend=0.02):
        """Everything that is worked out from the line itself: arc length (starting at s0), heading, turns."""
        # Keep each coordinate contiguous for repeated interpolation and projection.
        self.xy = np.asfortranarray(xy, dtype=float)
        seg = np.diff(self.xy, axis=0)
        self.s = s0 + np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        self.length = float(self.s[-1])
        head = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        self.heading = np.concatenate([head, head[-1:]])
        self.curvature = np.gradient(self.heading, self.s)
        self.turns = []                                           # (s where it starts, s where it ends, "left"/"right")
        bent = np.abs(self.curvature) > bend
        i = 0
        while i < len(bent):
            if bent[i]:
                j = i
                while j + 1 < len(bent) and bent[j + 1]:
                    j += 1
                self.turns.append((float(self.s[i]), float(self.s[j]), "left" if self.curvature[(i + j) // 2] > 0 else "right"))
                i = j + 1
            else:
                i += 1

    def _line(self, out, end):
        start = out[-1]
        n = max(1, int(np.linalg.norm(end - start) / self.step))
        for k in range(1, n + 1):
            out.append(start + (end - start) * k / n)

    def at(self, s):
        """(x, y, heading) of the middle line at s."""
        s = min(max(s, float(self.s[0])), self.length)
        return (float(np.interp(s, self.s, self.xy[:, 0])), float(np.interp(s, self.s, self.xy[:, 1])),
                float(np.interp(s, self.s, self.heading)))

    def point(self, s, d):
        """Map position of the point d metres left of the middle line at s."""
        x, y, h = self.at(s)
        return x - d * math.sin(h), y + d * math.cos(h)

    def locate(self, x, y, near_s=None, window=25.0):
        """(s, d) of a map position. near_s = where it is expected, so that another road nearby is not picked."""
        if near_s is None:
            lo, hi = 0, len(self.s)
        else:
            lo = int(self.s.searchsorted(near_s - window))
            hi = max(lo + 2, int(self.s.searchsorted(near_s + window)))
        dx, dy = x - self.xy[lo:hi, 0], y - self.xy[lo:hi, 1]
        local = int((dx * dx + dy * dy).argmin())
        i = lo + local
        h = self.heading[i]
        ox, oy = dx[local], dy[local]
        along = ox * math.cos(h) + oy * math.sin(h)
        return float(self.s[i] + along), float(-ox * math.sin(h) + oy * math.cos(h))

    def turn_after(self, s):
        """The next turn that starts after s, or None."""
        for t in self.turns:
            if t[0] > s:
                return t
        return None

    def in_turn(self, s, before=0.0, after=0.0):
        return any(t[0] - before <= s <= t[1] + after for t in self.turns)


def load_route(path, names=None, line=None, road_width=None, keep_left=1.75, corner_radius=None):
    """Read a route from a file.

    *.json  : {"points": [[x, y], ...], "line": "road_middle" | "left_lane", "road_width": 6.8, "corner_radius": 6.0}
    *.yaml  : the map's waypoint file as used by mission.py: {A: {x: .., y: ..}, B: ...}; names = the order to
              drive them in, e.g. ["A", "B", "C"] (default: the order in the file).
    line    : what the points lie on. "road_middle", or "left_lane" = the line the vehicle itself should drive on
              (the default for a waypoint file, because that is the safer guess when nobody has said)."""
    if str(path).endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        points = data["points"]
        line = line or data.get("line", "road_middle")
        road_width = road_width or data.get("road_width", 6.8)
        corner_radius = corner_radius or data.get("corner_radius", 6.0)
    else:
        import yaml
        with open(path) as f:
            wps = yaml.safe_load(f)
        names = list(names) if names else list(wps)
        missing = [n for n in names if n not in wps]
        if missing:
            raise ValueError(f"waypoints {missing} are not in {path} (it has {list(wps)})")
        points = [(float(wps[n]["x"]), float(wps[n]["y"])) for n in names]
        line, road_width, corner_radius = line or "left_lane", road_width or 6.8, corner_radius or 6.0
    if line not in ("road_middle", "left_lane"):
        raise ValueError(f'line must be "road_middle" or "left_lane", not {line!r}')
    return Route(points, road_width, corner_radius, left_edge=None if line == "road_middle" else keep_left)


# ============================================================================================ the road seen live
class LiveRoute(Route):
    """The road ahead as the camera sees it right now: the middle of OUR lane (the line to drive on), in the
    frame of the position source (odometry). s counts the metres driven since the start, so a standing object
    keeps its s while the vehicle moves. `valid_time` = when the lane was last seen; the line ends where the
    camera stops seeing the road, so the vehicle slows to a stop there if the lane is lost."""
    live = True

    def __init__(self, xy, s0, road_width, left_edge, valid_time, bend=0.03):
        self.road_width, self.step = float(road_width), 0.5
        self.left_edge = float(left_edge)                       # d of the left kerb: the line is the lane middle
        self.right_edge = self.left_edge - self.road_width
        self.valid_time = valid_time
        self._set_line(xy, s0, bend)


@dataclass
class LaneShape:
    """The lane estimate as LiveRoad needs it: right(fwd) = c0 + c1*fwd + c2*fwd^2 in the camera's ground frame
    (metres right of the camera, fwd metres ahead of it), trusted from z_min to z_max. Same numbers as
    lane_utils.LaneEstimate, and as the 8 numbers perception_node.py publishes on /lane/estimate."""
    valid: bool = False
    confidence: float = 0.0
    coef: tuple = (0.0, 0.0, 0.0)
    z_min: float = 0.0
    z_max: float = 0.0

    def right_at(self, fwd):
        c0, c1, c2 = self.coef
        return c0 + c1 * fwd + c2 * fwd * fwd


class LiveRoad:
    """Builds the LiveRoute from the lane estimate (scripts/lane_utils.LaneEstimate, or anything with
    .valid .confidence .z_min .z_max and .right_at(fwd)).

        live = LiveRoad()
        route = live.update(now, pose, estimate, road_width)     # None until the first good lane
        planner.route = route                                    # then planner.update(...) as usual

    pose = (x, y, yaw) of the rear axle in any steady frame (the ZED odometry; no map needed).
    Without a good lane the last road is kept where it is: the vehicle drives to its end and stops."""

    def __init__(self, cam_x=1.85, cam_y=0.0, keep_left=1.75, default_width=6.8, reach=14.0, step=0.5,
                 min_confidence=0.25, bend=0.03):
        self.cam_x, self.cam_y, self.keep_left = cam_x, cam_y, keep_left
        self.default_width, self.reach, self.step = default_width, reach, step
        self.min_confidence, self.bend = min_confidence, bend
        self.route, self.s_v, self.last_pose = None, 0.0, None

    def update(self, now, pose, est, road_width=None):
        if pose is None:
            return self.route
        if self.last_pose is not None:                          # metres driven along the vehicle's own heading
            dx, dy = pose[0] - self.last_pose[0], pose[1] - self.last_pose[1]
            self.s_v += dx * math.cos(pose[2]) + dy * math.sin(pose[2])      # signed: noise cancels, backing up counts back
        self.last_pose = pose
        if est is None or not est.valid or est.confidence < self.min_confidence:
            return self.route
        z_end = min(est.z_max, self.reach - self.cam_x)
        fwd = np.arange(-self.cam_x, z_end + 1e-6, self.step)
        if len(fwd) < 4:
            return self.route
        x = fwd + self.cam_x
        y = self.cam_y - np.array([est.right_at(f) for f in fwd])
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 14.0:
            return self.route                                   # nonsense from the lane fit: keep the last road
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        xy = np.stack([pose[0] + c * x - s_ * y, pose[1] + s_ * x + c * y], axis=1)
        width = min(14.0, max(3.0, float(road_width or self.default_width)))
        self.route = LiveRoute(xy, self.s_v, width, min(self.keep_left, width / 2), now, self.bend)
        return self.route


# ============================================================================================ tracking
class Track:
    """One object followed over time, in road coordinates."""

    def __init__(self, tid, cls, now):
        self.id, self.cls, self.living = tid, cls, cls in LIVING
        self.hist = deque(maxlen=40)        # (time, s of its nearest face, d of its right side, d of its left side)
        self.first = self.last = now
        self.s = self.d_min = self.d_max = 0.0
        self.v_s = self.v_d = None          # m/s along and across the road; None = not known yet
        self.static_since = None
        self.keep = False                   # the vehicle being passed: remembered although it cannot be seen beside us
        self.length = None                  # m along the road when a sensor measured it (none does now: camera only)

    def add(self, now, s, d_min, d_max, moving_speed, length=None):
        if length is not None:
            self.length = length if self.length is None else 0.6 * self.length + 0.4 * length
        k = 1.0 if not self.hist else 0.4
        self.s = s if not self.hist else self.s + 0.6 * (s - self.s)
        self.d_min += k * (d_min - self.d_min)
        self.d_max += k * (d_max - self.d_max)
        self.hist.append((now, s, d_min, d_max))
        self.last = now
        recent = [h for h in self.hist if now - h[0] <= 2.0]
        if len(recent) >= 8 and recent[-1][0] - recent[0][0] >= 1.2:
            t = np.array([h[0] for h in recent]) - now
            self.v_s = float(np.polyfit(t, [h[1] for h in recent], 1)[0])
            self.v_d = float(np.polyfit(t, [(h[2] + h[3]) / 2 for h in recent], 1)[0])
            if abs(self.v_s) < moving_speed and abs(self.v_d) < moving_speed:
                if self.static_since is None:
                    self.static_since = now
            else:
                self.static_since = None

    def static_for(self, now):
        return 0.0 if self.static_since is None else now - self.static_since

    @property
    def d_mid(self):
        return (self.d_min + self.d_max) / 2


class Tracker:
    def __init__(self, cfg):
        self.cfg, self.tracks, self.next_id = cfg, [], 1

    def update(self, detections, now):
        """detections: list of (cls, s, d_min, d_max) or (cls, s, d_min, d_max, length)."""
        free = list(self.tracks)
        for cls, s, d_min, d_max, *extra in sorted(detections, key=lambda x: x[1]):
            best, cost = None, 1e9
            for tr in free:
                if tr.living != (cls in LIVING):
                    continue
                expected = tr.s + (tr.v_s or 0.0) * (now - tr.last)
                ds, dd = abs(s - expected), abs((d_min + d_max) / 2 - tr.d_mid)
                if ds < 2.5 and dd < 1.5 and ds + dd < cost:
                    best, cost = tr, ds + dd
            if best is None:
                best = Track(self.next_id, cls, now)
                self.next_id += 1
                self.tracks.append(best)
            else:
                free.remove(best)
            best.add(now, s, d_min, d_max, self.cfg.moving_speed, extra[0] if extra else None)
        self.tracks = [t for t in self.tracks if t.keep or now - t.last <= 1.0]


# ============================================================================================ the planner
class BehaviourPlanner:
    def __init__(self, route, cfg=None):
        self.route, self.cfg = route, cfg or BehaviourConfig()
        self.tracker = Tracker(self.cfg)
        # middle of our lane, m left of the route line (a live road IS the lane middle; no road yet: same)
        self.lane_d = 0.0 if route is None or route.live else route.left_edge - self.cfg.keep_left
        self.d_ref = self.d_goal = self.d_from = self.lane_d     # d_from: where the present sideways move started
        self.go, self.arrived, self.fault = False, False, ""
        self.state, self.reason = "IDLE", "waiting for the start"
        self.mode = "LANE"                  # LANE | PASS_OUT | PASS_ALONG | PASS_RETURN
        self.target = None                  # the vehicle(s) being passed: {"back", "end", "d_min", "tracks"}
        self.s, self.d, self.heading_error = 0.0, self.lane_d, 0.0
        self.pose, self.t_pose, self.t_objects, self.t_last = None, None, None, None
        self.cmd_speed = 0.0
        self.waiting, self.t_blocked, self.pass_ok_since, self.wait_reason = False, -1e9, None, ""
        self.rate, self.t_moving, self.stuck = self.cfg.shift_rate, None, False     # sideways rate in use; last time it moved
        self.beside_until = -1e9                                # drive slowly until the rear axle is past this s
        self.events, self._pending = [], None
        self.rear_clear = None              # see update()
        self.risk = None                    # last risk_core.RiskResult (None when switched off or while passing)
        self.no_route = "waiting for the first lane"      # what STOP_NO_ROAD says while there is no route at all
        # planner "paths"
        self.mem, self.choice, self.t_choice = ChooserMemory(), None, -1e9
        self.t_wait = self.t_stand = 0.0    # s the choice has been "stand still" / s standing with no way on
        self.waiting_p, self.free_since, self.t_nonmove = False, None, 0.0
        self.t_oncoming = -1e9              # last time something was seen in the other half of the road
        self.override_until = -1e9          # a human said "pass" until this time
        self.stuck_reported = False
        self.chooser_ms = 0.0

    def set_route(self, route):
        """A new route (navigator.py: a new destination, or a re-plan). None = no route: stand still.
        Everything that was measured along the old line is forgotten; start / stop (self.go) is kept."""
        self.route = route
        self.lane_d = 0.0 if route is None or route.live else route.left_edge - self.cfg.keep_left
        self.d_ref = self.d_goal = self.d_from = self.lane_d
        self.s, self.d, self.heading_error = 0.0, self.lane_d, 0.0
        self.t_pose = None                  # the next position is looked for along the whole new line
        self.arrived, self.fault = False, ""
        self.mode, self.target = "LANE", None
        self.tracker = Tracker(self.cfg)
        self.waiting, self.pass_ok_since, self.beside_until = False, None, -1e9
        self.mem, self.choice, self.t_choice = ChooserMemory(), None, -1e9
        self.t_wait = self.t_stand = 0.0
        self.waiting_p, self.free_since = False, None

    # ------------------------------------------------------------------ small helpers
    def start(self):
        self.go, self.fault, self.stuck, self.t_moving = True, "", False, None

    def stop(self):
        self.go = False

    def _set(self, state, reason):
        if (state, reason) != (self.state, self.reason):
            if state != self.state:
                self.events.append(f"{state}: {reason}")
            self.state, self.reason = state, reason

    def _soft(self, state, reason, now):
        """For the everyday states: change only when the new one has lasted 0.4 s, so the display does not flicker."""
        if state == self.state or self.state not in ("DRIVE", "SLOWING", "FOLLOW", "TURN"):
            self._pending = None
            self._set(state, reason)
        elif self._pending is None or self._pending[0] != state:
            self._pending = (state, now)
        elif now - self._pending[1] >= 0.4:
            self._pending = None
            self._set(state, reason)

    def _to_road(self, obj):
        """Camera object (vehicle frame) -> (cls, s, d of right side, d of left side)."""
        x0, y0, yaw = self.pose
        c, s_ = math.cos(yaw), math.sin(yaw)
        ends = []
        for y in (obj["y_right"], obj["y_left"]):
            mx, my = x0 + c * obj["x"] - s_ * y, y0 + s_ * obj["x"] + c * y
            ends.append(self.route.locate(mx, my, self.s + obj["x"]))
        det = (obj["cls"], min(ends[0][0], ends[1][0]), min(ends[0][1], ends[1][1]), max(ends[0][1], ends[1][1]))
        return det

    def _standoff(self, tr):
        """How far behind a standing vehicle to stop: far enough to move over to its right at the normal rate."""
        cfg = self.cfg
        shift = max(0.0, self.lane_d - self._pass_line(tr.d_min)[0])
        return min(12.0, max(cfg.vehicle_stop_gap, 2.5 + shift / cfg.shift_rate))

    def _pass_line(self, d_min):
        """Where our middle must be to pass something whose right side is at d_min, and the room there is."""
        cfg = self.cfg
        free = d_min - self.route.right_edge
        need = 2 * cfg.half_width + cfg.pass_clearance + cfg.kerb_clearance
        return d_min - cfg.pass_clearance - cfg.half_width, free, need

    def _cross_depth(self, d_pass):
        """How far (m) our right side goes past the road's middle line when our middle is at d_pass; 0 or less = we
        stay inside our own lane and the other lane is not used."""
        middle = self.route.left_edge - self.route.road_width / 2
        return middle - (d_pass - self.cfg.half_width)

    # ------------------------------------------------------------------ one step
    def update(self, now, pose, speed, objects, rear_clear=None):
        """Returns (speed command m/s, front wheel angle rad).
        rear_clear: None = nobody checks behind us (no rear sensor), True = nothing coming from behind, False = something is."""
        cfg, route = self.cfg, self.route
        self.rear_clear = rear_clear
        dt = 0.05 if self.t_last is None else max(1e-3, min(0.5, now - self.t_last))
        self.t_last = now
        if route is None:                                       # live road: the first lane has not been seen yet
            return self._halt("STOP_NO_ROAD", self.no_route, dt)
        s_before = self.s
        if pose is not None:
            self.s, self.d = route.locate(pose[0], pose[1], None if self.t_pose is None else self.s)
            self.pose, self.t_pose = pose, now
            err = pose[2] - route.at(self.s)[2]
            self.heading_error = math.atan2(math.sin(err), math.cos(err))
        if objects is not None and self.pose is not None:
            self.tracker.update([self._to_road(o) for o in objects], now)
            self.t_objects = now

        # ---- rule 1: things that mean "do not drive at all"
        if self.t_pose is None or now - self.t_pose > cfg.pose_timeout:
            return self._halt("STOP_NO_POSITION", "no position from the localization", dt)
        if self.t_objects is None or now - self.t_objects > cfg.objects_timeout:
            return self._halt("STOP_NO_CAMERA", "no result from the camera", dt)
        if not self.go:
            if self.fault:
                return self._halt("STOP_OFF_ROUTE", self.fault, dt)
            return self._halt("IDLE", "waiting for the start", dt)
        live = route.live
        if live and now - route.valid_time > cfg.road_timeout:
            return self._halt("STOP_NO_ROAD", f"no lane seen for {now - route.valid_time:.1f} s", dt)
        if cfg.planner == "paths":                              # any place on the road is allowed: only "off the road" is a fault
            away = max(self.d - (route.left_edge + 0.5), (route.right_edge - 0.5) - self.d, 0.0)
        else:
            if abs(self.d - self.d_goal) < 0.3:
                self.d_from = self.d_goal                       # the sideways move is finished
            low, high = min(self.d_from, self.d_goal), max(self.d_from, self.d_goal)
            away = max(low - self.d, self.d - high, 0.0)        # while moving over, anywhere between the two lines is fine
        if live:                                                # the line is the lane itself: a big error is a bad lane, not a fault
            if away > cfg.live_off_lane or abs(self.heading_error) > math.radians(60):
                return self._halt("STOP_OFF_LANE", f"far from the lane middle: {away:.1f} m, {math.degrees(self.heading_error):+.0f} deg", dt)
            if self.s >= route.length - 0.5:
                return self._halt("STOP_NO_ROAD", "no road ahead", dt)
        elif away > cfg.off_route or abs(self.heading_error) > math.radians(50):
            self.go = False
            self.fault = f"off the route: {away:.1f} m sideways, {math.degrees(self.heading_error):+.0f} deg"
            return self._halt("STOP_OFF_ROUTE", self.fault, dt)
        elif self.arrived or self.s >= route.length or (self.s >= route.length - 0.5 and speed < 0.05):
            self.arrived = True
            return self._halt("ARRIVED", "end of the route", dt)

        if cfg.planner == "paths":
            return self._update_paths(now, speed, dt, live, rear_clear)

        # ---- the sideways position moves only as the vehicle moves forward
        sideways = self.rate * max(0.0, self.s - s_before)
        self.d_ref += max(-sideways, min(sideways, self.d_goal - self.d_ref))

        # ---- collect everything that limits the speed: (speed allowed now, kind, text)
        limits = [(cfg.cruise_speed, "drive", "keeping left")]

        def stop_in(dist, kind, text):                          # must stand still `dist` metres from here
            limits.append((math.sqrt(2 * cfg.decel * dist) if dist > 0.01 else 0.0, kind, text))

        def slow_in(dist, v, kind, text):                       # must be no faster than v in `dist` metres
            limits.append((math.sqrt(v * v + 2 * cfg.decel * max(0.0, dist)), kind, text))

        stop_in(route.length - 0.2 - self.s, "end", "no road ahead" if live else "stopping at the end of the route")
        for s0, s1, side in route.turns:
            if self.s < s0:
                slow_in(s0 - self.s, cfg.turn_speed, "turn", f"slowing for the {side} turn")
            elif self.s <= s1 + 1.0:
                limits.append((cfg.turn_speed, "turn", f"{side} turn"))
        if self.mode != "LANE":
            limits.append((cfg.pass_speed, "pass", "passing"))
        if self.s < self.beside_until:                          # the camera no longer sees a person who is beside us
            limits.append((cfg.beside_person_speed, "beside", "passing somebody beside the path"))

        front = self.s + cfg.front
        passing = self.mode != "LANE"
        width = (cfg.half_width + cfg.pass_clearance - 0.2) if passing else cfg.corridor
        lo = min(self.d, self.d_ref, self.d_goal) - width
        hi = max(self.d, self.d_ref, self.d_goal) + width
        if self.mode == "PASS_ALONG":
            hi = self.d_goal + width                            # beside the passed vehicle: only our own strip counts
        candidate, nearest_object, following = None, 1e9, ""
        for tr in self.tracker.tracks:
            gap = tr.s - front
            if gap < -1.0:
                continue                                        # beside or behind us
            if passing and tr.id in self.target["tracks"]:
                continue
            overlap = tr.d_max > lo and tr.d_min < hi
            side_gap = 0.0 if overlap else (tr.d_min - hi if tr.d_min >= hi else lo - tr.d_max)
            if tr.living:
                towards = tr.v_d is not None and ((tr.d_min >= hi and tr.v_d < -0.2) or (tr.d_max <= lo and tr.v_d > 0.2))
                if overlap or (towards and side_gap < cfg.person_side):
                    stop_in(gap - cfg.person_stop_gap, "person", f"{tr.cls} ahead")
                    nearest_object = min(nearest_object, gap - cfg.person_stop_gap)
                elif side_gap < 1.0 and gap < 10.0:
                    limits.append((cfg.beside_person_speed, "beside", f"{tr.cls} beside the path"))
                    self.beside_until = max(self.beside_until, tr.s + cfg.rear + 1.0)
                continue
            if passing and self._join(tr):
                continue                                        # another standing vehicle right after the first
            if not overlap:
                continue
            if tr.v_s is not None and tr.v_s > cfg.moving_speed:
                want = cfg.follow_gap + cfg.follow_time_gap * speed
                limits.append((max(0.0, tr.v_s + 0.5 * (gap - want)), "follow", f"following a {tr.cls}"))
                following = f"following a {tr.cls}"
                stop_in(gap - 4.0, "follow", f"following a {tr.cls}")
            elif tr.v_s is not None and tr.v_s < -cfg.moving_speed:
                stop_in(0.0, "oncoming", f"{tr.cls} coming towards us in our path")
                nearest_object = min(nearest_object, 0.0)
            else:
                stop_in(gap - self._standoff(tr), "vehicle", f"{tr.cls} standing ahead")
                nearest_object = min(nearest_object, gap - self._standoff(tr))
                if candidate is None or tr.s < candidate.s:
                    candidate = tr

        # ---- prediction: will we meet somebody in the next seconds? (people walking in, vehicles cutting in or coming)
        if cfg.use_risk and not passing:
            objs = []
            for tr in self.tracker.tracks:
                if now - tr.last > 0.5:
                    continue                                    # not seen just now: no prediction from old data
                objs.append({"id": tr.id, "cls": tr.cls, "living": tr.living, "gap": tr.s - front,
                             "length": 0.6 if tr.living else LENGTH.get(tr.cls, DEFAULT_LENGTH),
                             "y_min": tr.d_min - self.d_ref, "y_max": tr.d_max - self.d_ref, "u": tr.v_s, "w": tr.v_d})
            self.risk = assess_risk(speed, objs, cfg.cruise_speed, cfg.risk)
            for it in self.risk.items:
                if it["level"] in ("slow", "stop"):
                    limits.append((it["limit"], "risk", f"{it['cls']} #{it['id']}: {it['why']}"))
        else:
            self.risk = None

        # ---- passing a standing vehicle
        if self.mode == "LANE":
            self._consider_passing(candidate, front, speed, now, limits)
            if self.mode != "LANE":                             # the pass has just started: that vehicle no longer stops us
                limits = [x for x in limits if x[1] != "vehicle"] + [(0.0, "pass", "starting to pass")]
                nearest_object = 1e9
        else:
            self._continue_passing(front, limits, stop_in, speed, now)

        # ---- after a stop for somebody: wait until the way has been clear for a while
        if nearest_object < 0.05:
            self.waiting = True
        if self.waiting:
            if nearest_object < cfg.resume_gap:
                self.t_blocked = now
            if now - self.t_blocked >= cfg.resume_delay:
                self.waiting = False
            else:
                limits.append((0.0, "wait", "waiting until the way is clear"))

        target, kind, text = min(limits, key=lambda x: x[0])
        if target <= 0.0 and kind == "wait":                    # say who we are waiting for
            kind, text = next(((k, t) for v, k, t in sorted(limits, key=lambda x: x[0]) if k in ("person", "vehicle", "oncoming")),
                              ("wait", text))
        self.cmd_speed = min(target, self.cmd_speed + cfg.accel * dt)

        if self.mode != "LANE":
            name = "PASS_STUCK" if kind == "stuck" else "PASS_WAIT" if target <= 0.0 and kind != "pass" else self.mode
            self._set(name, text if name in ("PASS_WAIT", "PASS_STUCK") else {"PASS_OUT": "moving to the right of the standing vehicle",
                      "PASS_ALONG": "driving past the standing vehicle", "PASS_RETURN": "moving back to the left lane"}[self.mode])
        elif kind in ("person", "vehicle", "oncoming"):
            if target <= 0.0 or self.waiting:
                self._set("WAIT_PERSON" if kind == "person" else "WAIT_VEHICLE",
                          self.wait_reason if kind == "vehicle" and self.wait_reason else f"{text}: waiting")
            else:
                self._soft("SLOWING", f"{text}: slowing down", now)
        elif kind == "risk":
            self._soft("SLOWING", text, now)
        elif kind == "wait":
            self._set(self.state if self.state.startswith("WAIT") else "WAIT_PERSON", text)
        elif kind == "turn":
            self._soft("TURN", text, now)
        elif kind == "follow" or following:
            self._soft("FOLLOW", following or text, now)
        else:
            self._soft("DRIVE", text, now)
        return self.cmd_speed, self.steer()

    def _halt(self, state, reason, dt):
        self._set(state, reason)
        self.cmd_speed = 0.0
        return 0.0, self.steer() if (self.pose is not None and self.route is not None) else 0.0

    # ------------------------------------------------------------------ passing
    def _consider_passing(self, tr, front, speed, now, limits):
        """In the lane, behind a standing vehicle: may we go round it on the right?"""
        cfg, route = self.cfg, self.route
        self.wait_reason = ""
        if tr is None:
            self.pass_ok_since = None
            return
        gap = tr.s - front
        why = ""
        length = LENGTH.get(tr.cls, DEFAULT_LENGTH)
        d_pass, free, need = self._pass_line(tr.d_min)
        nxt = route.turn_after(tr.s)
        if not cfg.allow_passing:
            why = f"{tr.cls} standing ahead: passing is switched off"
        elif speed > 0.05 or gap > self._standoff(tr) + 1.0:
            why = f"{tr.cls} standing ahead: stopping behind it"
        elif tr.static_for(now) < cfg.static_time:
            why = f"{tr.cls} standing ahead: waiting {cfg.static_time:.0f} s to be sure it is not just stopping"
        elif route.in_turn(self.s, before=2.0, after=5.0) or route.in_turn(tr.s, before=5.0, after=5.0) \
                or (nxt is not None and tr.s + length + cfg.pass_room_after > nxt[0]) \
                or tr.s + length + cfg.pass_room_after > route.length:
            why = f"{tr.cls} standing ahead: too close to a turn or the end to pass"
        elif free < need:
            why = f"{tr.cls} standing ahead: no room on the right ({free:.1f} m free, {need:.1f} m needed)"
        elif (self.lane_d - d_pass) / max(0.1, gap - 2.5) > cfg.max_shift_rate:
            why = f"{tr.cls} standing ahead: too close behind it to move over (cannot reverse)"
        else:
            crossing = self._cross_depth(d_pass) > cfg.cross_tolerance
            strip_right = d_pass - cfg.half_width - cfg.pass_clearance         # right edge of the strip we would use
            for other in self.tracker.tracks:
                if other is tr or other.s < self.s:
                    continue
                if not crossing and not other.living and other.d_max < strip_right:
                    continue                    # the pass stays in our own lane: what is in the other lane does not matter
                on_right = other.d_min < tr.d_min - 0.2 and other.d_max > route.right_edge - 1.0
                coming = (not other.living) and other.v_s is not None and other.v_s < -cfg.moving_speed
                if (other.living and other.d_min < tr.d_min + 1.5) or coming or (on_right and other.s < tr.s + length + cfg.pass_room_after):
                    why = f"{tr.cls} standing ahead: the right side is not clear ({other.cls})"
                    break
            if not why and crossing:
                if self.rear_clear is False:
                    why = f"{tr.cls} standing ahead: something is coming from behind, not crossing the middle line"
                elif self.rear_clear is None and cfg.require_rear_clear:
                    why = f"{tr.cls} standing ahead: the rear is not checked, not crossing the middle line"
        if why:
            self.pass_ok_since, self.wait_reason = None, why
            return
        if self.pass_ok_since is None:
            self.pass_ok_since = now
        if now - self.pass_ok_since < cfg.pass_clear_time:
            self.wait_reason = f"{tr.cls} standing ahead: checking that the right side stays clear"
            return
        tr.keep = True
        self.rate = max(cfg.shift_rate, (self.lane_d - d_pass) / max(0.1, gap - 2.5))
        cross = self._cross_depth(d_pass)
        self.target = {"back": tr.s, "end": tr.s + length, "d_min": tr.d_min, "tracks": {tr.id}, "cross": cross > cfg.cross_tolerance}
        self.mode, self.d_from, self.d_goal, self.pass_ok_since, self.waiting = "PASS_OUT", self.d_ref, d_pass, None, False
        if cross > cfg.cross_tolerance:
            self.events.append(f"passing a standing {tr.cls}: crossing the middle line by {cross:.2f} m, front clear, "
                               + ("rear clear" if self.rear_clear else "rear NOT CHECKED (no rear sensor)"))
        else:
            self.events.append(f"passing a standing {tr.cls} inside our own lane ({free:.1f} m free on the right)")

    def _join(self, tr):
        """While passing: a further standing vehicle in our lane just beyond the first one is passed in the same go."""
        cfg, tg = self.cfg, self.target
        if tr.id in tg["tracks"]:
            return True
        in_lane = tr.d_max > self.lane_d - cfg.corridor and tr.d_min < self.lane_d + cfg.corridor
        moving = tr.v_s is not None and abs(tr.v_s) > cfg.moving_speed
        if not in_lane or moving or tr.s > tg["end"] + cfg.pass_join or tr.s < tg["back"]:
            return False
        d_pass, free, need = self._pass_line(min(tg["d_min"], tr.d_min))
        end = tr.s + LENGTH.get(tr.cls, DEFAULT_LENGTH)
        nxt = self.route.turn_after(self.s)
        if free < need or (nxt is not None and end + 10.0 > nxt[0]) or end + 10.0 > self.route.length:
            return False                                        # cannot be passed as well: it stays an obstacle
        tr.keep = True
        tg["tracks"].add(tr.id)
        tg["end"], tg["d_min"] = max(tg["end"], end), min(tg["d_min"], tr.d_min)
        if self.mode != "PASS_RETURN":
            self.d_from, self.d_goal = self.d_ref, d_pass
        self.events.append(f"one more standing {tr.cls} right after it: passing both")
        return True

    def _threat(self, front):
        """While moving over to pass: something new in the strip we are about to use, or coming at us. '' = nothing."""
        cfg, tg = self.cfg, self.target
        lo = self.d_goal - cfg.half_width - cfg.abort_margin
        hi = self.lane_d + cfg.half_width
        for t in self.tracker.tracks:
            if t.id in tg["tracks"]:
                continue
            ahead = t.s - front
            if not (-1.0 < ahead < cfg.abort_range):
                continue
            in_strip = t.d_max > lo and t.d_min < hi
            coming = (not t.living) and t.v_s is not None and t.v_s < -cfg.moving_speed
            if t.living and in_strip:
                return f"a {t.cls} in the way"
            if not t.living and in_strip and t.d_max < self.lane_d - cfg.corridor:    # in the other lane (not another vehicle of ours)
                return f"a {t.cls} {'coming towards us' if coming else 'in the other lane'}"
        if self.rear_clear is False:
            return "something is coming from behind"
        return ""

    def _continue_passing(self, front, limits, stop_in, speed, now):
        cfg, tg = self.cfg, self.target
        if self.mode == "PASS_OUT" and tg.get("cross") and front < tg["back"] - 0.5:
            why = self._threat(front)
            if why:                                             # still behind the vehicle: go back into our lane, try again later
                self.mode, self.d_from, self.d_goal, self.rate = "PASS_RETURN", self.d_ref, self.lane_d, cfg.shift_rate
                self.pass_ok_since = None
                self.events.append(f"pass aborted, back to our lane: {why}")
                limits.append((cfg.pass_speed, "pass", "pass aborted"))
        if self.mode == "PASS_OUT":
            if self.d > self.d_goal + 0.25:                     # not far enough right yet: keep away from its back
                room = tg["back"] - front - 1.0
                held = speed < 0.02 and (room <= 0.05 or self.cmd_speed > 0.05)     # at the limit, or held by the safety gate
                if not held or self.t_moving is None:
                    self.t_moving = now
                if now - self.t_moving > 10.0:
                    self.stuck = True                           # stays until a person starts it again
                if self.stuck:
                    limits.append((0.0, "stuck", "cannot get round the standing vehicle from here: a person must help"))
                else:
                    stop_in(room, "pass", "moving to the right")
            else:
                self.mode = "PASS_ALONG"
        if self.mode != "PASS_OUT":
            self.t_moving = now
        if self.mode == "PASS_ALONG":
            back_end = self.s - cfg.rear
            lane_free = not any(
                t.id not in tg["tracks"] and t.d_max > self.lane_d - cfg.corridor and t.d_min < self.lane_d + cfg.corridor
                and -1.0 < t.s - front < 8.0 for t in self.tracker.tracks)
            if back_end > tg["end"] + cfg.pass_margin and lane_free:
                self.mode, self.d_from, self.d_goal, self.rate = "PASS_RETURN", self.d_ref, self.lane_d, cfg.shift_rate
        if self.mode == "PASS_RETURN" and abs(self.d - self.lane_d) < 0.25:
            for t in self.tracker.tracks:
                t.keep = False
            self.mode, self.target, self.rate = "LANE", None, cfg.shift_rate

    # ------------------------------------------------------------------ planner "paths"
    def assist(self, cmd, now):
        """A human's answer to STUCK (dashboard buttons): "wait" = keep waiting, "pass" = go on with smaller clearances and
        the other lane allowed (when seen empty) for override_time seconds, at pass_speed; "manual" = stop, the driver takes over."""
        if cmd == "wait":
            self.t_stand, self.stuck_reported = 0.0, False
            self.events.append("assist: keep waiting")
        elif cmd == "pass":
            self.override_until, self.t_stand, self.stuck_reported = now + self.cfg.override_time, 0.0, False
            self.events.append(f"assist: pass allowed for {self.cfg.override_time:.0f} s")
        elif cmd == "manual":
            self.go = False
            self.events.append("assist: the driver takes over")

    def _cross_ok(self, now, rear_clear, override):
        """May the path use the other half of the road? Only when it has been seen empty for a while."""
        cfg, route = self.cfg, self.route
        if override:
            return now - self.t_oncoming > 1.0
        if not cfg.allow_passing or rear_clear is False or (cfg.require_rear_clear and rear_clear is not True):
            return False
        if route.in_turn(self.s, before=20.0, after=2.0):
            return False
        return now - self.t_oncoming >= cfg.pass_clear_time

    def _chooser_objects(self, now):
        """The tracks as objects of path_chooser.choose(). An object that drops out of the picture beside / just in front
        of us (standing, or its speed not known) is remembered until we are past it."""
        cfg, route = self.cfg, self.route
        front = self.s + cfg.front
        middle = route.left_edge - route.road_width / 2
        out = []
        for tr in self.tracker.tracks:
            length = tr.length or (0.6 if tr.living else OBJECT_LENGTH.get(tr.cls, SMALL_THING))
            gap = tr.s - front
            slow = tr.v_s is None or abs(tr.v_s) <= cfg.moving_speed
            if not tr.keep and now - tr.last > 0.25 and len(tr.hist) >= 3 and slow and -4.0 < gap < cfg.memory_gap:
                tr.keep = True
            if tr.keep and tr.s + length < self.s - cfg.rear - 1.0:
                tr.keep = False                                     # behind us now
            if now - tr.last > 0.5 and not tr.keep:
                continue
            if tr.d_min < middle - 0.2 and gap < cfg.sight + 5.0 and tr.s + length > self.s - cfg.rear:
                self.t_oncoming = now                               # something is in the other half of the road
            # the first speed estimates of a new track are noisy (a standing person: -0.34 m/s): a young track needs
            # a bigger speed than an old one before it counts as moving
            thr = 0.5 if len(tr.hist) < 30 else cfg.moving_speed
            u = tr.v_s if tr.v_s is None or abs(tr.v_s) >= thr else 0.0
            w = tr.v_d if tr.v_d is None or abs(tr.v_d) >= thr else 0.0
            out.append({"id": tr.id, "cls": tr.cls, "living": tr.living, "s": tr.s, "length": length,
                        "d_min": tr.d_min, "d_max": tr.d_max, "u": u, "w": w})
        return out

    def _update_paths(self, now, speed, dt, live, rear_clear):
        cfg, route = self.cfg, self.route
        override = now < self.override_until
        # ---- what limits the speed whatever is around: the end of the route, turns
        limits = [(cfg.cruise_speed, "drive")]
        limits.append((math.sqrt(2 * cfg.decel * max(0.0, route.length - 0.2 - self.s)), "end"))
        for s0, s1, side in route.turns:
            if self.s < s0:
                limits.append((math.sqrt(cfg.turn_speed ** 2 + 2 * cfg.decel * (s0 - self.s)), "turn"))
            elif self.s <= s1 + 1.0:
                limits.append((cfg.turn_speed, "turn"))
        if override:
            limits.append((cfg.pass_speed, "pass"))
        cap, cap_kind = min(limits, key=lambda x: x[0])

        # ---- choose (at most every choose_every seconds; the chosen path is steered in between)
        objs = self._chooser_objects(now)
        if self.choice is None or now - self.t_choice >= cfg.choose_every:
            ego = {"s": self.s, "d": self.d, "v": speed, "lane_d": self.lane_d, "cap": cap,
                   "slope": math.tan(max(-1.2, min(1.2, self.heading_error)))}
            road = {"left_edge": route.left_edge, "right_edge": route.right_edge,
                    "middle": route.left_edge - route.road_width / 2, "sight": cfg.sight,
                    "cross_ok": self._cross_ok(now, rear_clear, override)}
            self.mem.t_wait = self.t_wait
            self.choice = choose_path(ego, objs, road, cfg.chooser, self.mem, cfg.risk,
                                      relax=cfg.override_relax if override else 1.0)
            self.t_choice, self.chooser_ms = now, self.choice.ms
        ch = self.choice
        self.risk, self.mode = None, "LANE"
        self.d_goal, self.d_ref, self.d_from = ch.d_target, ch.d_at(cfg.lookahead), self.lane_d

        # ---- standing still, patience, "a human must decide"
        moving = ch.ok and ch.v_target > 0.05
        if moving:
            self.t_wait = max(0.0, self.t_wait - 2.0 * dt)
            self.t_stand = 0.0
        else:
            self.t_wait += dt
            if speed < 0.15:
                self.t_stand += dt
        target = min(cap, ch.v_target) if ch.ok else 0.0
        # after a real stop (not a one-cycle hiccup of the choice): the way must stay free for resume_delay seconds
        self.t_nonmove = 0.0 if moving else self.t_nonmove + dt
        if not moving:
            if self.t_nonmove >= 1.0:
                self.waiting_p = True
            self.free_since = None
        elif self.waiting_p:
            self.free_since = now if self.free_since is None else self.free_since
            if now - self.free_since < cfg.resume_delay:
                target = 0.0
            else:
                self.waiting_p = False
        if target < self.cmd_speed:
            down = cfg.chooser.brake if (not ch.ok or target <= 0.05) else cfg.chooser.decel
            self.cmd_speed = max(target, self.cmd_speed - down * dt)
        else:
            self.cmd_speed = min(target, self.cmd_speed + cfg.accel * dt)

        # ---- say what is going on
        b = ch.blocker
        self.stuck = self.t_stand >= cfg.stuck_time
        if self.stuck:
            if not self.stuck_reported:
                self.stuck_reported = True
            self._set("STUCK", f"{ch.reason}: waiting {self.t_stand:.0f} s, a person must decide")
        elif not moving or target <= 0.05:
            self._set("WAIT_PERSON" if (b and b.get("living")) else "WAIT_VEHICLE", ch.reason or "waiting")
        elif ch.kind == "around":
            self._set("GO_ROUND", ch.reason + ("  (a person allowed it)" if override else ""))
        elif ch.kind == "follow":
            self._soft("FOLLOW", ch.reason, now)
        elif ch.kind == "slow":
            self._soft("SLOWING", ch.reason, now)
        elif cap_kind == "turn" and cap < cfg.cruise_speed - 0.05:
            self._soft("TURN", "slowing for the turn" if self.s < route.turns[0][0] else "turn", now)
        elif cap_kind == "end" and cap < cfg.cruise_speed - 0.05:
            self._soft("SLOWING", "stopping at the end of the route", now)
        else:
            self._soft("DRIVE", "keeping left", now)
        if self.stuck is False:
            self.stuck_reported = False
        return self.cmd_speed, self.steer()

    # ------------------------------------------------------------------ steering
    def steer(self):
        """Front wheel angle (rad, + = left) towards a point on the planned line a few metres ahead."""
        cfg = self.cfg
        x, y, yaw = self.pose
        s_t = min(self.s + cfg.lookahead, self.route.length + 2.0)
        if cfg.planner == "paths" and self.choice is not None:
            la = max(2.0, min(cfg.lookahead, 1.5 + 1.5 * self.cmd_speed))     # shorter at low speed: follows the curve closer
            s_t = min(self.s + la, self.route.length + 2.0)
            d_t = self.choice.d_at(self.s + la - self.choice.path_s0)
        else:
            d_t = self.d_ref + max(-self.rate * cfg.lookahead, min(self.rate * cfg.lookahead, self.d_goal - self.d_ref))
        if s_t > self.route.length:                             # past the end: keep going straight on
            ex, ey, eh = self.route.at(self.route.length)
            over = s_t - self.route.length
            tx, ty = ex - d_t * math.sin(eh) + over * math.cos(eh), ey + d_t * math.cos(eh) + over * math.sin(eh)
        else:
            tx, ty = self.route.point(s_t, d_t)
        dx, dy = tx - x, ty - y
        lx, ly = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        dist2 = lx * lx + ly * ly
        if dist2 < 0.25:
            return 0.0
        limit = math.radians(cfg.max_steer_deg)
        return max(-limit, min(limit, math.atan2(2.0 * cfg.wheelbase * ly, dist2)))
