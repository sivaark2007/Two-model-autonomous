"""risk_core.py - where will the objects be in the next seconds, will we meet them, and how fast may we drive?

No ROS and no frame of its own: the caller gives everything relative to OUR PATH (so it works in road coordinates
in behaviour_core.py and in vehicle coordinates in perception_node.py).

    result = assess(ego_speed, objects, v_max, cfg)
    result.limit      # m/s: the speed that is safe to drive (v_max = nothing in the way)
    result.level      # "clear" | "caution" | "slow" | "stop"
    result.items      # one entry per object that matters: id, cls, level, ttc, limit, why

An object is a dict (all distances in metres, all speeds in m/s, left is positive):
    id, cls, living (bool)
    gap      distance from our front bumper to the NEAR face of the object, along the path (negative = already beside us)
    length   how far the object reaches along the path (a person 0.6, a car 4.6)
    y_min, y_max   its right and left side, measured from the middle of our path
    u        its speed along the path over the ground (+ = away from us, - = coming at us), None = not known
    w        its speed sideways (+ = to the left), None = not known

How:
  1. Prediction. Each object moves on in a straight line at its measured speed. Speeds below 0.3 m/s are noise: the object
     stands. The unknown grows with time: the object may go anywhere inside a box that gets wider by `spread` m/s
     (walking people 0.5, standing people 0.3, other things 0.15; 1.0 for a person whose speed is not known yet), but never
     wider than a limit (0.8 m for a walking person, 0.4 m for one who stands, 1.2 m when the speed is unknown). A person who stands 2 m beside the path is not a threat,
     one who walks towards it is.
  2. Our path. We keep the speed v for the horizon (4 s). The strip is our width plus a margin; the body is `ego_length` long.
  3. Meeting. The first moment when the body and the object's box overlap, both along and across the path = the time to
     collision `ttc`.
  4. Speed limit. Try speeds from v_max downwards. A speed is acceptable when we do NOT meet the object, or when we meet it
     later than we need to stop: reaction time + v / decel + `margin` seconds. The highest acceptable speed is the limit.
     If even standing still is not acceptable (something is already in us or steps in at once) the limit is 0.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RiskConfig:
    horizon: float = 6.0            # s looked ahead
    dt: float = 0.1
    decel: float = 0.8              # m/s2 braking that can be counted on
    react: float = 0.5              # s from the decision to the brakes working
    margin: float = 1.0             # s that must be left over when we would have stopped
    ego_half_width: float = 0.9     # m each side of the path: the vehicle (0.49) plus a margin
    ego_length: float = 2.9         # m: front bumper 2.4 + back 0.5 from the rear axle
    noise_speed: float = 0.3        # m/s: slower measured speeds count as standing
    max_speed_known: float = 8.0    # m/s: faster than this is a measuring glitch, taken as not known
    spread_living: float = 0.5      # m/s: how fast the unknown about a person's place grows
    spread_unknown: float = 1.0     # same, for a person whose speed is not known yet
    spread_thing: float = 0.15
    base: float = 0.2               # m: the unknown at time 0
    r_living: float = 0.8           # m: the most the unknown may grow to
    r_unknown: float = 1.2
    r_thing: float = 0.5
    spread_still: float = 0.3       # a person who stands still (speed known, near 0): may sway or take a step
    r_still: float = 0.4
    long_living: float = 0.5        # m/s: unknown along the path (a person may stop or hurry)
    long_thing: float = 0.1
    step: float = 0.1               # m/s: grid of the speeds tried
    stop_below: float = 0.2         # m/s: a limit below this is called "stop"
    range: float = 25.0             # m: objects further away than this are not looked at
    watch_time: float = 6.0         # s: a meeting later than this (at the speed v_max) is not even "caution"


@dataclass
class RiskResult:
    limit: float = 99.0
    level: str = "clear"
    items: list = field(default_factory=list)


def _known(x, cfg):
    if x is None or not np.isfinite(x) or abs(x) > cfg.max_speed_known:
        return None
    return 0.0 if abs(x) < cfg.noise_speed else float(x)


def _box(o, cfg):
    """(u, w, long_spread, side_spread, side_start, side_cap): how the object is expected to move and how unsure we are."""
    u, w = _known(o.get("u"), cfg), _known(o.get("w"), cfg)
    living = bool(o.get("living", False))
    unknown = living and (u is None or w is None)
    if living:
        if unknown:
            spread, cap = cfg.spread_unknown, cfg.r_unknown
        elif u == 0.0 and w == 0.0:
            spread, cap = cfg.spread_still, cfg.r_still
        else:
            spread, cap = cfg.spread_living, cfg.r_living
        lng = cfg.long_living
    else:
        spread, cap, lng = cfg.spread_thing, cfg.r_thing, cfg.long_thing
    return (u or 0.0), (w or 0.0), lng, spread, cap


def meeting_times(vs, o, cfg):
    """meeting_time() for several speeds at once (one numpy calculation): array of times, NaN = never."""
    t = np.arange(0.0, cfg.horizon + 1e-9, cfg.dt)
    u, w, lng, spread, cap = _box(o, cfg)
    r = np.minimum(cfg.base + spread * t, cap)                      # sideways unknown
    near = o["gap"] + u * t - np.minimum(lng * t, 1.0)             # near face along the path (it may come closer)
    far = o["gap"] + o.get("length", 1.0) + u * t + np.minimum(lng * t, 1.0)
    lo, hi = o["y_min"] + w * t - r, o["y_max"] + w * t + r
    across = (hi >= -cfg.ego_half_width) & (lo <= cfg.ego_half_width)
    front = np.asarray(vs, dtype=float)[:, None] * t[None, :]
    hit = (front >= near) & (front - cfg.ego_length <= far) & across
    first = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), t[first], np.nan)


def meeting_time(v, o, cfg):
    """First time (s) within the horizon when a body driving at speed v along the path overlaps the object, or None."""
    tc = meeting_times([v], o, cfg)[0]
    return None if np.isnan(tc) else float(tc)


def stop_time(v, cfg):
    """Time we need from now to be standing, plus the margin that must be left over."""
    return cfg.react + v / cfg.decel + cfg.margin


def object_limit(o, v_max, cfg):
    """(speed limit for this one object, time to collision at the speed v_ref, whether it threatens the path at v_max)."""
    # the fastest speed (from v_max down, in steps) at which we would not meet it before we could stop:
    # all speeds in one calculation (before: one meeting_time() per speed)
    vs = np.maximum(0.0, np.arange(v_max, -1e-9, -cfg.step).astype(float))
    first = 0.0
    if len(vs):
        tcs = meeting_times(vs, o, cfg)
        ok = np.isnan(tcs) | (tcs >= stop_time(vs, cfg))
        if ok.any():
            first = float(vs[int(ok.argmax())])
    return first, meeting_time(v_max, o, cfg)


def assess(ego_speed, objects, v_max, cfg=None):
    cfg = cfg or RiskConfig()
    v_max = max(0.0, float(v_max))
    v_ref = max(abs(float(ego_speed or 0.0)), 0.5)
    res = RiskResult(limit=99.0, level="clear")
    lim_all = v_max
    worst = "clear"
    order = {"clear": 0, "caution": 1, "slow": 2, "stop": 3}
    for o in objects:
        if o["gap"] > cfg.range or o["gap"] + o.get("length", 1.0) < -cfg.ego_length:
            continue                                               # too far, or already completely behind us
        lim, tc_max = object_limit(o, v_max, cfg)
        tc = meeting_time(v_ref, o, cfg)
        if lim >= v_max - 1e-6:
            level = "caution" if (tc_max is not None and tc_max <= cfg.watch_time) else "clear"
        else:
            level = "stop" if lim < cfg.stop_below else "slow"
        if level == "clear":
            continue
        why = {"caution": "its path may cross ours, but there is time",
               "slow": "we would meet it in %.1f s: slow to %.1f m/s" % (tc if tc is not None else (tc_max or 0.0), lim),
               "stop": "we would meet it too soon to stop: stay still"}[level]
        res.items.append({"id": o.get("id"), "cls": o.get("cls", "object"), "level": level,
                          "ttc": None if tc is None else round(tc, 1), "limit": round(lim, 2), "why": why})
        lim_all = min(lim_all, lim)
        if order[level] > order[worst]:
            worst = level
    res.limit = 99.0 if lim_all >= v_max - 1e-6 else round(lim_all, 2)
    res.level = worst
    return res


LENGTH = {"car": 4.6, "truck": 8.0, "bus": 12.0, "motorcycle": 2.2, "bicycle": 1.9, "structure": 3.0}   # m along the path, seen from behind
LIVING = {"person", "dog", "cat", "cow", "horse", "sheep", "bird"}


def from_tracker(confirmed, cam_x=1.85, front=2.4, curvature=0.0):
    """perception_node: confirmed objects of tracker3d (vehicle frame: x forward from the rear axle, y left, speeds m/s)
    -> objects for assess(), relative to our path. The path bends with the lane curvature (1/m, + = left), so what
    stands in the bend is "in the path". An object the tracker calls still (moving False) is taken as standing: the
    small speeds of a standing object are depth noise. Without own speed (no gvx) nothing is known about the speed."""
    out = []
    for t in confirmed:
        if "id" not in t:
            continue
        cls = t["cls"]
        bend = 0.5 * curvature * max(0.0, t["x"] - cam_x) ** 2
        gv, vy, moving = t.get("gvx"), t.get("vy"), t.get("moving")
        if moving is False:
            u = w = 0.0
        else:
            u, w = gv, (vy if gv is not None else None)
        out.append({"id": t["id"], "cls": cls, "living": cls in LIVING, "gap": t["x"] - front,
                    "length": 0.6 if cls in LIVING else LENGTH.get(cls, 3.0),
                    "y_min": t["y_right"] - bend, "y_max": t["y_left"] - bend, "u": u, "w": w})
    return out


class RiskSmoother:
    """A lower limit is taken at once; a higher one is released slowly (rate m/s per s), so the speed does not
    flicker when a prediction comes and goes between two pictures."""

    def __init__(self, v_max, rate=0.5):
        self.v_max, self.rate, self.cur, self.t = float(v_max), rate, float(v_max), None

    def update(self, limit, now):
        dt = 0.0 if self.t is None else max(0.0, min(1.0, now - self.t))
        self.t = now
        raw = min(self.v_max, limit)
        self.cur = raw if raw < self.cur else min(raw, self.cur + self.rate * dt)
        return 99.0 if self.cur >= self.v_max - 1e-6 else self.cur
