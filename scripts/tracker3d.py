"""Follows detected objects from picture to picture (no ROS, so it can be tested anywhere).

Why: YOLO boxes flicker. One real object is called "car", then "airplane", then "car"; a street lamp's lens-flare
ghost is called "frisbee" in 2 pictures out of 10; the distance jumps by a metre. The driving rules should see one
steady object, and only objects that are really there.

What one call to update() does, for every picture:
  1. Matches each detection to a track by position (the class name is NOT used to match, except that a living
     thing is never matched with a non-living one).
  2. A new object starts as TENTATIVE. It becomes CONFIRMED after `confirm_hits` pictures in a row-ish (people and
     animals: `confirm_hits_living`), or at once when it is closer than `confirm_close_m` (never wait when close).
  3. Smooths position and size, takes the class by a vote over the pictures (confidence weighted).
  4. Works out the speed in the vehicle frame (vx forward, vy left, m/s, RELATIVE to the vehicle: a parked car
     drives toward us at our own speed; add the vehicle speed for the speed over the ground).
  5. An object that is not seen for a moment is kept for `max_coast` s at its predicted place (a missed detection
     must not make a person vanish), then dropped. A tentative object that disappears is dropped at once.

Coordinates are the VEHICLE frame used everywhere else: x forward from the rear axle, y left. An object is
(x = nearest distance forward, y_left, y_right = its left and right sides).
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

LIVING = {"person", "dog", "cat", "cow", "horse", "sheep", "bird"}      # same set as behaviour_core.LIVING


# Things YOLO may name that cannot be on a campus road. Seen on the real footage: a building named "train" in
# every picture. They are kept as an obstacle of unknown kind ("object"), or "structure" when they are too big.
IMPOSSIBLE = {"airplane", "train", "boat", "elephant", "bear", "zebra", "giraffe", "skis", "snowboard", "surfboard", "kite"}
NEVER_RELABEL = LIVING | {"bicycle", "motorcycle", "traffic light", "stop sign"}   # a crowd or a pole is not a building
STATIC = {"structure"}                                       # no speed for these (the nearest point of a wall moves as the view turns)
# biggest plausible apparent size (width, height in m) of a real object of this class
SIZE_LIMIT = {"car": (6.5, 3.2), "bus": (14.0, 4.6), "truck": (14.0, 4.6)}
SIZE_DEFAULT = (5.0, 4.5)


def sanity_class(name, width_m, height_m):
    """Class to use for a detection, from its real size (box size x distance / focal length).
    A person, animal, bicycle, motorcycle, traffic light or sign is never changed (a wrongly relabelled crowd would
    lose the extra care people get). Impossible classes become "object". Anything bigger than the class allows is a
    "structure" (building, wall, hedge): it still counts as an obstacle in the corridor, but gets no speed."""
    if name in NEVER_RELABEL:
        return name
    wmax, hmax = SIZE_DEFAULT if name in IMPOSSIBLE else SIZE_LIMIT.get(name, SIZE_DEFAULT)
    if width_m > wmax or height_m > hmax:
        return "structure"
    return "object" if name in IMPOSSIBLE else name


@dataclass
class TrackerConfig:
    confirm_hits: int = 3             # pictures needed to confirm a normal object
    confirm_hits_living: int = 2      # people and animals: confirmed faster
    confirm_close_m: float = 3.0      # closer than this (and confident): confirmed in the first picture
    confirm_close_conf: float = 0.45
    max_coast: float = 0.5            # s a confirmed object is kept without being seen
    flip_conf: float = 0.6            # a detection of a THING, less sure than this, on the place of a confirmed living track
                                      # is the same object flickering (person -> "motorcycle" -> person), not a new object
    tentative_drop: float = 0.35      # s a tentative object survives without being seen
    gate_base: float = 1.0            # m: a detection may be this far from the predicted place ...
    gate_per_m: float = 0.12          # ... plus this much per metre of distance (depth noise grows with range)
    gate_y: float = 1.2               # m sideways
    alpha: float = 0.55               # weight of the new measurement in the smoothed position
    vote_decay: float = 0.9           # older class votes count a little less per picture
    vel_window: float = 1.5           # s of history for the speed
    vel_min_samples: int = 6
    vel_min_span: float = 1.0         # s the history must cover before a speed is reported (shorter = early spikes)
    reid_time: float = 2.0            # s after a confirmed object was dropped during which a new detection can get its id back
    reid_speed: float = 1.5           # m/s: how far a lost object may have moved per second beyond its last speed (a person turning)
    reid_max_m: float = 4.0           # m: never re-identify further away than this from the last place
    vel_max: float = 15.0             # m/s: a relative speed above this is a depth glitch, not reported
    moving_min: float = 0.6           # m/s over the ground: faster than this counts as "moving" (when the own speed is known)


class Track:
    def __init__(self, tid, det, now):
        self.id = tid
        self.first = self.last_seen = now
        self.hits, self.confirmed = 0, False
        self.votes = {}
        self.x, self.y_left, self.y_right = det["x"], det["y_left"], det["y_right"]
        self.conf = det.get("conf", 1.0)
        self.hist = deque(maxlen=40)
        self.vx = self.vy = None
        self._t = now                                        # time of the stored position
        self.seen = True
        self.update_from(det, now, first=True)

    # ---- class by vote
    @property
    def cls(self):
        return max(self.votes, key=self.votes.get) if self.votes else "object"

    @property
    def living(self):
        return self.cls in LIVING

    @property
    def y_mid(self):
        return 0.5 * (self.y_left + self.y_right)

    def predict(self, now):
        """(x, y_mid) where it should be at `now`."""
        dt = max(0.0, now - self._t)
        if self.vx is None:
            return self.x, self.y_mid
        return self.x + self.vx * dt, self.y_mid + self.vy * dt

    def update_from(self, det, now, first=False, cfg=None):
        a = 1.0 if first else (cfg.alpha if cfg else 0.55)
        px, py = self.predict(now)
        dy = px - self.x, py - self.y_mid
        if not first:                                        # move to the predicted place, then blend the measurement
            self.x += dy[0]
            self.y_left += dy[1]
            self.y_right += dy[1]
        self.x += a * (det["x"] - self.x)
        self.y_left += a * (det["y_left"] - self.y_left)
        self.y_right += a * (det["y_right"] - self.y_right)
        self._t = now
        self.conf = max(det.get("conf", 1.0), 0.8 * self.conf)
        decay = cfg.vote_decay if cfg else 0.9
        for k in self.votes:
            self.votes[k] *= decay
        self.votes[det["cls"]] = self.votes.get(det["cls"], 0.0) + det.get("conf", 1.0)
        self.hits += 1
        self.last_seen, self.seen = now, True
        self.hist.append((now, det["x"], 0.5 * (det["y_left"] + det["y_right"])))   # raw measurements for the speed
        self._speed(now, cfg or TrackerConfig())

    def _speed(self, now, cfg):
        if self.cls in STATIC:
            self.vx = self.vy = None
            return
        h = [s for s in self.hist if now - s[0] <= cfg.vel_window]
        if len(h) >= cfg.vel_min_samples and h[-1][0] - h[0][0] >= cfg.vel_min_span:
            t = [s[0] - now for s in h]
            vx = _slope(t, [s[1] for s in h])                # = np.polyfit(t, x, 1)[0], without its overhead
            vy = _slope(t, [s[2] for s in h])
            if abs(vx) <= cfg.vel_max and abs(vy) <= cfg.vel_max:
                self.vx, self.vy = vx, vy

    def as_dict(self, now, ego_speed=None, moving_min=0.6):
        px, py = self.predict(now) if not self.seen else (self.x, self.y_mid)
        shift = py - self.y_mid
        d = {"id": self.id, "cls": self.cls, "x": round(px, 2), "y_left": round(self.y_left + shift, 2),
                "y_right": round(self.y_right + shift, 2), "conf": round(self.conf, 2),
                "vx": None if self.vx is None else round(self.vx, 2), "vy": None if self.vy is None else round(self.vy, 2),
                "seen": self.seen, "age": round(now - self.first, 2)}
        if ego_speed is not None and self.vx is not None:
            # speed over the ground: the relative speed plus our own speed (a parked car: vx = -ego, so gvx = 0)
            d["gvx"] = round(self.vx + ego_speed, 2)
            d["moving"] = bool(math.hypot(d["gvx"], self.vy) > moving_min)
        return d


def _slope(t, y):
    """Least-squares slope of y over t (the same as np.polyfit(t, y, 1)[0]); t must not be all equal."""
    n = len(t)
    tm, ym = sum(t) / n, sum(y) / n
    num = sum((a - tm) * (b - ym) for a, b in zip(t, y))
    den = sum((a - tm) * (a - tm) for a in t)
    return float(num / den)


class ObjectTracker:
    def __init__(self, cfg=None):
        self.cfg, self.tracks, self.next_id = cfg or TrackerConfig(), [], 1
        self.lost = []                                      # confirmed tracks that were dropped a moment ago (kept for re-identification)

    def _need(self, tr):
        return self.cfg.confirm_hits_living if tr.living else self.cfg.confirm_hits

    def update(self, dets, now):
        """dets: list of dicts {cls, x, y_left, y_right, conf}. Returns, per detection, the track id it was given."""
        cfg = self.cfg
        for tr in self.tracks:
            tr.seen = False
        # all (cost, detection, track) pairs inside the gate, cheapest first (greedy matching)
        pairs = []
        for i, d in enumerate(dets):
            dy_mid = 0.5 * (d["y_left"] + d["y_right"])
            for tr in self.tracks:
                flip = False
                if (d["cls"] in LIVING) != tr.living and tr.hits >= 2:
                    # a person is not matched with a thing ... except a weak "thing" right where a confirmed person is
                    if not (tr.living and tr.confirmed and d.get("conf", 1.0) < cfg.flip_conf):
                        continue
                    flip = True
                px, py = tr.predict(now)
                gate_x = cfg.gate_base + cfg.gate_per_m * max(px, 0.0)
                ex, ey = abs(d["x"] - px), abs(dy_mid - py)
                if ex < gate_x and ey < cfg.gate_y:
                    pairs.append((ex / gate_x + ey / cfg.gate_y + (0.5 if flip else 0.0), i, tr))
        pairs.sort(key=lambda p: p[0])
        ids, used_t, used_d = [None] * len(dets), set(), set()
        for _, i, tr in pairs:
            if i in used_d or id(tr) in used_t:
                continue
            used_d.add(i)
            used_t.add(id(tr))
            det = dets[i]
            if (det["cls"] in LIVING) != tr.living and tr.living:
                det = dict(det, cls=tr.cls)                   # the flicker counts as a sighting of what the track is
            tr.update_from(det, now, cfg=cfg)
            ids[i] = tr.id
        self.lost = [t for t in self.lost if now - t.last_seen <= cfg.reid_time]
        for i, d in enumerate(dets):
            if i in used_d:
                continue
            old = self._reidentify(d, now)
            if old is not None:                               # the same object came back: same id, same history
                self.lost.remove(old)
                old.update_from(d, now, cfg=cfg)
                self.tracks.append(old)
                used_d.add(i)
                ids[i] = old.id
                continue
            tr = Track(self.next_id, d, now)
            self.next_id += 1
            self.tracks.append(tr)
            ids[i] = tr.id
        for tr in self.tracks:
            if not tr.confirmed and (tr.hits >= self._need(tr) or
                                     (tr.x < cfg.confirm_close_m and tr.conf >= cfg.confirm_close_conf)):
                tr.confirmed = True
        keep = []
        for tr in self.tracks:
            unseen = now - tr.last_seen
            if tr.seen or (tr.confirmed and unseen <= cfg.max_coast) or (not tr.confirmed and unseen <= cfg.tentative_drop):
                keep.append(tr)
            elif tr.confirmed:
                self.lost.append(tr)                          # dropped, but remembered for `reid_time`
        self.tracks = keep
        return ids

    def _reidentify(self, d, now):
        """A lost (dropped) confirmed track this new detection most likely is, or None. The place is predicted from the
        last speed; the allowed error grows with the time lost (people stop, turn, or walk behind something)."""
        cfg = self.cfg
        best, cost = None, 1e9
        dy_mid = 0.5 * (d["y_left"] + d["y_right"])
        for tr in self.lost:
            if (d["cls"] in LIVING) != tr.living:
                continue
            gap = now - tr.last_seen
            px, py = tr.predict(tr.last_seen + min(gap, cfg.reid_time))
            allow = cfg.gate_base + cfg.gate_per_m * max(px, 0.0) + cfg.reid_speed * gap
            allow = min(allow, cfg.reid_max_m)
            ex, ey = abs(d["x"] - px), abs(dy_mid - py)
            if ex < allow and ey < allow and ex / allow + ey / allow < cost:
                best, cost = tr, ex / allow + ey / allow
        return best

    def confirmed(self, now, ego_speed=None):
        """Steady objects for the driving rules: list of dicts (see Track.as_dict). With the own forward speed
        (m/s, from odometry) every object also gets gvx (speed over the ground, along x) and moving (True/False)."""
        return [t.as_dict(now, ego_speed, self.cfg.moving_min) for t in self.tracks if t.confirmed]

    def is_confirmed(self, tid):
        return any(t.id == tid and t.confirmed for t in self.tracks)


def above_horizon(box_bottom_row, horizon_row, margin_px=10.0):
    """True when a box lies completely above the horizon (sky, street lamps, lens-flare ghosts): it cannot be
    something standing on the road."""
    return box_bottom_row < horizon_row - margin_px


def horizon_row(cy, fy, pitch):
    """Image row of the horizon for a camera pitched down by `pitch` rad (0 = level: the picture centre row)."""
    return cy - fy * float(np.tan(pitch))


def corridor_distance(tracks, cam_x, cam_y=0.0, half_width=0.9, zmax=15.0):
    """Nearest distance from the CAMERA (m) of a track whose sides reach into the driving corridor (99 = none).
    tracks: dicts with x, y_left, y_right in the vehicle frame."""
    best = 99.0
    for t in tracks:
        z = t["x"] - cam_x
        if z <= 0.0 or z >= zmax:
            continue
        if t["y_right"] < cam_y + half_width and t["y_left"] > cam_y - half_width:
            best = min(best, z)
    return best
