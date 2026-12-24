#!/usr/bin/env python3
"""decision_explain.py - turns the latest messages of the stack into the words the dashboard shows.

Pure Python, no ROS. It decides NOTHING: speed, steering and states come from behaviour_planner.py and
safety_gate.py; this file only says them in plain words and marks which objects are in our path.

explain(s) takes a dict (every key may be missing; ages are seconds since that message arrived):
  objects       list from /perception/objects (cls, x, y_left, y_right, id, moving)   objects_age
  speed         m/s from /cmd_vel_safe      steer  rad from /vehicle/steering_angle_cmd (+ = left)
  gate          /safety/state               gate_age
  planner       /behaviour/state "STATE: reason"                                     planner_age
                (with Nav2: the same line made from /nav2/state by dashboard.py, and "nav2" = its details)
  lane          /lane/estimate [valid, conf, c0, c1, c2, z_min, z_max, road_width]   lane_age
  guidance      /lane/guidance [conf, steer, lat_err, head_err, curvature, width, lookahead, blocked]
  risk          /perception/risk dict       depth_obstacle, depth_quality
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stopping import StopCfg, distance_scale  # noqa: E402

# the same numbers as the nodes use (safety_gate.py, behaviour_core.BehaviourConfig)
STOP_VRU, STOP_OBSTACLE = 6.0, 3.0
CORRIDOR = 1.1                    # m each side of the lane centre that must be free
CAM_X, CAM_Y = 1.85, 0.0          # camera ahead of / left of the rear axle
CRUISE = 1.0                      # m/s: the planner's cruise speed (behaviour_core.BehaviourConfig), for advice without a planner
IDLE_STATES = ("IDLE", "STOP_NO_ROAD", "STOP_NO_POSITION", "STOP_NOT_LOCALIZED")   # the planner is not driving a route
STALE = 1.0                       # s: older than this = not there
LIVING = {"person", "dog", "cat", "cow", "horse", "sheep", "bird"}
NEAR_VRU = LIVING | {"bicycle", "motorcycle"}


def fresh(s, key, limit=STALE):
    age = s.get(key + "_age")
    return age is not None and age <= limit


def lane_of(s):
    """The lane estimate as a dict, or None when the lane is not seen well enough to be used."""
    v = s.get("lane")
    if not fresh(s, "lane") or not v or len(v) < 7 or v[0] < 0.5 or v[1] < 0.25:
        return None
    return {"c0": v[2], "c1": v[3], "c2": v[4], "z_min": v[5], "z_max": v[6]}


def path_y(lane, x):
    """y (left of the vehicle, m) of the middle of our path at x m ahead of the rear axle. No lane = straight ahead."""
    if lane is None:
        return 0.0
    z = min(max(x - CAM_X, lane["z_min"]), lane["z_max"])
    return CAM_Y - (lane["c0"] + lane["c1"] * z + lane["c2"] * z * z)


def object_rows(s):
    if not fresh(s, "objects"):
        return []
    lane = lane_of(s)
    risk = {i.get("id"): i for i in (s.get("risk") or {}).get("items", [])}
    rows = []
    for o in s.get("objects") or []:
        mid = path_y(lane, o["x"])
        in_path = o["y_right"] < mid + CORRIDOR and o["y_left"] > mid - CORRIDOR
        side = "" if in_path else ("left" if o["y_right"] >= mid + CORRIDOR else "right")
        r = risk.get(o.get("id"))
        moving = o.get("moving")
        rows.append({"cls": o.get("cls", "object"), "id": o.get("id"),
                     "dist": round(max(0.0, o["x"] - CAM_X), 1),
                     "in_path": in_path, "where": "IN OUR PATH" if in_path else "beside (%s)" % side,
                     "moving": "-" if moving is None else ("moving" if moving else "standing"),
                     "ttc": r.get("ttc") if r else None, "risk": r.get("level") if r else ""})
    rows.sort(key=lambda r: (not r["in_path"], r["dist"]))
    return rows


def bend(s):
    """What the road does ahead, from the shape of the lane. The camera knows no junctions: only bends it can see."""
    lane = lane_of(s)
    if lane is None:
        return "lane not seen"
    heading = lambda z: math.atan(lane["c1"] + 2.0 * lane["c2"] * z)     # + = turning to the right
    z0, z1 = lane["z_min"], lane["z_max"]
    z = z0
    while z <= z1:
        turned = math.degrees(heading(z) - heading(z0))
        if abs(turned) >= 8.0:
            return "road bends %s in about %.0f m" % ("RIGHT" if turned > 0 else "LEFT", z)
        z += 0.5
    return "road straight for %.0f m" % z1


STEER_FRESH = 0.5                 # s: the gate publishes the angle only while moving; older = not the planner's any more


def steer_cmd(s):
    """(degrees, source): the planner's steering angle (via the gate) while it is fresh, else what the lane alone
    would steer (/lane/guidance, the same as driver_hud.py), else (None, "none"). + = left."""
    age = s.get("steer_age")
    if s.get("steer") is not None and (age is None or age <= STEER_FRESH) and planner_driving(s):
        return math.degrees(s["steer"]), "planner"
    g = s.get("guidance")
    if fresh(s, "guidance") and g and len(g) >= 2 and g[0] >= 0.25:
        return math.degrees(g[1]), "perception only"
    return None, "none"


def steering(s):
    deg, source = steer_cmd(s)
    if deg is None:
        return {"deg": 0.0, "text": "NO STEERING DATA", "why": "lane not seen", "source": source}
    text = "STRAIGHT" if abs(deg) < 3.0 else "STEER %.0f° %s" % (abs(deg), "LEFT" if deg > 0 else "RIGHT")
    why = "lane not seen"
    g = s.get("guidance")
    if fresh(s, "guidance") and g and len(g) >= 3 and g[0] > 0.0:
        err = g[2]                                   # + = the lane centre is left of us, so we are right of it
        if abs(err) < 0.2:
            why = "we are in the middle of our lane line"
        else:
            why = "we are %.1f m to the %s of our line, move %s" % (abs(err), "RIGHT" if err > 0 else "LEFT",
                                                                  "left" if err > 0 else "right")
    return {"deg": round(deg, 1), "text": text, "why": why, "source": source}


def split_planner(s):
    state, _, reason = (s.get("planner") or "").partition(": ")
    return state, reason


def nearest(rows, in_path, classes=None):
    found = [r for r in rows if r["in_path"] == in_path and (classes is None or r["cls"] in classes)]
    return min(found, key=lambda r: r["dist"]) if found else None


def name(r):
    return "%s %.1f m" % (r["cls"], r["dist"])


def decision(s, rows):
    """(level, speed, reason) with level GO / SLOW / STOP / EMERGENCY STOP."""
    if not fresh(s, "objects"):
        return "STOP", 0.0, "no result from the camera"
    if not fresh(s, "gate"):
        return "STOP", 0.0, "safety gate is not running: no decision"
    gate, speed = s.get("gate"), max(0.0, s.get("speed") or 0.0)
    state, reason = split_planner(s) if fresh(s, "planner") else ("", "driving planner is not running")
    ahead, beside = nearest(rows, True), nearest(rows, False)
    vru = nearest(rows, True, NEAR_VRU)
    if gate == "ESTOP":
        return "EMERGENCY STOP", 0.0, "e-stop is pressed"
    if gate == "STOP_NO_PERCEPTION":
        return "STOP", 0.0, "no result from the camera"
    very_near = ahead is not None and ahead["dist"] < STOP_OBSTACLE
    if speed < 0.05:
        if gate in ("STOP_VRU", "STOP_OBSTACLE"):
            who = vru if gate == "STOP_VRU" and vru else ahead
            if who is None:
                return "STOP", 0.0, "waiting for the path to stay clear"
            if very_near or who["dist"] < STOP_OBSTACLE:
                return "EMERGENCY STOP", 0.0, "%s is VERY NEAR in our path" % name(who)
            return "STOP", 0.0, "%s in our path" % name(who)
        if gate == "STOP_RISK":
            return "STOP", 0.0, "somebody will cross our way too soon to pass"
        if very_near:
            return "EMERGENCY STOP", 0.0, "%s is VERY NEAR in our path" % name(ahead)
        if state not in ("DRIVE", "SLOWING", "TURN", "FOLLOW"):
            return "STOP", 0.0, reason or gate
    slow = gate in ("SLOW", "RISK") or state in ("SLOWING", "TURN", "FOLLOW") or state.startswith("PASS")
    if slow:
        if gate == "SLOW" and ahead:
            why = "%s in our path" % name(ahead)
        elif gate == "RISK":
            why = "something may cross our way"
        else:
            why = reason or "slowing down"
        return "SLOW", speed, why
    if ahead:
        return "GO", speed, "%s in our path, still far enough" % name(ahead)
    if beside:
        return "GO", speed, "%s is beside our path: keep going" % name(beside)
    return "GO", speed, "road clear"


# ------------------------------------------------------------------ the one-line advice
STEER_EDGES = (3.0, 8.0, 18.0)    # deg: straight / slight / (plain) / sharp. The steering limit is about 33 deg
STEER_MARGIN = 1.5                # deg: a band is left only when the angle is this far past its edge
STEER_DWELL = 0.4                 # s: a steering word stays at least this long
RELEASE = 0.7                     # s: GO after SLOW / STOP only when the better level has lasted this long
RANK = {"GO": 0, "SLOW": 1, "STOP": 2}
STEER_NAMES = {0: "straight", 1: "slight", 2: "", 3: "sharp"}


def steer_band(deg, current=None):
    """Signed band -3..3 (+ = left) of an angle. With `current` (the band shown now) there is hysteresis: a band
    is entered STEER_MARGIN past its edge and left STEER_MARGIN before it. Without it the plain edges are used."""
    a, side = abs(deg), 1 if deg > 0 else -1
    band = 0
    for i, edge in enumerate(STEER_EDGES, 1):
        margin = 0.0 if current is None else (-STEER_MARGIN if abs(current) >= i and current * side > 0 else STEER_MARGIN)
        if a >= edge + margin:
            band = i
    return side * band


def steer_phrase(band):
    """'steer slight left' ... or '' when straight."""
    if band == 0:
        return ""
    name = STEER_NAMES[abs(band)]
    return "steer %s%s" % (name + " " if name else "", "left" if band > 0 else "right")


def planner_driving(s):
    """True while the planner drives a route (and the gate is up). False when it is idle, has no road or no
    position, or is not localized on the map: then only perception can advise."""
    if not (fresh(s, "gate") and fresh(s, "planner")):
        return False
    return split_planner(s)[0] not in IDLE_STATES


def advice_raw(s, rows, level, reason):
    """What to do right now, not yet smoothed: {action GO/SLOW/STOP, subject, deg, speed, source, ...}.
    Uses the planner and gate when they drive; else only what perception sees (source "perception only"), with the
    same distance rules and speed numbers as the gate (stopping.py)."""
    running = planner_driving(s)
    deg, steer_source = steer_cmd(s)
    ahead = nearest(rows, True)
    vru = nearest(rows, True, NEAR_VRU)
    beside = nearest(rows, False)
    note = ""
    speed = max(0.0, s.get("speed") or 0.0)
    if not fresh(s, "objects"):
        action, subject, source, speed = "STOP", "no result from the camera", "perception only", 0.0
    elif running:
        action = "STOP" if level in ("STOP", "EMERGENCY STOP") else level
        source = "nav2" if fresh(s, "nav2") else "planner"         # who drives: Nav2 (nav2_supervisor.py) or the rule planner
        subject = None
    else:
        source = "perception only"
        subject = None
        if fresh(s, "planner") and fresh(s, "gate"):
            note = split_planner(s)[1] or split_planner(s)[0]
        scale, state = distance_scale(vru["dist"] if vru else 99.0, ahead["dist"] if ahead else 99.0, CRUISE, StopCfg())
        speed = CRUISE * scale
        action = "STOP" if scale <= 0.0 else ("SLOW" if scale < 1.0 else "GO")
        if action != "STOP" and lane_of(s) is None:
            action, subject, speed = "SLOW", "lane not seen", min(speed, 0.5)
    if action == "STOP":
        speed = 0.0
    if subject is None and action != "GO":
        who = vru if vru is not None and vru["dist"] < STOP_VRU else ahead
        if who is not None:
            subject = "%s %.1f m ahead" % (who["cls"], who["dist"])
        else:
            subject = reason if running else "obstacle ahead"
    if action == "GO" and beside is not None and beside["dist"] < 5.0:
        subject = "%s %.1f m on the %s" % (beside["cls"], beside["dist"], beside["where"].split("(")[-1].rstrip(")"))
    if action == "STOP" or deg is None:
        deg = None                                     # no steering words while stopping or without a lane
    ins = s.get("instruction")
    route = ""
    if running and fresh(s, "instruction", 2.0) and ins and ins.get("status") == "LOCALIZED" and ins.get("next") \
            and ins.get("in") is not None and ins["in"] <= 60.0:
        route = "in %.0f m %s" % (ins["in"], ins["next"])
    return {"action": action, "subject": subject, "deg": deg, "speed": speed, "source": source, "note": note,
            "steer_source": steer_source, "bend": bend(s), "route": route, "reason": reason}


def compose(a, action, band):
    """The advice sentence for an action (GO/SLOW/STOP) and a steering band."""
    head = {"GO": "Keep going", "SLOW": "Slow down", "STOP": "Stop"}[action]
    subject = a["subject"]
    if subject:
        head += (": " if action != "GO" else ", ") + subject
    parts = [head]
    steer = steer_phrase(band) if action != "STOP" else ""
    if steer:
        parts.append(steer)
    if a.get("route"):
        parts.insert(1, a["route"])                    # "in 38 m turn RIGHT at B": the map's direction comes first
    if action != "STOP" and a["bend"].startswith("road bends"):
        parts.append(a["bend"])
    text = ". ".join(parts)
    return text[0].upper() + text[1:] + (" (perception only)" if a["source"] == "perception only" else "")


class AdviceSmoother:
    """Keeps the advice from flickering: a worse level (GO -> SLOW -> STOP) is shown at once, a better one only after
    RELEASE s; a steering word changes only past its edge by STEER_MARGIN and stays STEER_DWELL s. Time is passed in."""
    def __init__(self):
        self.action, self.t_better, self.band, self.t_band = "STOP", None, 0, -1e9

    def apply(self, now, a):
        want = a["action"]
        if RANK[want] >= RANK[self.action]:
            self.action, self.t_better = want, None
        elif self.t_better is None:
            self.t_better = now
        elif now - self.t_better >= RELEASE:
            self.action, self.t_better = want, None
        if want == self.action:
            self.t_better = None
        if a["deg"] is None:
            self.band = 0
        else:
            raw = steer_band(a["deg"], self.band)
            if raw != self.band and now - self.t_band >= STEER_DWELL:
                self.band, self.t_band = raw, now
        return self.action, self.band


def advice(s, rows, level, reason, smoother=None, now=0.0):
    a = advice_raw(s, rows, level, reason)
    if smoother is None:
        action, band = a["action"], 0 if a["deg"] is None else steer_band(a["deg"])
    else:
        action, band = smoother.apply(now, a)
    ages = [s.get(k + "_age") for k in ("objects", "gate") if s.get(k + "_age") is not None]
    # the speed that goes with the words: the one the gate lets the vehicle drive, or, without a planner, the one it would
    speed = a["speed"] if action == a["action"] else (0.0 if action == "STOP" else min(a["speed"], 0.6))
    return {"action": action, "steer": band, "steer_word": steer_phrase(band) or "straight", "text": compose(a, action, band),
            "speed": round(speed, 2), "source": a["source"], "note": a["note"],
            "age_ms": None if not ages else round(max(ages) * 1000)}


def explain(s, smoother=None, now=0.0):
    rows = object_rows(s)
    level, speed, reason = decision(s, rows)
    notes = []
    dg, q = s.get("depth_obstacle"), s.get("depth_quality")
    if q is not None and q < 0.5:
        notes.append("depth is poor: obstacles may be missed")
    elif dg is not None and dg < 99.0 and not any(abs(r["dist"] - dg) < 1.5 for r in rows):
        notes.append("depth sees an UNKNOWN obstacle at %.1f m (shown only, not acted on)" % dg)
    adv = advice(s, rows, level, reason, smoother, now)
    if adv["source"] == "perception only" and fresh(s, "objects") and fresh(s, "planner") and fresh(s, "gate"):
        # the planner is idle / not localized: the banner shows what perception alone says, not a plain STOP
        level, speed = {"GO": "GO", "SLOW": "SLOW", "STOP": "STOP"}[adv["action"]], adv["speed"]
        reason = "perception only (%s)" % adv["note"] if adv["note"] else "perception only"
    return {"level": level, "speed": round(speed, 2), "reason": reason, "steer": steering(s), "road": bend(s),
            "objects": rows, "notes": notes, "advice": adv}
