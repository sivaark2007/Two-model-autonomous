#!/usr/bin/env python3
"""nav2_core.py - the small decisions around Nav2 that are ours, not Nav2's. No ROS (tests: tests/test_nav2_core.py).

Nav2 plans the path (planner_server) and steers along it (controller_server); nav2_supervisor.py only
  - lets Nav2's command through while the position on the map can be trusted (permission, limit),
  - splits a far destination into legs, one Nav2 goal each (via_poses),
  - says in a few words what Nav2 is doing, for the dashboard (describe).
"""
import math

DRIVING = ("DRIVE", "SLOWING")        # the states in which Nav2's command reaches the safety gate and is not zero


def permission(status, since_match, require=True, weak_speed=0.5, weak_max=30.0):
    """(may Nav2 drive, speed cap m/s or None, why not). The same rule the behaviour planner has: the map position is
    trusted while LOCALIZED; WEAK (odometry only) at most weak_speed for weak_max s since the last match; else stop."""
    if not require or status == "LOCALIZED":
        return True, None, ""
    if status == "WEAK" and since_match is not None and since_match <= weak_max:
        return True, weak_speed, ""
    return False, None, "not localized on the map (%s): drive by hand" % ((status or "no status").lower())


def limit(v, w, cap=None):
    """Nav2's (speed, yaw rate) with the speed capped; the yaw rate is scaled with it, so the path curvature stays."""
    if not (math.isfinite(v) and math.isfinite(w)) or v <= 0.0:
        return 0.0, 0.0                                   # no reverse, no turning on the spot: this vehicle cannot
    if cap is None or v <= cap:
        return v, w
    return cap, w * cap / v


def steer_deg(v, w, wheelbase=1.95, max_deg=33.0):
    """Front wheel angle (deg, + = left) that drives the command's curvature, or None while standing."""
    if v < 0.05:
        return None
    return max(-max_deg, min(max_deg, math.degrees(math.atan(wheelbase * w / v))))


def _unit(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy)
    return (dx / d, dy / d) if d > 1e-6 else None


def via_poses(points, stops):
    """Nav2 goals along a route: [(name, x, y, [yaw, ...])].
    points = the route as a line [(x, y), ...]; stops = [(name, (x, y)), ...] in driving order, the last one the
    destination. The headings are tried in this order until the planner accepts one: the bisector of the way in and
    the way out (a smooth corner), the way out, the way in, then 45 and 90 deg either side of the bisector (a heading that
    does not fit the footprint at a corner is refused by the planner)."""
    out, i0 = [], 0
    for name, (x, y) in stops:
        if not points:
            break
        i = min(range(i0, len(points)), key=lambda k: math.hypot(points[k][0] - x, points[k][1] - y))
        i0 = i
        way_in = way_out = None
        k = i - 1
        while k >= 0 and _unit(points[k], points[i]) is None:
            k -= 1
        if k >= 0:
            way_in = _unit(points[k], points[i])
        k = i + 1
        while k < len(points) and _unit(points[i], points[k]) is None:
            k += 1
        if k < len(points):
            way_out = _unit(points[i], points[k])
        ways = [u for u in (way_in, way_out) if u is not None]
        mid = math.atan2(sum(u[1] for u in ways), sum(u[0] for u in ways)) if ways else 0.0
        yaws = [mid]
        for u in (way_out, way_in):
            if u is not None:
                yaws.append(math.atan2(u[1], u[0]))
        yaws += [mid + math.radians(d) for d in (45.0, -45.0, 90.0, -90.0)]
        uniq = []
        for a in yaws:
            if all(abs(math.atan2(math.sin(a - b), math.cos(a - b))) > math.radians(5.0) for b in uniq):
                uniq.append(a)
        out.append((name, float(x), float(y), uniq))
    return out


def reached(pose, x, y, radius=2.0):
    """Is the vehicle really at the goal? Nav2 can report a goal reached at the end of an OLDER path (its tree keeps
    the last good path when a new plan fails), so its word alone is not taken."""
    return pose is not None and math.hypot(pose[0] - x, pose[1] - y) <= radius


def remaining(points, x, y):
    """Metres still to drive on a path from the position (x, y): to the nearest path point, then along the path."""
    if not points:
        return None
    j = min(range(len(points)), key=lambda k: math.hypot(points[k][0] - x, points[k][1] - y))
    rest = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points[j:-1], points[j + 1:]))
    return math.hypot(points[j][0] - x, points[j][1] - y) + rest


def thin(points, n=150):
    """At most about n points of a path, the last one kept (for the map on the page)."""
    if len(points) <= n:
        return list(points)
    step = int(math.ceil(len(points) / float(n)))
    out = list(points[::step])
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def describe(go, has_goal, arrived, perm_ok, perm_text, nav2_ready, error, goal_status, cmd_age, v, desired, cap, leg):
    """(state, reason) for the dashboard, in the words decision_explain.py knows: IDLE / STOP_NOT_LOCALIZED = Nav2 is
    not driving (perception alone advises), DRIVE / SLOWING = Nav2's command goes out, anything else = standing."""
    if arrived:
        return "ARRIVED", "destination reached"
    if not has_goal:
        return "IDLE", "choose a destination"
    if not go:
        return "IDLE", "press GO: Nav2 plans the path"
    if not perm_ok:
        return "STOP_NOT_LOCALIZED", perm_text
    if not nav2_ready:
        return "STOP_NAV2", "Nav2 is not running (yet)"
    if error:
        return "STOP_NO_PATH", error
    if goal_status in ("aborted", "rejected"):
        return "STOP_NO_PATH", "Nav2 found no path or made no progress: trying again"
    if cmd_age is None or cmd_age > 1.0:
        return "WAIT_NAV2", "Nav2 is planning the path to %s" % leg
    if v < 0.05:
        return "WAIT_NAV2", "Nav2 commands no speed: something is on its path, or it is planning again"
    if cap is not None and v > cap:
        return "SLOWING", "position is weak (odometry only): at most %.1f m/s" % cap
    if v < 0.8 * desired:
        return "SLOWING", "Nav2 slows down: bend, something near the path, or arriving"
    return "DRIVE", "Nav2 follows the global path to %s" % leg
