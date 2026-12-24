#!/usr/bin/env python3
"""mission.py - drive the recorded waypoints (~/maps/waypoints.yaml) with Nav2.

  python3 mission.py                      # A -> B -> C -> D -> A once
  python3 mission.py --loops 0            # keep looping until Ctrl+C
  python3 mission.py --route C            # go to one waypoint
  python3 mission.py --route B,C --no-close

Waits until Nav2 is up AND RTAB-Map has localized (TF map -> base_link exists), then starts at the
waypoint after the nearest one. Ctrl+C cancels the goal (the safety gate then outputs zero speed).
"""
import argparse
import math
import os
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from tf2_ros import Buffer, TransformListener


def pose(nav, x, y, yaw):
    p = PoseStamped()
    p.header.frame_id = "map"
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


def headings(pts, closed):
    """Heading at each waypoint = bisector of the incoming and outgoing legs (smooth corners)."""
    n, out = len(pts), []
    for i in range(n):
        prev = pts[i - 1] if (i > 0 or closed) else None
        nxt = pts[(i + 1) % n] if (i < n - 1 or closed) else None
        vx = vy = 0.0
        for a, b in ((prev, pts[i]), (pts[i], nxt)):
            if a is not None and b is not None and a != b:
                dx, dy = b[0] - a[0], b[1] - a[1]
                d = math.hypot(dx, dy)
                vx, vy = vx + dx / d, vy + dy / d
        out.append(math.atan2(vy, vx))
    return out


def main():
    ap = argparse.ArgumentParser()
    nav_wps = os.path.expanduser("~/maps/waypoints_nav.yaml")   # from make_nav_map.py (snapped to free road)
    ap.add_argument("--waypoints", default=nav_wps if os.path.exists(nav_wps) else os.path.expanduser("~/maps/waypoints.yaml"))
    ap.add_argument("--route", default="", help="comma separated names, default: all in file order")
    ap.add_argument("--loops", type=int, default=1, help="0 = forever")
    ap.add_argument("--no-close", action="store_true", help="do not return to the first waypoint")
    a = ap.parse_args()

    wps = yaml.safe_load(open(a.waypoints))
    names = [n.strip() for n in a.route.split(",") if n.strip()] or list(wps)
    for n in names:
        if n not in wps:
            raise SystemExit(f"unknown waypoint '{n}', file has {list(wps)}")
    closed = len(names) > 1 and not a.no_close

    rclpy.init()
    nav = BasicNavigator()
    tf = Buffer()
    TransformListener(tf, nav, spin_thread=True)

    nav.info("waiting for Nav2 ...")
    nav.waitUntilNav2Active(localizer="map_server")   # RTAB-Map localizes, there is no AMCL

    nav.info("waiting for RTAB-Map to localize (map -> base_link) - drive/turn slowly past a known place ...")
    while rclpy.ok():
        try:
            t = tf.lookup_transform("map", "base_link", rclpy.time.Time())
            break
        except Exception:
            time.sleep(0.5)
    here = (t.transform.translation.x, t.transform.translation.y)
    nav.info(f"localized at x={here[0]:.1f} y={here[1]:.1f}  (waypoints: {a.waypoints})")

    # start with the waypoint after the nearest one (if we are already standing on it)
    pts = [(wps[n]["x"], wps[n]["y"]) for n in names]
    append_first = closed
    if len(names) > 1:
        i = min(range(len(pts)), key=lambda k: math.dist(here, pts[k]))
        if math.dist(here, pts[i]) < 5.0:        # standing on a waypoint: go round and finish here
            i = (i + 1) % len(pts)
            append_first = False if closed else append_first
            if not closed:                        # open route: just skip the one we stand on
                names, pts = names[i:], pts[i:]
                i = 0
        names, pts = names[i:] + names[:i], pts[i:] + pts[:i]
    # open route: the first leg starts from where the buggy is now
    yaws = headings(pts, closed) if closed else headings([here] + pts, False)[1:]
    seq = list(zip(names, pts, yaws))
    if append_first:
        seq.append(seq[0])

    # route check: make sure every leg can be planned; at tight spots (corners) the preferred heading
    # may not fit the 2.8 m footprint, so try rotated headings and keep the closest one that works
    nav.info("checking the route with the planner ...")
    prev = None   # None = current robot pose
    for k, (n, (x, y), yaw) in enumerate(seq):
        for d in (0, 45, -45, 90, -90, 135, -135):
            cand = pose(nav, x, y, yaw + math.radians(d))
            # first leg starts at the robot's current pose (use_start=False), later legs at the previous goal
            path = nav.getPath(prev or cand, cand, use_start=prev is not None)
            if path and path.poses:
                if d:
                    nav.info(f"  {n}: heading {math.degrees(yaw):.0f} deg does not fit, using {math.degrees(yaw) + d:.0f} deg")
                seq[k] = (n, (x, y), yaw + math.radians(d))
                prev = cand
                break
        else:
            nav.error(f"  no path to {n} at any heading - check the map (make_nav_map.py --despeckle) or move the waypoint")
            rclpy.shutdown()
            return
    nav.info("route OK")

    loop = 0
    try:
        while rclpy.ok() and (a.loops == 0 or loop < a.loops):
            loop += 1
            goals = [pose(nav, x, y, yaw) for _, (x, y), yaw in seq]
            nav.info(f"loop {loop}: {' -> '.join(n for n, _, _ in seq)}")
            nav.followWaypoints(goals)
            last = -1
            while not nav.isTaskComplete():
                fb = nav.getFeedback()
                if fb and fb.current_waypoint != last:
                    last = fb.current_waypoint
                    nav.info(f"heading to {seq[last][0]} ({last + 1}/{len(seq)})")
                time.sleep(0.5)
            res = nav.getResult()
            missed = list(nav.result_future.result().result.missed_waypoints) if nav.result_future else []
            if res != TaskResult.SUCCEEDED or missed:
                nav.error(f"loop {loop} result={res}, missed waypoints={[seq[k][0] for k in missed]}")
                break
            nav.info(f"loop {loop} done")
    except KeyboardInterrupt:
        nav.info("Ctrl+C: cancelling")
        nav.cancelTask()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
