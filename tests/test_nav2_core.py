#!/usr/bin/env python3
"""The decisions around Nav2 (navigation/nav2_core.py): when its command may pass, the legs, the words. No ROS.

  python3 tests/test_nav2_core.py
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

import nav2_core as core  # noqa: E402
from decision_explain import explain  # noqa: E402
from route_graph import RoadGraph  # noqa: E402


def test_nav2_drives_only_on_a_trusted_position():
    assert core.permission("LOCALIZED", 2.0) == (True, None, "")
    assert core.permission("WEAK", 12.0) == (True, 0.5, "")                     # odometry only: slowly, for a while
    ok, cap, why = core.permission("WEAK", 31.0)
    assert not ok and "not localized" in why
    for status in ("NOT LOCALIZED", "JUMP", "POSITION (match unknown)", ""):
        assert core.permission(status, 1.0)[0] is False, status
    assert core.permission("WEAK", None)[0] is False                            # never matched = never trusted
    assert core.permission("NOT LOCALIZED", None, require=False)[0] is True     # simulation: no RTAB-Map


def test_speed_cap_keeps_the_curvature_and_never_reverses():
    assert core.limit(1.0, 0.2, None) == (1.0, 0.2)
    v, w = core.limit(1.0, 0.2, 0.5)
    assert v == 0.5 and abs(w / v - 0.2 / 1.0) < 1e-9
    assert core.limit(0.3, 0.1, 0.5) == (0.3, 0.1)
    assert core.limit(-0.4, 0.3, None) == (0.0, 0.0)
    assert core.limit(0.0, 0.5, None) == (0.0, 0.0)                              # no turning on the spot
    assert core.limit(float("nan"), 0.0, None) == (0.0, 0.0)


def test_steering_angle_of_a_command():
    assert core.steer_deg(0.0, 0.3) is None
    assert abs(core.steer_deg(1.0, 1.0 / 3.0) - math.degrees(math.atan(1.95 / 3.0))) < 0.5     # 3 m circle = the limit
    assert core.steer_deg(1.0, -0.1) < 0 < core.steer_deg(1.0, 0.1)
    assert core.steer_deg(0.2, 5.0) == 33.0


def test_legs_follow_the_road_network():
    g = RoadGraph({"A": (0, 0), "B": (80, 0), "C": (80, -75), "D": (0, -75)},
                  [{"from": a, "to": b} for a, b in (("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"))])
    plan = g.plan(10.0, 0.0, 0.0, "D")                                           # facing B: round by B and C, no U-turn
    stops = [(t["at"], g.nodes[t["at"]]) for t in plan.turns] + [(plan.goal, plan.points[-1])]
    legs = core.via_poses(plan.points, stops)
    assert [l[0] for l in legs] == ["B", "C", "D"], legs
    deg = lambda a: round(math.degrees(a)) % 360                                # noqa: E731
    assert [deg(a) for a in legs[0][3]] == [315, 270, 0, 45, 225]                # corner B: between, the way out (south),
    assert [deg(a) for a in legs[1][3]][:3] == [225, 180, 270]                   # the way in (east), then turned further
    assert [deg(a) for a in legs[2][3]] == [180, 225, 135, 270, 90]              # destination: the way we arrive (west) first
    assert legs[2][1:3] == (0.0, -75.0)
    assert core.via_poses([], [("A", (0, 0))]) == []


def test_goal_reached_is_checked_against_the_real_position():
    # found in simulation 20 Dec: Nav2 said "succeeded" at corner B while the goal was C, 77 m further
    assert core.reached((80.2, -74.2, 0.0), 80.2, -75.0)
    assert not core.reached((80.5, 2.5, 0.0), 80.2, -75.0)
    assert not core.reached(None, 0.0, 0.0)


def test_path_length_and_thinning():
    path = [(float(i), 0.0) for i in range(101)]
    assert abs(core.remaining(path, 40.0, 3.0) - 63.0) < 1e-6
    assert core.remaining([], 0.0, 0.0) is None
    t = core.thin(path, 20)
    assert len(t) <= 22 and t[0] == path[0] and t[-1] == path[-1]


def describe(**over):
    a = dict(go=True, has_goal=True, arrived=False, perm_ok=True, perm_text="", nav2_ready=True, error="",
             goal_status="active", cmd_age=0.05, v=1.0, desired=1.0, cap=None, leg="B (leg 1 of 3)")
    a.update(over)
    return core.describe(**a)


def test_words_for_what_nav2_does():
    assert describe()[0] == "DRIVE" and "global path to B" in describe()[1]
    assert describe(v=0.5)[0] == "SLOWING"
    assert describe(v=1.0, cap=0.5) == ("SLOWING", "position is weak (odometry only): at most 0.5 m/s")
    assert describe(v=0.0)[0] == "WAIT_NAV2"
    assert describe(cmd_age=None)[0] == "WAIT_NAV2" and describe(cmd_age=3.0)[0] == "WAIT_NAV2"   # stale command = not driving
    assert describe(goal_status="aborted")[0] == "STOP_NO_PATH"
    assert describe(error="no way to D going the way we face") == ("STOP_NO_PATH", "no way to D going the way we face")
    assert describe(nav2_ready=False)[0] == "STOP_NAV2"
    assert describe(perm_ok=False, perm_text="not localized on the map (weak): drive by hand")[0] == "STOP_NOT_LOCALIZED"
    assert describe(perm_ok=False, nav2_ready=False)[0] == "STOP_NOT_LOCALIZED"   # the position comes first
    assert describe(go=False)[0] == "IDLE" and describe(has_goal=False)[0] == "IDLE"
    assert describe(arrived=True, go=False)[0] == "ARRIVED"


def snap(planner, speed, gate="OK", **extra):
    s = {"objects": [], "speed": speed, "gate": gate, "planner": planner, "steer": 0.1,
         "nav2": {"state": planner.split(":")[0]}, "lane": [1.0, 0.9, 0.0, 0.0, 0.0, 2.0, 12.0, 6.8],
         "guidance": [0.9, 0.0, 0.0, 0.0, 0.0, 3.0, 5.0, 0.0]}
    for k in ("objects", "gate", "planner", "nav2", "lane", "guidance", "steer"):
        s[k + "_age"] = 0.05
    s.update(extra)
    return s


def test_the_page_decides_from_nav2():
    d = explain(snap("DRIVE: Nav2 follows the global path to B (leg 1 of 3)", 1.0))
    assert d["level"] == "GO" and d["advice"]["source"] == "nav2" and "perception only" not in d["advice"]["text"]
    assert d["steer"]["source"] == "planner" and d["steer"]["deg"] > 0           # Nav2's steering, through the gate
    d = explain(snap("SLOWING: Nav2 slows down: bend, something near the path, or arriving", 0.5))
    assert d["level"] == "SLOW" and "Nav2 slows down" in d["reason"]
    d = explain(snap("WAIT_NAV2: Nav2 commands no speed: something is on its path, or it is planning again", 0.0))
    assert d["level"] == "STOP" and "Nav2 commands no speed" in d["reason"] and d["advice"]["action"] == "STOP"
    d = explain(snap("STOP_NO_PATH: Nav2 found no path or made no progress: trying again", 0.0))
    assert d["level"] == "STOP" and "no path" in d["reason"]
    # not localized: Nav2 is held, the advice is perception's, and says so
    d = explain(snap("STOP_NOT_LOCALIZED: not localized on the map (weak): drive by hand", 0.0))
    assert d["advice"]["source"] == "perception only" and "not localized" in d["advice"]["note"]
    # the safety gate still has the last word over Nav2
    person = {"cls": "person", "x": 4.0 + 1.85, "y_left": 0.3, "y_right": -0.3, "id": 1}
    d = explain(snap("DRIVE: Nav2 follows the global path to B", 0.0, gate="STOP_VRU", objects=[person]))
    assert d["level"] in ("STOP", "EMERGENCY STOP") and "person" in d["reason"]


TESTS = [test_nav2_drives_only_on_a_trusted_position, test_speed_cap_keeps_the_curvature_and_never_reverses,
         test_steering_angle_of_a_command, test_legs_follow_the_road_network,
         test_goal_reached_is_checked_against_the_real_position, test_path_length_and_thinning,
         test_words_for_what_nav2_does, test_the_page_decides_from_nav2]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__.replace("_", " "))
        except Exception as e:                                         # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__, "-", repr(e))
    sys.exit(1 if bad else 0)
