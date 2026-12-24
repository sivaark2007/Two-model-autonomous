#!/usr/bin/env python3
"""Road network and routes (navigation/route_graph.py) on the real waypoint loop, plus BehaviourPlanner.set_route.
No ROS, camera or map files besides a small temporary waypoint file."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

import pytest  # noqa: E402

from route_graph import RoadGraph  # noqa: E402

NODES = {"A": [-7.0, -0.1], "B": [80.6, 2.1], "C": [80.2, -75.0], "D": [-7.7, -76.4]}
LOOP = [{"from": "A", "to": "B"}, {"from": "B", "to": "C"}, {"from": "C", "to": "D"}, {"from": "D", "to": "A"}]
EAST, WEST = 0.0, math.pi


def loop():
    return RoadGraph(NODES, LOOP)


def test_ahead_then_right_turn():
    p = loop().plan(10.0, 0.0, EAST, "C")
    assert [(t["turn"], t["at"]) for t in p.turns] == [("right", "B")]
    assert 145 < p.length < 150
    i = p.instruction(0.0)
    assert i["next"] == "turn RIGHT at B" and 70 < i["in"] < 71 and i["goal"] == "C"


def test_goes_the_way_it_faces_never_turns_back():
    p = loop().plan(10.0, 0.0, WEST, "C")                        # C is nearer the other way, but we face west
    assert [(t["turn"], t["at"]) for t in p.turns] == [("left", "A"), ("left", "D")]
    p = loop().plan(10.0, 0.0, EAST, "A")                        # A is 17 m behind: all the way round, no U-turn
    assert [t["at"] for t in p.turns] == ["B", "C", "D"]


def test_point_on_a_road():
    p = loop().plan(10.0, 0.0, EAST, (80.4, -40.0))
    assert [(t["turn"], t["at"]) for t in p.turns] == [("right", "B")]
    assert math.hypot(p.points[-1][0] - 80.4, p.points[-1][1] + 40.0) < 0.5
    p = loop().plan(40.0, 1.0, WEST, (10.0, 0.0))                # same road, ahead of us going west
    assert p.turns == [] and 29 < p.length < 31 and p.points[0][0] > p.points[-1][0]


def test_countdown_and_arrival():
    p = loop().plan(10.0, 0.0, EAST, "C")
    assert p.instruction(60.0)["in"] == pytest.approx(10.6, abs=0.2)
    after = p.instruction(80.0)
    assert after["next"] == "continue to C" and after["in"] == after["to_go"]
    assert p.instruction(p.length - 2.0)["next"] == "arriving at C"
    s, off = p.where(80.0, -20.0)
    assert off < 1.0 and 90 < s < 95


def test_extra_road_is_used_when_shorter():
    g = RoadGraph(NODES, LOOP + [{"from": "D", "to": "B", "via": [[40.0, -38.0]]}])
    p = g.plan(-7.5, -60.0, -math.pi / 2, "B")                   # on D-A, going south to D, then the D-B road
    assert [t["at"] for t in p.turns] == ["D"] and p.length < 140


def test_refusals():
    with pytest.raises(ValueError):
        loop().plan(40.0, -40.0, EAST, "C")                      # middle of the block: not on a road
    with pytest.raises(ValueError):
        loop().plan(10.0, 0.0, EAST, "Z")


def test_waypoint_file_is_one_loop(tmp_path):
    f = tmp_path / "wp.yaml"
    f.write_text("".join(f"{n}:\n  x: {p[0]}\n  y: {p[1]}\n" for n, p in NODES.items()))
    g = RoadGraph.load(str(tmp_path / "missing_roads.yaml"), str(f))
    assert [(r.a, r.b) for r in g.roads] == [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]


def test_planner_takes_a_new_route():
    from behaviour_core import BehaviourPlanner, Route
    plan = BehaviourPlanner(None)
    plan.no_route = "no route: choose a destination"
    plan.start()
    assert plan.update(0.0, (10.0, 0.0, 0.0), 0.0, [])[0] == 0.0 and plan.reason == "no route: choose a destination"
    p = loop().plan(10.0, 0.0, EAST, "C")
    plan.set_route(Route(p.points, 6.8, 6.0, left_edge=plan.cfg.keep_left))
    for k in range(1, 40):
        v, _ = plan.update(0.05 * k, (10.0, 0.0, 0.0), 0.0, [])
    assert plan.state == "DRIVE" and v > 0.0 and plan.s < 1.0 and plan.go
    plan.set_route(None)
    assert plan.update(3.0, (10.0, 0.0, 0.0), 0.0, [])[0] == 0.0 and plan.state == "STOP_NO_ROAD"
