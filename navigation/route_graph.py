#!/usr/bin/env python3
"""route_graph.py - the road network of the map and the way from where we are to a destination. No ROS.

The roads come from ~/maps/roads.yaml when it exists:
    nodes: {A: [-7.0, -0.1], B: [80.6, 2.1], ...}
    roads:                                   # both directions unless one_way: true
      - {from: A, to: B}
      - {from: D, to: B, via: [[10, -40], [50, -20]]}      # middle points of a road that is not straight
Without it, the waypoint file (~/maps/waypoints_nav.yaml) is read as ONE closed loop in file order: A-B-C-D-A.

The route starts where we are and goes the way we FACE (a 3 m turning circle cannot turn round on the road), and it
never turns back at a junction. plan() returns a Plan: the line to drive and the turns on it, with their distances.
"""
import heapq
import math
import os

import yaml

TURN_DEG = 30.0           # a heading change at a junction bigger than this is a turn, not "straight on"
MAX_OFF_ROAD = 15.0       # m: further than this from every road = not on the road network


def _heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _cut(pts, s):
    """(points up to arc length s, points from s on) of a polyline."""
    done = 0.0
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if done + seg >= s or i == len(pts) - 2:
            t = 0.0 if seg == 0 else min(1.0, max(0.0, (s - done) / seg))
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            return list(pts[:i + 1]) + [p], [p] + list(pts[i + 1:])
        done += seg
    return list(pts), [pts[-1]]


def _project(pts, x, y):
    """(distance, arc length s, heading of the segment) of the nearest point of a polyline."""
    best, done = None, 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / seg2))
        px, py = a[0] + t * dx, a[1] + t * dy
        d = math.hypot(x - px, y - py)
        if best is None or d < best[0]:
            best = (d, done + t * math.sqrt(seg2), math.atan2(dy, dx))
        done += math.sqrt(seg2)
    return best


class Road:
    def __init__(self, i, a, b, pts, one_way=False):
        self.i, self.a, self.b, self.pts, self.one_way = i, a, b, [tuple(map(float, p)) for p in pts], one_way
        self.length = _length(self.pts)

    def leg(self, frm):
        """Points driven when leaving node frm along this road (None if not allowed that way)."""
        if frm == self.a:
            return self.pts
        if frm == self.b and not self.one_way:
            return self.pts[::-1]
        return None


class Plan:
    def __init__(self, goal, points, turns):
        self.goal, self.points, self.turns = goal, points, turns        # turns: [{"s", "turn", "at"}]
        self.length = _length(points)

    def where(self, x, y):
        """(metres along the route, metres away from it) of a map position."""
        d, s, _ = _project(self.points, x, y)
        return s, d

    def instruction(self, s):
        """What to tell the driver at s metres along the route."""
        to_go = max(0.0, self.length - s)
        out = {"goal": self.goal, "to_go": round(to_go, 1), "next": "", "in": None}
        if to_go < 5.0:
            out["next"] = "arriving at %s" % self.goal
            return out
        for t in self.turns:
            if t["s"] > s - 2.0:                         # just at the turn: still show it
                out["next"] = "turn %s at %s" % (t["turn"].upper(), t["at"]) if t["turn"] != "straight" else \
                    "straight on at %s" % t["at"]
                out["in"] = round(max(0.0, t["s"] - s), 1)
                return out
        out["next"], out["in"] = "continue to %s" % self.goal, round(to_go, 1)
        return out

    def as_dict(self):
        return {"goal": self.goal, "length": round(self.length, 1), "points": [[round(x, 2), round(y, 2)] for x, y in self.points],
                "turns": [dict(t, s=round(t["s"], 1)) for t in self.turns]}


class RoadGraph:
    def __init__(self, nodes, roads):
        self.nodes = {k: (float(v[0]), float(v[1])) for k, v in nodes.items()}
        self.roads = []
        for i, r in enumerate(roads):
            a, b = r["from"], r["to"]
            pts = [self.nodes[a]] + [tuple(p) for p in r.get("via", [])] + [self.nodes[b]]
            self.roads.append(Road(i, a, b, pts, bool(r.get("one_way", False))))

    @classmethod
    def load(cls, roads_file=None, waypoints_file=None):
        if roads_file and os.path.exists(roads_file):
            with open(roads_file) as f:
                data = yaml.safe_load(f)
            return cls(data["nodes"], data["roads"])
        with open(waypoints_file) as f:
            wps = yaml.safe_load(f)
        names = list(wps)
        nodes = {n: (wps[n]["x"], wps[n]["y"]) for n in names}
        return cls(nodes, [{"from": a, "to": b} for a, b in zip(names, names[1:] + names[:1])])

    def as_dict(self):
        return {"nodes": {k: list(v) for k, v in self.nodes.items()},
                "roads": [{"from": r.a, "to": r.b, "points": [list(p) for p in r.pts]} for r in self.roads]}

    def locate(self, x, y, yaw=None):
        """(road, s along road.pts, forward = we face from a to b, distance off the road), or None off the network."""
        best = None
        for r in self.roads:
            d, s, h = _project(r.pts, x, y)
            if best is None or d < best[3]:
                fwd = True if yaw is None else math.cos(_wrap(yaw - h)) >= 0.0
                best = (r, s, fwd, d)
        if best is None or best[3] > MAX_OFF_ROAD:
            return None
        if best[0].one_way and not best[2]:
            return None                                  # facing the wrong way on a one-way road
        return best

    def _goal_point(self, goal):
        if isinstance(goal, str):
            if goal not in self.nodes:
                raise ValueError("unknown destination %r (known: %s)" % (goal, ", ".join(self.nodes)))
            return goal, None
        loc = self.locate(goal[0], goal[1])
        if loc is None:
            raise ValueError("the destination is not on a road")
        return "point", loc

    def plan(self, x, y, yaw, goal):
        """Plan from the pose (map frame) to goal: a node name, or (x, y) on a road. Raises ValueError if impossible."""
        start = self.locate(x, y, yaw)
        if start is None:
            raise ValueError("we are not on a road of the map (more than %.0f m away)" % MAX_OFF_ROAD)
        road, s0, fwd, _ = start
        name, gloc = self._goal_point(goal)
        label = goal if isinstance(goal, str) else "the chosen point"
        before, after = _cut(road.pts, s0)
        first = after if fwd else before[::-1]           # from where we are to the end of this road we face
        first_node = road.b if fwd else road.a

        # the goal on the road we are on, ahead of us
        if gloc is not None and gloc[0] is road:
            gs = gloc[1]
            if (fwd and gs >= s0) or (not fwd and gs <= s0):
                if fwd:
                    pts = _cut(_cut(road.pts, s0)[1], gs - s0)[0]
                else:
                    pts = _cut(_cut(road.pts, s0)[0], gs)[1][::-1]
                return Plan(label, pts, [])
        if name in self.nodes and name == first_node and gloc is None:
            return Plan(label, first, [])

        # Dijkstra over (node, road we came by): never straight back along the same road
        pq = [(_length(first), 0, first_node, road.i, [(first, first_node)])]
        seen, n = set(), 1
        while pq:
            cost, _, node, came, legs = heapq.heappop(pq)
            if (node, came) in seen:
                continue
            seen.add((node, came))
            if gloc is None and node == name:
                return self._make(label, legs)
            for r in self.roads:
                if r.i == came:
                    continue
                leg = r.leg(node)
                if leg is None:
                    continue
                other = r.b if node == r.a else r.a
                if gloc is not None and gloc[0] is r:
                    gs = gloc[1] if node == r.a else r.length - gloc[1]
                    part = _cut(leg, gs)[0]
                    heapq.heappush(pq, (cost + gs, n, "@goal", r.i, legs + [(part, "@goal")]))
                    n += 1
                    continue
                heapq.heappush(pq, (cost + r.length, n, other, r.i, legs + [(leg, other)]))
                n += 1
            if node == "@goal":
                return self._make(label, legs)
        raise ValueError("no way to %s going the way we face" % label)

    def _make(self, label, legs):
        pts, turns, s = [], [], 0.0
        for k, (leg, end) in enumerate(legs):
            pts += leg if not pts else leg[1:]
            s += _length(leg)
            if k + 1 < len(legs):
                nxt = legs[k + 1][0]
                change = math.degrees(_wrap(_heading(nxt[0], nxt[1]) - _heading(leg[-2], leg[-1])))
                kind = "straight" if abs(change) < TURN_DEG else ("left" if change > 0 else "right")
                turns.append({"s": s, "turn": kind, "at": end})
        return Plan(label, pts, turns)
