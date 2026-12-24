#!/usr/bin/env python3
"""live_sim.py - a pretend world for the LIVE road (behaviour_core.LiveRoad): random roads, a pretend lane
detector, the same pretend vehicle, people, vehicles and safety gate as behaviour_sim.py. No map and no
route file reach the planner: it only gets the lane estimate the camera would give, and the odometry.

  python navigation/live_sim.py                 # a few random roads, prints what happened
  python navigation/live_sim.py --plot          # also writes tests/out/live_roads.png  (needs matplotlib)

The pretend lane detector follows what lane_utils.LaneTracker does with keep-left (max_from_left = 1.75 m):
the target line is 1.75 m from the left road edge (the middle of a narrow road), seen from 2.5 m to 14 m
ahead of the camera, fitted with a parabola. Painted lines give a steady estimate, kerbs only a noisier one
that drifts a little, and there are drop-outs.
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from behaviour_core import BehaviourConfig, BehaviourPlanner, LaneShape, LiveRoad, Route  # noqa: E402
from behaviour_sim import CAM_X, Sim  # noqa: E402


def Estimate(coef, z_min, z_max, confidence):                      # noqa: N802 - what lane_utils.LaneEstimate gives
    return LaneShape(True, confidence, tuple(coef), z_min, z_max)


def random_road(seed, width=None, curvy=True, length=260.0, min_radius=18.0):
    """A random road: straight and curved pieces, no tight corners. Returns the world Route (road middle line)."""
    rng = np.random.default_rng(seed)
    pts, heading, p = [np.zeros(2)], 0.0, np.zeros(2)
    total = 0.0
    while total < length:
        seg = rng.uniform(35.0, 70.0)
        p = p + seg * np.array([math.cos(heading), math.sin(heading)])
        pts.append(p.copy())
        total += seg
        turn = rng.choice([-1, 1]) * math.radians(rng.uniform(20.0, 60.0)) if curvy else 0.0
        heading += turn
    width = float(width or rng.uniform(4.6, 8.0))
    return Route(pts, road_width=width, corner_radius=min_radius)


class LiveSim(Sim):
    """The planner works on a LiveRoad; the world (`self.route`) is only used to move things and to judge."""

    def __init__(self, road, actors=(), cfg=None, seed=1, gate=True, paint=True, noise=True, lane_gaps=(), start_s=2.0,
                 keep_left=1.75, end_of_road_visible=True):
        super().__init__(actors, cfg, road, seed, gate, start_s, noise)
        self.paint, self.lane_gaps, self.keep_left = paint, list(lane_gaps), keep_left
        self.end_visible = end_of_road_visible
        self.plan = BehaviourPlanner(None, self.cfg)
        self.live = LiveRoad(cam_x=CAM_X, keep_left=keep_left)
        self.target_d = min(keep_left, road.road_width / 2)             # the target line, m left of the road middle ... see below
        self.target_d = road.road_width / 2 - self.target_d
        self.x, self.y = road.point(start_s, self.target_d)
        self.bias = 0.0
        self.lane_seen = 0
        self.lane_asked = 0
        self.last_est = None

    # ------------------------------------------------------------ the pretend lane detector
    def lane_estimate(self):
        road = self.route
        s_cam = self.s_true + CAM_X
        ss = s_cam + np.arange(0.0, 18.0, 0.5)
        ss = ss[ss < road.length - 0.5] if not self.end_visible else ss[ss < road.length + 40.0]
        ss = ss[ss < road.length]                                       # the road ends: nothing to see beyond
        if len(ss) < 4:
            return None
        pts = np.array([road.point(s, self.target_d) for s in ss])
        v = self.to_vehicle(pts)
        fwd, right = v[:, 0] - CAM_X, -v[:, 1]
        keep = (fwd >= 2.5) & (fwd <= 14.0)
        if keep.sum() < 8:
            return None
        fwd, right = fwd[keep], right[keep]
        if self.noise:
            sigma = 0.04 if self.paint else 0.10
            self.bias = 0.97 * self.bias + (0.0 if self.paint else self.rng.normal(0, 0.03))      # kerb-only: slow wander
            right = right + self.rng.normal(0, sigma, len(right)) + self.bias
            if self.rng.random() < 0.05:
                return None                                             # a frame without a lane
        coef = np.polyfit(fwd, right, 2)[::-1]                          # c0, c1, c2
        return Estimate(coef, float(fwd.min()), float(fwd.max()), 0.9 if self.paint else 0.55)

    def _plan_update(self, pose, objects):
        est = None
        if self.n % 2 == 0:                                             # the lane is looked at 10 times a second
            if not any(a <= self.t < b for a, b in self.lane_gaps):
                est = self.lane_estimate()
            self.lane_asked += 1
            self.lane_seen += est is not None
        width = self.route.road_width + (self.rng.normal(0, 0.1) if self.noise else 0.0)
        self.plan.route = self.live.update(self.t, pose, est, width)
        if est is not None:
            self.last_est = est
        return self.plan.update(self.t, pose, self.v, objects)

    # ------------------------------------------------------------ reading the result
    def off_target(self):
        """How far the vehicle's middle was from the target line, m: (largest, mean)."""
        d = np.abs(np.array(self.col("d")) - self.target_d)
        return float(d.max()), float(d.mean())

    def kerb_room(self):
        """Smallest distance between the vehicle's side and a kerb, m."""
        d = np.array(self.col("d"))
        half = self.route.road_width / 2
        return float(min((half - (d + self.cfg.half_width)).min(), ((d - self.cfg.half_width) + half).min()))


def main():
    plot = "--plot" in sys.argv
    runs = []
    for seed, paint in ((1, True), (2, False), (3, True), (4, False), (5, True)):
        road = random_road(seed)
        sim = LiveSim(road, paint=paint, seed=seed)
        sim.plan.start()
        sim.run(until=lambda s: s.plan.state == "STOP_NO_ROAD" and s.plan.s > 5 and s.v < 0.01 or s.t > 600)
        worst, mean = sim.off_target()
        print(f"road {seed}: {road.length:.0f} m long, {road.road_width:.1f} m wide, {'paint' if paint else 'kerbs only'}: "
              f"drove {sim.col('s')[-1]:.0f} m in {sim.t:.0f} s, off the target line max {worst:.2f} m / mean {mean:.2f} m, "
              f"kerb room {sim.kerb_room():.2f} m, ended {sim.plan.state}: {sim.plan.reason}")
        runs.append((seed, sim))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 4.2), squeeze=False)
        for ax, (seed, sim) in zip(axes.ravel(), runs):
            r = sim.route
            ss = np.arange(0.0, r.length, 0.5)
            for d in (r.road_width / 2, -r.road_width / 2):
                p = np.array([r.point(s, d) for s in ss])
                ax.plot(p[:, 0], p[:, 1], "k-", lw=0.8)
            ax.plot(sim.col("x"), sim.col("y"), "b-", lw=1.0)
            ax.set_aspect("equal")
            ax.set_title(f"road {seed}, {'paint' if sim.paint else 'kerbs only'}, {r.road_width:.1f} m", fontsize=9)
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "out", "live_roads.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=100)
        print("picture:", out)


if __name__ == "__main__":
    main()
