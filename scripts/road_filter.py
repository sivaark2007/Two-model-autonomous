"""Takes raised ground (pavement, footpath, shadowed verge) out of the drivable-area mask, using the depth picture.

Why: the lane network sees only colours. A shadow on the road or a paved footpath in similar colours is often
painted "drivable", and the lane estimator then follows the wrong road edge. The depth picture knows better: the
road is one flat plane, a footpath or a kerb stands 10 cm or more above it.

How:
  1. fit the road plane to the depth points under the road mask (the same robust fit as the depth guard);
  2. every depth point that is more than `raised_h` above that plane (and not an obstacle-tall thing: those are
     left to the depth guard) and is under the road mask is "raised ground";
  3. a small median filter removes single noisy points; what is left is cut out of the mask.

Safety nets: no plane found = the mask is returned untouched; if the cut would remove more than `max_cut` of the
road points (a wrong plane, e.g. fitted to a wall) = the mask is returned untouched.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from depth_guard import DepthGuard, DepthGuardConfig


@dataclass
class RoadFilterConfig:
    raised_h: float = 0.09       # m above the road plane: from here on it is footpath / kerb, not road
    max_h: float = 0.60          # m: taller things are obstacles (the depth guard and YOLO handle them), not removed here
    max_range: float = 9.0       # m ahead: further away the depth noise is as big as a kerb
    max_cut: float = 0.40        # share of the road points that may be cut; more = the plane is wrong, do nothing
    stride: int = 4              # depth picture is used at every 4th pixel


class RoadFilter:
    def __init__(self, cfg=None, guard_cfg=None):
        self.cfg = cfg or RoadFilterConfig()
        self.gcfg = guard_cfg or DepthGuardConfig()
        self.cut_share = 0.0     # for the log / picture: share of the road points removed in the last picture
        self.used = False

    def apply(self, road, depth, intr, cam_height=1.10, pitch=0.0):
        """road: bool (H, W); depth: float (H, W) metres, same size. Returns (road without raised ground, removed mask)."""
        cfg = self.cfg
        H, W = road.shape
        none = np.zeros_like(road)
        self.used, self.cut_share = False, 0.0
        if depth.shape != road.shape:
            return road, none
        fwd, right, hgt, u, v = DepthGuard._to_ground_frame(depth, cfg.stride, intr, cam_height, pitch)
        if fwd.size == 0:
            return road, none
        ui, vi = u.astype(np.int32).clip(0, W - 1), v.astype(np.int32).clip(0, H - 1)
        on_road = road[vi, ui]
        use = (fwd > self.gcfg.zmin) & (fwd < self.gcfg.max_range + 2.0)
        fit = DepthGuard()._fit_ground(fwd[use], right[use], hgt[use], on_road[use], self.gcfg)
        if fit is None:
            return road, none
        a, b = fit
        rel = hgt - (a + b * fwd)
        raised = (rel > cfg.raised_h) & (rel < cfg.max_h) & (fwd < cfg.max_range) & (fwd > self.gcfg.zmin) & on_road
        n_road = int((on_road & (fwd < cfg.max_range) & (fwd > self.gcfg.zmin)).sum())
        if n_road < 50 or not raised.any():
            self.used = True
            return road, none
        share = float(raised.sum()) / n_road
        if share > cfg.max_cut:
            return road, none
        gh, gw = int(np.ceil(H / cfg.stride)), int(np.ceil(W / cfg.stride))
        small = np.zeros((gh, gw), np.uint8)
        small[(vi // cfg.stride).clip(0, gh - 1), (ui // cfg.stride).clip(0, gw - 1)] = raised.astype(np.uint8)
        small = cv2.medianBlur(small, 3)                    # single noisy points are not a footpath
        small = cv2.dilate(small, np.ones((3, 3), np.uint8))  # cover the pixels between the sampled ones
        removed = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        removed &= road
        self.used, self.cut_share = True, share
        return road & ~removed, removed
