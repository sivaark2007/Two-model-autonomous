#!/usr/bin/env python3
"""depth_guard.py - finds obstacles of ANY kind from the ZED depth picture alone, without asking what they are.

YOLO only sees the classes it was trained on. This looks at the geometry instead: where the road surface is, and
whether something solid stands on it, in the strip the vehicle is about to drive. No neural network, no ROS, no GPU:
numpy on a depth picture shrunk to about 160 x 90 pixels (a few milliseconds).

  1. Depth picture (metres, optical frame, z forward) -> shrink by taking every n-th pixel -> 3D points.
  2. Ground: the points are turned into "height above the nominal ground" with the camera height and tilt that are
     set (cam_height, cam_pitch). A plane (height = a + b * forward distance) is then FITTED to the points that lie
     on the road (road mask if there is one), so a wrong tilt or height setting does not matter, and slopes are followed.
     No ground found (wall in the view, lens covered): the last good fit is kept for a short time, then `ok` is False.
  3. Obstacle points: height above the fitted ground between min_h (0.20 m) and max_h (2.0 m), forward distance between
     min_range and max_range, and inside the corridor: the strip the vehicle drives (half width `corridor`), bent along
     the steering (curvature).
  4. An obstacle needs at least `min_points` such points covering at least `min_area` (0.04 m2, about 20 x 20 cm) within a
     depth slab of about 0.3 m, in `confirm` of the last `window` pictures at about the same distance. Its distance is the
     front of that slab.
  5. Quality 0..1 = how much of the picture ahead really has depth, times 1 if the ground was found. Quality near 0 =
     BLIND (lens covered, glare, dark, blank wall too close): no obstacle reported then does NOT mean the way is free.

Limits: stereo depth is poor on glare, darkness, blank surfaces and thin things (wire); one plane only (no roll, no
speed breaker model: a bump lower than min_h is ignored); it cannot say WHAT the object is, so people and animals stay
the job of YOLO.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DepthGuardConfig:
    target_width: int = 160          # the depth picture is shrunk to about this width before anything is done
    min_range: float = 0.8           # m ahead of the camera
    max_range: float = 10.0
    corridor: float = 0.9            # m, half width of the strip (vehicle half width 0.49 + margin), as the safety gate
    min_h: float = 0.20              # m above the ground: lower things (kerb, speed breaker, paint) are not obstacles
    max_h: float = 2.0               # m: higher things (branches, signs) are not in the way
    min_area: float = 0.04           # m2: the points of an obstacle must cover at least this much surface (each point
                                     # counts as the square it stands for at its distance, so far and near things are equal)
    min_points: int = 6              # ... and be at least this many points (keeps single flying pixels out)
    slab: float = 0.30               # m: the points must lie within this depth range (plus slab_rel * distance, depth noise)
    slab_rel: float = 0.03
    window: int = 3                  # pictures looked at ...
    confirm: int = 2                 # ... of which this many must show it
    match: float = 1.0               # m: the same obstacle if the distances differ by less
    ground_range: tuple = (1.5, 9.0)  # forward distances used for fitting the ground
    ground_half_width: float = 3.0
    ground_tol: float = 0.10         # m: a point this close to the fitted plane counts as ground
    ground_min_points: int = 150
    ground_hold: float = 2.0         # s: an older good fit is still used when the new one fails
    zmin: float = 0.3                # m: depth values outside zmin .. zmax + 2 are ignored
    quality_rows: tuple = (0.45, 0.95)   # rows (fraction of picture height) in which the valid depth is counted


@dataclass
class DepthResult:
    dist: float = 99.0               # m from the camera to the nearest obstacle (99 = none seen)
    n_points: int = 0
    quality: float = 0.0             # 0 = blind .. 1 = full depth and ground found
    ground_ok: bool = False
    ground: tuple = (0.0, 0.0)       # fitted plane: height offset a (m) and slope b (m per m forward)
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))   # pixels (full depth-picture coordinates) of the obstacle
    lateral: float = 0.0             # m, right (+) of the camera line, of the obstacle's nearest points


class DepthGuard:
    def __init__(self, cfg=None):
        self.cfg = cfg or DepthGuardConfig()
        self._fit, self._fit_t = None, -1e9
        self._hist = []               # distances of the last pictures (99 = nothing)

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _to_ground_frame(depth, stride, intr, cam_height, pitch):
        """-> arrays fwd, right, height (m above the nominal ground), and the pixel columns/rows, for every valid depth value."""
        fx, fy, cx, cy = intr
        z = depth[::stride, ::stride].astype(np.float32)
        vs, us = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        ok = np.isfinite(z) & (z > 0.0)
        z, u, v = z[ok], us[ok].astype(np.float32), vs[ok].astype(np.float32)
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        s, c = np.sin(pitch), np.cos(pitch)
        fwd = z * c - y * s              # same maths as lane_utils.GroundModel (+ pitch = looking down)
        down = y * c + z * s
        return fwd, x, cam_height - down, u, v

    def _fit_ground(self, fwd, right, hgt, road_pts, cfg):
        """Robust plane hgt = a + b*fwd from road points. Returns (a, b) or None."""
        sel = (fwd > cfg.ground_range[0]) & (fwd < cfg.ground_range[1]) & (np.abs(right) < cfg.ground_half_width)
        if road_pts is not None:
            only_road = sel & road_pts
            if only_road.sum() >= cfg.ground_min_points:
                sel = only_road
        f, h = fwd[sel], hgt[sel]
        if f.size < cfg.ground_min_points:
            return None
        a, b = float(np.median(h)), 0.0
        for _ in range(4):                                   # least squares on the points near the plane, repeated
            keep = np.abs(h - (a + b * f)) < max(cfg.ground_tol, 0.5 / (1 + _ * 2))
            if keep.sum() < cfg.ground_min_points or np.ptp(f[keep]) < 0.5:      # too few, or all at one distance (a flat wall)
                return None
            b, a = np.polyfit(f[keep], h[keep], 1)
        if abs(b) > 0.35:                                    # a 19 degree slope: that is a wall, not a road
            return None
        inl = np.abs(h - (a + b * f)) < cfg.ground_tol
        if inl.sum() < cfg.ground_min_points or inl.mean() < 0.25:
            return None
        return float(a), float(b)

    # ------------------------------------------------------------------ one picture
    def update(self, depth, intr, cam_height=1.10, pitch=0.0, curvature=0.0, road=None, now=0.0):
        """depth: float array (H, W) metres. intr = (fx, fy, cx, cy) for THIS depth picture. curvature: 1/m, + = the
        vehicle steers left. road: bool array (H, W), True = drivable (optional). Returns DepthResult."""
        cfg = self.cfg
        H, W = depth.shape
        stride = max(1, int(round(W / float(cfg.target_width))))
        fwd, right, hgt, u, v = self._to_ground_frame(depth, stride, intr, cam_height, pitch)
        res = DepthResult()
        use = (fwd > cfg.zmin) & (fwd < cfg.max_range + 2.0)
        # quality: valid depth in the lower middle of the picture (where the road and obstacles are)
        r0, r1 = int(cfg.quality_rows[0] * H), int(cfg.quality_rows[1] * H)
        zz = depth[r0:r1:stride, ::stride]
        valid = float(np.mean(np.isfinite(zz) & (zz > cfg.zmin))) if zz.size else 0.0
        if fwd.size == 0:
            self._hist = (self._hist + [99.0])[-cfg.window:]
            res.quality = 0.0
            return res
        fwd, right, hgt, u, v = fwd[use], right[use], hgt[use], u[use], v[use]
        road_pts = None
        if road is not None and fwd.size:
            road_pts = road[v.astype(np.int32).clip(0, H - 1), u.astype(np.int32).clip(0, W - 1)]
        fit = self._fit_ground(fwd, right, hgt, road_pts, cfg) if fwd.size else None
        if fit is not None:
            self._fit, self._fit_t = fit, now
        elif self._fit is not None and now - self._fit_t <= cfg.ground_hold:
            fit = self._fit
        res.ground_ok = fit is not None
        a, b = fit if fit is not None else (0.0, 0.0)
        res.ground = (a, b)
        res.quality = float(min(1.0, valid / 0.5)) * (1.0 if res.ground_ok else 0.4)   # half the rows valid = fully sighted

        # obstacle points
        above = hgt - (a + b * fwd)
        path = -0.5 * curvature * fwd * fwd                  # right(+) coordinate of the driven path, bent along the steering
        cand = ((above > cfg.min_h) & (above < cfg.max_h) & (fwd > cfg.min_range) & (fwd < cfg.max_range)
                & (np.abs(right - path) < cfg.corridor))
        dist, n_pts, lateral, uv = 99.0, 0, 0.0, res.uv
        if cand.sum() >= cfg.min_points:
            f = fwd[cand]
            order = np.argsort(f)
            fs = f[order]
            foot = (fs * stride / intr[0]) * (fs * stride / intr[1])      # m2 of surface each point stands for
            cs = np.concatenate([[0.0], np.cumsum(foot)])
            j = np.searchsorted(fs, fs + cfg.slab + cfg.slab_rel * fs, side="right")   # end of the slab that starts at every point
            area = cs[j] - cs[:-1]
            cnt = j - np.arange(fs.size)
            ok_runs = np.nonzero((area >= cfg.min_area) & (cnt >= cfg.min_points))[0]
            if ok_runs.size:
                i = int(ok_runs[0])
                dist = float(fs[i])
                slab = (f >= dist) & (f < fs[min(j[i], fs.size - 1)] + 1e-6)
                n_pts = int(slab.sum())
                idx = np.nonzero(cand)[0][slab]
                lateral = float(np.median(right[idx]))
                uv = np.stack([u[idx], v[idx]], axis=1).astype(np.int32)
        # confirmation over the last pictures
        self._hist = (self._hist + [dist])[-cfg.window:]
        seen = [d for d in self._hist if d < 99.0 and abs(d - dist) < cfg.match] if dist < 99.0 else []
        if dist < 99.0 and len(seen) >= min(cfg.confirm, len(self._hist)) and len(self._hist) >= cfg.confirm:
            res.dist, res.n_points, res.lateral, res.uv = float(np.median(seen)), n_pts, lateral, uv
        return res
