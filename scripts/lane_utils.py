"""lane_utils.py - turn the TwinLiteNet masks into something the vehicle can steer by.

Pure numpy (no ROS / torch imports), same idea as perception_utils.py: easy to test on a laptop.

  drivable-area mask + lane-line mask
      -> left / right boundary of the lane at 2.5 m, 3 m, 3.5 m ... ahead   (lane_rows)
      -> one smooth centre line  right(fwd) = c0 + c1*fwd + c2*fwd^2          (LaneTracker)
      -> steering angle for the front wheel, pure pursuit                     (guidance)

Coordinates
  image    : u right, v down (pixels)
  ground   : fwd = metres ahead of the camera along the ground, right = metres to the right
  vehicle  : base_link at the rear axle centre, x forward, y LEFT (ROS). Steering + = left.

The ground is assumed flat. Only two numbers depend on how the camera is mounted:
cam_height (lens above the ground) and pitch (tilt, + = looking down).
"""
import collections
import math
from dataclasses import dataclass, field

import numpy as np


CONTENT_W, CONTENT_H = 640, 360          # the picture the lane network sees, before any padding


def lane_net_pad(ih):
    """Rows of padding at the top and at the bottom of the network input: 0 for the old TwinLiteNet (640x360),
    12 for the fine-tuned TwinLiteNet+ (640x384, letterbox)."""
    return max(0, (int(ih) - CONTENT_H) // 2)


def lane_net_input(bgr, iw=CONTENT_W, ih=CONTENT_H):
    """BGR picture -> float32 RGB 0..1, height ih, width iw (HWC). The picture is resized to 640x360 and, if ih is larger
    (fine-tuned model: 384), padded top and bottom with the value 114 like the training did. Old model: a plain resize."""
    import cv2
    pad = lane_net_pad(ih)
    rgb = cv2.cvtColor(cv2.resize(bgr, (iw, ih - 2 * pad)), cv2.COLOR_BGR2RGB)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return rgb.astype(np.float32) / 255.0


class GroundModel:
    """Flat-ground camera model for a rectified image with intrinsics fx, fy, cx, cy."""

    def __init__(self, fx, fy, cx, cy, cam_height=1.10, pitch=0.0):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.h = float(cam_height)
        self.s, self.c = math.sin(pitch), math.cos(pitch)

    def pixel_to_ground(self, u, v):
        """Pixel -> (fwd, right) on the ground. NaN at / above the horizon."""
        dx = (np.asarray(u, dtype=np.float64) - self.cx) / self.fx
        dy = (np.asarray(v, dtype=np.float64) - self.cy) / self.fy
        den = dy * self.c + self.s                       # > 0 below the horizon
        t = np.where(den > 1e-4, self.h / np.maximum(den, 1e-4), np.nan)
        return t * (self.c - dy * self.s), t * dx

    def ground_to_optical(self, fwd, right):
        """Ground point -> xyz in the camera optical frame (x right, y down, z forward)."""
        fwd, right = np.asarray(fwd, dtype=np.float64), np.asarray(right, dtype=np.float64)
        return right, -fwd * self.s + self.h * self.c, fwd * self.c + self.h * self.s

    def ground_to_pixel(self, fwd, right):
        x, y, z = self.ground_to_optical(fwd, right)
        z = np.maximum(z, 1e-6)
        return self.cx + self.fx * x / z, self.cy + self.fy * y / z

    def row_scale(self, v):
        """For image row v: (fwd distance of that row, metres per pixel across the row)."""
        dy = (v - self.cy) / self.fy
        den = dy * self.c + self.s
        if den <= 1e-4:
            return float("nan"), float("nan")
        t = self.h / den
        return t * (self.c - dy * self.s), t / self.fx


@dataclass
class LaneConfig:
    z_near: float = 2.5             # m ahead of the camera: first row used
    z_far: float = 14.0             # m: last row used
    z_step: float = 0.5
    row_band: int = 2               # rows above/below merged into one sample (noise)
    min_road_width: float = 1.3     # m: narrower than this is not road for a 0.98 m wide vehicle
    min_lane_width: float = 1.8     # m: lane lines closer together than this are ignored (arrows, zebra stripes)
    max_lane_width: float = 4.8     # m: wider than this between painted lines is more than one lane
    nominal_lane_width: float = 3.0  # m: used when only one side of the lane is visible
    target_position: float = 0.5    # 0 = on the left boundary, 0.5 = centre, 1 = on the right boundary
    max_from_left: float = 0.0      # m, 0 = off. Keep-left on wide unmarked roads: never further than this from the left edge
    max_jump: float = 0.8           # m: biggest sideways step of the target between two rows
    max_miss: int = 4               # rows without road before the search stops (road ended / blocked)
    edge_line_tol: float = 0.7      # m: a painted line this close to the road edge is edge paint, not a lane line
    min_points: int = 4             # rows needed for a fit
    smooth: float = 0.5             # 0..1 weight of the new frame (1 = no smoothing)
    hold_frames: int = 4            # frames the last good lane is kept when the lane is lost
    hole_width: float = 0.3         # m: gaps in the drivable area narrower than this are ignored
    narrow_tol: float = 0.45        # m: a road edge that jumps this far inwards from one row to the next is an obstacle
    stop_for_obstacles: bool = True  # report the lane as blocked where something stands in the vehicle's way
    half_width: float = 0.5         # m: half the vehicle width
    min_clearance: float = 0.4      # m: an obstacle closer than this to the vehicle's side blocks the lane
    debug: bool = False             # keep the per-row measurements in rows["meta"]["debug"]
    edge_memory: int = 50           # frames the position of a road edge is remembered while it is not seen
    edge_relearn: int = 60          # frames something may hide a road edge before it is taken as the new road edge
    continue_past_blocked: bool = False  # True: a claimed obstacle only sets meta["blocked"]; the rows behind it are still
                                         # measured, so a FALSE claim (shadow, mask edge) cannot cut the lane short. The caller
                                         # decides (confirm_blocked) whether the claim is real and then cuts the line itself
    line_anchor: float = 1.2        # a painted line on ONE side: the far (unpainted) boundary is taken at most this many
                                    # lane widths away from it. A shadow or pavement wrongly in the road mask cannot pull the
                                    # lane over to it. 0 = off


def _runs(row):
    """Boolean 1-D array -> start indices, end indices (exclusive) of the True runs."""
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _measure_rows(road, lane, gm, cfg, start_right):
    """Pass 1: for every sampled distance, the raw edges of the drivable area and the painted-line positions."""
    h, w = road.shape
    rows, ref, miss = [], float(start_right), 0
    for z in np.arange(cfg.z_near, cfg.z_far + 1e-6, cfg.z_step):
        v = int(round(float(gm.ground_to_pixel(z, 0.0)[1])))
        if v >= h:                      # below the image: too close to see
            continue
        if v < 0:
            break
        fwd, mpp = gm.row_scale(v)
        if not np.isfinite(fwd):
            break
        a, b = max(0, v - cfg.row_band), min(h, v + cfg.row_band + 1)
        starts, ends = _runs(road[a:b].mean(axis=0) >= 0.5)
        if len(starts) > 1:             # bridge small holes in the mask
            join = np.flatnonzero((starts[1:] - ends[:-1]) * mpp < cfg.hole_width)
            starts, ends = np.delete(starts, join + 1), np.delete(ends, join)
        k = -1
        if len(starts):
            u_ref = gm.cx + ref / mpp   # the drivable run under the reference point, else the nearest one
            gap = np.maximum(0.0, np.maximum(starts - u_ref, u_ref - (ends - 1))) * mpp
            k = int(np.argmin(gap))
            if gap[k] > cfg.max_jump or (ends[k] - starts[k]) * mpp < 0.6:
                k = -1
        if k < 0:
            miss += 1
            if miss > cfg.max_miss and rows:
                break
            continue
        miss = 0
        s, e = int(starts[k]), int(ends[k])
        edge_l, edge_r = (s - gm.cx) * mpp, (e - 1 - gm.cx) * mpp
        ref = min(max(ref, edge_l), edge_r)
        ls, le = _runs(lane[a:b].any(axis=0))
        lines = ((ls + le - 1) / 2.0 - gm.cx) * mpp if len(ls) else np.zeros(0)
        rows.append((fwd, edge_l, edge_r, s > 1, e < w - 1, lines))
    return rows


def lane_rows(road, lane, gm, cfg, start_right=0.0, lane_width=None, road_width=None, near=None):
    """Find the lane the vehicle is in, row by row up the image.

    road, lane : bool arrays (H, W) from TwinLiteNet (drivable area, lane lines)
    start_right: where the vehicle centre line is, metres right of the camera (0 = camera centred)
    lane_width : lane width measured in earlier frames (None = cfg.nominal_lane_width)
    road_width : kerb-to-kerb width measured in earlier frames (None = not known yet)
    near       : (left, right) position of the road edges in the nearest row in the last frames (None = unknown)

    Three steps:
      1. measure the edges of the drivable area in every row;
      2. separate the ROAD EDGES (kerbs) from things standing on the road (people, a parked car): see the
         comment at step 2 below;
      3. place the target in the lane (painted lines, keep-left), measured from the road edges, not from the
         obstacles. Where an obstacle comes closer than cfg.min_clearance to the vehicle's side, the lane is
         BLOCKED and the centre line ends before it.

    Returns a dict of arrays, one entry per accepted row:
      fwd, target (m right of the camera), left, right, closed_l, closed_r, lined_l, lined_r, strong, guess
    plus "meta": {"blocked": distance in m or None, "road_width": kerb-to-kerb width in this frame or None,
                  "near": (left, right) road edge in the nearest row where it was seen, else None,
                  "near_hidden": (left, right) True where something hides the road edge in the nearest row}.
    A boundary is "closed" when its position is known. A row is "strong" when a painted line was used.
    A row is a "guess" when one road edge is outside the image and the road width is not known yet.
    """
    wn = lane_width or cfg.nominal_lane_width
    keys = ("fwd", "target", "left", "right", "closed_l", "closed_r", "lined_l", "lined_r", "strong", "guess")
    out = {k: [] for k in keys}
    meta = {"blocked": None, "road_width": None, "near": (None, None), "near_hidden": (False, False)}
    raw = _measure_rows(road, lane, gm, cfg, start_right)
    if not raw:
        res = {k: np.asarray(v) for k, v in out.items()}
        res["meta"] = meta
        return res
    fwd_a = np.array([r[0] for r in raw])
    el, er = np.array([r[1] for r in raw]), np.array([r[2] for r in raw])
    sl, sr = np.array([r[3] for r in raw], bool), np.array([r[4] for r in raw], bool)

    # ---- step 2: road edges vs obstacles ----
    # A road edge runs on smoothly from one row to the next (0.5 m further away). An edge that suddenly jumps
    # towards the middle of the road is something standing on the road; the road edge is then carried on
    # past it, parallel to the other edge. The first row is compared with where the edges were in the last
    # frames, so somebody close to the camera who hides one side in every row is recognised too.
    n = len(raw)
    kl, kr, known_l, known_r = el.copy(), er.copy(), sl.copy(), sr.copy()
    obs_l, obs_r = np.full(n, np.nan), np.full(n, np.nan)
    tol, step = cfg.narrow_tol, 0.0
    for i in range(n):
        if i == 0:
            pl, pr = (near if near is not None else (None, None))
            jump = 1.5 * tol            # the remembered position is less exact than the row next door
        else:
            drift = [e[i] - e[i - 1] for e, seen, obs in ((el, sl, obs_l), (er, sr, obs_r))
                     if seen[i] and seen[i - 1] and not np.isfinite(obs[i - 1]) and abs(e[i] - e[i - 1]) < tol]
            if drift:                   # sideways drift of the road between the two rows
                step = float(np.mean(drift))
            pl = kl[i - 1] + step if known_l[i - 1] else None
            pr = kr[i - 1] + step if known_r[i - 1] else None
            jump = tol
        if sl[i]:
            if pl is not None and el[i] > pl + jump:
                obs_l[i], kl[i] = el[i], pl
        elif pl is not None:            # edge outside the image: it is at least as far out as the image border
            kl[i], known_l[i] = min(pl, el[i]), True
        if sr[i]:
            if pr is not None and er[i] < pr - jump:
                obs_r[i], kr[i] = er[i], pr
        elif pr is not None:
            kr[i], known_r[i] = max(pr, er[i]), True
    # direction of the road (a row cuts the road at an angle when it turns: row width = road width * stretch)
    stretch = np.ones(n)
    if n >= 3:
        mid = 0.5 * (kl + kr)
        stretch = np.sqrt(1.0 + np.polyval(np.polyder(np.polyfit(fwd_a, mid, 2 if n >= 6 else 1)), fwd_a) ** 2)
    real = sl & sr & ~np.isfinite(obs_l) & ~np.isfinite(obs_r)      # rows where both road edges were really seen
    if real.sum() >= 4:                 # the nearest rows are the most exact ones
        meta["road_width"] = float(np.median(((er - el) / stretch)[np.flatnonzero(real)[:4]]))
    meta["near"] = (float(el[0]) if sl[0] and not np.isfinite(obs_l[0]) else None,
                    float(er[0]) if sr[0] and not np.isfinite(obs_r[0]) else None)
    meta["near_hidden"] = (bool(np.isfinite(obs_l[0])), bool(np.isfinite(obs_r[0])))
    if road_width:                      # a road edge that is still unknown: the other edge and the remembered width
        for i in range(n):
            if known_r[i] and not known_l[i]:
                kl[i], known_l[i] = min(kr[i] - road_width * stretch[i], el[i]), True
            elif known_l[i] and not known_r[i]:
                kr[i], known_r[i] = max(kl[i] + road_width * stretch[i], er[i]), True

    if cfg.debug:
        meta["debug"] = {"fwd": fwd_a, "edge_l": el, "edge_r": er, "seen_l": sl, "seen_r": sr, "kerb_l": kl.copy(),
                         "kerb_r": kr.copy(), "obs_l": obs_l, "obs_r": obs_r, "near": near, "road_width": road_width}

    # ---- step 3: the lane and the target in every row ----
    ref, ref_frac = float(start_right), None
    last = {True: None, False: None}        # last accepted (fwd, target, fraction across the road) per row kind
    for i, (fwd, _, _, _, _, lc) in enumerate(raw):
        edge_l, edge_r = float(kl[i]), float(kr[i])
        seen_l, seen_r = bool(known_l[i]), bool(known_r[i])
        road_w = edge_r - edge_l
        both_seen = seen_l and seen_r and road_w > 0.2
        if ref_frac is not None and both_seen:      # stay in the same lane when the road curves
            ref = edge_l + ref_frac * road_w
        ref = min(max(ref, edge_l), edge_r)
        left, right, closed_l, closed_r = edge_l, edge_r, seen_l, seen_r

        # painted lines tighten the boundaries (nearest line on each side of the reference)
        lined_l = lined_r = False
        if len(lc):
            # only lines ON the road divide it into lanes; paint along the road edge (kerb) is just the edge
            lc = lc[(lc > edge_l + cfg.edge_line_tol) & (lc < edge_r - cfg.edge_line_tol)]
        if len(lc):
            cand_l = lc[lc < ref - 0.2]
            cand_r = lc[lc > ref + 0.2]
            nl = float(cand_l.max()) if len(cand_l) else None
            nr = float(cand_r.min()) if len(cand_r) else None
            l2, r2 = (nl if nl is not None else left), (nr if nr is not None else right)
            if r2 - l2 >= cfg.min_lane_width:       # closer together = arrows, zebra stripes: ignore
                if nl is not None:
                    left, closed_l, lined_l = nl, True, True
                if nr is not None:
                    right, closed_r, lined_r = nr, True, True
        strong = lined_l or lined_r
        if cfg.line_anchor > 0 and lined_r != lined_l:
            # ONE painted line (e.g. the dashed centre line) and a road edge on the other side. The lane is one lane wide
            # from the painted line; when the road edge is much further away than that, it is not the edge of this lane
            # (shadow / pavement / parking in the road mask), so it is not used to place the target.
            cap = cfg.line_anchor * wn
            if lined_r and right - left > cap:
                left, closed_l = right - cap, False     # not a measured boundary: the target is measured from the line only
            elif lined_l and right - left > cap:
                right, closed_r = left + cap, False

        width = right - left
        if width < cfg.min_road_width:
            continue
        open_l, open_r = closed_l, closed_r         # which sides the target is measured from
        if strong and width > cfg.max_lane_width:
            # too wide for one lane (a dashed line has a gap here, or one side has no line): measure one
            # lane width from ONE boundary. A painted line within a lane width of the vehicle wins over
            # an unpainted road edge (kerb, parked cars); between two painted lines the nearer one wins.
            near_l, near_r = ref - left, right - ref
            if lined_l and lined_r:
                use_left = near_l <= near_r
            elif lined_l:
                use_left = near_l <= wn or not closed_r
            else:
                use_left = not (near_r <= wn or not closed_l)
            if use_left and closed_l:
                open_r = False
            elif closed_r:
                open_l = False
        guess = False
        if open_l and open_r:
            target = left + cfg.target_position * width
            if cfg.max_from_left > 0:
                target = min(target, left + cfg.max_from_left)
        elif open_l or open_r:
            # only one side to measure from: the other is a lane width (painted lines) or road width (no lines) away
            wo = wn if strong else road_width
            if wo is None:
                wo, guess = cfg.nominal_lane_width, True
            lo = left if open_l else right - wo
            target = lo + cfg.target_position * wo
            if cfg.max_from_left > 0:
                target = min(target, lo + cfg.max_from_left)
        else:                           # road fills the whole row: no information about where the lane is
            continue

        # Something standing on the road closer than min_clearance to where the vehicle's side will pass:
        # the lane is blocked from here on. The target is NOT moved sideways to squeeze past: the camera
        # cannot see an obstacle any more once it is beside the vehicle, so swerving round it is left to
        # Nav2 (which remembers obstacles in its costmap) or to the driver.
        if cfg.stop_for_obstacles and (
                (np.isfinite(obs_l[i]) and obs_l[i] > target - cfg.half_width - cfg.min_clearance) or
                (np.isfinite(obs_r[i]) and obs_r[i] < target + cfg.half_width + cfg.min_clearance)):
            if meta["blocked"] is None:
                meta["blocked"] = float(fwd)
            if not cfg.continue_past_blocked:
                break

        tfrac = (target - edge_l) / road_w if both_seen else None
        # sudden sideways step = wrong row. Strong rows are only compared with strong rows.
        prev = last[True] if strong else (last[False] or last[True])
        if prev is not None:
            expect = edge_l + prev[2] * road_w if (prev[2] is not None and both_seen) else prev[1]
            if abs(target - expect) > cfg.max_jump * max(1.0, (fwd - prev[0]) / cfg.z_step / 2.0):
                continue
        last[strong] = (fwd, target, tfrac)
        if strong or width <= cfg.max_lane_width:   # this row tells us where our lane is
            ref = target
        ref_frac = (ref - edge_l) / road_w if both_seen else None
        for key, val in zip(keys, (fwd, target, left, right, closed_l, closed_r, lined_l, lined_r, strong, guess)):
            out[key].append(val)
    res = {k: np.asarray(v) for k, v in out.items()}
    res["meta"] = meta
    return res


def _polyfit(z, x, order, w, bend_penalty=0.0):
    """Weighted least squares x = c0 + c1*z (+ c2*z^2). bend_penalty pulls c2 towards 0, so the line only
    bends when enough rows over a long enough distance say so. Returns (c0, c1, c2)."""
    A = np.stack([np.ones_like(z), z] + ([z * z] if order == 2 else []), axis=1) * w[:, None]
    b = x * w
    if order == 2 and bend_penalty > 0:
        A = np.vstack([A, [0.0, 0.0, math.sqrt(bend_penalty)]])
        b = np.append(b, 0.0)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(c[0]), float(c[1]), float(c[2]) if order == 2 else 0.0


def fit_centerline(fwd, target, strong=None, guess=None, min_points=4, bend_penalty=30.0):
    """Weighted fit right(fwd) = c0 + c1*fwd + c2*fwd^2 with outlier rejection.
    If at least 3 rows used a painted line ("strong"), rows that only saw the road edges are kept
    only where they agree with the painted lines.
    Returns ((c0, c1, c2), rms, number of points used) or (None, None, 0)."""
    fwd, target = np.asarray(fwd, dtype=np.float64), np.asarray(target, dtype=np.float64)
    keep = np.ones(len(fwd), bool)
    if guess is not None and len(guess) == len(fwd):
        sure = ~np.asarray(guess, bool)
        if sure.sum() >= min_points:        # enough rows with a measured position: drop the guessed ones
            keep = sure
    if strong is not None and len(strong) == len(fwd) and keep.all():
        strong = np.asarray(strong, bool)
        if 3 <= strong.sum() < len(fwd):
            order = 1 if np.ptp(fwd[strong]) < 5.0 else 2
            p = np.polyfit(fwd[strong], target[strong], order)
            keep = strong | (np.abs(target - np.polyval(p, fwd)) < 0.6)
    coef, rms = None, None
    for _ in range(2):
        n = int(keep.sum())
        if n < 3:
            return None, None, 0
        span = fwd[keep].max() - fwd[keep].min()
        order = 2 if (n >= 6 and span >= 5.0) else 1
        coef = _polyfit(fwd[keep], target[keep], order, 1.0 / np.maximum(fwd[keep], 1.0), bend_penalty)
        res = target - (coef[0] + coef[1] * fwd + coef[2] * fwd ** 2)
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        bad = keep & (np.abs(res) > max(0.30, 2.5 * rms))
        if not bad.any():
            break
        keep &= ~bad
    return coef, rms, int(keep.sum())


@dataclass
class LaneEstimate:
    valid: bool = False
    confidence: float = 0.0             # 0..1
    coef: tuple = (0.0, 0.0, 0.0)       # right(fwd) = c0 + c1*fwd + c2*fwd^2, metres, camera ground frame
    z_min: float = 0.0                  # the centre line is trusted between z_min and z_max
    z_max: float = 0.0
    width: float = 0.0                  # lane width, m (0 = not measured)
    lined: float = 0.0                  # 0..1 share of rows where a painted line was used
    blocked: float = 0.0                # m ahead of the camera where the lane is blocked (0 = not blocked)
    blocked_raw: float = 0.0            # what the lane masks claimed, before the depth / object check (0 = nothing)
    blocked_state: str = ""             # "", "confirmed", "unconfirmed" (dropped), "unverified" (depth blind: kept)
    rows: dict = field(default_factory=dict)   # raw rows from lane_rows (for drawing)

    def right_at(self, fwd):
        c0, c1, c2 = self.coef
        return c0 + c1 * fwd + c2 * fwd * fwd

    def slope_at(self, fwd):
        return self.coef[1] + 2.0 * self.coef[2] * fwd


class LaneTracker:
    """Keeps the lane estimate stable from frame to frame."""

    def __init__(self, cfg=None):
        self.cfg = cfg or LaneConfig()
        self.est = LaneEstimate()
        self.miss = 0
        self.width = None           # lane width (m), learned
        self.road_width = None      # kerb-to-kerb road width (m), learned
        self.widths = collections.deque(maxlen=40)
        self.near = [None, None]    # left / right road edge in the nearest row (m right of the camera)
        self.near_age = [10 ** 6, 10 ** 6]
        self.near_hidden = [0, 0]

    def update(self, road, lane, gm, start_right=0.0):
        cfg = self.cfg
        near = tuple(v if age <= cfg.edge_memory else None for v, age in zip(self.near, self.near_age))
        rows = lane_rows(road, lane, gm, cfg, start_right, self.width, self.road_width, near)
        meta = rows["meta"]
        for k in (0, 1):                        # remember where each road edge is in the nearest row
            self.near_age[k] += 1
            seen, hidden = meta["near"][k], meta["near_hidden"][k]
            if seen is not None:
                self.near[k] = seen if near[k] is None else 0.5 * self.near[k] + 0.5 * seen
                self.near_age[k], self.near_hidden[k] = 0, 0
            elif hidden:                        # hidden for a long time: it is not passing by, the road changed
                self.near_hidden[k] += 1
                if self.near_hidden[k] > cfg.edge_relearn:
                    self.near[k], self.near_age[k], self.near_hidden[k] = None, 10 ** 6, 0
                else:
                    self.near_age[k] = 0        # still tracking the same hidden edge
        if meta["road_width"] is not None:      # median of the last measurements: one odd frame changes nothing
            self.widths.append(meta["road_width"])
            self.road_width = float(np.median(self.widths))
        n_rows = len(rows["fwd"])
        coef, used = None, 0
        if n_rows >= cfg.min_points:
            coef, rms, used = fit_centerline(rows["fwd"], rows["target"], rows["strong"], rows["guess"], cfg.min_points)
        # the last frames followed painted lines and now there are (almost) none: a dashed line has a
        # gap, do not jump to the middle of the road at once - hold the last lane for a few frames
        # (not needed with keep-left: there the target is in the same place with or without the line)
        lost_lines = cfg.max_from_left <= 0 and self.est.valid and self.est.lined > 0.2 and n_rows \
            and rows["strong"].sum() < 3 and self.miss < cfg.hold_frames
        if coef is None or used < cfg.min_points or lost_lines:
            self.miss += 1
            if self.est.valid and self.miss <= cfg.hold_frames:      # short drop-out: keep the last lane
                self.est.confidence *= 0.8
                self.est.rows = rows
            else:
                self.est = LaneEstimate(rows=rows)
            self.est.blocked = self.est.blocked_raw = meta["blocked"] or 0.0
            return self.est
        self.miss = 0
        z_min, z_max = float(rows["fwd"].min()), float(rows["fwd"].max())
        expected = (cfg.z_far - cfg.z_near) / cfg.z_step + 1
        conf = min(1.0, used / (0.6 * expected)) * min(1.0, (z_max - z_min) / 5.0) * math.exp(-rms / 0.5)
        if rows["guess"].mean() > 0.5:      # mostly rows where one road edge was out of view and the width unknown
            conf *= 0.5
        seen = rows["closed_l"] & rows["closed_r"]
        both = seen & ((rows["right"] - rows["left"]) <= cfg.max_lane_width)
        if both.any():
            wm = float(np.median((rows["right"] - rows["left"])[both]))
            self.width = wm if self.width is None else 0.8 * self.width + 0.2 * wm
        a = cfg.smooth if self.est.valid else 1.0
        old = self.est
        self.est = LaneEstimate(
            valid=True,
            confidence=a * conf + (1 - a) * old.confidence,
            coef=tuple(a * n + (1 - a) * o for n, o in zip(coef, old.coef)),
            z_min=z_min, z_max=z_max,
            width=self.width or 0.0,
            lined=a * float(rows["strong"].mean()) + (1 - a) * old.lined,
            blocked=meta["blocked"] or 0.0, blocked_raw=meta["blocked"] or 0.0,
            rows=rows)
        return self.est


class BlockedCheck:
    """Decides whether a BLOCKED claim of the lane masks is real.

    The masks say "blocked" where the road edge jumps inwards (lane_rows). That also happens for a shadow, a
    patch of wrong mask or the end of the visible road, with nothing standing there. So the claim is only kept
    when something else sees a real obstacle at about that distance: the depth guard (3D points standing out of the
    road plane) or a confirmed object (YOLO + tracker) in the driving corridor.

      dists   : distances (m ahead of the camera) of obstacles seen by those two (99 = none)
      quality : depth quality 0..1. Below min_quality the depth cannot tell, the claim is KEPT (unverified).
    Returns (blocked distance, state). If the obstacle is nearer than the claim, the nearer distance is used.
    """

    def __init__(self, tol_abs=2.0, tol_rel=0.15, min_quality=0.5, hold=3):
        self.tol_abs, self.tol_rel, self.min_quality, self.hold = tol_abs, tol_rel, min_quality, hold
        self.keep = 0
        self.last = 0.0

    def update(self, raw, dists, quality):
        if raw <= 0.0:
            if self.keep > 0:               # the claim vanished for a picture or two: keep what was confirmed
                self.keep -= 1
                return self.last, "confirmed"
            return 0.0, ""
        if quality < self.min_quality:
            return raw, "unverified"
        tol = self.tol_abs + self.tol_rel * raw
        near = min([d for d in dists if d <= raw + tol] or [99.0])
        if near < 99.0:
            self.keep, self.last = self.hold, min(raw, near)
            return self.last, "confirmed"
        if self.keep > 0:
            self.keep -= 1
            return self.last, "confirmed"
        return 0.0, "unconfirmed"


def guidance(est, wheelbase=1.95, cam_x=1.85, cam_y=0.0, lookahead=5.0, max_steer=math.atan(1.95 / 3.0)):
    """Pure pursuit on the centre line.

    cam_x / cam_y: camera position ahead of / left of base_link (rear axle centre).
    lookahead    : distance from the rear axle to the point the vehicle aims at (m). Shorter = follows curves
                   more exactly but steers harder; it cannot be shorter than cam_x + z_near (first visible row).
    Returns dict: steering (rad, + = left), lateral_error (m, + = lane centre is left of the vehicle),
    heading_error (rad, + = lane turns left), curvature (1/m, + = left), lookahead (m actually used),
    blocked (m from the FRONT of the camera to where the lane is blocked, 0 = free).
    """
    if not est.valid:
        return {"steering": 0.0, "lateral_error": 0.0, "heading_error": 0.0, "curvature": 0.0, "lookahead": 0.0,
                "blocked": est.blocked}
    zt = min(max(lookahead - cam_x, est.z_min), est.z_max)
    x, y = zt + cam_x, cam_y - est.right_at(zt)                 # aim point in base_link
    steer = math.atan2(2.0 * wheelbase * y, x * x + y * y)
    slope = est.slope_at(est.z_min)
    return {
        "steering": max(-max_steer, min(max_steer, steer)),
        "lateral_error": cam_y - est.right_at(est.z_min),
        "heading_error": -math.atan(slope),
        "curvature": -2.0 * est.coef[2] / (1.0 + slope * slope) ** 1.5,
        "lookahead": math.hypot(x, y),
        "blocked": est.blocked,
    }


def estimate_horizon(road, min_rows=12):
    """Image row (pixels from the top) of the horizon, from ONE drivable-area mask of a straight road:
    the left and the right road edge are straight lines in the image and meet at the horizon.
    Returns None when the edges are not two clear straight lines (curve, junction, people on the edge).
    Use the median over many frames. From the row: pitch = atan((cy - row) / fy), + = camera looks down."""
    h, w = road.shape
    rows = np.flatnonzero(road.any(axis=1))
    if len(rows) < 3 * min_rows:
        return None
    top, bot = int(rows[0]), int(rows[-1])
    v0, v1 = int(top + 0.15 * (bot - top)), int(bot - 0.05 * (bot - top))   # skip the far tip and the very bottom
    left, right, centre = [], [], None
    gap = max(3, int(0.03 * w))                 # holes narrower than this inside the road are bridged
    for v in range(v1, v0, -max(1, (v1 - v0) // 80)):
        s, e = _runs(road[v])
        if not len(s):
            continue
        join = np.flatnonzero(s[1:] - e[:-1] < gap)
        s, e = np.delete(s, join + 1), np.delete(e, join)
        if centre is None:
            k = int(np.argmax(e - s))
        else:
            k = int(np.argmin(np.maximum(0, np.maximum(s - centre, centre - (e - 1)))))
        a, b = int(s[k]), int(e[k]) - 1
        centre = 0.5 * (a + b)
        if a > 1:
            left.append((v, a))
        if b < w - 2:
            right.append((v, b))

    def line(pts):
        """Robust straight line u = k*v + c (median of pairwise slopes, then least squares on the inliers)."""
        if len(pts) < min_rows:
            return None
        v, u = np.array(pts, dtype=np.float64).T
        i, j = np.triu_indices(len(v), 1)
        ok = v[i] != v[j]
        k = float(np.median((u[i][ok] - u[j][ok]) / (v[i][ok] - v[j][ok])))
        c = float(np.median(u - k * v))
        inl = np.abs(u - (k * v + c)) < max(2.0, 0.006 * w)
        if inl.sum() < max(min_rows, 0.6 * len(v)):
            return None
        k, c = np.polyfit(v[inl], u[inl], 1)
        return float(k), float(c)

    ll, lr = line(left), line(right)
    if ll is None or lr is None or lr[0] - ll[0] < 0.3:     # the road must get wider towards the bottom
        return None
    vh = (ll[1] - lr[1]) / (lr[0] - ll[0])
    if not (0.1 * h < vh < v0):
        return None
    return float(vh)


def centerline_points(est, gm, step=0.5):
    """Centre line as Nx3 points in the camera optical frame (for a nav_msgs/Path or drawing)."""
    if not est.valid or est.z_max <= est.z_min:
        return np.zeros((0, 3), np.float32)
    fwd = np.arange(est.z_min, est.z_max + 1e-6, step)
    x, y, z = gm.ground_to_optical(fwd, est.right_at(fwd))
    return np.stack([x, y, z], axis=1).astype(np.float32)


def draw_lane(vis, est, gm, g=None):
    """Draw boundaries (dots), centre line and steering text on a BGR image (in place)."""
    import cv2
    rows = est.rows
    if rows and len(rows.get("fwd", ())):
        for key, col in (("left", (255, 160, 0)), ("right", (255, 160, 0))):
            u, v = gm.ground_to_pixel(rows["fwd"], rows[key])
            closed = rows["closed_l"] if key == "left" else rows["closed_r"]
            for uu, vv, ok in zip(u, v, closed):
                if ok:
                    cv2.circle(vis, (int(uu), int(vv)), 4, col, -1)
    usable = est.valid and est.confidence >= 0.25            # same limit as the behaviour planner: below it the lane is not used
    if usable:
        fwd = np.arange(est.z_min, est.z_max + 1e-6, 0.25)
        u, v = gm.ground_to_pixel(fwd, est.right_at(fwd))
        pts = np.stack([u, v], axis=1).round().astype(np.int32)
        cv2.polylines(vis, [pts], False, (0, 255, 255), 3)
    if est.blocked > 0:                                 # red bar across the lane where it is blocked
        c = est.right_at(est.blocked) if est.valid else 0.0
        (u1, u2), (v1, _) = gm.ground_to_pixel(np.array([est.blocked] * 2), np.array([c - 1.0, c + 1.0]))
        cv2.line(vis, (int(u1), int(v1)), (int(u2), int(v1)), (0, 0, 255), 4)
    elif est.blocked_raw > 0 and est.valid:             # the masks claimed a block, nothing real was seen there: thin grey bar
        c = est.right_at(min(est.blocked_raw, est.z_max))
        (u1, u2), (v1, _) = gm.ground_to_pixel(np.array([est.blocked_raw] * 2), np.array([c - 1.0, c + 1.0]))
        cv2.line(vis, (int(u1), int(v1)), (int(u2), int(v1)), (170, 170, 170), 1)
    if g is not None:
        h = vis.shape[0]
        if est.valid and not usable:
            txt = f"lane: LOW CONFIDENCE {est.confidence:.2f}, not used"
        elif est.valid:
            side = "LEFT" if g["steering"] > 0 else "RIGHT"
            txt = (f"lane: steer {abs(math.degrees(g['steering'])):.1f} deg {side}  offset {g['lateral_error']:+.2f} m  "
                   f"conf {est.confidence:.2f}")
        else:
            txt = "lane: NOT FOUND"
        if est.blocked > 0:
            txt += f"  BLOCKED at {est.blocked:.0f} m" + (" (depth blind)" if est.blocked_state == "unverified" else "")
        elif est.blocked_raw > 0:
            txt += "  (mask edge at %.0f m ignored: no obstacle seen)" % est.blocked_raw
        cv2.putText(vis, txt, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(vis, txt, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis
