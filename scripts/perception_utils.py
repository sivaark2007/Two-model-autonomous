"""Pure-numpy helpers for perception_node.py (no ROS / torch imports, easy to test)."""
import math

import numpy as np

_CH = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3, "mono8": 1}


def image_to_numpy(msg):
    """sensor_msgs/Image -> numpy array (H,W,C) / (H,W); handles row padding."""
    h, w, enc = msg.height, msg.width, msg.encoding
    if enc == "32FC1":
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape(h, msg.step // 4)
        return arr[:, :w]
    ch = _CH[enc]
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)[:, : w * ch]
    return arr.reshape(h, w, ch) if ch > 1 else arr.reshape(h, w)


def to_bgr(arr, enc):
    if enc == "bgra8":
        return arr[:, :, :3]
    if enc == "bgr8":
        return arr
    if enc == "rgba8":
        return arr[:, :, [2, 1, 0]]
    if enc == "rgb8":
        return arr[:, :, ::-1]
    raise ValueError(f"unsupported encoding {enc}")


def backproject(depth, fx, fy, cx, cy, mask=None, stride=4, zmin=0.5, zmax=15.0, u0=0, v0=0):
    """Depth image (metres, optical frame z-forward) -> Nx3 points [x right, y down, z fwd].
    u0, v0 = pixel offset of `depth` inside the full image (for ROI crops)."""
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    if mask is not None:
        ok &= mask[::stride, ::stride]
    z = z[ok].astype(np.float32)
    u = us[ok] + u0
    v = vs[ok] + v0
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def nearest_surface(z, min_frac=0.04, min_points=5):
    """Distance of the nearest real surface in a set of depth values (metres), or None.

    The nearest depth around which at least min_frac of all values (and at least min_points) lie close
    together. A few stray near values (depth noise) are too few to count; a thin object in front of a far
    background (a pole, a bicycle seen from the side) is enough. "Close together" is 0.4 m, more at long
    range where stereo depth is less exact. Returns the middle value of that group."""
    z = np.sort(np.asarray(z, dtype=np.float32))
    n = len(z)
    if n < min_points:
        return None
    need = max(min_points, int(np.ceil(min_frac * n)))
    window = np.maximum(0.4, 0.06 * z)
    count = np.searchsorted(z, z + window, side="right") - np.arange(n)     # values in [z[i], z[i] + window]
    hit = np.nonzero(count >= need)[0]
    if len(hit) == 0:
        return None
    i = int(hit[0])
    g = z[i:i + int(count[i])]                     # already sorted: its median is the middle value(s)
    m = len(g)
    return float(g[m // 2]) if m % 2 else float(0.5 * (float(g[m // 2 - 1]) + float(g[m // 2])))


def object_points(depth, box, intr, stride=3, band=0.8, zmin=0.5, zmax=15.0, shrink=0.15):
    """3D points of one detection. Returns (points Nx3, distance) or (None, None).

    The distance is the nearest real surface in the central part of the box (see nearest_surface), so a thin
    object is not mistaken for the background behind it. The points are everything within +-band metres of
    that distance over the FULL width of the box, so the sides of a wide object are kept: they are what
    reaches into the driving corridor first. Top and bottom of the box are still cut by `shrink` (the bottom
    edge would add ground in front of the object)."""
    fx, fy, cx, cy = intr
    h, w = depth.shape
    bx1, by1, bx2, by2 = box
    dx, dy = (bx2 - bx1) * shrink, (by2 - by1) * shrink
    x1, x2 = int(max(0, bx1 + dx)), int(min(w, bx2 - dx))
    y1, y2 = int(max(0, by1 + dy)), int(min(h, by2 - dy))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None, None
    centre = depth[y1:y2:stride, x1:x2:stride]
    z = centre[np.isfinite(centre) & (centre > zmin) & (centre < zmax)]
    ref = nearest_surface(z)
    if ref is None:
        return None, None
    fx1, fx2 = int(max(0, bx1)), int(min(w, bx2))
    pts = backproject(depth[y1:y2, fx1:fx2], fx, fy, cx, cy, None, stride, zmin, zmax, u0=fx1, v0=y1)
    pts = pts[np.abs(pts[:, 2] - ref) < band]
    if len(pts) < 5:
        return None, None
    return pts, ref


def ground_range_points(box, intr, cam_height, horizon, zmax=15.0, zmin=0.5, min_rows=3.0):
    """A detection that has NO usable depth (glare, saturation, dark, depth holes) is still a detection. Where its
    bottom edge meets the picture says how far it is IF it stands on flat ground: z = fy * camera height / (rows
    between the horizon and the bottom edge). Returns (points Nx3, distance) like object_points(), or (None, None)
    when the box is not on the ground in front of us, or further than zmax. Rough (a slope or a tilted camera shifts
    it), but "somebody about 4 m ahead" is much safer than "nothing there"."""
    fx, fy, cx, cy = intr
    bx1, _, bx2, by2 = box
    rows = by2 - horizon
    if rows < min_rows:
        return None, None
    z = fy * cam_height / rows
    if not (zmin <= z < zmax):
        return None, None
    xs = np.linspace((bx1 - cx) * z / fx, (bx2 - cx) * z / fx, 5)
    return np.stack([xs, np.zeros(5), np.full(5, z)], axis=1).astype(np.float32), float(z)


def _percentiles(a, qs):
    """np.percentile(a, qs) (method "linear") for a 1-D array, without numpy's per-call overhead: one partition."""
    n = len(a)
    pos = [q / 100.0 * (n - 1) for q in qs]
    idx = sorted({int(math.floor(p)) for p in pos} | {min(n - 1, int(math.floor(p)) + 1) for p in pos})
    part = np.partition(a, idx)
    out = []
    for p in pos:
        lo = int(math.floor(p))
        hi = min(n - 1, lo + 1)
        f = p - lo
        out.append(float(part[lo]) + (float(part[hi]) - float(part[lo])) * f)
    return out


def object_extent(pts, cam_x=0.0, cam_y=0.0):
    """Where one object is for the driving rules, in the VEHICLE frame (x forward from the rear axle, y left):
    (nearest distance forward, left side, right side) in metres. pts = its points from object_points()
    (camera frame: x right, z forward). A few stray points at the edges are left out (2nd / 98th percentile).
    cam_x, cam_y = where the camera sits on the vehicle."""
    z = _percentiles(pts[:, 2], [5])[0]
    right, left = _percentiles(pts[:, 0], [98, 2])
    return float(z + cam_x), float(cam_y - left), float(cam_y - right)


def nearest_in_corridor(pts, half_width=0.9, zmax=15.0):
    """Smallest forward distance among points inside the driving corridor (99 = none)."""
    if pts is None or len(pts) == 0:
        return 99.0
    m = (np.abs(pts[:, 0]) < half_width) & (pts[:, 2] > 0) & (pts[:, 2] < zmax)
    return float(pts[m, 2].min()) if m.any() else 99.0
