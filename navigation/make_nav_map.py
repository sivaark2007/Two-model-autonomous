#!/usr/bin/env python3
"""make_nav_map.py - clean an RTAB-Map 2D export so Nav2 can plan on it.

RTAB-Map projects camera clouds in fan-shaped strips, which leaves many small UNKNOWN holes inside
the road. Nav2's planner (allow_unknown: false) treats those as walls, so goals on them fail.
This fills unknown gaps inside/between free areas (morphological closing) and keeps occupied cells.
Also writes waypoints_nav.yaml: waypoints moved onto free road with clearance.
The original map and waypoints.yaml are not changed.

  python3 make_nav_map.py ~/maps/loop1_2d.yaml            -> ~/maps/loop1_2d_nav.yaml/.pgm
  python3 make_nav_map.py ~/maps/loop1_2d.yaml --close 1.0
"""
import argparse
import os

import cv2
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("map_yaml")
ap.add_argument("--close", type=float, default=0.8, help="fill unknown gaps up to this size (m)")
ap.add_argument("--resolution", type=float, default=0.1, help="output grid size (m), coarser = faster planning")
ap.add_argument("--despeckle", type=float, default=0.5, help="remove occupied blobs smaller than this (m2), 0 = off (0.5 needed for loop1)")
ap.add_argument("--clearance", type=float, default=1.0, help="min free space around a waypoint (m)")
ap.add_argument("--max-snap", type=float, default=6.0, help="max distance a waypoint may be moved (m)")
ap.add_argument("--waypoints", default=os.path.expanduser("~/maps/waypoints.yaml"))
a = ap.parse_args()

src = os.path.abspath(os.path.expanduser(a.map_yaml))
meta = yaml.safe_load(open(src))
img_path = os.path.join(os.path.dirname(src), meta["image"])
m = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
res = meta["resolution"]

occ = m < 50            # 0 = occupied
free = m > 250          # 254 = free, 205 = unknown
k = int(round(a.close / res)) | 1
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
filled = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, kern).astype(bool)

out = np.full_like(m, 205)
out[filled] = 254
out[occ] = 0

# remove tiny isolated occupied specks (depth noise on the road) - real obstacles are seen live anyway
if a.despeckle > 0:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(occ.astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] * res * res < a.despeckle
    small[0] = False
    out[small[lab] & occ] = 254
    print(f"despeckle: removed {int(small[1:].sum())} of {n - 1} occupied blobs smaller than {a.despeckle} m2")

# coarser grid for the planner: occupied if any occupied, free if mostly free
f = int(round(a.resolution / res))
if f > 1:
    h0, w0 = (out.shape[0] // f) * f, (out.shape[1] // f) * f
    # keep the map's bottom-left (origin) corner: crop rows from the top
    blk = out[out.shape[0] - h0:, :w0].reshape(h0 // f, f, w0 // f, f)
    o = np.full((h0 // f, w0 // f), 205, np.uint8)
    o[(blk == 254).mean(axis=(1, 3)) >= 0.5] = 254
    o[(blk == 0).any(axis=(1, 3))] = 0
    out, m, res = o, o, res * f
    meta["resolution"] = round(res, 4)
base, _ = os.path.splitext(src)
dst_yaml, dst_pgm = base + "_nav.yaml", base + "_nav.pgm"
cv2.imwrite(dst_pgm, out)
meta["image"] = os.path.basename(dst_pgm)
# 205 must stay UNKNOWN: (255-205)/255 = 0.196, so free_thresh has to be below that.
# (loop1_2d.yaml has free_thresh 0.25, which turns every unknown cell into FREE space.)
meta["mode"], meta["negate"] = "trinary", 0
meta["occupied_thresh"], meta["free_thresh"] = 0.65, 0.1
with open(dst_yaml, "w") as f:
    yaml.safe_dump(meta, f, sort_keys=False)

print(f"free {free.mean() * 100:.1f}% -> {filled.mean() * 100:.1f}%  (closing {k * a.close / k:.2f} m, grid {res:.2f} m)")
print(f"wrote {dst_yaml}")

if os.path.exists(a.waypoints):
    # move each waypoint to the nearest cell with >= --clearance metres of free space around it
    h = m.shape[0]
    ox, oy = meta["origin"][:2]
    clear = cv2.distanceTransform((out == 254).astype(np.uint8), cv2.DIST_L2, 5) * res
    ok = clear >= a.clearance
    snapped = {}
    for n, p in yaml.safe_load(open(a.waypoints)).items():
        u, v = int((p["x"] - ox) / res), int(h - 1 - (p["y"] - oy) / res)
        r = int(a.max_snap / res)
        v0, u0 = max(0, v - r), max(0, u - r)
        win = ok[v0:v + r + 1, u0:u + r + 1]
        ys, xs = np.nonzero(win)
        if len(xs) == 0:
            print(f"  waypoint {n}: NO free spot within {a.max_snap} m - record it again in the middle of the road")
            snapped[n] = p
            continue
        j = np.argmin((xs + u0 - u) ** 2 + (ys + v0 - v) ** 2)
        nu, nv = int(xs[j] + u0), int(ys[j] + v0)
        nx, ny = round(ox + nu * res, 2), round(oy + (h - 1 - nv) * res, 2)
        moved = ((nx - p["x"]) ** 2 + (ny - p["y"]) ** 2) ** 0.5
        snapped[n] = {"x": nx, "y": ny}
        print(f"  waypoint {n}: ({p['x']}, {p['y']}) -> ({nx}, {ny})  moved {moved:.1f} m, clearance {clear[nv, nu]:.1f} m")
    # <name>.yaml -> <name>_nav.yaml next to it: waypoints.yaml still gives waypoints_nav.yaml, loop2_waypoints.yaml gives
    # loop2_waypoints_nav.yaml (before 21 Dec every map wrote ~/maps/waypoints_nav.yaml, over the one of the map before)
    wp_out = os.path.splitext(a.waypoints)[0] + "_nav.yaml"
    with open(wp_out, "w") as f:
        yaml.safe_dump(snapped, f, sort_keys=False)
    print(f"wrote {wp_out}")
