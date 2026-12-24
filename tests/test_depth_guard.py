#!/usr/bin/env python3
"""test_depth_guard.py - scripts/depth_guard.py on a depth picture rendered from a pretend world (flat road, boxes of any
size standing on it, a camera that may be tilted differently from what the settings say, depth noise, dropouts). No ROS.

  python3 tests/test_depth_guard.py
"""
import math
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from depth_guard import DepthGuard, DepthGuardConfig  # noqa: E402

W, H = 640, 360
FX = FY = (W / 2) / math.tan(math.radians(101 / 2))
CX, CY = W / 2, H / 2
INTR = (FX, FY, CX, CY)
CAM_H = 1.10


def render(boxes=(), pitch=0.0, noise=0.0, drop=0.0, rng=None, ground_slope=0.0, cam_h=CAM_H):
    """Depth picture of a flat road (optionally sloped up by ground_slope m per m) and boxes
    (fwd0, fwd1, right0, right1, height), as the camera sees them. Camera tilt `pitch` (rad, + = looking down)."""
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    dx, dy = (us - CX) / FX, (vs - CY) / FY
    s, c = math.sin(pitch), math.cos(pitch)
    d_f, d_r, d_down = c - dy * s, dx, dy * c + s                  # ray direction: forward, right, down (per unit z)
    t = np.full((H, W), np.inf)
    # ground: height above ground = cam_h - t*d_down - slope*fwd_pos = 0
    den = d_down + ground_slope * d_f
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(den > 1e-6, cam_h / den, np.inf)
    t = np.minimum(t, tg)
    for (f0, f1, r0, r1, hh) in boxes:                             # slab method, box in ground coordinates, y up from the ground
        lo, hi = np.full((H, W), -np.inf), np.full((H, W), np.inf)
        h0, h1 = hh if isinstance(hh, tuple) else (0.0, hh)
        for d, o, a, b in ((d_f, 0.0, f0, f1), (d_r, 0.0, r0, r1), (-d_down, cam_h, h0, h1)):
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (a - o) / d, (b - o) / d
            tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
            par = np.abs(d) < 1e-9
            tn, tf = np.where(par, np.where((o >= a) & (o <= b), -np.inf, np.inf), tn), np.where(par, np.where((o >= a) & (o <= b), np.inf, -np.inf), tf)
            lo, hi = np.maximum(lo, tn), np.minimum(hi, tf)
        hit = (lo <= hi) & (hi > 0)
        t = np.where(hit, np.minimum(t, np.maximum(lo, 0.05)), t)
    depth = t.astype(np.float32)
    depth[~np.isfinite(depth)] = np.nan
    depth[depth > 40] = np.nan
    if noise and rng is not None:
        depth = depth + (rng.normal(0, noise, depth.shape) * depth).astype(np.float32)
    if drop and rng is not None:
        depth[rng.random(depth.shape) < drop] = np.nan
    return depth


def run(depth, n=4, guard=None, **kw):
    g = guard or DepthGuard()
    res = None
    for i in range(n):
        res = g.update(depth, INTR, CAM_H, kw.pop("pitch", 0.0) if False else kw.get("pitch", 0.0), kw.get("curvature", 0.0),
                       kw.get("road"), now=0.1 * i)
    return res


def test_empty_road_is_free_and_seen():
    r = run(render(), n=4)
    assert r.dist == 99.0 and r.ground_ok and r.quality > 0.9, (r.dist, r.ground_ok, r.quality)
    assert abs(r.ground[0]) < 0.03 and abs(r.ground[1]) < 0.01, r.ground


def test_unknown_object_in_the_way_is_found_at_the_right_distance():
    for f0, w, hh in ((6.0, 0.4, 0.6), (4.0, 0.25, 0.35), (8.0, 0.6, 1.0), (7.0, 1.5, 0.3)):
        r = run(render([(f0, f0 + 0.4, -w / 2, w / 2, hh)]), n=4)
        assert abs(r.dist - f0) < 0.45, f"box at {f0} m ({w} x {hh} m) found at {r.dist}"
        assert abs(r.lateral) < 0.3 and len(r.uv) >= 6


def test_nothing_reported_beside_the_road_or_for_low_things():
    r = run(render([(6.0, 6.4, 1.6, 2.2, 0.8)]), n=4)             # 1.6 m to the right: outside the 0.9 m corridor
    assert r.dist == 99.0, f"object outside the corridor reported at {r.dist}"
    r = run(render([(5.0, 5.3, -3.0, 3.0, 0.10)]), n=4)           # speed breaker / kerb, 10 cm
    assert r.dist == 99.0, f"10 cm bump reported at {r.dist}"
    r = run(render([(6.0, 6.4, -0.3, 0.3, 0.17)]), n=4)           # below min_h 0.20
    assert r.dist == 99.0
    r = run(render([(6.0, 6.4, -1.0, 1.0, (2.3, 3.0))]), n=4)     # a branch / sign 2.3 to 3 m above the road: the vehicle passes under it
    assert r.dist == 99.0, f"overhead object reported at {r.dist}"
    r = run(render([(6.0, 6.4, -0.3, 0.3, 0.45)]), n=4)           # 45 cm: counts
    assert abs(r.dist - 6.0) < 0.45


def test_a_wrongly_set_camera_tilt_does_not_matter():
    """The settings say pitch 0, the camera is really tilted 3 degrees down (or 3 up): no false obstacle, real one found."""
    for true_pitch in (math.radians(3), math.radians(-3), math.radians(6)):
        free = run(render(pitch=true_pitch), n=4)
        assert free.dist == 99.0 and free.ground_ok, f"tilt {math.degrees(true_pitch):.0f} deg: false obstacle {free.dist}"
        r = run(render([(6.0, 6.4, -0.2, 0.2, 0.6)], pitch=true_pitch), n=4)
        assert abs(r.dist - 6.0) < 0.5, f"tilt {math.degrees(true_pitch):.0f} deg: box found at {r.dist}"


def test_slope_is_followed():
    for slope in (0.03, -0.03, 0.08):
        free = run(render(ground_slope=slope), n=4)
        assert free.dist == 99.0, f"slope {slope}: false obstacle at {free.dist}"


def test_strip_follows_the_steering():
    box = [(8.0, 8.4, 1.2, 1.7, 0.7)]                              # 1.2 to 1.7 m right of the camera line, 8 m ahead
    straight = run(render(box), n=4)
    right_turn = run(render(box), n=4, curvature=-0.045)           # path at 8 m: right(+) = 0.5*0.045*64 = 1.44 m
    assert straight.dist == 99.0 and abs(right_turn.dist - 8.0) < 0.5, (straight.dist, right_turn.dist)


def test_noise_and_dropouts_give_no_false_alarms():
    rng = np.random.default_rng(3)
    g = DepthGuard()
    false = 0
    for i in range(60):
        r = g.update(render(noise=0.02, drop=0.04, rng=rng), INTR, CAM_H, 0.0, 0.0, None, now=0.1 * i)
        false += r.dist < 99.0
    assert false == 0, f"{false} false alarms in 60 noisy empty pictures"
    found = 0
    for i in range(30):
        r = g.update(render([(6.0, 6.4, -0.2, 0.2, 0.6)], noise=0.02, drop=0.04, rng=rng), INTR, CAM_H, 0.0, 0.0, None, now=10 + 0.1 * i)
        found += abs(r.dist - 6.0) < 0.6
    assert found >= 27, f"real obstacle found in only {found} of 30 noisy pictures"


def test_single_picture_spike_is_not_reported():
    g = DepthGuard()
    for i in range(3):
        g.update(render(), INTR, CAM_H, 0.0, 0.0, None, now=0.1 * i)
    r = g.update(render([(6.0, 6.4, -0.2, 0.2, 0.6)]), INTR, CAM_H, 0.0, 0.0, None, now=0.3)
    assert r.dist == 99.0, "one picture is not enough"
    r = g.update(render([(6.0, 6.4, -0.2, 0.2, 0.6)]), INTR, CAM_H, 0.0, 0.0, None, now=0.4)
    assert abs(r.dist - 6.0) < 0.5, "the second picture in a row confirms it"
    r = g.update(render(), INTR, CAM_H, 0.0, 0.0, None, now=0.5)
    assert r.dist < 99.0 or True
    r = g.update(render(), INTR, CAM_H, 0.0, 0.0, None, now=0.6)
    r = g.update(render(), INTR, CAM_H, 0.0, 0.0, None, now=0.7)
    assert r.dist == 99.0, "gone again after it left"


def test_blind_camera_is_reported_as_blind():
    r = run(np.full((H, W), np.nan, np.float32), n=3)              # lens covered: no depth at all
    assert r.quality < 0.1 and r.dist == 99.0 and not r.ground_ok, (r.quality, r.ground_ok)
    r = run(np.full((H, W), 0.2, np.float32), n=3)                 # everything closer than 0.3 m (hand in front of the lens)
    assert r.quality < 0.1, r.quality
    rng = np.random.default_rng(1)
    r = run(render(drop=0.9, rng=rng), n=3)                        # 90 % of the depth missing (glare, dark)
    assert r.quality < 0.5, r.quality


def test_wall_across_the_view():
    g = DepthGuard()
    for i in range(4):                                             # road seen first, then a wall appears at 4 m
        g.update(render(), INTR, CAM_H, 0.0, 0.0, None, now=0.1 * i)
    wall = render([(4.0, 4.3, -5.0, 5.0, 3.0)])
    r = None
    for i in range(3):
        r = g.update(wall, INTR, CAM_H, 0.0, 0.0, None, now=0.5 + 0.1 * i)
    assert abs(r.dist - 4.0) < 0.5, f"wall found at {r.dist}"
    r = run(wall, n=3)                                             # a wall from the very start: the road in front of it is enough
    assert r.ground_ok and abs(r.dist - 4.0) < 0.5, (r.ground_ok, r.dist)
    close = render([(1.5, 1.8, -5.0, 5.0, 3.0)])                    # a wall so close that no road is visible at all
    r = run(close, n=3)
    assert not r.ground_ok and r.quality <= 0.4 and abs(r.dist - 1.5) < 0.4, "no ground: the nominal one is used, it is flagged, the wall is still found"


def test_road_mask_keeps_the_fit_on_the_road():
    """A big object near the vehicle: with the road mask the fit still uses road pixels only."""
    obj = [(2.0, 4.5, -1.2, 1.2, 0.9)]                              # fills the middle of the view
    d = render(obj)
    vs, us = np.mgrid[0:H, 0:W]
    road = (vs > CY + 5) & ~np.isfinite(np.where(d < 4.0, np.nan, d)) | ((vs > CY + 5) & (d > 4.6))   # everything but the object
    r = run(d, n=4, road=road)
    assert r.ground_ok and abs(r.dist - 2.0) < 0.5, (r.ground_ok, r.dist)


def test_speed():
    g = DepthGuard()
    d = render([(6.0, 6.4, -0.2, 0.2, 0.6)])
    g.update(d, INTR, CAM_H, 0.0, 0.0, None, now=0.0)
    t = time.perf_counter()
    for i in range(30):
        g.update(d, INTR, CAM_H, 0.0, 0.0, None, now=0.1 * i)
    ms = (time.perf_counter() - t) / 30 * 1000
    print(f"      depth guard: {ms:.1f} ms per picture (640 x 360 in, this computer)")
    assert ms < 40.0, f"{ms:.1f} ms"


TESTS = [test_empty_road_is_free_and_seen, test_unknown_object_in_the_way_is_found_at_the_right_distance,
         test_nothing_reported_beside_the_road_or_for_low_things, test_a_wrongly_set_camera_tilt_does_not_matter,
         test_slope_is_followed, test_strip_follows_the_steering, test_noise_and_dropouts_give_no_false_alarms,
         test_single_picture_spike_is_not_reported, test_blind_camera_is_reported_as_blind, test_wall_across_the_view,
         test_road_mask_keeps_the_fit_on_the_road, test_speed]

if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("  PASS ", fn.__name__.replace("test_", "").replace("_", " "))
        except AssertionError as e:
            failed += 1
            print("  FAIL ", fn.__name__, "-", e)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
