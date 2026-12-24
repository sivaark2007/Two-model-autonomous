#!/usr/bin/env python3
"""test_perception.py - tests of the object distance code (scripts/perception_utils.py). No camera, GPU or ROS.

Pretend depth pictures are built with numpy: a background, and objects of a known shape at a known distance.

  python3 tests/test_perception.py          # run everything, prints a list
  pytest tests/test_perception.py           # works too
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from perception_utils import ground_range_points, nearest_in_corridor, nearest_surface, object_points  # noqa: E402

W, H = 1280, 720
FX = FY = 700.0
CX, CY = W / 2, H / 2
INTR = (FX, FY, CX, CY)
CORRIDOR = 0.9          # m each side, as in perception_node.py


def scene(background=12.0, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    depth = np.full((H, W), background, np.float32)
    if noise:
        depth += rng.normal(0.0, noise, depth.shape).astype(np.float32)
    return depth, rng


def column(x_m, z):
    """Picture column of a point x_m metres to the right at distance z."""
    return int(round(CX + FX * x_m / z))


def box_for(x_left, x_right, z, top=-0.6, bottom=1.0):
    """Detection box (x1, y1, x2, y2) of something from x_left to x_right metres at distance z.
    top / bottom are metres above (-) and below (+) the camera."""
    return (column(x_left, z), int(CY + FY * top / z), column(x_right, z), int(CY + FY * bottom / z))


def test_object_that_fills_its_box():
    depth, _ = scene(noise=0.03)
    box = box_for(-0.3, 0.3, 5.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 5.0
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 5.0) < 0.1 and abs(nearest_in_corridor(pts, CORRIDOR) - 5.0) < 0.1


def test_thin_pole_in_front_of_a_far_background():
    for width_part in (0.25, 0.10, 0.06):                           # part of the box width the pole covers
        depth, _ = scene(noise=0.03)
        box = box_for(-0.4, 0.4, 5.0)
        x1, y1, x2, y2 = box
        half = int((x2 - x1) * width_part / 2)
        mid = (x1 + x2) // 2
        depth[y1:y2, mid - half:mid + half] = 5.0
        pts, dist = object_points(depth, box, INTR)
        assert dist is not None and abs(dist - 5.0) < 0.15, f"pole covering {width_part:.0%} of the box: {dist}"
        assert abs(nearest_in_corridor(pts, CORRIDOR) - 5.0) < 0.15


def test_bicycle_seen_from_the_side():
    """A frame and two wheel rims: about one pixel in eight belongs to the bicycle."""
    depth, rng = scene(noise=0.03)
    box = box_for(-0.9, 0.9, 6.0, top=0.0, bottom=1.0)
    x1, y1, x2, y2 = box
    yy, xx = np.mgrid[y1:y2, x1:x2]
    r = (y2 - y1) * 0.45
    thick = 1.5
    bike = np.zeros(yy.shape, bool)
    for cxw in (x1 + r + 4, x2 - r - 4):                            # two rims
        bike |= np.abs(np.hypot(xx - cxw, yy - (y2 - r - 2)) - r) < thick
    bike |= np.abs((yy - y1) - (xx - x1) * (y2 - y1) / (x2 - x1)) < thick      # frame tubes
    bike |= np.abs((yy - y1) - (x2 - xx) * (y2 - y1) / (x2 - x1)) < thick
    assert 0.05 < bike.mean() < 0.2
    depth[y1:y2, x1:x2][bike] = 6.0
    pts, dist = object_points(depth, box, INTR)
    assert dist is not None and abs(dist - 6.0) < 0.15, dist
    assert abs(nearest_in_corridor(pts, CORRIDOR) - 6.0) < 0.15


def test_stray_depth_values_are_not_an_object():
    depth, rng = scene(noise=0.03)
    box = box_for(-0.3, 0.3, 8.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 8.0
    speckle = rng.random(depth.shape) < 0.02                        # 2 % wrong values anywhere from 0.6 to 7 m
    depth[speckle] = rng.uniform(0.6, 7.0, int(speckle.sum())).astype(np.float32)
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 8.0) < 0.15, f"noise was taken for an object at {dist}"
    assert nearest_in_corridor(pts, CORRIDOR) > 7.0


def test_holes_in_the_depth_picture():
    depth, rng = scene()
    box = box_for(-0.3, 0.3, 4.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 4.0
    holes = rng.random(depth.shape) < 0.5
    depth[holes] = np.where(rng.random(int(holes.sum())) < 0.5, np.nan, np.inf)
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 4.0) < 0.1 and np.isfinite(pts).all()
    depth[:] = np.nan                                               # no depth at all
    assert object_points(depth, box, INTR) == (None, None)
    assert object_points(scene()[0], (100, 100, 101, 101), INTR) == (None, None)       # box too small
    assert object_points(scene(background=40.0)[0], box, INTR) == (None, None)         # everything out of range
    assert nearest_surface([]) is None and nearest_in_corridor(None) == 99.0


def test_side_of_a_wide_object_reaching_into_the_corridor():
    """A parked car 1.8 m wide whose near side is 0.7 m from the middle of the path (corridor is 0.9 m)."""
    depth, _ = scene(noise=0.03)
    box = box_for(0.7, 2.5, 5.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 5.0
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 5.0) < 0.1
    assert abs(pts[:, 0].min() - 0.7) < 0.05, f"the near side is at 0.7 m, the points start at {pts[:, 0].min():.2f}"
    assert abs(nearest_in_corridor(pts, CORRIDOR) - 5.0) < 0.1
    box = box_for(1.0, 2.8, 5.0)                                    # the same car clear of the corridor
    depth, _ = scene(noise=0.03)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 5.0
    pts, _ = object_points(depth, box, INTR)
    assert nearest_in_corridor(pts, CORRIDOR) == 99.0, "an object beside the corridor must not stop the vehicle"


def test_nearer_of_two_things_in_one_box():
    """A person at 4 m in front of a car at 7 m, both inside the car's box."""
    depth, _ = scene(noise=0.03)
    box = box_for(-0.9, 0.9, 7.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 7.0
    px1, py1, px2, py2 = box_for(-0.25, 0.25, 4.0)
    depth[max(py1, y1):min(py2, y2), px1:px2] = 4.0
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 4.0) < 0.15, "the nearer surface is the one that matters for stopping"


def test_distance_at_long_range_with_rough_depth():
    depth, rng = scene(background=14.5)
    box = box_for(-0.3, 0.3, 11.0)
    x1, y1, x2, y2 = box
    depth[y1:y2, x1:x2] = 11.0 + rng.normal(0.0, 0.25, (y2 - y1, x2 - x1))     # depth noise grows with distance
    pts, dist = object_points(depth, box, INTR)
    assert abs(dist - 11.0) < 0.4, dist


def test_person_without_depth_gets_a_ground_range():
    """All depth lost (glare): object_points finds nothing, but the feet say about 4 m, 1.10 m camera height, level camera."""
    depth = np.full((H, W), np.nan, np.float32)
    box = (column(-0.3, 4.0), int(CY - 200), column(0.3, 4.0), int(CY + FY * 1.10 / 4.0))      # feet where flat ground at 4 m is
    assert object_points(depth, box, INTR) == (None, None)
    pts, dist = ground_range_points(box, INTR, 1.10, CY)
    assert abs(dist - 4.0) < 0.05 and pts.shape == (5, 3) and abs(pts[:, 0].min() + 0.3) < 0.05 and abs(pts[:, 0].max() - 0.3) < 0.05
    assert abs(nearest_in_corridor(pts, CORRIDOR) - dist) < 1e-3, "and it reaches the gate's corridor test"


def test_ground_range_refuses_what_is_not_on_the_ground_ahead():
    assert ground_range_points((100, 0, 200, CY - 20), INTR, 1.10, CY) == (None, None)     # feet above the horizon: sky
    assert ground_range_points((100, 0, 200, CY + 2), INTR, 1.10, CY) == (None, None)      # a few rows under it: far away
    assert ground_range_points((100, 0, 200, CY + FY * 1.10 / 16.0), INTR, 1.10, CY) == (None, None)   # 16 m: beyond 15 m


TESTS = [test_person_without_depth_gets_a_ground_range, test_ground_range_refuses_what_is_not_on_the_ground_ahead,
         test_object_that_fills_its_box, test_thin_pole_in_front_of_a_far_background, test_bicycle_seen_from_the_side,
         test_stray_depth_values_are_not_an_object, test_holes_in_the_depth_picture,
         test_side_of_a_wide_object_reaching_into_the_corridor, test_nearer_of_two_things_in_one_box,
         test_distance_at_long_range_with_rough_depth]

if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print("  PASS ", fn.__name__[5:].replace("_", " "))
        except Exception as e:                                      # noqa: BLE001 - a crash is a failure too
            failed += 1
            print("  FAIL ", fn.__name__[5:].replace("_", " "), "-", type(e).__name__, e)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
