#!/usr/bin/env python3
"""test_lane_shadow.py - the two lane faults seen on the campus video (15 Dec): the yellow line going onto the footpath
because of shadows, and BLOCKED shown where nothing stands. Masks and depth are rendered from a pretend world.

  python3 tests/test_lane_shadow.py
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lane_utils import BlockedCheck, GroundModel, LaneConfig, LaneTracker  # noqa: E402
from road_filter import RoadFilter  # noqa: E402
import test_depth_guard as dgt  # noqa: E402

W, H = dgt.W, dgt.H
CAM_H = dgt.CAM_H
GM = GroundModel(dgt.FX, dgt.FY, dgt.CX, dgt.CY, CAM_H, 0.0)
V, U = np.mgrid[0:H, 0:W]
FWD, RIGHT = GM.pixel_to_ground(U, V)
OK = np.isfinite(FWD) & (FWD > 0) & (FWD < 40)

KERB_L, LINE, KERB_R = -1.7, 1.5, 4.7            # m right of the camera: left kerb, painted centre line, right kerb
FOOT_L = -3.7                                    # the footpath beyond the left kerb is 2 m wide and 14 cm high
KEEP_LEFT = 1.75


def world(foot=True, dashed_line=True, noise=0.01, seed=3):
    """Depth with a raised footpath on the left; masks as a network fooled by a shadow would give them: the footpath is
    drivable too. Returns depth, road mask (with footpath), lane mask, true road (without footpath)."""
    boxes = [(0.5, 60.0, FOOT_L, KERB_L, 0.14)] if foot else []
    depth = dgt.render(boxes, noise=noise, rng=np.random.default_rng(seed))
    true_road = OK & (RIGHT > KERB_L) & (RIGHT < KERB_R)
    road = OK & (RIGHT > (FOOT_L if foot else KERB_L)) & (RIGHT < KERB_R)
    lane = OK & (np.abs(RIGHT - LINE) < 0.1) & ((FWD % 6.0) < (3.0 if dashed_line else 99.0))
    return depth, road, lane, true_road


def lane_target(road, lane, cfg, frames=6, at=8.0):
    tr = LaneTracker(cfg)
    for _ in range(frames):
        est = tr.update(road, lane, GM, 0.0)
    return est, (est.right_at(at) if est.valid else None)


def test_footpath_is_cut_out_of_the_road_mask():
    depth, road, lane, true_road = world()
    rf = RoadFilter()
    out, removed = rf.apply(road, depth, (dgt.FX, dgt.FY, dgt.CX, dgt.CY), CAM_H, 0.0)
    near = OK & (FWD < 8.0)
    foot_px = road & ~true_road & near
    road_px = true_road & near
    cut = (removed & foot_px).sum() / foot_px.sum()
    kept = (out & road_px).sum() / road_px.sum()
    assert rf.used and cut > 0.85, f"only {cut:.0%} of the footpath was cut out"
    assert kept > 0.97, f"{1 - kept:.1%} of the real road was cut away"


def test_nothing_is_cut_from_a_plain_road_or_without_depth():
    depth, road, lane, true_road = world(foot=False)
    rf = RoadFilter()
    out, removed = rf.apply(road, depth, (dgt.FX, dgt.FY, dgt.CX, dgt.CY), CAM_H, 0.0)
    assert (removed & OK & (FWD < 8)).sum() / max(1, (road & OK & (FWD < 8)).sum()) < 0.02
    blind = np.full_like(depth, np.nan)
    out, removed = rf.apply(road, blind, (dgt.FX, dgt.FY, dgt.CX, dgt.CY), CAM_H, 0.0)
    assert out is road and not removed.any(), "no depth: the mask must stay as it is"
    # a wall (nothing flat to fit): the mask stays too
    wall = dgt.render([(5.0, 5.5, -10, 10, 3.0)])
    out, removed = rf.apply(road, wall, (dgt.FX, dgt.FY, dgt.CX, dgt.CY), CAM_H, 0.0)
    assert (removed & OK & (FWD < 4.5)).sum() == 0


def test_lane_stays_on_the_road_not_on_the_footpath():
    """No painted line seen (dashed gap): the keep-left rule measures from the left road edge. With the footpath in the
    mask that edge is 2 m too far left and the yellow line goes onto the footpath. With the filter it does not."""
    cfg = LaneConfig(max_from_left=KEEP_LEFT, line_anchor=1.2)
    true = KERB_L + KEEP_LEFT                                                     # where the vehicle should drive
    depth, road, _, _ = world()
    none = np.zeros_like(road)
    _, x_bad = lane_target(road, none, cfg)
    out, _ = RoadFilter().apply(road, depth, (dgt.FX, dgt.FY, dgt.CX, dgt.CY), CAM_H, 0.0)
    est, x_ok = lane_target(out, none, cfg)
    assert x_bad is not None and x_bad < KERB_L + 0.3, f"the fault is not reproduced: line at {x_bad}"   # on the footpath side
    assert x_ok is not None and abs(x_ok - true) < 0.35, f"with the filter the line is at {x_ok:.2f}, should be {true:.2f}"
    assert est.confidence > 0.5


def test_one_painted_line_anchors_the_lane():
    """The centre line is seen; the left edge is wrong (a shadow strip 1.3 m wide in the mask). The lane is one lane wide
    from the painted line, the wrong edge does not drag the target away."""
    road = OK & (RIGHT > KERB_L - 1.3) & (RIGHT < KERB_R)
    lane = OK & (np.abs(RIGHT - LINE) < 0.1)
    true = LINE - 1.5                                                             # half a lane (3 m) left of the line
    _, x_off = lane_target(road, lane, LaneConfig(max_from_left=KEEP_LEFT, line_anchor=0.0))
    _, x_on = lane_target(road, lane, LaneConfig(max_from_left=KEEP_LEFT, line_anchor=1.2))
    assert abs(x_on - true) < abs(x_off - true) - 0.2, f"anchor off {x_off:.2f}, on {x_on:.2f}, true {true:.2f}"
    assert abs(x_on - true) < 0.45, x_on


def _road_with_false_edge_jump(at=6.0, jump=1.6):
    """The left road edge jumps inwards at `at` m and stays there: a shadow in the mask, nothing stands on the road."""
    road = OK & (RIGHT > KERB_L) & (RIGHT < KERB_R)
    road &= ~((FWD > at) & (RIGHT < KERB_L + jump))
    lane = np.zeros_like(road)
    return road, lane


def test_a_false_block_does_not_cut_the_lane_short():
    road, lane = _road_with_false_edge_jump()
    old, _ = lane_target(road, lane, LaneConfig(max_from_left=KEEP_LEFT))
    new, _ = lane_target(road, lane, LaneConfig(max_from_left=KEEP_LEFT, continue_past_blocked=True))
    assert 0 < old.blocked_raw < 8 and old.z_max < 8, (old.blocked_raw, old.z_max)       # the old behaviour: cut at the claim
    assert 0 < new.blocked_raw < 8, f"the claim itself is still reported: {new.blocked_raw}"
    assert new.valid and new.z_max > 11 and new.confidence > 0.5, (new.valid, new.z_max, new.confidence)


def test_block_is_only_kept_when_something_is_seen():
    chk = BlockedCheck()
    assert chk.update(6.0, [99.0, 99.0], 0.9) == (0.0, "unconfirmed"), "nothing seen: the claim is dropped"
    chk = BlockedCheck()
    b, st = chk.update(6.0, [6.8, 99.0], 0.9)
    assert st == "confirmed" and abs(b - 6.0) < 1e-6
    b, st = BlockedCheck().update(6.0, [4.2, 99.0], 0.9)
    assert st == "confirmed" and abs(b - 4.2) < 1e-6, "an obstacle nearer than the claim moves the block nearer"
    assert BlockedCheck().update(6.0, [15.0, 99.0], 0.9)[1] == "unconfirmed", "an obstacle far behind the claim does not confirm it"
    assert BlockedCheck().update(6.0, [99.0, 99.0], 0.2) == (6.0, "unverified"), "depth blind: cannot tell, the claim stays"
    chk = BlockedCheck(hold=3)                                                    # one picture without the claim does not flicker
    chk.update(6.0, [6.0], 0.9)
    assert chk.update(0.0, [], 0.9)[1] == "confirmed" and chk.update(0.0, [], 0.9)[1] == "confirmed"
    for _ in range(3):
        out = chk.update(0.0, [], 0.9)
    assert out == (0.0, ""), out


def main():
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    bad = 0
    for n in names:
        try:
            globals()[n]()
            print("  PASS ", n[5:].replace("_", " "))
        except AssertionError as e:
            bad += 1
            print("  FAIL ", n[5:].replace("_", " "), "-", e)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
