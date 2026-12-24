#!/usr/bin/env python3
"""test_risk.py - navigation/risk_core.py: prediction, time to collision, speed limit (no ROS)."""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import risk_core as R  # noqa: E402

CFG = R.RiskConfig()
VMAX = 1.5


def person(gap, y_min=-0.25, y_max=0.25, u=0.0, w=0.0, id=1):
    return {"id": id, "cls": "person", "living": True, "gap": gap, "length": 0.6, "y_min": y_min, "y_max": y_max, "u": u, "w": w}


def car(gap, y_min=-0.9, y_max=0.9, u=0.0, w=0.0, id=2):
    return {"id": id, "cls": "car", "living": False, "gap": gap, "length": 4.6, "y_min": y_min, "y_max": y_max, "u": u, "w": w}


def test_nothing_in_the_way():
    r = R.assess(1.0, [], VMAX)
    assert r.limit == 99.0 and r.level == "clear" and r.items == []
    r = R.assess(1.0, [person(10.0, y_min=-8.0, y_max=-7.5)], VMAX)           # far to the right, standing
    assert r.level == "clear", r


def test_standing_person_in_the_path_limit_follows_the_distance():
    lim = [R.assess(1.0, [person(g)], VMAX).limit for g in (12.0, 5.0, 3.0, 2.0, 1.0)]
    assert lim[0] == 99.0, lim
    assert all(a >= b for a, b in zip(lim, lim[1:])), f"limit must fall as the person gets closer: {lim}"
    assert lim[-1] < 0.6 and lim[-1] > 0.0, lim                                # still room to stop: slow, not stopped
    assert R.assess(0.0, [person(0.0)], VMAX).level == "stop"                  # already in us


def test_person_walking_in_from_the_side_slows_us_before_they_arrive():
    # 4 m to the left, 4.5 m ahead, walking towards the path at 1.4 m/s
    walker = person(4.5, y_min=3.75, y_max=4.25, w=-1.4)
    r = R.assess(1.2, [walker], VMAX)
    assert r.level in ("slow", "stop") and r.limit < VMAX, r
    standing = person(4.5, y_min=3.75, y_max=4.25, w=0.0)
    assert R.assess(1.2, [standing], VMAX).level == "clear", "the same person standing still is no threat"
    away = person(4.5, y_min=0.0, y_max=0.5, w=+1.4)                         # leaving the path to the left
    assert R.assess(1.2, [away], VMAX).limit > r.limit


def test_person_who_has_passed_is_no_threat_and_one_beside_is_slow_only_when_close_to_the_strip():
    gone = person(3.0, y_min=-4.0, y_max=-3.5, w=-1.4)                       # crossed and left to the right
    assert R.assess(1.2, [gone], VMAX).level == "clear"
    near_strip = person(3.0, y_min=1.3, y_max=1.8)                            # 0.4 m outside the strip, standing: may step in
    far_strip = person(3.0, y_min=2.5, y_max=3.0)                             # well outside
    assert R.assess(1.2, [near_strip], VMAX).level in ("caution", "slow")
    assert R.assess(1.2, [far_strip], VMAX).level == "clear"


def test_person_walking_away_in_our_lane_does_not_stop_us():
    r = R.assess(1.0, [person(4.0, u=+1.4)], 1.0)
    assert r.limit == 99.0, r


def test_oncoming_vehicle_in_our_lane():
    r = R.assess(1.0, [car(14.0, u=-3.0)], VMAX)                              # closing at 4 m/s
    assert r.level in ("slow", "stop") and r.limit < VMAX, r
    other_lane = car(14.0, y_min=-4.5, y_max=-2.6, u=-3.0)                    # in the other lane, passing beside us
    assert R.assess(1.0, [other_lane], VMAX).level == "clear"


def test_vehicle_cutting_in_from_the_side():
    cut = car(3.0, y_min=1.6, y_max=3.4, u=0.0, w=-1.5)                       # beside us, moving across our path
    assert R.assess(1.0, [cut], VMAX).level in ("slow", "stop")
    ahead_faster = car(8.0, y_min=1.6, y_max=3.4, u=+1.5, w=-1.5)             # ahead and faster than us
    assert R.assess(1.0, [ahead_faster], VMAX).level in ("clear", "caution")


def test_speed_noise_is_ignored_and_glitches_are_not_trusted():
    a = R.assess(1.0, [person(10.0, y_min=2.6, y_max=3.1, w=-0.2)], VMAX)     # 0.2 m/s sideways is noise
    b = R.assess(1.0, [person(10.0, y_min=2.6, y_max=3.1, w=0.0)], VMAX)
    assert (a.level, a.limit) == (b.level, b.limit)
    glitch = person(6.0, y_min=2.6, y_max=3.1, w=-40.0)                       # impossible speed: treated as not known
    unknown = person(6.0, y_min=2.6, y_max=3.1, w=None)
    assert R.assess(1.0, [glitch], VMAX).items == R.assess(1.0, [unknown], VMAX).items


def test_unknown_speed_of_a_person_is_treated_with_more_care():
    p_unknown = person(5.0, y_min=1.2, y_max=1.7, u=None, w=None)
    p_known = person(5.0, y_min=1.2, y_max=1.7, u=0.0, w=0.0)
    lu, lk = R.assess(1.0, [p_unknown], VMAX).limit, R.assess(1.0, [p_known], VMAX).limit
    assert lu <= lk, (lu, lk)
    # 1.0 m outside the strip: a standing person is no threat, one whose speed is not known yet is (may walk in)
    near_u, near_k = person(5.0, y_min=1.9, y_max=2.4, u=None, w=None), person(5.0, y_min=1.9, y_max=2.4, u=0.0, w=0.0)
    assert R.assess(1.0, [near_k], VMAX).level == "clear" and R.assess(1.0, [near_u], VMAX).level != "clear"


def test_limit_is_always_enough_to_stop_in_time():
    """Whatever the object, driving at the limit must leave room: the meeting (if any) is later than the stopping time."""
    import itertools
    for gap, w, ymin in itertools.product((0.5, 1.5, 3.0, 6.0, 10.0), (-1.4, 0.0, 1.4), (-0.25, 0.8, 2.0, 3.5)):
        o = person(gap, y_min=ymin, y_max=ymin + 0.5, w=w)
        r = R.assess(1.0, [o], VMAX)
        v = min(VMAX, r.limit)
        tc = R.meeting_time(v, o, CFG)
        assert tc is None or tc >= R.stop_time(v, CFG) - 1e-9 or v == 0.0, (gap, w, ymin, r.limit, tc)


def test_smoother_takes_a_low_limit_at_once_and_releases_slowly():
    s = R.RiskSmoother(1.5, rate=0.5)
    assert s.update(99.0, 0.0) == 99.0
    assert s.update(0.4, 0.1) == 0.4
    out = [s.update(99.0, 0.1 + 0.5 * k) for k in range(1, 6)]
    assert out[0] < 0.7 and all(a <= b for a, b in zip(out, out[1:])), out
    assert out[-1] <= 1.5 or out[-1] == 99.0


def test_objects_from_the_tracker_in_the_vehicle_frame():
    conf = [{"id": 7, "cls": "person", "x": 8.4, "y_left": 0.3, "y_right": -0.3, "gvx": 0.0, "vy": -1.2, "moving": True},
            {"id": 8, "cls": "car", "x": 12.4, "y_left": 3.0, "y_right": 1.2, "gvx": 0.2, "vy": 0.1, "moving": False},
            {"id": 9, "cls": "person", "x": 9.0, "y_left": 4.0, "y_right": 3.5}]               # no own speed known: nothing known
    o = R.from_tracker(conf, cam_x=1.85, front=2.4, curvature=0.0)
    assert [x["id"] for x in o] == [7, 8, 9]
    assert abs(o[0]["gap"] - 6.0) < 1e-9 and o[0]["living"] and o[0]["w"] == -1.2 and o[0]["u"] == 0.0
    assert o[1]["u"] == 0.0 and o[1]["w"] == 0.0, "'still' means standing: small speeds are noise"
    assert o[2]["u"] is None and o[2]["w"] is None
    bent = R.from_tracker(conf[:1], cam_x=1.85, front=2.4, curvature=0.04)                   # the lane bends left: the path is to the left
    assert bent[0]["y_min"] < o[0]["y_min"] - 0.3
    assert R.from_tracker([{"cls": "car", "x": 5, "y_left": 1, "y_right": -1}]) == [], "no id: not listed"


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__[5:].replace("_", " "))
        except Exception as e:                                   # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__[5:].replace("_", " "), "-", repr(e))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)
