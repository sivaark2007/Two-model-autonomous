"""Tests of scripts/tracker3d.py (no ROS): steady objects from flickering detections, ghosts, speed, dropouts."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import tracker3d as T

DT = 0.1                                     # 10 pictures a second


def det(cls, x, yl=0.5, yr=-0.5, conf=0.8):
    return {"cls": cls, "x": x, "y_left": yl, "y_right": yr, "conf": conf}


def run(frames, tracker=None):
    """frames: list of lists of detections; returns (tracker, list of confirmed() after each picture)."""
    tr = tracker or T.ObjectTracker()
    out = []
    for k, dets in enumerate(frames):
        now = k * DT
        tr.update(dets, now)
        out.append(tr.confirmed(now))
    return tr, out


def test_flickering_class_is_one_steady_object():
    names = ["car", "airplane", "car", "car", "truck", "car", "car", "airplane", "car", "car"]
    tr, out = run([[det(n, 9.0 + 0.02 * i)] for i, n in enumerate(names)])
    assert all(len(o) <= 1 for o in out)
    assert len(out[-1]) == 1 and out[-1][0]["cls"] == "car" and out[-1][0]["id"] == 1, out[-1]
    assert len(out[1]) == 0 and len(out[2]) == 1                       # confirmed on the 3rd picture, not before


def test_ghost_in_few_pictures_never_counts():
    frames = [[] for _ in range(30)]
    for k in (4, 5, 14, 22):                                           # a lens-flare "frisbee" now and then
        frames[k] = [det("frisbee", 6.6, 0.3, -0.3, conf=0.5)]
    tr, out = run(frames)
    assert all(len(o) == 0 for o in out), [o for o in out if o]


def test_close_object_is_confirmed_at_once_far_one_is_not():
    tr, out = run([[det("car", 2.0, conf=0.7)]])
    assert len(out[0]) == 1
    tr, out = run([[det("car", 8.0, conf=0.9)]])
    assert len(out[0]) == 0
    tr, out = run([[det("car", 2.0, conf=0.2)]])                       # close but not confident: wait
    assert len(out[0]) == 0


def test_person_confirmed_after_two_pictures():
    tr, out = run([[det("person", 8.0, 0.3, -0.3)] for _ in range(3)])
    assert len(out[0]) == 0 and len(out[1]) == 1 and out[1][0]["cls"] == "person"


def test_missed_detections_are_bridged_then_dropped():
    frames = [[det("person", 7.0, 0.3, -0.3)] for _ in range(6)] + [[] for _ in range(10)]
    tr, out = run(frames)
    assert len(out[5]) == 1 and out[5][0]["seen"]
    assert len(out[8]) == 1 and not out[8][0]["seen"]                  # 0.3 s without detection: still there
    assert len(out[12]) == 0                                           # 0.7 s: gone


def test_speed_from_the_detections():
    # object coming toward us at 1.5 m/s relative, 0.2 m/s sideways; noisy distance
    rng = np.random.default_rng(1)
    frames = [[det("car", 14.0 - 1.5 * k * DT + rng.normal(0, 0.15), 0.8 + 0.2 * k * DT, -0.2 + 0.2 * k * DT)]
              for k in range(25)]
    tr, out = run(frames)
    assert out[2][0]["vx"] is None                                     # too early to know
    v = out[-1][0]
    assert abs(v["vx"] + 1.5) < 0.35 and abs(v["vy"] - 0.2) < 0.2, v


def test_first_speed_is_not_a_spike():
    # noisy depth on a person walking toward us at 1.5 m/s: the first speed that is shown must already be sane
    rng = np.random.default_rng(5)
    firsts = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tr, out = run([[det("person", 14.0 - 1.5 * k * DT + rng.normal(0, 0.2))] for k in range(30)])
        v = [o[0]["vx"] for o in out if o and o[0]["vx"] is not None]
        assert v, "a speed must appear within 3 s"
        first_k = next(k for k, o in enumerate(out) if o and o[0]["vx"] is not None)
        assert first_k >= 10, first_k                                  # not before a full second of pictures
        firsts.append(v[0])
    assert max(abs(f + 1.5) for f in firsts) < 0.8, firsts


def test_absurd_speed_is_not_reported():
    # a fast mover that still matches the gate: 20 m/s relative (a glitchy track)
    frames = [[det("car", 20.0 + 20.0 * k * DT, 0.5, -0.5)] for k in range(25)]      # 20 m/s, still inside the match gate
    tr, out = run(frames)
    seen_ids = {o[0]["id"] for o in out if o}
    assert len(out[-1]) == 1 and len(seen_ids) == 1, "must stay one track for this test"
    assert all(o[0]["vx"] is None for o in out if o), [o[0]["vx"] for o in out if o]


def test_moving_or_still_with_own_speed():
    # we drive 2 m/s; a parked car comes toward us at 2 m/s, a car ahead drives away at 0.5 m/s relative (1.5 over ground)
    tr = T.ObjectTracker()
    for k in range(25):
        now = k * DT
        tr.update([det("car", 20.0 - 2.0 * now, 3.0, 2.0), det("car", 10.0 - 0.5 * now, 0.5, -0.5)], now)
    res = {round(o["x"]): o for o in tr.confirmed(24 * DT, ego_speed=2.0)}
    parked, ahead = res[15], res[9]
    assert abs(parked["gvx"]) < 0.3 and parked["moving"] is False, parked
    assert abs(ahead["gvx"] - 1.5) < 0.3 and ahead["moving"] is True, ahead
    assert "moving" not in tr.confirmed(24 * DT)[0]                  # own speed unknown: no claim


def test_building_named_train_is_a_structure_without_speed():
    # the two real cases from the Jetson replay: box width x distance / focal length (fx about 700 px)
    assert T.sanity_class("train", 1050 * 7.9 / 700, 400 * 7.9 / 700) == "structure"     # long building, 7.9 m
    assert T.sanity_class("train", 585 * 6.8 / 700, 570 * 6.8 / 700) == "structure"      # building corner, 6.8 m
    assert T.sanity_class("train", 1.0, 1.2) == "object"                                  # small "train": unknown, still an obstacle
    assert T.sanity_class("car", 2.0, 1.5) == "car" and T.sanity_class("bus", 11.0, 3.4) == "bus"
    assert T.sanity_class("car", 9.0, 3.0) == "structure"
    for living in ("person", "dog", "bicycle", "motorcycle", "traffic light"):           # never relabelled, even when big
        assert T.sanity_class(living, 6.0, 5.0) == living
    # a structure gets no speed although the nearest point of its wall moves as the camera turns
    frames = [[det("structure", 7.0 - 1.2 * k * DT)] for k in range(25)]
    tr, out = run(frames)
    assert out[-1] and out[-1][0]["vx"] is None and "moving" not in tr.confirmed(2.4, ego_speed=1.2)[0]


def test_standing_object_has_no_speed_after_removing_noise():
    rng = np.random.default_rng(2)
    tr, out = run([[det("car", 10.0 + rng.normal(0, 0.1))] for _ in range(25)])
    assert abs(out[-1][0]["vx"]) < 0.3


def test_smoothing_reduces_the_depth_noise():
    rng = np.random.default_rng(3)
    raw = 10.0 + rng.normal(0, 0.4, 60)
    tr, out = run([[det("car", float(x))] for x in raw])
    sm = np.array([o[0]["x"] for o in out[5:]])
    assert sm.std() < 0.7 * raw[5:].std(), (sm.std(), raw[5:].std())


def test_two_objects_keep_their_ids_and_a_person_is_not_a_car():
    frames = []
    for k in range(20):
        frames.append([det("car", 12.0 - 0.3 * k, 2.5, 1.5), det("person", 6.0, 0.2, -0.2)])
    tr, out = run(frames)
    by = {o["cls"]: o["id"] for o in out[-1]}
    assert set(by) == {"car", "person"} and by["car"] != by["person"]
    # same place, class swaps from person to car: a living thing is not merged with a thing (once it is established)
    tr, out = run([[det("person", 7.0)] for _ in range(4)] + [[det("car", 7.0)] for _ in range(4)])
    assert {o["cls"] for o in out[-1]} == {"person", "car"}, out[-1]


def test_sky_rule_and_horizon():
    cy, fy = 360.0, 520.0
    assert abs(T.horizon_row(cy, fy, 0.0) - 360.0) < 1e-9
    assert T.horizon_row(cy, fy, 0.1) < 360.0                          # camera looks down: horizon moves up
    assert T.above_horizon(200, 360) and not T.above_horizon(355, 360) and not T.above_horizon(500, 360)


def test_corridor_distance():
    tracks = [{"x": 8.85, "y_left": 0.4, "y_right": -0.4},             # in the path, 7 m from the camera (cam_x 1.85)
              {"x": 5.0, "y_left": 3.0, "y_right": 2.0},               # beside the road
              {"x": 4.0, "y_left": 1.2, "y_right": 0.5}]               # sticks in with its right side (0.5 < 0.9)
    assert abs(T.corridor_distance(tracks, 1.85) - 2.15) < 1e-6
    assert T.corridor_distance(tracks[:2], 1.85) == 7.0
    assert T.corridor_distance([], 1.85) == 99.0
    assert T.corridor_distance([{"x": 30.0, "y_left": 0.2, "y_right": -0.2}], 1.85) == 99.0


def _walker(k, x0=8.0, y0=3.0, vy=-1.0):
    return det("person", x0, y0 + vy * k * DT + 0.25, y0 + vy * k * DT - 0.25)


def test_person_lost_for_a_while_gets_the_same_id_and_keeps_the_speed():
    """A person walks across (1 m/s) and is hidden behind a pole for 1.2 s: same id on return, and the speed is still there."""
    frames = [[_walker(k)] for k in range(20)] + [[] for _ in range(12)] + [[_walker(k)] for k in range(32, 40)]
    tr, out = run(frames)
    assert out[19][0]["id"] == 1 and out[19][0]["vy"] is not None
    assert len(out[25]) == 0, "the person is not listed while hidden for longer than the coasting time"
    assert len(out[-1]) == 1 and out[-1][0]["id"] == 1, out[-1]
    assert abs(out[-1][0]["vy"] + 1.0) < 0.35, out[-1][0]["vy"]


def test_lost_object_is_not_given_to_somebody_else():
    far = [[_walker(k)] for k in range(20)] + [[] for _ in range(12)]
    # a different person 9 m further away appears: a new id
    tr, out = run(far + [[det("person", 17.0, 0.3, -0.3)] for _ in range(4)])
    assert out[-1][0]["id"] != 1, out[-1]
    # a car appears where the person was lost: a thing never takes a person's id
    tr, out = run(far + [[det("car", 8.0, -4.0, -6.0)] for _ in range(5)])
    assert all(o["id"] != 1 for o in out[-1]), out[-1]
    # after more than reid_time the id is gone for good
    tr, out = run(far + [[] for _ in range(12)] + [[_walker(0)] for _ in range(4)])
    assert out[-1][0]["id"] != 1, out[-1]


TESTS = [test_flickering_class_is_one_steady_object, test_ghost_in_few_pictures_never_counts,
         test_close_object_is_confirmed_at_once_far_one_is_not, test_person_confirmed_after_two_pictures,
         test_missed_detections_are_bridged_then_dropped, test_speed_from_the_detections,
         test_first_speed_is_not_a_spike, test_building_named_train_is_a_structure_without_speed, test_absurd_speed_is_not_reported, test_moving_or_still_with_own_speed,
         test_standing_object_has_no_speed_after_removing_noise, test_smoothing_reduces_the_depth_noise,
         test_two_objects_keep_their_ids_and_a_person_is_not_a_car, test_sky_rule_and_horizon, test_corridor_distance,
         test_person_lost_for_a_while_gets_the_same_id_and_keeps_the_speed, test_lost_object_is_not_given_to_somebody_else]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__.replace("_", " "))
        except Exception as e:                                   # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__, repr(e))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


def test_person_flickering_to_a_thing_stays_one_person():
    names = ["person"] * 4 + ["motorcycle", "person", "person", "fire hydrant", "person", "person"]
    frames = [[det(n, 8.0 + 0.01 * i, conf=0.9 if n == "person" else 0.4)] for i, n in enumerate(names)]
    tr, out = run(frames)
    assert all(len(o) == 1 for o in out[2:]), [len(o) for o in out]          # never two objects, never a gap
    assert {o[0]["id"] for o in out[2:]} == {1}                               # one id all the time
    assert all(o[0]["cls"] == "person" for o in out[2:])


def test_a_sure_thing_on_a_person_is_still_a_new_object():
    frames = [[det("person", 8.0)] for _ in range(5)] + [[det("car", 8.0, conf=0.9)] for _ in range(6)]
    tr, out = run(frames)
    assert any(o["cls"] == "car" for o in out[-1])                            # a confident car is not swallowed by the person


def test_person_is_not_kept_longer_than_other_objects():
    frames = [[det("person", 8.0)] for _ in range(5)] + [[] for _ in range(14)]
    tr, out = run(frames)
    assert len(out[4 + 4]) == 1                                               # 0.4 s without a detection: still there
    assert len(out[4 + 7]) == 0                                               # 0.7 s: gone, same as every other object
