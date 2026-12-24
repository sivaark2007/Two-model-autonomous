#!/usr/bin/env python3
"""test_live_road.py - the planner driving on the LIVE road (behaviour_core.LiveRoad), with no map and no
route: random roads, a pretend lane detector (painted lines or kerbs only, with noise and drop-outs), the same
people, vehicles and safety gate as test_behaviour.py. No ROS, no hardware. Takes about a minute.

  python3 tests/test_live_road.py
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from behaviour_core import BehaviourConfig, BehaviourPlanner, LiveRoad  # noqa: E402
from behaviour_sim import Actor  # noqa: E402
from live_sim import Estimate, LiveSim, random_road  # noqa: E402

DONE = lambda sim: (sim.plan.state == "STOP_NO_ROAD" and sim.plan.s > 5.0 and sim.v < 0.01) or sim.t > 700.0   # noqa: E731


def lane_of(road):
    return road.road_width / 2 - min(1.75, road.road_width / 2)


# ----------------------------------------------------------------- LiveRoad on its own
def test_live_road_follows_the_lane_estimate_in_the_odometry_frame():
    live = LiveRoad()
    est = Estimate((0.5, 0.0, 0.0), 2.5, 14.0, 0.9)             # lane 0.5 m to the RIGHT of the camera, straight
    r = live.update(1.0, (10.0, 20.0, math.pi / 2), est, 6.8)    # vehicle at (10, 20) facing +y (north)
    assert r is not None and r.live and r.valid_time == 1.0
    x, y = r.xy[:, 0], r.xy[:, 1]
    assert np.allclose(x, 10.0 + 0.5, atol=1e-6), "to the right of a vehicle facing north is +x"
    assert abs(y[0] - 20.0) < 1e-6 and y[-1] > 20.0 + 13.0
    assert abs(r.heading[0] - math.pi / 2) < 1e-6
    assert abs(r.left_edge - 1.75) < 1e-9 and abs(r.right_edge - (1.75 - 6.8)) < 1e-9


def test_s_counts_metres_driven_so_a_standing_object_keeps_its_s():
    live = LiveRoad()
    est = Estimate((0.0, 0.0, 0.0), 2.5, 14.0, 0.9)
    pose = lambda x: (x, 0.0, 0.0)                              # noqa: E731
    s_of_object = []
    for k in range(40):
        x = 0.25 * k
        r = live.update(0.1 * k, pose(x), est, 6.8)
        s_of_object.append(r.locate(x + 9.0, 0.0, near_s=live.s_v)[0])      # a fixed point 9 m past where we start (x + 9 ahead of the first pose)
    # the point is fixed in the world only if it does not move with us: use the world point x = 9 + 0 and check it
    live = LiveRoad()
    seen = []
    for k in range(40):
        x = 0.25 * k
        r = live.update(0.1 * k, pose(x), est, 6.8)
        seen.append(r.locate(12.0, 0.0, near_s=live.s_v + 5.0)[0])
    assert max(seen) - min(seen) < 0.3, f"a fixed object moved along the road by {max(seen) - min(seen):.2f} m"


def test_bad_lane_estimates_are_ignored_and_the_last_road_is_kept():
    live = LiveRoad()
    good = Estimate((0.0, 0.0, 0.0), 2.5, 14.0, 0.9)
    r1 = live.update(1.0, (0.0, 0.0, 0.0), good, 6.8)
    for bad in (Estimate((0.0, 0.0, 0.0), 2.5, 14.0, 0.1),                  # not sure enough
                Estimate((0.0, 0.0, 3.0), 2.5, 14.0, 0.9),                  # a parabola that leaves the road by 500 m
                Estimate((float("nan"), 0.0, 0.0), 2.5, 14.0, 0.9)):
        bad.valid = True
        r = live.update(1.1, (0.2, 0.0, 0.0), bad, 6.8)
        assert r is r1 and r.valid_time == 1.0
    none = type("E", (), {"valid": False, "confidence": 0.0})()
    assert live.update(1.2, (0.3, 0.0, 0.0), none, 6.8) is r1
    assert live.update(1.3, None, good, 6.8) is r1


def test_road_width_is_limited_and_a_narrow_road_puts_the_line_in_the_middle():
    live = LiveRoad()
    est = Estimate((0.0, 0.0, 0.0), 2.5, 14.0, 0.9)
    r = live.update(0.0, (0.0, 0.0, 0.0), est, 3.0)
    assert abs(r.left_edge - 1.5) < 1e-9 and abs(r.road_width - 3.0) < 1e-9
    assert live.update(0.1, (0.0, 0.0, 0.0), est, 0.5).road_width == 3.0
    assert live.update(0.2, (0.0, 0.0, 0.0), est, 99.0).road_width == 14.0
    assert live.update(0.3, (0.0, 0.0, 0.0), est, None).road_width == 6.8


# ----------------------------------------------------------------- the planner on a live road, unit level
def _planner_on_straight_road(t_lane=0.0):
    plan = BehaviourPlanner(None)
    live = LiveRoad()
    est = Estimate((0.0, 0.0, 0.0), 2.5, 14.0, 0.9)
    route = live.update(t_lane, (0.0, 0.0, 0.0), est, 6.8)
    plan.route = route
    plan.start()
    return plan, live, est


def test_no_lane_yet_means_stand_still():
    plan = BehaviourPlanner(None)
    plan.start()
    v, steer = plan.update(0.0, (0.0, 0.0, 0.0), 0.0, [])
    assert v == 0.0 and steer == 0.0 and plan.state == "STOP_NO_ROAD"


def test_lane_lost_for_more_than_a_second_stops_and_it_drives_on_when_the_lane_is_back():
    plan, live, est = _planner_on_straight_road()
    t = 0.0
    for _ in range(40):                                          # 2 s of normal driving, lane seen every step
        t += 0.05
        plan.route = live.update(t, (0.0, 0.0, 0.0), est, 6.8)
        plan.update(t, (0.0, 0.0, 0.0), 0.5, [])
    assert plan.state in ("DRIVE", "SLOWING") or plan.cmd_speed > 0.0
    for _ in range(30):                                          # 1.5 s without a lane
        t += 0.05
        plan.update(t, (0.0, 0.0, 0.0), 0.5, [])
    assert plan.state == "STOP_NO_ROAD" and plan.cmd_speed == 0.0
    for _ in range(80):                                          # lane back: drives on by itself (not a latched fault)
        t += 0.05
        plan.route = live.update(t, (0.0, 0.0, 0.0), est, 6.8)
        plan.update(t, (0.0, 0.0, 0.0), 0.0, [])
    assert plan.state != "STOP_NO_ROAD" and plan.cmd_speed > 0.2 and plan.go


def test_far_from_the_lane_middle_stops_but_is_not_a_latched_fault():
    plan, live, est = _planner_on_straight_road()
    t = 0.0
    for _ in range(20):
        t += 0.05
        plan.route = live.update(t, (0.0, 0.0, 0.0), est, 6.8)
        plan.update(t, (0.0, 0.0, 0.0), 0.5, [])
    far = Estimate((-2.6, 0.0, 0.0), 2.5, 14.0, 0.9)             # lane suddenly 2.6 m to the LEFT (a bad frame)
    t += 0.05
    plan.route = live.update(t, (0.0, 0.0, 0.0), far, 6.8)
    plan.update(t, (0.0, 0.0, 0.0), 0.5, [])
    assert plan.state == "STOP_OFF_LANE" and plan.cmd_speed == 0.0 and plan.go
    for _ in range(60):
        t += 0.05
        plan.route = live.update(t, (0.0, 0.0, 0.0), est, 6.8)
        plan.update(t, (0.0, 0.0, 0.0), 0.0, [])
    assert plan.state != "STOP_OFF_LANE" and plan.cmd_speed > 0.2


def test_the_end_of_the_visible_road_stops_the_vehicle_without_saying_arrived():
    plan, live, est = _planner_on_straight_road()
    t, x = 0.0, 0.0
    near_end = []
    for _ in range(600):                                         # drive on, the lane estimate is never refreshed: the road ends
        t += 0.05
        v, _s = plan.update(t - 0.0, (x, 0.0, 0.0), 0.5, [])
        x += min(v, 1.0) * 0.05
        plan.route.valid_time = t                                # keep the timeout out of the way: test the end of the line
        if plan.route.length - x < 1.2:
            near_end.append(v)
    assert near_end and max(near_end) < 0.75, "must slow down smoothly before the end of the road, not run up to it"
    assert plan.state == "STOP_NO_ROAD" and plan.cmd_speed == 0.0 and not plan.arrived
    assert plan.route.length - x < 1.5 and x > 5.0, f"stopped at {x:.1f} m, the road ended at {plan.route.length:.1f} m"


# ----------------------------------------------------------------- driving on random roads
def test_empty_roads_with_paint_or_kerbs_only_are_driven_to_the_end_in_the_lane():
    for seed, paint in ((1, True), (2, False), (3, True), (4, False), (5, True), (6, False)):
        road = random_road(seed)
        sim = LiveSim(road, paint=paint, seed=seed)
        sim.plan.start()
        sim.run(until=DONE)
        worst, mean = sim.off_target()
        assert sim.col("s")[-1] > road.length - 15.0, f"road {seed}: stopped at {sim.col('s')[-1]:.0f} of {road.length:.0f} m ({sim.plan.state}: {sim.plan.reason})"
        assert worst < 0.7 and mean < 0.25, f"road {seed}: off the target line by {worst:.2f} m (mean {mean:.2f})"
        assert sim.kerb_room() > 0.4, f"road {seed}: {sim.kerb_room():.2f} m from a kerb"
        assert max(abs(a) for a in sim.col("steer")) <= sim.cfg.max_steer_deg + 0.1
        assert sim.plan.state == "STOP_NO_ROAD" and sim.v == 0.0, "must stand still where the road ends"


def test_narrow_and_wide_roads_and_straight_roads():
    for seed, width, curvy in ((11, 3.8, False), (12, 4.6, True), (13, 9.5, True), (14, 12.0, False)):
        road = random_road(seed, width=width, curvy=curvy)
        sim = LiveSim(road, paint=False, seed=seed)
        sim.plan.start()
        sim.run(until=DONE)
        worst, _ = sim.off_target()
        assert sim.col("s")[-1] > road.length - 15.0, f"{width} m road: stopped at {sim.col('s')[-1]:.0f} of {road.length:.0f} m"
        assert worst < 0.7, f"{width} m road: off the line by {worst:.2f} m"
        assert sim.kerb_room() > 0.25, f"{width} m road: {sim.kerb_room():.2f} m from a kerb"


def test_it_slows_for_a_bend():
    road = random_road(4)
    sim = LiveSim(road, paint=True, seed=4)
    sim.plan.start()
    sim.run(until=DONE)
    turn_states = [i for i, st in enumerate(sim.col("state")) if st == "TURN"]
    assert turn_states, "never slowed for a bend"
    speeds = [sim.col("v")[i] for i in turn_states]
    # 0.78 m/s at most: the moment it speeds up again after a bend. Inside a bend it holds the turn speed
    assert np.percentile(speeds, 95) < 0.65 and np.median(speeds) < 0.65, f"speed in bends {np.percentile(speeds, 95):.2f} m/s"


def test_a_lane_drop_out_of_three_seconds_stops_and_then_drives_on():
    road = random_road(1)
    sim = LiveSim(road, paint=True, seed=1, lane_gaps=[(60.0, 63.0)])
    sim.plan.start()
    sim.run(until=lambda s: s.t > 70.0 and DONE(s))
    states = sim.states()
    assert "STOP_NO_ROAD" in states[:-1], "no stop in the drop-out"
    gap_v = [v for t, v in zip(sim.col("t"), sim.col("v")) if 63.0 <= t <= 66.0]
    assert sim.col("s")[-1] > road.length - 15.0, "did not drive on after the drop-out"
    assert sim.off_target()[0] < 0.7 and sim.kerb_room() > 0.4
    # while the lane is gone it only rolls on the road it already knew (about 12 m ahead), so it cannot leave the road
    assert max(sim.col("d")) < road.road_width / 2


# ----------------------------------------------------------------- the rules on a live road
def test_person_in_the_lane_stops_before_and_goes_on_when_clear():
    road = random_road(3, curvy=False)
    lane = lane_of(road)
    sim = LiveSim(road, [Actor("person", 60.0, lane, plan=[(40.0, 0.0, 0.0), (75.0, 0.0, 0.8), (79.0, 0.0, 0.0)])], paint=True, seed=3)
    sim.plan.start()
    sim.run(until=lambda s: s.col("s")[-1] > 80.0 or s.t > 200.0)
    gap = sim.min_gap.get(0, 99.0)
    assert 6.0 <= gap <= 8.5, f"stopped {gap:.1f} m before the person"
    assert "WAIT_PERSON" in sim.states(), sim.states()
    assert sim.col("s")[-1] > 80.0, "did not go on after the person left"


def test_person_at_the_kerb_is_not_a_reason_to_stop():
    road = random_road(3, curvy=False)
    sim = LiveSim(road, [Actor("person", 60.0, road.road_width / 2 - 0.15)], paint=True, seed=3)
    sim.plan.start()
    sim.run(until=lambda s: s.col("s")[-1] > 80.0 or s.t > 200.0)
    assert "WAIT_PERSON" not in sim.states() and sim.col("s")[-1] > 80.0


def test_slow_vehicle_ahead_is_followed_with_a_gap():
    road = random_road(3, curvy=False)
    sim = LiveSim(road, [Actor("car", 22.0, lane_of(road), plan=[(0.0, 0.5, 0.0)])], paint=True, seed=3)
    sim.plan.start()
    sim.run(40.0)
    assert "FOLLOW" in sim.states(), sim.states()
    assert sim.min_gap.get(0, 99.0) >= 5.0, f"closest gap {sim.min_gap.get(0):.1f} m"
    assert sim.min_clear[0] >= 1.0


def test_standing_car_is_never_passed_on_a_live_road_but_waited_for():
    """The camera sees 15 m of road. Passing needs 20 m of straight road beyond the car, so it is off here."""
    road = random_road(3, curvy=False)
    sim = LiveSim(road, [Actor("car", 70.0, lane_of(road))], paint=True, seed=3)
    sim.plan.cfg.allow_passing = True
    sim.plan.start()
    sim.run(90.0)
    assert not [st for st in sim.states() if st.startswith("PASS_") and st != "PASS_WAIT"], sim.states()
    assert sim.v == 0.0 and sim.min_clear[0] >= 2.0 and sim.min_gap[0] >= 6.5, f"gap {sim.min_gap.get(0)}"


def test_a_standing_object_does_not_drift_in_the_tracker_while_we_approach():
    road = random_road(3, curvy=False)
    sim = LiveSim(road, [Actor("car", 70.0, lane_of(road))], paint=False, seed=3)
    sim.plan.start()
    seen = []
    for _ in range(1200):
        sim.step()
        tr = [t for t in sim.plan.tracker.tracks if t.cls == "car"]
        if tr and sim.plan.s > 40.0:
            seen.append(tr[0].s)
    assert seen and max(seen) - min(seen) < 1.0, f"the standing car moved {max(seen) - min(seen):.2f} m along the road"


def test_camera_lost_still_stops_on_a_live_road():
    road = random_road(3, curvy=False)
    sim = LiveSim(road, paint=True, seed=3)
    sim.plan.start()
    sim.run(20.0)
    assert sim.v > 0.5
    sim.camera_on = False
    sim.run(4.0)
    assert sim.plan.state == "STOP_NO_CAMERA" and sim.v == 0.0


def test_works_without_the_safety_gate_too():
    road = random_road(3, curvy=False)
    sim = LiveSim(road, [Actor("person", 60.0, lane_of(road), plan=[(40.0, 0.0, 0.0), (75.0, 0.0, 0.8), (79.0, 0.0, 0.0)])],
                  paint=True, seed=3, gate=False)
    sim.plan.start()
    sim.run(until=lambda s: s.col("s")[-1] > 80.0 or s.t > 200.0)
    assert sim.min_gap.get(0, 99.0) >= 6.0


TESTS = [test_live_road_follows_the_lane_estimate_in_the_odometry_frame, test_s_counts_metres_driven_so_a_standing_object_keeps_its_s,
         test_bad_lane_estimates_are_ignored_and_the_last_road_is_kept, test_road_width_is_limited_and_a_narrow_road_puts_the_line_in_the_middle,
         test_no_lane_yet_means_stand_still, test_lane_lost_for_more_than_a_second_stops_and_it_drives_on_when_the_lane_is_back,
         test_far_from_the_lane_middle_stops_but_is_not_a_latched_fault, test_the_end_of_the_visible_road_stops_the_vehicle_without_saying_arrived,
         test_empty_roads_with_paint_or_kerbs_only_are_driven_to_the_end_in_the_lane, test_narrow_and_wide_roads_and_straight_roads,
         test_it_slows_for_a_bend, test_a_lane_drop_out_of_three_seconds_stops_and_then_drives_on,
         test_person_in_the_lane_stops_before_and_goes_on_when_clear, test_person_at_the_kerb_is_not_a_reason_to_stop,
         test_slow_vehicle_ahead_is_followed_with_a_gap, test_standing_car_is_never_passed_on_a_live_road_but_waited_for,
         test_a_standing_object_does_not_drift_in_the_tracker_while_we_approach, test_camera_lost_still_stops_on_a_live_road,
         test_works_without_the_safety_gate_too]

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
