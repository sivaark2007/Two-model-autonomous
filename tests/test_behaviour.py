#!/usr/bin/env python3
"""test_behaviour.py - the driving rules of navigation/behaviour_core.py, tried in the pretend world of
navigation/behaviour_sim.py (the loop round block 49, with people, vehicles, a pretend camera and the
safety gate). No ROS, no hardware. Takes about a minute.

  python3 tests/test_behaviour.py          # run everything, prints a list
  pytest tests/test_behaviour.py           # works too
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

import behaviour_sim as world  # noqa: E402
from behaviour_core import BehaviourConfig, Route, load_route  # noqa: E402
from behaviour_sim import LANE, Actor, Sim  # noqa: E402

RIGHT_KERB = -world.ROAD_WIDTH / 2
PASSING = ("PASS_OUT", "PASS_ALONG", "PASS_RETURN")


def play(name, **change):
    """Run a scenario of behaviour_sim.py to its end."""
    what, build, over = world.scenarios()[name]
    sim = build()
    for key, value in change.items():
        setattr(sim, key, value)
    sim.plan.start()
    return sim.run(until=over)


def first_time(sim, state):
    return next((t for t, st in zip(sim.col("t"), sim.col("state")) if st == state), None)


def stayed_on_the_road(sim):
    d = np.array(sim.col("d"))
    half = sim.cfg.half_width
    assert d.min() - half > RIGHT_KERB + 0.3 and d.max() + half < -RIGHT_KERB - 0.3, f"too close to a kerb: d from {d.min():.2f} to {d.max():.2f}"
    assert max(abs(a) for a in sim.col("steer")) <= sim.cfg.max_steer_deg + 0.1


# ----------------------------------------------------------------- the route itself
def test_route_is_three_right_turns():
    r = world.block49_route()
    assert [t[2] for t in r.turns] == ["right", "right", "right"] and 300 < r.length < 400
    for s, d in ((10.0, 1.65), (120.0, -0.4), (250.0, 2.0), (340.0, 0.0)):
        back = r.locate(*r.point(s, d), near_s=s)
        assert abs(back[0] - s) < 0.05 and abs(back[1] - d) < 0.05, (s, d, back)
    left = Route([(0, 0), (50, 0), (50, 50)])
    assert left.turns[0][2] == "left"


def test_route_recorded_in_the_left_lane_is_driven_as_recorded():
    """Route points that were recorded while driving in the left lane (the default for a waypoint file):
    the vehicle must drive on that line, not 1.65 m to the left of it."""
    import json
    import tempfile
    lane_points = [(-LANE, 0.0), (-LANE, 30.0), (-LANE, 75.0 + LANE), (50.0, 75.0 + LANE)]     # west road, corner, north road
    tmp = tempfile.mkdtemp()
    with open(os.path.join(tmp, "r.json"), "w") as f:
        json.dump({"points": lane_points, "line": "left_lane", "road_width": 6.8}, f)
    routes = [load_route(os.path.join(tmp, "r.json"))]
    try:
        import yaml
        with open(os.path.join(tmp, "w.yaml"), "w") as f:
            yaml.safe_dump({n: {"x": float(p[0]), "y": float(p[1])} for n, p in zip("ABCD", lane_points)}, f)
        routes.append(load_route(os.path.join(tmp, "w.yaml"), names=list("ABCD")))
        try:
            load_route(os.path.join(tmp, "w.yaml"), names=["A", "Z"])
            raise AssertionError("an unknown waypoint name must be refused")
        except ValueError:
            pass
    except ImportError:
        pass                                                        # no PyYAML on this computer: the .json way is tested
    for r in routes:
        assert abs(r.left_edge - 1.75) < 1e-9 and abs(r.right_edge - (1.75 - 6.8)) < 1e-9 and len(r.turns) == 1
        sim = Sim(route=r)
        assert abs(sim.plan.lane_d) < 1e-9
        sim.plan.start()
        sim.run(until=lambda x: x.plan.state == "ARRIVED" and x.v == 0.0, limit=300.0)
        d = np.array(sim.col("d"))
        assert sim.plan.state == "ARRIVED" and np.abs(d).max() < 0.25, f"left the recorded line by {np.abs(d).max():.2f} m"


def test_route_points_close_together_at_a_corner():
    pts = [(0, 0), (0, 40), (0, 44), (2, 47), (5, 49), (9, 50), (50, 50)]        # a corner given as several short pieces
    r = Route(pts, corner_radius=6.0)
    assert np.isfinite(r.xy).all() and np.all(np.diff(r.s) > 0) and abs(r.heading[-1] - 0.0) < 1e-6
    assert np.abs(r.curvature).max() < 1.0 / 2.0, "a corner tighter than 2 m radius was made"
    sim = Sim(route=r)
    sim.plan.start()
    sim.run(until=lambda x: x.plan.state == "ARRIVED" and x.v == 0.0, limit=200.0)
    assert sim.plan.state == "ARRIVED"


# ----------------------------------------------------------------- rule: keep left, slow for turns, stop at the end
def test_empty_loop_keeps_left_and_stops_at_the_end():
    sim = play("empty_loop")
    r, lane = sim.route, sim.plan.lane_d
    s, d, v = np.array(sim.col("s")), np.array(sim.col("d")), np.array(sim.col("v"))
    in_turn = np.array([r.in_turn(x) for x in s])
    near_turn = np.array([r.in_turn(x, before=3.0, after=8.0) for x in s])
    assert np.abs(d[~near_turn & (s > 3)] - lane).max() < 0.15, "does not hold the lane on the straights"
    assert d.min() > 0.9, f"went towards the right half of the road in a turn: {d.min():.2f} m left of the middle"
    assert d.max() + sim.cfg.half_width < -RIGHT_KERB - 0.8, "too close to the left kerb"
    assert v.max() <= 1.02 and v[in_turn].max() <= 0.65, f"too fast: {v.max():.2f} m/s, {v[in_turn].max():.2f} m/s in a turn"
    end = r.point(r.length, lane)
    assert math.hypot(sim.x - end[0], sim.y - end[1]) < 0.5 and sim.v == 0.0 and sim.plan.state == "ARRIVED"
    assert sim.states() == ["DRIVE", "TURN", "DRIVE", "TURN", "DRIVE", "TURN", "DRIVE", "ARRIVED"], sim.states()
    braking = (v[:-10] - v[10:]) / (10 * sim.DT)                    # average over half a second
    assert braking.max() <= 0.8, f"braked at {braking.max():.1f} m/s2 on an empty road: turns and the end must be reached gently"
    stayed_on_the_road(sim)
    sim.run(20.0)                                                   # it stays there
    assert sim.v == 0.0 and sim.plan.state == "ARRIVED"


def test_does_not_move_before_the_start():
    sim = Sim().run(5.0)
    assert sim.v == 0.0 and sim.plan.state == "IDLE" and max(sim.col("s")) < 0.05


# ----------------------------------------------------------------- rule: people
def test_person_standing_in_the_lane():
    sim = play("person_standing")
    assert sim.min_gap[0] >= 6.5, f"stopped only {sim.min_gap[0]:.1f} m before the person"
    assert "WAIT_PERSON" in sim.states() and not set(PASSING) & set(sim.states()), "people are never driven around"
    t, v = np.array(sim.col("t")), np.array(sim.col("v"))
    assert v[(t > 33) & (t < 40)].max() == 0.0, "must stand while the person is there"
    go = t[(t > 40) & (v > 0.05)].min()
    assert go >= 43.5, f"drove on {go - 41.7:.1f} s after the person left the path: must wait 2 s"
    assert sim.plan.s > 45 and sim.plan.state == "DRIVE"


def test_person_crossing_from_the_right():
    sim = play("person_crossing")
    assert sim.min_gap.get(0, 99.0) >= 6.0 and "WAIT_PERSON" in sim.states()
    assert sim.min_clear[0] > 2.0 and sim.plan.s > 40


def test_person_at_the_kerb_is_passed_slowly_without_stopping():
    sim = play("person_at_kerb")
    s, v = np.array(sim.col("s")), np.array(sim.col("v"))
    assert sim.states() == ["DRIVE"] and v[s > 5].min() > 0.4, "must not stop for somebody who is not in the way"
    beside = (s + sim.cfg.front > 28.0) & (s - sim.cfg.rear < 31.0)
    assert v[beside].max() <= 0.65, f"passed the person at {v[beside].max():.2f} m/s"
    assert sim.min_clear[0] >= 0.7


def test_person_walking_in_is_slowed_for_early_by_the_prediction():
    """At 2 m/s: with the prediction (risk_core.py) the vehicle slows down in good time and keeps more distance; the same
    scenario with only the rules (position now) gets closer and the safety gate has to step in more."""
    on = play("person_walks_in")
    what, build, over = world.scenarios()["person_walks_in"]
    off = build()
    off.cfg.use_risk = False
    off.plan.start()
    off.run(until=over)
    gate = lambda sim: int((np.array(sim.col("scale")) < 0.99).sum())          # noqa: E731
    assert on.min_clear[0] >= off.min_clear[0] + 0.4, (on.min_clear[0], off.min_clear[0])
    assert gate(on) < gate(off), (gate(on), gate(off))
    assert on.min_clear[0] >= 4.0 and "SLOWING" in on.states()


def test_prediction_does_not_stop_for_people_who_are_no_threat():
    """Person standing at the kerb, person walking along the kerb: no prediction stop, same speed as without."""
    base = play("person_at_kerb")
    what, build, over = world.scenarios()["person_at_kerb"]
    sim = build()
    sim.cfg.use_risk = False
    sim.plan.start()
    sim.run(until=over)
    assert abs(base.t - sim.t) < 3.0, (base.t, sim.t)


# ----------------------------------------------------------------- rule: vehicles that move
def test_slow_vehicle_is_followed_not_passed():
    sim = play("slow_vehicle")
    assert sim.states()[-1] == "FOLLOW" and not set(PASSING) & set(sim.states())
    assert sim.min_gap[0] >= 5.0
    v = np.array(sim.col("v", since=50.0))
    assert abs(v.mean() - 0.5) < 0.1, f"should settle at the car's 0.5 m/s, got {v.mean():.2f}"


def test_vehicle_that_stops_for_a_moment_is_not_passed():
    sim = play("stop_and_go")
    assert "WAIT_VEHICLE" in sim.states() and not set(PASSING) & set(sim.states())
    assert sim.states()[-1] == "FOLLOW" and sim.min_gap[0] >= 5.0


# ----------------------------------------------------------------- rule: a standing vehicle
def test_parked_car_is_passed_on_the_right_and_we_come_back():
    for seed in (1, 2, 3):
        what, build, over = world.scenarios()["parked_car"]
        sim = build()
        sim.rng = np.random.default_rng(seed)
        sim.plan.start()
        sim.run(until=over)
        st = sim.states()
        assert [x for x in st if x in PASSING] == list(PASSING), st
        assert sim.min_clear[0] >= 0.45, f"seed {seed}: only {sim.min_clear[0]:.2f} m from the parked car"
        assert abs(sim.plan.d - sim.plan.lane_d) < 0.3 and sim.plan.state == "DRIVE", "did not come back to the left lane"
        stopped = next(t for t, v, s in zip(sim.col("t"), sim.col("v"), sim.col("s")) if v == 0.0 and s > 5)
        assert first_time(sim, "PASS_OUT") - stopped >= 3.0, "must watch the right side for 3 s before pulling out"
        stayed_on_the_road(sim)


def test_no_room_on_the_right_means_wait():
    sim = play("parked_car_no_room")
    assert not set(PASSING) & set(sim.states()) and sim.plan.state == "WAIT_VEHICLE" and "no room" in sim.plan.reason
    assert sim.v == 0.0 and sim.min_clear[0] >= 6.5


def test_wide_vehicle_needs_a_longer_run_up():
    sim = play("parked_bus")
    assert [x for x in sim.states() if x in PASSING] == list(PASSING)
    assert sim.min_clear[0] >= 0.45 and abs(sim.plan.d - sim.plan.lane_d) < 0.3
    stayed_on_the_road(sim)


def test_vehicle_we_followed_that_parks_is_passed_from_close_behind():
    sim = play("stopped_then_parked")
    assert "FOLLOW" in sim.states() and [x for x in sim.states() if x in PASSING] == list(PASSING)
    assert sim.min_clear[0] >= 0.45
    stayed_on_the_road(sim)


def test_sharpest_move_over_from_close_behind():
    sim = play("stopped_wide_of_the_kerb")
    assert [x for x in sim.states() if x in PASSING] == list(PASSING), sim.states()
    assert sim.min_clear[0] >= 0.45, f"only {sim.min_clear[0]:.2f} m from the car"
    stayed_on_the_road(sim)


def test_too_close_behind_a_wide_vehicle_means_wait():
    sim = play("followed_bus_parks")
    assert not set(PASSING) & set(sim.states()) and sim.plan.state == "WAIT_VEHICLE" and "too close" in sim.plan.reason
    assert sim.v == 0.0 and sim.min_clear[0] >= 3.5


def test_if_the_steering_fails_it_stops_behind_the_vehicle():
    """The steering does not answer during the move over: it must not drive into the vehicle, and must say
    that it is stuck. Tried with and without the safety gate behind the planner."""
    for gate in (True, False):
        what, build, over = world.scenarios()["stopped_then_parked"]
        sim = build()
        sim.steer_rate, sim.use_gate = 0.0, gate                    # 0 = the steering does not move at all
        sim.plan.start()
        sim.run(160.0)
        assert sim.min_clear[0] >= 0.45, f"gate {gate}: only {sim.min_clear[0]:.2f} m from the car"
        assert sim.v == 0.0 and sim.plan.state in ("PASS_STUCK", "STOP_OFF_ROUTE"), (gate, sim.plan.state, sim.plan.reason)


def test_waits_for_oncoming_traffic_before_passing():
    sim = play("parked_car_oncoming")
    t_out = first_time(sim, "PASS_OUT")
    assert t_out is not None
    oncoming_then = 62.0 - 1.5 * t_out                              # where the other car was when we pulled out
    ours_then = next(s for t, s in zip(sim.col("t"), sim.col("s")) if t >= t_out)
    assert oncoming_then < ours_then, "pulled out before the oncoming car had gone past"
    assert sim.min_clear[0] >= 0.45 and sim.min_clear[1] >= 1.0


def test_no_passing_close_to_a_turn():
    sim = play("parked_car_near_turn")
    assert not set(PASSING) & set(sim.states()) and sim.plan.state == "WAIT_VEHICLE" and "turn" in sim.plan.reason


def test_two_parked_cars_are_passed_in_one_go():
    sim = play("two_parked_cars")
    assert sim.states().count("PASS_OUT") == 1 and sim.states().count("PASS_RETURN") == 1, sim.states()
    assert sim.min_clear[0] >= 0.45 and sim.min_clear[1] >= 0.45
    assert abs(sim.plan.d - sim.plan.lane_d) < 0.3
    stayed_on_the_road(sim)


def test_person_stepping_out_during_the_pass():
    sim = play("person_during_pass")
    assert "PASS_WAIT" in sim.states() and sim.min_gap.get(1, 99.0) >= 5.5
    assert sim.min_clear[0] >= 0.45 and sim.min_clear[1] >= 1.2 and sim.plan.state == "DRIVE"


def test_oncoming_car_during_the_pass_means_stop():
    sim = play("oncoming_during_pass")
    assert sim.plan.state == "PASS_WAIT" and sim.v == 0.0, "must stand and wait: it cannot reverse"
    assert sim.min_clear[1] >= 4.5, f"only {sim.min_clear[1]:.1f} m from the oncoming car"
    t, v = np.array(sim.col("t")), np.array(sim.col("v"))
    assert v[t > first_time(sim, "PASS_WAIT") + 1.0].max() == 0.0
    apart = np.array([c[1] for c in sim.col("clear")])
    assert v[apart < 9.0].max() < 0.05, "must already stand when the oncoming car is 9 m away, whatever its driver does"


# ----------------------------------------------------------------- rule: crossing the middle line (local path planner)
def test_pass_inside_our_own_lane_ignores_the_other_lane():
    sim = play("narrow_stands_inside_lane")
    st = sim.states()
    assert [x for x in st if x in PASSING] == list(PASSING), st
    assert any("inside our own lane" in e for e in sim.plan.events) and not any("crossing" in e for e in sim.plan.events)
    d = np.array(sim.col("d"))
    assert d.min() - sim.cfg.half_width > 0.0, "went over the middle line although the lane was wide enough"
    assert sim.min_clear[0] >= 0.45 and sim.min_clear[1] >= 1.0
    assert sim.plan.state == "DRIVE"


def test_crossing_is_done_when_the_front_is_clear_and_the_rear_is_unknown():
    sim = play("rear_unknown_crosses")
    assert [x for x in sim.states() if x in PASSING] == list(PASSING)
    assert any("crossing the middle line" in e and "NOT CHECKED" in e for e in sim.plan.events)
    assert sim.min_clear[0] >= 0.45 and sim.plan.state == "DRIVE"


def test_no_crossing_when_something_is_coming_from_behind():
    sim = play("rear_vehicle_coming")
    assert not set(PASSING) & set(sim.states()) and sim.plan.state == "WAIT_VEHICLE" and "behind" in sim.plan.reason
    assert sim.v == 0.0 and max(sim.col("d")) < sim.plan.lane_d + 0.2 and min(sim.col("d")) > sim.plan.lane_d - 0.2


def test_crossing_can_be_made_to_need_a_rear_check():
    what, build, over = world.scenarios()["rear_unknown_crosses"]
    sim = world.Sim([Actor("car", 30.0, LANE)], cfg=BehaviourConfig(require_rear_clear=True))
    sim.plan.start()
    sim.run(seconds=90.0)
    assert not set(PASSING) & set(sim.states()) and "rear is not checked" in sim.plan.reason
    sim = world.Sim([Actor("car", 30.0, LANE)], cfg=BehaviourConfig(require_rear_clear=True))
    sim.rear_clear = True
    sim.plan.start()
    sim.run(until=over)
    assert [x for x in sim.states() if x in PASSING] == list(PASSING)


def test_oncoming_car_seen_while_moving_out_means_back_into_our_lane():
    sim = play("oncoming_appears_early")
    ev = sim.plan.events
    assert any("pass aborted" in e for e in ev), ev
    st = sim.states()
    i = st.index("PASS_OUT")
    assert "PASS_ALONG" not in st[i:st.index("DRIVE", i)], "went on beside the parked car although a car was coming"
    assert st.count("PASS_OUT") == 2 and [x for x in st if x in PASSING][-3:] == list(PASSING), st
    assert sim.min_clear[0] >= 0.45 and sim.min_clear[1] >= 1.0 and sim.plan.state == "DRIVE"


def test_passing_can_be_switched_off():
    sim = Sim([Actor("car", 30.0, LANE)], cfg=BehaviourConfig(allow_passing=False))
    sim.plan.start()
    sim.run(70.0)
    assert not set(PASSING) & set(sim.states()) and "switched off" in sim.plan.reason and sim.v == 0.0


# ----------------------------------------------------------------- rule: faults
def test_camera_or_position_lost():
    sim = Sim()
    sim.plan.start()
    sim.run(10.0)
    assert sim.v > 0.9
    sim.camera_on = False
    sim.run(3.0)
    assert sim.plan.state == "STOP_NO_CAMERA" and sim.v == 0.0
    sim.camera_on = True
    sim.run(6.0)
    assert sim.plan.state == "DRIVE" and sim.v > 0.9
    sim.position_on = False
    sim.run(3.0)
    assert sim.plan.state == "STOP_NO_POSITION" and sim.v == 0.0


def test_off_the_route_stops_until_started_again():
    sim = Sim()
    sim.plan.start()
    sim.run(10.0)
    sim.x += 2.0                                                    # as if the position jumped 2 m to the right
    sim.run(3.0)
    assert sim.plan.state == "STOP_OFF_ROUTE" and sim.v == 0.0
    sim.run(10.0)
    assert sim.v == 0.0, "must not start again by itself"
    sim.x -= 2.0
    sim.run(2.0)
    assert sim.v == 0.0
    sim.plan.start()
    sim.run(6.0)
    assert sim.plan.state == "DRIVE" and sim.v > 0.9


def test_the_planner_alone_is_enough_without_the_safety_gate():
    """The safety gate is the last check, not the plan: the same scenes with the gate switched off."""
    for name, actor, gap in (("person_standing", 0, 6.5), ("person_crossing", 0, 6.0)):
        what, build, over = world.scenarios()[name]
        sim = build()
        sim.use_gate = False
        sim.plan.start()
        sim.run(until=over)
        assert sim.min_gap.get(actor, 99.0) >= gap, f"{name} without the gate: {sim.min_gap.get(actor):.1f} m"
    what, build, over = world.scenarios()["parked_car"]
    sim = build()
    sim.use_gate = False
    sim.plan.start()
    sim.run(until=over)
    assert sim.min_clear[0] >= 0.45 and [x for x in sim.states() if x in PASSING] == list(PASSING)


def test_route_projection_with_offset_window():
    route = Route([(0, 0), (60, 0), (60, 40)])
    for s in (0.0, 35.0, route.length - 10, route.length):
        for d in (-1.5, 1.5):
            xy = route.point(s, d)
            assert np.allclose(route.locate(*xy, near_s=s, window=5), (s, d))
            assert np.allclose(route.locate(*xy), (s, d))


TESTS = [test_route_projection_with_offset_window, test_route_is_three_right_turns, test_route_recorded_in_the_left_lane_is_driven_as_recorded,
         test_route_points_close_together_at_a_corner, test_empty_loop_keeps_left_and_stops_at_the_end, test_does_not_move_before_the_start,
         test_person_standing_in_the_lane, test_person_crossing_from_the_right,
         test_person_at_the_kerb_is_passed_slowly_without_stopping, test_slow_vehicle_is_followed_not_passed,
         test_vehicle_that_stops_for_a_moment_is_not_passed, test_parked_car_is_passed_on_the_right_and_we_come_back,
         test_no_room_on_the_right_means_wait, test_wide_vehicle_needs_a_longer_run_up,
         test_vehicle_we_followed_that_parks_is_passed_from_close_behind, test_sharpest_move_over_from_close_behind,
         test_too_close_behind_a_wide_vehicle_means_wait, test_if_the_steering_fails_it_stops_behind_the_vehicle,
         test_waits_for_oncoming_traffic_before_passing,
         test_no_passing_close_to_a_turn, test_two_parked_cars_are_passed_in_one_go, test_person_stepping_out_during_the_pass,
         test_oncoming_car_during_the_pass_means_stop, test_pass_inside_our_own_lane_ignores_the_other_lane,
         test_crossing_is_done_when_the_front_is_clear_and_the_rear_is_unknown, test_no_crossing_when_something_is_coming_from_behind,
         test_crossing_can_be_made_to_need_a_rear_check, test_oncoming_car_seen_while_moving_out_means_back_into_our_lane, test_passing_can_be_switched_off, test_camera_or_position_lost,
         test_off_the_route_stops_until_started_again, test_the_planner_alone_is_enough_without_the_safety_gate,
         test_person_walking_in_is_slowed_for_early_by_the_prediction, test_prediction_does_not_stop_for_people_who_are_no_threat]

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
