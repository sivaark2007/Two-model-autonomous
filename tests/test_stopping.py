#!/usr/bin/env python3
"""test_stopping.py - the speed-dependent stop distance (navigation/stopping.py) and the gate that uses it. No ROS needed for the first part."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from stopping import StopCfg, distance_scale, stop_distance, thresholds  # noqa: E402


def test_stop_distance_formula():
    c = StopCfg()                                              # delay 0.8 s, decel 1.2 m/s2, margin 1.0 m
    assert abs(stop_distance(0.0, c) - 1.0) < 1e-9
    assert abs(stop_distance(1.0, c) - (0.8 + 1.0 / 2.4 + 1.0)) < 1e-9
    assert abs(stop_distance(2.0, c) - (1.6 + 4.0 / 2.4 + 1.0)) < 1e-9
    assert stop_distance(-2.0, c) == stop_distance(2.0, c)


def test_the_old_fixed_distances_are_the_minimum():
    c = StopCfg()
    assert thresholds(0.0, c) == (6.0, 3.0, 12.0) and thresholds(1.0, c) == (6.0, 3.0, 12.0)
    vru, obs, slow = thresholds(2.0, c)
    assert obs > 4.2 and vru > 7.2 and slow >= vru + 6.0, (vru, obs, slow)
    assert thresholds(2.0, StopCfg(dynamic=False)) == (6.0, 3.0, 12.0)


def test_an_object_at_3_5_m_is_fine_at_1_ms_and_a_stop_at_2_ms():
    c = StopCfg()
    assert distance_scale(99, 3.5, 1.0, c)[1] == "SLOW"
    assert distance_scale(99, 3.5, 2.0, c) == (0.0, "STOP_OBSTACLE")
    assert distance_scale(6.5, 99, 2.0, c) == (0.0, "STOP_VRU")
    assert distance_scale(6.5, 99, 1.0, c)[1] == "SLOW"
    assert distance_scale(99, 99, 2.0, c) == (1.0, "OK")


def test_the_speed_comes_down_smoothly_towards_the_stop():
    c = StopCfg()
    scales = [distance_scale(99, d, 1.0, c)[0] for d in (12.0, 9.0, 6.0, 4.0, 3.1)]
    assert scales[0] == 1.0 and scales == sorted(scales, reverse=True) and scales[-1] == c.min_scale


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("  PASS ", name[5:].replace("_", " "))
