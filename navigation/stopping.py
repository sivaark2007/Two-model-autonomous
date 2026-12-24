#!/usr/bin/env python3
"""stopping.py - how far ahead must the vehicle stop, and how fast may it go for what it sees. No ROS.

A fixed "stop 3 m before an obstacle" is right at 1 m/s and too short at 2 m/s. The distance needed is

    stop distance = v * delay + v^2 / (2 * decel) + margin

  v      speed (m/s): the larger of the commanded and the measured one
  delay  s from "something is there" to the brakes biting: camera -> perception -> gate -> bridge -> board -> brake
         linkage. Measured on the Jetson: the picture is 0.13-0.2 s old when the gate sees it, the bridge adds up to
         50 ms; the brake linkage (0.3-0.5 s) is NOT measured yet: 0.8 s is a guess to be replaced by a measurement
  decel  m/s^2 the brake really achieves on this vehicle: also a guess (1.2) until it is measured
  margin m kept free

The old fixed distances (obstacle 3 m, person 6 m, start slowing at 12 m) stay as the minimum, so nothing gets
less careful at low speed. Used by safety_gate.py (the vehicle) and decision_explain.py (the dashboard advice), so
both say the same.
"""
from dataclasses import dataclass


@dataclass
class StopCfg:
    stop_vru: float = 6.0          # m, minimum stop distance for people / animals / bicycles
    stop_obs: float = 3.0          # m, minimum stop distance for any other object
    slow_dist: float = 12.0        # m, minimum distance from which to slow down
    min_scale: float = 0.3         # slowest share of the commanded speed while slowing
    delay: float = 0.8             # s
    decel: float = 1.2             # m/s^2
    margin: float = 1.0            # m
    vru_extra: float = 3.0         # m more for a person than for a thing (they step out, they cannot be predicted)
    dynamic: bool = True           # False = only the fixed distances


def stop_distance(v, cfg):
    v = abs(v)
    return v * cfg.delay + v * v / (2.0 * cfg.decel) + cfg.margin


def thresholds(v, cfg):
    """(stop for people, stop for objects, start slowing) in metres for speed v."""
    if not cfg.dynamic:
        return cfg.stop_vru, cfg.stop_obs, cfg.slow_dist
    d = stop_distance(v, cfg)
    stop_vru = max(cfg.stop_vru, d + cfg.vru_extra)
    return stop_vru, max(cfg.stop_obs, d), max(cfg.slow_dist, stop_vru + 6.0)


def distance_scale(vru, obs, v, cfg):
    """What the distances alone allow at speed v: (scale of the commanded speed 0..1, state).
    vru, obs = nearest person / object ahead in m (99 = none)."""
    stop_vru, stop_obs, slow = thresholds(v, cfg)
    if vru < stop_vru:
        return 0.0, "STOP_VRU"
    if obs < stop_obs:
        return 0.0, "STOP_OBSTACLE"
    near = min(vru - stop_vru, obs - stop_obs)
    span = slow - min(stop_vru, stop_obs)
    if near < span:
        return max(cfg.min_scale, near / span), "SLOW"
    return 1.0, "OK"
