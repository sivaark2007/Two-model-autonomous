#!/usr/bin/env python3
"""path_chooser.py - picks the safest short path and speed for the next seconds. No ROS, plain numpy.

Why: a list of rules ("person -> stop", "parked car -> wait 8 s, then maybe pass") has no answer for a cone, a bike in the
lane or a person chatting at the kerb. This file keeps only a few PRINCIPLES and works out the rest for any object:

   1. draw many candidate paths: a sideways target d_target, reached smoothly over L metres, driven at a speed v_target
   2. predict where every object will be (risk_core.py: its own growing "may be here" box, 6 s ahead)
   3. throw away every candidate that breaks a principle (hard rules, below)
   4. give each one that is left a cost (lost progress, distance from our lane, sideways movement, closeness to objects ...)
   5. take the cheapest; keep the previous one unless the new one is clearly (20 %) cheaper (no wobbling)
   6. nothing safe left = stop and wait (the caller turns a long wait into "STUCK, ask a human")

Road coordinates, as in behaviour_core.py: s = metres along the road (rear axle), d = metres LEFT of the road's middle line.

    choice = choose(ego, objects, road, cfg, mem)
      ego     {"s", "d", "v", "lane_d", "cap"}       cap = the speed limit from turns / end of route (m/s)
      objects [{"id", "cls", "living", "s" (near face), "length", "d_min", "d_max", "u" (m/s along, None unknown), "w" (across)}]
      road    {"left_edge", "right_edge", "middle", "cross_ok" (oncoming lane seen empty), "sight"}
    choice.v_target, choice.d_at(ds) (the path), choice.kind, choice.reason

HARD RULES (a candidate that breaks one is thrown away):
   - stay on the road (kerbs), and never over the middle line unless cross_ok
   - never closer to an object's predicted box than its clearance, sideways AND along (a standing person 1.0 m + the box,
     5 m ahead; a vehicle 0.6 m / 3.5 m; anything else 0.5 m / 3.5 m; a walking person 1.5 m / 6 m)
   - at most 0.6 m/s while alongside a person (closer than 2.5 m)
   - a walking person (or one whose speed is not known yet) is never gone round: only the lane (with any speed) is allowed
   - everything must still be possible after 6 s: keep the speed 0.5 s (reaction), then brake at 0.8 m/s2, still no hit
   - not sharper than the 3 m turning circle
"""
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from risk_core import RiskConfig, _box  # noqa: E402  (scripts/ is shared with the perception container)

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle", "train"}


@dataclass
class ChooserConfig:
    horizon: float = 12.0             # s looked ahead (then 0.5 s reaction and braking, still checked): going round
                                      # something needs 13 m or more of run-up, so it must be seen early
    dt: float = 0.4                   # s time step of the check
    react: float = 0.5
    brake: float = 0.8                # m/s2 that can be counted on
    accel: float = 0.5                # m/s2 speeding up / planned slowing down
    decel: float = 0.5
    # the vehicle (from the rear axle)
    half_width: float = 0.49
    front: float = 2.4
    rear: float = 0.5
    max_slope: float = 0.6            # sideways metres per metre forward (3 m turning circle, steering 33 deg)
    min_radius: float = 3.0
    # the road
    kerb_right: float = 0.3           # m kept free from the right kerb
    kerb_left: float = 0.2
    cross_tol: float = 0.1            # m our right side may go over the middle line and still count as "our lane"
    # the candidates
    d_step: float = 0.8               # grid of sideways targets (more come from the objects themselves)
    lengths: tuple = (6.0, 9.0, 13.0, 18.0)            # m over which the sideways move is made
    switch_times: tuple = (4.0, 8.0)  # s: "cruise first, slow down later" plans switch speed after this time
    speed_fractions: tuple = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)   # of the speed cap
    # clearances beyond the predicted box: (sideways m, along m when driving AT it, along m when passing BESIDE it)
    person_still: tuple = (1.2, 5.0, 2.0)
    person_moving: tuple = (1.5, 6.0, 3.0)
    vehicle: tuple = (0.6, 3.5, 1.5)
    other: tuple = (0.5, 3.5, 1.0)
    follow_time: float = 1.0          # s of our own speed added to the along clearance of vehicles
    beside_speed: float = 0.6         # m/s at most while alongside a person
    beside_dist: float = 2.5          # m sideways: "alongside"
    # costs
    w_progress: float = 0.75          # per metre of distance not driven in the horizon
    w_stopped: float = 10.0           # standing still at the end of the horizon
    w_blocked: float = 25.0           # still lined up with a standing object ahead when the horizon ends: it is not "passed"
                                      # (the look-ahead is time-limited, a slow approach must not look free)
    w_lane: float = 2.0               # per metre of average distance from our lane line
    w_side: float = 1.0               # per metre of sideways move
    w_speed: float = 0.5              # per m/s of speed change
    w_cross: float = 1.5              # per second over the middle line
    w_near_person: float = 3.0
    w_near_other: float = 1.0
    soft_zone: float = 1.5            # m beyond the clearance in which closeness costs
    patience: float = 0.15            # progress counts (1 + patience * seconds waited) times more: it gives up waiting
    switch_gain: float = 0.8          # a new choice must cost less than this share of the old one (and 0.3 less)


@dataclass
class ChooserMemory:
    """What the next call needs from the last one."""
    d_target: float = None
    length: float = None              # length of the whole sideways curve ...
    d_a: float = None                 # ... which started at sideways position d_a ...
    s_a: float = 0.0                  # ... at s_a (it is kept while it stays the best choice: not started again every cycle)
    m0_a: float = 0.0                 # ... with this sideways slope
    v_target: float = None
    cost: float = None
    t_wait: float = 0.0               # s the choice has been "stand still" (set by the caller, see BehaviourPlanner)


@dataclass
class Choice:
    ok: bool = False                  # False = no safe path (stand still)
    kind: str = "wait"                # drive | slow | around | follow | wait
    reason: str = ""
    blocker: dict = None              # the object that decides (or None)
    v_target: float = 0.0
    d_target: float = 0.0
    length: float = 0.0
    path_s0: float = 0.0              # the path is looked at from here (s) ...
    d0: float = 0.0                   # ... the S-curve started at d0 (x0 = how much of it is already behind us, 0..1) ...
    x0: float = 0.0                   # ... and reaches d_target after "length" metres, then stays
    slope0: float = 0.0               # sideways slope the curve started with (our heading): no kink when it is chosen again
    gap: float = None                 # sideways gap to the blocker while passing it (m, from its own extent)
    cost: float = 0.0
    n_candidates: int = 0
    n_feasible: int = 0
    ms: float = 0.0
    crossing: bool = False
    moving_near: bool = False         # a walking person (or unknown speed) is ahead: no going round
    prev_cost: float = None           # cost of the best way of going on with the previous curve (None = not possible)
    table: tuple = None               # (target, length, speed, feasible, cost, seconds over the middle line) of every candidate

    def d_at(self, ds):
        """Sideways position of the path ds metres after its start."""
        if self.length <= 0.0:
            return self.d_target
        x = min(1.0, max(0.0, self.x0 + ds / self.length))
        return _curve(self.d0, self.d_target, self.slope0, self.length, x)

    def points(self, ahead=20.0, n=21):
        """The path as [(s, d), ...] for drawing."""
        return [(self.path_s0 + ahead * i / (n - 1), self.d_at(ahead * i / (n - 1))) for i in range(n)]


def clearance(o, rcfg, cfg):
    """(sideways, along when driving at it, along when passing beside it, moving) clearance of one object."""
    u, w, _, _, _ = _box(o, rcfg)
    if o.get("living"):
        unknown = o.get("u") is None or o.get("w") is None
        moving = unknown or abs(u) > 0.0 or abs(w) > 0.0
        return (*(cfg.person_moving if moving else cfg.person_still), moving)
    if o.get("cls") in VEHICLES:
        return (*cfg.vehicle, False)
    return (*cfg.other, False)


def _smooth(x):
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def _smooth_d(x):
    return 30.0 * x * x * (1.0 - x) ** 2


def _curve(dA, dT, m0, L, x):
    """Quintic S-curve from dA (with slope m0 per metre) to dT (slope 0), x = 0..1 of its length L."""
    h00 = 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)
    h10 = x - x ** 3 * (6.0 - 8.0 * x + 3.0 * x * x)
    return dA * h00 + dT * (1.0 - h00) + m0 * L * h10


def _curve_slope(dA, dT, m0, L, x):
    """d(curve)/d(metre forward)."""
    h10d = 1.0 - 18.0 * x * x + 32.0 * x ** 3 - 15.0 * x ** 4
    return ((dT - dA) * _smooth_d(x) + m0 * L * h10d) / L


def _profiles(v0, va, vb, tsw, cfg, K, K_h):
    """Speed over time (C, K) and distance driven (C, K): to va (until tsw s), then to vb, until the end of the horizon;
    then 0.5 s unchanged, then braking."""
    vt = vb
    C = len(vt)
    v = np.empty((C, K))
    v[:, 0] = v0
    stop = vt <= 0.01
    for k in range(1, K):
        t = k * cfg.dt
        if t <= cfg.horizon + 1e-9:
            target = np.where(t <= tsw, va, vb)
            down = np.where(np.where(t <= tsw, va, vb) <= 0.01, cfg.brake, cfg.decel)
        elif t <= cfg.horizon + cfg.react + 1e-9:
            target = v[:, k - 1]
            down = np.full(C, cfg.brake)
        else:
            target = np.zeros(C)
            down = np.full(C, cfg.brake)
        dv = np.clip(target - v[:, k - 1], -down * cfg.dt, cfg.accel * cfg.dt)
        v[:, k] = np.maximum(0.0, v[:, k - 1] + dv)
    ds = np.zeros((C, K))
    ds[:, 1:] = np.cumsum(0.5 * (v[:, 1:] + v[:, :-1]) * cfg.dt, axis=1)
    return v, ds


def choose(ego, objects, road, cfg=None, mem=None, rcfg=None, relax=1.0, allow_cross=None):
    """See the top of this file. relax < 1 shrinks the clearances (a human said "pass": never below 0.5 m sideways)."""
    t_start = time.perf_counter()
    cfg = cfg or ChooserConfig()
    rcfg = rcfg or RiskConfig()
    mem = mem if mem is not None else ChooserMemory()
    s0, d0, v0, lane_d, cap = ego["s"], ego["d"], max(0.0, ego["v"]), ego["lane_d"], max(0.0, ego["cap"])
    left, right, middle = road["left_edge"], road["right_edge"], road["middle"]
    cross_ok = road.get("cross_ok", False) if allow_cross is None else allow_cross
    hw, front, rear = cfg.half_width, cfg.front, cfg.rear
    K_h = int(round(cfg.horizon / cfg.dt))
    K = K_h + int(round((cfg.react + 2.4) / cfg.dt)) + 1
    t = np.arange(K) * cfg.dt

    # ---- 1. candidates: sideways target x curve length x speed plan.
    #      Row = (target, curve length, speed, delay, is_previous, curve start d, curve start slope, x0)
    m0_now = float(np.clip(ego.get("slope", 0.0), -cfg.max_slope, cfg.max_slope))
    d_lo = right + cfg.kerb_right + hw
    d_hi = left - cfg.kerb_left - hw
    if not cross_ok:
        d_lo = max(d_lo, middle + hw - cfg.cross_tol)
    d_hi = max(d_hi, d_lo)
    tg = list(np.arange(d_lo, d_hi + 1e-6, cfg.d_step)) + [lane_d, min(max(d0, d_lo), d_hi)]
    if mem.d_target is not None:
        tg.append(mem.d_target)
    for o in objects:                                  # the places that just clear each object on its right / on its left
        if o["s"] < s0 - rear or o["s"] > s0 + front + 40.0:
            continue
        lat = max(0.5, clearance(o, rcfg, cfg)[0] * relax) + 0.6
        tg += [o["d_min"] - lat - hw, o["d_max"] + lat + hw]
    targets = sorted({round(x, 2) for x in tg if d_lo - 1e-6 <= x <= d_hi + 1e-6})
    speeds = sorted({round(cap * f, 3) for f in cfg.speed_fractions}, reverse=True)
    plans = [(v_, v_, 0.0) for v_ in speeds]              # (speed now, speed later, switch time)
    if cap > 0.4:                                          # cruise first, slow down later (e.g. beside a person)
        plans += [(cap, round(cap * f_, 3), tsw_) for f_ in (0.6, 0.3, 0.0) for tsw_ in cfg.switch_times]
    rows = []
    for dT_ in targets:
        for L_ in ((cfg.lengths[0],) if abs(dT_ - d0) < 0.05 else cfg.lengths):
            for va_, vb_, tsw_ in plans:
                rows.append((dT_, L_, va_, vb_, tsw_, 0, d0, m0_now, 0.0))
    if mem.d_target is not None and mem.length and mem.d_a is not None:
        # the curve chosen before, continued with every speed plan: it is NOT started again (that would flatten it at
        # every cycle and the vehicle would never get sideways)
        x0 = min(1.0, max(0.0, (s0 - mem.s_a) / mem.length))
        dTp = round(min(max(mem.d_target, d_lo), d_hi), 2)
        for va_, vb_, tsw_ in plans:
            rows.append((dTp, mem.length, va_, vb_, tsw_, 1, mem.d_a, mem.m0_a, x0))
    cand = np.array(rows, dtype=float)
    C = len(cand)
    dT, Lc, vA, vB, Tsw, is_prev, dA, M0, X0 = (cand[:, i] for i in range(9))
    vT = vA                                                # the speed to command now
    v, ds = _profiles(v0, vA, vB, Tsw, cfg, K, K_h)
    x = np.clip(X0[:, None] + ds / Lc[:, None], 0.0, 1.0)
    dpath = _curve(dA[:, None], dT[:, None], M0[:, None], Lc[:, None], x)
    slope = _curve_slope(dA[:, None], dT[:, None], M0[:, None], Lc[:, None], x)        # sideways metres per metre forward
    # a continued curve starts where the vehicle IS, not where the curve says it should be: the difference fades out
    # as the steering catches up (otherwise the plan is checked from a place the vehicle is not at)
    off = np.where(is_prev > 0, d0 - _curve(dA, dT, M0, Lc, X0), 0.0)
    dpath = dpath + off[:, None] * np.exp(-ds / 4.0)

    # ---- 2. the body: three sections along the vehicle, each with its own sideways position (the vehicle turns)
    edges = np.linspace(-rear, front, 4)
    cen = 0.5 * (edges[:-1] + edges[1:])                          # (3,)
    half_len = (front + rear) / 6.0
    sec_s = s0 + ds[:, :, None] + cen[None, None, :]
    sec_d = dpath[:, :, None] + cen[None, None, :] * slope[:, :, None]
    sec_hw = hw + half_len * np.abs(slope)[:, :, None]
    s_lo, s_hi = sec_s - half_len, sec_s + half_len
    d_lo_b, d_hi_b = sec_d - sec_hw, sec_d + sec_hw

    feas = np.ones(C, bool)
    steep = np.abs(slope[:, :K_h + 1]).max(axis=1) > cfg.max_slope + 0.02                  # the steering cannot do it
    dslope, dds = np.diff(slope[:, :K_h + 1], axis=1), np.diff(ds[:, :K_h + 1], axis=1)
    sharp = np.where(dds > 0.05, np.abs(dslope) / np.maximum(dds, 1e-6), 0.0).max(axis=1) > 1.3 / cfg.min_radius
    feas &= ~(steep | sharp)
    off_road = ((d_lo_b < right + cfg.kerb_right - 1e-6) | (d_hi_b > left - cfg.kerb_left + 1e-6)).any(axis=(1, 2))
    crossing = d_lo_b < middle - cfg.cross_tol
    cross_t = crossing.any(axis=2).sum(axis=1) * cfg.dt
    feas &= ~off_road
    if not cross_ok:
        feas &= cross_t == 0.0
    # a walking person ahead: nothing but the lane (any speed)
    dev = np.abs(dpath[:, :K_h + 1] - lane_d).max(axis=1) > max(abs(d0 - lane_d), 0.3) + 0.15

    # ---- 3. the objects over time
    O = [o for o in objects if o["s"] + o.get("length", 1.0) > s0 - rear - 6.0 and o["s"] < s0 + front + 60.0]
    n_o = len(O)
    closeness_cost = np.zeros(C)
    blocked = np.zeros(C, bool)
    per_obj_close = np.zeros((C, n_o))
    per_obj_gap = np.full((C, n_o), 99.0)
    viol_count = np.zeros((C, n_o))
    moving_near = False
    if n_o:
        near = np.empty((n_o, K)); far = np.empty((n_o, K)); lo = np.empty((n_o, K)); hi = np.empty((n_o, K))
        m_lat = np.empty(n_o); m_stop = np.empty(n_o); m_pass = np.empty(n_o)
        living = np.zeros(n_o, bool); is_veh = np.zeros(n_o, bool)
        for i, o in enumerate(O):
            u, w, lng, spread, cap_r = _box(o, rcfg)
            r = np.minimum(rcfg.base + spread * t, cap_r)
            near[i] = o["s"] + u * t - np.minimum(lng * t, 1.0)
            far[i] = o["s"] + o.get("length", 1.0) + u * t + np.minimum(lng * t, 1.0)
            lo[i] = o["d_min"] + w * t - r
            hi[i] = o["d_max"] + w * t + r
            lat, lon_stop, lon_pass, moving = clearance(o, rcfg, cfg)
            m_lat[i], m_stop[i], m_pass[i] = max(0.5, lat * relax), max(1.5, lon_stop * relax), max(1.0, lon_pass * relax)
            living[i], is_veh[i] = bool(o.get("living")), o.get("cls") in VEHICLES
            if living[i] and moving and 0.0 < o["s"] - (s0 + front) < 25.0:
                moving_near = True
        still = np.array([abs(_box(o, rcfg)[0]) < 0.3 and abs(_box(o, rcfg)[1]) < 0.3 for o in O])
        if moving_near:
            feas &= ~dev
        # (C, K, 3, O): separation along the road and across it (negative = overlapping)
        near_t, far_t = near.T[None, :, None, :], far.T[None, :, None, :]            # (1, K, 1, O)
        lo_t, hi_t = lo.T[None, :, None, :], hi.T[None, :, None, :]
        sep_s = np.maximum(near_t - s_hi[..., None], s_lo[..., None] - far_t)
        sep_d = np.maximum(lo_t - d_hi_b[..., None], d_lo_b[..., None] - hi_t)
        follow = (cfg.follow_time * v)[:, :, None, None] * is_veh[None, None, None, :]
        stop_eff = m_stop[None, None, None, :] + follow
        pass_eff = m_pass[None, None, None, :] + follow
        lat_eff = m_lat[None, None, None, :]
        # driving AT it (sideways overlap): keep the stopping distance. Passing BESIDE it: keep the sideways clearance.
        bad = ((sep_s < stop_eff) & (sep_d < 0.0)) | ((sep_s < pass_eff) & (sep_d < lat_eff))
        # a vehicle that stays where it is can do nothing safer: only a real (predicted) overlap counts for it
        staying = (ds[:, K_h] < 0.35)[:, None, None, None]
        bad = np.where(staying, (sep_s < 0.3) & (sep_d < 0.3), bad)
        # not passed at the end of the look-ahead: still lined up with something that stands
        lined_up = (sep_d[:, K_h] < 0.0).any(axis=1) & (far_t[0, K_h, 0, :][None, :] > s_lo[:, K_h, 0:1]) & still[None, :]
        blocked = lined_up.any(axis=1)
        # the look-ahead is time-limited and a slow path never gets there inside it: for everything that stands still the
        # whole path is also checked as geometry, so "creeping along the lane edge, 0.1 m from a person" is not a plan
        for i, o in enumerate(O):
            if not still[i]:
                continue
            sp = np.linspace(max(s0, o["s"] - front - 0.3), max(s0, o["s"] + o.get("length", 1.0) + rear + 0.3), 9)
            if sp[-1] - sp[0] < 1e-6 or o["s"] - front - 0.3 > s0 + 80.0:
                continue
            xs = np.clip(X0[:, None] + (sp[None, :] - s0) / Lc[:, None], 0.0, 1.0)
            dd = _curve(dA[:, None], dT[:, None], M0[:, None], Lc[:, None], xs) + off[:, None] * np.exp(-(sp[None, :] - s0) / 4.0)
            sl = np.abs(_curve_slope(dA[:, None], dT[:, None], M0[:, None], Lc[:, None], xs))
            margin = m_lat[i] + 0.1
            hitr = (dd + hw + 0.5 * (front + rear) / 3.0 * sl + margin > o["d_min"]) & (dd - hw - 0.5 * (front + rear) / 3.0 * sl - margin < o["d_max"])
            feas &= ~hitr.any(axis=1)
        # alongside a person: slowly
        beside = living[None, None, None, :] & (sep_d < cfg.beside_dist) & (sep_s < 3.0) & (sep_s > -(front + rear + 3.0))
        bad |= beside & (v[:, :, None, None] > cfg.beside_speed + 0.02)
        feas &= ~bad.any(axis=(1, 2, 3))
        viol_count = bad.sum(axis=(1, 2)).astype(float)                              # (C, O)
        # closeness (soft): 1 at the clearance, 0 one soft_zone further
        zone = cfg.soft_zone
        close = np.clip((lat_eff + zone - sep_d) / zone, 0.0, 1.0) * (sep_s < pass_eff + zone)
        per = close[:, :K_h + 1].max(axis=2).mean(axis=1)                            # (C, O)
        per_obj_close = per
        w_o = np.where(living, cfg.w_near_person, cfg.w_near_other)
        closeness_cost = (per * w_o[None, :]).sum(axis=1)
        per_obj_gap = np.where(sep_s[:, :K_h + 1] < 3.0, sep_d[:, :K_h + 1], 99.0).min(axis=(1, 2))   # (C, O)

    # ---- 4. cost
    lost = np.maximum(0.0, cap * cfg.horizon - ds[:, K_h])
    lane_dev = np.abs(dpath[:, :K_h + 1] - lane_d).mean(axis=1)
    stopped = (v[:, K_h] < 0.1) & (cap > 0.3)
    cost = (cfg.w_progress * (1.0 + cfg.patience * mem.t_wait) * lost + cfg.w_stopped * stopped + cfg.w_blocked * blocked
            + cfg.w_lane * lane_dev
            + cfg.w_side * np.abs(dT - d0) + cfg.w_speed * np.abs(vT - v0) + closeness_cost + cfg.w_cross * cross_t)

    out = Choice(n_candidates=C, n_feasible=int(feas.sum()), moving_near=moving_near, table=(dT, Lc, vT, feas, cost, cross_t))
    if not feas.any():
        out.ok, out.v_target = False, 0.0
        out.kind = "wait"
        j = int(np.argmin(np.where((vT <= 0.01) & (np.abs(dT - d0) < 0.05), 0, 1) * 1e6 + (viol_count.sum(axis=1) if n_o else 0)))
        if n_o:
            worst = int(np.argmax(viol_count[j]))
            out.blocker = O[worst] if viol_count[j, worst] > 0 else None
        out.path_s0, out.d0, out.x0, out.d_target, out.length, out.slope0 = s0, d0, 0.0, d0, 0.0, 0.0
        out.reason = _wait_text(out.blocker, s0, front, "no safe way round")
        out.ms = (time.perf_counter() - t_start) * 1000.0
        mem.d_target = mem.length = mem.v_target = mem.cost = mem.d_a = None
        return out

    big = np.where(feas, cost, np.inf)
    best = int(np.argmin(big))
    prev_cost = np.where(feas & (is_prev > 0), cost, np.inf)
    prev_best = int(np.argmin(prev_cost))
    out.prev_cost = float(prev_cost[prev_best]) if np.isfinite(prev_cost[prev_best]) else None
    if np.isfinite(prev_cost[prev_best]) and not (big[best] < cfg.switch_gain * prev_cost[prev_best] - 0.3):
        best = prev_best                                                        # no wobbling: the same curve goes on
    out.ok, out.cost = True, float(cost[best])
    out.d_target, out.length, out.v_target = float(dT[best]), float(Lc[best]), float(vT[best])
    out.path_s0, out.d0, out.x0, out.slope0 = s0, float(dA[best]), float(X0[best]), float(M0[best])
    out.crossing = bool(cross_t[best] > 0)
    # who decides?
    if n_o:
        j = int(np.argmax(per_obj_close[best]))
        if per_obj_close[best, j] > 0.05:
            out.blocker = O[j]
            out.gap = float(per_obj_gap[best, j]) if per_obj_gap[best, j] < 90 else None
    away = float(np.abs(dpath[best, :K_h + 1] - lane_d).max())
    shifted = away > 0.3 and (abs(d0 - lane_d) > 0.15 or abs(dT[best] - lane_d) > 0.3)
    if shifted and out.blocker is None:                                     # the thing our own lane would have run into
        ahead = [o for o in O if o["s"] + o.get("length", 1.0) > s0 - rear and o["d_max"] > lane_d - 1.1 and o["d_min"] < lane_d + 1.1]
        if ahead:
            out.blocker = min(ahead, key=lambda o: o["s"])
    b = out.blocker
    if out.v_target <= 0.05:
        out.kind, out.reason = "wait", _wait_text(b, s0, front, "waiting")
    elif shifted and b is not None:
        out.kind = "around"
        side = "left" if (b["d_min"] + b["d_max"]) / 2 > float(dpath[best, 0]) else "right"
        out.reason = "going round %s%s on the %s: %.1f m/s" % (
            "a standing " if b.get("living") else "", b.get("cls", "object"), side, out.v_target)
        if out.gap is not None:
            out.reason = out.reason.replace(": ", ": %.1f m gap, " % max(0.0, out.gap), 1)
    elif b is not None and out.v_target < cap - 0.05:
        moving_veh = (b.get("u") or 0.0) > 0.3 and not b.get("living")
        out.kind = "follow" if moving_veh else "slow"
        out.reason = ("following a %s" % b.get("cls", "vehicle")) if moving_veh else "slowing for %s %.1f m ahead" % (
            b.get("cls", "object"), b["s"] - (s0 + front))
    else:
        out.kind, out.reason = "drive", "keeping left"
    mem.d_target, mem.length, mem.v_target, mem.cost = out.d_target, out.length, out.v_target, out.cost
    if is_prev[best] < 0.5:
        mem.d_a, mem.s_a, mem.m0_a = float(dA[best]), s0, float(M0[best])         # a new curve starts here
    out.ms = (time.perf_counter() - t_start) * 1000.0
    return out


def _wait_text(b, s0, front, text):
    if b is None:
        return "no safe way round"
    gap = b["s"] - (s0 + front)
    return "%s ahead %.1f m: %s" % (b.get("cls", "object"), max(0.0, gap), text)
