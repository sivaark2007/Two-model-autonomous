#!/usr/bin/env python3
"""test_lane.py - tests for the lane guidance that need NO camera, NO GPU and NO ROS.

A road is drawn on a flat world, the two TwinLiteNet masks are rendered the way the camera
would see them from the vehicle, lane_utils turns them into a steering angle, and a bicycle
model (same as navigation/fake_vehicle.py) drives with it. Closed loop, 10 Hz.

  python3 tests/test_lane.py            # run everything, prints a table
  python3 tests/test_lane.py --plot     # also writes tests/out/*.png (needs matplotlib)
  pytest tests/test_lane.py             # works too
"""
import math
import os
import sys
import time
import types

import numpy as np

sys.dont_write_bytecode = True      # keep __pycache__ folders out of the project

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from lane_utils import GroundModel, LaneConfig, LaneTracker, estimate_horizon, guidance  # noqa: E402

W, H = 640, 360                     # mask size (ZED HD720 halved), intrinsics scaled to match
FX = FY = 265.0
CX, CY = 320.0, 180.0
CAM_H, CAM_X, WHEELBASE = 1.10, 1.85, 1.95
MAX_STEER = math.atan(WHEELBASE / 3.0)
STEER_RATE = math.radians(60.0)     # steering actuator limit from the retrofit plan
DT = 0.1


class Road:
    """Road along +x with a sine-shaped centre line. d = signed distance from the centre line, + = left."""

    def __init__(self, half_width=2.0, amp=4.0, wavelength=44.0, lines=False, centre_line=False, length=1e9,
                 people=()):
        self.hw, self.amp, self.k = half_width, amp, 2 * math.pi / wavelength
        self.lines, self.centre_line, self.length = lines, centre_line, length
        self.people = people            # (x, d): a person standing at x metres along the road, d metres left of its centre

    def offset(self, x, y):
        yc = self.amp * np.sin(self.k * x)
        slope = self.amp * self.k * np.cos(self.k * x)
        return (y - yc) / np.sqrt(1.0 + slope * slope)

    def masks(self, gm, pose, cam_y=0.0, rng=None, noise=False, max_range=25.0):
        x0, y0, yaw = pose
        v, u = np.mgrid[0:H, 0:W]
        fwd, right = gm.pixel_to_ground(u, v)
        ok = np.isfinite(fwd) & (fwd > 0) & (fwd < max_range)
        bx, by = np.where(ok, fwd, 0.0) + CAM_X, cam_y - np.where(ok, right, 0.0)
        xw = x0 + bx * math.cos(yaw) - by * math.sin(yaw)
        yw = y0 + bx * math.sin(yaw) + by * math.cos(yaw)
        d = self.offset(xw, yw)
        road = ok & (np.abs(d) < self.hw) & (xw < self.length)
        lane = np.zeros_like(road)
        if self.lines:
            lane |= ok & (np.abs(np.abs(d) - self.hw) < 0.10) & (xw < self.length)
        if self.centre_line:
            lane |= ok & (np.abs(d) < 0.10) & ((xw % 6.0) < 3.0) & (xw < self.length)
        for px, pd in self.people:      # a 0.5 m wide, 1.7 m tall person: hides the road behind them in the image
            py = pd + self.amp * math.sin(self.k * px)
            bx = (px - x0) * math.cos(yaw) + (py - y0) * math.sin(yaw) - CAM_X
            by = -(px - x0) * math.sin(yaw) + (py - y0) * math.cos(yaw)
            if 0.5 < bx < max_range:
                u, v_feet = gm.ground_to_pixel(bx, cam_y - by)
                half = 0.25 * (float(gm.ground_to_pixel(bx, cam_y - by + 1.0)[0]) - float(u))
                v_head = float(v_feet) - 1.7 * (float(v_feet) - float(gm.ground_to_pixel(1e6, 0.0)[1])) / gm.h
                r0, r1 = max(0, int(v_head)), min(H, int(v_feet) + 1)
                c0, c1 = max(0, int(float(u) - half)), min(W, int(float(u) + half) + 1)
                road[r0:r1, c0:c1] = False
                lane[r0:r1, c0:c1] = False
        if noise and rng is not None:
            for _ in range(12):                                  # holes in the road mask
                yy, xx = rng.integers(H // 2, H - 8), rng.integers(0, W - 16)
                road[yy:yy + rng.integers(2, 7), xx:xx + rng.integers(4, 16)] = False
            for _ in range(12):                                  # false road blobs
                yy, xx = rng.integers(H // 2, H - 8), rng.integers(0, W - 16)
                road[yy:yy + rng.integers(2, 5), xx:xx + rng.integers(4, 12)] = True
            for _ in range(6):                                   # false lane specks
                yy, xx = rng.integers(H // 2, H - 4), rng.integers(0, W - 4)
                lane[yy:yy + 2, xx:xx + 3] = True
        return road, lane


def drive(road, cfg, start_d=0.0, start_yaw_err=0.0, speed=1.0, seconds=60.0, pitch=0.0, cam_pitch_assumed=None,
          noise=False, dropout=0.0, seed=1, lookahead=5.0):
    """Closed loop. Returns list of (t, d_mid, steer, valid, confidence)."""
    rng = np.random.default_rng(seed)
    gm_true = GroundModel(FX, FY, CX, CY, CAM_H, pitch)
    gm_used = GroundModel(FX, FY, CX, CY, CAM_H, pitch if cam_pitch_assumed is None else cam_pitch_assumed)
    tracker = LaneTracker(cfg)
    x, y, yaw = 0.0, start_d, math.atan(road.amp * road.k) + start_yaw_err      # aligned with the road + error
    steer, log, t = 0.0, [], 0.0
    while t < seconds:
        rd, ln = road.masks(gm_true, (x, y, yaw), rng=rng, noise=noise)
        if dropout and rng.random() < dropout:                   # network / camera hiccup: empty masks
            rd, ln = np.zeros_like(rd), np.zeros_like(ln)
        est = tracker.update(rd, ln, gm_used)
        g = guidance(est, WHEELBASE, CAM_X, 0.0, lookahead, MAX_STEER)
        v = speed if est.valid else 0.0                          # what lane_follower.py does: no lane -> stop
        if 0.0 < est.blocked <= 6.0:                             # ... and lane blocked close ahead -> stop
            v = 0.0
        cmd = g["steering"] if est.valid else steer
        steer += max(-STEER_RATE * DT, min(STEER_RATE * DT, cmd - steer))
        yaw += v * math.tan(steer) / WHEELBASE * DT
        x += v * math.cos(yaw) * DT
        y += v * math.sin(yaw) * DT
        mx, my = x + 0.5 * WHEELBASE * math.cos(yaw), y + 0.5 * WHEELBASE * math.sin(yaw)
        log.append((t, float(road.offset(mx, my)), steer, est.valid, est.confidence, x, y, v))
        t += DT
    return log


def summary(log, target, settle=12.0):
    a = np.array([(l[0], l[1], l[2], l[3], l[4], l[7]) for l in log], dtype=float)
    late = a[a[:, 0] >= settle]
    err = late[:, 1] - target
    return {"max_err": float(np.abs(err).max()), "rms_err": float(np.sqrt((err ** 2).mean())),
            "valid": float(a[:, 3].mean()), "conf": float(a[:, 4].mean()),
            "max_steer_deg": float(np.degrees(np.abs(a[:, 2]).max())), "dist": float(log[-1][5])}


# ----------------------------------------------------------------- unit checks
def test_ground_model_round_trip():
    for pitch in (0.0, math.radians(8.0)):
        gm = GroundModel(FX, FY, CX, CY, CAM_H, pitch)
        for fwd, right in ((3.0, 0.0), (6.0, -1.5), (12.0, 2.0)):
            u, v = gm.ground_to_pixel(fwd, right)
            f2, r2 = gm.pixel_to_ground(u, v)
            assert abs(f2 - fwd) < 1e-6 and abs(r2 - right) < 1e-6
    gm = GroundModel(FX, FY, CX, CY, CAM_H, 0.0)
    assert np.isnan(gm.pixel_to_ground(CX, CY - 10)[0])           # above the horizon


def test_signs_on_straight_road():
    """Vehicle 0.5 m RIGHT of the lane centre -> lane centre is LEFT -> positive error, steer LEFT (+)."""
    road = Road(half_width=2.0, amp=0.0)
    gm = GroundModel(FX, FY, CX, CY, CAM_H)
    for d, sign in ((-0.5, +1), (+0.5, -1)):
        est = LaneTracker(LaneConfig()).update(*road.masks(gm, (0.0, d, 0.0)), gm)
        g = guidance(est, WHEELBASE, CAM_X)
        assert est.valid and est.confidence > 0.7
        assert abs(g["lateral_error"] - (-d)) < 0.08, g
        assert g["steering"] * sign > math.radians(1.0), g
    est = LaneTracker(LaneConfig()).update(*road.masks(gm, (0.0, 0.0, 0.0)), gm)
    assert abs(guidance(est, WHEELBASE, CAM_X)["steering"]) < math.radians(0.5)
    assert abs(est.width - 4.0) < 0.15                            # measured road width


def test_no_road_is_invalid():
    gm = GroundModel(FX, FY, CX, CY, CAM_H)
    est = LaneTracker(LaneConfig()).update(np.zeros((H, W), bool), np.zeros((H, W), bool), gm)
    assert not est.valid and est.confidence == 0.0
    assert guidance(est)["steering"] == 0.0


def test_estimate_horizon():
    """The camera tilt is found from the road edges alone (used by lane_offline.py for phone videos)."""
    rng = np.random.default_rng(0)
    for pitch in (0.0, 3.0, 6.0, 9.0):
        true_row = CY - FY * math.tan(math.radians(pitch))
        gm = GroundModel(FX, FY, CX, CY, CAM_H, math.radians(pitch))
        for hw, d, yaw in ((2.0, 0.0, 0.0), (2.0, -1.0, 4.0), (3.5, 1.2, -3.0), (3.5, 0.0, 4.0)):
            road, _ = Road(hw, 0.0).masks(gm, (0.0, d, math.radians(yaw)), rng=rng, noise=True, max_range=60.0)
            row = estimate_horizon(road)
            assert row is not None and abs(row - true_row) < 2.0, (pitch, hw, d, yaw, row, true_row)
    assert estimate_horizon(np.zeros((H, W), bool)) is None


# ----------------------------------------------------------------- closed-loop scenarios
SCENARIOS = {
    # name: (road, config, drive kwargs, target offset from road centre, max allowed error after settling)
    "unmarked 4 m road, S-curves R=12 m, start 0.8 m off + 8 deg": (
        Road(2.0, 4.0, 44.0), LaneConfig(), dict(start_d=0.8, start_yaw_err=math.radians(8)), 0.0, 0.30),
    "same, with mask noise and 10% dropped frames": (
        Road(2.0, 4.0, 44.0), LaneConfig(), dict(start_d=0.8, start_yaw_err=math.radians(8), noise=True, dropout=0.10), 0.0, 0.35),
    "same at 2 m/s": (
        Road(2.0, 4.0, 44.0), LaneConfig(), dict(start_d=-0.6, speed=2.0), 0.0, 0.35),
    "7 m two-lane road with painted lines, stay in LEFT lane": (
        Road(3.5, 4.0, 60.0, lines=True, centre_line=True), LaneConfig(), dict(start_d=1.2), 1.75, 0.35),
    "7 m road with ONLY a dashed centre line, stay in LEFT lane": (
        Road(3.5, 4.0, 60.0, centre_line=True), LaneConfig(), dict(start_d=1.2), 1.75, 0.35),
    "7 m unmarked road, keep-left 1.75 m from the left edge": (
        Road(3.5, 4.0, 60.0), LaneConfig(max_from_left=1.75), dict(start_d=0.0), 1.75, 0.35),
    "camera tilted 6 deg down (pitch set correctly)": (
        Road(2.0, 4.0, 44.0), LaneConfig(), dict(start_d=0.5, pitch=math.radians(6)), 0.0, 0.30),
    "camera really tilted 3 deg but pitch left at 0 (calibration error)": (
        Road(2.0, 4.0, 44.0), LaneConfig(), dict(start_d=0.5, pitch=math.radians(3), cam_pitch_assumed=0.0), 0.0, 0.45),
}


def run_scenarios(verbose=False):
    results = {}
    for name, (road, cfg, kw, target, limit) in SCENARIOS.items():
        log = drive(road, cfg, **kw)
        s = summary(log, target)
        s["limit"], s["ok"], s["log"], s["road"], s["target"] = limit, s["max_err"] <= limit and s["valid"] > 0.85, log, road, target
        results[name] = s
        if verbose:
            print(f"  {'PASS' if s['ok'] else 'FAIL'}  {name:68s} max err {s['max_err']:.2f} m (limit {limit:.2f})  "
                  f"rms {s['rms_err']:.2f} m  lane found {s['valid'] * 100:3.0f}%  max steer {s['max_steer_deg']:4.1f} deg")
    return results


def test_closed_loop_scenarios():
    for name, s in run_scenarios().items():
        assert s["ok"], f"{name}: {s['max_err']:.2f} m > {s['limit']:.2f} m (lane found {s['valid'] * 100:.0f}%)"


def test_person_at_the_road_edge_is_passed():
    """7 m road, keep-left. Somebody stands 0.4 m from the left kerb, 0.6 m clear of where the vehicle's side
    passes. That is enough room: the vehicle must drive past without leaving its line."""
    road = Road(3.5, 0.0, people=((30.0, 3.1),))                 # d = +3.1 -> 0.4 m from the left kerb
    log = drive(road, LaneConfig(max_from_left=1.75), start_d=1.75, seconds=45.0)
    assert log[-1][5] > 38.0, f"did not get past the person (x = {log[-1][5]:.1f} m)"
    assert max(abs(l[1] - 1.75) for l in log[50:]) < 0.2, "left its line although there was room"
    return (3.1 - 0.25) - (max(l[1] for l in log if 28.0 < l[5] < 32.0) + 0.5)


def test_person_in_the_way_stops_the_vehicle():
    """Somebody stands too close to the vehicle's path (0.1 m from where its side would pass), or right in the
    lane. The vehicle must not squeeze past and must not swerve: the lane is blocked and it stops before them."""
    out = []
    for d in (2.6, 1.75):                                        # 0.9 m from the kerb / middle of the lane
        log = drive(Road(3.5, 0.0, people=((30.0, d),)), LaneConfig(max_from_left=1.75), start_d=1.75, seconds=60.0)
        front = log[-1][5] + CAM_X
        assert log[-1][7] == 0.0, "still moving at the end"
        assert 30.0 - front >= 2.0, f"stopped only {30.0 - front:.1f} m before the person"
        assert max(abs(l[1] - 1.75) for l in log[50:]) < 0.25, "swerved"
        out.append(30.0 - front)
    return out


def _road_end():
    log = drive(Road(2.0, 0.0, 44.0, length=30.0), LaneConfig(), seconds=60.0)
    final_x = log[-1][5] + CAM_X
    assert not log[-1][3], "lane should be invalid at the end of the road"
    assert final_x < 30.0, f"front of the vehicle at {final_x:.1f} m, road ends at 30 m"
    return final_x


def test_road_end_stops_the_vehicle():
    """The road stops after 30 m: the lane must become invalid before the vehicle leaves the road."""
    _road_end()


# ----------------------------------------------------------------- ROS / GPU stand-ins for the node tests
PUBLISHED = {}      # topic -> last message published by a stubbed node


def _stub_ros():
    """Replace rclpy, the message packages, torch, tensorrt and ultralytics with tiny stand-ins, so
    lane_follower.py and perception_node.py can be imported and their logic run on any computer."""
    if getattr(sys.modules.get("rclpy"), "_lane_test_stub", False):
        return
    ns = types.SimpleNamespace

    class _Meta(type):
        def __getattr__(cls, name):             # Marker.ADD, PointField.FLOAT32, ...
            return 0

    class Msg(metaclass=_Meta):
        _lists = {"markers", "poses", "fields", "points"}

        def __init__(self, **kw):
            self.__dict__.update(kw)

        def __getattr__(self, name):
            v = [] if name in self._lists else Msg()
            self.__dict__[name] = v
            return v

    class _Pub:
        def __init__(self, topic): self.topic = topic
        def publish(self, m): PUBLISHED[self.topic] = m
        def get_subscription_count(self): return 1      # someone watches: debug pictures are made too

    class _Node:
        def __init__(self, *a, **k): pass
        def declare_parameter(self, n, v): return ns(value=False if n == "pipeline" else v)   # same code, one thread
        def create_subscription(self, *a, **k): pass
        def create_publisher(self, typ, topic, qos): return _Pub(topic)
        def create_timer(self, *a, **k): pass
        def get_logger(self): return ns(info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: print("NODE ERROR", *a))

    sync = ns(registerCallback=lambda cb: None)
    msgs = ns(**{n: Msg for n in ("Twist", "PoseStamped", "Path", "Odometry", "CameraInfo", "Image", "PointCloud2", "PointField",
                                  "Bool", "Float32", "Float32MultiArray", "String", "Marker", "MarkerArray")})
    sys.modules.update({
        "rclpy": ns(_lane_test_stub=True), "rclpy.node": ns(Node=_Node),
        "rclpy.qos": ns(QoSProfile=lambda **k: None, ReliabilityPolicy=ns(BEST_EFFORT=0), HistoryPolicy=ns(KEEP_LAST=0)),
        "geometry_msgs": ns(), "geometry_msgs.msg": msgs, "std_msgs": ns(), "std_msgs.msg": msgs,
        "nav_msgs": ns(), "nav_msgs.msg": msgs, "sensor_msgs": ns(), "sensor_msgs.msg": msgs,
        "visualization_msgs": ns(), "visualization_msgs.msg": msgs,
        "message_filters": ns(Subscriber=lambda *a, **k: None, ApproximateTimeSynchronizer=lambda *a, **k: sync),
        "tensorrt": ns(), "torch": ns(), "ultralytics": ns(YOLO=None),
    })


def test_lane_network_input_old_and_finetuned():
    """Old model: plain resize to 640x360. Fine-tuned model: resize to 640x360, 12 rows of 114 top and bottom, 384 high."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    from lane_utils import lane_net_input, lane_net_pad
    assert lane_net_pad(360) == 0 and lane_net_pad(384) == 12
    bgr = np.zeros((720, 1280, 3), np.uint8)
    bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2] = 10, 100, 200           # B, G, R
    old = lane_net_input(bgr, 640, 360)
    new = lane_net_input(bgr, 640, 384)
    assert old.shape == (360, 640, 3) and new.shape == (384, 640, 3) and old.dtype == np.float32
    assert np.allclose(old[0, 0], [200 / 255, 100 / 255, 10 / 255], atol=1e-5), "must be RGB, divided by 255"
    assert np.allclose(new[:12], 114 / 255) and np.allclose(new[-12:], 114 / 255), "padding rows must be 114"
    assert np.allclose(new[12:-12], old), "the picture inside the padding must equal the plain resize"
    small = lane_net_input(np.zeros((360, 640, 3), np.uint8), 640, 384)     # a half-size processed picture is fine too
    assert small.shape == (384, 640, 3)


def test_finetuned_onnx_gives_360x640_masks_after_cropping():
    """Runs the real fine-tuned network on the CPU (if onnxruntime and the file are here): input and output shapes,
    the output names the node relies on, and that cropping the padding gives the 360x640 the rest of the code expects."""
    try:
        import cv2  # noqa: F401
        import onnxruntime as ort
    except ImportError:
        return "cv2 / onnxruntime not installed"
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "onnx", "twinlitenetplus_small_kct_640x384.onnx")
    if not os.path.isfile(path):
        return "model file not here"
    from lane_utils import lane_net_input, lane_net_pad
    net = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    i = net.get_inputs()[0]
    assert tuple(i.shape) == (1, 3, 384, 640)
    assert [o.name for o in net.get_outputs()] == ["drivable", "lanes"], "perception_node.LaneNet reads the outputs by these names"
    bgr = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
    o0, o1 = net.run(None, {i.name: lane_net_input(bgr, 640, 384).transpose(2, 0, 1)[None]})
    pad = lane_net_pad(384)
    assert o0.shape == o1.shape == (1, 2, 384, 640)
    assert o0[:, :, pad:384 - pad].shape[2:] == (360, 640)


def test_perception_node_publishes_lane_guidance():
    """Runs the real PerceptionNode.process() with fake camera messages and fake networks (the networks
    return the masks of the simulated road). Checks what comes out on /lane/guidance and /lane/center_path."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    _stub_ros()
    import perception_node as pn

    class T(np.ndarray):                        # stands in for a torch tensor
        def cpu(self): return self
        def numpy(self): return np.asarray(self)

    def tensor(a):
        return np.asarray(a, dtype=np.float32).view(T)

    masks = {}
    pn.LaneNet = lambda path: (lambda bgr: (tensor(masks["road"]), tensor(masks["lane"])))
    none = types.SimpleNamespace(xyxy=tensor(np.zeros((0, 4))), cls=tensor(np.zeros(0)), conf=tensor(np.zeros(0)))
    pn.YOLO = lambda path, task=None: types.SimpleNamespace(predict=lambda *a, **k: [types.SimpleNamespace(boxes=none)])

    node = pn.PerceptionNode()
    node.info = types.SimpleNamespace(width=W, k=[FX, 0, CX, 0, FY, CY, 0, 0, 1])
    head = types.SimpleNamespace(stamp=0, frame_id="zed_left_camera_optical_frame")
    rgb = types.SimpleNamespace(header=head, height=H, width=W, encoding="bgr8", step=3 * W, data=np.zeros((H, W, 3), np.uint8).tobytes())
    depth = types.SimpleNamespace(header=head, height=H, width=W, encoding="32FC1", step=4 * W, data=np.full((H, W), 5.0, np.float32).tobytes())
    road, gm = Road(half_width=2.0, amp=0.0), GroundModel(FX, FY, CX, CY, CAM_H)
    for d, sign in ((-0.6, +1), (+0.6, -1)):       # vehicle right of the lane centre -> steer left, and the opposite
        node.lane_tracker = LaneTracker(LaneConfig())
        node.sda = node.sdl = None
        masks["road"], masks["lane"] = road.masks(gm, (0.0, d, 0.0))
        PUBLISHED.clear()
        node._t_vis = -1e9                          # debug pictures are made at most debug_hz a second: allow this one
        node.process(rgb, depth)
        g = PUBLISHED["/lane/guidance"].data
        assert len(g) == 8 and all(isinstance(x, float) for x in g) and g[7] == 0.0
        assert g[0] > 0.7 and g[1] * sign > math.radians(1.0) and abs(g[2] - (-d)) < 0.1, g
        path = PUBLISHED["/lane/center_path"]
        assert len(path.poses) > 10 and abs(path.poses[0].pose.position.y - CAM_H) < 1e-6      # on the ground, optical frame
        assert PUBLISHED["/perception/image"].encoding == "bgr8" and PUBLISHED["/perception/nearest_obstacle"].data == 99.0
    masks["road"], masks["lane"] = np.zeros((H, W), bool), np.zeros((H, W), bool)
    node.lane_tracker = LaneTracker(LaneConfig())
    node.sda = node.sdl = None
    node.process(rgb, depth)
    assert PUBLISHED["/lane/guidance"].data[0] == 0.0 and len(PUBLISHED["/lane/center_path"].poses) == 0
    # lane debug recorder: off by default; on, a frame without a lane is saved (picture + masks + depth), at most
    # lane_dump_max of them and not more often than lane_dump_gap
    import tempfile
    assert node.dump_dir == ""
    with tempfile.TemporaryDirectory() as tmp:
        node.process(rgb, depth)
        assert os.listdir(tmp) == []
        node.dump_dir, node.dump_max, node.dump_gap = tmp, 2, 0.0
        for _ in range(4):
            node.lane_tracker = LaneTracker(LaneConfig())
            node.sda = node.sdl = None
            node.process(rgb, depth)
        files = sorted(os.listdir(tmp))
        assert files == ["lane_000.jpg", "lane_000.npz", "lane_001.jpg", "lane_001.npz"], files
        z = np.load(os.path.join(tmp, "lane_000.npz"))
        assert z["road"].shape == (H, W) and z["depth"].shape == (H // 2, W // 2) and z["est"][0] == 0.0
        # a good lane is not saved
        node.dump_max, node.dump_n = 10, 2
        masks["road"], masks["lane"] = road.masks(gm, (0.0, 0.3, 0.0))
        node.lane_tracker = LaneTracker(LaneConfig())
        node.sda = node.sdl = None
        node.process(rgb, depth)
        assert len(os.listdir(tmp)) == 4


def _object_rig(boxes, classes, confs, patches):
    """The real PerceptionNode.process() with a pretend detector. boxes = [x1,y1,x2,y2] in pixels; patches = (box, depth).
    Returns (node, found, rgb, dmsg) or a string when OpenCV is missing."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    _stub_ros()
    import perception_node as pn

    class T(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)

    def tensor(a):
        return np.asarray(a, dtype=np.float32).view(T)

    depth = np.full((H, W), 12.0, np.float32)
    for (x1, y1, x2, y2), z in patches:
        depth[int(y1):int(y2), int(x1):int(x2)] = z
    found = types.SimpleNamespace(xyxy=tensor(boxes), cls=tensor(classes), conf=tensor(confs))
    empty = tensor(np.zeros((H, W)))
    pn.LaneNet = lambda path: (lambda bgr: (empty, empty))
    pn.YOLO = lambda path, task=None: types.SimpleNamespace(predict=lambda *a, **k: [types.SimpleNamespace(boxes=found)])
    node = pn.PerceptionNode()
    node.info = types.SimpleNamespace(width=W, k=[FX, 0, CX, 0, FY, CY, 0, 0, 1])
    head = types.SimpleNamespace(stamp=0, frame_id="zed_left_camera_optical_frame")
    rgb = types.SimpleNamespace(header=head, height=H, width=W, encoding="bgr8", step=3 * W, data=np.zeros((H, W, 3), np.uint8).tobytes())
    dmsg = types.SimpleNamespace(header=head, height=H, width=W, encoding="32FC1", step=4 * W, data=depth.tobytes())
    return node, found, rgb, dmsg, T


def _cam_box(x_left, x_right, z, top=-0.6, bottom=0.9):          # camera frame: x to the right, metres -> pixels
    return [CX + FX * x_left / z, CY + FY * top / z, CX + FX * x_right / z, CY + FY * bottom / z]


def test_perception_node_lists_objects():
    """process() with a pretend detector that finds a car and a person. /perception/objects must list both in the
    VEHICLE frame (x forward from the rear axle, y to the left), which is what behaviour_planner.py reads. The tracker
    confirms the person (5 m) after 2 pictures and the car (8 m) after 3: before that nothing is listed."""
    import json
    car, person = _cam_box(-1.5, 0.3, 8.0), _cam_box(1.0, 1.5, 5.0)      # car reaching into the path, person to the right
    rig = _object_rig([car, person], [2, 0], [0.9, 0.8], ((car, 8.0), (person, 5.0)))
    if isinstance(rig, str):
        return rig
    node, found, rgb, dmsg, T = rig
    PUBLISHED.clear()
    node.process(rgb, dmsg)                                             # picture 1: both only tentative
    assert json.loads(PUBLISHED["/perception/objects"].data)["objects"] == []
    assert PUBLISHED["/perception/nearest_obstacle"].data == 99.0       # far and not confirmed yet: the gate does not react
    node.process(rgb, dmsg)                                             # picture 2: the person is confirmed (living)
    assert [o["cls"] for o in json.loads(PUBLISHED["/perception/objects"].data)["objects"]] == ["person"]
    node.process(rgb, dmsg)                                             # picture 3: the car too
    objs = json.loads(PUBLISHED["/perception/objects"].data)["objects"]
    assert sorted(o["cls"] for o in objs) == ["car", "person"], objs
    c = next(o for o in objs if o["cls"] == "car")
    p = next(o for o in objs if o["cls"] == "person")
    assert abs(c["x"] - (8.0 + CAM_X)) < 0.2 and abs(c["y_left"] - 1.5) < 0.2 and abs(c["y_right"] + 0.3) < 0.2, c
    assert abs(p["x"] - (5.0 + CAM_X)) < 0.2 and abs(p["y_left"] + 1.0) < 0.2 and abs(p["y_right"] + 1.5) < 0.2, p
    assert c["id"] != p["id"] and c["seen"] and p["seen"]
    assert abs(PUBLISHED["/perception/nearest_obstacle"].data - 8.0) < 0.2 and PUBLISHED["/perception/nearest_vru"].data == 99.0
    found.xyxy, found.cls, found.conf = (np.zeros((0, 4), np.float32).view(T), np.zeros(0, np.float32).view(T), np.zeros(0, np.float32).view(T))
    node.process(rgb, dmsg)                                             # one picture with no detection: still bridged
    assert len(json.loads(PUBLISHED["/perception/objects"].data)["objects"]) == 2
    node.tracker.tracks.clear()                                         # nothing there any more: an empty list is still sent
    node.process(rgb, dmsg)
    assert json.loads(PUBLISHED["/perception/objects"].data) == {"objects": []}
    # tracker switched off: every box counts at once, as before
    node.use_tracker = False
    found.xyxy, found.cls, found.conf = (np.asarray([car, person], np.float32).view(T), np.asarray([2, 0], np.float32).view(T), np.asarray([0.9, 0.8], np.float32).view(T))
    node.process(rgb, dmsg)
    assert [o["cls"] for o in json.loads(PUBLISHED["/perception/objects"].data)["objects"]] == ["car", "person"]


def test_perception_node_depth_guard():
    """The depth guard inside the node (shadow mode): an object no detector knows stands 6 m ahead in the path ->
    /safety/depth_obstacle says 6 m while /perception/nearest_obstacle (detector based) says nothing; empty road -> 99;
    covered lens -> quality 0; a failing guard is switched off and perception goes on."""
    rig = _object_rig(np.zeros((0, 4)), [], [], ())
    if isinstance(rig, str):
        return rig
    node, found, rgb, dmsg, T = rig
    import test_depth_guard as dgt
    box = dgt.render([(6.0, 6.4, -0.2, 0.2, 0.6)])
    PUBLISHED.clear()
    for _ in range(4):
        dmsg.data = dgt.render().tobytes()
        node.process(rgb, dmsg)
    assert PUBLISHED["/safety/depth_obstacle"].data == 99.0 and PUBLISHED["/safety/depth_quality"].data > 0.9
    for _ in range(3):
        dmsg.data = box.tobytes()
        node.process(rgb, dmsg)
    assert abs(PUBLISHED["/safety/depth_obstacle"].data - 6.0) < 0.5, PUBLISHED["/safety/depth_obstacle"].data
    assert PUBLISHED["/perception/nearest_obstacle"].data == 99.0, "the detector knows nothing: that is the point of the guard"
    dmsg.data = np.full((H, W), np.nan, np.float32).tobytes()
    node.process(rgb, dmsg)
    assert PUBLISHED["/safety/depth_quality"].data < 0.1
    node.depth_guard.update = lambda *a, **k: 1 / 0
    PUBLISHED.clear()
    node.process(rgb, dmsg)
    assert not node.use_depth_guard and "/perception/nearest_obstacle" in PUBLISHED, "a broken guard must not stop perception"


def test_perception_node_blocked_needs_a_real_obstacle():
    """Through the real node: the road mask has an edge that jumps inwards 6 m ahead (a shadow), the lane is NOT reported
    blocked and still reaches far; with a real object in the depth at that place it IS blocked; with a blind depth the
    claim is kept (cannot be checked); the footpath that the mask calls road is cut out first."""
    rig = _object_rig(np.zeros((0, 4)), [], [], ())
    if isinstance(rig, str):
        return rig
    node, found, rgb, dmsg, T = rig
    import test_depth_guard as dgt
    import test_lane_shadow as sh
    road = (sh.OK & (sh.RIGHT > sh.KERB_L) & (sh.RIGHT < sh.KERB_R)) & ~((sh.FWD > 6.0) & (sh.RIGHT < sh.KERB_L + 1.6))
    node.lanenet = lambda bgr: (np.asarray(road, np.float32).view(T), np.zeros((H, W), np.float32).view(T))
    def blocked_after(depth, n=6):
        PUBLISHED.clear()
        dmsg.data = depth.tobytes()
        for _ in range(n):
            node.process(rgb, dmsg)
        return PUBLISHED["/lane/guidance"].data
    free = blocked_after(dgt.render())
    assert free[7] == 0.0 and free[0] > 0.4, f"false block reported: {list(free)}"
    assert node.lane_tracker.est.blocked_raw > 0, "the mask claim should still be seen (grey bar in the picture)"
    obj = blocked_after(dgt.render([(6.0, 6.4, -0.5, 0.5, 0.6)]))
    assert 4.0 < obj[7] < 8.0, f"real obstacle not reported: {list(obj)}"
    node.blocked_check.keep = 0
    blind = blocked_after(np.full((H, W), np.nan, np.float32))
    assert blind[7] > 0 and node.lane_tracker.est.blocked_state == "unverified", list(blind)


def test_perception_node_publishes_the_risk_speed():
    """Through the real node: nothing seen = no limit (99); a person confirmed in the path = a speed limit below the cruise speed
    and an entry for the person in /perception/risk."""
    import json
    empty = _object_rig(np.zeros((0, 4)), [], [], ())
    if isinstance(empty, str):
        return empty
    node, found, rgb, dmsg, T = empty
    PUBLISHED.clear()
    for _ in range(3):
        node.process(rgb, dmsg)
    assert PUBLISHED["/perception/risk_speed"].data == 99.0
    assert json.loads(PUBLISHED["/perception/risk"].data)["level"] == "clear"
    person = _cam_box(-0.3, 0.3, 5.0)
    node, found, rgb, dmsg, T = _object_rig([person], [0], [0.9], ((person, 5.0),))
    PUBLISHED.clear()
    for _ in range(4):
        node.process(rgb, dmsg)
    risk = json.loads(PUBLISHED["/perception/risk"].data)
    assert 0.0 <= PUBLISHED["/perception/risk_speed"].data < node.risk_vmax, risk
    assert risk["level"] in ("slow", "stop") and risk["items"][0]["cls"] == "person", risk


def test_perception_node_ghosts_flicker_and_sky():
    """Through the real node: a lens-flare ghost above the horizon is ignored; a one-picture 'frisbee' on the road is
    never confirmed; a car called car / truck / car stays one object; something close is reported at once."""
    import json
    ghost = [CX - 40, 20, CX + 40, 70]                                   # completely above the horizon row (CY)
    road_ghost = _cam_box(-0.3, 0.3, 7.0, top=0.3, bottom=0.9)           # on the road, 7 m ahead
    car = _cam_box(-0.8, 0.8, 9.0)
    rig = _object_rig([ghost], [29], [0.6], ((ghost, 5.0),))             # 29 = frisbee
    if isinstance(rig, str):
        return rig
    node, found, rgb, dmsg, T = rig
    def say(boxes, classes, confs):
        found.xyxy = np.asarray(boxes, np.float32).reshape(-1, 4).view(T)
        found.cls, found.conf = np.asarray(classes, np.float32).view(T), np.asarray(confs, np.float32).view(T)
        node.process(rgb, dmsg)
        return json.loads(PUBLISHED["/perception/objects"].data)["objects"], PUBLISHED["/perception/nearest_obstacle"].data
    PUBLISHED.clear()
    for _ in range(6):                                                   # the sky ghost, picture after picture
        objs, near = say([ghost], [29], [0.6])
        assert objs == [] and near == 99.0, (objs, near)
    node.sky_rule = False                                                # without the rule it would count as an object
    for _ in range(4):
        objs, near = say([ghost], [29], [0.6])
    assert [o["cls"] for o in objs] == ["frisbee"], objs
    node.sky_rule = True
    node.tracker.tracks.clear()
    patch = ((road_ghost, 7.0), (car, 9.0))
    node, found, rgb, dmsg, T = _object_rig([road_ghost], [29], [0.5], patch)
    PUBLISHED.clear()
    objs, near = say([road_ghost], [29], [0.5])                          # a single picture on the road
    assert objs == [] and near == 99.0
    for _ in range(5):
        objs, near = say([], [], [])
    assert objs == []                                                    # it never came back: never confirmed
    for k, name in enumerate([2, 7, 2, 2, 7, 2]):                        # car, truck, car ... one steady car
        objs, near = say([car], [name], [0.8])
    assert len(objs) == 1 and objs[0]["cls"] == "car" and objs[0]["id"] == 1, objs
    node, found, rgb, dmsg, T = _object_rig([_cam_box(-0.4, 0.4, 2.0)], [2], [0.8], ((_cam_box(-0.4, 0.4, 2.0), 2.0),))
    PUBLISHED.clear()
    objs, near = say([_cam_box(-0.4, 0.4, 2.0)], [2], [0.8])             # 2 m ahead, first picture
    assert len(objs) == 1 and abs(near - 2.0) < 0.2, (objs, near)



def test_perception_node_lane_network_every_second_picture():
    """lane_every=2: YOLO and the objects on every picture, the lane network and /lane/guidance on every second one;
    the pictures in between still get the (previous) road for the depth guard and no crash."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    _stub_ros()
    import perception_node as pn

    class T(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)

    def tensor(a):
        return np.asarray(a, dtype=np.float32).view(T)

    calls = []
    road, gm = Road(half_width=2.0, amp=0.0), GroundModel(FX, FY, CX, CY, CAM_H)
    masks = road.masks(gm, (0.0, 0.0, 0.0))
    pn.LaneNet = lambda path: (lambda bgr: calls.append(1) or (tensor(masks[0]), tensor(masks[1])))
    none = types.SimpleNamespace(xyxy=tensor(np.zeros((0, 4))), cls=tensor(np.zeros(0)), conf=tensor(np.zeros(0)))
    pn.YOLO = lambda path, task=None: types.SimpleNamespace(predict=lambda *a, **k: [types.SimpleNamespace(boxes=none)])
    node = pn.PerceptionNode()
    assert node.lane_every == 2
    node.info = types.SimpleNamespace(width=W, k=[FX, 0, CX, 0, FY, CY, 0, 0, 1])
    head = types.SimpleNamespace(stamp=0, frame_id="zed_left_camera_optical_frame")
    rgb = types.SimpleNamespace(header=head, height=H, width=W, encoding="bgr8", step=3 * W, data=np.zeros((H, W, 3), np.uint8).tobytes())
    depth = types.SimpleNamespace(header=head, height=H, width=W, encoding="32FC1", step=4 * W, data=np.full((H, W), 5.0, np.float32).tobytes())
    objects = guidance_msgs = 0
    for _ in range(6):
        PUBLISHED.clear()
        node.process(rgb, depth)
        objects += "/perception/objects" in PUBLISHED
        guidance_msgs += "/lane/guidance" in PUBLISHED
        assert "/safety/depth_quality" in PUBLISHED                  # the depth guard runs on every picture
    assert objects == 6 and len(calls) == 3 and guidance_msgs == 3, (objects, len(calls), guidance_msgs)


def _plain_node():
    """PerceptionNode with fake networks that find nothing (for the input checks)."""
    _stub_ros()
    import perception_node as pn

    class T(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)

    def tensor(a):
        return np.asarray(a, dtype=np.float32).view(T)

    pn.LaneNet = lambda path: (lambda bgr: (tensor(np.zeros((H, W))), tensor(np.zeros((H, W)))))
    none = types.SimpleNamespace(xyxy=tensor(np.zeros((0, 4))), cls=tensor(np.zeros(0)), conf=tensor(np.zeros(0)))
    pn.YOLO = lambda path, task=None: types.SimpleNamespace(predict=lambda *a, **k: [types.SimpleNamespace(boxes=none)])
    node = pn.PerceptionNode()
    node.info = types.SimpleNamespace(width=W, height=H, k=[FX, 0, CX, 0, FY, CY, 0, 0, 1])
    node.sync_slop_ms = 2.0                       # set in __init__ only where the subscriptions are made
    return pn, node


def _pair(t_rgb, t_depth, frame_rgb="zed_left_camera_optical_frame", frame_depth="zed_left_camera_optical_frame", dw=W, dh=H):
    def head(t, f):
        return types.SimpleNamespace(stamp=types.SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))), frame_id=f)
    rgb = types.SimpleNamespace(header=head(t_rgb, frame_rgb), height=H, width=W, encoding="bgr8", step=3 * W,
                                data=np.zeros((H, W, 3), np.uint8).tobytes())
    depth = types.SimpleNamespace(header=head(t_depth, frame_depth), height=dh, width=dw, encoding="32FC1", step=4 * dw,
                                  data=np.full((dh, dw), 5.0, np.float32).tobytes())
    return rgb, depth


def _clock(node, t):
    node.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(t * 1e9)))


def test_perception_node_rejects_pairs_that_do_not_belong_together_or_are_old():
    """on_frame(): rgb and depth of different grabs (33 ms apart at 30 Hz), different frames, camera_info of another
    shape and pictures older than max_picture_age_ms are not processed, and are counted."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    pn, node = _plain_node()
    done = []
    node.process = lambda rgb, depth: done.append(stamp_of(rgb))
    stamp_of = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9    # noqa: E731
    t = 1000.0
    _clock(node, t + 0.08)
    assert node.max_age == 300.0
    node.on_frame(*_pair(t, t))                                          # same grab, 80 ms old: used
    node.on_frame(*_pair(t, t + 0.0333))                                 # depth of the next grab: not used
    node.on_frame(*_pair(t + 0.0333, t))                                 # depth of the previous grab: not used
    node.on_frame(*_pair(t, t + 0.001))                                  # 1 ms: within sync_slop_ms
    node.on_frame(*_pair(t, t, frame_depth="map"))                       # other frame: not used
    node.on_frame(*_pair(t, t, dw=W // 2, dh=H))                         # camera_info does not fit: not used
    _clock(node, t + 0.5)
    node.on_frame(*_pair(t, t))                                          # 500 ms old: not used
    assert len(done) == 2, done
    s = node._in
    assert (s["rejected"], s["frame_id"], s["info"], s["stale"]) == (2, 1, 1, 1), s
    assert s["diff"] == 3 and abs(s["diff_max"] - 33.3) < 0.5
    node.max_age = 0.0                                                   # 0 = check off
    node.on_frame(*_pair(t, t))
    assert len(done) == 3


def test_perception_node_cpu_stage_drops_old_or_overwritten_pictures():
    """process_cpu(): a picture that is already too old when its CPU stage starts, or whose shared memory slot was
    given out again (two processes), sends nothing (no distances for the gate made from the wrong picture)."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "cv2 not installed"
    pn, node = _plain_node()
    t = 1000.0
    rgb, depth = _pair(t, t)
    _clock(node, t + 0.05)
    PUBLISHED.clear()
    node.process_cpu(node.stage1(rgb, depth))
    assert "/perception/nearest_vru" in PUBLISHED and "/perception/objects" in PUBLISHED
    ctx = node.stage1(rgb, depth)
    _clock(node, t + 0.4)                                                # waited 350 ms more
    PUBLISHED.clear()
    node.process_cpu(ctx)
    assert PUBLISHED == {} and node._stale == 1
    _clock(node, t + 0.05)
    ctx = node.stage1(rgb, depth)
    ctx["check"] = lambda: False                                         # the slot holds another picture now
    PUBLISHED.clear()
    try:
        node.process_cpu(ctx)
        raise AssertionError("an overwritten picture must not be used")
    except RuntimeError as e:
        assert "overwritten" in str(e)
    assert "/perception/nearest_vru" not in PUBLISHED and "/perception/objects" not in PUBLISHED


def test_process_link_slot_is_never_handed_out_twice():
    """Two processes: a slot that was SENT to the CPU process stays in use when the GPU stage fails afterwards (the lane
    network raised); before, it went back on the free list AND came back from the CPU process, so two pictures could
    share its memory. A slot is given out once; a second give-back is counted, not used; an overwritten slot is noticed."""
    import multiprocessing as mp
    _stub_ros()
    import perception_node as pn
    L = pn.ProcessLink.create(mp.get_context("spawn"), tag=f"test{os.getpid()}")
    try:
        errors = []
        node = types.SimpleNamespace(link=L, cpu_proc=None, _g_t=time.monotonic(), _g_n=0, _g_drop=0, _s1_ms=30.0, pipe_slack=40.0,
                                     get_logger=lambda: types.SimpleNamespace(info=lambda *a, **k: None, error=lambda *a, **k: errors.append(a)))
        stamp = types.SimpleNamespace(sec=1000, nanosec=0)
        c = {"frame": "f", "intr": (1, 1, 1, 1), "dh": 4, "dw": 4, "xyxy": np.zeros((0, 4)), "cls": np.zeros(0), "cnf": np.zeros(0),
             "tm1": {}, "age0": 0.0, "t1_end": 0.0, "stamp": stamp, "bgr": np.zeros((4, 4, 3), np.uint8), "depth": np.ones((4, 4), np.float32)}

        def fails_after_handoff(rgb, depth, handoff=None, lane_done=None):
            handoff(c)
            raise RuntimeError("lane network failed")

        def fails_before_handoff(rgb, depth, handoff=None, lane_done=None):
            raise RuntimeError("decode failed")

        node.stage1 = fails_after_handoff
        try:
            pn.PerceptionNode._process_link(node, None, None)
        except RuntimeError:
            pass
        kind, slot, meta = L.rx.recv()
        assert kind == "obj" and slot == 0 and meta["seq"] == 1
        assert 0 not in L.free and L.busy == {0} and L.sent.value == 1, (L.free, L.busy)
        assert L.still_mine(0, 1)
        L.started.value = 1                                              # the CPU process took it
        node.stage1 = fails_before_handoff
        try:
            pn.PerceptionNode._process_link(node, None, None)
        except RuntimeError:
            pass
        assert sorted(L.free) == [1, 2] and L.busy == {0}                # slot 1 was never sent: back at once
        L.free_tx.send(0)                                                # the CPU process is done with slot 0
        L.free_tx.send(0)                                                # ... and (a bug) gives it back again
        got = L.take_slot()
        assert sorted(L.free + [got]) == [0, 1, 2], (got, L.free)       # slot 0 once, not twice
        assert L.bad_free == 1 and L.busy == set()
        # an overwritten slot is noticed by its number
        L.send_obj(2, c)
        assert L.still_mine(2, L.seq)
        old = L.seq
        L.send_obj(2, c)
        assert not L.still_mine(2, old)
    finally:
        L.unlink()


def test_lane_follower_logic():
    _stub_ros()
    import lane_follower as lf
    deg = math.radians
    # ---- follow mode
    f = lf.LaneFollower()
    f.mode, t = "follow", 100.0
    good = types.SimpleNamespace(data=[0.9, deg(10), 0.2, 0.0, 0.0, 3.5, 6.0])
    f.on_guidance(good, now=t)
    assert f.follow(t) == (0.0, 0.0, "LANE_IDLE")                           # never moves before /lane/go
    f.go, f.t_guid, f.t_good = True, -1e9, None
    assert f.follow(t)[2] == "LANE_LOST"                                    # nothing received yet
    f.on_guidance(good, now=t)
    assert f.follow(t)[2] == "LANE_WAIT"                                    # must be good for start_delay first
    for i in range(1, 12):                                                  # 10 Hz guidance for 1.1 s
        f.on_guidance(good, now=t + 0.1 * i)
    v, w, state = f.follow(t + 1.1)
    assert state == "LANE_FOLLOW" and 0.3 < v <= f.speed
    assert abs(math.atan(f.wheelbase * w / v) - deg(10)) < 1e-6             # twist encodes the 10 deg steering
    assert f.follow(t + 1.1 + f.timeout + 0.1) == (0.0, 0.0, "LANE_LOST")   # guidance went silent -> stop
    f.on_guidance(types.SimpleNamespace(data=[0.2, deg(10), 0.2, 0.0, 0.0, 3.5, 6.0]), now=t + 3.0)
    assert f.follow(t + 3.0)[2] == "LANE_LOST"                              # low confidence -> stop
    for i in range(12):                                                     # good lane, but blocked 4 m ahead -> stop
        f.on_guidance(types.SimpleNamespace(data=[0.9, deg(2), 0.1, 0.0, 0.0, 3.5, 6.0, 4.0]), now=t + 4.0 + 0.1 * i)
    assert f.follow(t + 5.1) == (0.0, 0.0, "LANE_BLOCKED")
    for i in range(12):                                                     # blocked far away (12 m): keep going
        f.on_guidance(types.SimpleNamespace(data=[0.9, deg(2), 0.1, 0.0, 0.0, 3.5, 6.0, 12.0]), now=t + 5.2 + 0.1 * i)
    assert f.follow(t + 6.3)[2] == "LANE_FOLLOW"
    # ---- assist mode
    a = lf.LaneFollower()
    a.mode = "assist"
    a.on_guidance(types.SimpleNamespace(data=[0.9, deg(6), 0.2, 0.0, 0.0, 3.5, 6.0]), now=t)
    v, w, state = a.assist(1.0, 0.0, t)                                     # Nav2 says straight, lane says 6 deg left
    d = math.degrees(math.atan(a.wheelbase * w / v))
    assert state == "ASSIST" and 0.5 < d <= math.degrees(a.max_correction) + 1e-6, d
    a.on_guidance(types.SimpleNamespace(data=[0.9, deg(-30), 0.2, 0.0, 0.0, 3.5, 6.0]), now=t)
    v, w, state = a.assist(1.0, 0.0, t)                                     # correction is capped
    assert abs(math.degrees(math.atan(a.wheelbase * w / v)) + math.degrees(a.max_correction)) < 1e-6
    wn = 1.0 * math.tan(deg(25)) / a.wheelbase
    assert a.assist(1.0, wn, t) == (1.0, wn, "NAV_TURN")                    # Nav2 is turning (junction): do not touch
    assert a.assist(1.0, 0.1, t + 5.0) == (1.0, 0.1, "NAV_ONLY")            # lane info stale: pass Nav2 through
    assert a.assist(0.0, 0.0, t) == (0.0, 0.0, "NAV_ONLY")                  # stopped: pass through
    a.on_guidance(types.SimpleNamespace(data=[0.9, deg(6), 0.2, 0.0, 0.0, 3.5, 6.0, 3.0]), now=t)
    assert a.assist(1.0, 0.0, t) == (1.0, 0.0, "NAV_ONLY")                  # lane blocked close ahead: do not steer into it


def _plot(results, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.1 * len(results)), sharex=True)
    for ax, (name, s) in zip(axes, results.items()):
        a = np.array([(l[0], l[1]) for l in s["log"]])
        ax.axhspan(s["target"] - s["limit"], s["target"] + s["limit"], color="0.9")
        ax.axhline(s["target"], color="0.5", lw=0.8)
        ax.plot(a[:, 0], a[:, 1], lw=1.5)
        ax.set_ylabel("offset (m)"); ax.set_title(name, fontsize=9, loc="left")
        ax.set_ylim(-s["road"].hw, s["road"].hw)
    axes[-1].set_xlabel("time (s)   |   grey band = allowed error around the target position, y-range = road width")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "lane_closed_loop.png"), dpi=110)
    print("wrote", os.path.join(outdir, "lane_closed_loop.png"))


if __name__ == "__main__":
    print("unit checks")
    for fn in (test_ground_model_round_trip, test_signs_on_straight_road, test_no_road_is_invalid, test_estimate_horizon):
        fn(); print("  PASS ", fn.__name__)
    print("closed loop: simulated road -> masks -> lane_utils -> steering -> bicycle model")
    res = run_scenarios(verbose=True)
    fx = _road_end()
    print(f"  PASS  road ends at 30 m: lane lost, vehicle front stopped at {fx:.1f} m")
    gap = test_person_at_the_road_edge_is_passed()
    print(f"  PASS  person standing 0.4 m from the left kerb: enough room, passed {gap:.2f} m from them without leaving its line")
    d1, d2 = test_person_in_the_way_stops_the_vehicle()
    print(f"  PASS  person 0.9 m from the kerb / in the middle of the lane: lane blocked, stopped {d1:.1f} m / {d2:.1f} m before them")
    test_lane_follower_logic()
    print("  PASS  lane_follower.py follow / assist logic")
    for fn in (test_lane_network_input_old_and_finetuned, test_finetuned_onnx_gives_360x640_masks_after_cropping):
        skipped = fn()
        print(f"  SKIP  {fn.__name__}: {skipped}" if skipped else f"  PASS  {fn.__name__}")
    skipped = test_perception_node_publishes_lane_guidance()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py publishes /lane/guidance and /lane/center_path")
    skipped = test_perception_node_depth_guard()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py: depth guard finds the unknown object, says blind, and cannot stop perception")
    skipped = test_perception_node_blocked_needs_a_real_obstacle()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py: BLOCKED only with a real obstacle (false mask edge dropped, real object kept, blind depth keeps it)")
    skipped = test_perception_node_publishes_the_risk_speed()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py publishes /perception/risk and /perception/risk_speed")
    skipped = test_perception_node_lists_objects()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py lists the confirmed objects on /perception/objects")
    skipped = test_perception_node_ghosts_flicker_and_sky()
    print("  SKIP  perception_node.py: " + skipped if skipped else "  PASS  perception_node.py: sky ghosts, one-picture ghosts and flicker do not count; close objects at once")
    if "--plot" in sys.argv:
        _plot(res, os.path.join(ROOT, "tests", "out"))
    bad = [n for n, s in res.items() if not s["ok"]]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)
