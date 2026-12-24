#!/usr/bin/env python3
"""perception_node.py - YOLO + TwinLiteNet on top of the ZED ROS 2 wrapper.

The ZED wrapper owns the camera (live or SVO replay), so this node does NOT open the camera.
It only subscribes to the wrapper topics, runs the team's TensorRT engines and publishes:

  /perception/image            annotated debug image (bgr8)
  /perception/lane_mask        mono8, 255 = lane line
  /perception/drivable_area    mono8, 255 = drivable road
  /perception/obstacles        PointCloud2 (optical frame): real 3D points of detected objects
  /perception/offroad_points   PointCloud2: non-drivable pixels with valid depth (optional)
  /perception/objects_3d       MarkerArray (labels + distance) for RViz
  /perception/nearest_obstacle Float32  nearest object ahead in the driving corridor (m, 99 = none)
  /perception/nearest_vru      Float32  nearest person/bicycle/animal ahead (m, 99 = none)
  /perception/objects          String   JSON list of every detected object with a distance, vehicle frame:
                                        {"objects": [{"cls": "car", "x": 9.8, "y_left": 1.5, "y_right": -0.3}], "stamp": 1765700000.123}
                                        (x forward from the rear axle, y to the left; read by behaviour_planner.py)
  /lane/guidance               Float32MultiArray  lane keeping (see lane_utils.py):
                               [confidence 0..1, steering rad (+ = left), lateral_error m (+ = lane centre is
                                left of the vehicle), heading_error rad, curvature 1/m, lane_width m, lookahead m,
                                blocked m (distance ahead of the camera where the lane is blocked, 0 = free)]
                               confidence 0 = no lane found
  /lane/center_path            Path (optical frame): the lane centre line the steering is computed from
  /lane/estimate               Float32MultiArray: [valid 0/1, confidence, c0, c1, c2, z_min, z_max, road_width (-1 = unknown)]
                               the lane centre as right(fwd) = c0 + c1*fwd + c2*fwd^2 (m, camera ground frame), for the live road

Run inside the team's Docker image:  ./run.sh node   (see README_integration.md)
"""
import array
import json
import math
import os
import threading
import time

import cv2
import numpy as np

import message_filters
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Float32, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray

from tracker3d import ObjectTracker, TrackerConfig, above_horizon, corridor_distance, horizon_row, sanity_class
from depth_guard import DepthGuard, DepthGuardConfig
from road_filter import RoadFilter, RoadFilterConfig
from risk_core import RiskConfig, RiskSmoother, assess as assess_risk, from_tracker
from lane_utils import BlockedCheck, GroundModel, LaneConfig, LaneTracker, centerline_points, draw_lane, guidance, lane_net_input, lane_net_pad
from perception_utils import (backproject, ground_range_points, image_to_numpy, nearest_in_corridor,
                              object_extent, object_points, to_bgr)

COCO = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush".split(",")
VRU = {"person", "bicycle", "motorcycle", "dog", "cat", "cow", "horse", "sheep"}


trt = torch = None      # tensorrt / torch: loaded by _gpu_libs() in the GPU process only (the CPU process never needs them)
YOLO = None             # ultralytics.YOLO: loaded only when the direct TensorRT path cannot be used


def _gpu_libs():
    global trt, torch
    if torch is None:
        import tensorrt as _trt
        import torch as _torch
        trt, torch = _trt, _torch


def _ultralytics_yolo():
    global YOLO
    if YOLO is None:
        from ultralytics import YOLO as _Y
        YOLO = _Y
    return YOLO


LANE_ENGINES = {"kct": "twinlitenetplus_kct_fp16.engine", "old": "twinlitenet_fp16.engine"}


class StageTimer:
    """ms per named stage of one picture: mark(name) charges the time since the last mark to that name."""

    def __init__(self):
        self.t, self.ms = time.perf_counter(), {}

    def mark(self, name):
        t = time.perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + (t - self.t) * 1000.0
        self.t = t


def stamp_seconds(stamp):
    """ROS time stamp -> seconds (0.0 when it has no time, e.g. in tests)."""
    return float(getattr(stamp, "sec", 0)) + 1e-9 * float(getattr(stamp, "nanosec", 0))


class LaneNet:
    """Lane network as a TensorRT engine: the fine-tuned TwinLiteNet+ (input 640x384, letterbox, outputs `drivable` and
    `lanes`) or the old TwinLiteNet (input 640x360). Which one is read from the engine itself. Returns the probability of
    "road" and of "lane line" as 360x640 tensors, in both cases."""

    def __init__(self, path):
        _gpu_libs()
        with open(path, "rb") as f, trt.Runtime(trt.Logger(trt.Logger.WARNING)) as rt:
            self.eng = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        tmap = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32}
        self.in_n, self.outs, self.ih, self.iw = None, {}, 360, 640
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            s = tuple(self.eng.get_tensor_shape(n))
            dt = tmap[self.eng.get_tensor_dtype(n)]
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_n, self.ih, self.iw = n, s[2], s[3]
            else:
                b = torch.empty(s, dtype=dt, device="cuda")
                self.ctx.set_tensor_address(n, b.data_ptr())
                self.outs[n] = b
        names = list(self.outs)
        # the fine-tuned model names its outputs; the old one is read in the order it was built (road first, lanes second)
        self.o_road = "drivable" if "drivable" in self.outs else names[0]
        self.o_lane = "lanes" if "lanes" in self.outs else names[1]
        self.pad = lane_net_pad(self.ih)
        self.stream = torch.cuda.current_stream()

    def __call__(self, bgr):
        rgb = lane_net_input(bgr, self.iw, self.ih)
        inp = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous().cuda()
        self.ctx.set_tensor_address(self.in_n, inp.data_ptr())
        if not self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream):
            raise RuntimeError("lane network inference failed")
        o0, o1 = self.outs[self.o_road][0].float(), self.outs[self.o_lane][0].float()
        if self.pad:                                          # drop the letterbox rows
            o0, o1 = o0[:, self.pad:self.ih - self.pad], o1[:, self.pad:self.ih - self.pad]
        e0, e1 = torch.exp(o0), torch.exp(o1)
        da = e0[1] / (e0[0] + e0[1] + 1e-6)
        ll = e1[1] / (e1[0] + e1[1] + 1e-6)
        return da, ll


class YoloTRT:
    """YOLO as a plain TensorRT engine, without the Ultralytics wrapper: letterbox, colour order and scaling on the GPU,
    then class-aware NMS (IoU 0.7, at most 300 boxes, score > conf), as Ultralytics does. Same boxes as
    YOLO.predict() (checked on 80 loop1 pictures: 105 of 105 boxes identical), with far less Python per picture, so the
    CPU stage (another thread) is held up less. Reads the Ultralytics engine file (metadata header) or a plain plan."""

    def __init__(self, path, iou=0.7, max_det=300):
        _gpu_libs()
        import struct
        import torchvision                                     # noqa: F401  (NMS; checked here, so a missing one falls back)
        with open(path, "rb") as f:
            raw = f.read()
        n = struct.unpack("<i", raw[:4])[0]
        plan = raw[4 + n:] if 0 < n < 1_000_000 and raw[4:5] == b"{" else raw
        with trt.Runtime(trt.Logger(trt.Logger.WARNING)) as rt:
            self.eng = rt.deserialize_cuda_engine(plan)
        if self.eng is None:
            raise RuntimeError(f"cannot load {path}")
        self.ctx = self.eng.create_execution_context()
        tmap = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        for i in range(self.eng.num_io_tensors):
            name = self.eng.get_tensor_name(i)
            shape, dt = tuple(self.eng.get_tensor_shape(name)), tmap[self.eng.get_tensor_dtype(name)]
            buf = torch.empty(shape, dtype=dt, device="cuda")
            self.ctx.set_tensor_address(name, buf.data_ptr())
            if self.eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = buf
            else:
                self.out = buf
        _, _, self.h, self.w = self.inp.shape
        if self.out.shape[1] != 84:
            raise RuntimeError(f"unexpected YOLO output {tuple(self.out.shape)} (want 1 x 84 x N)")
        self.iou, self.max_det = iou, max_det
        self.stream = torch.cuda.current_stream()

    def __call__(self, bgr, conf):
        import torchvision
        h, w = bgr.shape[:2]
        r = min(self.h / h, self.w / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        t = torch.from_numpy(bgr).cuda().permute(2, 0, 1)[[2, 1, 0]].unsqueeze(0).to(self.inp.dtype).div_(255.0)
        if (nh, nw) != (h, w):
            t = torch.nn.functional.interpolate(t.float(), size=(nh, nw), mode="bilinear", align_corners=False).to(self.inp.dtype)
        self.inp.fill_(114.0 / 255.0)                         # Ultralytics' grey border
        self.inp[:, :, top:top + nh, left:left + nw] = t
        if not self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream):
            raise RuntimeError("YOLO inference failed")
        o = self.out[0].float().T                              # N x 84: cx cy w h + 80 class scores
        sc, cl = o[:, 4:].max(1)
        k = sc > conf
        o, sc, cl = o[k], sc[k], cl[k]
        xy = torch.cat([o[:, :2] - o[:, 2:4] / 2, o[:, :2] + o[:, 2:4] / 2], 1)
        keep = torchvision.ops.batched_nms(xy, sc, cl, self.iou)[: self.max_det]
        b = xy[keep].cpu().numpy()
        b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clip(0, w)
        b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clip(0, h)
        return b, cl[keep].cpu().numpy().astype(int), sc[keep].cpu().numpy()


# ------------------------------------------------------------------ two processes (pipeline_process:=true)
# The GPU stage (pictures in, YOLO, lane network) and the CPU stage (3D boxes, tracking, lane tracking, depth guard,
# publishing) run in two processes, so they no longer wait for each other's Python lock (measured: YOLO alone 12 ms,
# 35-39 ms inside one process next to the CPU thread). The pictures go through shared memory slots (no copy in the
# CPU process); a pipe carries the small rest. Per picture: ("obj", slot, meta) after YOLO, ("lane", slot, meta) after
# the lane network. The CPU process gives a slot back when it is done with it.
SLOTS = 3
SLOT_SHAPES = {"bgr": ((720, 1280, 3), np.uint8), "depth": ((720, 1280), np.float32),
               "sda": ((720, 1280), np.float32), "sdl": ((720, 1280), np.float32)}


def _slot_name(i, key, tag=""):
    return f"percep_{os.getuid()}{tag}_{i}_{key}"


class ProcessLink:
    """Both ends of the GPU -> CPU process connection. create() in the GPU process, attach() in the CPU process."""

    def __init__(self):
        self.shm, self.arr = [], []
        self.seq, self.busy, self.bad_free = 0, set(), 0       # GPU side: last picture number, slots in the CPU process

    @classmethod
    def create(cls, mpctx, tag=""):
        from multiprocessing import shared_memory
        self = cls()
        self.tag = tag
        for i in range(SLOTS):
            bufs, arrs = {}, {}
            for key, (shape, dt) in SLOT_SHAPES.items():
                name = _slot_name(i, key, tag)
                try:                                           # left over from a run that was killed
                    old = shared_memory.SharedMemory(name=name)
                    old.close()
                    old.unlink()
                except FileNotFoundError:
                    pass
                bufs[key] = shared_memory.SharedMemory(name=name, create=True, size=int(np.prod(shape)) * np.dtype(dt).itemsize)
                arrs[key] = np.ndarray(shape, dt, buffer=bufs[key].buf)
            self.shm.append(bufs)
            self.arr.append(arrs)
        self.rx, self.tx = mpctx.Pipe(duplex=False)            # GPU -> CPU: pictures
        self.free_rx, self.free_tx = mpctx.Pipe(duplex=False)  # CPU -> GPU: slots given back
        self.s2_start = mpctx.Value("d", 0.0, lock=False)      # perf_counter() when the CPU stage started, 0 = idle
        self.s2_ms = mpctx.Value("d", 80.0, lock=False)        # running mean of the CPU stage (ms)
        # pictures sent / started on: each counter is written by ONE process only, so no lock is needed
        self.sent = mpctx.Value("q", 0, lock=False)            # GPU process
        self.started = mpctx.Value("q", 0, lock=False)         # CPU process
        # number of the picture each slot holds, written by the GPU process BEFORE it writes the picture: the CPU process
        # compares it with the number it was sent, so a slot overwritten while in use is noticed instead of read
        self.slot_seq = mpctx.Array("q", SLOTS, lock=False)
        self.free = list(range(SLOTS))
        return self

    def spec(self):
        return {"rx": self.rx, "free_tx": self.free_tx, "s2_start": self.s2_start, "s2_ms": self.s2_ms, "sent": self.sent,
                "started": self.started, "slot_seq": self.slot_seq, "tag": self.tag}

    @classmethod
    def attach(cls, spec):
        from multiprocessing import resource_tracker, shared_memory
        self = cls()
        for i in range(SLOTS):
            bufs, arrs = {}, {}
            for key, (shape, dt) in SLOT_SHAPES.items():
                bufs[key] = shared_memory.SharedMemory(name=_slot_name(i, key, spec.get("tag", "")))
                try:                                           # only the creator may remove them (Python 3.10 tracker bug)
                    resource_tracker.unregister(bufs[key]._name, "shared_memory")
                except Exception:                              # noqa: BLE001
                    pass
                arrs[key] = np.ndarray(shape, dt, buffer=bufs[key].buf)
            self.shm.append(bufs)
            self.arr.append(arrs)
        self.__dict__.update(spec)
        return self

    def unlink(self):
        for bufs in self.shm:
            for b in bufs.values():
                try:
                    b.close()
                    b.unlink()
                except Exception:                              # noqa: BLE001
                    pass

    # ---- GPU side ----
    def take_slot(self):
        while self.free_rx.poll():
            self.give_back(self.free_rx.recv())
        return self.free.pop(0) if self.free else None

    def give_back(self, slot):
        """A slot the CPU process is done with, or one that was never sent. A slot given back twice would be handed out
        twice and two pictures would share its memory: the second time is counted (bad_free), not used."""
        if slot in self.free:
            self.bad_free += 1
            return
        self.busy.discard(slot)
        self.free.append(slot)

    def _put(self, slot, key, a):
        h, w = a.shape[:2]
        self.arr[slot][key][:h, :w] = a
        return a.shape

    def send_obj(self, slot, c):
        meta = {k: c[k] for k in ("frame", "intr", "dh", "dw", "xyxy", "cls", "cnf", "tm1", "age0", "t1_end")}
        meta["stamp"] = (int(c["stamp"].sec), int(c["stamp"].nanosec))
        self.seq += 1
        self.slot_seq[slot] = self.seq                         # first the number, then the picture (see slot_seq)
        meta["seq"] = self.seq
        meta["bgr_shape"], meta["depth_shape"] = self._put(slot, "bgr", c["bgr"]), self._put(slot, "depth", c["depth"])
        self.tx.send(("obj", slot, meta))
        self.busy.add(slot)
        self.sent.value += 1                                   # after the send: a failed send changes no counter

    def send_lane(self, slot, c):
        meta = {"lane_new": c.get("lane_new", True), "lane_ms": c.get("lane_ms", 0.0), "has": c["sda"] is not None}
        if meta["has"]:
            meta["sda_shape"], meta["sdl_shape"] = self._put(slot, "sda", c["sda"]), self._put(slot, "sdl", c["sdl"])
        self.tx.send(("lane", slot, meta))

    # ---- CPU side ----
    def still_mine(self, slot, seq):
        """True while the slot still holds picture number seq (it was not given out again and overwritten)."""
        return self.slot_seq[slot] == seq

    def view(self, slot, key, shape):
        return self.arr[slot][key][:shape[0], :shape[1]]


class _LaneFromPipe:
    """Stands in for the threading.Event of the one-process pipeline: wait() reads the lane message of this picture."""

    def __init__(self, link, ctx):
        self.link, self.ctx, self.done = link, ctx, False

    def wait(self, timeout=None):
        if self.done:
            return True
        while self.link.rx.poll(timeout):
            kind, slot, m = self.link.rx.recv()
            if kind == "obj":                              # cannot happen (lane N is always sent before picture N+1)
                self.link.started.value += 1
                self.link.free_tx.send(slot)
                continue
            if slot != self.ctx["slot"]:
                continue                                   # a late lane message of an earlier picture
            self.done = True
            self.ctx["lane_new"], self.ctx["lane_ms"] = m["lane_new"], m["lane_ms"]
            if m["has"]:
                self.ctx["sda"] = self.link.view(slot, "sda", m["sda_shape"])
                self.ctx["sdl"] = self.link.view(slot, "sdl", m["sdl_shape"])
            return True
        return False


def cpu_main(ros_args, spec):
    """The CPU process: its own ROS node 'perception_cpu' with the same -p settings; publishes everything."""
    from builtin_interfaces.msg import Time
    rclpy.init(args=ros_args)
    node = PerceptionNode(role="cpu")
    link = ProcessLink.attach(spec)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()     # odometry for the own speed
    # profile_cpu:=N (debug): Python profile of the next N pictures of the CPU stage -> /dev/shm/perception_cpu.prof
    prof_n = int(node.declare_parameter("profile_cpu", 0).value)
    prof = None
    if prof_n > 0:
        import cProfile
        prof = cProfile.Profile()
    while rclpy.ok():
        kind, slot, m = link.rx.recv()
        if kind != "obj":
            continue                                       # a lane message whose picture was already given up
        link.started.value += 1
        ctx = dict(m, slot=slot, stamp=Time(sec=m["stamp"][0], nanosec=m["stamp"][1]), sda=None, sdl=None,
                   bgr=link.view(slot, "bgr", m["bgr_shape"]), depth=link.view(slot, "depth", m["depth_shape"]))
        ctx["lane_ready"] = _LaneFromPipe(link, ctx)
        ctx["check"] = (lambda s=slot, q=m["seq"]: link.still_mine(s, q))
        t0 = time.perf_counter()
        link.s2_start.value = t0
        if prof is not None:
            prof.enable()
        try:
            node.process_cpu(ctx)
        except Exception as e:                             # keep running, report the problem
            node.get_logger().error(f"frame failed: {e!r}")
        if prof is not None:
            prof.disable()
            prof_n -= 1
            if prof_n <= 0:
                prof.dump_stats("/dev/shm/perception_cpu.prof")
                node.get_logger().info("CPU stage profile written: /dev/shm/perception_cpu.prof")
                prof = None
        link.s2_ms.value = 0.8 * link.s2_ms.value + 0.2 * (time.perf_counter() - t0) * 1000.0
        link.s2_start.value = 0.0
        ctx["lane_ready"].wait(0.0)                        # the slot is only given back once its lane part is read
        link.free_tx.send(slot)


def make_cloud(frame, stamp, pts):
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    msg.height = 1
    msg.width = int(len(pts))
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate("xyz")]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = array.array("B", np.ascontiguousarray(pts, dtype=np.float32).tobytes())
    return msg


def make_path(frame, stamp, pts):
    msg = Path()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    for x, y, z in pts:
        p = PoseStamped()
        p.header = msg.header
        p.pose.position.x, p.pose.position.y, p.pose.position.z = float(x), float(y), float(z)
        p.pose.orientation.w = 1.0
        msg.poses.append(p)
    return msg


def make_image(arr, encoding, frame, stamp):
    arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.strides[0]
    msg.data = array.array("B", arr.tobytes())  # much faster than a plain list/bytes copy in rclpy
    return msg


class PerceptionNode(Node):
    def __init__(self, role="all"):
        """role "all": everything in this process (pipeline_process:=false). "gpu": pictures in, YOLO, lane network,
        handed to the CPU process (self.link, set by main). "cpu": the CPU stage only (cpu_main), no networks."""
        super().__init__("perception_cpu" if role == "cpu" else "perception_node")
        self.role, self.link, self.cpu_proc = role, None, None
        d = self.declare_parameter
        engine_dir = d("engine_dir", os.environ.get("ENGINE_DIR", "/app/models")).value
        rgb_topic = d("rgb_topic", "/zed/zed_node/rgb/color/rect/image").value
        depth_topic = d("depth_topic", "/zed/zed_node/depth/depth_registered").value
        info_topic = d("info_topic", "/zed/zed_node/rgb/color/rect/camera_info").value
        self.conf = d("conf", 0.25).value
        self.max_range = d("max_range", 15.0).value
        self.corridor = d("corridor_half_width", 0.9).value   # buggy half width 0.49 + margin
        self.pub_offroad = d("publish_offroad", False).value
        self.pub_debug = d("publish_debug_images", True).value
        # the debug pictures (overlay, lane / road masks) are made at most this often: the dashboard shows 10 a second
        self.debug_hz = d("debug_hz", 10.0).value
        self._t_vis = -1e9
        self.work_width = int(d("work_width", 640).value)      # px: larger pictures are processed at 1/2, 1/3 .. of their size
        # the lane network runs on every lane_every-th picture (2 = every second one): objects stay on every picture, the
        # road and lane in between are the previous lane picture's (the road changes little in 1/15 s)
        self.lane_every = max(1, int(d("lane_every", 2).value))
        self._lane_i, self._lane_cache = 0, None
        # ---- following the objects (tracker3d.py) ----
        self.use_tracker = d("track", True).value                # False = every box counts at once, as before
        # lane debug recorder: saves the picture, both masks and the depth of the frames where the lane looks wrong
        # (not found, confidence < 0.3, or BLOCKED) so they can be re-run offline. "" = off.
        self.dump_dir = d("lane_dump_dir", "").value
        self.dump_max = d("lane_dump_max", 80).value
        self.dump_gap = d("lane_dump_gap", 1.0).value            # s between two dumps
        self.dump_n, self.dump_t = 0, 0.0
        self.size_rule = d("size_rule", True).value              # impossible class or too big for its class -> "object" / "structure"
        self.sky_rule = d("sky_rule", True).value                # boxes completely above the horizon are not obstacles
        self.close_raw = d("track_close_m", 3.0).value           # m: closer than this the gate does not wait for a confirmation
        track_params = (d("track_confirm_hits", 3).value, d("track_confirm_hits_living", 2).value, d("track_max_coast", 0.5).value)
        # ---- depth guard (depth_guard.py): obstacles of any kind from the depth picture alone. SHADOW MODE: it only publishes
        # /safety/depth_obstacle and /safety/depth_quality and draws in the picture; nothing listens to it yet ----
        self.use_depth_guard = d("depth_guard", True).value
        self.depth_guard = DepthGuard(DepthGuardConfig(
            min_h=d("dg_min_h", 0.20).value, max_h=d("dg_max_h", 2.0).value, max_range=d("dg_max_range", 10.0).value,
            corridor=d("dg_corridor", 0.9).value, min_area=d("dg_min_area", 0.04).value))
        self.dg_ms = 0.0
        # ---- lane guidance (lane_utils.py). The camera numbers are the same as in autonomy.launch.py ----
        self.pub_lane = d("publish_lane", True).value
        self.cam_height = d("cam_height", 1.10).value            # m, lens above the ground
        self.cam_pitch = math.radians(d("cam_pitch_deg", 0.0).value)   # + = camera looks down
        self.ground_fallback = d("ground_fallback", True).value   # a box without usable depth: range from where it stands
        self.cam_x = d("cam_x", 1.85).value                      # m, camera ahead of the rear axle
        self.cam_y = d("cam_y", 0.0).value                       # m, camera left of the vehicle centre line
        self.ego_speed = None                                    # m/s forward, from odometry; None until the first message
        self.ego_t = 0.0
        self.odom_topic = d("odom_topic", "/zed/zed_node/odom").value
        self.tracker = ObjectTracker(TrackerConfig(
            confirm_hits=track_params[0], confirm_hits_living=track_params[1], max_coast=track_params[2],
            confirm_close_m=self.close_raw + self.cam_x))      # the tracker counts from the rear axle, close_raw from the camera
        self.wheelbase = d("wheelbase", 1.95).value
        self.max_steer = d("max_steer", math.atan(1.95 / 3.0)).value
        self.lookahead = d("lane_lookahead", 5.0).value          # m from the rear axle to the aim point
        self.lane_tracker = LaneTracker(LaneConfig(
            target_position=d("lane_target_position", 0.5).value,   # 0.5 = middle of the lane
            max_from_left=d("lane_keep_left", 1.75).value,          # m from the left road edge at most (0 = off):
                                                                    # two-way campus roads, the centre line is not always seen
            nominal_lane_width=d("lane_nominal_width", 3.0).value,
            line_anchor=d("lane_line_anchor", 1.2).value,           # one painted line: far road edge at most 1.2 lane widths away
            continue_past_blocked=True))                            # a mask-only BLOCKED claim must not cut the lane short
        # BLOCKED is only real when depth or a confirmed object sees something there (lane_utils.BlockedCheck)
        self.confirm_blocked = d("confirm_blocked", True).value
        self.blocked_check = BlockedCheck(tol_abs=d("blocked_tol_m", 2.0).value)
        # prediction and collision risk (risk_core.py): where the objects will be in the next seconds; speed limit for the gate
        self.use_risk = d("risk", True).value
        self.risk_front = d("risk_front", 2.4).value                # m, front bumper ahead of the rear axle
        self.risk_vmax = d("risk_vmax", 2.0).value                  # m/s, the speed the limit is worked out for (no limit above this)
        self.risk_cfg = RiskConfig(decel=d("risk_decel", 0.8).value)
        self.risk_smooth = RiskSmoother(self.risk_vmax)
        # raised ground (footpath, kerb, shadowed verge) is cut out of the drivable mask using the depth (road_filter.py)
        self.use_road_filter = d("road_filter", True).value
        self.road_filter = RoadFilter(RoadFilterConfig(raised_h=d("road_raised_h", 0.09).value))

        # lane network: "kct" = fine-tuned TwinLiteNet+ Small (default), "old" = the original TwinLiteNet. Only one is loaded.
        lane_model = d("lane_model", "kct").value
        self.lanenet = None if role == "cpu" else LaneNet(os.path.join(engine_dir, LANE_ENGINES.get(lane_model, LANE_ENGINES["kct"])))
        self.road_thresh = d("road_thresh", 0.50).value
        self.lane_thresh = d("lane_thresh", 0.50 if lane_model != "old" else 0.45).value
        yolo_path = os.path.join(engine_dir, "yolo26n_fp16.engine")
        self.yolo_direct = None
        if d("yolo_direct", True).value and role != "cpu":        # plain TensorRT (YoloTRT); false = the Ultralytics wrapper
            try:
                self.yolo_direct = YoloTRT(yolo_path)
            except Exception as e:                                 # noqa: BLE001 - the wrapper still works
                self.get_logger().warn(f"YOLO direct TensorRT not used ({e!r}): Ultralytics wrapper instead")
        self.yolo = None if (self.yolo_direct is not None or role == "cpu") else (YOLO or _ultralytics_yolo())(yolo_path, task="detect")
        self.sda = self.sdl = None
        self.kn = np.ones((5, 5), np.uint8)
        self.info = None

        q = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        if role != "gpu":
            self.create_subscription(Odometry, self.odom_topic, self.on_odom, q)
        if role != "cpu":
            self.create_subscription(CameraInfo, info_topic, self.on_info, q)
            self.sub_rgb = message_filters.Subscriber(self, Image, rgb_topic, qos_profile=q)
            self.sub_depth = message_filters.Subscriber(self, Image, depth_topic, qos_profile=q)
            # rgb and depth of ONE grab carry the same stamp. The slop was 0.05 s: at 30 Hz (33 ms apart) that paired a
            # picture with the depth of the next or previous one (measured: ~3% of the pairs). on_frame() checks it again.
            self.sync_slop_ms = float(d("sync_slop_ms", 2.0).value)
            self.sync = message_filters.ApproximateTimeSynchronizer([self.sub_rgb, self.sub_depth], 3, self.sync_slop_ms / 1000.0)
            self.sync.registerCallback(self.on_frame)

        if role == "gpu":                       # the CPU process publishes everything; no second publisher on these topics
            self.create_publisher = lambda *a, **k: None
        self.p_img = self.create_publisher(Image, "/perception/image", q)
        self.p_lane = self.create_publisher(Image, "/perception/lane_mask", q)
        self.p_road = self.create_publisher(Image, "/perception/drivable_area", q)
        self.p_obs = self.create_publisher(PointCloud2, "/perception/obstacles", 5)
        self.p_off = self.create_publisher(PointCloud2, "/perception/offroad_points", 5)
        self.p_mark = self.create_publisher(MarkerArray, "/perception/objects_3d", 5)
        self.p_near = self.create_publisher(Float32, "/perception/nearest_obstacle", 5)
        self.p_vru = self.create_publisher(Float32, "/perception/nearest_vru", 5)
        self.p_objects = self.create_publisher(String, "/perception/objects", 5)     # for behaviour_planner.py
        self.p_risk = self.create_publisher(String, "/perception/risk", 5)           # JSON: level, limit, one entry per object that matters
        self.p_risk_v = self.create_publisher(Float32, "/perception/risk_speed", 5)  # m/s, 99 = no limit; read by safety_gate.py
        self.p_dg = self.create_publisher(Float32, "/safety/depth_obstacle", 5)      # m from the camera, 99 = none seen
        self.p_dgq = self.create_publisher(Float32, "/safety/depth_quality", 5)      # 0 = blind .. 1 = full depth and ground
        self.p_lane_g = self.create_publisher(Float32MultiArray, "/lane/guidance", 5)
        self.p_lane_path = self.create_publisher(Path, "/lane/center_path", 5)
        self.p_lane_est = self.create_publisher(Float32MultiArray, "/lane/estimate", 5)

        self.n, self.t_fps = 0, time.monotonic()
        # two-stage pipeline (see process()): GPU stage in the ROS callback, CPU stage in a worker thread
        self.pipeline = d("pipeline", True).value
        self._tm, self._age, self._age_end, self._dropped, self._age_obj, self._curv_risk = {}, 0.0, 0.0, 0, 0.0, 0.0
        self._cv, self._pending, self._colours = threading.Condition(), None, {}
        self._s1_ms, self._s2_ms, self._s2_start = 70.0, 80.0, None          # running means of the two stages (ms)
        self.pipe_slack = d("pipeline_slack_ms", 40.0).value                 # ms a picture may wait for the CPU stage (0 = never wait)
        self._g_n, self._g_drop, self._g_t = 0, 0, time.monotonic()        # GPU process: pictures taken / skipped
        self._lat, self._lat_t = {}, time.monotonic()                       # picture ages for the p50 / p95 / p99 report
        self._in = {"t": time.monotonic(), "pairs": 0, "diff": 0, "diff_max": 0.0, "rejected": 0, "frame_id": 0, "info": 0, "stale": 0}
        # a picture older than this (ms, camera stamp to now) is not processed, on arrival and again when its CPU stage
        # starts (0 = off). The planner also ignores objects older than max_picture_age (0.6 s); this keeps them from being made.
        self.max_age = float(d("max_picture_age_ms", 300.0).value)
        self._stale = 0
        if self.pipeline and role == "all":
            threading.Thread(target=self._worker, name="perception_cpu", daemon=True).start()
        self.get_logger().info(f"perception_node ready. role={role} pipeline={self.pipeline} engines={engine_dir} rgb={rgb_topic} depth={depth_topic}")

    def _age_ms(self, stamp):
        """How old the picture with this stamp is now (ms; camera stamp and this node's clock are both the system
        clock), or None without a picture time (tests) or clock."""
        t = stamp_seconds(stamp)
        if t <= 0.0:
            return None
        try:
            return (self.get_clock().now().nanoseconds * 1e-9 - t) * 1000.0
        except Exception:                                                 # noqa: BLE001
            return None

    def _lat_add(self, key, ms):
        if ms is not None:
            self._lat.setdefault(key, []).append(ms)

    def _lat_report(self, now):
        """Every 10 s: picture age p50 / p95 / p99 / max (ms) at the start, when the objects leave, when all is done."""
        if now - self._lat_t < 10.0:
            return
        parts = []
        for k, v in self._lat.items():
            if v:
                p50, p95, p99 = np.percentile(v, [50, 95, 99])
                parts.append(f"{k} {p50:.0f}/{p95:.0f}/{p99:.0f}/{max(v):.0f}")
        if parts:
            self.get_logger().info(f"LATENCY ms p50/p95/p99/max over {len(next(iter(self._lat.values())))} pictures: " + " | ".join(parts))
        self._lat, self._lat_t = {}, now

    def _input_report(self, now):
        """Every 10 s (GPU side): camera pairs received, and the ones not processed because they do not belong together
        or are too old."""
        s = self._in
        if now - s["t"] < 10.0:
            return
        self.get_logger().info(f"INPUT 10 s: pairs {s['pairs']}, rgb/depth stamps differ {s['diff']} (max {s['diff_max']:.1f} ms) |"
                               f" rejected: stamps {s['rejected']}, frame_id {s['frame_id']}, camera_info size {s['info']}, too old {s['stale']}")
        self._in = {"t": now, "pairs": 0, "diff": 0, "diff_max": 0.0, "rejected": 0, "frame_id": 0, "info": 0, "stale": 0}

    def _colour(self, like, bgr):
        """A constant picture of one colour, the size of `like` (kept: made once)."""
        key = (like.shape, bgr)
        if key not in self._colours:
            img = np.empty_like(like)
            img[:] = bgr
            self._colours[key] = img
        return self._colours[key]

    def on_odom(self, msg):
        # own speed for "moving or standing". From the POSITION change (the twist of the camera odometry is not
        # reliable), averaged over about half a second
        p, now = msg.pose.pose.position, time.monotonic()
        self._odom_hist = [h for h in getattr(self, "_odom_hist", []) if now - h[0] <= 0.6] + [(now, p.x, p.y)]
        t0, x0, y0 = self._odom_hist[0]
        if now - t0 >= 0.25:
            self.ego_speed, self.ego_t = math.hypot(p.x - x0, p.y - y0) / (now - t0), now

    def own_speed(self):
        """Own speed (m/s) or None when the odometry is missing or older than 1 s (then moving/gvx are not given)."""
        if self.ego_speed is None or time.monotonic() - self.ego_t > 1.0:
            return None
        return self.ego_speed

    def on_info(self, msg):
        self.info = msg

    def maybe_dump(self, bgr, road, lane, depth, intr, est, g):
        """Save a frame where the lane looks wrong (see lane_dump_dir). Never lets a disk problem stop perception."""
        bad = (not est.valid) or est.confidence < 0.3 or est.blocked > 0
        now = time.monotonic()
        if not bad or self.dump_n >= self.dump_max or now - self.dump_t < self.dump_gap:
            return
        try:
            os.makedirs(self.dump_dir, exist_ok=True)
            name = os.path.join(self.dump_dir, f"lane_{self.dump_n:03d}")
            cv2.imwrite(name + ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            np.savez_compressed(
                name + ".npz", road=road, lane=lane, depth=depth[::2, ::2].astype(np.float16), intr=np.array(intr),
                cam=np.array([self.cam_height, math.degrees(self.cam_pitch), self.cam_x, self.cam_y]),
                est=np.array([float(est.valid), est.confidence, est.blocked, g["steering"], g["lateral_error"]]))
            self.dump_n += 1
            self.dump_t = now
        except Exception as e:                                   # noqa: BLE001
            self.dump_max = 0
            self.get_logger().error(f"lane dump stopped: {e!r}")

    def on_frame(self, rgb_msg, depth_msg):
        """Checks that the pair belongs together and is fresh before any work is done on it."""
        s = self._in
        s["pairs"] += 1
        self._input_report(time.monotonic())
        dt = abs(stamp_seconds(rgb_msg.header.stamp) - stamp_seconds(depth_msg.header.stamp)) * 1000.0
        if dt > 0.5:
            s["diff"] += 1
            s["diff_max"] = max(s["diff_max"], dt)
        if dt > self.sync_slop_ms:               # depth of another picture: the box and its distance would not belong together
            s["rejected"] += 1
            return
        if rgb_msg.header.frame_id != depth_msg.header.frame_id:
            s["frame_id"] += 1
            self.get_logger().error(f"rgb frame {rgb_msg.header.frame_id!r} != depth frame {depth_msg.header.frame_id!r}: "
                                    "pictures not used (wrong depth topic?)", throttle_duration_sec=5.0)
            return
        if self.info is None:
            return
        ih, iw = getattr(self.info, "height", 0), self.info.width
        if ih and iw and abs(depth_msg.width / iw - depth_msg.height / ih) > 0.01:   # intrinsics would be scaled wrongly
            s["info"] += 1
            self.get_logger().error(f"camera_info {iw}x{ih} does not fit the depth {depth_msg.width}x{depth_msg.height}: "
                                    "pictures not used", throttle_duration_sec=5.0)
            return
        age = self._age_ms(rgb_msg.header.stamp)
        if self.max_age > 0.0 and age is not None and age > self.max_age:
            s["stale"] += 1
            return
        try:
            self.process(rgb_msg, depth_msg)
        except Exception as e:  # keep running, report the problem
            self.get_logger().error(f"frame failed: {e!r}")

    def process(self, rgb_msg, depth_msg):
        """Stage 1 (GPU): decode, lane network, YOLO. Stage 2 (CPU, process_cpu): masks, depth, tracking, publishing.
        With pipeline:=true stage 2 of picture N runs in a worker thread while stage 1 of picture N+1 already uses the
        GPU (before: one after the other, the GPU waited for the CPU and the CPU for the GPU). A picture that finds
        the worker still busy replaces the one waiting, so the newest picture is always the next one."""
        if self.link is not None:
            self._process_link(rgb_msg, depth_msg)
            return
        if not self.pipeline:
            self.process_cpu(self.stage1(rgb_msg, depth_msg))
            return
        # Start on a picture only when the CPU stage will be free by the time the GPU stage is done with it. Otherwise
        # it would just wait in the queue and be older when its result leaves (throughput is the same, the delay not).
        with self._cv:
            busy = self._s2_start is not None
            remaining = (self._s2_ms - (time.monotonic() - self._s2_start) * 1000.0) if busy else 0.0
            if self._pending is not None or remaining > self._s1_ms + self.pipe_slack:
                self._dropped += 1                                         # this picture is not processed: the next one is newer
                return
        t0 = time.perf_counter()
        self.stage1(rgb_msg, depth_msg, handoff=self._handoff)
        self._s1_ms = 0.8 * self._s1_ms + 0.2 * (time.perf_counter() - t0) * 1000.0

    def _process_link(self, rgb_msg, depth_msg):
        """GPU process: the same rule as the thread pipeline (start only when the CPU process will be free in time),
        then the picture goes to the CPU process through a shared memory slot."""
        L = self.link
        if self.cpu_proc is not None and not self.cpu_proc.is_alive():
            self.get_logger().fatal("the CPU process of perception died: stopping (the safety gate stops the vehicle)")
            os._exit(1)
        now = time.monotonic()
        if now - self._g_t >= 2.0:
            self.get_logger().info(f"GPU process: {self._g_n / (now - self._g_t):.1f} pictures/s, skipped {self._g_drop}, "
                                   f"GPU stage {self._s1_ms:.0f} ms, CPU stage {L.s2_ms.value:.0f} ms")
            self._g_n, self._g_drop, self._g_t = 0, 0, now
        busy = L.s2_start.value > 0.0
        remaining = (L.s2_ms.value - (time.perf_counter() - L.s2_start.value) * 1000.0) if busy else 0.0
        slot = None
        if L.sent.value - L.started.value <= 0 and remaining <= self._s1_ms + self.pipe_slack:
            slot = L.take_slot()
        if slot is None:
            self._g_drop += 1
            return
        t0 = time.perf_counter()
        sent = []

        def handoff(c):
            L.send_obj(slot, c)
            sent.append(slot)

        try:
            self.stage1(rgb_msg, depth_msg, handoff=handoff, lane_done=lambda c: L.send_lane(slot, c))
        except Exception:
            if not sent:                        # nothing was sent for it: the slot is free again. A SENT slot is still in
                L.give_back(slot)               # use by the CPU process, which gives it back itself when it is done
            raise
        finally:
            if L.bad_free:
                self.get_logger().error(f"a picture slot was given back twice ({L.bad_free}x): ignored, no picture shared its memory")
                L.bad_free = 0
        self._s1_ms = 0.8 * self._s1_ms + 0.2 * (time.perf_counter() - t0) * 1000.0
        self._g_n += 1

    def _handoff(self, c):
        with self._cv:
            self._pending = c
            self._cv.notify()

    def _worker(self):
        while True:
            with self._cv:
                while self._pending is None:
                    self._cv.wait()
                c, self._pending = self._pending, None
            self._s2_start = time.monotonic()
            try:
                self.process_cpu(c)
            except Exception as e:                                         # keep running, report the problem
                self.get_logger().error(f"frame failed: {e!r}")
            self._s2_ms = 0.8 * self._s2_ms + 0.2 * (time.monotonic() - self._s2_start) * 1000.0
            self._s2_start = None

    def stage1(self, rgb_msg, depth_msg, handoff=None, lane_done=None):
        """GPU stage. YOLO runs FIRST and the picture is handed to the CPU stage right after it (handoff), so the
        objects and the obstacle distances for the safety gate do not wait for the lane network, which runs next.
        The CPU stage waits for ctx["lane_ready"] only when it gets to the lane part."""
        tm = StageTimer()
        stamp, frame = rgb_msg.header.stamp, rgb_msg.header.frame_id
        try:                                                               # how old the picture already is when we start on it
            age0 = (self.get_clock().now().nanoseconds * 1e-9 - stamp_seconds(stamp)) * 1000.0
        except Exception:
            age0 = 0.0
        img = image_to_numpy(rgb_msg)
        depth = image_to_numpy(depth_msg)
        # everything below works on at most work_width x ..: 1280x720 pictures (map mode: RTAB-Map needs them full size)
        # are taken down to 640x360, the size live mode already gets from the wrapper and everything is tuned for.
        # Depth: every f-th pixel (no averaging across object edges); the intrinsics below follow from the size.
        f = max(1, depth.shape[1] // self.work_width)
        if f > 1:
            depth = np.ascontiguousarray(depth[::f, ::f])
        dh, dw = depth.shape
        if img.shape[:2] != (dh, dw):             # smaller first, then the colour conversion: 4x fewer pixels to convert
            img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
        enc = rgb_msg.encoding
        if enc in ("bgra8", "rgba8"):             # one OpenCV call instead of a numpy channel copy
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR if enc == "bgra8" else cv2.COLOR_RGBA2BGR)
        else:
            bgr = np.ascontiguousarray(to_bgr(img, enc))
        s = dw / float(self.info.width)           # intrinsics scaled to the processed size
        k = self.info.k
        intr = (k[0] * s, k[4] * s, k[2] * s, k[5] * s)
        tm.mark("decode")
        # ---- YOLO first: what is in the way matters most ----
        if self.yolo_direct is not None:
            xyxy, cls, cnf = self.yolo_direct(bgr, self.conf)
        else:
            res = self.yolo.predict(bgr, conf=self.conf, verbose=False)[0]
            xyxy = res.boxes.xyxy.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            cnf = res.boxes.conf.cpu().numpy()
        tm.mark("yolo")
        ctx = {"stamp": stamp, "frame": frame, "bgr": bgr, "depth": depth, "intr": intr, "dh": dh, "dw": dw,
               "xyxy": xyxy, "cls": cls, "cnf": cnf, "tm1": tm.ms, "age0": age0, "t1_end": time.perf_counter(),
               "lane_ready": threading.Event(), "sda": None, "sdl": None}
        if handoff is not None:
            handoff(ctx)
        # ---- TwinLiteNet: drivable area + lane lines (smoothed over the pictures; only this thread touches sda/sdl) ----
        # every lane_every-th picture only; the smoothing keeps the same time constant as on every picture
        run_lane = self.lane_every <= 1 or self.sda is None or self._lane_i <= 0
        self._lane_i = self.lane_every - 1 if run_lane else self._lane_i - 1      # pictures to skip before the next run
        ctx["lane_new"] = run_lane
        t0 = time.perf_counter()
        try:
            if run_lane:
                a = 1.0 - 0.65 ** self.lane_every
                da, ll = self.lanenet(bgr)
                self.sda = da if self.sda is None else a * da + (1.0 - a) * self.sda
                self.sdl = ll if self.sdl is None else a * ll + (1.0 - a) * self.sdl
                ctx["sda"], ctx["sdl"] = self.sda.cpu().numpy(), self.sdl.cpu().numpy()
        finally:
            ctx["lane_ms"] = (time.perf_counter() - t0) * 1000.0
            ctx["lane_ready"].set()                                        # also on failure: the CPU stage must not hang
            if lane_done is not None:
                lane_done(ctx)
        return ctx

    def process_cpu(self, ctx):
        c = ctx
        age = self._age_ms(c["stamp"])
        if self.max_age > 0.0 and age is not None and age > self.max_age:
            self._stale += 1                     # waited too long: its objects would describe the past. Nothing is sent;
            self.get_logger().warn(f"picture {age:.0f} ms old when its CPU stage starts: dropped", throttle_duration_sec=5.0)
            return                               # with no fresh messages the safety gate stops on its own timeout
        tm = StageTimer()
        tm.ms["queue wait"] = (tm.t - c["t1_end"]) * 1000.0
        stamp, frame, bgr, depth, intr, dh, dw = c["stamp"], c["frame"], c["bgr"], c["depth"], c["intr"], c["dh"], c["dw"]
        xyxy, cls, cnf = c["xyxy"], c["cls"], c["cnf"]
        markers = MarkerArray()
        clear = Marker(); clear.action = Marker.DELETEALL; markers.markers.append(clear)
        # the debug picture is only made when something listens to it (the dashboard, RViz). Boxes are drawn on it at
        # the end, on top of the road / lane colours, so here they are only collected
        t_mono = time.monotonic()
        want_debug = self.pub_debug and (self.debug_hz <= 0 or t_mono - self._t_vis >= 1.0 / self.debug_hz - 0.005)
        if want_debug:
            self._t_vis = t_mono
        want_vis = want_debug and self.p_img.get_subscription_count() > 0
        want_marks = self.p_mark.get_subscription_count() > 0
        draws = []

        # ================= PART A: objects and obstacle distances (the safety path) =================
        # ---- 1. every box: real 3D points from depth. A box that lies completely above the horizon (street lamp,
        #         lens-flare ghost) cannot be on the road: it is not used (and shown in red in the picture) ----
        horizon = horizon_row(intr[3], intr[1], self.cam_pitch)
        dets, boxes = [], []
        for i, (box, ci, cf) in enumerate(zip(xyxy, cls, cnf)):
            name = COCO[ci] if 0 <= ci < len(COCO) else f"cls_{ci}"
            if self.sky_rule and above_horizon(float(box[3]), horizon):
                boxes.append((box, f"{name} | sky: ignored", None))
                continue
            pts, dist = object_points(depth, box, intr, zmax=self.max_range)
            if pts is None and self.ground_fallback:
                pts, dist = ground_range_points(box, intr, self.cam_height, horizon, self.max_range)
            if pts is None:
                boxes.append((box, f"{name} | >{self.max_range:.0f}m", None))
                continue
            x_fwd, y_left, y_right = object_extent(pts, self.cam_x, self.cam_y)
            if self.size_rule:                       # real size of the box at its distance: a building is not a "train"
                name = sanity_class(name, (box[2] - box[0]) * dist / intr[0], (box[3] - box[1]) * dist / intr[1])
            dets.append({"cls": name, "x": round(x_fwd, 2), "y_left": round(y_left, 2), "y_right": round(y_right, 2),
                         "conf": round(float(cf), 2), "pts": pts, "dist": dist, "i": i})
            boxes.append((box, None, len(dets) - 1))
        tm.mark("boxes3d")
        # ---- 2. follow the objects from picture to picture (tracker3d.py): steady class and distance, ghosts that
        #         appear for a picture or two are not confirmed, speed in the vehicle frame ----
        t_now = stamp_seconds(stamp) or time.monotonic()
        if self.use_tracker:
            ids = self.tracker.update([{k: d[k] for k in ("cls", "x", "y_left", "y_right", "conf")} for d in dets], t_now)
            confirmed = self.tracker.confirmed(t_now, self.own_speed())
        else:
            ids = [None] * len(dets)
            confirmed = [{k: d[k] for k in ("cls", "x", "y_left", "y_right", "conf")} for d in dets]
        by_id = {t["id"]: t for t in confirmed if "id" in t}
        tm.mark("tracker")
        # ---- 3. labels for RViz and the picture, 3D points ----
        all_pts, vru_pts, tracked = [], [], 0
        for box, label, k in boxes:
            colour = (255, 220, 0)
            if k is None:
                colour = (60, 60, 220) if "sky" in label else (255, 220, 0)
            else:
                d, tid = dets[k], ids[k]
                trk = by_id.get(tid)
                all_pts.append(d["pts"])
                if (trk["cls"] if trk else d["cls"]) in VRU:
                    vru_pts.append(d["pts"])
                if trk is not None:
                    tracked += 1
                    label = f"{trk['cls']}#{tid} | {d['dist']:.1f}m"
                    if trk["cls"] == "structure":
                        colour = (0, 140, 255)                                 # orange: big thing (building, wall), no speed
                    if trk["vx"] is not None:
                        label += f" v{trk['vx']:+.1f}"
                        if "moving" in trk:
                            label += " MOVING" if trk["moving"] else " still"
                else:
                    if self.use_tracker:
                        label = f"{d['cls']}? | {d['dist']:.1f}m"      # tentative: not used by the driving rules yet
                        colour = (160, 160, 160)
                    else:
                        label = f"{d['cls']} | {d['dist']:.1f}m"       # tracking off: every box counts, as before
                if not want_marks:                     # RViz labels: only made when something listens (none in the dashboard set-up)
                    if want_vis:
                        draws.append((box, colour, label))
                    continue
                m = Marker()
                m.header.frame_id, m.header.stamp = frame, stamp
                m.ns, m.id, m.type, m.action = "object_labels", d["i"], Marker.TEXT_VIEW_FACING, Marker.ADD
                c3 = d["pts"].mean(axis=0)
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(c3[0]), float(c3[1] - 1.0), float(c3[2])
                m.pose.orientation.w = 1.0
                m.scale.z = 0.35
                m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                m.text = label
                m.lifetime.nanosec = 500_000_000
                markers.markers.append(m)
            if want_vis:
                draws.append((box, colour, label))
        obs = np.concatenate(all_pts) if all_pts else np.zeros((0, 3), np.float32)
        vru = np.concatenate(vru_pts) if vru_pts else np.zeros((0, 3), np.float32)
        # distance for the safety gate: confirmed (steady) objects in the driving corridor. Something very close is
        # also taken straight from this picture, as before: the gate never waits for a confirmation when it is near
        if self.use_tracker:
            near_raw = nearest_in_corridor(obs, self.corridor, self.max_range)
            vru_raw = nearest_in_corridor(vru, self.corridor, self.max_range)
            near = min(corridor_distance(confirmed, self.cam_x, self.cam_y, self.corridor, self.max_range),
                       near_raw if near_raw < self.close_raw else 99.0)
            near_vru = min(corridor_distance([t for t in confirmed if t["cls"] in VRU], self.cam_x, self.cam_y,
                                             self.corridor, self.max_range),
                           vru_raw if vru_raw < self.close_raw else 99.0)
        else:
            near = nearest_in_corridor(obs, self.corridor, self.max_range)
            near_vru = nearest_in_corridor(vru, self.corridor, self.max_range)
        if "check" in c and not c["check"]():     # two processes: the picture's memory was given out again meanwhile
            raise RuntimeError("picture slot overwritten while in use: this picture's results are dropped")
        # the safety-relevant messages go out FIRST
        self.p_vru.publish(Float32(data=float(near_vru)))
        self.p_near.publish(Float32(data=float(near)))
        # the steady objects, vehicle frame (x forward from the rear axle, y left), sent with every picture, also when
        # the list is empty, so the receiver knows the camera is alive. id / vx / vy (relative speed, m/s) / seen are new;
        # behaviour_planner.py reads cls, x, y_left, y_right and ignores the rest.
        # "stamp" = when the picture was taken (the camera's clock, seconds), so the receiver can tell how old it is
        # and allow for the distance driven since
        listed = [{k: t[k] for k in t if k in ("cls", "x", "y_left", "y_right", "conf", "id", "vx", "vy", "seen", "gvx", "moving")}
                  for t in confirmed]
        body = {"objects": listed}
        if stamp_seconds(stamp) > 0.0:                                  # no picture time known = none sent
            body["stamp"] = stamp_seconds(stamp)
        self.p_objects.publish(String(data=json.dumps(body)))
        # ---- prediction: will we meet one of them in the next seconds? Speed limit for the gate. The road curvature
        #      is the one of the previous picture (the lane of this one is not ready yet; the road bends slowly) ----
        risk = None
        if self.use_risk and self.use_tracker:
            try:
                ego = self.own_speed()
                risk = assess_risk(ego if ego is not None else 0.0,
                                   from_tracker(confirmed, self.cam_x, self.risk_front, self._curv_risk), self.risk_vmax, self.risk_cfg)
                limit = self.risk_smooth.update(risk.limit, time.monotonic())
                self.p_risk_v.publish(Float32(data=float(limit)))
                self.p_risk.publish(String(data=json.dumps({"limit": limit, "level": risk.level, "ego": ego, "items": risk.items})))
            except Exception as e:                                        # never let the risk check stop perception
                self.get_logger().warn(f"risk check failed: {e}")
                self.use_risk = False
        a_obj = self._age_ms(stamp)                                       # how old the picture is when the objects leave
        if a_obj is not None:
            self._age_obj += a_obj
        self._lat_add("objects", a_obj)
        tm.mark("objects out")
        if self.p_obs.get_subscription_count() > 0:      # obstacle cloud / RViz labels: only when something listens
            self.p_obs.publish(make_cloud(frame, stamp, obs))
        if want_marks:
            self.p_mark.publish(markers)
        tm.mark("cloud+markers")

        # ================= PART B: lane and road (waits for the lane network) =================
        c["lane_ready"].wait(timeout=1.0)
        tm.mark("wait lanenet")
        # a picture without its own lane network result: the previous lane picture's road, lane and estimate are used
        # (published once already; here only for the depth guard and the debug picture)
        reuse = not c.get("lane_new", True) and self._lane_cache is not None
        if reuse:
            road, lane, removed, est, gm, g = self._lane_cache
        elif c["sda"] is None:                                              # lane network failed or too late: no lane this picture
            self.get_logger().warn("lane network result missing for this picture", throttle_duration_sec=5.0)
            road = np.zeros((dh, dw), bool)
            lane = np.zeros((dh, dw), bool)
        else:
            road = cv2.resize(c["sda"], (dw, dh)) > self.road_thresh
            lane = cv2.resize(c["sdl"], (dw, dh)) > self.lane_thresh
            lane = cv2.morphologyEx(lane.astype(np.uint8), cv2.MORPH_OPEN, self.kn) > 0
        tm.mark("masks")
        # ---- raised ground (footpath, kerb, shadowed verge) is not road: cut it out of the mask with the depth ----
        if not reuse:
            road_net, removed = road, None
        if self.use_road_filter and c["sda"] is not None and not reuse:
            try:
                road, removed = self.road_filter.apply(road_net, depth, intr, self.cam_height, self.cam_pitch)
            except Exception as e:                                       # never let the filter stop perception
                self.get_logger().warn(f"road filter failed: {e}")
                self.use_road_filter = False
        tm.mark("roadfilter")
        # ---- lane guidance: masks -> lane centre line -> steering angle (published below, after the depth check) ----
        if not reuse:
            est = gm = g = None
        if self.pub_lane and c["sda"] is not None and not reuse:
            gm = GroundModel(*intr, cam_height=self.cam_height, pitch=self.cam_pitch)
            est = self.lane_tracker.update(road, lane, gm, start_right=self.cam_y)
            g = guidance(est, self.wheelbase, self.cam_x, self.cam_y, self.lookahead, self.max_steer)
            self._curv_risk = float(g["curvature"]) if (est.valid and est.confidence >= 0.25) else 0.0
        tm.mark("lanetrack")
        # ---- picture: road / lane colours, then the boxes on top ----
        vis = bgr.copy() if want_vis else None
        if vis is not None:
            ov = vis.copy()
            cv2.copyTo(self._colour(bgr, (0, 200, 0)), road.view(np.uint8), ov)
            cv2.copyTo(self._colour(bgr, (0, 0, 255)), lane.view(np.uint8), ov)
            if removed is not None:
                cv2.copyTo(self._colour(bgr, (255, 255, 255)), removed.view(np.uint8), ov)   # white = raised ground cut out (footpath)
            vis = cv2.addWeighted(vis, 0.68, ov, 0.32, 0, dst=vis)
            for box, colour, label in draws:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        tm.mark("overlay+draw")

        # ---- optional: non-drivable pixels as obstacle points (keeps the buggy on the road) ----
        if self.pub_offroad:
            off = backproject(depth, *intr, mask=~road, stride=8, zmin=1.0, zmax=12.0)
            self.p_off.publish(make_cloud(frame, stamp, off))

        # ---- depth guard (shadow mode): obstacle of any kind in the driving strip, from the depth alone ----
        dg_dist, dg_quality = 99.0, 0.0                                 # quality 0 = depth blind / guard off
        if self.use_depth_guard:
            try:
                t0 = time.perf_counter()
                curv = float(g["curvature"]) if (g is not None and est is not None and est.valid) else 0.0
                dg = self.depth_guard.update(depth, intr, self.cam_height, self.cam_pitch, curv, road, now=time.monotonic())
                self.dg_ms = 0.9 * self.dg_ms + 0.1 * (time.perf_counter() - t0) * 1000.0
                dg_dist, dg_quality = float(dg.dist), float(dg.quality)
                self.p_dg.publish(Float32(data=float(dg.dist)))
                self.p_dgq.publish(Float32(data=float(dg.quality)))
                if vis is not None:
                    for (pu, pv) in dg.uv[:300]:
                        cv2.circle(vis, (int(pu), int(pv)), 2, (255, 0, 255), -1)          # magenta dots = depth obstacle
                    if dg.dist < 99.0:
                        known = abs(near - dg.dist) < 1.5                                   # YOLO sees something at that distance
                        txt = f"DEPTH {dg.dist:.1f}m " + ("(known)" if known else "UNKNOWN")
                        cv2.putText(vis, txt, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                    if dg.quality < 0.5:
                        cv2.putText(vis, f"DEPTH BLIND {dg.quality:.2f}", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            except Exception as e:                                                           # never let the guard stop perception
                self.get_logger().warn(f"depth guard failed: {e}")
                self.use_depth_guard = False

        tm.mark("depthguard")
        if vis is not None and risk is not None and risk.level != "clear":
            col = {"caution": (0, 220, 255), "slow": (0, 140, 255), "stop": (0, 0, 255)}[risk.level]
            txt = "RISK %s%s" % (risk.level.upper(), "" if risk.limit >= 99.0 else " max %.1f m/s" % risk.limit)
            if risk.items:
                it = max(risk.items, key=lambda i: {"caution": 0, "slow": 1, "stop": 2}[i["level"]])
                txt += "  %s #%s%s" % (it["cls"], it["id"], "" if it["ttc"] is None else " meets us in %.1f s" % it["ttc"])
            cv2.putText(vis, txt, (10, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

        # ---- lane result: BLOCKED only where something real is seen, then publish and draw ----
        if est is not None and reuse:
            if vis is not None:
                draw_lane(vis, est, gm, g)
        elif est is not None:
            if self.confirm_blocked and est.blocked_raw > 0:
                seen = [dg_dist, near]
                est.blocked, est.blocked_state = self.blocked_check.update(est.blocked_raw, seen, dg_quality)
            elif self.confirm_blocked:
                est.blocked, est.blocked_state = self.blocked_check.update(0.0, [], dg_quality)
            else:
                est.blocked, est.blocked_state = est.blocked_raw, ("confirmed" if est.blocked_raw > 0 else "")
            if est.valid and est.blocked > 0:
                est.z_max = min(est.z_max, est.blocked)                    # the line ends at the real obstacle
            g = guidance(est, self.wheelbase, self.cam_x, self.cam_y, self.lookahead, self.max_steer)
            if self.dump_dir:
                self.maybe_dump(bgr, road, lane, depth, intr, est, g)
            self.p_lane_g.publish(Float32MultiArray(data=[
                float(est.confidence if est.valid else 0.0), float(g["steering"]), float(g["lateral_error"]),
                float(g["heading_error"]), float(g["curvature"]), float(est.width), float(g["lookahead"]),
                float(g["blocked"])]))
            self.p_lane_path.publish(make_path(frame, stamp, centerline_points(est, gm)))
            self.p_lane_est.publish(Float32MultiArray(data=[         # the lane shape, for behaviour_planner.py live:=true
                1.0 if est.valid else 0.0, float(est.confidence), *(float(c) for c in est.coef), float(est.z_min), float(est.z_max),
                float(self.lane_tracker.road_width or -1.0)]))
            if vis is not None:
                draw_lane(vis, est, gm, g)
        if not reuse:
            self._lane_cache = (road, lane, removed, est, gm, g)

        tm.mark("lane result")
        if want_debug:
            if vis is not None:
                self.p_img.publish(make_image(vis, "bgr8", frame, stamp))
            if self.p_lane.get_subscription_count() > 0:
                self.p_lane.publish(make_image(lane.astype(np.uint8) * 255, "mono8", frame, stamp))
            if self.p_road.get_subscription_count() > 0:
                self.p_road.publish(make_image(road.astype(np.uint8) * 255, "mono8", frame, stamp))

        tm.mark("debug images")
        # ---- timing: where the time of one picture goes, and how old the result is when it leaves ----
        for k_, v_ in list(ctx["tm1"].items()) + [("lanenet", ctx.get("lane_ms", 0.0))] + list(tm.ms.items()):
            self._tm[k_] = self._tm.get(k_, 0.0) + v_
        self._age += ctx["age0"]
        a_end = self._age_ms(stamp)
        if a_end is not None:
            self._age_end += a_end
        self._lat_add("start", ctx["age0"] if stamp_seconds(stamp) > 0.0 else None)
        self._lat_add("done", a_end)
        self._lat_report(time.monotonic())
        self.n += 1
        now = time.monotonic()
        if now - self.t_fps >= 2.0:
            self.get_logger().info(f"perception FPS: {self.n / (now - self.t_fps):.1f}" + (f", depth guard {self.dg_ms:.1f} ms" if self.use_depth_guard else "")
                                   + (f", skipped {self._dropped}" if self.pipeline else "")
                                   + (f", too old when the CPU stage started {self._stale}" if self._stale else ""))
            self._stale = 0
            parts = " | ".join(f"{k} {v / self.n:.0f}" for k, v in self._tm.items())
            self.get_logger().info(f"STAGES ms per picture: {parts} | work {sum(v for k, v in self._tm.items() if k != 'queue wait') / self.n:.0f}"
                                   f" | picture age at start {self._age / self.n:.0f}, when the objects leave {self._age_obj / self.n:.0f},"
                                   f" when everything is done {self._age_end / self.n:.0f}")
            self._tm, self._age, self._age_end, self._dropped, self._age_obj = {}, 0.0, 0.0, 0, 0.0
            self.n, self.t_fps = 0, now


def _param_false(name, argv):
    return any(a.replace(" ", "").lower() in (f"{name}:=false", f"{name}:=0") for a in argv)


def main():
    import sys
    # two processes unless pipeline_process:=false (or pipeline:=false). The CPU process is started BEFORE anything
    # touches CUDA, with "spawn" (a forked CUDA process is not safe), and gets the same --ros-args.
    argv = sys.argv
    two = not (_param_false("pipeline_process", argv) or _param_false("pipeline", argv))
    link = proc = None
    if two:
        import multiprocessing as mp
        mpctx = mp.get_context("spawn")
        link = ProcessLink.create(mpctx)
        proc = mpctx.Process(target=cpu_main, args=(argv, link.spec()), name="perception_cpu", daemon=True)
        proc.start()
    rclpy.init()
    node = PerceptionNode(role="gpu" if two else "all")
    node.link, node.cpu_proc = link, proc
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if link is not None:
            link.unlink()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
