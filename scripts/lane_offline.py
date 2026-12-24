#!/usr/bin/env python3
"""lane_offline.py - try the lane guidance on any picture or video, on any computer.

No ZED, no Jetson, no GPU, no ROS: TwinLiteNet runs on the CPU with ONNX Runtime, then the SAME
lane_utils.py code that perception_node.py uses turns the masks into a centre line and a steering angle.
Use it with a phone / dashcam video of the campus road to see what the vehicle would do there.

  pip install onnxruntime opencv-python numpy
  python3 scripts/lane_offline.py road.mp4                      # writes lane_out/road_lane.mp4 + .csv
  python3 scripts/lane_offline.py photos/*.jpg --out results
  python3 scripts/lane_offline.py road.mp4 --hfov 68 --height 1.2 --keep-left 0     # 0 = middle of the road
  python3 scripts/lane_offline.py road.mp4 --share            # also writes a small copy of the video to send to someone

The numbers in metres are only right if the camera numbers are right:
  --hfov    horizontal field of view in degrees (ZED 2i 2.1 mm at HD720: about 101, phone main camera: 65-70)
  --height  lens height above the road (m)
  camera tilt: found automatically from the road edges (they meet at the horizon) and followed through the
  video, because a hand-held phone never stays level. For a camera fixed to the vehicle set it by hand:
  --pitch (degrees, + = looking down) or --horizon (image row, pixels from the top, where the road edges meet).
Check: on a road you know, "road width" in the output should read the real kerb-to-kerb width. If it reads
too small, the camera was higher than --height (width scales with the height).
"""
import argparse
import collections
import csv
import glob
import math
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lane_utils import GroundModel, LaneConfig, LaneTracker, draw_lane, estimate_horizon, guidance, lane_net_input, lane_net_pad  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files, folders or video files")
    ap.add_argument("--out", default="lane_out")
    ap.add_argument("--model", default=os.path.join(BASE, "models", "onnx", "twinlitenetplus_small_kct_640x384.onnx"),
                    help="default: the fine-tuned TwinLiteNet+; the old one is models/onnx/twinlitenet.onnx")
    ap.add_argument("--hfov", type=float, default=101.0)
    ap.add_argument("--height", type=float, default=1.10)
    ap.add_argument("--pitch", type=float, default=None, help="camera tilt in degrees, + = down (default: automatic)")
    ap.add_argument("--horizon", type=float, default=None, help="row of the horizon in the image (px); overrides --pitch")
    ap.add_argument("--share", action="store_true", help="videos: also write <name>_small.mp4 (640 px wide, no overlay)")
    ap.add_argument("--cam-x", type=float, default=1.85, help="camera ahead of the rear axle (m)")
    ap.add_argument("--wheelbase", type=float, default=1.95)
    ap.add_argument("--lookahead", type=float, default=5.0)
    ap.add_argument("--target", type=float, default=0.5, help="0 = left boundary, 0.5 = lane centre, 1 = right boundary")
    ap.add_argument("--keep-left", type=float, default=1.75,
                    help="m from the left road edge at most, same default as on the vehicle (0 = off: middle of the road)")
    ap.add_argument("--every", type=int, default=1, help="videos: use every N-th frame")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    so = ort.SessionOptions()
    so.log_severity_level = 3
    net = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    in_name = net.get_inputs()[0].name
    ih, iw = net.get_inputs()[0].shape[2:4]
    kn = np.ones((5, 5), np.uint8)
    cfg = LaneConfig(target_position=a.target, max_from_left=a.keep_left)
    os.makedirs(a.out, exist_ok=True)

    pad = lane_net_pad(ih)
    old_model = ih == 360
    lane_thresh = 0.45 if old_model else 0.50

    def masks(bgr, state):
        """Same maths as LaneNet.__call__ + process() in perception_node.py."""
        rgb = lane_net_input(bgr, iw, ih)
        o0, o1 = net.run(None, {in_name: rgb.transpose(2, 0, 1)[None]})
        if pad:
            o0, o1 = o0[:, :, pad:ih - pad], o1[:, :, pad:ih - pad]
        e0, e1 = np.exp(o0[0]), np.exp(o1[0])
        da, ll = e0[1] / (e0[0] + e0[1] + 1e-6), e1[1] / (e1[0] + e1[1] + 1e-6)
        if state.get("da") is not None:                       # video: same smoothing as the node
            da, ll = 0.35 * da + 0.65 * state["da"], 0.35 * ll + 0.65 * state["ll"]
        state["da"], state["ll"] = da, ll
        h, w = bgr.shape[:2]
        road = cv2.resize(da, (w, h)) > 0.50
        lane = cv2.resize(ll, (w, h)) > lane_thresh
        lane = cv2.morphologyEx(lane.astype(np.uint8), cv2.MORPH_OPEN, kn) > 0
        return road, lane

    def focal(w):
        return (w / 2.0) / math.tan(math.radians(a.hfov) / 2.0)

    def tilt(h, w, rows, state=None):
        """Camera pitch (rad) from --horizon / --pitch, else from the horizon rows found in the frames."""
        if a.horizon is not None:
            return math.atan((h / 2.0 - a.horizon) / focal(w)), f"horizon set to row {a.horizon:.0f}"
        if a.pitch is not None:
            return math.radians(a.pitch), "tilt set by hand"
        rows = [r for r in rows if r is not None]
        if state is not None and state.get("hz"):                 # video: follow the horizon frame by frame
            return math.atan((h / 2.0 - float(np.median(state["hz"]))) / focal(w)), "horizon followed"
        if len(rows) == 0:
            return 0.0, "horizon NOT found (road edges not straight), assuming a level camera - set --horizon by hand"
        row = float(np.median(rows))
        spread = float(np.percentile(rows, 75) - np.percentile(rows, 25)) if len(rows) >= 4 else 0.0
        note = f"horizon found at row {row:.0f} of {h} from {len(rows)} frame(s)"
        if spread > 0.05 * h:
            note += f" (NOT steady: frames disagree by {spread:.0f} rows - check it, or set --horizon by hand)"
        return math.atan((h / 2.0 - row) / focal(w)), note

    def one(bgr, tracker, state, pitch=None):
        h, w = bgr.shape[:2]
        f = focal(w)
        road, lane = masks(bgr, state)
        if pitch is None:                                         # single picture: find the tilt in this picture
            pitch, note = tilt(h, w, [estimate_horizon(road)])
            state["note"] = note
        elif "hz" in state:                                       # video with automatic tilt
            row = estimate_horizon(road)
            if row is not None:
                state["hz"].append(row)
            pitch, _ = tilt(h, w, state["first"], state)
        state["row"] = h / 2.0 - f * math.tan(pitch)
        gm = GroundModel(f, f, w / 2.0, h / 2.0, a.height, pitch)
        est = tracker.update(road, lane, gm)
        g = guidance(est, a.wheelbase, a.cam_x, 0.0, a.lookahead)
        ov = bgr.copy()
        ov[road] = (0, 200, 0)
        ov[lane] = (0, 0, 255)
        vis = draw_lane(cv2.addWeighted(bgr, 0.68, ov, 0.32, 0), est, gm, g)
        return vis, est, g

    def row(name, est, g):
        return [name, int(est.valid), f"{est.confidence if est.valid else 0.0:.2f}", f"{math.degrees(g['steering']):.2f}",
                f"{g['lateral_error']:.2f}", f"{math.degrees(g['heading_error']):.2f}", f"{g['curvature']:.4f}",
                f"{est.width:.2f}", f"{est.lined:.2f}", f"{est.blocked:.1f}"]

    head = ["frame", "lane_found", "confidence", "steering_deg(+left)", "lateral_error_m(+lane is left)",
            "heading_error_deg", "curvature_1/m", "lane_width_m", "share_of_rows_with_painted_line",
            "lane_blocked_at_m(0=free)"]
    files = []
    for p in a.inputs:
        files += sorted(glob.glob(os.path.join(p, "*"))) if os.path.isdir(p) else [p]

    stills = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        if path.lower().endswith(VIDEO_EXT):
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            # first pass: about 40 frames spread over the video -> where is the horizon (= how is the camera tilted)
            hz, fh, fw = [], 0, 0
            if a.horizon is None and a.pitch is None:
                step = max(1, (min(total, a.max_frames * a.every) if a.max_frames else total) // 40) if total else 15
                j = 0
                while len(hz) < 60:
                    ok = cap.grab()
                    if not ok:
                        break
                    if j % step == 0:
                        ok, bgr = cap.retrieve()
                        if ok:
                            hz.append(estimate_horizon(masks(bgr, {})[0]))
                    j += 1
                cap.release()
                cap = cv2.VideoCapture(path)
            fh, fw = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            pitch, note = tilt(fh, fw, hz)
            if a.horizon is None and a.pitch is None and any(r is not None for r in hz):
                ok = [r for r in hz if r is not None]
                note = (f"horizon between row {min(ok):.0f} and {max(ok):.0f} of {fh} (typical {np.median(ok):.0f}), "
                        f"followed frame by frame")
            print(f"{path}: {fw}x{fh}, {note} -> camera tilted about {math.degrees(pitch):+.1f} deg (+ = down)")
            tracker, state, wr, small, rows, i, n = LaneTracker(cfg), {}, None, None, [], 0, 0
            if a.horizon is None and a.pitch is None:             # follow the horizon: median of the last 15 found
                state["hz"], state["first"] = collections.deque(maxlen=15), hz
            road_w = []
            while True:
                ok, bgr = cap.read()
                if not ok or (a.max_frames and n >= a.max_frames):
                    break
                i += 1
                if (i - 1) % a.every:
                    continue
                if a.share:
                    sm = cv2.resize(bgr, (640, int(round(640 * bgr.shape[0] / bgr.shape[1] / 2)) * 2))
                    if small is None:
                        small = cv2.VideoWriter(os.path.join(a.out, name + "_small.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                fps / a.every, (sm.shape[1], sm.shape[0]))
                    small.write(sm)
                vis, est, g = one(bgr, tracker, state, pitch)
                if wr is None:
                    wr = cv2.VideoWriter(os.path.join(a.out, name + "_lane.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / a.every, (vis.shape[1], vis.shape[0]))
                wr.write(vis)
                rows.append(row(i, est, g))
                if tracker.road_width:
                    road_w.append(tracker.road_width)
                n += 1
            if wr is not None:
                wr.release()
            if small is not None:
                small.release()
                print(f"  small copy to share: {a.out}/{name}_small.mp4")
            with open(os.path.join(a.out, name + "_lane.csv"), "w", newline="") as f:
                csv.writer(f).writerows([head] + rows)
            found = sum(r[1] for r in rows)
            print(f"{path}: {n} frames, lane found in {found} ({100.0 * found / max(n, 1):.0f}%) -> {a.out}/{name}_lane.mp4 + .csv")
            good = [r for r in rows if r[1]]
            if good:
                st = np.array([float(r[3]) for r in good])
                near = [float(r[9]) for r in rows if 0 < float(r[9]) <= 8.0]
                print(f"  road width {np.median(road_w) if road_w else 0.0:.1f} m (kerb to kerb) | confidence above 0.5 in "
                      f"{100.0 * np.mean([float(r[2]) >= 0.5 for r in rows]):.0f}% of frames | painted line used in "
                      f"{100.0 * np.mean([float(r[8]) > 0.2 for r in good]):.0f}% of frames")
                print(f"  steering {st.min():+.1f} to {st.max():+.1f} deg, biggest change between two frames "
                      f"{np.abs(np.diff(st)).max() if len(st) > 1 else 0.0:.1f} deg | lane blocked within 8 m in "
                      f"{len(near)} frames ({100.0 * len(near) / max(n, 1):.0f}%)")
        else:
            bgr = cv2.imread(path)
            if bgr is None:
                print(f"skip (not an image): {path}")
                continue
            st = {}
            vis, est, g = one(bgr, LaneTracker(cfg), st)      # single pictures: no memory between them
            cv2.imwrite(os.path.join(a.out, name + "_lane.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
            stills.append(row(name, est, g))
            side = "left" if g["steering"] > 0 else "right"
            print(f"{name:28s} " + (f"steer {abs(math.degrees(g['steering'])):4.1f} deg {side:5s} offset {g['lateral_error']:+.2f} m  "
                                    f"conf {est.confidence:.2f}  width {est.width:.1f} m  painted lines in {est.lined * 100:3.0f}% of rows"
                                    if est.valid else "lane NOT found") + f"  [{st.get('note', '')}]")
    if stills:
        with open(os.path.join(a.out, "images_lane.csv"), "w", newline="") as f:
            csv.writer(f).writerows([head] + stills)
        print(f"{len(stills)} images -> {a.out}/ (lane found in {sum(r[1] for r in stills)})")


if __name__ == "__main__":
    main()
