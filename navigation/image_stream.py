#!/usr/bin/env python3
"""Shows a ROS camera picture in a web browser (for watching the Jetson from a laptop over SSH).

On the Jetson:   python3 image_stream.py                      (detection picture /perception/image, port 8080)
                 python3 image_stream.py --topic /zed/zed_node/rgb/color/rect/image --port 8081
On the laptop:   ssh -L 8080:localhost:8080 buggy@<jetson>     then open http://localhost:8080

Needs only rclpy, numpy and OpenCV or Pillow (no cv_bridge, no web_video_server). It listens on 127.0.0.1 only
unless --bind 0.0.0.0 is given: the stream has no password.
"""
import argparse
import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import cv2
except ImportError:                                                  # noqa: E722
    cv2 = None
try:
    from PIL import Image
except ImportError:                                                  # noqa: E722
    Image = None

CHANNELS = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}


def frame_to_jpeg(height, width, encoding, step, data, max_width=960, quality=75):
    """Raw ROS image fields -> JPEG bytes (None if the encoding is not supported)."""
    if encoding not in CHANNELS:
        return None
    ch = CHANNELS[encoding]
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    img = buf.reshape(height, step)[:, : width * ch].reshape(height, width, ch)
    if encoding in ("bgra8", "bgr8"):
        rgb = img[:, :, 2::-1] if ch == 3 else img[:, :, [2, 1, 0]]
    elif encoding in ("rgba8", "rgb8"):
        rgb = img[:, :, :3]
    else:
        rgb = np.repeat(img, 3, axis=2)
    rgb = np.ascontiguousarray(rgb)
    if max_width and width > max_width:
        h2 = int(height * max_width / width)
        if cv2 is not None:
            rgb = cv2.resize(rgb, (max_width, h2), interpolation=cv2.INTER_AREA)
        else:
            rgb = np.asarray(Image.fromarray(rgb).resize((max_width, h2)))
    if cv2 is not None:
        ok, jpg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        return jpg.tobytes() if ok else None
    if Image is not None:
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
        return out.getvalue()
    raise RuntimeError("neither OpenCV nor Pillow is installed: sudo apt install python3-opencv")


class Latest:
    """Newest JPEG, with a way to wait for the next one."""
    def __init__(self):
        self.jpg, self.n, self.cond = None, 0, threading.Condition()

    def put(self, jpg):
        with self.cond:
            self.jpg, self.n = jpg, self.n + 1
            self.cond.notify_all()

    def wait_next(self, last_n, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.n != last_n, timeout)
            return self.jpg, self.n


PAGE = (b"<!doctype html><title>Jetson camera</title><body style='margin:0;background:#111;color:#ccc;font:14px sans-serif'>"
        b"<img src='/stream.mjpg' style='width:100%;max-width:1280px;display:block;margin:auto'>"
        b"<p style='text-align:center'>live picture from the Jetson</p></body>")


def make_handler(latest):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):               # no log line per request
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200); self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE))); self.end_headers(); self.wfile.write(PAGE)
            elif self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache"); self.end_headers()
                n = -1
                try:
                    while True:
                        jpg, n2 = latest.wait_next(n)
                        if jpg is None or n2 == n:
                            continue
                        n = n2
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg); self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif self.path.startswith("/frame.jpg"):
                jpg = latest.jpg
                if jpg is None:
                    self.send_response(503); self.end_headers(); return
                self.send_response(200); self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg))); self.end_headers(); self.wfile.write(jpg)
            else:
                self.send_response(404); self.end_headers()
    return H


def serve(latest, bind, port):
    srv = ThreadingHTTPServer((bind, port), make_handler(latest))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", default="/perception/image")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--bind", default="127.0.0.1", help="0.0.0.0 = reachable from the network, without a password")
    ap.add_argument("--fps", type=float, default=10.0, help="at most this many pictures per second")
    ap.add_argument("--width", type=int, default=960, help="picture is shrunk to this width (0 = as is)")
    ap.add_argument("--quality", type=int, default=75)
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as ImageMsg

    latest = Latest()
    serve(latest, a.bind, a.port)

    class Streamer(Node):
        def __init__(self):
            super().__init__("image_stream")
            self.last, self.warned = 0.0, False
            self.create_subscription(ImageMsg, a.topic, self.cb, qos_profile_sensor_data)
            self.get_logger().info(f"{a.topic} -> http://{a.bind}:{a.port}  (waiting for pictures)")

        def cb(self, m):
            now = time.monotonic()
            if now - self.last < 1.0 / a.fps:
                return
            self.last = now
            jpg = frame_to_jpeg(m.height, m.width, m.encoding, m.step, m.data, a.width, a.quality)
            if jpg is None:
                if not self.warned:
                    self.get_logger().warn(f"picture encoding {m.encoding} is not supported")
                    self.warned = True
                return
            latest.put(jpg)

    rclpy.init()
    node = Streamer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
