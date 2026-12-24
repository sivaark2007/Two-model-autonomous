#!/usr/bin/env python3
"""dashboard.py - the live camera picture, what the vehicle decides, and the map with the route, in a web browser.

It only SHOWS the decisions. With the map (MAP=true) they come from Nav2 - global path from its planner (Smac
Hybrid-A*), speed and steering from its controller (Regulated Pure Pursuit), both shown on the page - through
nav2_supervisor.py and safety_gate.py; without a map from behaviour_planner.py and safety_gate.py (see
decision_explain.py). Its buttons choose the destination and start / stop (/navigation/goal, /behaviour/go); the
vehicle only moves if vehicle_bridge.py runs, which start_dashboard.sh never starts.

  MAP=true ./start_dashboard.sh               localize on ~/maps, choose a destination, turn-by-turn directions

  ./start_dashboard.sh                        everything for a live watch-only test (nothing moves)
  python3 dashboard.py                        only the page, next to a stack that is already running
  python3 dashboard.py --bind 0.0.0.0         reachable from a laptop: http://<jetson-ip>:8080   (no password!)
"""
import argparse
import json
import math
import os
import threading
import time

from image_stream import Latest, frame_to_jpeg, make_handler, serve  # noqa: F401  (same folder)
from decision_explain import AdviceSmoother, explain

PAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


class State:
    """The newest value of every message and when it came in."""
    def __init__(self):
        self.lock = threading.Lock()
        self.values, self.times, self.frames = {}, {}, []
        self.picture_age = None
        self.actions = {}                 # name -> function(text): /goal, /go, /stop (filled in by the ROS node)
        self.map_png, self.map_meta = None, None
        self.cond = threading.Condition()  # woken by every new message: the /events stream sends at once
        self.version = 0
        self.smooth_lock = threading.Lock()
        self.smoother = AdviceSmoother()  # one for all browsers, so they all show the same words

    def bump(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def wait_new(self, last, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self.version != last, timeout)
            return self.version

    def put(self, key, value):
        with self.lock:
            self.values[key], self.times[key] = value, time.monotonic()
        self.bump()

    def objects(self, value, picture_age):
        self.put("objects", value)
        now = time.monotonic()
        with self.lock:
            self.picture_age = picture_age
            self.frames = [t for t in self.frames if now - t < 2.0] + [now]

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            s = dict(self.values)
            s.update({k + "_age": now - t for k, t in self.times.items()})
            fps = len([t for t in self.frames if now - t < 2.0]) / 2.0
            age = self.picture_age
        with self.smooth_lock:            # one smoother for all browsers: its time must not run backwards
            out = explain(s, self.smoother, now)
        out["health"] = {"fps": round(fps, 1), "picture_age_ms": None if age is None or fps == 0 else round(age * 1000),
                         "lane_conf": round(s["guidance"][0], 2) if s.get("guidance") else None,
                         "depth_quality": s.get("depth_quality")}
        age = s.get("nav2_age")
        out["nav2"] = s.get("nav2") if age is not None and age <= 1.0 else None      # None = nav2_supervisor.py is not running
        return out

    def nav(self):
        """Navigation part of the page: localization, route, instruction (None values when navigator.py is not running)."""
        now = time.monotonic()
        with self.lock:
            inst, t_inst = self.values.get("instruction"), self.times.get("instruction")
            route = self.values.get("route")
        alive = t_inst is not None and now - t_inst < 2.0
        return {"running": alive, "instruction": inst if alive else None, "route": route}

    def load_map(self, yaml_file):
        """The map picture (PNG) and where it lies: origin (m) and resolution (m per pixel)."""
        import cv2
        import yaml
        with open(yaml_file) as f:
            meta = yaml.safe_load(f)
        img = cv2.imread(os.path.join(os.path.dirname(yaml_file), meta["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(meta["image"])
        ok, png = cv2.imencode(".png", img)
        self.map_png = png.tobytes()
        self.map_meta = {"origin": meta["origin"][:2], "resolution": meta["resolution"],
                         "width": int(img.shape[1]), "height": int(img.shape[0])}


def handler(latest, state):
    base = make_handler(latest)                   # /stream.mjpg and /frame.jpg of image_stream.py

    class H(base):
        def send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE_FILE, "rb") as f:
                    self.send(f.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/events"):
                self.events()
            elif self.path.startswith("/state.json"):
                self.send(json.dumps(state.snapshot()).encode(), "application/json")
            elif self.path.startswith("/nav.json"):
                self.send(json.dumps(state.nav()).encode(), "application/json")
            elif self.path.startswith("/map.json"):
                with state.lock:
                    graph = state.values.get("graph")
                self.send(json.dumps({"map": state.map_meta, "graph": graph}).encode(), "application/json")
            elif self.path.startswith("/map.png") and state.map_png:
                self.send(state.map_png, "image/png")
            else:
                super().do_GET()

        def events(self):
            """Server-sent events: the whole state as soon as something new arrives (at most 20 a second), and at least
            every 250 ms, so the page can tell a silent stack from a quiet road. The browser reconnects by itself."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            version, last = -1, 0.0
            try:
                while True:
                    version = state.wait_new(version, 0.25)
                    wait = 0.05 - (time.monotonic() - last)
                    if wait > 0:
                        time.sleep(wait)
                    last = time.monotonic()
                    self.wfile.write(b"data: " + json.dumps(state.snapshot()).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_POST(self):
            """/goal (body: "C", "x,y" or "" to cancel), /go, /stop."""
            name = self.path.strip("/").split("?")[0]
            n = min(int(self.headers.get("Content-Length") or 0), 200)
            text = self.rfile.read(n).decode("utf-8", "replace").strip() if n else ""
            act = state.actions.get(name)
            if act is None:
                self.send_response(404); self.end_headers(); return
            if name == "goal" and text and not all(c.isalnum() or c in ",.-_ " for c in text):
                self.send_response(400); self.end_headers(); return
            act(text)
            self.send(b"ok", "text/plain")
    return H


def main():
    from http.server import ThreadingHTTPServer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--bind", default="127.0.0.1", help="0.0.0.0 = reachable from the network, without a password")
    ap.add_argument("--fps", type=float, default=10.0, help="at most this many pictures per second")
    ap.add_argument("--topic", default="/perception/image")
    ap.add_argument("--map", default=os.path.expanduser("~/maps/loop1_2d_nav.yaml"), help="2D map for the map panel")
    a = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data as be
    from sensor_msgs.msg import Image
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float32, Float32MultiArray, String

    latest, state = Latest(), State()
    pending = {"msg": None}                       # newest raw picture, encoded to JPEG by its own thread
    wake = threading.Event()

    def encoder():
        while True:
            wake.wait()
            wake.clear()
            m, pending["msg"] = pending["msg"], None
            if m is not None:
                jpg = frame_to_jpeg(m.height, m.width, m.encoding, m.step, m.data)
                if jpg is not None:
                    latest.put(jpg)
    threading.Thread(target=encoder, daemon=True).start()
    try:
        state.load_map(a.map)
    except Exception as e:                                      # noqa: BLE001 - the page works without the map panel
        print(f"dashboard: no map panel ({a.map}: {e})")
    srv = ThreadingHTTPServer((a.bind, a.port), handler(latest, state))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class Dashboard(Node):
        def __init__(self):
            super().__init__("dashboard")
            self.last_picture = 0.0
            sub = self.create_subscription
            sub(Image, a.topic, self.on_image, be)
            sub(String, "/perception/objects", self.on_objects, be)
            sub(String, "/perception/risk", self.on_risk, be)
            sub(Twist, "/cmd_vel_safe", lambda m: state.put("speed", m.linear.x), be)
            sub(Float32, "/vehicle/steering_angle_cmd", lambda m: state.put("steer", m.data), be)
            sub(String, "/safety/state", lambda m: state.put("gate", m.data), be)
            sub(String, "/behaviour/state", lambda m: state.put("planner", m.data), be)
            sub(String, "/nav2/state", self.on_nav2, 5)
            sub(Float32MultiArray, "/lane/estimate", lambda m: state.put("lane", list(m.data)), be)
            sub(Float32MultiArray, "/lane/guidance", lambda m: state.put("guidance", list(m.data)), be)
            sub(Float32, "/safety/depth_obstacle", lambda m: state.put("depth_obstacle", m.data), be)
            sub(Float32, "/safety/depth_quality", lambda m: state.put("depth_quality", m.data), be)
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            sub(String, "/navigation/instruction", lambda m: self.put_json("instruction", m.data), 5)
            sub(String, "/navigation/route", lambda m: self.put_json("route", m.data), latched)
            sub(String, "/navigation/graph", lambda m: self.put_json("graph", m.data), latched)
            p_goal = self.create_publisher(String, "/navigation/goal", 5)
            p_go = self.create_publisher(Bool, "/behaviour/go", 10)
            state.actions.update({
                "goal": lambda t: p_goal.publish(String(data=t)),
                "go": lambda t: p_go.publish(Bool(data=True)),
                "stop": lambda t: p_go.publish(Bool(data=False))})
            self.get_logger().info(f"dashboard: http://{a.bind}:{a.port}")

        def on_objects(self, m):
            try:
                body = json.loads(m.data)
                stamp = body.get("stamp")
                age = None if not stamp else max(0.0, self.get_clock().now().nanoseconds * 1e-9 - stamp)
                state.objects(body["objects"], age)
            except (ValueError, KeyError, TypeError) as e:
                self.get_logger().warn(f"cannot read /perception/objects: {e!r}", throttle_duration_sec=5.0)

        def on_nav2(self, m):
            """Nav2's state (nav2_supervisor.py): the details for the Nav2 card, and "STATE: reason" as the planner's
            line, so the decision is worded from Nav2 exactly as it was from the rule planner."""
            try:
                body = json.loads(m.data)
                state.put("nav2", body)
                state.put("planner", "%s: %s" % (body["state"], body["reason"]))
            except (ValueError, KeyError, TypeError):
                pass

        def put_json(self, key, text):
            try:
                state.put(key, json.loads(text))
            except ValueError:
                pass

        def on_risk(self, m):
            try:
                state.put("risk", json.loads(m.data))
            except ValueError:
                pass

        def on_image(self, m):
            now = time.monotonic()
            if now - self.last_picture < 0.9 / a.fps:      # 0.9: a picture 99 ms after the last one is not dropped
                return
            self.last_picture = now
            pending["msg"] = m                      # the ROS thread never waits for the JPEG
            wake.set()

    rclpy.init()
    node = Dashboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
