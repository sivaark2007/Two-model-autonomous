#!/usr/bin/env python3
"""The words of the dashboard (navigation/decision_explain.py) and its web server. No ROS, camera or GPU."""
import json
import math
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "navigation"))

from decision_explain import explain  # noqa: E402

STRAIGHT = [1.0, 0.9, 0.0, 0.0, 0.0, 2.0, 12.0, 6.8]


def snap(objects=(), speed=1.0, gate="OK", planner="DRIVE: keeping left", steer=0.0, lane=STRAIGHT, lat=0.0, **extra):
    s = {"objects": list(objects), "speed": speed, "gate": gate, "planner": planner, "steer": steer, "lane": lane,
         "guidance": [0.9, steer, lat, 0.0, 0.0, 3.0, 5.0, 0.0]}
    for k in ("objects", "gate", "planner", "lane", "guidance"):
        s[k + "_age"] = 0.05
    s.update(extra)
    return s


def obj(cls, dist, y_right=-0.3, y_left=0.3):
    return {"cls": cls, "x": dist + 1.85, "y_left": y_left, "y_right": y_right, "id": 1}


def test_clear_road():
    d = explain(snap())
    assert (d["level"], d["speed"], d["reason"]) == ("GO", 1.0, "road clear")
    assert d["steer"]["text"] == "STRAIGHT" and d["road"].startswith("road straight")


def test_object_beside_the_path_keeps_going():
    d = explain(snap([obj("car", 12.0, 2.5, 4.0)]))
    assert d["level"] == "GO" and "beside our path" in d["reason"]
    assert d["objects"][0]["where"] == "beside (left)"


def test_object_in_path_slows():
    d = explain(snap([obj("car", 9.0)], speed=0.6, gate="SLOW"))
    assert d["level"] == "SLOW" and "car 9.0 m in our path" == d["reason"]


def test_very_near_is_emergency_stop():
    d = explain(snap([obj("person", 2.1)], speed=0.0, gate="STOP_VRU", planner="WAIT_PERSON: person ahead"))
    assert d["level"] == "EMERGENCY STOP" and d["speed"] == 0.0 and "VERY NEAR" in d["reason"]


def test_person_further_is_plain_stop():
    d = explain(snap([obj("person", 5.0)], speed=0.0, gate="STOP_VRU"))
    assert d["level"] == "STOP"


def test_drifting_right_says_left():
    d = explain(snap(steer=0.21, lat=0.4))
    assert d["steer"]["text"] == "STEER 12° LEFT"
    assert "0.4 m to the RIGHT" in d["steer"]["why"]


def test_bend_and_curved_path():
    right_bend = [1.0, 0.9, 0.0, 0.0, 0.03, 2.0, 12.0, 6.8]
    d = explain(snap([obj("car", 9.0, -3.0, -2.0)], lane=right_bend))
    assert "bends RIGHT" in d["road"]
    assert d["objects"][0]["in_path"]          # 2.5 m to the right, but the lane goes there


def test_stale_camera_stops():
    d = explain(snap(objects_age=3.0))
    assert d["level"] == "STOP" and d["speed"] == 0.0 and d["objects"] == []


def test_no_gate_no_decision():
    assert explain(snap(gate_age=3.0))["level"] == "STOP"
    assert explain({})["level"] == "STOP"


def test_navigation_endpoints(tmp_path):
    from dashboard import State, handler
    from image_stream import Latest
    import numpy as np
    import cv2
    cv2.imwrite(str(tmp_path / "m.pgm"), np.full((20, 30), 254, np.uint8))
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.1\norigin: [-1.0, -2.0, 0]\n")
    state, sent = State(), []
    state.load_map(str(tmp_path / "m.yaml"))
    state.actions.update({"goal": sent.append, "go": lambda t: sent.append("GO")})
    state.put("graph", {"nodes": {"A": [0, 0]}, "roads": []})
    state.put("instruction", {"status": "LOCALIZED", "goal": "C", "to_go": 140, "next": "turn RIGHT at B", "in": 38})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(Latest(), state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        m = json.load(urllib.request.urlopen(url + "/map.json", timeout=5))
        assert m["map"] == {"origin": [-1.0, -2.0], "resolution": 0.1, "width": 30, "height": 20} and "A" in m["graph"]["nodes"]
        assert urllib.request.urlopen(url + "/map.png", timeout=5).read()[:4] == b"\x89PNG"
        nav = json.load(urllib.request.urlopen(url + "/nav.json", timeout=5))
        assert nav["running"] and nav["instruction"]["next"] == "turn RIGHT at B"
        post = lambda path, body: urllib.request.urlopen(urllib.request.Request(url + path, data=body, method="POST"), timeout=5)
        post("/goal", b"C"); post("/goal", b"40.5,-12.0"); post("/go", b"")
        assert sent == ["C", "40.5,-12.0", "GO"]
        try:
            post("/goal", b"<script>")
            raise AssertionError("bad goal text must be refused")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_server():
    from dashboard import State, handler
    from image_stream import Latest
    state = State()
    state.put("gate", "OK")
    state.objects([obj("car", 12.0)], 0.1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(Latest(), state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        assert b"/events" in urllib.request.urlopen(url + "/", timeout=5).read()
        ev = urllib.request.urlopen(url + "/events", timeout=5)               # server-sent events: first message at once
        line = b""
        while not line.startswith(b"data: "):
            line = ev.readline()
        pushed = json.loads(line[6:])
        ev.close()
        assert pushed["advice"]["text"] and pushed["objects"][0]["cls"] == "car"
        data = json.load(urllib.request.urlopen(url + "/state.json", timeout=5))
        assert data["health"]["picture_age_ms"] == 100 and data["objects"][0]["cls"] == "car"
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------ the advice line
from decision_explain import AdviceSmoother, steer_band, steer_phrase  # noqa: E402


def test_steering_words():
    assert [steer_band(d) for d in (0, 2, 3, 5, 8, 12, 18, 25, -10, -3.2)] == [0, 0, 1, 1, 2, 2, 3, 3, -2, -1]
    assert [steer_phrase(b) for b in (0, 1, -1, 2, -2, 3, -3)] == [
        "", "steer slight left", "steer slight right", "steer left", "steer right", "steer sharp left", "steer sharp right"]


def test_keep_going_and_slight_left():
    a = explain(snap(steer=math.radians(5.0)))["advice"]
    assert a["action"] == "GO" and a["text"].startswith("Keep going") and "steer slight left" in a["text"]
    assert a["source"] == "planner"


def test_slow_names_the_object():
    a = explain(snap([obj("person", 9.0)], speed=0.6, gate="SLOW"))["advice"]
    assert a["action"] == "SLOW" and a["text"].startswith("Slow down: person 9.0 m ahead")


def test_stop_has_no_steering_words():
    a = explain(snap([obj("person", 5.0)], speed=0.0, gate="STOP_VRU", steer=math.radians(15)))["advice"]
    assert a["action"] == "STOP" and "person 5.0 m ahead" in a["text"] and "steer" not in a["text"]


def test_bend_is_announced():
    right_bend = [1.0, 0.9, 0.0, 0.0, 0.03, 2.0, 12.0, 6.8]
    assert "road bends RIGHT" in explain(snap(lane=right_bend))["advice"]["text"] or \
        "Road bends RIGHT" in explain(snap(lane=right_bend))["advice"]["text"]


def test_without_planner_and_gate_perception_still_advises():
    s = snap([obj("person", 4.0)], steer=None)
    for k in ("gate", "planner", "steer"):
        s.pop(k, None)
        s.pop(k + "_age", None)
    s["guidance"] = [0.9, math.radians(-10.0), 0.0, 0.0, 0.0, 3.0, 5.0, 0.0]
    a = explain(s)["advice"]
    assert a["action"] == "STOP" and "person 4.0 m ahead" in a["text"] and a["source"] == "perception only"
    clear = {k: v for k, v in s.items() if k != "objects"}
    clear["objects"], clear["objects_age"] = [], 0.05
    a = explain(clear)["advice"]
    assert a["action"] == "GO" and "steer right" in a["text"] and "perception only" in a["text"]


def test_no_camera_is_a_stop():
    a = explain(snap(objects_age=3.0))["advice"]
    assert a["action"] == "STOP" and "no result from the camera" in a["text"] and a["age_ms"] == 3000


def test_stale_planner_steering_falls_back_to_the_lane():
    d = steering_of(snap(steer=math.radians(20.0), steer_age=2.0))
    assert d["source"] == "perception only"          # guidance says steer 0.0 here


def steering_of(s):
    from decision_explain import steering
    return steering(s)


def test_smoother_worse_at_once_better_after_a_pause():
    sm = AdviceSmoother()
    go, stop = {"action": "GO", "deg": 0.0}, {"action": "STOP", "deg": None}
    assert sm.apply(0.0, go)[0] == "STOP"            # starts stopped: GO is held back for 0.7 s
    assert sm.apply(0.3, go)[0] == "STOP" and sm.apply(0.8, go)[0] == "GO"
    assert sm.apply(1.0, stop)[0] == "STOP"          # a worse level is shown at once
    assert sm.apply(1.2, go)[0] == "STOP" and sm.apply(1.2 + 0.7, go)[0] == "GO"


def test_smoother_steering_does_not_flicker():
    sm = AdviceSmoother()
    bands, t = [], 0.0
    for deg in [2.0, 3.4, 2.6, 3.3, 2.7, 3.5, 4.6, 4.2, 3.2, 3.6, 2.4, 2.2]:      # noise around the 3 deg edge
        t += 0.1
        bands.append(sm.apply(t, {"action": "GO", "deg": deg})[1])
    assert bands == [0] * 6 + [1] * 6              # one change, at 4.6 deg (3 + 1.5 margin); the 3.x noise changes nothing


def test_smoother_through_explain():
    sm = AdviceSmoother()
    assert explain(snap(), sm, 0.0)["advice"]["action"] == "STOP"
    assert explain(snap(), sm, 1.0)["advice"]["action"] in ("STOP", "GO")


# ------------------------------------------------------------------ map mode: localized or not
def idle(planner, **kw):
    s = snap(**kw)
    s["planner"] = planner
    return s


def test_not_localized_planner_gives_perception_only_advice_with_a_speed():
    s = idle("STOP_NOT_LOCALIZED: not localized on the map (not localized): drive by hand", speed=0.0, gate="OK",
             steer=0.0, objects=[])
    s["guidance"] = [0.9, math.radians(6.0), 0.0, 0.0, 0.0, 3.0, 5.0, 0.0]
    d = explain(s)
    a = d["advice"]
    assert a["source"] == "perception only" and "not localized" in a["note"]
    assert a["action"] in ("STOP", "GO")                  # the smoother starts at STOP and lets GO through after 0.7 s
    sm = AdviceSmoother()
    explain(s, sm, 0.0)
    a = explain(s, sm, 1.0)["advice"]
    assert a["action"] == "GO" and a["speed"] == 1.0 and "steer slight left" in a["text"] and "perception only" in a["text"]
    assert d["level"] == "GO" and d["reason"].startswith("perception only (not localized")      # the banner agrees


def test_perception_only_speed_is_what_the_gate_would_allow():
    s = idle("IDLE: waiting for the start", objects=[obj("car", 7.5)], speed=0.0)
    sm = AdviceSmoother()
    explain(s, sm, 0.0)
    a = explain(s, sm, 1.0)["advice"]
    assert a["action"] == "SLOW" and 0.3 <= a["speed"] < 1.0 and a["text"].startswith("Slow down: car 7.5 m ahead")
    s = idle("IDLE: waiting for the start", objects=[obj("person", 4.0)], speed=0.0)
    a = explain(s, sm, 1.1)["advice"]
    assert a["action"] == "STOP" and a["speed"] == 0.0


def test_localized_route_direction_is_in_the_advice():
    s = snap(speed=0.8)
    s["instruction"] = {"status": "LOCALIZED", "next": "turn RIGHT at B", "in": 38.0}
    s["instruction_age"] = 0.3
    a = explain(s)["advice"]
    assert a["source"] == "planner" and "In 38 m turn RIGHT at B" in a["text"] or "in 38 m turn RIGHT at B" in a["text"]
    s["instruction"]["status"] = "WEAK"
    assert "turn RIGHT" not in explain(s)["advice"]["text"]
