"""loc_check.py analysis with made-up measurements.   python tests/test_loc_check.py"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "navigation"))
import loc_check as L   # noqa: E402

random.seed(3)


def stream(rate, lat, n=300, jitter=0.0):
    t, out = 0.0, []
    for _ in range(n):
        t += 1.0 / rate
        out.append((t, t - lat - abs(random.gauss(0, jitter))))
    return out


def test_good_and_late_camera_data():
    good = L.analyse_latency(stream(15, 0.05, jitter=0.01))
    assert good["level"] == "ok" and abs(good["rate"] - 15) < 0.5 and good["median"] < 0.1, good
    late = L.analyse_latency(stream(15, 1.2))
    assert late["level"] == "bad" and late["median"] > 1.0, late
    assert L.analyse_latency([])["level"] == "bad"


def test_gap_is_found():
    s = stream(15, 0.05); s = s[:100] + [(a + 1.5, p + 1.5) for a, p in s[100:]]
    assert 1.4 < L.analyse_latency(s)["max_gap"] < 1.7


def test_z_drift():
    flat = [(i * 0.1, 0.0 + random.gauss(0, 0.004)) for i in range(1200)]
    assert L.analyse_z(flat)["level"] == "ok"
    drift = [(i * 0.1, i * 0.1 * 0.004) for i in range(1200)]          # 0.24 m per minute
    r = L.analyse_z(drift)
    assert r["level"] == "bad" and 0.2 < r["drift_per_min"] < 0.3, r
    small = [(i * 0.1, i * 0.1 * 0.001) for i in range(1200)]          # 0.06 m per minute -> warning
    assert L.analyse_z(small)["level"] == "warn"


def test_jumps_are_steps_not_driving():
    drive = [(i * 0.1, i * 0.1 * 1.5, 0.0, 0.0) for i in range(300)]       # 1.5 m/s
    assert L.analyse_jumps(drive)["level"] == "ok"
    s = list(drive); s[150:] = [(t, x + 0.9, y, a) for t, x, y, a in s[150:]]   # a 0.9 m step
    r = L.analyse_jumps(s)
    assert r["level"] == "bad" and r["max_step"] > 0.7 and r["count_over_limit"] == 1, r


def test_tf_age():
    assert L.analyse_tf_age([0.03] * 50)["level"] == "ok"
    assert L.analyse_tf_age([0.9] * 50)["level"] == "bad"
    assert L.analyse_tf_age([])["level"] == "bad"


def test_stamp_is_read_from_the_serialized_message():
    import struct
    msg = bytes([0, 1, 0, 0]) + struct.pack("<iI", 1797232632, 500000000) + b"\x00" * 40      # CDR little endian + Header
    assert abs(L.stamp_from_cdr(msg) - 1797232632.5) < 1e-6
    assert L.stamp_from_cdr(bytes([0, 0, 0, 0]) + b"\x00" * 20) is None        # big endian: not read
    assert L.stamp_from_cdr(b"\x00\x01") is None


def test_tf_monitor_output_is_parsed():
    good = '''RESULTS: for odom to base_link
Chain is: odom -> zed_camera_link -> base_link
Net delay     avg = 0.0192621: max = 0.147856

Frames:
Frame: base_link, published by <no authority available>, Average Delay: 423.16, Max Delay: 423.16

All Broadcasters:
Node: <no authority available> 15.4003 Hz, Average Delay: 7.91493 Max Delay: 423.16
'''
    r = L.parse_tf_monitor(good)
    assert r["level"] == "ok" and abs(r["avg"] - 0.0193) < 1e-3 and abs(r["max"] - 0.1479) < 1e-3 and abs(r["hz"] - 15.4) < 0.01, r
    bad = good.replace("avg = 0.0192621: max = 0.147856", "avg = 0.59639: max = 2.65669")
    assert L.parse_tf_monitor(bad)["level"] == "bad"
    assert L.parse_tf_monitor("Waiting for transform") is None
    res = {"tf_monitor": L.parse_tf_monitor(good), "tf_odom": L.analyse_tf_age([2.0] * 20)}
    text = L.render(res, {"date": "x", "seconds": 1, "host": "h"})
    assert "tf2_monitor" in text and "TF is old" not in text, text          # the C++ number decides, not the Python probe


def test_tegrastats_and_report():
    line = "12-14-2026 11:00:01 RAM 6100/7620MB (lfb 3x4MB) SWAP 0/3810MB CPU [95%@1510,90%@1510,88%@1510,off,off,off] GR3D_FREQ 99%@[624]"
    r = L.parse_tegrastats([line] * 10)
    assert r["level"] == "bad" and 90 < r["cpu_pct_mean"] < 94 and r["gpu_pct_mean"] == 99, r
    res = {"odom": L.analyse_latency(stream(15, 1.0)), "rgb": L.analyse_latency(stream(15, 0.05)),
           "tf_odom": L.analyse_tf_age([0.8] * 20), "tf_map": L.analyse_tf_age([0.05] * 20),
           "z": L.analyse_z([(i, 0.0) for i in range(50)]), "jump_map": L.analyse_jumps([(i, 0, 0, 0) for i in range(50)]),
           "load": r}
    text = L.render(res, {"date": "x", "seconds": 120, "host": "buggy-desktop"})
    assert "PROBLEM" in text and "WHAT IT MEANS" in text and "ZED_TUNE=light" in text and "heavily loaded" in text, text


TESTS = [test_good_and_late_camera_data, test_gap_is_found, test_z_drift, test_jumps_are_steps_not_driving, test_tf_age,
         test_stamp_is_read_from_the_serialized_message, test_tf_monitor_output_is_parsed, test_tegrastats_and_report]
if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__.replace("_", " "))
        except Exception as e:                                         # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__, "-", repr(e))
    print("ALL PASS" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
