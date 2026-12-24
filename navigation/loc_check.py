#!/usr/bin/env python3
"""loc_check.py - one command that measures the localization problems on the Jetson and writes a report.

Run it while the stack is up (./start_autonomy.sh in another terminal), the vehicle standing still for the first
minute, then (optional) pushed or driven slowly:

    source /opt/ros/humble/setup.bash; source ~/zed_ws/install/setup.bash
    python3 ~/Autonomous/navigation/loc_check.py --seconds 120          # report: ~/loc_report.txt

What it measures (each with a plain verdict):
  1. LATENCY   how old the ZED odom / picture / depth / cloud are when they arrive (arrival time - picture time)
  2. TF AGE    how old odom->base_link is: from the C++ tf2_monitor (reliable); the Python lookups are shown too
               but a busy Python probe can add delay of its own
  3. RATES     messages per second of each ZED topic, and the longest gap
  4. Z DRIFT   height of base_link in odom over the run: spread, and drift per minute (vehicle standing still: ~0)
  5. JUMPS     sudden steps of map->odom (RTAB-Map corrections) and of odom->base_link
  6. LOAD      tegrastats samples: CPU, GPU, memory (if tegrastats is installed)
Send the report file back; the numbers decide which fix is needed.
"""
import argparse
import math
import os
import re
import signal
import statistics
import struct
import subprocess
import sys
import time

# ----------------------------------------------------------------------------------------------- analysis (pure)

LIMITS = {"latency_ok": 0.15, "latency_bad": 0.4, "tf_age_ok": 0.15, "tf_age_bad": 0.5, "rate_min_frac": 0.8,
          "z_ok": 0.05, "z_bad": 0.20, "z_drift_ok": 0.05, "jump_ok": 0.15, "jump_bad": 0.5}


def percentile(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def verdict(level):
    return {"ok": "OK", "warn": "WARNING", "bad": "PROBLEM"}[level]


def analyse_latency(stamps):
    """stamps: list of (arrival, picture_time). Returns dict with median/p95/max latency and the rate."""
    if len(stamps) < 3:
        return {"n": len(stamps), "level": "bad", "note": "no data (topic not publishing?)"}
    lat = [a - p for a, p in stamps]
    arr = [a for a, _ in stamps]
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    dur = arr[-1] - arr[0]
    out = {"n": len(stamps), "median": statistics.median(lat), "p95": percentile(lat, 0.95), "max": max(lat),
           "rate": (len(arr) - 1) / dur if dur > 0 else 0.0, "max_gap": max(gaps)}
    out["level"] = "bad" if out["p95"] > LIMITS["latency_bad"] else "warn" if out["p95"] > LIMITS["latency_ok"] else "ok"
    return out


def analyse_z(samples):
    """samples: list of (t, z). Spread and linear drift per minute (least squares)."""
    if len(samples) < 5:
        return {"level": "bad", "note": "no data"}
    ts = [t for t, _ in samples]; zs = [z for _, z in samples]
    t0 = ts[0]; mt = statistics.mean(ts); mz = statistics.mean(zs)
    den = sum((t - mt) ** 2 for t in ts)
    slope = sum((t - mt) * (z - mz) for t, z in zip(ts, zs)) / den if den > 0 else 0.0
    spread = max(zs) - min(zs)
    out = {"start": zs[0], "end": zs[-1], "spread": spread, "drift_per_min": slope * 60.0, "minutes": (ts[-1] - t0) / 60.0}
    bad = spread > LIMITS["z_bad"] or abs(out["drift_per_min"]) > 0.2
    warn = spread > LIMITS["z_ok"] or abs(out["drift_per_min"]) > LIMITS["z_drift_ok"]
    out["level"] = "bad" if bad else "warn" if warn else "ok"
    return out


def analyse_jumps(samples):
    """samples: list of (t, x, y, yaw). A jump = position step between consecutive samples minus what the
    sampling interval allows at 3 m/s (so driving is not counted, only teleports)."""
    steps = []
    for (t0, x0, y0, a0), (t1, x1, y1, a1) in zip(samples, samples[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        steps.append(max(0.0, d - 3.0 * (t1 - t0)))
    if not steps:
        return {"level": "bad", "note": "no data"}
    big = [s for s in steps if s > LIMITS["jump_ok"]]
    out = {"n": len(steps), "max_step": max(steps), "count_over_limit": len(big)}
    out["level"] = "bad" if out["max_step"] > LIMITS["jump_bad"] else "warn" if big else "ok"
    return out


def analyse_tf_age(ages):
    if len(ages) < 3:
        return {"level": "bad", "note": "no transform found"}
    out = {"n": len(ages), "median": statistics.median(ages), "p95": percentile(ages, 0.95), "max": max(ages)}
    out["level"] = "bad" if out["p95"] > LIMITS["tf_age_bad"] else "warn" if out["p95"] > LIMITS["tf_age_ok"] else "ok"
    return out


def parse_tf_monitor(text):
    """Last 'Net delay avg = X: max = Y' block of `ros2 run tf2_ros tf2_monitor` (C++ tool, not slowed by Python)
    and the broadcaster rate. Returns None when there is no block."""
    nets = re.findall(r"Net delay\s+avg = ([0-9.eE+-]+): max = ([0-9.eE+-]+)", text)
    if not nets:
        return None
    avg, mx = float(nets[-1][0]), float(nets[-1][1])
    hz = re.findall(r"Node: .*? ([0-9.]+) Hz", text)
    out = {"avg": avg, "max": mx, "hz": float(hz[-1]) if hz else float("nan")}
    out["level"] = "bad" if (avg > 0.5 or mx > 1.0) else "warn" if (avg > 0.15 or mx > 0.5) else "ok"
    return out


def parse_tegrastats(lines):
    """Pull RAM used %, CPU average % and GR3D (GPU) % from tegrastats lines."""
    ram, cpu, gpu = [], [], []
    for ln in lines:
        m = re.search(r"RAM (\d+)/(\d+)MB", ln)
        if m:
            ram.append(100.0 * int(m.group(1)) / int(m.group(2)))
        m = re.search(r"CPU \[([^\]]+)\]", ln)
        if m:
            vals = [int(v.split("%")[0]) for v in m.group(1).split(",") if "%" in v and not v.startswith("off")]
            if vals:
                cpu.append(sum(vals) / len(vals))
        m = re.search(r"GR3D_FREQ (\d+)%", ln)
        if m:
            gpu.append(float(m.group(1)))
    if not ram:
        return {"level": "warn", "note": "tegrastats gave nothing"}
    out = {"ram_pct_max": max(ram), "cpu_pct_mean": statistics.mean(cpu) if cpu else float("nan"),
           "cpu_pct_max": max(cpu) if cpu else float("nan"), "gpu_pct_mean": statistics.mean(gpu) if gpu else float("nan")}
    out["level"] = "bad" if out["ram_pct_max"] > 92 or (cpu and out["cpu_pct_mean"] > 90) else "warn" if (out["ram_pct_max"] > 80 or (cpu and out["cpu_pct_mean"] > 70)) else "ok"
    return out


def explain(res):
    """What the numbers mean for the next step. res: dict of the analyses."""
    msg = []
    lat = [res.get(k) for k in ("odom", "rgb", "depth")]
    late = [k for k in ("odom", "rgb", "depth") if res.get(k, {}).get("level") in ("warn", "bad")]
    if late:
        msg.append(f"Data from the camera arrives late ({', '.join(late)}): the cause is load or the camera link. "
                   "Check the LOAD line: high CPU/RAM -> use ZED_TUNE=light and BEHAVIOUR=true (no Nav2); low load -> "
                   "look at the USB link and the ZED wrapper settings.")
    tfm = res.get("tf_monitor")
    tf_bad = (tfm["level"] in ("warn", "bad")) if tfm else (
        res.get("tf_odom", {}).get("level") in ("warn", "bad") or res.get("tf_map", {}).get("level") in ("warn", "bad"))
    if tf_bad:
        msg.append("TF is old: planners reject positions older than 0.5 s and stop. Fix the lateness above first; "
                   "then RTAB_SYNC=0.02 can help if map->odom alone is late.")
    z = res.get("z", {})
    if z.get("level") in ("warn", "bad"):
        msg.append("Height of base_link changes while the vehicle should be level: use ZED_TUNE=flat (keeps the ZED "
                   "position on a plane) and RTAB_3DOF=true, then run this check again.")
    j = res.get("jump_map", {})
    if j.get("level") in ("warn", "bad"):
        msg.append("RTAB-Map corrections come as steps (map->odom jumps): expect the vehicle to see its position jump; "
                   "needs smoothing in the planner or a better map (re-map in daylight).")
    if res.get("load", {}).get("level") in ("warn", "bad"):
        msg.append("The Jetson is heavily loaded. Do the load fixes before anything else.")
    if not msg:
        msg.append("All measured values are within limits. If the position still looks wrong, compare it with a "
                   "known point (drive 20 m on a tape measure and read odom->base_link).")
    return msg


def render(res, meta):
    L = ["LOCALIZATION CHECK", f"date: {meta['date']}   run: {meta['seconds']} s   host: {meta['host']}", ""]
    for key, title in (("odom", "ZED odom"), ("rgb", "ZED picture"), ("depth", "ZED depth"), ("cloud", "ZED point cloud")):
        r = res.get(key)
        if not r:
            continue
        if "median" in r:
            L.append(f"LATENCY {title:16s} {verdict(r['level']):8s} median {r['median']*1e3:5.0f} ms  p95 {r['p95']*1e3:5.0f} ms  "
                     f"max {r['max']*1e3:5.0f} ms  rate {r['rate']:5.1f} Hz  longest gap {r['max_gap']*1e3:5.0f} ms  (n={r['n']})")
        else:
            L.append(f"LATENCY {title:16s} {verdict(r['level']):8s} {r.get('note','')}")
    tm = res.get("tf_monitor")
    if tm:
        L.append(f"TF AGE  tf2_monitor (C++) {verdict(tm['level']):8s} average {tm['avg']*1e3:5.0f} ms  max {tm['max']*1e3:5.0f} ms  broadcast {tm['hz']:.1f} Hz   <- the reliable TF number")
    for key, title in (("tf_odom", "odom->base_link"), ("tf_map", "map->odom")):
        r = res.get(key)
        if r:
            L.append(f"TF AGE  {title + ' (py)':16s} {verdict(r['level']):8s} " + (f"median {r['median']*1e3:5.0f} ms  p95 {r['p95']*1e3:5.0f} ms  max {r['max']*1e3:5.0f} ms" if "median" in r else r.get("note", "")))
    z = res.get("z")
    if z:
        L.append(f"Z DRIFT base_link in odom  {verdict(z['level']):8s} " + (f"start {z['start']:+.3f} m  end {z['end']:+.3f} m  spread {z['spread']:.3f} m  drift {z['drift_per_min']:+.3f} m/min over {z['minutes']:.1f} min" if "start" in z else z.get("note", "")))
    for key, title in (("jump_odom", "odom->base_link"), ("jump_map", "map->odom")):
        r = res.get(key)
        if r:
            L.append(f"JUMPS   {title:16s} {verdict(r['level']):8s} " + (f"largest step {r['max_step']:.2f} m, {r['count_over_limit']} steps over {LIMITS['jump_ok']} m" if "max_step" in r else r.get("note", "")))
    ld = res.get("load")
    if ld:
        L.append(f"LOAD    tegrastats        {verdict(ld['level']):8s} " + (f"RAM max {ld['ram_pct_max']:.0f} %  CPU mean {ld['cpu_pct_mean']:.0f} % (max {ld['cpu_pct_max']:.0f} %)  GPU mean {ld['gpu_pct_mean']:.0f} %" if "ram_pct_max" in ld else ld.get("note", "")))
    L += ["", "WHAT IT MEANS"] + ["- " + m for m in explain(res)]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------- collection (ROS)

def stamp_from_cdr(buf):
    """Header stamp (seconds) of a serialized message whose first field is a std_msgs/Header (Image, Odometry,
    PointCloud2 ...). CDR little endian: 4 bytes encapsulation, then stamp.sec (int32) and stamp.nanosec (uint32).
    Reading only these 8 bytes keeps the probe cheap: no image is turned into Python objects."""
    if len(buf) < 12 or buf[1] != 1:
        return None
    sec, nsec = struct.unpack_from("<iI", buf, 4)
    return sec + 1e-9 * nsec


def collect(seconds, base, odom_topic, rgb, depth, cloud, skip=5.0):
    import threading

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Image, PointCloud2
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = Node("loc_check")
    now = lambda: node.get_clock().now().nanoseconds * 1e-9      # noqa: E731
    stamps = {"odom": [], "rgb": [], "depth": [], "cloud": []}

    def sub(kind, typ, topic):
        def cb(raw, k=kind):
            arrived = now()                                      # first thing: the arrival time
            st = stamp_from_cdr(raw)
            if st is not None:
                stamps[k].append((arrived, st))
        node.create_subscription(typ, topic, cb, qos_profile_sensor_data, raw=True)
    sub("odom", Odometry, odom_topic); sub("rgb", Image, rgb); sub("depth", Image, depth)
    if cloud:                                                    # off by default: a subscriber makes the ZED send it
        sub("cloud", PointCloud2, cloud)

    buf = Buffer(); TransformListener(buf, node)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)   # receiving never waits for the loop below
    spinner.start()

    z, odom_pose, map_pose, age_odom, age_map = [], [], [], [], []
    tegra = None
    try:
        tegra = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        pass
    mon = None
    try:
        mon = subprocess.Popen(["ros2", "run", "tf2_ros", "tf2_monitor", "odom", base], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    except OSError:
        pass
    t_start = time.time(); end = t_start + seconds

    def yaw_of(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    while time.time() < end:
        t = now()
        warm = time.time() - t_start >= skip                     # the first seconds (start-up) are not counted
        for parent, child, ages, poses in (("odom", base, age_odom, odom_pose), ("map", "odom", age_map, map_pose)):
            try:
                tr = buf.lookup_transform(parent, child, Time())
            except Exception:                                    # noqa: BLE001
                continue
            if not warm:
                continue
            p = tr.transform.translation
            ages.append(t - (tr.header.stamp.sec + 1e-9 * tr.header.stamp.nanosec))
            poses.append((t, p.x, p.y, yaw_of(tr.transform.rotation)))
            if parent == "odom":
                z.append((t, p.z))
        time.sleep(0.05)
    lines = []
    if tegra:
        tegra.terminate()
        try:
            lines = tegra.stdout.read().splitlines()
        except Exception:                                           # noqa: BLE001
            pass
    rclpy.shutdown()
    mon_text = ""
    if mon:
        try:
            os.killpg(mon.pid, signal.SIGINT)
            mon_text = mon.communicate(timeout=8)[0] or ""
        except Exception:                                           # noqa: BLE001
            try:
                os.killpg(mon.pid, signal.SIGKILL)
            except Exception:                                       # noqa: BLE001
                pass
    return stamps, z, odom_pose, map_pose, age_odom, age_map, lines, mon_text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--out", default=os.path.expanduser("~/loc_report.txt"))
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--odom-topic", default="/zed/zed_node/odom")
    ap.add_argument("--rgb-topic", default="/zed/zed_node/rgb/color/rect/image")
    ap.add_argument("--depth-topic", default="/zed/zed_node/depth/depth_registered")
    ap.add_argument("--cloud-topic", default="/zed/zed_node/point_cloud/cloud_registered")
    ap.add_argument("--with-cloud", action="store_true", help="also measure the point cloud (adds load: the ZED then has to send it)")
    a = ap.parse_args()
    print(f"measuring for {a.seconds:.0f} s ... keep the stack running; keep the vehicle still for the first minute")
    stamps, z, odom_pose, map_pose, age_odom, age_map, lines, mon_text = collect(
        a.seconds, a.base_frame, a.odom_topic, a.rgb_topic, a.depth_topic, a.cloud_topic if a.with_cloud else None)
    res = {k: analyse_latency(v) for k, v in stamps.items() if v or k != "cloud"}
    res.update(tf_odom=analyse_tf_age(age_odom), tf_map=analyse_tf_age(age_map), z=analyse_z(z),
               jump_odom=analyse_jumps(odom_pose), jump_map=analyse_jumps(map_pose), load=parse_tegrastats(lines))
    tfm = parse_tf_monitor(mon_text)
    if tfm:
        res["tf_monitor"] = tfm
    text = render(res, {"date": time.strftime("%d %b %Y %H:%M"), "seconds": int(a.seconds), "host": os.uname().nodename})
    with open(a.out, "w") as f:
        f.write(text)
    print(text); print(f"report saved: {a.out}")


if __name__ == "__main__":
    sys.exit(main())
