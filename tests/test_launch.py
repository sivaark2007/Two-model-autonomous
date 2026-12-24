"""Launch file checks without ROS: stand-in launch modules record what would be started.

  python tests/test_launch.py
"""
import importlib.util
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCH = os.path.join(HERE, "..", "navigation", "autonomy.launch.py")


class Rec:
    def __init__(self, kind, *a, **k):
        self.kind, self.a, self.k = kind, a, k


class Conf:
    def __init__(self, name): self.name = name


def load(values):
    """Import autonomy.launch.py against stand-ins; values = launch argument values."""
    def mod(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
    ctx = types.SimpleNamespace()
    Conf.perform = lambda self, context: values.get(self.name, "")
    mod("launch", LaunchDescription=lambda items: items)
    mod("launch.actions", DeclareLaunchArgument=lambda n, **k: Rec("arg", n, **k),
        ExecuteProcess=lambda **k: Rec("proc", **k), IncludeLaunchDescription=lambda src, launch_arguments=None: Rec("include", src, launch_arguments=dict(launch_arguments)),
        OpaqueFunction=lambda function: Rec("fn", function))
    mod("launch.conditions", IfCondition=lambda x: x)
    mod("launch.launch_description_sources", PythonLaunchDescriptionSource=lambda p: p)
    mod("launch.substitutions", LaunchConfiguration=Conf, PathJoinSubstitution=lambda parts: "/".join(str(p) for p in parts))
    mod("launch_ros"); mod("launch_ros.actions", Node=lambda **k: Rec("node", **k))
    mod("launch_ros.substitutions", FindPackageShare=lambda p: p)
    spec = importlib.util.spec_from_file_location("autonomy_launch", LAUNCH)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m, ctx


BASE = {"svo_path": "live", "db": "/m/loop1.db", "map": "/m/m.yaml", "params": "/p.yaml", "cam_x": "1.85", "cam_z": "1.10",
        "zed_tune": "none", "rtab_sync": "0.05", "rtab_3dof": "false", "rtab_qos": "", "zed_extra": "", "rtab_extra": "", "behaviour": "false", "live": "false", "passing": "false"}


def run(**over):
    m, ctx = load(dict(BASE, **over))
    return m, m.host_stack(ctx)


def kinds(acts):
    out = []
    for a in acts:
        if a.kind == "include":
            out.append(a.a[0].split("/")[0] if a.a else "?")
        elif a.kind == "node":
            out.append(a.k.get("name"))
    return out


def test_behaviour_mode_starts_no_nav2_and_no_map_server():
    _, acts = run(behaviour="true")
    names = kinds(acts)
    assert "nav2_bringup" not in names and "map_server" not in names and "lifecycle_manager_map" not in names, names
    assert "zed_wrapper" in names and "rtabmap_launch" in names and "camera_to_base_link" in names, names


def test_normal_mode_still_starts_nav2_and_map_server():
    _, acts = run(behaviour="false")
    names = kinds(acts)
    assert "nav2_bringup" in names and "map_server" in names and "lifecycle_manager_map" in names, names


def zed_args(acts):
    return next(a for a in acts if a.kind == "include" and a.a[0].startswith("zed_wrapper")).k["launch_arguments"]


def test_zed_settings_per_tune():
    none = zed_args(run(zed_tune="none")[1])["param_overrides"].split(";")
    assert none == ["svo.use_svo_timestamps:=false"], none          # unchanged from before
    light = zed_args(run(zed_tune="light")[1])["param_overrides"].split(";")
    assert "general.grab_frame_rate:=30" in light and "depth.point_cloud_freq:=5.0" in light and not any("two_d" in x for x in light), light
    assert "pos_tracking.reset_odom_with_loop_closure:=false" in light and "pos_tracking.area_memory:=false" in light, light
    flat = zed_args(run(zed_tune="flat")[1])["param_overrides"].split(";")
    assert "pos_tracking.two_d_mode:=true" in flat and "svo.use_svo_timestamps:=false" in flat, flat
    try:
        run(zed_tune="fast")
    except RuntimeError:
        return
    raise AssertionError("an unknown zed_tune must be refused")


def test_rtabmap_sync_and_3dof():
    a = next(x for x in run()[1] if x.kind == "include" and x.a[0].startswith("rtabmap_launch")).k["launch_arguments"]
    assert a["approx_sync_max_interval"] == "0.05" and "rtabmap_args" not in a and "qos" not in a, a
    a = next(x for x in run(rtab_qos="2")[1] if x.kind == "include" and x.a[0].startswith("rtabmap_launch")).k["launch_arguments"]
    assert a["qos"] == "2", a
    a = next(x for x in run(rtab_3dof="true", rtab_sync="0.02")[1] if x.kind == "include" and x.a[0].startswith("rtabmap_launch")).k["launch_arguments"]
    assert a["rtabmap_args"] == "--Reg/Force3DoF true" and a["approx_sync_max_interval"] == "0.02", a


def test_extra_settings_for_experiments():
    m, ctx = load(dict(BASE, zed_extra="general.pub_frame_rate:=5.0; a.b:=c"))
    pairs = m.zed_overrides(ctx)
    assert pairs[-2:] == ["general.pub_frame_rate:=5.0", "a.b:=c"], pairs
    a = next(x for x in run(rtab_extra="--Rtabmap/DetectionRate 0.5", rtab_3dof="true")[1]
             if x.kind == "include" and x.a[0].startswith("rtabmap_launch")).k["launch_arguments"]
    assert a["rtabmap_args"] == "--Reg/Force3DoF true --Rtabmap/DetectionRate 0.5", a


def test_camera_position_is_one_setting():
    tf = next(a for a in run(cam_x="2.0", cam_z="0.9")[1] if a.kind == "node" and a.k["name"] == "camera_to_base_link")
    args = tf.k["arguments"]
    assert args[args.index("--x") + 1] == "-2.0" and args[args.index("--z") + 1] == "-0.9", args
    m, ctx = load(dict(BASE, behaviour="true", cam_x="2.0", route_waypoints="", route="", route_line="", route_file=""))
    cmd = m.behaviour_node(ctx)
    assert "cam_x:=2.0" in cmd, cmd


def gate(**over):
    m, ctx = load({**BASE, "lane": "off", "require_perception": "true", "bridge": "false", "nav": "false", "nav2": "false", **over})
    return m.gate_and_lane(ctx)


def test_nav2_mode_puts_the_supervisor_between_nav2_and_the_gate():
    acts = gate(nav2="true")
    names = [a.k["name"] for a in acts]
    assert names == ["safety_gate", "nav2_supervisor"], names                    # no rule planner, no bridge
    assert "cmd_topic:=/cmd_vel_nav2" in acts[0].k["cmd"], acts[0].k["cmd"]     # the gate never hears Nav2 directly
    assert any(c.endswith("nav2_supervisor.py") for c in acts[1].k["cmd"]) and "params:=/p.yaml" in acts[1].k["cmd"]
    incl = [a.a[0] for a in run(nav2="true")[1] if a.kind == "include"]
    assert any(p.endswith("nav2_lean.launch.py") for p in incl), incl            # Nav2 itself: planner, controller, tree only
    assert not any("navigation_launch.py" in p for p in incl), incl              # not the full set with the unused servers
    assert any("navigation_launch.py" in a.a[0] for a in run()[1] if a.kind == "include")   # mission.py's Nav2 is still the full one
    assert "cmd_topic:=/cmd_vel" in gate()[0].k["cmd"]                           # without it: as before (mission.py)


def test_nav2_mode_refuses_a_second_driver():
    for over in (dict(behaviour="true"), dict(lane="assist"), dict(lane="follow")):
        try:
            gate(nav2="true", **over)
        except RuntimeError:
            continue
        raise AssertionError(f"nav2:=true with {over} was not refused")


TESTS = [test_nav2_mode_puts_the_supervisor_between_nav2_and_the_gate, test_nav2_mode_refuses_a_second_driver,
         test_behaviour_mode_starts_no_nav2_and_no_map_server, test_normal_mode_still_starts_nav2_and_map_server,
         test_zed_settings_per_tune, test_rtabmap_sync_and_3dof, test_extra_settings_for_experiments, test_camera_position_is_one_setting]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__.replace("_", " "))
        except Exception as e:                                         # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__, "-", repr(e))
    print("ALL PASS" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
