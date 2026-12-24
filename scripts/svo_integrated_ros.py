import sys
import glob, os, cv2, numpy as np, torch, pyzed.sl as sl, tensorrt as trt
from ultralytics import YOLO
import time
import array
import rclpy
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from tf2_ros import TransformBroadcaster
from collections import deque
from rclpy.qos import qos_profile_sensor_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_DIR = os.environ.get("ENGINE_DIR", os.path.join(BASE_DIR, "models"))  # Docker sets this per-GPU
Y_ENG = os.path.join(ENGINE_DIR, "yolo26n_fp16.engine")
L_ENG = os.path.join(ENGINE_DIR, "twinlitenet_fp16.engine")

# The picture window: WINDOW=false switches it off, WINDOW=true forces it. By default it is shown only when
# a screen can be reached, so the script also runs on a Jetson with no monitor (cv2.imshow would end it).
def _window_wanted():
    choice = os.environ.get("WINDOW", "auto").lower()
    if choice in ("false", "0", "off", "no"):
        return False
    if choice in ("true", "1", "on", "yes"):
        return True
    display = os.environ.get("DISPLAY", "")
    if display.startswith(":"):                                  # local X server: its socket must exist
        return os.path.exists("/tmp/.X11-unix/X" + display[1:].split(".")[0])
    return bool(display)
SHOW_WINDOW = _window_wanted()
print("picture window:", "on (press q in it to stop)" if SHOW_WINDOW else "off (no screen found or WINDOW=false); stop with Ctrl+C")
CLS = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]

with open(L_ENG, "rb") as f, trt.Runtime(trt.Logger(trt.Logger.WARNING)) as rt:
    eng = rt.deserialize_cuda_engine(f.read())
ctx = eng.create_execution_context()
tmap = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT32: torch.int32}
in_n, outs, ih, iw = None, [], 360, 640
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i); s = tuple(eng.get_tensor_shape(n)); dt = tmap[eng.get_tensor_dtype(n)]
    if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT: in_n, ih, iw = n, s[2], s[3]
    else: b = torch.empty(s, dtype=dt, device="cuda"); ctx.set_tensor_address(n, b.data_ptr()); outs.append(b)
st = torch.cuda.current_stream()

def lanes(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, (iw, ih)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous().cuda()
    ctx.set_tensor_address(in_n, inp.data_ptr())
    if not ctx.execute_async_v3(stream_handle=st.cuda_stream):
        raise RuntimeError("TwinLiteNet inference failed")
    o0, o1 = outs[0][0].float(), outs[1][0].float()
    e0, e1 = torch.exp(o0), torch.exp(o1)
    da = e0[1] / (e0[0] + e0[1] + 1e-6)
    ll = e1[1] / (e1[0] + e1[1] + 1e-6)
    return da, ll
yolo = YOLO(Y_ENG, task="detect")
p = sl.InitParameters(); p.camera_resolution = sl.RESOLUTION.HD720; p.camera_fps = 30
p.depth_mode = sl.DEPTH_MODE.NEURAL; p.depth_maximum_distance = 20.0
p.coordinate_units = sl.UNIT.METER; p.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
if len(sys.argv) < 2:
    raise SystemExit("Usage: python3 svo_integrated_ros.py <svo_file>")

svo_path = os.path.abspath(os.path.expanduser(sys.argv[1]))

if not os.path.isfile(svo_path):
    raise SystemExit(f"SVO file not found: {svo_path}")

p.set_from_svo_file(svo_path)
p.svo_real_time_mode = False

print(f"Playing SVO file: {svo_path}")

zed = sl.Camera()
status = zed.open(p)
assert status == sl.ERROR_CODE.SUCCESS, f"SVO open failed: {status}"

zed.enable_positional_tracking(sl.PositionalTrackingParameters())
op = sl.ObjectDetectionParameters(); op.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_BOX_OBJECTS
op.enable_tracking = True; op.max_range = 20.0; zed.enable_object_detection(op)
rt, img, objs, ort = sl.RuntimeParameters(), sl.Mat(), sl.Objects(), sl.ObjectDetectionRuntimeParameters()
rt.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA
sda, sdl, kn = None, None, np.ones((5, 5), np.uint8)

rclpy.init()
node = rclpy.create_node("integrated_perception")

odom_pub = node.create_publisher(
    Odometry, "/localization/odometry", 10)

path_pub = node.create_publisher(
    Path, "/localization/path", 10)

tf_broadcaster = TransformBroadcaster(node)

zed_pose = sl.Pose()
path_history = deque(maxlen=500)
last_path_time = 0.0
last_tracking_log = 0.0


def publish_localization(stamp):
    global last_path_time, last_tracking_log

    state = zed.get_position(
        zed_pose, sl.REFERENCE_FRAME.WORLD
    )

    now = time.monotonic()

    if now - last_tracking_log >= 2.0:
        node.get_logger().info(
            f"Tracking state: {state}"
        )
        last_tracking_log = now

    if state != sl.POSITIONAL_TRACKING_STATE.OK:
        return

    t = np.asarray(
        zed_pose.get_translation().get(),
        dtype=np.float64
    )

    q = np.asarray(
        zed_pose.get_orientation().get(),
        dtype=np.float64
    )

    if t.shape != (3,) or q.shape != (4,):
        return

    if not np.isfinite(t).all() or not np.isfinite(q).all():
        return

    qnorm = np.linalg.norm(q)
    if qnorm < 1e-8:
        return

    q = q / qnorm

    # ZED RIGHT_HANDED_Y_UP to ROS body coordinates.
    x, y, z = -t[2], -t[0], t[1]

    # Quaternion basis conversion.
    qx, qy, qz, qw = -q[2], -q[0], q[1], q[3]

    odom = Odometry()
    odom.header.stamp = stamp
    odom.header.frame_id = "odom"
    odom.child_frame_id = "zed_camera_link"

    odom.pose.pose.position.x = float(x)
    odom.pose.pose.position.y = float(y)
    odom.pose.pose.position.z = float(z)

    odom.pose.pose.orientation.x = float(qx)
    odom.pose.pose.orientation.y = float(qy)
    odom.pose.pose.orientation.z = float(qz)
    odom.pose.pose.orientation.w = float(qw)

    # Placeholder uncertainty: not calibrated for sensor fusion.
    for i in range(6):
        odom.pose.covariance[i * 7] = 1e3
        odom.twist.covariance[i * 7] = 1e6

    odom_pub.publish(odom)

    transform = TransformStamped()
    transform.header = odom.header
    transform.child_frame_id = odom.child_frame_id

    transform.transform.translation.x = float(x)
    transform.transform.translation.y = float(y)
    transform.transform.translation.z = float(z)
    transform.transform.rotation = odom.pose.pose.orientation

    tf_broadcaster.sendTransform(transform)

    # Publish bounded path history at 2 Hz.
    if now - last_path_time >= 0.5:
        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose

        path_history.append(pose)

        path_msg = Path()
        path_msg.header = odom.header
        path_msg.poses = list(path_history)

        path_pub.publish(path_msg)
        last_path_time = now


image_pub = node.create_publisher(
    Image, "/perception/image", qos_profile_sensor_data)

lane_pub = node.create_publisher(
    Image, "/perception/lane_mask", qos_profile_sensor_data)

road_pub = node.create_publisher(
    Image, "/perception/drivable_area", qos_profile_sensor_data)

objects_pub = node.create_publisher(
    MarkerArray, "/perception/objects_3d",
    10
)

def optical_point(p):
    return Point(
        x=float(p[0]),
        y=float(-p[1]),
        z=float(-p[2])
    )

def publish_objects_3d(objects, stamp):
    markers = MarkerArray()

    # Clear markers from the previous frame
    clear = Marker()
    clear.header.frame_id = "zed_left_camera_optical_frame"
    clear.header.stamp = stamp
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    edges = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]

    for i, obj in enumerate(objects):
        pos = np.asarray(obj.position, dtype=np.float32)
        box = np.asarray(obj.bounding_box, dtype=np.float32)

        if pos.shape != (3,) or box.shape != (8, 3):
            continue

        if not np.isfinite(pos).all():
            continue

        if not np.isfinite(box).all():
            continue

        distance = float(np.linalg.norm(pos))

        if distance > 20.0 or -pos[2] <= 0:
            continue

        c = int(obj.raw_label)
        name = CLS[c] if 0 <= c < len(CLS) else f"cls_{c}"

        marker = Marker()
        marker.header.frame_id = "zed_left_camera_optical_frame"
        marker.header.stamp = stamp
        marker.ns = "object_boxes"
        marker.id = i
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.035
        marker.color.a = 1.0
        marker.lifetime.nanosec = 500000000

        if distance < 2.0:
            marker.color.r = 1.0
        elif distance < 5.0:
            marker.color.r = 1.0
            marker.color.g = 0.7
        else:
            marker.color.g = 1.0
            marker.color.b = 0.8

        for a, b in edges:
            marker.points.append(optical_point(box[a]))
            marker.points.append(optical_point(box[b]))

        markers.markers.append(marker)

        text = Marker()
        text.header = marker.header
        text.ns = "object_labels"
        text.id = i
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.orientation.w = 1.0
        text.pose.position = optical_point(pos)
        text.pose.position.y = float(-np.max(box[:, 1]) - 0.15)
        text.scale.z = 0.18
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = f"{name} | {distance:.2f} m"
        text.lifetime.nanosec = 500000000

        markers.markers.append(text)

    objects_pub.publish(markers)

def publish_image(pub, arr, encoding, stamp):
    arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = "zed_left_camera_optical_frame"
    msg.height = arr.shape[0]
    msg.width = arr.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.strides[0]
    # array.array('B') skips rclpy's per-byte validation (~520 ms -> ~2 ms for 720p BGR)
    msg.data = array.array('B', arr.tobytes())
    pub.publish(msg)

fps = 0.0
frame_count = 0
fps_start = time.monotonic()
node.get_logger().info("ROS 2 perception node started")


try:
    while rclpy.ok():
        grab_status = zed.grab(rt)

        if grab_status == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            print("SVO playback completed.")
            break

        if grab_status != sl.ERROR_CODE.SUCCESS:
            continue
        zed.retrieve_image(img, sl.VIEW.LEFT); bgr = cv2.cvtColor(img.get_data(), cv2.COLOR_BGRA2BGR); h, w = bgr.shape[:2]
        da, ll = lanes(bgr)
        sda = da if sda is None else 0.35 * da + 0.65 * sda
        sdl = ll if sdl is None else 0.35 * ll + 0.65 * sdl
        road_binary = cv2.resize(sda.cpu().numpy(), (w, h)) > 0.50
        lane_binary = cv2.resize(sdl.cpu().numpy(), (w, h)) > 0.45

        ov = bgr.copy()
        ov[road_binary] = (0, 200, 0)

        lane_clean = cv2.morphologyEx(
            lane_binary.astype(np.uint8),
            cv2.MORPH_OPEN, kn
        )
        ov[lane_clean > 0] = (0, 0, 255)
        vis = cv2.addWeighted(bgr, 0.68, ov, 0.32, 0)
        cb = []
        for b in yolo.predict(bgr, conf=0.25, verbose=False)[0].boxes:
            x1, y1, x2, y2 = map(float, b.xyxy[0].cpu().numpy())
            o = sl.CustomBoxObjectData(); o.unique_object_id = sl.generate_unique_id(); o.is_grounded = True
            o.probability = float(b.conf[0].item()); o.label = int(b.cls[0].item())
            o.bounding_box_2d = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], dtype=np.float32); cb.append(o)
        zed.ingest_custom_box_objects(cb); zed.retrieve_objects(objs, ort)
        for obj in objs.object_list:
            c = int(obj.raw_label); nm = CLS[c] if 0 <= c < len(CLS) else f"cls_{c}"; ps = obj.position
            lb = f"{nm} | >20m" if (np.isnan(ps[0]) or np.isnan(ps[2])) else f"{nm} | {np.linalg.norm(ps):.2f}m"
            bb = obj.bounding_box_2d.astype(int)
            cv2.rectangle(vis, (bb[0][0], bb[0][1]), (bb[2][0], bb[2][1]), (255, 220, 0), 2)
            cv2.putText(vis, lb, (bb[0][0], max(20, bb[0][1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
        frame_count += 1
        elapsed = time.monotonic() - fps_start

        if elapsed >= 1.0:
            fps = frame_count / elapsed
            node.get_logger().info(f"Processing FPS: {fps:.2f}")
            frame_count = 0
            fps_start = time.monotonic()

        cv2.putText(
            vis, f"FPS: {fps:.1f}", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 255), 2
        )

        stamp = node.get_clock().now().to_msg()
        publish_localization(stamp)

        lane_mask = lane_binary.astype(np.uint8) * 255
        road_mask = road_binary.astype(np.uint8) * 255

        publish_image(image_pub, vis, "bgr8", stamp)
        publish_image(lane_pub, lane_mask, "mono8", stamp)
        publish_image(road_pub, road_mask, "mono8", stamp)
        publish_objects_3d(objs.object_list, stamp)

        rclpy.spin_once(node, timeout_sec=0.0)

        if SHOW_WINDOW:
            cv2.imshow("Live ZED 2i Integrated Perception", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
finally:
    cv2.destroyAllWindows(); zed.disable_object_detection(); zed.disable_positional_tracking(); zed.close()

    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
