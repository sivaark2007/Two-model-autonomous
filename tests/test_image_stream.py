"""Tests of navigation/image_stream.py without ROS: picture conversion and the web server."""
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "navigation"))
import image_stream as S


def raw(h, w, ch, fill):
    a = np.zeros((h, w, ch), np.uint8)
    a[:] = fill
    return a


def test_encodings_give_a_jpeg_with_the_right_colours():
    from PIL import Image
    import io
    for enc, ch, fill, expect in (("bgr8", 3, (255, 0, 0), (0, 0, 255)),      # blue in BGR order -> blue pixel
                                  ("rgb8", 3, (255, 0, 0), (255, 0, 0)),
                                  ("bgra8", 4, (255, 0, 0, 255), (0, 0, 255))):
        a = raw(60, 80, ch, fill)
        jpg = S.frame_to_jpeg(60, 80, enc, 80 * ch, a.tobytes(), max_width=0, quality=95)
        assert jpg[:2] == b"\xff\xd8", enc
        px = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))[30, 40]
        assert all(abs(int(px[i]) - expect[i]) < 25 for i in range(3)), (enc, px)
    assert S.frame_to_jpeg(10, 10, "32FC1", 40, bytes(400)) is None


def test_row_padding_and_shrinking():
    a = np.zeros((40, 100 + 8, 3), np.uint8)               # step = 324 bytes, only 100 pixels per row are real
    jpg = S.frame_to_jpeg(40, 100, "bgr8", 108 * 3, a.tobytes(), max_width=50)
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(jpg)).size == (50, 20)


def test_server_page_frame_and_stream():
    latest = S.Latest()
    srv = S.serve(latest, "127.0.0.1", 0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    assert b"stream.mjpg" in urllib.request.urlopen(base + "/").read()
    try:
        urllib.request.urlopen(base + "/frame.jpg")
        assert False, "no picture yet must be an error"
    except urllib.error.HTTPError as e:
        assert e.code == 503
    jpg = S.frame_to_jpeg(20, 30, "bgr8", 90, raw(20, 30, 3, 100).tobytes(), 0)
    latest.put(jpg)
    assert urllib.request.urlopen(base + "/frame.jpg").read() == jpg
    r = urllib.request.urlopen(base + "/stream.mjpg", timeout=5)
    head = r.read(300)
    assert b"--frame" in head and b"image/jpeg" in head and b"\xff\xd8" in head
    r.close()
    srv.shutdown()


TESTS = [test_encodings_give_a_jpeg_with_the_right_colours, test_row_padding_and_shrinking, test_server_page_frame_and_stream]

if __name__ == "__main__":
    import urllib.error
    bad = 0
    for t in TESTS:
        try:
            t(); print("  PASS ", t.__name__.replace("_", " "))
        except Exception as e:                                   # noqa: BLE001
            bad += 1; print("  FAIL ", t.__name__, repr(e))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)
