"""Small helpers shared by the liver_tracking_ros nodes (no perception logic here)."""

import array
import os

import numpy as np

from builtin_interfaces.msg import Time
from sensor_msgs.msg import Image


def import_core(repo_root: str = ""):
    """Return the root for relative configuration paths. The core is imported normally."""
    import liver_tracking  # Validate the active interpreter before resolving paths.

    return os.path.abspath(repo_root or os.environ.get("LIVER_TRACKING_REPO", "") or os.getcwd())


_ENCODINGS = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}


def image_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image (8-bit encodings) -> HxWx3 uint8 BGR (copy)."""
    import cv2
    enc = msg.encoding.lower()
    if enc not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    ch = _ENCODINGS[enc]
    if msg.height <= 0 or msg.width <= 0 or msg.step < msg.width * ch:
        raise ValueError("invalid image dimensions or row stride")
    if len(msg.data) != msg.height * msg.step:
        raise ValueError("image payload length does not match height and row stride")
    arr = np.ndarray((msg.height, msg.width, ch), dtype=np.uint8,
                     buffer=msg.data, strides=(msg.step, ch, 1))
    if enc == "bgr8":
        return arr.copy()
    code = {"rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
            "mono8": cv2.COLOR_GRAY2BGR}[enc]
    return cv2.cvtColor(arr[:, :, 0] if enc == "mono8" else arr, code)


def bgr_to_image(img: np.ndarray, stamp: Time, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(img.shape[0]), int(img.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(img.shape[1] * 3)
    # array('B') takes rclpy's fast path; bytes/lists are validated element by element
    # in Python (seconds per 1080p image).
    msg.data = array.array("B", np.ascontiguousarray(img).tobytes())
    return msg


def stamp_to_s(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_key(stamp: Time) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
