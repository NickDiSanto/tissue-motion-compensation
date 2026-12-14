"""Synchronized stereo snapshots and corrected AMBF-to-OpenCV transforms.
Uses the six topic names from the group's stereo_cam_reader.py.
"""

import threading
from collections import deque

import numpy as np

from liver_tracking.control.core import rigid
from liver_tracking.control.geometry import camera_world


def stamp_seconds(msg):
    s = msg.header.stamp
    return float(s.sec) + float(s.nanosec) * 1e-9


def pose_matrix(pose):
    q = pose.orientation
    v = np.array([q.x, q.y, q.z, q.w], float)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError("Invalid camera quaternion")
    x, y, z, w = v / norm
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return rigid(t)


def ros_image_to_numpy(msg):
    import cv2

    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    enc = msg.encoding.lower()
    if enc not in channels:
        raise ValueError("Unsupported image encoding: " + enc)
    c = channels[enc]
    image = np.ndarray(
        (msg.height, msg.width, c),
        dtype=np.uint8,
        buffer=bytes(msg.data),
        strides=(msg.step, c, 1),
    ).copy()
    if enc == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif enc == "rgba8":
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    elif enc == "bgra8":
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif enc == "mono8":
        image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    return image


def make_reader(node_name="liver_stereo_reader"):
    from ambf_msgs.msg import CameraState
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    class Reader(Node):
        def __init__(self):
            super().__init__(node_name)
            self.lock = threading.Lock()
            self.images = {"left": deque(maxlen=20), "right": deque(maxlen=20)}
            self.info = {}
            self.state = {}
            self.last_pair = None
            for side in ["left", "right"]:
                for message_type, suffix, callback in [
                    (Image, "ImageData", self.image),
                    (CameraInfo, "CameraInfo", self.camera_info),
                    (CameraState, "State", self.camera_state),
                ]:
                    self.create_subscription(
                        message_type,
                        f"/ambf/env/stereo/{side}/{suffix}",
                        lambda m, s=side, c=callback: c(s, m),
                        qos_profile_sensor_data,
                    )

        def image(self, side, msg):
            try:
                t = stamp_seconds(msg)
                im = ros_image_to_numpy(msg)
            except Exception as e:
                self.get_logger().error(str(e))
                return
            if t <= 0:
                return
            with self.lock:
                self.images[side].append((t, im))
                other = "right" if side == "left" else "left"
                candidates = self.images[other]
                if candidates:
                    o = min(candidates, key=lambda p: abs(p[0] - t))
                    if abs(o[0] - t) <= 0.02:
                        left = (t, im) if side == "left" else o
                        right = o if side == "left" else (t, im)
                        if (
                            self.last_pair is None
                            or min(left[0], right[0]) > self.last_pair[0]
                        ):
                            self.last_pair = (
                                min(left[0], right[0]),
                                left[1],
                                right[1],
                                abs(left[0] - right[0]),
                            )

        def camera_info(self, side, msg):
            with self.lock:
                self.info[side] = msg

        def camera_state(self, side, msg):
            with self.lock:
                self.state[side] = msg

        def snapshot(self):
            with self.lock:
                if self.last_pair is None:
                    return None
                stamp, left, right, skew = self.last_pair
                return stamp, left.copy(), right.copy(), skew

        def calibration(self, parent_world, units_per_m, reference, now, max_age=0.5):
            with self.lock:
                if len(self.info) < 2 or len(self.state) < 2:
                    return None
                infos = self.info.copy()
                states = self.state.copy()
            transforms = {}
            for side in ["left", "right"]:
                age = now - stamp_seconds(states[side])
                if not -0.02 <= age <= max_age:
                    raise ValueError("Stale camera pose: " + side)
                transforms[side] = camera_world(
                    parent_world, pose_matrix(states[side].pose), units_per_m, reference
                )
            k = {s: np.asarray(infos[s].k, float).reshape(3, 3) for s in infos}
            if any(
                not np.isfinite(m).all() or m[0, 0] <= 0 or m[1, 1] <= 0
                for m in k.values()
            ):
                raise ValueError("Invalid intrinsics")
            rel = np.linalg.inv(transforms["right"]) @ transforms["left"]
            return dict(
                K_left=k["left"],
                K_right=k["right"],
                D_left=np.asarray(infos["left"].d, float),
                D_right=np.asarray(infos["right"].d, float),
                T_world_left_optical=transforms["left"],
                T_world_right_optical=transforms["right"],
                T_right_left=rel,
                R_relative=rel[:3, :3],
                t_relative=rel[:3, 3],
                baseline=float(np.linalg.norm(rel[:3, 3])),
                width=int(infos["left"].width),
                height=int(infos["left"].height),
                pose_reference=reference,
                units="m",
                camera_axes="OpenCV optical",
                left_pose_stamp=stamp_seconds(states["left"]),
                right_pose_stamp=stamp_seconds(states["right"]),
            )

    return Reader()
