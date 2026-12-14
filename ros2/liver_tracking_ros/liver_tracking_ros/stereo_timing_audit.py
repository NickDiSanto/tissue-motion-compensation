"""Stereo timing audit: what the two image streams actually deliver (no perception).

  ros2 run liver_tracking_ros stereo_timing_audit --ros-args \\
      -p left_topic:=/ambf/env/stereo/left/ImageData -p right_topic:=/ambf/env/stereo/right/ImageData \\
      -p duration_s:=60 -p out_dir:=outputs/live/timing_audit [-p reliability:=best_effort]

For every image it logs the HEADER stamp (set by the camera driver / simulator: the
claimed acquisition time; identical left/right stamps do NOT prove simultaneous
exposure), the ARRIVAL time at this node on the ROS clock (and monotonic), the frame_id,
size and encoding. Writes <out_dir>/images.csv and <out_dir>/summary.json with: rates,
inter-frame intervals and gaps per camera, header-to-arrival delay per camera (transport
+ publisher delay, only meaningful if publisher and this node share a clock),
exact-stamp pairing rate, nearest-neighbour left-right stamp differences, and images that
would stay unpaired with exact sync or with an approximate slop (``slop_s``).
"""

import csv
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from .ros_util import stamp_key


class Audit(Node):
    def __init__(self):
        super().__init__("stereo_timing_audit")
        p = self.declare_parameter
        self.out_dir = p("out_dir", "outputs/live/timing_audit").value
        self.duration = float(p("duration_s", 60.0).value)
        self.slop_s = float(p("slop_s", 0.01).value)
        rel = p("reliability", "reliable").value
        qos = QoSProfile(depth=20, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.BEST_EFFORT if rel == "best_effort" else ReliabilityPolicy.RELIABLE)
        self.rows = []
        for side in ("left", "right"):
            topic = p(f"{side}_topic", f"/stereo/{side}/image_raw").value
            self.create_subscription(Image, topic, lambda m, s=side: self.on_image(s, m), qos)
            self.get_logger().info(f"{side}: {topic} ({rel})")
        self.t_end = time.monotonic() + self.duration

    def on_image(self, side, msg):
        self.rows.append({"side": side, "stamp_ns": stamp_key(msg.header.stamp),
                          "arrival_ros_ns": self.get_clock().now().nanoseconds, "arrival_monotonic": time.monotonic(),
                          "frame_id": msg.header.frame_id, "width": msg.width, "height": msg.height,
                          "encoding": msg.encoding})

    def done(self):
        return time.monotonic() > self.t_end

    def write(self):
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "images.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]) if self.rows else ["side"])
            w.writeheader()
            w.writerows(self.rows)
        rep = {"duration_s": self.duration, "slop_s": self.slop_s}
        st = {}
        for side in ("left", "right"):
            r = [x for x in self.rows if x["side"] == side]
            s = np.array([x["stamp_ns"] for x in r], dtype=np.int64)
            a = np.array([x["arrival_ros_ns"] for x in r], dtype=np.int64)
            st[side] = s
            if len(s) < 2:
                rep[side] = {"n": int(len(s))}
                continue
            d = np.diff(s) / 1e6
            rep[side] = {"n": int(len(s)), "rate_hz": float((len(s) - 1) / ((s[-1] - s[0]) / 1e9)) if s[-1] > s[0] else None,
                         "interval_ms_median": float(np.median(d)), "interval_ms_p95": float(np.percentile(d, 95)),
                         "gaps_over_1.5x_median": int(np.sum(d > 1.5 * np.median(d))),
                         "non_increasing_stamps": int(np.sum(d <= 0)),
                         "header_to_arrival_ms_median": float(np.median((a - s) / 1e6)),
                         "header_to_arrival_ms_p95": float(np.percentile((a - s) / 1e6, 95)),
                         "frame_ids": sorted({x["frame_id"] for x in r}), "sizes": sorted({f"{x['width']}x{x['height']} {x['encoding']}" for x in r})}
        L, R = st.get("left", np.array([])), st.get("right", np.array([]))
        if len(L) and len(R):
            exact = np.intersect1d(L, R)
            j = np.clip(np.searchsorted(R, L), 1, len(R) - 1)
            nearest = np.where(np.abs(R[j] - L) < np.abs(R[j - 1] - L), R[j], R[j - 1])
            dl = (L - nearest) / 1e6
            rep["pairing"] = {"exact_stamp_pairs": int(len(exact)), "left_unpaired_exact": int(len(L) - len(exact)),
                              "right_unpaired_exact": int(len(R) - len(exact)),
                              "left_minus_nearest_right_ms_median": float(np.median(dl)),
                              "left_minus_nearest_right_ms_abs_p95": float(np.percentile(np.abs(dl), 95)),
                              "left_minus_nearest_right_ms_abs_max": float(np.max(np.abs(dl))),
                              "left_pairable_within_slop": int(np.sum(np.abs(dl) <= self.slop_s * 1000))}
        rep["note"] = ("header stamps are the publisher's claimed acquisition times; identical stamps do not prove "
                       "simultaneous exposure; arrival delays assume a shared clock")
        with open(os.path.join(self.out_dir, "summary.json"), "w") as f:
            json.dump(rep, f, indent=1)
        self.get_logger().info(json.dumps(rep.get("pairing", {})))


def main(args=None):
    rclpy.init(args=args)
    node = Audit()
    try:
        while rclpy.ok() and not node.done():
            rclpy.spin_once(node, timeout_sec=0.1)
        node.write()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
