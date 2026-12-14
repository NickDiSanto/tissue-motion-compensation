"""Replay a recorded stereo session as ROS2 image topics (stand-in for a live camera).

Reads recordings with the repository's own readers (no duplicated parsing):
  * physical: stereo_left/right.mp4 + kinematics.csv timestamps (NOT the MP4's
    29.97 fps metadata), left/right swap from the calibration's meta.swap_lr;
  * AMBF: PNG pairs + liver_positions.csv; rows whose PNGs are missing are
    skipped and counted -- no stereo pair is ever fabricated.

Timing: frame i is published at  t_start + (rec_t[i] - rec_t[first]) / rate  on
the node's clock, so the original acquisition intervals are reproduced (scaled
by ``rate``). Frames are decoded ahead in a thread; a frame that is late by more
than one interval is still published (counted as late), never skipped.

Timestamp policy: both images of a pair carry the SAME header stamp = the ROS
clock time at publication (the replay clock), so stereo pairing is exact and
downstream latency = now - stamp is meaningful. The ORIGINAL recording time and
frame index are published on ~/source_info (diagnostic_msgs/DiagnosticArray,
same header stamp; values frame_index, recording_time_s, published, late_ms) so
outputs can be mapped back to recorded frames. Recording timestamps are never
used as ROS stamps.

Parameters: config (tracking config naming recording, recording_format and
calibration), rate (1.0), start_frame (0), stop_frame (-1 = end), left_topic,
right_topic, frame_id, reliability (reliable|best_effort), wait_for_subscribers_s
(10), exit_on_end (true), repo_root.
"""

import queue
import threading
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image

from liver_tracking.configuration import load_yaml_mapping

from .ros_util import bgr_to_image, import_core


class StereoReplay(Node):
    def __init__(self):
        super().__init__("stereo_replay")
        p = self.declare_parameter
        repo = import_core(p("repo_root", "").value)
        cfg_path = p("config", "").value
        cfg_path = cfg_path if cfg_path.startswith("/") else f"{repo}/{cfg_path}"
        cfg = load_yaml_mapping(cfg_path)
        self.rate = float(p("rate", 1.0).value)
        if not np.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("replay rate must be positive and finite")
        start = int(p("start_frame", 0).value)
        if start < 0:
            raise ValueError("start_frame must be nonnegative")
        stop = int(p("stop_frame", -1).value)
        self.frame_id = p("frame_id", "stereo_camera").value
        self.exit_on_end = bool(p("exit_on_end", True).value)
        self.wait_s = float(p("wait_for_subscribers_s", 10.0).value)
        rel = p("reliability", "reliable").value
        qos = QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE if rel == "reliable" else ReliabilityPolicy.BEST_EFFORT)
        self.pub_l = self.create_publisher(Image, p("left_topic", "/stereo/left/image_raw").value, qos)
        self.pub_r = self.create_publisher(Image, p("right_topic", "/stereo/right/image_raw").value, qos)
        self.pub_info = self.create_publisher(DiagnosticArray, "~/source_info", 50)

        rec_path = cfg["recording"] if cfg["recording"].startswith("/") else f"{repo}/{cfg['recording']}"
        fmt = cfg.get("recording_format", "stereo_video")
        if fmt == "ambf":
            from liver_tracking.recordings.ambf import AmbfRecording
            rec = AmbfRecording(rec_path)
            n = len(rec)
            self.times = rec.timestamps_s
            stop = n if stop < 0 else min(stop, n)
            self.indices = [i for i in range(start, stop) if rec.available[i]]
            self.skipped_missing = sum(1 for i in range(start, stop) if not rec.available[i])
            self.reader = lambda idx: ((i, *rec.read_pair(i)) for i in idx)
        elif fmt == "stereo_video":
            from liver_tracking.geometry.calibration import StereoCalibration
            from liver_tracking.recordings.stereo import StereoVideo, load_timestamps
            calib_path = cfg["calibration"] if cfg["calibration"].startswith("/") else f"{repo}/{cfg['calibration']}"
            swap = bool(StereoCalibration.load(calib_path).meta.get("swap_lr", False))
            video = StereoVideo(rec_path, swap_lr=swap)
            self.times = load_timestamps(rec_path)
            stop = len(video) if stop < 0 else min(stop, len(video))
            self.indices = list(range(start, stop))
            self.skipped_missing = 0
            self.reader = lambda idx: video.frames(idx)
        else:
            raise ValueError(f"unsupported recording_format {fmt!r}")
        if not self.indices:
            raise ValueError("no recorded stereo pairs in the requested frame range")
        stamps = np.asarray(self.times)[self.indices]
        if not np.isfinite(stamps).all() or np.any(np.diff(stamps) < 0):
            raise ValueError("recording timestamps must be finite and nondecreasing")
        self.failure = None
        self.get_logger().info(f"replaying {rec_path} ({fmt}) frames {self.indices[0]}..{self.indices[-1]} "
                               f"({len(self.indices)} pairs, {self.skipped_missing} incomplete skipped) at rate {self.rate}")
        self.done = False
        self.buffer = queue.Queue(maxsize=8)
        threading.Thread(target=self._decode, daemon=True).start()
        self.thread = threading.Thread(target=self._play_to_completion, daemon=True)
        self.thread.start()

    def _decode(self):
        try:
            for i, left, right in self.reader(self.indices):
                self.buffer.put((i, left, right))
        except Exception as exc:
            self.failure = exc
        finally:
            self.buffer.put(None)

    def _play_to_completion(self):
        try:
            self._play()
        except Exception as exc:
            self.failure = exc
        finally:
            self.done = True

    def _wait_subscribers(self):
        t_end = time.monotonic() + self.wait_s
        while time.monotonic() < t_end and (self.pub_l.get_subscription_count() == 0
                                            or self.pub_r.get_subscription_count() == 0):
            time.sleep(0.1)

    def _info(self, stamp, values, level=DiagnosticStatus.OK, message="frame"):
        arr = DiagnosticArray()
        arr.header.stamp = stamp
        st = DiagnosticStatus(level=level, name="stereo_replay", message=message)
        st.values = [KeyValue(key=k, value=(f"{v:.6f}" if isinstance(v, float) else str(v))) for k, v in values.items()]
        arr.status = [st]
        self.pub_info.publish(arr)

    def _play(self):
        self._wait_subscribers()
        t0_rec = self.times[self.indices[0]]
        t0 = time.monotonic()
        published = late = 0
        intervals = []
        last_pub = None
        while rclpy.ok():
            item = self.buffer.get()
            if item is None:
                break
            i, left, right = item
            due = t0 + (self.times[i] - t0_rec) / self.rate
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            lateness = time.monotonic() - due
            if lateness > 0.05 / self.rate:
                late += 1
            stamp = self.get_clock().now().to_msg()
            self.pub_l.publish(bgr_to_image(left, stamp, self.frame_id + "_left"))
            self.pub_r.publish(bgr_to_image(right, stamp, self.frame_id + "_right"))
            now = time.monotonic()
            if last_pub is not None:
                intervals.append(now - last_pub)
            last_pub = now
            published += 1
            self._info(stamp, {"frame_index": int(i), "recording_time_s": float(self.times[i]),
                               "late_ms": float(max(lateness, 0) * 1000), "published": published})
        if self.failure is not None:
            return
        iv = np.array(intervals) if intervals else np.array([np.nan])
        summary = {"event": "end", "published": published, "late": late, "skipped_missing": self.skipped_missing,
                   "interval_ms_median": float(np.median(iv) * 1000), "interval_ms_p95": float(np.percentile(iv, 95) * 1000),
                   "rate_hz": float(1 / np.median(iv))}
        self._info(self.get_clock().now().to_msg(), summary, message="end")
        self.get_logger().info(f"replay finished: {summary}")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = StereoReplay()
        while rclpy.ok():
            if node.done:
                if node.failure is not None:
                    raise RuntimeError("stereo replay failed") from node.failure
                if node.exit_on_end:
                    break
            rclpy.spin_once(node, timeout_sec=0.2)
        time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
