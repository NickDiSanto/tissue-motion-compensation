"""One-shot RGB-D reference capture for the rigid tracker's ``reference_source: geometry`` (operator tool; never moves
a robot, publishes nothing).

    ros2 run liver_tracking_rigid rgbd_capture --ros-args \\
        -p tracking_config:=configs/sensors/realsense-rgbd.example.yaml -p output:=outputs/live/reference_geometry.npz \\
        -p depth_scale_m:=0.001 [-p trigger_tracker:=true] [-p colour_topic:=... depth_topic:=... (driver topics)]
        [-p reliability:=best_effort (only if `ros2 topic info -v` shows a best-effort publisher)]
        [-p board:=true -p output:=outputs/live/board.npz]   (checkerboard capture for the metric check)

Reads the colour CameraInfo and the ALIGNED depth CameraInfo once: creates the tracking config's calibration file
from the colour intrinsics on the first run, verifies it on every later run (a mismatch is refused, never
overwritten), and checks that depth is on the colour grid. Then collects ``rgbd_capture.num_frames`` colour + depth
pairs (identical header stamps unless max_pair_skew_s > 0), builds the reference with every check of
liver_tracking/reference/rgbd.py and writes, only if accepted, the .npz atomically plus a diagnostic image and
report next to it. A refused capture leaves the previous file untouched. trigger_tracker:=true then asks the running
tracker to re-read the file (its ~/capture_reference): a new reference id, the bridge disarms, targets are selected
again on the new reference. Exit code 0 = reference written, 1 = refused or timed out.
"""

import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

from liver_tracking.configuration import load_yaml_mapping
from liver_tracking_ros.ros_util import image_to_bgr, import_core

from liver_tracking.geometry.calibration import calibration_id, calibration_status
from liver_tracking.geometry.depth import depth_to_metres
from liver_tracking.reference.organized import write_reference_npz
from liver_tracking.reference.rgbd import (
    CaptureSettings, PairCollector, board_settings, build_reference, calibration_from_camera_info,
    check_depth_on_colour_grid, write_or_verify_calibration,
)
from liver_tracking.visualization.rgbd import report_capture

TRACKER = "/liver_rigid_research"
DEFAULT_TOPICS = {                       # realsense2_camera 4.x defaults (camera_namespace:=camera camera_name:=camera)
    "colour_topic": "/camera/camera/color/image_raw",
    "colour_info_topic": "/camera/camera/color/camera_info",
    "depth_topic": "/camera/camera/aligned_depth_to_color/image_raw",
    "depth_info_topic": "/camera/camera/aligned_depth_to_color/camera_info",
}


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def depth_array(msg: Image) -> np.ndarray:
    """sensor_msgs/Image 16UC1 / 32FC1 -> numpy (uint16 / float32), honouring step and byte order."""
    enc = msg.encoding.lower()
    dt = {"16uc1": np.uint16, "mono16": np.uint16, "32fc1": np.float32}.get(enc)
    if dt is None:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r} (16UC1 or 32FC1 expected)")
    dt = np.dtype(dt).newbyteorder(">" if msg.is_bigendian else "<")
    row = np.dtype(dt).itemsize * msg.width
    buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :row]
    return np.ascontiguousarray(buf).view(dt).reshape(msg.height, msg.width).astype(dt.newbyteorder("="))


def info_dict(msg: CameraInfo) -> dict:
    return {"width": msg.width, "height": msg.height, "k": list(msg.k), "d": list(msg.d),
            "distortion_model": msg.distortion_model, "frame_id": msg.header.frame_id}


class RgbdCapture(Node):
    def __init__(self):
        super().__init__("liver_rgbd_capture")
        p = lambda n, d: self.declare_parameter(n, d)  # noqa: E731
        repo = import_core(p("repo_root", "").value)
        full = lambda x: x if x.startswith("/") else f"{repo}/{x}"  # noqa: E731
        tcfg_path = p("tracking_config", "").value
        if not tcfg_path:
            raise SystemExit("rgbd_capture: tracking_config:=configs/tracking/<setup>.yaml is required")
        self.tcfg = load_yaml_mapping(full(tcfg_path))
        if self.tcfg.get("reference_source") != "geometry":
            raise SystemExit(f"rgbd_capture: {tcfg_path} is not a reference_source: geometry configuration")
        self.calib_path = full(self.tcfg["calibration"])
        out = p("output", "").value
        if not out:
            raise SystemExit("rgbd_capture: output:=<file.npz> is required (the tracker's reference_geometry file)")
        self.output = Path(full(out))
        self.report_dir = Path(full(p("report_dir", "").value)) if p("report_dir", "").value else self.output.parent
        scale = float(p("depth_scale_m", 0.0).value)
        self.depth_scale = scale if scale > 0 else None
        self.accept_distortion = str(p("accept_camera_info_distortion", False).value).lower() in ("true", "1")
        self.trigger = str(p("trigger_tracker", False).value).lower() in ("true", "1")
        self.timeout_s = float(p("timeout_s", 20.0).value)
        self.settings = CaptureSettings.from_config(self.tcfg)
        # board:=true: a checkerboard capture for the metric check (liver-rgbd metric-board): the same
        # stillness and depth-consistency checks, no liver checks; never handed to the tracker
        self.board = str(p("board", False).value).lower() in ("true", "1")
        if self.board:
            self.settings, self.trigger = board_settings(self.settings), False
        self.collector = PairCollector(self.settings.num_frames, float(p("max_pair_skew_s", 0.0).value),
                                          float(p("min_interval_s", 0.05).value))
        topics = {k: p(k, v).value for k, v in DEFAULT_TOPICS.items()}
        # as the tracker's `reliability`: reliable (default) receives large images completely from a reliable publisher
        # (best-effort delivery drops most fragmented ~1 MB images); best_effort only for a best-effort publisher
        rel = str(p("reliability", "reliable").value).lower()
        if rel not in ("reliable", "best_effort"):
            raise SystemExit(f"rgbd_capture: reliability must be reliable or best_effort, not {rel}")
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE if rel == "reliable" else ReliabilityPolicy.BEST_EFFORT)
        self.infos = {}
        self.create_subscription(CameraInfo, topics["colour_info_topic"], lambda m: self.infos.setdefault("colour", m), qos)
        self.create_subscription(CameraInfo, topics["depth_info_topic"], lambda m: self.infos.setdefault("depth", m), qos)
        self.create_subscription(Image, topics["colour_topic"], self.on_colour, qos)
        self.create_subscription(Image, topics["depth_topic"], self.on_depth, qos)
        self.calib = None
        self.stamps_seen = {"colour": [], "depth": []}
        self.get_logger().info(f"capturing {self.settings.num_frames} still pairs from {topics['colour_topic']} + "
                               f"{topics['depth_topic']} -> {self.output} (calibration {self.calib_path})")

    def on_colour(self, msg):
        self.stamps_seen["colour"].append(stamp_s(msg))
        if self.calib is not None:
            self.collector.add_colour(stamp_s(msg), msg)

    def on_depth(self, msg):
        self.stamps_seen["depth"].append(stamp_s(msg))
        if self.calib is not None:
            self.collector.add_depth(stamp_s(msg), msg)

    def prepare_calibration(self) -> None:
        """Both CameraInfos: colour calibration (create or verify the file), aligned depth on the colour grid."""
        c, d = info_dict(self.infos["colour"]), info_dict(self.infos["depth"])
        reported = calibration_from_camera_info(c, source=f"CameraInfo {c['frame_id']} (factory intrinsics)",
                                                        accept_distortion=self.accept_distortion)
        check_depth_on_colour_grid(reported, d)
        self.calib, created = write_or_verify_calibration(self.calib_path, reported)
        self.get_logger().info(f"calibration {self.calib_path} {'CREATED' if created else 'verified'} (id "
                               f"{calibration_id(self.calib)}; distortion model {c['distortion_model']} "
                               f"{c['d']}; {calibration_status(self.calib)})")

    def run(self) -> int:
        deadline = time.monotonic() + self.timeout_s
        while rclpy.ok() and time.monotonic() < deadline and not self.collector.done:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.calib is None and len(self.infos) == 2:
                self.prepare_calibration()
        if not self.collector.done:
            n_c, n_d = len(self.stamps_seen["colour"]), len(self.stamps_seen["depth"])
            common = len(set(self.stamps_seen["colour"]) & set(self.stamps_seen["depth"]))
            self.get_logger().error(
                f"timed out after {self.timeout_s:.0f} s: camera infos {sorted(self.infos)}, {n_c} colour / {n_d} depth "
                f"images, {common} identical stamps, {len(self.collector.pairs)} pairs. Check the topic names "
                "(ros2 topic list), align_depth, and if the stamps differ, max_pair_skew_s")
            return 1
        pairs = self.collector.pairs
        colours = [image_to_bgr(c) for _, c, _, _ in pairs]
        depths = [depth_to_metres(depth_array(d), d.encoding, self.depth_scale) for _, _, d, _ in pairs]
        res = build_reference(colours, depths, [t for t, _, _, _ in pairs], self.calib,
                                      None if self.board else self.tcfg["liver_mask"], self.settings)
        res.diagnostics["pair_skew_s_max"] = float(max(abs(s) for *_, s in pairs))
        res.diagnostics["depth_encoding"] = pairs[0][2].encoding
        report_capture(res, self.report_dir)
        if not res.ok:
            for r in res.reasons:
                self.get_logger().error("REFUSED: " + r)
            self.get_logger().error(f"nothing written ({self.output} unchanged); see {self.report_dir}/reference_capture.png")
            return 1
        write_reference_npz(self.output, res, self.calib)
        self.get_logger().info(f"reference geometry written: {self.output} (coverage {res.diagnostics['mask_coverage']:.0%},"
                               f" liver depth {1000 * res.diagnostics['liver_median_depth_m']:.0f} mm)")
        if self.trigger:
            cli = self.create_client(Trigger, f"{TRACKER}/capture_reference")
            if not cli.wait_for_service(timeout_sec=5.0):
                self.get_logger().error(f"{TRACKER}/capture_reference not available: is the tracker running?")
                return 1
            fut = cli.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
            reply = fut.result()
            if reply is None or not reply.success:
                reason = reply.message if reply is not None else "no response"
                self.get_logger().error(f"reference saved; tracker reload request failed: {reason}")
                return 1
            self.get_logger().info(f"tracker asked to re-read the reference: {reply.message}")
        return 0


def main(args=None):
    rclpy.init(args=args)
    code = 1
    node = None
    try:
        node = RgbdCapture()
        code = node.run()
    except (ValueError, OSError) as e:
        (node.get_logger().error if node else print)(f"rgbd_capture: {e}")
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
