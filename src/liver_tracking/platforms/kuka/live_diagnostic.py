"""READ-ONLY live diagnostic: RealSense targets + measured KUKA flange pose -> what the controller would compute.

Purpose: check the camera-to-base registration, frames, signs and timing on the real workstation BEFORE the protected
runner (``kuka_follow.py``) can run. It is not that runner and asserts nothing about execution readiness:

- It does not evaluate interlocks (no cell evidence exists yet) and therefore never claims any.
- It publishes only ``kuka_follow_diagnostic/v1`` on ``/liver_control/kuka_diagnostic``. That schema has no
  displacement, validity or authorization field, so no executor can mistake it for a command.
- It uses the controller team's own ``initialize_target`` and ``Supervisor`` (unchanged) to report the state the
  original policy would be in (REACQUIRE / HOLD / FOLLOW / FAULT) and its desired tool position.

Run (ROS system Python, repo root, sourced ROS 2 with the driver running):
  /usr/bin/python3 -m liver_tracking.platforms.kuka.live_diagnostic --config <diag.json>     (PYTHONPATH=src)
Config (JSON, every field from the lab): target_topic, camera_frame, base_frame, flange_frame,
  registration_report (path to the liver-fit-camera-base JSON), max_initial_offset_m,
  settings (all controller Settings fields). For an explicitly verified target-frame alias,
  registration_camera_frame names the calibrated optical frame.
The transform, its mode and the tracked point come from the fit report itself (no hand-copied matrix):
  tool-tip mode          -> camera_to_base_m and the report's measured flange->tool-tip transform; absolute positions.
  fixed-orientation mode -> the offset-absorbed transform and the FLANGE origin as tracked point; only displacements
                            (residual direction/size) are meaningful, absolute positions are flagged invalid.
                            The settings' workspace box (lower/upper) then bounds the FLANGE origin.
  hand-eye mode          -> camera_to_base_m from handeye.py (board on the flange); tracked point = flange origin
                            (absolute, no tool offset needed); the workspace box bounds the flange origin.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np

from liver_tracking.control import core
from liver_tracking.control.preview_init import initialize_target

TOPIC = "/liver_control/kuka_diagnostic"
SCHEMA = "kuka_follow_diagnostic/v1"
REQUIRED = ("target_topic", "camera_frame", "base_frame", "flange_frame", "registration_report", "max_initial_offset_m",
            "settings")


def registration_from_report(report: dict, base_frame: str, flange_frame: str):
    """(T_base_from_camera, flange_from_tracked_point, mode) from a camera_base_fit report, checked for the frames."""
    if report.get("base_frame") != base_frame or report.get("flange_frame") != flange_frame:
        raise ValueError("fit report frames differ from the diagnostic config")
    mode = report.get("mode")
    if mode == "tool-tip":
        return np.asarray(report["camera_to_base_m"], float), np.asarray(report["tool"]["flange_from_tool_m"], float), mode
    if mode == "fixed-orientation":
        return np.asarray(report["T_base_from_camera_offset_absorbed"], float), np.eye(4), mode
    if mode == "hand-eye":       # true camera-to-base; tracked point = flange origin unless a measured tool is given
        tool = report.get("tool")
        return (np.asarray(report["camera_to_base_m"], float),
                np.asarray(tool["flange_from_tool_m"], float) if tool else np.eye(4), mode)
    raise ValueError(f"unknown registration mode {mode!r}")


class LiveDiagnostic:
    """Pure part (no ROS): feed targets and flange poses, call ``tick``."""

    def __init__(self, cfg: dict, allow_synthetic: bool = False):
        missing = [k for k in REQUIRED if cfg.get(k) in (None, "")]
        if missing:
            raise ValueError(f"diagnostic config missing: {missing}")
        if not allow_synthetic and "synthetic" in repr(cfg).lower():
            raise ValueError("synthetic test-fixture values are not allowed in a lab configuration")
        kf = core
        self.core = kf
        self.cfg = cfg
        report = cfg["registration_report"]
        if not isinstance(report, dict):          # a path (the normal case); a dict only in tests
            report = json.loads(Path(report).read_text())
        optical_frame = cfg.get("registration_camera_frame", cfg["camera_frame"])
        if report.get("camera_frame", optical_frame) != optical_frame:
            raise ValueError("fit report camera frame differs from the diagnostic registration frame")
        t, tool, self.mode = registration_from_report(report, cfg["base_frame"], cfg["flange_frame"])
        self.base_from_camera = kf.rigid(t).copy()
        self.flange_from_tool = kf.rigid(tool).copy()
        names = {f.name for f in fields(kf.Settings)}
        if set(cfg["settings"]) != names or any(v is None for v in cfg["settings"].values()):
            raise ValueError("all controller Settings fields required")
        self.settings = kf.Settings(**cfg["settings"])
        self.settings.check()
        self.max_offset = float(cfg["max_initial_offset_m"])
        self.target = None
        self.target_error = None
        self.tool = None
        self.tool_stamp = math.nan
        self.sup = None
        self.offset = None
        self.last_now = None

    def on_target(self, data: str) -> None:
        try:
            t = self.core.Target.from_json(data)
            if t.frame != self.cfg["camera_frame"] or t.source != "vision":
                raise ValueError(f"unexpected frame/source {t.frame}/{t.source}")
            self.target, self.target_error = t, None
        except Exception as e:
            self.target, self.target_error = None, str(e)

    def on_flange(self, flange_in_base: np.ndarray, stamp_s: float) -> None:
        self.tool = (np.asarray(flange_in_base, float) @ self.flange_from_tool)[:3, 3]
        self.tool_stamp = float(stamp_s)

    def tick(self, now: float, dt: float) -> dict:
        kf, s, t = self.core, self.settings, self.target
        out = dict(schema=SCHEMA, diagnostic_only=True, interlocks_evaluated=False, stamp_s=float(now),
                   base_frame=self.cfg["base_frame"], registration_mode=self.mode,
                   tracked_point="tool tip" if self.mode == "tool-tip" else "flange origin",
                   absolute_positions_valid=self.mode in ("tool-tip", "hand-eye"),
                   target_error=self.target_error, target_id=t.target_id if t else None,
                   target_seq=t.seq if t else None, target_age_s=float(now - t.stamp) if t else None,
                   target_valid=bool(t.valid) if t else None, tool_position_m=None, tool_age_s=None,
                   target_in_base_m=None, initial_offset_m=None, desired_tool_m=None, residual_m=None,
                   residual_norm_mm=None, controller_state=None, controller_reason=None)
        if self.tool is not None:
            out.update(tool_position_m=self.tool.tolist(), tool_age_s=float(now - self.tool_stamp))
        if t is not None and t.valid:
            out["target_in_base_m"] = kf.transform(self.base_from_camera, t.position).tolist()
        if self.tool is None:
            out.update(controller_state="HOLD", controller_reason="no measured flange pose")
            return out
        eye = np.eye(4)
        if self.sup is None:
            try:
                p, offset = initialize_target(t, self.tool, self.tool_stamp, now, self.base_from_camera, eye,
                                                 s, self.max_offset)
            except ValueError as e:
                out.update(controller_state="HOLD", controller_reason="not initialized: " + str(e))
                return out
            self.sup, self.offset = kf.Supervisor(s, offset), offset
            self.sup.identity, self.sup.last_seq, self.sup.last_stamp = t.target_id, t.seq, t.stamp
            self.sup.last_position, self.sup.last_packet = p.copy(), t
            self.sup.window.append(p.copy())
            d = kf.Decision("REACQUIRE", "initial measured offset preserved")
        elif self.last_now is not None and now <= self.last_now:
            d = kf.Decision("HOLD", "clock did not advance")
        else:
            d = self.sup.step(t, self.tool, self.tool_stamp, now, min(max(dt, 1e-6), 0.05), self.base_from_camera, eye)
        self.last_now = now
        out.update(controller_state=d.state, controller_reason=d.reason, initial_offset_m=self.offset.tolist())
        if t is not None and t.valid:
            desired = np.asarray(out["target_in_base_m"]) + self.offset
            r = desired - self.tool
            out.update(desired_tool_m=desired.tolist(), residual_m=r.tolist(),
                       residual_norm_mm=round(1000 * float(np.linalg.norm(r)), 3))
        return out


def main(argv=None) -> int:  # pragma: no cover - needs ROS 2 and the robot driver
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    a = ap.parse_args(argv)
    if not math.isfinite(a.hz) or a.hz <= 0:
        ap.error("--hz must be positive and finite")
    try:
        diag = LiveDiagnostic(json.loads(a.config.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        ap.error(f"{a.config}: {exc}")
    try:
        import rclpy
    except ModuleNotFoundError as exc:
        ap.exit(1, f"{ap.prog}: ROS 2 Python is required; source a compatible Humble environment ({exc})\n")
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = Node("kuka_follow_diagnostic")
    buf = Buffer()
    TransformListener(buf, node)
    node.create_subscription(String, diag.cfg["target_topic"], lambda m: diag.on_target(m.data),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    pub = node.create_publisher(String, TOPIC, 1)
    last = [None]

    def tick():
        now = node.get_clock().now().nanoseconds * 1e-9
        try:  # latest available flange pose, with its own stamp (age is reported, not hidden)
            tf = buf.lookup_transform(diag.cfg["base_frame"], diag.cfg["flange_frame"], Time(), Duration(seconds=0.0))
            q, p = tf.transform.rotation, tf.transform.translation
            from liver_tracking.platforms.kuka.state_adapter import rotation_from_quaternion
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = rotation_from_quaternion(q.x, q.y, q.z, q.w), [p.x, p.y, p.z]
            diag.on_flange(m, tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9)
        except Exception as e:
            node.get_logger().warn(f"no {diag.cfg['base_frame']} -> {diag.cfg['flange_frame']} transform: {e}",
                                   throttle_duration_sec=2.0)
        dt = 1.0 / a.hz if last[0] is None else now - last[0]
        last[0] = now
        r = diag.tick(now, dt)
        pub.publish(String(data=json.dumps(r, allow_nan=False)))
        node.get_logger().info(f"{r['controller_state']}: residual {r['residual_norm_mm']} mm "
                               f"{r['residual_m']} | tool age {r['tool_age_s']} s | target age {r['target_age_s']} s"
                               f" | {r['controller_reason']}", throttle_duration_sec=1.0)

    node.create_timer(1.0 / a.hz, tick)
    node.get_logger().info("READ-ONLY diagnostic: no interlocks evaluated, no command output.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
