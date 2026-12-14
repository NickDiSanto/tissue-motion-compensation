"""One-line-per-second health of the rigid tracker (and optionally the target bridge) for the operator.

Read-only: subscribes to ``/liver_rigid_research/status`` (and ``/liver_target_bridge/status`` if
``bridge:=true``) and prints, every second:

    [tracking] ref 1 | valid 9.8/s (setting 10) | latency 64/120 ms | queue 1 | dropped +0 | pose age 0.08 s
    (+ " | learned active 3/4" = successes/attempts when learned reacquisition is requested)

with a warning when the tracker is lost for more than ``lost_warn_s``, the valid pose rate falls
well below the setting while tracking, latency or the queue grow (the computer cannot keep up),
images are dropped, or no images arrive. Publishes nothing; never commands anything.

    ros2 run liver_tracking_rigid rigid_health [--ros-args -p bridge:=true]
"""

import collections
import time

import numpy as np
import rclpy
import rclpy.executors
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node


def _vals(msg: DiagnosticArray) -> dict:
    return {kv.key: kv.value for st in msg.status for kv in st.values} if msg.status else {}


def _f(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class RigidHealth(Node):
    def __init__(self):
        super().__init__("rigid_health")
        p = self.declare_parameter
        self.window_s = float(p("window_s", 2.0).value)
        self.lost_warn_s = float(p("lost_warn_s", 2.0).value)
        self.latency_warn_ms = float(p("latency_warn_ms", 250.0).value)
        self.poses = collections.deque()             # (wall time, valid, latency_ms, queue_len)
        self.hb, self.hb_time = {}, None
        self.dropped_last = None
        self.lost_since = None
        self.tracking_since = None                   # rate warnings only after a full window of tracking
        self.state = "?"
        self.create_subscription(DiagnosticArray, str(p("status_topic", "/liver_rigid_research/status").value), self.on_status, 50)
        self.bridge = {}
        if bool(p("bridge", False).value):
            self.create_subscription(DiagnosticArray, str(p("bridge_status_topic", "/liver_target_bridge/status").value),
                                     lambda m: self.bridge.update(_vals(m)), 10)
        self.create_timer(1.0, self.report)

    def on_status(self, msg: DiagnosticArray):
        v = _vals(msg)
        now = time.monotonic()
        if v.get("event") == "heartbeat":
            self.hb, self.hb_time = v, now
            return
        if v.get("event") == "pose":
            valid = v.get("valid") == "True"
            self.poses.append((now, valid, _f(v.get("latency_ms")), _f(v.get("queue_len"), 0)))
            self.state = v.get("state", self.state)
            if valid:
                self.lost_since = None
            elif self.lost_since is None:
                self.lost_since = now

    def report(self):
        now = time.monotonic()
        while self.poses and self.poses[0][0] < now - self.window_s:
            self.poses.popleft()
        hb = self.hb
        state = hb.get("state", self.state)
        valid = [x for x in self.poses if x[1]]
        rate = len(valid) / self.window_s
        lat = np.array([x[2] for x in valid if np.isfinite(x[2])])
        setting = _f(hb.get("pose_rate_hz_setting"))
        dropped = int(_f(hb.get("dropped_queue_full"), 0))
        d_drop = 0 if self.dropped_last is None else dropped - self.dropped_last
        self.dropped_last = dropped
        q = max([x[3] for x in self.poses], default=_f(hb.get("queue_len"), 0))
        line = (f"[{state}] ref {hb.get('reference_id', '?')} | valid {rate:4.1f}/s (setting {setting:g}) | "
                f"latency {np.median(lat) if len(lat) else float('nan'):4.0f}/{np.percentile(lat, 95) if len(lat) else float('nan'):4.0f} ms | "
                f"queue {q:.0f} | dropped +{d_drop} | pose age {_f(hb.get('pose_age_s')):.2f} s")
        ls = hb.get("learned_state", "off")
        if ls != "off":                       # opt-in learned reacquisition: is it really running?
            mode = " every pose" if hb.get("learned_mode") == "every_pose" else ""
            line += (f" | learned{mode} {ls.split(':')[0]} {hb.get('learned_successes', 0)}/{hb.get('learned_attempts', 0)}"
                     if ls == "active" else f" | learned{mode} {ls[:60]}")
        if self.bridge:
            line += f" || bridge {self.bridge.get('state', '?')} ({self.bridge.get('reason', '')}) newest valid {_f(self.bridge.get('newest_valid_age_s')):.2f} s"
        if state == "tracking":
            self.tracking_since = self.tracking_since or now
        else:
            self.tracking_since = None
        # images queue up and are dropped while the reference is collected and built: expected
        building = state in ("collecting_reference", "waiting")
        warn = []
        if building and d_drop > 0:
            line += f"  (reference capture/build: {d_drop} images dropped, expected)"
        if ls.startswith(("unavailable", "disabled")):
            if hb.get("learned_mode") == "every_pose":   # the simplified tracker has no conventional pose source
                warn.append(f"simplified learned tracker {ls.split(':')[0].upper()}: NO POSES; switch deliberately to "
                            "rigid_config:=configs/tracking/conventional.yaml (see the node log)")
            else:
                warn.append(f"learned reacquisition {ls.split(':')[0].upper()}: tracking conventionally (see the node log)")
        if state == "stale":
            warn.append("NO IMAGES: check the camera topics, QoS and clock")
        if self.lost_since is not None and now - self.lost_since > self.lost_warn_s:
            warn.append(f"LOST {now - self.lost_since:.1f} s: if the liver is visible and STILL, capture a new reference "
                        "(~/capture_reference; the bridge disarms, re-arm deliberately)")
        # the backlog left by the reference build is worked off in the first seconds of tracking
        settled = self.tracking_since is not None and now - self.tracking_since >= self.window_s
        if self.hb_time is None or now - self.hb_time > 3.0:
            warn.append("NO STATUS from the rigid tracker for 3 s: is the node running (same ROS_DOMAIN_ID)?")
        elif settled and np.isfinite(setting) and rate < 0.7 * min(setting, 20.0):
            warn.append("valid poses well below the setting (rejections or the computer cannot keep up)")
        if settled and ((len(lat) and np.percentile(lat, 95) > self.latency_warn_ms) or q >= 5):
            warn.append("latency/queue growing: the computer cannot keep up (lower pose_rate_hz, close other loads)")
        if settled and d_drop > 0:
            warn.append(f"{d_drop} images dropped from the full queue")
        elif not building and not settled and d_drop > 0:
            line += f"  ({d_drop} images dropped while the build backlog is worked off)"
        self.get_logger().info(line + ("  !! " + "; ".join(warn) if warn else ""))


def main(args=None):
    rclpy.init(args=args)
    node = RigidHealth()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
