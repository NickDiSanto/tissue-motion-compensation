"""Perception -> controller TARGET BRIDGE (publishes target positions; never robot commands).

Thin ROS2 wrapper around ``liver_tracking.targeting.bridge.TargetBridge`` (semantics and rules
there; tests in tests/test_target_bridge.py and tests/test_controller_integration.py).

  ros2 run liver_tracking_ros target_bridge --ros-args -p estimator:=icp|rigid \\
      -p tracking_config:=configs/tracking/<setup>.yaml [-p config:=configs/integration/target_bridge.yaml]

The estimator is chosen once, at start; the bridge never switches.
Inputs:  icp   -> /liver_perception/status (DiagnosticArray: each estimate record is complete)
         rigid -> /liver_rigid_research/pose (PoseStamped) + /liver_rigid_research/status,
                  paired by identical header stamp
Outputs: one std_msgs/String (liver_target/v1 JSON) topic per target (config), and
         ~/status (DiagnosticArray: state, reference_id, target ids, newest valid age, counters).
Control: ~/arm, ~/disarm (std_srvs/Trigger); ~/anchor/<target> (geometry_msgs/PointStamped,
         frame stereo_rect_left_optical or left_optical, accepted only while disarmed).
Arming needs a fresh valid estimate; a perception reference change disarms. ``require_selection``
(parameter or config key, default false) refuses arming until every anchor_from_target target was
selected by the operator on the current reference (live sessions; replay tests use configured pixels). ``auto_arm`` is
for unattended replay tests only. Ages are judged on this node's clock (use_sim_time if the
images carry simulation time).
"""

import json
import os
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from liver_tracking.configuration import load_yaml_mapping

from .ros_util import import_core, stamp_key

OK, WARN = b"\x00", b"\x01"
PERCEPTION_PREFIXES = ("/liver_perception", "/liver_rigid_research")   # never published by the bridge


class TargetBridgeNode(Node):
    def __init__(self):
        super().__init__("liver_target_bridge")
        from rcl_interfaces.msg import ParameterDescriptor
        loose = ParameterDescriptor(dynamic_typing=True)          # accept 0 as well as 0.0 on the command line
        p = lambda name, default: self.declare_parameter(name, default, loose).value  # noqa: E731
        repo = import_core(p("repo_root", ""))
        from liver_tracking.geometry.calibration import StereoCalibration, calibration_id
        from liver_tracking.targeting import bridge as tb
        self.tb = tb
        full = lambda x: x if x.startswith("/") else f"{repo}/{x}"  # noqa: E731
        estimator = p("estimator", "")
        tcfg_path = p("tracking_config", "")
        if estimator not in tb.ESTIMATORS or not tcfg_path:
            raise SystemExit(f"target_bridge: set estimator ({' | '.join(tb.ESTIMATORS)}) and tracking_config")
        cfg = load_yaml_mapping(full(p("config", "configs/integration/target_bridge.yaml")))
        tcfg = load_yaml_mapping(full(tcfg_path))
        calib = StereoCalibration.load(full(tcfg["calibration"]))      # must be the perception node's calibration
        if calib.is_provisional and str(p("allow_provisional_calibration", False)).lower() not in ("true", "1"):
            calib.require_metric("target_bridge (allow_provisional_calibration:=true for replay tests only)")
        specs = []
        for t in cfg["targets"]:
            topic = t.get("topic", "/liver_tracking/target")
            if topic.startswith(PERCEPTION_PREFIXES):
                raise SystemExit(f"target_bridge: output topic {topic} is inside a perception namespace")
            spec = tb.TargetSpec(t["name"], topic, anchor_from_target=t.get("anchor_from_target"))
            specs.append(spec)
        self.bridge = tb.TargetBridge(estimator, calib.R1, specs, output_frame=cfg.get("output_frame", "left_optical"),
                                      max_age_s=float(cfg.get("max_age_s", 0.5)),
                                      require_selection=str(p("require_selection", cfg.get("require_selection", False))).lower() in ("true", "1"),
                                      require_selection_revision=(estimator == "rigid"),
                                      calibration_id=calibration_id(calib))      # compared with the estimator's
        self._reported_check = None
        for t in cfg["targets"]:
            if t.get("anchor_m") is not None:
                self.bridge.set_anchor(t["name"], t["anchor_m"], t.get("anchor_frame", tb.RECT))
        self.calibration_path = calib_path = full(tcfg["calibration"])
        self.auto_arm = str(p("auto_arm", False)).lower() in ("true", "1")
        if self.auto_arm and self.bridge.require_selection:
            raise SystemExit("target_bridge: auto_arm is reserved for replay without operator selection")
        self.auto_arm_after = float(p("auto_arm_delay_s", 0.0))
        self.start_s = self.now_s()
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pubs = {s.topic: self.create_publisher(String, s.topic, qos) for s in specs}
        self.pub_status = self.create_publisher(DiagnosticArray, "~/status", 10)
        ns = p("perception_ns", "/liver_perception" if estimator == "icp" else "/liver_rigid_research")
        self.create_subscription(DiagnosticArray, f"{ns}/status", self.on_status, 50)
        if estimator == "rigid":
            self.matcher = tb.StampMatcher()
            self.create_subscription(PoseStamped, f"{ns}/pose", self.on_pose, 50)
        for s in specs:
            self.create_subscription(PointStamped, f"~/anchor/{s.name}", lambda m, n=s.name: self.on_anchor(n, m), 10)
        self.create_service(Trigger, "~/arm", self.srv_arm)
        self.create_service(Trigger, "~/disarm", self.srv_disarm)
        self.create_timer(0.5, self.heartbeat)
        out = p("out_dir", "")
        self.log = None
        if out:
            os.makedirs(full(out), exist_ok=True)
            self.log = open(os.path.join(full(out), "bridge_messages.jsonl"), "w")
        self.get_logger().info(f"target bridge: estimator {estimator} ({ns}), calibration {calib_path} (id "
                               f"{self.bridge.calibration_id}; R1 for left_optical; checked against the estimator's), frame {self.bridge.frame}, targets "
                               f"{[(s.name, s.topic) for s in specs]}"
                               + ("; arming needs operator selections" if self.bridge.require_selection else "") + "; DISARMED until ~/arm"
                               + (f" (auto_arm after {self.auto_arm_after} s: TEST ONLY)" if self.auto_arm else ""))

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ inputs
    def on_status(self, msg: DiagnosticArray):
        if not msg.status:
            return
        values = {kv.key: kv.value for kv in msg.status[0].values}
        key = stamp_key(msg.header.stamp)
        if values.get("event") not in ("estimate", "pose"):          # heartbeats, resets, captures, ...
            self.emit(self.bridge.perception_event(values, key), self.now_s())
            return
        if self.bridge.estimator == "icp":
            self.on_observation(self.tb.observation_from_icp_status(key, values))
        else:
            self.emit(self.bridge.prepare_pose_status(values), self.now_s())
            m = self.matcher.add_status(key, values)
            if m is not None:
                self.on_observation(self.tb.observation_from_rigid(key, m[0], m[1]))

    def on_pose(self, msg: PoseStamped):
        q, v = msg.pose.orientation, msg.pose.position
        pose = (self.tb.quaternion_to_rotation(q.x, q.y, q.z, q.w), np.array([v.x, v.y, v.z]))
        key = stamp_key(msg.header.stamp)
        m = self.matcher.add_pose(key, pose)
        if m is not None:
            self.on_observation(self.tb.observation_from_rigid(key, m[0], m[1]))

    def on_observation(self, obs):
        if obs is None:
            return
        now = self.now_s()
        self.emit(self.bridge.update(obs, now), now)
        if self.auto_arm and self.bridge.state != "armed" and self.bridge.arm_count == 0 and now - self.start_s >= self.auto_arm_after:
            ok, why, msgs = self.bridge.arm(now)
            if ok:
                self.get_logger().warn(f"AUTO-ARMED (test mode): {why}")
                self.emit(msgs, now)

    def on_anchor(self, name, msg: PointStamped):
        try:
            self.bridge.set_anchor(name, [msg.point.x, msg.point.y, msg.point.z], msg.header.frame_id)
            self.get_logger().info(f"anchor of {name} set in {msg.header.frame_id}")
        except ValueError as e:
            self.get_logger().error(f"anchor of {name} refused: {e}")

    # ------------------------------------------------------------ outputs
    def emit(self, messages, now):
        check = self.bridge.calibration_check.split(":")[0]
        if check != self._reported_check:               # log each change of the calibration check once
            self._reported_check = check
            log = self.get_logger().error if check == "MISMATCH" else self.get_logger().info
            log(f"calibration check: {self.bridge.calibration_check}")
        for m in messages:
            self.pubs[m.topic].publish(String(data=m.data))
            if self.log:
                self.log.write(json.dumps({"node_s": now, "topic": m.topic, "data": m.data}) + "\n")
        if messages and self.log:
            self.log.flush()

    def srv_arm(self, req, res):
        now = self.now_s()
        res.success, res.message, msgs = self.bridge.arm(now)
        self.emit(msgs, now)
        self.heartbeat()
        return res

    def srv_disarm(self, req, res):
        self.emit(self.bridge.disarm("disarmed by request"), self.now_s())
        res.success, res.message = True, "disarmed: the controller-facing targets stop (one valid:false sent)"
        self.heartbeat()
        return res

    def heartbeat(self):
        st = dict(self.bridge.status(self.now_s()), calibration=self.calibration_path)
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        level = OK if st["state"] == "armed" else WARN
        d = DiagnosticStatus(level=level, name="liver_target_bridge", message=st["reason"])
        d.values = [KeyValue(key=k, value=(f"{v:.6g}" if isinstance(v, float) else str(v))) for k, v in st.items()]
        arr.status = [d]
        self.pub_status.publish(arr)

    def shutdown(self):
        try:                                            # an armed bridge that stops tells the controller to hold
            msgs = self.bridge.disarm("bridge shut down")
            self.emit(msgs, self.now_s())
            if msgs:
                self.get_logger().info("shut down while armed: valid:false sent")
                time.sleep(0.3)                         # let the middleware deliver it before the process exits
        except Exception as e:                          # the context may already be gone
            print(f"target_bridge: could not send valid:false at shutdown ({e})", flush=True)
        if self.log:
            self.log.close()


def main(args=None):
    import signal
    from rclpy.signals import SignalHandlerOptions
    # Our own SIGINT/SIGTERM handling: stop spinning, then publish the hold message (valid:false) while
    # the ROS context is still valid (rclpy's handler would shut the context down first).
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = TargetBridgeNode()
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    try:
        while rclpy.ok() and not stop:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
