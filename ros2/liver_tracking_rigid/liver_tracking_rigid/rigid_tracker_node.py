"""Anchored rigid liver tracker as a ROS2 node: the deployed perception node (not yet validated on live hardware).
The topic namespace and some log texts still say "research" / "EXPERIMENTAL" from its origin; they are kept
unchanged because consumers and documentation refer to them.

Wraps ``liver_tracking.tracking.runtime.RigidRuntime`` (all tracking logic lives there).
Publishes only under /liver_rigid_research (node name); never on /liver_perception/* and
never robot commands. Run it next to the production perception node for comparison.

Inputs: left and right ``sensor_msgs/Image`` topics (physical left/right cameras). Left
images go into a bounded ordered queue (``queue_size``; when full the OLDEST image is dropped
and counted) and are all processed in stamp order: Lucas-Kanade needs the images between
pose updates. Right images are only used while collecting the reference (matched by stamp).

Outputs (namespace /liver_rigid_research), all with the INPUT left image's header stamp:
  ~/pose                 geometry_msgs/PoseStamped  T_current_from_reference: p_now = R p_ref + t
                                                     (frame stereo_rect_left_optical, metres); new valid poses only
  ~/target/<name>        geometry_msgs/PointStamped  target position now (R p_ref + t)
  ~/displacement/<name>  geometry_msgs/Vector3Stamped target displacement since the reference (p_now - p_ref)
  ~/status               diagnostic_msgs/DiagnosticArray  one per pose attempt / event, plus a heartbeat
  ~/overlay              sensor_msgs/Image (publish_overlay:=true)  current image, moved reference outline, targets
                         (overlay_selected_only:=true: only operator-selected targets)
  ~/reference_image      sensor_msgs/Image (latched)  the reference image (rectified left, working size), once per reference
  ~/reference_support    sensor_msgs/Image (latched, mono8)  255 where the reference surface has depth (where a selection is accepted)
Services: ~/capture_reference, ~/reset (std_srvs/Trigger).
Reference from external geometry (opt-in: tracking config ``reference_source: geometry`` with a monocular calibration):
the reference is the ``reference_geometry`` file (.npz: raw image + organized point cloud of the same camera,
reference/organized.py load_reference_geometry), loaded at start and re-read by ~/capture_reference; only the left
(single camera) topic is subscribed and frames are this camera's optical frame (frame_id default camera_optical).
Target selection: ~/select_target uses PointStamped with the target name in frame_id,
reference pixels in point.x/y, the snapshot generation in point.z, and an ordered
request identifier in header.stamp. The latched reference image and support use a
shared opaque snapshot stamp, while pose and target stamps remain acquisition time.
An accepted selection increments the revision and forces the bridge to re-arm.

A consumer must check the status: ``valid`` == "True", ``reference_id`` (changes on every new
reference; never mix), ``pose_age_s`` (heartbeat: time since the last valid pose's stamp) and
the level (STALE = no images for ``stale_after_s``). Messages stop when tracking is invalid:
silence is not "no motion". ``sigma_*_mm`` are CONDITIONAL on the calibration and an assumed
reference-depth error (``calibration_status`` says whether the calibration is verified).
"""

import collections
import csv
import json
import os
import threading
import time
import traceback

import numpy as np
import rclpy
import rclpy.executors
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from builtin_interfaces.msg import Time

from liver_tracking.configuration import load_yaml_mapping, mapping_section
from liver_tracking.targeting.revisions import SelectionRevision, validate_click
from liver_tracking_ros.ros_util import bgr_to_image, image_to_bgr, import_core, stamp_key, stamp_to_s

OK, WARN, ERROR, STALE = (DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR, DiagnosticStatus.STALE)
NAMESPACE = "liver_rigid_research"
FORBIDDEN_PREFIXES = ("/liver_perception",)           # production outputs: never published here
# overlay / selector colours (BGR): the two instruments' targets get their own colour, others yellow
TARGET_COLOURS = {"tool_1": (255, 255, 0), "tool_2": (255, 0, 255)}
OTHER_TARGET_COLOUR = (0, 230, 255)


def rotation_to_quaternion(R: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w), normalized, w >= 0."""
    w = np.sqrt(max(1.0 + np.trace(R), 1e-12)) / 2
    q = np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in (q if q[3] >= 0 else -q))


class RigidTrackerNode(Node):
    def __init__(self):
        super().__init__(NAMESPACE)
        from rcl_interfaces.msg import ParameterDescriptor
        loose = ParameterDescriptor(dynamic_typing=True)       # accept 10 as well as 10.0 from the command line
        p = lambda name, default: self.declare_parameter(name, default, loose)  # noqa: E731
        repo = import_core(p("repo_root", "").value)
        import cv2
        from liver_tracking.geometry.calibration import StereoCalibration
        from liver_tracking.tracking.conventional import Settings
        from liver_tracking.tracking.runtime import ImageQueue, RigidRuntime, RuntimeConfig, match_right
        from liver_tracking.reference.organized import load_reference_geometry
        cv2.setNumThreads(int(p("opencv_threads", 4).value))
        self.match_right = match_right
        full = lambda x: x if x.startswith("/") else f"{repo}/{x}"  # noqa: E731
        tcfg_path = p("tracking_config", "").value
        if not tcfg_path:
            raise SystemExit("liver_rigid_research: 'tracking_config' is required (configs/tracking/<setup>.yaml, naming "
                             "this camera setup's calibration)")
        self.tcfg = load_yaml_mapping(full(tcfg_path))
        rcfg_path = p("rigid_config", "configs/tracking/conventional.yaml").value
        rcfg = load_yaml_mapping(full(rcfg_path))
        overrides = {"pose_rate_hz": float(p("pose_rate_hz", 0.0).value)}
        runtime = {**mapping_section(rcfg, "runtime", source=rcfg_path), **{k: v for k, v in overrides.items() if v > 0}}
        calib_path = full(self.tcfg["calibration"])
        try:
            calib = StereoCalibration.load(calib_path)
        except FileNotFoundError:
            raise SystemExit(f"liver_rigid_research: calibration {calib_path} not found")
        self.tcfg_image_size = tuple(int(v) for v in calib.image_size)
        from liver_tracking.geometry.calibration import calibration_id
        self.calibration_id = calibration_id(calib)      # in every status record: the target bridge checks it
        allow_prov = str(p("allow_provisional_calibration", False).value).lower() in ("true", "1")
        if calib.is_provisional and not allow_prov:
            calib.require_metric("liver_rigid_research (allow_provisional_calibration:=true for offline replay only)")
        self.learned = self._load_learned(rcfg, str(p("learned_reacquisition", "").value).lower())
        self.rt = RigidRuntime(self.tcfg, calib, RuntimeConfig(**runtime), Settings(**mapping_section(rcfg, "features", source=rcfg_path)),
                               tracker_factory=self.learned["factory"])
        self.geometry = self.rt.reference_source == "geometry"
        self.load_reference_geometry = load_reference_geometry
        self.geometry_path = p("reference_geometry", "").value
        if self.geometry and not self.geometry_path:
            raise SystemExit("liver_rigid_research: reference_source 'geometry' needs reference_geometry:=<file.npz>")
        if self.geometry_path:
            self.geometry_path = full(self.geometry_path)
        self.frame_id = p("frame_id", "camera_optical" if self.geometry else "stereo_rect_left_optical").value
        self.stale_after_s = float(p("stale_after_s", 1.0).value)
        self.queue_size = int(p("queue_size", 6).value)
        # images kept while the reference is collected and built, and until that backlog is processed:
        # the simulator tracker needs EVERY image after its reference (docs/TECHNICAL_NOTES.md)
        bq = int(p("build_queue_size", 0).value) or int((rcfg.get("node") or {}).get("build_queue_size", 0))
        self.queue = ImageQueue(self.queue_size, bq)
        self.build_queue_size = self.queue.build_size
        # opt-in (default off = every due pose is computed in order): while NEWER images are already
        # queued, an image only advances the optical-flow tracks and the pose is computed on a fresh
        # image instead, so the queue and the latency stay bounded at high pose rates
        node_cfg = rcfg.get("node") or {}
        self.defer_when_queued = str(p("defer_pose_when_queued", node_cfg.get("defer_pose_when_queued", False)).value).lower() in ("true", "1")
        self.publish_overlay = bool(p("publish_overlay", False).value)
        # overlay_selected_only: the overlay draws only targets the operator SELECTED on this reference, not the
        # tracking config's default targets.pixels (meaningless on a new camera; a one-instrument session would
        # otherwise show a second marker). Display only: what is published is unchanged.
        self.overlay_selected_only = str(p("overlay_selected_only", False).value).lower() in ("true", "1")
        self.overlay_period = 1.0 / max(float(p("overlay_hz", 5.0).value), 0.1)
        self.right_wait_s = float(p("right_wait_s", 0.25).value)
        out_dir = p("out_dir", "").value
        rel = p("reliability", "reliable").value
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE if rel == "reliable" else ReliabilityPolicy.BEST_EFFORT)
        left_topic, right_topic = p("left_topic", "/stereo/left/image_raw").value, p("right_topic", "/stereo/right/image_raw").value
        source_info_topic = p("source_info_topic", "/stereo_replay/source_info").value
        self.pub_pose = self._pub(PoseStamped, "~/pose")
        self.pub_status = self._pub(DiagnosticArray, "~/status", 50)
        self.pub_overlay = self._pub(Image, "~/overlay", 2)
        self.pub_target, self.pub_disp = {}, {}
        self.create_service(Trigger, "~/capture_reference", self.srv_capture)
        self.create_service(Trigger, "~/reset", self.srv_reset)
        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)       # a selector started later still gets it
        self.pub_reference_image = self.create_publisher(Image, "~/reference_image", latched)
        self.pub_reference_support = self.create_publisher(Image, "~/reference_support", latched)
        self.selection = SelectionRevision(time.time_ns() // 1000)
        self.selection_requests = {}
        self.selections = []                                                      # handled by the worker thread
        self.create_subscription(PointStamped, "~/select_target", self.on_select, 10)
        self.create_timer(1.0 / float(p("heartbeat_hz", 2.0).value), self.heartbeat)
        self.cv = threading.Condition()
        self.request, self.request_epoch = ("geometry" if self.geometry else None), 0      # geometry: load at start
        self.rights = {}
        self.frame_of_stamp = {}
        self.counters = {k: 0 for k in ("left_received", "right_received", "dropped_queue_full", "discarded_obsolete",
                                        "processed", "poses_valid", "poses_invalid", "max_queue")}
        self.last_input_wall = None
        self.last_valid = None              # (stamp msg, stamp s, reference id)
        self.lat = collections.deque(maxlen=200)
        self.overlay_model, self.last_overlay = None, 0.0
        self.log = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "run_config.json"), "w") as f:     # the EFFECTIVE settings (after overrides)
                json.dump({"tracking_config": tcfg_path, "rigid_config": rcfg_path, "runtime": runtime,
                           "features": rcfg.get("features", {}), "calibration_status": self.rt.calibration_status,
                           "queue_size": self.queue_size, "build_queue_size": self.build_queue_size,
                           "defer_pose_when_queued": self.defer_when_queued, "opencv_threads": cv2.getNumThreads(),
                           "learned": {k: v for k, v in self.learned.items() if k != "factory"}}, f, indent=1)
            self.log = open(os.path.join(out_dir, "rigid_outputs.csv"), "w", newline="")
            self.log_w = csv.writer(self.log)
            self.log_w.writerow(["kind", "stamp_s", "frame_index", "state", "reference_id", "valid", "latency_ms", "queue_wait_ms",
                                 "processing_ms", "message", "T"] + ["unique_inlier_landmarks", "n_inliers", "sigma_conditional_mm",
                                                                     "reacq_attempt", "reacquired", "reacq_ms",
                                                                     "n_learned", "in_learned", "learned_ms", "learned_reason"])
            self.proc_log = open(os.path.join(out_dir, "processed_frames.csv"), "w", newline="")
            self.proc_w = csv.writer(self.proc_log)
            self.proc_w.writerow(["stamp_s", "frame_index", "action", "queue_len", "right"])   # right: a right image was paired
            self.frames_log = open(os.path.join(out_dir, "replay_frames.csv"), "w", newline="")
            self.frames_w = csv.writer(self.frames_log)
            self.frames_w.writerow(["stamp_s", "frame_index"])
        self.create_subscription(Image, left_topic, self.on_left, qos)
        if not self.geometry:                                       # one camera: there is no right image
            self.create_subscription(Image, right_topic, self.on_right, qos)
        self.create_subscription(DiagnosticArray, source_info_topic, self.on_source_info, 50)
        self.get_logger().warn(f"EXPERIMENTAL rigid research tracker (not production); calibration {calib_path} "
                               f"[{self.rt.calibration_status}; id {self.calibration_id}]; inputs {left_topic}, "
                               f"{('reference geometry ' + self.geometry_path) if self.geometry else right_topic}; pose rate "
                               f"{self.rt.rc.pose_rate_hz} Hz; outputs under /{NAMESPACE}")
        self.running = True
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def _load_learned(self, rcfg: dict, param: str) -> dict:
        """Learned matching via the configured tracker profile. ``learned_reacquisition``: "" = the rigid
        config's ``learned.enabled``, "true" / "false" override it. Any failure to load it (no
        PyTorch / LightGlue, no weights, no GPU) is logged and reported as ``learned_state``; the
        node then tracks conventionally, EXCEPT in ``learned.mode: every_pose`` (the simplified
        tracker has no conventional pose source): it then reports tracking loss ("learned_unavailable")
        until the operator switches deliberately to rigid_config:=configs/tracking/conventional.yaml.
        The matcher is loaded and warmed up before the first image."""
        section = dict(rcfg.get("learned") or {})
        want = section.get("enabled", False) if param in ("", "config") else param in ("true", "1")
        out = {"requested": bool(want), "state": "off", "factory": None, "config": section}
        if not want:
            return out
        import functools
        from liver_tracking.tracking.learned import LearnedConfig, ReferenceFlowTracker, learned_tracker_factory
        from liver_tracking.tracking.lightglue import load_matcher
        every_pose = section.get("mode") == "every_pose"
        out["mode"] = "every_pose" if every_pose else "reacquire"
        try:
            cfg = LearnedConfig.from_dict({**section, "enabled": True})
            t0 = time.monotonic()
            matcher = load_matcher(cfg)
            w, h = (int(round(v * (0.5 if max(self.tcfg_image_size) > 1000 else 1.0))) for v in self.tcfg_image_size)
            warm = matcher.warm_up((w, h))
            out.update(state="active", factory=learned_tracker_factory(cfg, matcher),
                       load_s=time.monotonic() - t0, warm_up_s=warm, matcher=cfg.matcher, trigger=cfg.trigger,
                       gpu_peak_mb=matcher.gpu_peak_mb())
            self._matcher = matcher
            what = ("learned reference matching at every pose with optical flow"
                    if cfg.mode == "every_pose" else f"learned reacquisition (trigger {cfg.trigger})")
            self.get_logger().warn(f"{what} ACTIVE ({cfg.matcher}; loaded in {out['load_s']:.1f} s, warm-up {warm * 1000:.0f} ms)")
        except Exception as e:                                       # noqa: BLE001 -- reported, never silent
            out["state"] = f"unavailable: {type(e).__name__}: {e}"[:300]
            if every_pose:
                # no conventional pose source in this configuration: the tracker reports learned_unavailable
                out["factory"] = functools.partial(ReferenceFlowTracker, matcher=None, config=LearnedConfig(enabled=True, mode="every_pose"))
                self.get_logger().error(f"simplified learned tracker requested but {out['state']}; NO POSES will be published "
                                        "(no CPU-only equivalent). Restart with rigid_config:=configs/tracking/conventional.yaml "
                                        "for the conventional tracker")
            else:
                self.get_logger().error(f"learned reacquisition requested but {out['state']}; tracking CONVENTIONALLY")
        return out

    def _learned_status(self) -> dict:
        if not self.learned["requested"]:
            return {"learned_state": "off"}
        tr = self.rt.tracker
        state = getattr(tr, "state", self.learned["state"]) if tr is not None else self.learned["state"]
        if state == "off":                                   # a tracker built without a matcher: say why
            state = self.learned["state"]
        out = {"learned_state": state, "learned_mode": self.learned.get("mode", "reacquire")}
        if tr is not None and hasattr(tr, "attempts"):
            out.update(learned_attempts=tr.attempts, learned_successes=tr.successes, learned_failures=tr.failures,
                       learned_too_slow=tr.slow, learned_busy=getattr(tr, "busy", 0))
        if self.learned["state"] == "active":
            out["learned_gpu_peak_mb"] = self._matcher.gpu_peak_mb()
        return out

    def _pub(self, typ, name, depth=10):
        topic = f"/{NAMESPACE}/{name[2:]}" if name.startswith("~/") else name
        assert not topic.startswith(FORBIDDEN_PREFIXES), topic
        return self.create_publisher(typ, name, depth)

    # ------------------------------------------------------------ inputs
    def on_source_info(self, msg: DiagnosticArray):
        for st in msg.status:
            vals = {kv.key: kv.value for kv in st.values}
            if "frame_index" in vals:
                key = round(stamp_to_s(msg.header.stamp), 6)
                self.frame_of_stamp[key] = int(vals["frame_index"])
                if self.log:
                    self.frames_w.writerow([f"{key:.6f}", vals["frame_index"]])
        while len(self.frame_of_stamp) > 2000:
            self.frame_of_stamp.pop(next(iter(self.frame_of_stamp)))

    def on_left(self, msg: Image):
        with self.cv:
            self.counters["left_received"] += 1
            self.last_input_wall = time.monotonic()
            old = self.queue.push((msg, time.monotonic()), self.rt.state == "collecting_reference")
            if old is not None:
                self.counters["dropped_queue_full"] += 1
                self._log_proc(stamp_to_s(old[0].header.stamp), "dropped_queue_full", len(self.queue) - 1, False)
            self.counters["max_queue"] = max(self.counters["max_queue"], len(self.queue))
            self.cv.notify_all()

    def on_right(self, msg: Image):
        with self.cv:
            self.counters["right_received"] += 1
            self.rights[stamp_to_s(msg.header.stamp)] = msg
            while len(self.rights) > 40:
                self.rights.pop(min(self.rights))
            self.cv.notify_all()

    def _new_selection_generation(self, reference_id=None):
        """Called with the worker condition held."""
        generation = max(time.time_ns() // 1000, self.selection.generation + 1)
        self.selection = SelectionRevision(generation, reference_id)
        self.selection_requests.clear()

    def _request_reference(self, action: str) -> None:
        with self.cv:
            self.request, self.request_epoch = action, self.request_epoch + 1
            self._new_selection_generation()
            event = "reset" if action == "reset" else "capture_requested"
            self.publish_status(self.get_clock().now().to_msg(), OK, f"reference {action} requested",
                                {"event": event, "reference_id": None})
            self.cv.notify_all()

    def srv_capture(self, req, res):
        self._request_reference("capture")
        res.success, res.message = True, ("the reference geometry file will be re-read; see ~/status" if self.geometry else
                                          "a new reference will be collected from the next images (hold the liver still); see ~/status")
        return res

    def on_select(self, msg: PointStamped):
        with self.cv:
            self.selections.append((msg.header.frame_id, (msg.point.x, msg.point.y), msg.point.z,
                                    stamp_key(msg.header.stamp)))
            self.cv.notify_all()

    def apply_selection(self, name: str, pixel: tuple[float, float], generation: float, request_ns: int) -> None:
        """Accept a click only against the same reference displayed by the selector."""
        now = self.get_clock().now().to_msg()
        with self.cv:
            request = {"target": name, "selection_request_ns": str(request_ns),
                       "request_generation": str(int(generation)) if np.isfinite(generation) else ""}
            try:
                validate_click(self.selection, generation, request_ns, self.selection_requests.get(name, 0), pixel)
                self.selection_requests[name] = request_ns
                info = self.rt.select_target(name, pixel)
            except ValueError as exc:
                self.publish_status(now, WARN, f"target {name!r} not selected: {exc}",
                                    {"event": "target_selection_refused", **request})
                return
            old = self.selection
            self.selection = SelectionRevision(old.generation, old.reference_id, old.revision + 1, old.names | {name})
            self.publish_status(now, OK, f"target {name!r} selected; wait for a fresh pose and re-arm",
                                {"event": "target_selected", **request,
                                 "reference_id": info["reference_id"],
                                 "pixel_u": info["pixel_working"][0], "pixel_v": info["pixel_working"][1],
                                 "pixel_full_u": info["pixel_full"][0], "pixel_full_v": info["pixel_full"][1],
                                 "snap_px": info["snap_px"],
                                 **{f"reference_{a}_m": c for a, c in zip("xyz", info["reference_m"])}})

    def srv_reset(self, req, res):
        self._request_reference("reset")
        res.success, res.message = True, "reference reset queued; selections and arming invalidated"
        return res

    # ------------------------------------------------------------ worker
    def work(self):
        while self.running:
            with self.cv:
                while not self.queue and self.running and self.request is None and not self.selections:
                    self.cv.wait(0.2)
                if not self.running:
                    return
                req, epoch = self.request, self.request_epoch
                self.request = None
                item = self.queue.pop()
                selections, self.selections = self.selections, []
            if req == "reset":
                self.rt.reset()
                self.publish_status(self.get_clock().now().to_msg(), ERROR, "reset: no reference", {"event": "reset"})
            elif req == "capture" and not self.geometry:
                self.rt.capture_reference()
                self.publish_status(self.get_clock().now().to_msg(), OK, "collecting a new reference", {"event": "capture_requested"})
            elif req in ("capture", "geometry"):
                self.publish_status(self.get_clock().now().to_msg(), OK, "loading the reference geometry", {"event": "capture_requested"})
                self._load_geometry(epoch)
            for selection in selections:
                self.apply_selection(*selection)
            if item is None:
                continue
            msg, t_recv = item
            collecting = self.rt.state == "collecting_reference"
            try:
                self.process_image(msg, t_recv, epoch)
                with self.cv:
                    self.queue.processed(collecting, self.rt.state == "collecting_reference")
            except Exception as e:     # one bad image must never end the node silently
                if not self.running or not rclpy.ok():
                    return
                self.get_logger().error(traceback.format_exc())
                self.publish_status(msg.header.stamp, ERROR, f"internal_error: {type(e).__name__}: {e}", {"event": "internal_error"})

    def _load_geometry(self, epoch: int) -> None:
        """Read the reference-geometry file and build the reference (worker thread only, like every runtime call).
        Any problem is published as reference_failed and the node keeps waiting (no reference, no poses). The file's
        own stamp is reported but not used for image ordering: it may come from the sensor's clock, not ROS time."""
        now = self.get_clock().now().to_msg()
        t0 = time.monotonic()
        try:
            g = self.load_reference_geometry(self.geometry_path, self.rt.calib)
        except (OSError, ValueError, KeyError) as e:
            self.rt.reset()
            self.get_logger().error(f"reference geometry {self.geometry_path} not loaded: {e}")
            self.publish_status(now, ERROR, f"reference geometry not loaded: {e}", {"event": "reference_failed"})
            return
        outs = self.rt.set_reference_geometry(g["image"], g["xyz_m"], g["valid"])
        for o in outs:
            o.values["reference_geometry_file"] = self.geometry_path
            o.values["reference_geometry_stamp"] = g["stamp"]
            if o.values.get("event") == "reference_failed":
                self.get_logger().error(o.message)
            self.publish_output(o, now, None, 0.0, time.monotonic() - t0, -1, 0, epoch)

    def process_image(self, msg, t_recv, epoch):
        stamp = stamp_to_s(msg.header.stamp)
        if self.rt.state == "collecting_reference":
            # the right image may arrive just after the left one; once a NEWER left image is queued
            # it is lost (waiting longer would only make the queue overflow and drop left images)
            # Pairing: identical stamps (max_pair_skew_s 0, default) or the nearest unused right image
            # within max_pair_skew_s; the right image keeps ITS OWN stamp, and the runtime reports the skew.
            deadline = time.monotonic() + self.right_wait_s
            skew = self.rt.rc.max_pair_skew_s
            with self.cv:
                while (self.match_right(self.rights, stamp, skew) is None and time.monotonic() < deadline and self.running
                       and not len(self.queue)):
                    self.cv.wait(0.02)
                k = self.match_right(self.rights, stamp, skew)
                right = None if k is None else self.rights.pop(k)               # one-to-one
                for old in [r for r in self.rights if r < stamp - skew]:        # can no longer pair
                    self.rights.pop(old)
            if right is not None:
                self.rt.add_right(image_to_bgr(right), k)
        else:
            right = None
        t0 = time.monotonic()
        wait = t0 - t_recv
        left = image_to_bgr(msg)
        frame = self.frame_of_stamp.get(round(stamp, 6), -1)
        with self.cv:
            newer_waiting = len(self.queue) > 0
        outputs = self.rt.process_left(left, stamp, frame, defer_pose=self.defer_when_queued and newer_waiting)
        proc = time.monotonic() - t0
        self.counters["processed"] += 1
        with self.cv:
            obsolete = self.request_epoch != epoch                 # reset/capture requested meanwhile
            qlen = len(self.queue)
        action = "pose" if any(o.kind == "pose" for o in outputs) else "propagate_or_reference"
        self._log_proc(stamp, action, qlen, right is not None)
        if obsolete:
            self.counters["discarded_obsolete"] += len(outputs)
            return
        for o in outputs:
            self.publish_output(o, msg.header.stamp, left, wait, proc, frame, qlen, epoch)

    # ------------------------------------------------------------ outputs
    def publish_output(self, o, stamp_msg, left, wait, proc, frame, qlen, epoch):
        with self.cv:
            if epoch != self.request_epoch:
                return
            if o.values.get("event") == "reference_ready":
                self._new_selection_generation(str(o.reference_id))
            selection = self.selection
        now = self.get_clock().now()
        latency = (now.nanoseconds - (stamp_msg.sec * 1_000_000_000 + stamp_msg.nanosec)) / 1e6
        vals = {"event": o.values.get("event", "pose"), "state": o.state, "valid": o.valid, "reference_id": o.reference_id,
                "frame_index": frame, "latency_ms": latency, "queue_wait_ms": wait * 1000, "processing_ms": proc * 1000, "queue_len": qlen, "calibration_status": self.rt.calibration_status,
                **{k: v for k, v in o.values.items() if k not in ("event",)}}
        if o.kind == "pose" and o.valid:
            self.counters["poses_valid"] += 1
            self.last_valid = (stamp_msg, stamp_to_s(stamp_msg), o.reference_id)
            self.lat.append(latency)
            ps = PoseStamped()
            ps.header.stamp, ps.header.frame_id = stamp_msg, self.frame_id
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in o.T[:3, 3])
            q = rotation_to_quaternion(o.T[:3, :3])
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
            self.pub_pose.publish(ps)
            for name, t in o.targets.items():
                if name not in self.pub_target:
                    self.pub_target[name] = self._pub(PointStamped, f"~/target/{name}")
                    self.pub_disp[name] = self._pub(Vector3Stamped, f"~/displacement/{name}")
                pt, dv = PointStamped(), Vector3Stamped()
                pt.header.stamp = dv.header.stamp = stamp_msg
                pt.header.frame_id = dv.header.frame_id = self.frame_id
                pt.point.x, pt.point.y, pt.point.z = (float(v) for v in t["now"])
                dv.vector.x, dv.vector.y, dv.vector.z = (float(v) for v in t["displacement"])
                self.pub_target[name].publish(pt)
                self.pub_disp[name].publish(dv)
                vals.update({f"target_{name}_x_m": float(t["now"][0]), f"target_{name}_y_m": float(t["now"][1]),
                             f"target_{name}_z_m": float(t["now"][2])})
            self.publish_status(stamp_msg, OK, "valid pose", vals, selection=selection)
            self._overlay(o, stamp_msg, left, vals)
        elif o.kind == "pose":
            self.counters["poses_invalid"] += 1
            self.publish_status(stamp_msg, WARN, f"no pose: {o.message}", vals, selection=selection)
            self._overlay(o, stamp_msg, left, vals)                 # says NO POSE: an old outline is never shown
        else:
            level = {"ok": OK, "progress": OK}.get(o.values.get("level"), WARN)
            self.publish_status(stamp_msg, level, o.message, vals, selection=selection)
            if o.values.get("event") == "reference_ready":
                self.get_logger().info(o.message)
                self.overlay_model = None
                ref = self.rt.reference_image()
                if ref is not None:
                    sec, usec = divmod(selection.generation, 1_000_000)
                    snapshot_stamp = Time(sec=sec, nanosec=usec * 1000)
                    self.pub_reference_image.publish(bgr_to_image(ref, snapshot_stamp, self.frame_id))
                    sup = np.isfinite(self.rt.surface.X[..., 2]).astype(np.uint8) * 255
                    m = Image(height=sup.shape[0], width=sup.shape[1], encoding="mono8", is_bigendian=0, step=sup.shape[1],
                              data=sup.tobytes())
                    m.header.stamp, m.header.frame_id = snapshot_stamp, self.frame_id
                    self.pub_reference_support.publish(m)
        if self.log:
            T = "" if o.T is None else " ".join(f"{v:.9g}" for v in o.T[:3].ravel())
            self.log_w.writerow([o.kind, f"{stamp_to_s(stamp_msg):.6f}", frame, o.state, o.reference_id, o.valid, f"{latency:.2f}",
                                 f"{vals['queue_wait_ms']:.2f}", f"{proc * 1000:.2f}", o.message, T,
                                 o.values.get("unique_inlier_landmarks", ""), o.values.get("n_inliers", ""),
                                 o.values.get("sigma_conditional_mm", ""), int(bool(o.values.get("reacq_attempt"))),
                                 int(bool(o.values.get("reacquired"))),
                                 f"{1000 * o.values['reacq_s']:.2f}" if "reacq_s" in o.values else "",
                                 o.values.get("n_learned", ""), o.values.get("in_learned", ""),     # every_pose mode only
                                 f"{1000 * o.values['learned_s']:.2f}" if "learned_s" in o.values else "",
                                 o.values.get("learned_reason", "")])

    def publish_status(self, stamp, level, message, values, *, selection=None):
        arr = DiagnosticArray()
        arr.header.stamp, arr.header.frame_id = stamp, self.frame_id
        st = DiagnosticStatus(level=level, name="liver_rigid_research (EXPERIMENTAL)", message=str(message), hardware_id=self.frame_id)
        selection = selection if selection is not None else self.selection
        values = {**values, "reference_id": selection.reference_id,
                  "calibration_id": self.calibration_id, **selection.values()}
        st.values = [KeyValue(key=str(k), value=(f"{v:.6g}" if isinstance(v, float) else str(v))) for k, v in values.items()]
        arr.status = [st]
        self.pub_status.publish(arr)

    def heartbeat(self):
        now = self.get_clock().now()
        age = None if self.last_input_wall is None else time.monotonic() - self.last_input_wall
        stale = age is None or age > self.stale_after_s
        pose_age = float("nan")
        if self.last_valid is not None and self.last_valid[2] == self.rt.reference_id:
            pose_age = now.nanoseconds / 1e9 - self.last_valid[1]
        vals = {"event": "heartbeat", "state": "stale" if stale else self.rt.state, "tracker_state": self.rt.state,
                "reference_id": self.rt.reference_id, "pose_age_s": pose_age, "input_age_s": float("nan") if age is None else age,
                "queue_len": len(self.queue), "latency_ms_median": float(np.median(self.lat)) if self.lat else float("nan"),
                "calibration_status": self.rt.calibration_status, "pose_rate_hz_setting": self.rt.rc.pose_rate_hz,
                **self._learned_status(), **self.counters, **{f"runtime_{k}": v for k, v in self.rt.counters.items()},
                **{f"selected_{n}": f"{u:.1f} {v:.1f} {z:.5f}" for n, (u, v, z) in self.rt.selections.items()}}
        self.publish_status(now.to_msg(), STALE if stale else OK, "no fresh images" if stale else f"alive ({self.rt.state})", vals)

    def _overlay(self, o, stamp_msg, left, vals):
        if not self.publish_overlay or time.monotonic() - self.last_overlay < self.overlay_period:
            return
        import cv2
        from liver_tracking.visualization.overlay import OutlineModel
        self.last_overlay = time.monotonic()
        rt = self.rt
        if self.overlay_model is None:
            self.overlay_model = OutlineModel(rt.surface, rt.ref_mask_working)
        img = cv2.resize(rt._rectify_left(left), rt.size, interpolation=cv2.INTER_AREA)
        c = self.overlay_model.contour(o.T) if o.valid else None
        if c is not None:
            cv2.drawContours(img, [c], -1, (60, 220, 60), 2, cv2.LINE_AA)
        for name, t in (o.targets if o.valid else {}).items():
            if self.overlay_selected_only and name not in rt.selections:
                continue
            a, b = rt.camera.project(t["reference"][None])[0], rt.camera.project(t["now"][None])[0]
            if np.isfinite(b).all():
                col = TARGET_COLOURS.get(name, OTHER_TARGET_COLOUR)
                cv2.line(img, tuple(int(x) for x in a), tuple(int(x) for x in b), col, 1, cv2.LINE_AA)
                cv2.circle(img, tuple(int(x) for x in b), 6, col, 2, cv2.LINE_AA)
                cv2.putText(img, name, (int(b[0]) + 8, int(b[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        lines = [f"EXPERIMENTAL rigid tracker | reference {o.reference_id} | {o.state}"
                 + ("" if o.valid else f" | NO POSE ({o.message})"),
                 f"unique landmarks {vals.get('unique_inlier_landmarks', '?')} | latency {vals['latency_ms']:.0f} ms | "
                 f"rotation {vals.get('rotation_deg', float('nan')):.1f} deg", rt.calibration_status]
        for k, s in enumerate(lines):
            cv2.putText(img, s, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, s, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self.pub_overlay.publish(bgr_to_image(img, stamp_msg, self.frame_id))

    def _log_proc(self, stamp, action, qlen, paired):
        if self.log:
            self.proc_w.writerow([f"{stamp:.6f}", self.frame_of_stamp.get(round(stamp, 6), -1), action, qlen, int(paired)])

    def shutdown(self):
        self.running = False
        with self.cv:
            self.cv.notify_all()
        self.worker.join(timeout=30)
        if self.log:
            with open(os.path.join(os.path.dirname(self.log.name), "run_summary.json"), "w") as f:   # end-of-run counters
                json.dump({"node": self.counters, "runtime": self.rt.counters, **self._learned_status()}, f, indent=1, default=str)
            self.log.close()
            self.proc_log.close()
            self.frames_log.close()


def main(args=None):
    rclpy.init(args=args)
    node = RigidTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
