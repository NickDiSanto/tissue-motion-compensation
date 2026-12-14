"""Interactive anatomical target selection for the rigid tracker (operator tool; never moves a robot).

    ros2 run liver_tracking_rigid target_selector [--ros-args -p display_scale:=0.8 -p snapshot:=<png> -p headless:=true]
        [-p targets:=tool_1]  (one instrument; default tool_1,tool_2)  [-p labels:=KUKA]  (display text only)

Shows the rigid tracker's reference image (click here) next to its live overlay (start the tracker
with publish_overlay:=true). Keys: 1 / 2 choose whether the next click defines tool_1 (PSM1) or tool_2
(PSM2) (only 1 with targets:=tool_1); c captures a new reference, r resets; A arms the target bridge, D disarms it; q quits
(letter keys in either case: a / A, d / D, ...).
Logic and drawing: liver_tracking/targeting/selector.py. A click is published on
/liver_rigid_research/select_target; the tracker confirms or refuses it in its status, and only
confirmed targets are drawn. The bridge (two_tools config, anchor_from_target tool_1 / tool_2) takes
the targets the tracker publishes when it is ARMED; selecting again later needs a re-arm.
"""

import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from builtin_interfaces.msg import Time

from liver_tracking.targeting.revisions import SelectionRevision
from liver_tracking_ros.ros_util import image_to_bgr, import_core, stamp_key

TRACKER = "/liver_rigid_research"
BRIDGE = "/liver_target_bridge"
WINDOW = "liver target selection (anatomical targets; no robot motion)"


class TargetSelector(Node):
    def __init__(self):
        super().__init__("liver_target_selector")
        import_core(self.declare_parameter("repo_root", "").value)
        from liver_tracking.targeting.selector import SelectorModel
        # the session's target names: must be the bridge's (configs/integration/target_bridge*.yaml); one name =
        # one instrument. labels are display text only (default PSM1 / PSM2 for tool_1 / tool_2).
        names = [n.strip() for n in str(self.declare_parameter("targets", "tool_1,tool_2").value).split(",") if n.strip()]
        labels = [n.strip() for n in str(self.declare_parameter("labels", "").value).split(",") if n.strip()]
        if labels and len(labels) != len(names):
            raise SystemExit(f"target_selector: {len(labels)} labels for {len(names)} targets")
        self.model = SelectorModel(scale=float(self.declare_parameter("display_scale", 0.8).value),
                                   targets=tuple(names), labels=dict(zip(names, labels)))
        self.get_logger().info(f"targets {list(self.model.targets)} (labels {self.model.labels})")
        self.snapshot = str(self.declare_parameter("snapshot", "").value)       # write the display here (tests, docs)
        # headless: no window (no display needed); only the snapshot file is written, e.g. to check a remote setup
        self.headless = str(self.declare_parameter("headless", False).value).lower() in ("true", "1")
        self.lock = threading.Lock()
        self.reference, self.overlay = None, None
        self.selection_revision = None
        self.reference_snapshot = self.support_snapshot = None
        self.displayed_generation = None
        self.pending_reference_generation = None
        self.last_request_ns = 0
        self.pending_requests = {}
        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Image, f"{TRACKER}/reference_image", self.on_reference, latched)
        self.create_subscription(Image, f"{TRACKER}/reference_support", self.on_support, latched)
        self.create_subscription(Image, f"{TRACKER}/overlay", self.on_overlay, 2)
        self.create_subscription(DiagnosticArray, f"{TRACKER}/status", self.on_tracker, 50)
        self.create_subscription(DiagnosticArray, f"{BRIDGE}/status", self.on_bridge, 10)
        self.pub_select = self.create_publisher(PointStamped, f"{TRACKER}/select_target", 10)
        self.trigger_clients = {"capture_reference": self.create_client(Trigger, f"{TRACKER}/capture_reference"),
                         "reset": self.create_client(Trigger, f"{TRACKER}/reset"),
                         "arm_bridge": self.create_client(Trigger, f"{BRIDGE}/arm"),
                         "disarm_bridge": self.create_client(Trigger, f"{BRIDGE}/disarm")}

    # ------------------------------------------------------------ ROS inputs
    def _sync_reference(self):
        revision = self.selection_revision
        if revision is None or revision.reference_id is None or self.reference_snapshot is None:
            return
        generation, image = self.reference_snapshot
        if generation != revision.generation:
            return
        if self.reference is not image:
            self.reference = image
            self.model.reference_id = None
            self.model.new_reference(revision.reference_id, (image.shape[1], image.shape[0]))
        if self.pending_reference_generation is not None and generation > self.pending_reference_generation:
            self.pending_reference_generation = None
        if self.support_snapshot is not None:
            support_generation, support = self.support_snapshot
            if support_generation == generation and support.shape == image.shape[:2]:
                self.model.set_support(support)

    def on_reference(self, msg: Image):
        generation = stamp_key(msg.header.stamp) // 1000
        img = image_to_bgr(msg)
        with self.lock:
            if self.reference_snapshot is None or generation >= self.reference_snapshot[0]:
                self.reference_snapshot = generation, img
                self._sync_reference()

    def on_support(self, msg: Image):
        generation = stamp_key(msg.header.stamp) // 1000
        sup = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width) > 0
        with self.lock:
            if self.support_snapshot is None or generation >= self.support_snapshot[0]:
                self.support_snapshot = generation, sup
                self._sync_reference()

    def on_overlay(self, msg: Image):
        with self.lock:
            self.overlay = image_to_bgr(msg)
            self.model.overlay_received(time.monotonic())

    def on_tracker(self, msg: DiagnosticArray):
        for st in msg.status:
            values = {kv.key: kv.value for kv in st.values}
            values["message"] = st.message
            values["level"] = {0: "OK", 1: "WARN", 2: "ERROR", 3: "STALE"}.get(int.from_bytes(bytes(st.level), "little") if
                                                                              isinstance(st.level, (bytes, bytearray)) else int(st.level), "")
            with self.lock:
                revision = SelectionRevision.from_values(values)
                current = self.selection_revision
                if revision is None or (current is not None and revision.generation < current.generation):
                    continue
                if current is None or revision.generation > current.generation:
                    self.reference = None
                    self.model.reference_size = None
                    self.model.support = None
                    self.pending_requests.clear()
                if current is None or revision.order >= current.order:
                    self.selection_revision = revision
                    self._sync_reference()
                event = values.get("event")
                if event in ("target_selected", "target_selection_refused"):
                    name = values.get("target")
                    if self.pending_requests.get(name) != values.get("selection_request_ns"):
                        continue
                    self.pending_requests.pop(name, None)
                elif revision != self.selection_revision:
                    continue
                self.model.tracker_status(values, time.monotonic())

    def on_bridge(self, msg: DiagnosticArray):
        for st in msg.status:
            with self.lock:
                self.model.bridge_status({kv.key: kv.value for kv in st.values}, time.monotonic())

    # ------------------------------------------------------------ operator inputs
    def click(self, x: float, y: float) -> None:
        with self.lock:
            revision = self.selection_revision
            if (revision is None or self.reference is None
                    or self.displayed_generation != revision.generation):
                self.model.message = "wait for the current reference to appear"
                return
            request = self.model.click(x, y)
            if request is None:
                return
            name, u, v = request
            self.last_request_ns = max(time.time_ns(), self.last_request_ns + 1)
            sec, nanosec = divmod(self.last_request_ns, 1_000_000_000)
            msg = PointStamped()
            msg.header.stamp, msg.header.frame_id = Time(sec=sec, nanosec=nanosec), name
            msg.point.x, msg.point.y, msg.point.z = float(u), float(v), float(revision.generation)
            self.pending_requests[name] = str(self.last_request_ns)
            self.pub_select.publish(msg)

    def call(self, action: str):
        with self.lock:
            if action == "arm_bridge" and (self.reference is None or self.pending_requests
                                           or self.pending_reference_generation is not None):
                self.model.message = "wait for the current reference and pending selections before arming"
                return
        cli = self.trigger_clients[action]
        if not cli.service_is_ready():
            with self.lock:
                self.model.message = f"{action}: service {cli.srv_name} not available"
            return
        with self.lock:
            if action in ("reset", "capture_reference"):
                self.pending_reference_generation = self.selection_revision.generation if self.selection_revision else 0
        fut = cli.call_async(Trigger.Request())

        def done(f, action=action):
            r = f.result()
            with self.lock:
                if action in ("reset", "capture_reference") and (r is None or not r.success):
                    self.pending_reference_generation = None
                self.model.message = f"{action}: {'OK' if r and r.success else 'REFUSED'} - {r.message if r else 'no answer'}"
        with self.lock:
            self.model.message = f"{action}: requested"
        fut.add_done_callback(done)

    def frame(self) -> np.ndarray:
        with self.lock:
            self.displayed_generation = self.selection_revision.generation if self.reference is not None else None
            return self.model.compose(self.reference, self.overlay, time.monotonic())


def main(args=None):
    import cv2
    rclpy.init(args=args)
    node = TargetSelector()
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    def spin():
        try:
            ex.spin()
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
    threading.Thread(target=spin, daemon=True).start()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            node.click(x, y)
    if not node.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while rclpy.ok():
            img = node.frame()
            if node.snapshot:
                cv2.imwrite(node.snapshot, img)
            if node.headless:
                time.sleep(0.2)
                continue
            cv2.imshow(WINDOW, img)
            k = cv2.waitKey(50)
            if k < 0:
                continue
            with node.lock:
                action = node.model.key(chr(k & 0xFF))
            if action == "quit":
                break
            if action:
                node.call(action)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.headless:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
