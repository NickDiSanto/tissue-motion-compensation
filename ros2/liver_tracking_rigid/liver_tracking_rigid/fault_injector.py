"""Relay stereo image topics with controlled delivery faults (research test tool).

Sits between a replay and the rigid tracker:
  in_left/in_right -> out_left/out_right, with (all times from the first left image):
  gap_start_s, gap_s        no images at all in [gap_start_s, gap_start_s + gap_s)
  drop_right_prob           drop this share of right images (seeded)
  drop_left_prob            drop this share of left images (seeded)
  duplicate_every           re-send every N-th left image (same stamp) right after itself
  swap_every                send every N-th left image AFTER the next one (out of order)
  stop_after_s              stop forwarding altogether (input cessation)
Never used with production topics (out topics default to /liver_rigid_research/in/*).
"""

import random
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class FaultInjector(Node):
    def __init__(self):
        super().__init__("rigid_fault_injector")
        from rcl_interfaces.msg import ParameterDescriptor
        loose = ParameterDescriptor(dynamic_typing=True)
        p = lambda name, default: self.declare_parameter(name, default, loose)  # noqa: E731
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
        self.cfg = {k: p(k, d).value for k, d in (("gap_start_s", -1.0), ("gap_s", 0.0), ("drop_right_prob", 0.0),
                                                  ("drop_left_prob", 0.0), ("duplicate_every", 0), ("swap_every", 0),
                                                  ("stop_after_s", -1.0))}
        out_l = p("out_left", "/liver_rigid_research/in/left").value
        out_r = p("out_right", "/liver_rigid_research/in/right").value
        assert not out_l.startswith("/liver_perception") and not out_r.startswith("/liver_perception")
        self.pub_l = self.create_publisher(Image, out_l, qos)
        self.pub_r = self.create_publisher(Image, out_r, qos)
        self.create_subscription(Image, p("in_left", "/stereo/left/image_raw").value, self.on_left, qos)
        self.create_subscription(Image, p("in_right", "/stereo/right/image_raw").value, self.on_right, qos)
        self.rng = random.Random(int(p("seed", 0).value))
        self.cfg = {k: float(v) if k.endswith(("_s", "_prob")) else int(v) for k, v in self.cfg.items()}
        self.t0, self.n, self.held = None, 0, None
        self.counts = {"left_in": 0, "left_out": 0, "right_in": 0, "right_out": 0, "gap": 0, "dropped_left": 0,
                       "dropped_right": 0, "duplicated": 0, "swapped": 0, "stopped": 0}
        self.get_logger().info(f"fault injector: {self.cfg} -> {out_l}, {out_r}")

    def _blocked(self) -> str | None:
        if self.t0 is None:
            return None
        t = time.monotonic() - self.t0
        c = self.cfg
        if c["stop_after_s"] >= 0 and t >= c["stop_after_s"]:
            return "stopped"
        if c["gap_start_s"] >= 0 and c["gap_start_s"] <= t < c["gap_start_s"] + c["gap_s"]:
            return "gap"
        return None

    def on_left(self, msg):
        self.counts["left_in"] += 1
        if self.t0 is None:
            self.t0 = time.monotonic()
        b = self._blocked()
        if b:
            self.counts[b] += 1
            return
        if self.rng.random() < self.cfg["drop_left_prob"]:
            self.counts["dropped_left"] += 1
            return
        self.n += 1
        if self.cfg["swap_every"] and self.n % self.cfg["swap_every"] == 0 and self.held is None:
            self.held = msg                                   # sent after the next image
            self.counts["swapped"] += 1
            return
        self.pub_l.publish(msg)
        self.counts["left_out"] += 1
        if self.held is not None:
            self.pub_l.publish(self.held)
            self.held = None
            self.counts["left_out"] += 1
        if self.cfg["duplicate_every"] and self.n % self.cfg["duplicate_every"] == 0:
            self.pub_l.publish(msg)
            self.counts["duplicated"] += 1

    def on_right(self, msg):
        self.counts["right_in"] += 1
        if self._blocked() or self.rng.random() < self.cfg["drop_right_prob"]:
            self.counts["dropped_right"] += 1
            return
        self.pub_r.publish(msg)
        self.counts["right_out"] += 1


def main(args=None):
    rclpy.init(args=args)
    node = FaultInjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"fault injector counts: {node.counts}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
