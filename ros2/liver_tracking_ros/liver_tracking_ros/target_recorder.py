"""Records controller-facing target messages (std_msgs/String) with their RECEIPT time on this
node's clock, one JSON line each: {"recv_s", "topic", "data"}. Input for the offline controller
harness (python -m evaluation.controller.controller_harness --messages). Subscribes only; publishes nothing.

  ros2 run liver_tracking_ros target_recorder --ros-args -p out:=outputs/integration/<run>/targets.jsonl \\
      -p topics:="['/liver_tracking/target']"
"""

import json
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class TargetRecorder(Node):
    def __init__(self):
        super().__init__("liver_target_recorder")
        topics = self.declare_parameter("topics", ["/liver_tracking/target"]).value
        out = self.declare_parameter("out", "outputs/targets.jsonl").value
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        self.f = open(out, "w")
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        for t in topics:
            self.create_subscription(String, t, lambda m, t=t: self.on_msg(t, m), qos)

    def on_msg(self, topic, msg):
        self.f.write(json.dumps({"recv_s": self.get_clock().now().nanoseconds * 1e-9, "topic": topic, "data": msg.data}) + "\n")
        self.f.flush()


def main(args=None):
    rclpy.init(args=args)
    node = TargetRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.f.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
