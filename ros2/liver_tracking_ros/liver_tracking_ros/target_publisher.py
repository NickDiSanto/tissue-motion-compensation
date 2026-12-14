"""Import this from Nick's existing ROS2 reconstruction/tracking node.
Original acquisition stamp is REQUIRED. No depth estimator or tracker is replaced.
"""

import json

import numpy as np

from liver_tracking.control.core import Target, xyz
from .publication_timing import PublicationLog


class PerceptionTargetPublisher:
    def __init__(
        self, node, topic="/liver_tracking/target", *, timing_csv=None, clock_id=None
    ):
        from std_msgs.msg import String

        self.message_type = String
        self.pub = node.create_publisher(String, topic, 1)
        self.seq = 0
        self.node = node
        self.timing = (
            PublicationLog(timing_csv, clock_id) if timing_csv is not None else None
        )

    def close(self):
        if self.timing is not None:
            self.timing.close()

    def publish(
        self, position_m, acquisition_stamp, frame_id, target_id, valid, confidence
    ):
        # acquisition_stamp is the original sensor_msgs Image header.stamp,
        # not a freshly generated publication timestamp.
        if not isinstance(valid, (bool, np.bool_)):
            raise ValueError("Pass the boolean result of the perception quality checks")
        data = dict(
            schema="liver_target/v1",
            units="m",
            stamp={"sec": acquisition_stamp.sec, "nanosec": acquisition_stamp.nanosec},
            position=xyz(position_m).tolist() if valid else [0.0, 0.0, 0.0],
            frame_id=frame_id,
            target_id=target_id,
            seq=self.seq,
            valid=bool(valid),
            confidence=float(confidence),
            source="vision",
        )
        Target.from_json(data)
        text = json.dumps(data, allow_nan=False)
        message = self.message_type(data=text)
        if self.timing is not None:
            before_ns = self.node.get_clock().now().nanoseconds
        self.pub.publish(message)
        self.seq += 1
        if self.timing is not None:
            after_ns = self.node.get_clock().now().nanoseconds
            self.timing.append(data, before_ns, after_ns)
