"""The robot surface the controller actually uses, written down once.

AmbfRobot (simulation), FeedbackSnapshot (offline) and KukaPreviewAdapter all
provide this. Every pose is a 4x4 homogeneous transform in SI metres, and every
stamp is the ACQUISITION time on the controller's common clock (seconds), not
the time the message was received.
"""
from typing import Protocol, Tuple, runtime_checkable

import numpy as np


@runtime_checkable
class RobotAdapter(Protocol):
    def measured(self) -> Tuple[np.ndarray, float]:
        """(tool pose in the robot base frame, acquisition stamp)."""

    def base_world(self) -> np.ndarray:
        """Pose of the robot base in the common world frame."""

    def candidate_joints(self, position) -> np.ndarray:
        """Preview IK for a base-frame tool position, or raise ValueError."""

    def send_position(self, position) -> None:
        """Actuation. Every adapter in this package raises: preview only."""


REQUIRED = ("measured", "base_world", "candidate_joints", "send_position")


def check_adapter(obj):
    missing = [m for m in REQUIRED if not callable(getattr(obj, m, None))]
    if missing:
        raise TypeError("Robot adapter missing: " + ", ".join(missing))
    return obj
