"""Offline robot-state contract for adapter development; deliberately no robot I/O.
A future platform adapter must supply calibrated, timestamped measurements and its
own independent kinematic and safety validation. These snapshots are not commands.
"""
from dataclasses import dataclass
import numpy as np
from liver_tracking.control.core import rigid

@dataclass(frozen=True)
class FeedbackSnapshot:
    base_frame: str
    stamp_s: float
    tool_in_base: object
    world_from_base: object

    @classmethod
    def from_dict(cls, data):
        frame = data['base_frame']
        stamp = float(data['stamp_s'])
        if not isinstance(frame, str) or not frame or not np.isfinite(stamp) or stamp <= 0:
            raise ValueError('Invalid feedback frame or acquisition stamp')
        return cls(frame, stamp, rigid(data['tool_in_base']).copy(),
                   rigid(data['world_from_base']).copy())

    def measured(self):
        return self.tool_in_base.copy(), self.stamp_s

    def base_world(self):
        return self.world_from_base.copy()

    def candidate_joints(self, position):
        raise ValueError('No verified robot-specific IK in offline feedback contract')

    def send_position(self, position):
        raise ValueError('Offline feedback contract: actuation disabled')
