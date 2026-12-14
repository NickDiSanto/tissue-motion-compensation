"""Read-only target initialization; no robot commands or mesh dependency."""
import numpy as np
from liver_tracking.control.core import rigid, transform, xyz


def initialize_target(target, tool, pose_stamp, now, world_from_input,
                      base_from_world, settings, max_offset):
    """Return target and preserved offset in robot base, or reject evidence."""
    settings.check()
    if target is None or target.source != 'vision' or not target.valid:
        raise ValueError('waiting for valid vision target')
    if not np.isfinite(now) or not np.isfinite(pose_stamp) or not (
        -settings.future_tolerance <= now - pose_stamp <= settings.max_pose_age
    ):
        raise ValueError('stale tool pose')
    if not np.isfinite(target.stamp) or not (
        -settings.future_tolerance <= now - target.stamp <= settings.max_age
    ):
        raise ValueError('stale/future vision target')
    if not np.isfinite(target.confidence) or not settings.min_confidence <= target.confidence <= 1:
        raise ValueError('low confidence target')
    p = transform(rigid(base_from_world), transform(world_from_input, target.position))
    offset = xyz(tool) - p
    if not np.isfinite(max_offset) or max_offset <= 0:
        raise ValueError('invalid initial offset limit')
    if np.linalg.norm(offset) > max_offset:
        raise ValueError('initial tool-to-target distance exceeds configured limit')
    return p, offset


def preview_message(decision, arm, source, safety_verdict, cell_verdict, ik_verdict):
    """A visualization proposal, never a robot movement request."""
    return dict(schema='liver_preview/v1', state=decision.state,
                reason=decision.reason, frame_id=arm + '_base', source=source,
                units='m', commands_enabled=False, motion_authorized=False,
                preview_only=True, safety_verdict=safety_verdict,
                kuka_cell_verdict=cell_verdict, ik_verdict=ik_verdict,
                position_m=decision.command.tolist() if decision.command is not None else None)
