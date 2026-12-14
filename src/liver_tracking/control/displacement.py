"""Simulation-only, measured-relative Cartesian action proposals."""
import numpy as np
from liver_tracking.control.core import xyz

TOPIC = '/liver_control/displacement'


def displacement_message(decision, tool, pose_stamp, now, dt, settings,
                         arm, run_id, sequence, target, ik_verdict):
    """Convert a FOLLOW setpoint into one bounded, measured-relative XYZ proposal.

    This is not an incremental setpoint stream: never accumulate these vectors.
    A consumer must independently validate and authorize any simulated motion.
    """
    msg = dict(schema='liver_displacement/v1', frame_id=arm + '_base',
               units='m', run_id=run_id, seq=sequence, stamp_s=float(now),
               pose_stamp_s=float(pose_stamp) if np.isfinite(pose_stamp) else None,
               target_seq=target.seq if target is not None else None,
               target_id=target.target_id if target is not None else None,
               target_stamp_s=float(target.stamp) if target is not None and np.isfinite(target.stamp) else None,
               state=decision.state, reason=decision.reason, valid=False,
               simulation_only=True, motion_authorized=False,
               displacement_m=[0.0, 0.0, 0.0], reference_position_m=None,
               proposed_position_m=None, expires_at_s=None, ik_verdict=ik_verdict)
    if decision.state != 'FOLLOW' or decision.command is None:
        return msg
    if ik_verdict != 'IK_CHECK_PASSED':
        msg['reason'] = 'candidate IK not verified: ' + ik_verdict
        return msg
    if (not np.isfinite(now) or not np.isfinite(pose_stamp) or not np.isfinite(dt)
            or not 0 < dt <= 0.05 or target is None or not target.valid
            or not settings.min_confidence <= target.confidence <= 1
            or not -settings.future_tolerance <= now - target.stamp <= settings.max_age
            or not -settings.future_tolerance <= now - pose_stamp <= settings.max_pose_age):
        msg['reason'] = 'invalid or stale displacement evidence'
        return msg
    try:
        reference = xyz(tool)
        setpoint = xyz(decision.command)
    except ValueError:
        msg['reason'] = 'invalid Cartesian position'
        return msg
    lower, upper = xyz(settings.lower), xyz(settings.upper)
    if np.any(reference < lower) or np.any(reference > upper) or np.any(setpoint < lower) or np.any(setpoint > upper):
        msg['reason'] = 'position outside configured workspace'
        return msg
    residual = setpoint - reference
    norm = float(np.linalg.norm(residual))
    if norm > settings.max_lead + 1e-12:
        msg['reason'] = 'setpoint lead exceeds configured limit'
        return msg
    budget = min(settings.max_step, settings.max_speed * dt)
    delta = residual * (min(1.0, budget / norm) if norm else 0.0)
    expiry = min(now + 0.05, pose_stamp + settings.max_pose_age,
                 target.stamp + settings.max_age)
    if expiry <= now:
        msg['reason'] = 'displacement evidence expired'
        return msg
    msg.update(valid=True, displacement_m=delta.tolist(),
               reference_position_m=reference.tolist(),
               proposed_position_m=(reference + delta).tolist(),
               expires_at_s=float(expiry))
    return msg
