"""Single-arm AMBF-only command handoff; no physical robot transport.

The default path remains read-only. This gate is not a hardware safety case.
A reviewed simulator setup and independent watchdog are external prerequisites.
"""
import numpy as np
from liver_tracking.control.core import xyz


def check_sim_profile(cfg, arm, source):
    p = cfg.get('simulation_execution', {})
    required = ('isolated_ambf_confirmed', 'single_command_owner_confirmed',
                'independent_watchdog_confirmed', 'workspace_reviewed')
    if arm != 'psm1' or source != 'vision':
        raise ValueError('simulation execution restricted to single PSM1 vision run')
    if cfg.get('calibration_confirmed') is not True:
        raise ValueError('simulation execution requires reviewed calibration')
    if not isinstance(p, dict) or any(p.get(k) is not True for k in required):
        raise ValueError('simulation execution profile incomplete; consult AMBF owner')
    try:
        joint_step = np.asarray(p['max_joint_step_native'], float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('reviewed six-axis simulator joint step bounds required') from exc
    if joint_step.shape != (6,) or not np.isfinite(joint_step).all() or np.any(joint_step <= 0):
        raise ValueError('reviewed six-axis simulator joint step bounds required')
    # No automatic promotion of offline tuning settings to simulator execution.
    for name, cap in (('max_speed', .003), ('max_step', .00003), ('max_lead', .0002),
                      ('jump_limit', .015), ('max_allowed_tracking_error_m', .04),
                      ('workspace_radius_about_start_m', .04)):
        if not np.isfinite(float(cfg[name])) or not 0 < float(cfg[name]) <= cap:
            raise ValueError('simulation execution exceeds original reviewed-for-comparison cap: ' + name)
    return joint_step.copy()


class SimExecution:
    """Consumes the exact bounded absolute proposal, never accumulates XYZ deltas.

    Backend must implement simulator-specific send and hold; no ROS robot
    command publishers are created here. Stale feedback causes a latched stop.
    """
    def __init__(self, backend, settings):
        self.backend = backend
        self.s = settings
        self.last_seq = -1
        self.run_id = None
        self.fault = None
        self.last_time = None
        self.sent = 0
        self.holds = 0

    def stop(self, reason, now, latch=False):
        if latch and self.fault is None:
            self.fault = reason
        try:
            self.backend.sim_hold(now, self.s)
            self.holds += 1
        except Exception as exc:
            self.fault = self.fault or ('sim hold failed: ' + str(exc))
        return 'BLOCKED: ' + (self.fault or reason)

    def tick(self, action, now, dt):
        if self.fault:
            return self.stop(self.fault, now, True)
        try:
            if not np.isfinite(now) or not np.isfinite(dt) or not 0 < dt <= .05:
                return self.stop('invalid tick', now, True)
            if self.last_time is not None and now <= self.last_time:
                return self.stop('clock not advancing', now, True)
            self.last_time = now
            if (action.get('schema') != 'liver_displacement/v1' or action.get('frame_id') != 'psm1_base'
                    or action.get('units') != 'm' or action.get('simulation_only') is not True
                    or action.get('motion_authorized') is not False):
                return self.stop('invalid simulator proposal contract', now, True)
            rid, seq = action['run_id'], action['seq']
            if not isinstance(rid, str) or not rid or type(seq) is not int or seq <= self.last_seq:
                return self.stop('invalid/repeated proposal sequence', now, True)
            if self.run_id is not None and rid != self.run_id:
                return self.stop('run identity changed', now, True)
            self.run_id, self.last_seq = rid, seq
            if action['state'] == 'FAULT':
                return self.stop('controller FAULT', now, True)
            if action['state'] != 'FOLLOW' or action['valid'] is not True:
                return self.stop('no valid FOLLOW proposal', now)
            if action.get('ik_verdict') != 'IK_CHECK_PASSED':
                return self.stop('IK not verified', now)
            if not (float(action['stamp_s']) <= now < float(action['expires_at_s'])):
                return self.stop('expired proposal', now)
            for key, age_limit in (('pose_stamp_s', self.s.max_pose_age), ('target_stamp_s', self.s.max_age)):
                age = now - float(action[key])
                if not -self.s.future_tolerance <= age <= age_limit:
                    return self.stop('stale proposal evidence', now)
            ref, pos, delta = [xyz(action[k]) for k in ('reference_position_m', 'proposed_position_m', 'displacement_m')]
            if not np.allclose(ref+delta, pos, atol=1e-12, rtol=0):
                return self.stop('inconsistent proposal', now, True)
            pose, stamp = self.backend.measured()
            measured = xyz(pose[:3,3])
            if not np.isfinite(stamp) or not -self.s.future_tolerance <= now-stamp <= self.s.max_pose_age:
                return self.stop('stale simulator feedback', now, True)
            # Never reinterpret measured-relative deltas against a newer pose.
            if np.linalg.norm(ref-measured) > 1e-6:
                return self.stop('reference pose changed; wait for next tick', now)
            if any(np.any(v < self.s.lower) or np.any(v > self.s.upper) for v in (ref, pos, measured)):
                return self.stop('outside simulator workspace', now, True)
            budget = min(self.s.max_step, self.s.max_speed*dt, self.s.max_lead)
            if max(np.linalg.norm(delta), np.linalg.norm(pos-measured)) > budget + 1e-12:
                return self.stop('simulator step/speed bound exceeded', now, True)
            self.backend.sim_send_position(pos, now, self.s)
            self.sent += 1
            return 'SIM_SENT'
        except Exception as exc:
            return self.stop('simulator execution error: ' + str(exc), now, True)
