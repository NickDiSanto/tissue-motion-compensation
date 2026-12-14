"""Simulation-only command proposal gate. NOT a safety-rated motion controller.
No actuation API. Geometry callbacks must evaluate the same robot and scene.
Missing or stale evidence denies permission. Every denial latches until restart.
"""
from dataclasses import dataclass
import numpy as np


def vector(x, n):
    a = np.asarray(x, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError('invalid vector')
    return a


@dataclass(frozen=True)
class Limits:
    model: str
    joint_types: tuple  # R radians, P meters; no wrapping/shortest-path assumption
    lower: tuple
    upper: tuple
    velocity: tuple
    acceleration: tuple
    jerk: tuple
    effort: tuple  # Nm (R), N (P)
    joint_margin: tuple
    workspace_lower: tuple
    workspace_upper: tuple
    cartesian_speed: float
    cartesian_step: float
    min_sigma: float  # dimensionless normalized full-task Jacobian
    clearance: float  # m, each distance includes instrument/link radii
    max_rcm_error: float  # m; only for RCM systems
    rcm_required: bool
    max_force: float  # N
    max_torque: float  # Nm
    max_age: float
    max_dt: float
    path_intervals: int
    characteristic_length: float  # m for twist and prismatic scaling
    scope: str = 'synthetic_offline_only'

    def validate(self):
        n = len(self.joint_types)
        if not self.model or n < 6 or not all(t in ('R','P') for t in self.joint_types):
            raise ValueError('invalid model/joint types')
        if self.scope not in ('synthetic_offline_only', 'reviewed_simulation_only'):
            raise ValueError('unsupported profile scope')
        if type(self.rcm_required) is not bool:
            raise ValueError('RCM applicability must be explicit')
        lo, hi = vector(self.lower,n), vector(self.upper,n)
        margin = vector(self.joint_margin,n)
        if np.any(margin < 0) or np.any(lo+margin >= hi-margin):
            raise ValueError('invalid joint bounds/margins')
        for name in ('velocity','acceleration','jerk','effort'):
            if np.any(vector(getattr(self,name),n) <= 0):
                raise ValueError('invalid '+name)
        if np.any(vector(self.workspace_lower,3) >= vector(self.workspace_upper,3)):
            raise ValueError('invalid workspace')
        for name in ('cartesian_speed','cartesian_step','min_sigma','clearance','max_rcm_error','max_force','max_torque','max_age','max_dt','characteristic_length'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError('invalid '+name)
        if type(self.path_intervals) is not int or not 2 <= self.path_intervals <= 1000:
            raise ValueError('invalid path sampling')
        return n


@dataclass(frozen=True)
class Feedback:
    model: str
    stamp: float  # acquisition time, not message arrival time
    q: object
    velocity: object
    acceleration: object
    jerk: object
    effort: object
    force: object
    torque: object
    interlock_ok: bool
    estop_clear: bool
    comms_ok: bool
    scene_stamp: float


@dataclass(frozen=True)
class Geometry:
    tip: object
    jacobian: object  # 6 x n, linear m/s rows then angular rad/s rows
    self_clearance: float  # signed separation in m
    tissue_clearance: float
    environment_clearance: float
    rcm_error: object  # m, from actual shaft axis to independently calibrated pivot


@dataclass(frozen=True)
class Verdict:
    permitted: bool
    reason: str
    samples_checked: int = 0


class SafetyGate:
    def __init__(self, limits, expected_model):
        self.limits = limits
        self.expected_model = expected_model
        self.fault = None

    def deny(self, reason, count=0):
        self.fault = self.fault or reason
        return Verdict(False,self.fault,count)

    def evaluate(self, q_candidate, target_position, feedback, geometry, now, dt):
        if self.fault:
            return Verdict(False,self.fault)
        count = 0
        try:
            p = self.limits
            if p is None:
                return self.deny('MODEL_PROFILE_MISSING')
            n = p.validate()
            if p.model != self.expected_model or feedback is None or feedback.model != p.model:
                return self.deny('MODEL_OR_FEEDBACK_MISMATCH')
            if not np.isfinite(now) or not np.isfinite(dt) or not 0 < dt <= p.max_dt:
                return self.deny('WATCHDOG_TIMESTEP')
            if not np.isfinite(feedback.stamp) or not 0 <= now-feedback.stamp <= p.max_age:
                return self.deny('STALE_JOINT_FEEDBACK')
            if not np.isfinite(feedback.scene_stamp) or not 0 <= now-feedback.scene_stamp <= p.max_age:
                return self.deny('STALE_SCENE')
            if feedback.estop_clear is not True:
                return self.deny('ESTOP_OR_UNKNOWN')
            if feedback.interlock_ok is not True:
                return self.deny('INTERLOCK_OR_UNKNOWN')
            if feedback.comms_ok is not True:
                return self.deny('COMMUNICATION_OR_UNKNOWN')
            q0, q1 = vector(feedback.q,n), vector(q_candidate,n)
            v0, a0, j0 = (vector(x,n) for x in (feedback.velocity,feedback.acceleration,feedback.jerk))
            tau = vector(feedback.effort,n)
            target = vector(target_position,3)
            lo = vector(p.lower,n)+vector(p.joint_margin,n)
            hi = vector(p.upper,n)-vector(p.joint_margin,n)
            if np.any(q0<lo) or np.any(q0>hi) or np.any(q1<lo) or np.any(q1>hi):
                return self.deny('JOINT_POSITION')
            v1 = (q1-q0)/dt
            a1 = (v1-v0)/dt
            j1 = (a1-a0)/dt
            for old,new,limit,reason in ((v0,v1,p.velocity,'JOINT_VELOCITY'),(a0,a1,p.acceleration,'JOINT_ACCELERATION'),(j0,j1,p.jerk,'JOINT_JERK')):
                if np.any(np.abs(old)>limit) or np.any(np.abs(new)>limit):
                    return self.deny(reason)
            if np.any(np.abs(tau)>p.effort):
                return self.deny('JOINT_EFFORT')
            if np.linalg.norm(vector(feedback.force,3))>p.max_force:
                return self.deny('TOOL_FORCE')
            if np.linalg.norm(vector(feedback.torque,3))>p.max_torque:
                return self.deny('TOOL_TORQUE')
            if not callable(geometry):
                return self.deny('GEOMETRY_UNAVAILABLE')
            L = p.characteristic_length
            # Transform twist and joint rates to dimensionless quantities before SVD.
            left = np.diag([1/L]*3+[1.]*3)
            right = np.diag([L if t=='P' else 1. for t in p.joint_types])
            origin = previous = None
            sample_dt = dt/p.path_intervals
            for i in range(p.path_intervals+1):
                q = q0+(q1-q0)*(i/p.path_intervals)
                g = geometry(q.copy())
                count += 1
                tip = vector(g.tip,3)
                J = np.asarray(g.jacobian,float)
                if J.shape != (6,n) or not np.isfinite(J).all():
                    return self.deny('INVALID_JACOBIAN',count)
                if np.linalg.svd(left@J@right,compute_uv=False)[-1] < p.min_sigma:
                    return self.deny('SINGULARITY',count)
                if np.any(tip<p.workspace_lower) or np.any(tip>p.workspace_upper):
                    return self.deny('CARTESIAN_WORKSPACE',count)
                for dist,reason in ((g.self_clearance,'SELF_COLLISION'),(g.tissue_clearance,'TISSUE_COLLISION'),(g.environment_clearance,'ENVIRONMENT_COLLISION')):
                    if not np.isfinite(dist) or dist < p.clearance:
                        return self.deny(reason,count)
                if p.rcm_required and (g.rcm_error is None or not np.isfinite(g.rcm_error) or not 0 <= g.rcm_error <= p.max_rcm_error):
                    return self.deny('RCM_ERROR_OR_UNKNOWN',count)
                if origin is None:
                    origin=tip.copy()
                if np.linalg.norm(tip-origin)>p.cartesian_step+1e-12:
                    return self.deny('CARTESIAN_STEP',count)
                if previous is not None and np.linalg.norm(tip-previous)>p.cartesian_speed*sample_dt+1e-12:
                    return self.deny('CARTESIAN_SPEED',count)
                previous=tip.copy()
            if np.linalg.norm(previous-target)>1e-6:
                return self.deny('IK_ENDPOINT_MISMATCH',count)
            return Verdict(True,'OFFLINE_PROPOSAL_PERMITTED',count)
        except Exception:
            # Do not swallow interrupts/system exit; no command is emitted here.
            return self.deny('INVALID_OR_MISSING_EVIDENCE',count)
