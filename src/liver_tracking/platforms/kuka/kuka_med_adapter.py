"""LBR Med 14 R820 read-only state adapter. No driver, IK or actuation.

Input must be normalized by the lab's reviewed state provider, not inferred from
an arbitrary ROS topic. SI rigid transforms avoid assumptions about Euler
angle conventions. This module is an offline compatibility contract, not a
safety-rated function or proof of a reachable pose.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from liver_tracking.control.core import rigid, xyz
from liver_tracking.platforms.kuka.kuka_adapter import KukaPreviewAdapter, KukaProfile
from liver_tracking.control.kuka_cell import KukaCellMonitor

MODEL = 'KUKA LBR Med 14 R820'
CONTROLLER = 'KUKA Sunrise Cabinet Med'
AXES = tuple('A%d' % i for i in range(1, 8))


def _seven(values):
    if not isinstance(values, (tuple, list, np.ndarray)) or len(values) != 7:
        raise ValueError('expected exactly seven joint positions')
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) or not isfinite(v) for v in values):
        raise ValueError('joint positions must be finite real scalars')
    a = np.asarray(values, dtype=float)
    if a.shape != (7,):
        raise ValueError('joint positions must be a seven-element vector')
    return a


@dataclass(frozen=True)
class Med14Profile:
    robot: KukaProfile
    base_frame: str
    joint_lower_rad: tuple
    joint_upper_rad: tuple
    # Lab-specific, reviewed feedback limits (not inferred from reach/payload).
    limits_source: str

    def validate(self):
        self.robot.validate()
        if self.robot.model != MODEL or self.robot.controller != CONTROLLER:
            raise ValueError('expected LBR Med 14 R820 / Sunrise Cabinet Med')
        for s in (self.base_frame, self.limits_source):
            if not isinstance(s, str) or not s.strip():
                raise ValueError('reviewed base frame and limit source required')
        lo, hi = _seven(self.joint_lower_rad), _seven(self.joint_upper_rad)
        if np.any(lo >= hi):
            raise ValueError('invalid reviewed joint intervals')
        return self


class Med14PreviewAdapter(KukaPreviewAdapter):
    """Read-only LBR Med adapter with strict, normalized seven-axis evidence.

    Same state fields as KukaPreviewAdapter, except flange_in_base_m is required
    (no KRL/Euler input), plus base_frame, position_units='m',
    joint_units='rad', joint_names=['A1',...,'A7'], joint_position_rad.
    All fields refer to the SAME acquisition instant and reviewed clock.
    Joint limits are supplied by the lab, not by this package.
    """
    def __init__(self, med_profile, cell_monitor, state_source, now_fn):
        self.med_profile = med_profile.validate()
        p = med_profile.robot
        if not isinstance(cell_monitor, KukaCellMonitor):
            raise TypeError('KukaCellMonitor required')
        c = cell_monitor.configuration
        if any(getattr(c, key, None) != value for key, value in (
                ('model', p.model), ('controller', p.controller),
                ('tool_id', p.tool_or_mount_id), ('clock_id', p.clock_id))):
            raise ValueError('cell configuration does not match Med profile')
        self._raw_state_source = state_source
        self._last_med = None
        self.last_joint_position_rad = None
        self._lo = _seven(med_profile.joint_lower_rad)
        self._hi = _seven(med_profile.joint_upper_rad)
        super().__init__(p, cell_monitor, self._normalized_state, now_fn)

    def _normalized_state(self):
        s = self._raw_state_source()
        if not isinstance(s, dict):
            raise ValueError('state sample malformed')
        if (s.get('base_frame') != self.med_profile.base_frame or
                s.get('position_units') != 'm' or s.get('joint_units') != 'rad'):
            raise ValueError('base frame or SI units mismatch')
        names = s.get('joint_names')
        if not isinstance(names, (list, tuple)) or tuple(names) != AXES:
            raise ValueError('joint order must be A1 through A7; map driver names explicitly')
        q = _seven(s.get('joint_position_rad'))
        if np.any(q < self._lo) or np.any(q > self._hi):
            raise ValueError('joint feedback outside reviewed bounds')
        if 'flange_krl' in s or 'flange_in_base_m' not in s:
            raise ValueError('require an explicit SI flange transform only')
        flange = rigid(s['flange_in_base_m']).copy()
        t = s.get('acquired_s')
        if not isinstance(t, Real) or isinstance(t, bool) or not isfinite(t):
            raise ValueError('invalid acquisition stamp')
        if self._last_med is not None and t == self._last_med[0]:
            if not (np.array_equal(q, self._last_med[1]) and np.array_equal(flange, self._last_med[2])):
                raise ValueError('pose/joints changed at identical acquisition stamp')
        # The parent independently checks identity, time and cell evidence.
        self._pending_med = (t, q.copy(), flange)
        return {**s, 'flange_in_base_m': flange}

    def _sample(self):
        # Keep the parent checks and preserve details for diagnostic replay.
        if self.fault:
            raise ValueError('KUKA adapter latched: ' + self.fault)
        try:
            state = self._normalized_state()
        except Exception as e:
            return self._deny('Med state rejected: ' + str(e))
        original = self.state_source
        try:
            self.state_source = lambda: state
            result = super()._sample()
        finally:
            self.state_source = original
        self._last_med = self._pending_med
        self.last_joint_position_rad = self._pending_med[1].copy()
        return result

    def propose(self, position_base_m, orientation_base=None):
        """Log-only Cartesian preview, not an IK-validated displacement message."""
        if self.profile.role != 'tool_arm':
            raise ValueError('phantom carrier is not commanded')
        # Re-read current evidence so stale or faulted feedback blocks previews.
        measured, stamp = self.measured()
        if orientation_base is None or not np.allclose(orientation_base, measured[:3, :3], atol=1e-7, rtol=0):
            raise ValueError('preview requires current measured orientation')
        tip = measured.copy()
        tip[:3, 3] = xyz(position_base_m)
        flange = rigid(tip @ np.linalg.inv(self.flange_from_point_m))
        rec = dict(schema='kuka_med_cartesian_preview/v1', model=MODEL,
                   frame_id=self.med_profile.base_frame, units='m',
                   pose_stamp_s=float(stamp), reference_tool_m=measured[:3, 3].tolist(),
                   proposed_tool_m=tip[:3, 3].tolist(), flange_in_base_m=flange.tolist(),
                   joint_position_rad=self.last_joint_position_rad.tolist(),
                   ik_validated=False, valid_for_execution=False, motion_authorized=False)
        self.proposals.append(rec)
        return rec
