"""KUKA preview adapter: reads state, proposes setpoints, never transmits.

The KUKA model, controller, interface (RSI, EKI, FRI, a ROS 2 driver ...) and
its role in the cell are not yet known (config/robot_safety_status.json has
kuka_model = null). So this adapter takes robot state from an injected
``state_source`` callable and has no transport at all. Two roles are supported:

* ``tool_arm``: the KUKA carries the targeting tool. It supplies measured() and
  base_world() to the existing controller loop, and propose() renders each
  FOLLOW command as a KUKA-convention preview record. Nothing is sent.
* ``phantom_carrier``: the KUKA moves the liver phantom. It supplies
  liver_world() (flange x phantom-mount transform) as the liver motion
  reference, and the controller never commands it.

Every state sample must carry the reviewed identity (model, controller, tool or
mount id, clock id) and pass KukaCellMonitor; any mismatch, stale stamp or cell
veto latches for the run. Unit and angle conventions follow KRL frames
(X, Y, Z in mm; A, B, C in degrees, R = Rz(A) Ry(B) Rx(C)). VERIFY this on the
lab controller with one known pose before trusting any number from it.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from liver_tracking.control.core import rigid, xyz
from liver_tracking.control.kuka_cell import CellObservation, KukaCellMonitor

ROLES = ("tool_arm", "phantom_carrier")


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def krl_frame_to_matrix(x_mm, y_mm, z_mm, a_deg, b_deg, c_deg):
    """KRL FRAME/E6POS (mm, deg, ZYX) -> 4x4 in metres."""
    vals = (x_mm, y_mm, z_mm, a_deg, b_deg, c_deg)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in vals):
        raise ValueError("KRL frame needs six finite numbers")
    m = np.eye(4)
    m[:3, :3] = _rz(np.radians(a_deg)) @ _ry(np.radians(b_deg)) @ _rx(np.radians(c_deg))
    m[:3, 3] = np.array([x_mm, y_mm, z_mm], float) / 1000.0
    return rigid(m)


def matrix_to_krl_frame(m):
    """4x4 in metres -> dict X,Y,Z (mm), A,B,C (deg). Raises near B = +-90 deg."""
    m = rigid(m)
    r = m[:3, :3]
    sb = -r[2, 0]
    if abs(sb) > 1 - 1e-9:
        raise ValueError("KRL ABC singular at B = +-90 deg; refuse to guess")
    b = np.arcsin(sb)
    a = np.arctan2(r[1, 0], r[0, 0])
    c = np.arctan2(r[2, 1], r[2, 2])
    p = m[:3, 3] * 1000.0
    return dict(X=float(p[0]), Y=float(p[1]), Z=float(p[2]),
                A=float(np.degrees(a)), B=float(np.degrees(b)), C=float(np.degrees(c)))


@dataclass(frozen=True)
class KukaProfile:
    """Reviewed facts about the installed cell. Every field must come from the lab."""
    role: str
    model: str
    controller: str
    interface: str           # e.g. "RSI", "EKI", "FRI", "ros2_kuka_drivers" -- not used for I/O here
    tool_or_mount_id: str
    clock_id: str
    max_state_age_s: float
    world_from_base: tuple   # 4x4 nested tuple, metres; from a recorded registration
    flange_from_point: tuple  # 4x4: tool tip (tool_arm) or phantom origin (phantom_carrier)

    def validate(self):
        if self.role not in ROLES:
            raise ValueError("role must be one of " + ", ".join(ROLES))
        for k in ("model", "controller", "interface", "tool_or_mount_id", "clock_id"):
            v = getattr(self, k)
            if not isinstance(v, str) or not v.strip():
                raise ValueError("KUKA profile field missing: " + k)
        if not (isinstance(self.max_state_age_s, (int, float)) and isfinite(self.max_state_age_s)
                and 0 < self.max_state_age_s <= 0.5):
            raise ValueError("max_state_age_s must be in (0, 0.5] s")
        rigid(self.world_from_base)
        rigid(self.flange_from_point)
        return self


class KukaPreviewAdapter:
    """Implements control.robot_interface.RobotAdapter without any transport.

    state_source() must return a dict:
        model, controller, tool_or_mount_id, clock_id : str (must match profile)
        acquired_s  : float, acquisition time on the common clock
        flange_krl  : dict X,Y,Z,A,B,C (mm/deg) of the flange in the base frame
                      (or flange_in_base_m: 4x4 metres; exactly one of the two)
        cell        : CellObservation for the same instant
    now_fn() returns the controller's current time on the same clock.
    """

    def __init__(self, profile, cell_monitor, state_source, now_fn):
        self.profile = profile.validate()
        if not isinstance(cell_monitor, KukaCellMonitor):
            raise TypeError("A KukaCellMonitor is required")
        self.cell = cell_monitor
        self.state_source = state_source
        self.now_fn = now_fn
        self.fault = None
        self.last_stamp = None
        self.world_from_base_m = rigid(profile.world_from_base)
        self.flange_from_point_m = rigid(profile.flange_from_point)
        self.proposals = []

    def _deny(self, reason):
        self.fault = self.fault or reason
        raise ValueError("KUKA adapter latched: " + self.fault)

    def _sample(self):
        if self.fault:
            raise ValueError("KUKA adapter latched: " + self.fault)
        p = self.profile
        try:
            s = self.state_source()
            now = float(self.now_fn())
        except Exception as e:  # any read problem is a veto, never a retry-and-guess
            return self._deny("state read failed: " + type(e).__name__)
        if not isinstance(s, dict):
            return self._deny("state sample malformed")
        for key, want in (("model", p.model), ("controller", p.controller),
                          ("tool_or_mount_id", p.tool_or_mount_id), ("clock_id", p.clock_id)):
            if s.get(key) != want:
                return self._deny("identity mismatch: " + key)
        t = s.get("acquired_s")
        if not (isinstance(t, (int, float)) and not isinstance(t, bool) and isfinite(t) and isfinite(now)):
            return self._deny("state stamp invalid")
        if not 0 <= now - t <= p.max_state_age_s:
            return self._deny("state stale or from the future")
        if self.last_stamp is not None and t < self.last_stamp:
            return self._deny("state stamp went backwards")
        has_krl, has_m = "flange_krl" in s, "flange_in_base_m" in s
        if has_krl == has_m:
            return self._deny("supply exactly one flange pose representation")
        try:
            if has_krl:
                f = s["flange_krl"]
                flange = krl_frame_to_matrix(*(f[k] for k in ("X", "Y", "Z", "A", "B", "C")))
            else:
                flange = rigid(s["flange_in_base_m"])
        except (KeyError, TypeError, ValueError):
            return self._deny("flange pose invalid")
        cell = s.get("cell")
        if not isinstance(cell, CellObservation) or cell.acquired_s != t:
            return self._deny("cell status missing or not from the same instant")
        verdict = self.cell.evaluate(cell, now)
        if not verdict.permitted:
            return self._deny("cell veto: " + verdict.reason)
        self.last_stamp = t
        return flange @ self.flange_from_point_m, t

    # --- RobotAdapter -------------------------------------------------------
    def measured(self):
        if self.profile.role != "tool_arm":
            raise ValueError("measured() is for role tool_arm")
        return self._sample()

    def base_world(self):
        return self.world_from_base_m.copy()

    def liver_world(self):
        if self.profile.role != "phantom_carrier":
            raise ValueError("liver_world() is for role phantom_carrier")
        point, t = self._sample()
        return self.world_from_base_m @ point, t

    def candidate_joints(self, position):
        raise ValueError("No reviewed KUKA kinematics/IK in this package")

    def send_position(self, position):
        raise ValueError("KUKA actuation disabled: preview only, no transport implemented")

    # --- preview only -------------------------------------------------------
    def propose(self, position_base_m, orientation_base=None):
        """Render a controller command as a KRL-convention preview record.

        Returns a dict for logging/inspection only. It is never transmitted and
        carries motion_authorized=False.
        """
        if self.profile.role != "tool_arm":
            raise ValueError("The controller never commands a phantom_carrier KUKA")
        if self.fault:
            raise ValueError("KUKA adapter latched: " + self.fault)
        if orientation_base is None:
            raise ValueError("Orientation must be the measured start orientation; pass it explicitly")
        tip = np.eye(4)
        tip[:3, :3] = np.asarray(orientation_base, float)
        tip[:3, 3] = xyz(position_base_m)
        flange = rigid(tip) @ np.linalg.inv(self.flange_from_point_m)
        rec = dict(frame="base", flange_krl=matrix_to_krl_frame(flange), tool_tip_m=tip[:3, 3].tolist(),
                   model=self.profile.model, interface=self.profile.interface, motion_authorized=False)
        self.proposals.append(rec)
        return rec
