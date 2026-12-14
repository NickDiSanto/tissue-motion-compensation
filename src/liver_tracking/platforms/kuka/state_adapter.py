"""Measured KUKA state -> ``kuka_med_state/v1`` (the feedback contract of the controller team's ``kuka_follow.py``).

Pure conversion, no ROS: the caller supplies one driver joint-state sample, the flange transform for the SAME
instant (e.g. a TF lookup at the joint-state stamp), and cell evidence from a genuine source. Nothing is inferred:

- Driver joint names are mapped to the contract's A1..A7 only through an explicit, reviewed list.
- The flange frame is named explicitly; it must be the flange, not a TCP that already includes the tool
  (``kuka_follow`` applies ``flange_from_tool_m`` itself).
- Cell evidence (guard, E-stop, protective stop, monitors, separation and stopping bounds) is passed through
  unchanged and must carry the SAME acquisition stamp as the joint sample, because the controller's adapter rejects
  anything else. Without such evidence no state is produced: the runner then waits in HOLD
  ("waiting for measured KUKA feedback") instead of receiving manufactured values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from liver_tracking.geometry.rotations import rotation_from_unit_xyzw

SCHEMA = "kuka_med_state/v1"
AXES = tuple(f"A{i}" for i in range(1, 8))
# The controller's adapter compares these two strings exactly (control/kuka_med_adapter.py MODEL / CONTROLLER).
MODEL = "KUKA LBR Med 14 R820"
CONTROLLER = "KUKA Sunrise Cabinet Med"
# Field names of control.kuka_cell.CellObservation (a test checks they still match).
CELL_FIELDS = ("model", "controller", "safety_config_id", "tool_id", "clock_id", "acquired_s", "guard_closed",
               "estop_clear", "safety_link_ok", "protective_stop_clear", "space_monitor_ok", "speed_monitor_ok",
               "separation_lower_m", "kuka_stopping_travel_upper_m", "psm_stopping_travel_upper_m")


class StateUnavailable(ValueError):
    """No contract-conforming state can be produced from this sample; publish nothing."""


def _text(cfg: dict, key: str) -> str:
    v = cfg.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"reviewed lab setting required: {key}")
    return v


def _finite(v) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class AdapterConfig:
    """Every field comes from the lab (driver inspection + review); there are no defaults."""
    driver_joint_names: tuple    # driver names in A1..A7 order, e.g. as listed by the driver's JointState
    joint_position_units: str    # must be "rad" (confirmed for the installed driver, not assumed)
    base_frame: str              # the KUKA base frame name; must equal kuka_follow's base_frame
    flange_frame: str            # the flange frame name (not a TCP)
    tool_or_mount_id: str
    clock_id: str
    safety_config_id: str
    max_stamp_skew_s: float      # allowed |flange stamp - joint stamp|; 0 when TF is stamped from the same sample

    @classmethod
    def from_dict(cls, cfg: dict, allow_synthetic: bool = False) -> "AdapterConfig":
        """``allow_synthetic`` is for the offline tests only: by default any value containing "synthetic"
        (the marker every test fixture carries) is refused, so fixtures cannot become a lab configuration."""
        if not allow_synthetic and "synthetic" in repr(cfg).lower():
            raise ValueError("synthetic test-fixture values are not allowed in a lab configuration")
        names = cfg.get("driver_joint_names")
        if not isinstance(names, (list, tuple)) or len(names) != 7 or any(not isinstance(n, str) or not n for n in names) \
                or len(set(names)) != 7:
            raise ValueError("driver_joint_names: seven distinct driver joint names in A1..A7 order required")
        if cfg.get("joint_position_units") != "rad":
            raise ValueError("joint_position_units must be confirmed as 'rad'")
        skew = cfg.get("max_stamp_skew_s")
        if not _finite(skew) or skew < 0:
            raise ValueError("max_stamp_skew_s: reviewed non-negative value required")
        return cls(tuple(names), "rad", _text(cfg, "base_frame"), _text(cfg, "flange_frame"),
                   _text(cfg, "tool_or_mount_id"), _text(cfg, "clock_id"), _text(cfg, "safety_config_id"), float(skew))


def rotation_from_quaternion(x: float, y: float, z: float, w: float) -> np.ndarray:
    """ROS (x, y, z, w) quaternion -> 3x3 rotation. Rejects a quaternion that is not unit within 1e-3."""
    q = np.array([x, y, z, w], float)
    n = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or abs(n - 1.0) > 1e-3:
        raise StateUnavailable("flange rotation is not a unit quaternion")
    x, y, z, w = q / n
    return rotation_from_unit_xyzw(x, y, z, w)


class StateAdapter:
    """Builds one ``kuka_med_state/v1`` dict per accepted sample; refuses (``StateUnavailable``) otherwise."""

    def __init__(self, config: AdapterConfig):
        self.cfg = config
        self.last = None   # (stamp, joints, flange) of the last produced state

    def joints_a1_a7(self, names, positions) -> list[float]:
        """Reorder a driver JointState into A1..A7 through the reviewed name list (extra joints are ignored)."""
        if len(names) != len(positions):
            raise StateUnavailable("joint names and positions differ in length")
        index = {n: i for i, n in enumerate(names)}
        if len(index) != len(names):
            raise StateUnavailable("duplicate driver joint names")
        missing = [n for n in self.cfg.driver_joint_names if n not in index]
        if missing:
            raise StateUnavailable(f"driver joints missing: {missing}")
        q = [positions[index[n]] for n in self.cfg.driver_joint_names]
        if not all(_finite(v) for v in q):
            raise StateUnavailable("non-finite joint position")
        return [float(v) for v in q]

    def flange_matrix(self, parent: str, child: str, translation_m, rotation_xyzw) -> list[list[float]]:
        if parent != self.cfg.base_frame or child != self.cfg.flange_frame:
            raise StateUnavailable(f"flange transform must be {self.cfg.base_frame} -> {self.cfg.flange_frame}, "
                                   f"got {parent} -> {child}")
        t = np.asarray(translation_m, float)
        if t.shape != (3,) or not np.isfinite(t).all():
            raise StateUnavailable("flange translation must be three finite metres")
        m = np.eye(4)
        m[:3, :3] = rotation_from_quaternion(*rotation_xyzw)
        m[:3, 3] = t
        return m.tolist()

    def cell(self, evidence: dict | None, stamp: float) -> dict:
        if evidence is None:
            raise StateUnavailable("no cell evidence from a genuine source; no state is published")
        if not isinstance(evidence, dict) or set(evidence) != set(CELL_FIELDS):
            raise StateUnavailable("cell evidence must carry exactly the CellObservation fields")
        for key, want in (("model", MODEL), ("controller", CONTROLLER), ("tool_id", self.cfg.tool_or_mount_id),
                          ("clock_id", self.cfg.clock_id), ("safety_config_id", self.cfg.safety_config_id)):
            if evidence[key] != want:
                raise StateUnavailable(f"cell evidence identity mismatch: {key}")
        if evidence["acquired_s"] != stamp:
            # Re-stamping evidence from another instant would manufacture same-instant evidence.
            raise StateUnavailable("cell evidence is not from the same acquisition instant as the joint sample")
        return dict(evidence)

    def build(self, joint_names, joint_positions, joint_stamp_s: float, flange_parent: str, flange_child: str,
              flange_translation_m, flange_rotation_xyzw, flange_stamp_s: float, cell_evidence: dict | None) -> dict:
        if not _finite(joint_stamp_s) or joint_stamp_s <= 0 or not _finite(flange_stamp_s):
            raise StateUnavailable("invalid acquisition stamp")
        if abs(flange_stamp_s - joint_stamp_s) > self.cfg.max_stamp_skew_s:
            raise StateUnavailable("flange transform and joint sample are not from the same instant")
        q = self.joints_a1_a7(list(joint_names), list(joint_positions))
        flange = self.flange_matrix(flange_parent, flange_child, flange_translation_m, flange_rotation_xyzw)
        stamp = float(joint_stamp_s)
        if self.last is not None:
            if stamp < self.last[0]:
                raise StateUnavailable("acquisition stamp went backwards")
            if stamp == self.last[0] and (q != self.last[1] or flange != self.last[2]):
                # The controller's adapter latches a fault for this; refuse it here instead.
                raise StateUnavailable("pose or joints changed at an identical acquisition stamp")
        cell = self.cell(cell_evidence, stamp)
        self.last = (stamp, q, flange)
        return dict(schema=SCHEMA, model=MODEL, controller=CONTROLLER, tool_or_mount_id=self.cfg.tool_or_mount_id,
                    clock_id=self.cfg.clock_id, acquired_s=stamp, base_frame=self.cfg.base_frame,
                    position_units="m", joint_units="rad", joint_names=list(AXES), joint_position_rad=q,
                    flange_in_base_m=flange, cell=cell)
