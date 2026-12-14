"""Adapter for the group's SRC/AMBF simulation only; no physical dVRK API."""

import numpy as np

from liver_tracking.control.core import frame_matrix, xyz


def joint_vector(value, label):
    """Normalize only unambiguous six-joint vector layouts; reject other shapes."""
    a = np.asarray(value, dtype=float)
    if a.shape not in ((6,), (6, 1), (1, 6)):
        raise ValueError(f"{label}: expected six joints, got shape {a.shape}")
    a = a.reshape(6).copy()
    if not np.isfinite(a).all():
        raise ValueError(f"{label}: non-finite joint values at indices {np.flatnonzero(~np.isfinite(a)).tolist()}")
    return a


def source_stamp(handle):
    raw = handle._object
    if not hasattr(raw, "get_msg_time_stamp"):
        raise RuntimeError("AMBF client must provide get_msg_time_stamp()")
    stamp = raw.get_msg_time_stamp()
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class AmbfRobot:
    def __init__(self, arm="psm1", liver_name="Liver", *, simulation_execution=False, sim_joint_step_limits=None):
        self._simulation_execution = simulation_execution is True
        if self._simulation_execution and (arm != "psm1" or liver_name is not None):
            raise ValueError("simulation execution restricted to single PSM1 vision run")
        self._sim_joint_step_limits = None
        if self._simulation_execution:
            steps = np.asarray(sim_joint_step_limits, float)
            if steps.shape != (6,) or not np.isfinite(steps).all() or np.any(steps <= 0):
                raise ValueError("reviewed six-axis simulator joint step bounds required")
            self._sim_joint_step_limits = steps.copy()
        from surgical_robotics_challenge.psm_arm import PSM
        from surgical_robotics_challenge.simulation_manager import SimulationManager
        from surgical_robotics_challenge.units_conversion import SimToSI

        self.sim = SimulationManager("liver_target_control_sim_only_" + arm)

        class ReadOnlyStartupPSM(PSM):
            def set_jaw_angle(self, jaw_angle):
                # Upstream PSM constructor opens the jaw; suppress that startup command.
                return None

        self.psm = ReadOnlyStartupPSM(self.sim, arm)
        self.liver = (self.sim.get_obj_handle(liver_name, required=True)
                      if liver_name is not None else None)
        self.units_per_m = float(SimToSI.linear_factor)
        self.angular_factor = float(SimToSI.angular_factor)
        if not np.isfinite(self.units_per_m) or self.units_per_m <= 0:
            raise ValueError("Invalid SRC unit factor")
        if not np.isclose(self.angular_factor, 1):
            raise ValueError(
                "Non-SI angular scaling requires a reviewed camera adapter"
            )
        names = [self.psm.base.get_ros_name()]
        if self.liver is not None:
            names.append(self.liver.get_ros_name())
        if not all("/ambf/env/" in n for n in names):
            raise ValueError("Expected AMBF simulation object namespaces")
        self.start_orientation = None

    def base_world(self):
        # Upstream get_T_b_w = base pose IN WORLD, despite variable-name ambiguity.
        return frame_matrix(self.psm.get_T_b_w())

    def liver_world(self):
        return frame_matrix(self.liver.get_pose())

    def measured(self):
        m = frame_matrix(self.psm.measured_cp())
        # Do not stamp cached robot data as fresh: use the underlying AMBF state callback.
        if self.start_orientation is None:
            self.start_orientation = m[:3, :3].copy()
        return m, source_stamp(self.psm.base)

    def candidate_joints(self, position):
        from PyKDL import Frame, Rotation, Vector

        position = xyz(position)
        if self.start_orientation is None:
            raise ValueError(
                "Measure the initial tool orientation before commanding a position"
            )
        # Always send PyKDL.Frame; SRC's np.array type check does not recognize ndarray.
        pose = Frame(
            Rotation(*self.start_orientation.reshape(-1).tolist()),
            Vector(*position.tolist()),
        )
        try:
            raw = self.psm._kd.compute_IK(pose)
        except Exception as exc:
            raise ValueError(f"IK solver failed ({type(exc).__name__}): {exc}") from exc
        q = joint_vector(raw, "IK result")
        lower, upper = self.joint_limits()
        bad = np.flatnonzero((q < lower) | (q > upper))
        if bad.size:
            details = "; ".join(f"J{i+1}={q[i]:.8g} outside [{lower[i]:.8g}, {upper[i]:.8g}]" for i in bad)
            raise ValueError("IK solution outside joint limits: " + details)
        fk = self.forward_joints(q)
        pos_error = float(np.linalg.norm(fk[:3, 3] - position))
        if pos_error > 0.001:
            raise ValueError(f"IK/FK position mismatch exceeds 1 mm: {pos_error*1000:.6g} mm; requested_base_m={position.tolist()}; fk_base_m={fk[:3,3].tolist()}")
        if not np.allclose(fk[:3, :3], self.start_orientation, atol=0.02):
            max_error = float(np.max(np.abs(fk[:3, :3] - self.start_orientation)))
            raise ValueError(f"IK/FK orientation mismatch: max rotation-matrix element error={max_error:.6g}")
        return q.copy()

    def joint_limits(self):
        lower = joint_vector(self.psm.get_lower_limits(), "lower joint limits")
        upper = joint_vector(self.psm.get_upper_limits(), "upper joint limits")
        if np.any(lower > upper):
            raise ValueError("invalid joint limits: lower exceeds upper")
        return lower, upper

    def forward_joints(self, joints):
        q = joint_vector(joints, "FK input")
        try:
            return frame_matrix(self.psm._kd.compute_FK(q.tolist() + [0.0], 7))
        except Exception as exc:
            raise ValueError(f"FK verification failed ({type(exc).__name__}): {exc}") from exc

    def send_position(self, position):
        raise ValueError("Actuation disabled in safety upgrade; preview only")

    def fresh_hold_joints(self, now, max_age, future_tolerance):
        joints = np.asarray(self.psm.measured_jp(), dtype=float).copy()
        age = now - source_stamp(self.psm.base)
        if (
            not -future_tolerance <= age <= max_age
            or joints.shape != (6,)
            or not np.isfinite(joints).all()
        ):
            return None
        return joints.tolist()

    def sim_send_position(self, position, now, settings):
        """Internal AMBF-only backend for explicitly reviewed simulation runs."""
        if not self._simulation_execution or not self.psm.base.get_ros_name().startswith('/ambf/env/psm1/'):
            raise ValueError('simulation execution requires AMBF PSM1 namespace')
        q = self.candidate_joints(position)  # verify actual bounded proposal again
        measured = self.fresh_hold_joints(now, settings.max_pose_age, settings.future_tolerance)
        if measured is None:
            raise ValueError("no fresh joint state for simulator step")
        if np.any(np.abs(q - np.asarray(measured)) > self._sim_joint_step_limits + 1e-12):
            raise ValueError("simulator IK joint step exceeds reviewed bounds")
        self.psm.servo_jp(q.tolist())

    def sim_hold(self, now, settings):
        """Request measured joint hold only with fresh AMBF state.

        An independent simulator watchdog is required; this cannot stop a
        disconnected simulator or guarantee delivery of the last command.
        """
        if not self._simulation_execution or not self.psm.base.get_ros_name().startswith('/ambf/env/psm1/'):
            raise ValueError('simulation hold requires AMBF PSM1 namespace')
        q = self.fresh_hold_joints(now, settings.max_pose_age, settings.future_tolerance)
        if q is None:
            raise ValueError('no fresh joints for simulator hold; watchdog required')
        self.psm.servo_jp(q)
