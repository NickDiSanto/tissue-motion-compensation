import json
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from liver_tracking.platforms.ambf.ambf_adapter import AmbfRobot

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        calls = self.calls

        class V:
            def __init__(self, *v):
                self.v = np.array(v)

            def __getitem__(self, i):
                return self.v[i]

        class R:
            def __init__(self, *r):
                self.r = np.asarray(r).reshape(3, 3)

            def __getitem__(self, ij):
                return self.r[ij]

        class F:
            def __init__(self, r, p):
                self.M = r
                self.p = p

        self.F, self.R, self.V = F, R, V

        class Object:
            def get_msg_time_stamp(self):
                return types.SimpleNamespace(sec=12, nanosec=0)

        class Body:
            _object = Object()

            def get_ros_name(self):
                return "/ambf/env/psm1/baselink"

            def get_pose(self):
                return np.eye(4)

        class Solver:
            def compute_IK(self, p):
                return [p.p[0], p.p[1], p.p[2], 0, 0, 0]

            def compute_FK(self, q, n):
                m = np.eye(4)
                m[:3, 3] = q[:3]
                return m

        class PSM:
            def __init__(self, sim, name):
                self.base = Body()
                self._kd = Solver()
                self.set_jaw_angle(0.5)

            def set_jaw_angle(self, x):
                calls.append(("jaw", x))

            def measured_cp(self):
                return F(R(*np.eye(3).reshape(-1)), V(0, 0, 0.1))

            def get_T_b_w(self):
                return np.eye(4)

            def get_lower_limits(self):
                return [-1] * 6

            def get_upper_limits(self):
                return [1] * 6

            def servo_cp(self, p):
                calls.append(("cp", p))

            def measured_jp(self):
                return [0] * 6

            def servo_jp(self, p):
                calls.append(("jp", p))

        class Sim:
            def __init__(self, name):
                pass

            def get_obj_handle(self, name, required=False):
                return Body()

        mods = {
            "surgical_robotics_challenge": types.ModuleType(
                "surgical_robotics_challenge"
            ),
            "surgical_robotics_challenge.simulation_manager": types.SimpleNamespace(
                SimulationManager=Sim
            ),
            "surgical_robotics_challenge.psm_arm": types.SimpleNamespace(PSM=PSM),
            "surgical_robotics_challenge.units_conversion": types.SimpleNamespace(
                SimToSI=types.SimpleNamespace(linear_factor=1.0, angular_factor=1.0)
            ),
            "PyKDL": types.SimpleNamespace(Frame=F, Rotation=R, Vector=V),
        }
        self.patcher = patch.dict(sys.modules, mods)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_preview_startup_does_not_command_jaw(self):
        AmbfRobot()
        self.assertEqual(self.calls, [])

    def test_kdl_measured_pose_and_original_stamp(self):
        r = AmbfRobot()
        m, stamp = r.measured()
        self.assertEqual(stamp, 12)
        np.testing.assert_allclose(m[:3, 3], [0, 0, 0.1])

    def test_frame_command_and_joint_validation(self):
        r = AmbfRobot()
        r.measured()
        q = r.candidate_joints(np.array([0.001, 0, 0.1]))
        np.testing.assert_allclose(q, [0.001, 0, 0.1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "Actuation disabled"):
            r.send_position(np.array([0.001, 0, 0.1]))
        self.assertEqual(self.calls, [])

    def test_reject_unreachable_ik(self):
        r = AmbfRobot()
        r.measured()
        with self.assertRaises(ValueError):
            r.candidate_joints(np.array([2.0, 0, 0.1]))
        self.assertEqual(self.calls, [])

    def test_row_and_column_ik_and_limits_normalized(self):
        for shape in ((6, 1), (1, 6)):
            with self.subTest(shape=shape):
                r = AmbfRobot()
                r.measured()
                raw = np.array([0.001, 0, .1, 0, 0, 0])
                r.psm._kd.compute_IK = lambda pose: raw.reshape(shape)
                # Non-uniform limits expose accidental broadcasting.
                lower = np.array([-.01, -.01, .05, -.2, -.3, -.4])
                upper = np.array([.01, .01, .15, .2, .3, .4])
                r.psm.get_lower_limits = lambda: lower.reshape(6, 1)
                r.psm.get_upper_limits = lambda: upper.reshape(1, 6)
                np.testing.assert_allclose(r.candidate_joints(raw[:3]), raw)
        self.assertEqual(self.calls, [])

    def test_malformed_ik_vectors_rejected(self):
        r = AmbfRobot(); r.measured()
        for raw in (np.zeros((2, 3)), np.zeros(7), [0,0,.1,0,0,np.nan]):
            with self.subTest(raw=raw):
                r.psm._kd.compute_IK = lambda pose: raw
                with self.assertRaisesRegex(ValueError, "IK result"):
                    r.candidate_joints([0,0,.1])
        self.assertEqual(self.calls, [])

    def test_joint_limit_diagnostic_names_joint(self):
        r = AmbfRobot(); r.measured()
        with self.assertRaisesRegex(ValueError, "J1=2 outside"):
            r.candidate_joints([2,0,.1])
        self.assertEqual(self.calls, [])

    def test_invalid_joint_limits_rejected(self):
        r = AmbfRobot(); r.measured()
        r.psm.get_lower_limits = lambda: [2]*6
        with self.assertRaisesRegex(ValueError, "lower exceeds upper"):
            r.candidate_joints([0,0,.1])
        self.assertEqual(self.calls, [])

    def test_fk_position_tolerance_not_relaxed(self):
        r = AmbfRobot(); r.measured()
        r.psm._kd.compute_IK = lambda pose: [0,0,.102,0,0,0]
        with self.assertRaisesRegex(ValueError, "position mismatch exceeds 1 mm"):
            r.candidate_joints([0,0,.1])
        self.assertEqual(self.calls, [])

    def test_fk_orientation_tolerance_not_relaxed(self):
        r = AmbfRobot(); r.measured()
        old = r.psm._kd.compute_FK
        def rotated(q, n):
            m = old(q,n); m[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
            return m
        r.psm._kd.compute_FK = rotated
        with self.assertRaisesRegex(ValueError, "orientation mismatch"):
            r.candidate_joints([0,0,.1])
        self.assertEqual(self.calls, [])

    def test_read_only_preflight(self):
        from liver_tracking.platforms.ambf.ik_preflight import inspect_pose
        r = AmbfRobot('psm1', None)
        r.psm.measured_jp = lambda: [0,0,.1,0,0,0]
        report = inspect_pose(r, lambda: 12.05)
        self.assertTrue(report['all_probes_passed'])
        self.assertTrue(report['preflight_passed'])
        self.assertEqual(len(report['checks']), 7)
        self.assertEqual(report['measured_fk_position_error_mm'], 0)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, 'stale'):
            inspect_pose(r, lambda: 12.2)

    def test_preflight_rejects_inconsistent_measured_fk(self):
        from liver_tracking.platforms.ambf.ik_preflight import inspect_pose
        r = AmbfRobot('psm1', None)
        r.psm.measured_jp = lambda: [0,0,.2,0,0,0]
        report = inspect_pose(r, lambda: 12.05)
        self.assertTrue(report['all_probes_passed'])
        self.assertFalse(report['preflight_passed'])
        self.assertFalse(report['measured_fk_consistent'])
        self.assertEqual(self.calls, [])

    def test_preflight_reports_current_pose_failure_without_commands(self):
        from liver_tracking.platforms.ambf.ik_preflight import inspect_pose
        r = AmbfRobot('psm1', None)
        r.psm.measured_jp = lambda: [0,0,.1,0,0,0]
        r.psm._kd.compute_IK = lambda pose: [2,0,.1,0,0,0]
        report = inspect_pose(r, lambda: 12.05)
        self.assertFalse(report['all_probes_passed'])
        self.assertIn('J1=2 outside',report['checks'][0]['reason'])
        self.assertEqual(self.calls, [])

    def test_default_adapter_cannot_send_simulation_commands(self):
        from liver_tracking.control.core import Settings
        r=AmbfRobot()
        r.measured()
        with self.assertRaises(ValueError):
            r.sim_send_position(np.array([0.001,0,0.1]),12.,Settings())
        with self.assertRaises(ValueError):
            r.sim_hold(12.,Settings())
        self.assertEqual(self.calls,[])

    def test_opt_in_ambf_joint_handoff_and_step_gate(self):
        from liver_tracking.control.core import Settings
        # These are invented mock joint bounds, not robot settings.
        r=AmbfRobot('psm1',None,simulation_execution=True,sim_joint_step_limits=[.2]*6)
        r.measured()
        r.sim_send_position(np.array([.001,0,.1]),12.,Settings())
        self.assertEqual(self.calls[-1][0],'jp')
        r.sim_hold(12.,Settings())
        self.assertEqual(self.calls[-1],('jp',[0.]*6))
        before=len(self.calls)
        with self.assertRaises(ValueError):
            r.sim_send_position(np.array([.3,0,.1]),12.,Settings())
        with self.assertRaises(ValueError):
            r.sim_hold(12.2,Settings())
        self.assertEqual(len(self.calls),before)

    def test_stale_joint_measurement_cannot_seed_a_hold(self):
        robot = AmbfRobot()
        self.assertIsNone(robot.fresh_hold_joints(12.2, 0.1, 0.02))
        self.assertEqual(robot.fresh_hold_joints(12.05, 0.1, 0.02), [0.0] * 6)


if __name__ == "__main__":
    unittest.main()
