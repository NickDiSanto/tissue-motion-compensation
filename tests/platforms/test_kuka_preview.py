import unittest
from dataclasses import replace

import numpy as np

from liver_tracking.platforms.ambf.ambf_adapter import AmbfRobot
from liver_tracking.control.feedback_contract import FeedbackSnapshot
from liver_tracking.platforms.kuka.kuka_adapter import (
    KukaPreviewAdapter, KukaProfile, krl_frame_to_matrix, matrix_to_krl_frame,
)
from liver_tracking.control.kuka_cell import CellConfiguration, CellObservation, KukaCellMonitor
from liver_tracking.control.robot_interface import REQUIRED, check_adapter

I4 = tuple(map(tuple, np.eye(4)))


def tool_offset(z_m):
    m = np.eye(4)
    m[2, 3] = z_m
    return tuple(map(tuple, m))


class FrameConventionTests(unittest.TestCase):
    def test_pure_rotations_follow_zyx(self):
        m = krl_frame_to_matrix(0, 0, 0, 90, 0, 0)  # A about Z
        np.testing.assert_allclose(m[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        m = krl_frame_to_matrix(0, 0, 0, 0, 90 - 1e-9, 0)  # B about Y
        np.testing.assert_allclose(m[:3, :3] @ [0, 0, 1], [1, 0, 0], atol=1e-6)
        m = krl_frame_to_matrix(0, 0, 0, 0, 0, 90)  # C about X
        np.testing.assert_allclose(m[:3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-12)

    def test_units_and_round_trip(self):
        m = krl_frame_to_matrix(500, -120.5, 830, 35, -20, 170)
        np.testing.assert_allclose(m[:3, 3], [0.5, -0.1205, 0.83])
        f = matrix_to_krl_frame(m)
        np.testing.assert_allclose([f[k] for k in 'XYZABC'], [500, -120.5, 830, 35, -20, 170], atol=1e-9)

    def test_rejects_bad_input_and_singularity(self):
        with self.assertRaises(ValueError):
            krl_frame_to_matrix(0, 0, 0, float('nan'), 0, 0)
        with self.assertRaises(ValueError):
            krl_frame_to_matrix(0, 0, 0, True, 0, 0)
        with self.assertRaises(ValueError):
            matrix_to_krl_frame(krl_frame_to_matrix(0, 0, 0, 0, 90, 0))


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = CellConfiguration('KR_FIXTURE', 'KRC_FIXTURE', 'SAFE1', 'TOOL1', 'lab_clock', 0.10, 0.025)
        self.profile = KukaProfile('tool_arm', 'KR_FIXTURE', 'KRC_FIXTURE', 'fixture', 'TOOL1', 'lab_clock',
                                   0.05, I4, tool_offset(0.1))
        self.t = 100.0
        self.now = 100.01
        self.state = None

    def obs(self, t, **kw):
        base = CellObservation('KR_FIXTURE', 'KRC_FIXTURE', 'SAFE1', 'TOOL1', 'lab_clock', t,
                               True, True, True, True, True, True, 0.5, 0.05, 0.02)
        return replace(base, **kw)

    def sample(self, **kw):
        s = dict(model='KR_FIXTURE', controller='KRC_FIXTURE', tool_or_mount_id='TOOL1', clock_id='lab_clock',
                 acquired_s=self.t, flange_krl=dict(X=400, Y=0, Z=600, A=0, B=0, C=180), cell=self.obs(self.t))
        s.update(kw)
        return s

    def adapter(self, profile=None, **kw):
        self.state = self.sample(**kw)
        return KukaPreviewAdapter(profile or self.profile, KukaCellMonitor(self.cfg),
                                  lambda: self.state, lambda: self.now)

    def test_conforms_to_common_interface(self):
        for cls in (KukaPreviewAdapter, AmbfRobot, FeedbackSnapshot):
            for m in REQUIRED:
                self.assertTrue(callable(getattr(cls, m, None)), (cls, m))
        check_adapter(self.adapter())

    def test_measured_applies_flange_and_tool_offset(self):
        a = self.adapter()
        pose, t = a.measured()
        self.assertEqual(t, self.t)
        # C=180 flips Z; a 100 mm tool along flange Z points down in base.
        np.testing.assert_allclose(pose[:3, 3], [0.4, 0, 0.5], atol=1e-12)

    def test_never_transmits(self):
        a = self.adapter()
        with self.assertRaises(ValueError):
            a.send_position([0.4, 0, 0.5])
        with self.assertRaises(ValueError):
            a.candidate_joints([0.4, 0, 0.5])
        pose, _ = a.measured()
        rec = a.propose([0.401, 0, 0.5], pose[:3, :3])
        self.assertFalse(rec['motion_authorized'])
        self.assertAlmostEqual(rec['flange_krl']['X'], 401.0, places=6)
        self.assertAlmostEqual(rec['flange_krl']['Z'], 600.0, places=6)

    def test_identity_clock_age_and_order_vetoes_latch(self):
        cases = [dict(model='OTHER'), dict(clock_id='wall'), dict(tool_or_mount_id='TOOL2'),
                 dict(acquired_s=self.now - 0.2, cell=self.obs(self.now - 0.2)),
                 dict(acquired_s=self.now + 0.01, cell=self.obs(self.now + 0.01)),
                 dict(flange_in_base_m=np.eye(4)),  # both representations
                 dict(cell=self.obs(self.t - 0.001)),  # cell from another instant
                 dict(cell=self.obs(self.t, estop_clear=False)),
                 dict(cell=self.obs(self.t, separation_lower_m=0.08))]
        for kw in cases:
            a = self.adapter(**kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                a.measured()
            self.state = self.sample()  # fully healthy again
            with self.assertRaises(ValueError, msg='latched ' + str(kw)):
                a.measured()
            with self.assertRaises(ValueError):
                a.propose([0.4, 0, 0.5], np.eye(3))

    def test_stamp_going_backwards_latches(self):
        a = self.adapter()
        a.measured()
        self.state = self.sample(acquired_s=self.t - 0.01, cell=self.obs(self.t - 0.01))
        with self.assertRaises(ValueError):
            a.measured()

    def test_read_exception_is_a_veto(self):
        a = KukaPreviewAdapter(self.profile, KukaCellMonitor(self.cfg), lambda: 1 / 0, lambda: self.now)
        with self.assertRaises(ValueError):
            a.measured()
        self.assertIn('state read failed', a.fault)

    def test_phantom_carrier_role(self):
        prof = replace(self.profile, role='phantom_carrier', tool_or_mount_id='TOOL1')
        a = self.adapter(profile=prof)
        world, t = a.liver_world()
        np.testing.assert_allclose(world[:3, 3], [0.4, 0, 0.5], atol=1e-12)
        with self.assertRaises(ValueError):
            a.measured()
        with self.assertRaises(ValueError):
            a.propose([0.4, 0, 0.5], np.eye(3))

    def test_profile_validation(self):
        for kw in (dict(role='both'), dict(model=''), dict(max_state_age_s=2.0),
                   dict(world_from_base=((1, 0, 0, 0),) * 4)):
            with self.assertRaises(ValueError):
                replace(self.profile, **kw).validate()


if __name__ == '__main__':
    unittest.main()
