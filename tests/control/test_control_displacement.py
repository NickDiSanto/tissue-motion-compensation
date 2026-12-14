import unittest
import numpy as np
from liver_tracking.control.core import Decision, Settings, Target
from liver_tracking.control.displacement import displacement_message


class DisplacementTests(unittest.TestCase):
    def msg(self, state='FOLLOW', command=(0.00012,-0.00012,0.00006),
            dt=.01, pose_stamp=10., target_stamp=9.9, ik='IK_CHECK_PASSED',
            tool=(0.,0.,0.)):
        return displacement_message(Decision(state, 'test', command), tool, pose_stamp,
                                    10., dt, Settings(), 'psm1', 'test-run', 7,
                                    Target(np.zeros(3), target_stamp, 'world', 'point', 5,
                                           True, 1., 'vision'), ik)

    def test_signed_step_and_reference(self):
        p = self.msg()
        self.assertTrue(p['valid'])
        d = np.array(p['displacement_m'])
        self.assertGreater(d[0],0)
        self.assertLess(d[1],0)
        self.assertGreater(d[2],0)
        self.assertAlmostEqual(np.linalg.norm(d), .00003)
        np.testing.assert_allclose(np.array(p['reference_position_m']) + d, p['proposed_position_m'])
        self.assertFalse(p['motion_authorized'])
        self.assertTrue(p['simulation_only'])
        self.assertEqual(p['frame_id'], 'psm1_base')
        self.assertEqual(p['seq'],7)
        self.assertEqual(p['target_seq'],5)
        self.assertAlmostEqual(p['expires_at_s'],10.05)

    def test_speed_cap_short_cycle(self):
        self.assertAlmostEqual(np.linalg.norm(self.msg(dt=.002)['displacement_m']), .000006)

    def test_no_overshoot(self):
        np.testing.assert_allclose(self.msg(command=(.000001,0,0))['displacement_m'], [.000001,0,0])

    def test_no_action_on_hold_fault_reacquire_ik_or_stale(self):
        for kwargs in ({'state':'HOLD'}, {'state':'FAULT'}, {'state':'REACQUIRE'},
                       {'ik':'IK_REJECTED'}, {'pose_stamp':9.8}, {'target_stamp':9.},
                       {'dt':.1}, {'command':(.001,0,0)}, {'command':(float('nan'),0,0)}):
            with self.subTest(kwargs=kwargs):
                p = self.msg(**kwargs)
                self.assertFalse(p['valid'])
                self.assertEqual(p['displacement_m'], [0.,0.,0.])
                self.assertIsNone(p['expires_at_s'])
