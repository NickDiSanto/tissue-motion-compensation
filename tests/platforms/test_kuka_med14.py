import unittest
from dataclasses import replace
import numpy as np
from liver_tracking.control.core import Settings, Supervisor, Target
from liver_tracking.platforms.kuka.kuka_adapter import KukaProfile
from liver_tracking.control.kuka_cell import CellConfiguration, CellObservation, KukaCellMonitor
from liver_tracking.platforms.kuka.kuka_med_adapter import (
    AXES, MODEL, CONTROLLER, Med14Profile, Med14PreviewAdapter,
)

I4 = tuple(map(tuple, np.eye(4)))

class Med14Tests(unittest.TestCase):
    def setUp(self):
        # Synthetic fixtures only. These are NOT manufacturer joint limits.
        self.now = 100.01
        self.t = 100.0
        tip = np.eye(4); tip[2,3] = .1
        self.p = Med14Profile(KukaProfile('tool_arm', MODEL, CONTROLLER, 'offline_fixture',
            'fixture_tool', 'fixture_clock', .05, I4, tuple(map(tuple,tip))),
            'fixture_base', (-1.,)*7, (1.,)*7, 'synthetic fixture only')
        self.c = CellConfiguration(MODEL, CONTROLLER, 'fixture_safety', 'fixture_tool', 'fixture_clock', .05, .01)
        self.pose = np.eye(4); self.pose[:3,3] = [.4,0,.4]
        self.s = self.sample()

    def sample(self):
        return dict(model=MODEL, controller=CONTROLLER, tool_or_mount_id='fixture_tool', clock_id='fixture_clock',
            acquired_s=self.t, base_frame='fixture_base', position_units='m', joint_units='rad',
            joint_names=list(AXES), joint_position_rad=[0.]*7, flange_in_base_m=self.pose.copy(),
            cell=CellObservation(MODEL, CONTROLLER, 'fixture_safety', 'fixture_tool', 'fixture_clock',
                self.t, True, True, True, True, True, True, .5, .02, .02))

    def adapter(self, p=None):
        return Med14PreviewAdapter(p or self.p, KukaCellMonitor(self.c), lambda: self.s, lambda:self.now)

    def test_seven_axis_feedback_and_tool_offset(self):
        a = self.adapter(); m,t = a.measured()
        np.testing.assert_allclose(m[:3,3], [.4,0,.5]); self.assertEqual(t,self.t)
        self.assertEqual(a.last_joint_position_rad.shape,(7,))

    def test_controller_pipeline_preview_only(self):
        a=self.adapter(); m,t=a.measured(); start=m[:3,3].copy()
        sup=Supervisor(Settings(mode='continuous'), [0,0,.005])
        for i in range(3):
            self.t=100+(i+1)*.01; self.now=self.t+.005; self.s=self.sample(); m,t=a.measured()
            target=Target(start+np.array([.0005*i,0,-.005]),self.t,'fixture_base','point',i)
            d=sup.step(target,m[:3,3],t,self.now,.01,np.eye(4),np.eye(4))
        self.assertEqual(d.state,'FOLLOW')
        self.assertGreater(d.command[0], start[0])
        self.assertLessEqual(np.linalg.norm(d.command-start), .00003+1e-12)
        rec=a.propose(d.command,m[:3,:3]); self.assertFalse(rec['motion_authorized'])
        self.assertFalse(rec['ik_validated']); self.assertFalse(rec['valid_for_execution'])
        with self.assertRaises(ValueError): a.candidate_joints(d.command)
        with self.assertRaises(ValueError): a.send_position(d.command)

    def test_reject_bad_state_and_latch(self):
        for bad in (dict(joint_position_rad=[0]*6), dict(joint_position_rad=[0]*8),
                    dict(joint_position_rad=[0]*6+[2]), dict(joint_position_rad=[0]*6+[float('nan')]),
                    dict(joint_position_rad=[0]*6+[True]),dict(joint_names=list(reversed(AXES))),
                    dict(joint_units='deg'), dict(position_units='mm'), dict(base_frame='wrong'),
                    dict(model='dVRK'), dict(controller='KRC4'), dict(acquired_s=99.), dict(flange_krl={})):
            self.s=self.sample(); self.s.update(bad); a=self.adapter()
            with self.assertRaises(ValueError, msg=str(bad)): a.measured()
            self.s=self.sample()
            with self.assertRaises(ValueError): a.measured()

    def test_profile_mismatch(self):
        with self.assertRaises(ValueError): self.adapter(replace(self.p, robot=replace(self.p.robot, model='other')))
        with self.assertRaises(ValueError): self.adapter(replace(self.p, joint_upper_rad=(0.,)*6))
        with self.assertRaises(ValueError): self.adapter(replace(self.p, limits_source=''))

    def test_stale_preview_and_same_stamp_change(self):
        a=self.adapter(); m,_=a.measured(); self.now+=.2
        with self.assertRaises(ValueError): a.propose(m[:3,3],m[:3,:3])
        self.now=100.01; self.s=self.sample(); a=self.adapter(); a.measured()
        self.s['joint_position_rad'][0]=.01
        with self.assertRaises(ValueError): a.measured()

    def test_cell_veto_retained(self):
        self.s['cell']=replace(self.s['cell'],estop_clear=False)
        with self.assertRaises(ValueError): self.adapter().measured()

    def test_phantom_role_read_only(self):
        a=self.adapter(replace(self.p,robot=replace(self.p.robot,role='phantom_carrier')))
        m,t=a.liver_world(); np.testing.assert_allclose(m[:3,3],[.4,0,.5]); self.assertEqual(t,self.t)
        with self.assertRaises(ValueError): a.propose([.4,0,.5],np.eye(3))

if __name__=='__main__': unittest.main()
