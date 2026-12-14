"""Regression checks for opt-in preview recovery and isolated simulation handoff."""
import json
import unittest
from pathlib import Path
import numpy as np
from liver_tracking.control.core import Settings, Supervisor, Target, Decision
from liver_tracking.control.live_settle_preview import LiveSettlePreview
from liver_tracking.control.displacement import displacement_message

ROOT = Path(__file__).resolve().parents[2]

class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings(mode='continuous', lower=(-.04,)*3, upper=(.04,)*3)
        self.sup = Supervisor(self.s, np.zeros(3))
        self.sup.identity = 'a'
        self.sup.last_seq = 0
        self.sup.last_stamp = 10.
        self.sup.last_position = np.zeros(3)
        self.sup.window.append(np.zeros(3))
        self.initial = Target(np.array([.1,.2,.3]),10.,'left_optical','a',0)
        self.sup.last_packet = self.initial
        self.eye = np.eye(4)
        self.wi = np.eye(4); self.wi[:3,3] = [-.1,-.2,-.3]
        self.p = LiveSettlePreview(self.sup,self.initial,np.zeros(3))

    def step(self,k,x=.025,valid=True,identity='a',pose_age=0.,count=1):
        now = 10. + .1*k
        t = Target(np.array([.1+x,.2,.3]),now,'left_optical',identity,k,valid)
        return self.p.step(t,np.zeros(3),now-pose_age,now,.01,self.wi,self.eye,count,.04)

    def test_nonidentity_frame_settle_recovery(self):
        decisions = [self.step(k) for k in range(1,25)]
        self.assertEqual(self.p.policy.reanchors,1)
        self.assertTrue(any(d.state=='HOLD' for d in decisions))
        self.assertTrue(any(d.state=='REACQUIRE' for d in decisions))
        self.assertEqual(decisions[-1].state,'FOLLOW')
        self.assertAlmostEqual(decisions[-1].desired[0],.025)
        for d in decisions:
            if d.command is not None:
                self.assertLessEqual(np.linalg.norm(d.command),self.s.max_lead+1e-12)

    def test_stale_feedback_cannot_reanchor(self):
        for k in range(1,25):
            self.step(k,pose_age=.5)
        self.assertEqual(self.p.policy.reanchors,0)
        self.assertEqual(self.sup.state,'HOLD')

    def test_sequence_gap_restarts_settle(self):
        for k in range(1,30,2):
            self.step(k)
        self.assertEqual(self.p.policy.reanchors,0)

    def test_identity_and_modified_sequence_latch(self):
        self.step(1)
        self.assertEqual(self.step(2,identity='b').state,'FAULT')
        self.assertEqual(self.step(3).state,'FAULT')

    def test_same_sequence_changed_position_latches(self):
        self.step(1)
        self.assertEqual(self.step(1,x=.027).state,'FAULT')

    def test_outside_workspace_cannot_reanchor(self):
        for k in range(1,25):
            d=self.step(k,x=.06)
            self.assertIsNone(d.command)
        self.assertEqual(self.p.policy.reanchors,0)


