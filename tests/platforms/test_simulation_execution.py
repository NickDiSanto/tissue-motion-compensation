"""Regression checks for opt-in preview recovery and isolated simulation handoff."""
import json
import unittest
from pathlib import Path
import numpy as np
from liver_tracking.control.core import Settings, Supervisor, Target, Decision
from liver_tracking.control.live_settle_preview import LiveSettlePreview
from liver_tracking.control.displacement import displacement_message
from liver_tracking.platforms.ambf.sim_execution import SimExecution, check_sim_profile

ROOT = Path(__file__).resolve().parents[2]

class MemorySim:
    def __init__(self):
        self.p = np.zeros(3)
        self.stamp = 10.
        self.moves=[]
        self.holds=0
    def measured(self):
        m=np.eye(4); m[:3,3]=self.p
        return m,self.stamp
    def sim_send_position(self,pos,now,settings):
        self.p=pos.copy(); self.moves.append(self.p.copy())
    def sim_hold(self,now,settings):
        self.holds+=1

class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.s=Settings()
        self.r=MemorySim()
        self.g=SimExecution(self.r,self.s)
    def action(self,seq=0,now=10.,state='FOLLOW'):
        t=Target(np.zeros(3),now,'world','a',seq)
        d=Decision(state,'test',self.r.p+np.array([.00002,0,0]) if state=='FOLLOW' else None)
        return displacement_message(d,self.r.p,now,now,.01,self.s,'psm1','run',seq,t,'IK_CHECK_PASSED')
    def test_profile_denies_missing_and_two_arm(self):
        cfg=json.loads((ROOT/'configs/control/controller.json').read_text())
        with self.assertRaises(ValueError): check_sim_profile(cfg,'psm1','vision')
        cfg['calibration_confirmed']=True
        cfg['simulation_execution']={k: True for k in ('isolated_ambf_confirmed','single_command_owner_confirmed','independent_watchdog_confirmed','workspace_reviewed')}
        cfg['simulation_execution']['max_joint_step_native']=[.001]*6
        with self.assertRaises(ValueError): check_sim_profile(cfg,'psm2','vision')
        np.testing.assert_allclose(check_sim_profile(cfg,'psm1','vision'),[.001]*6)
        cfg['max_speed']=.006
        with self.assertRaises(ValueError): check_sim_profile(cfg,'psm1','vision')
    def test_move_hold_and_recover_without_accumulation(self):
        self.assertEqual(self.g.tick(self.action(),10.,.01),'SIM_SENT')
        self.r.stamp=10.01
        self.assertTrue(self.g.tick(self.action(1,10.01,'HOLD'),10.01,.01).startswith('BLOCKED'))
        self.assertEqual(len(self.r.moves),1)
        self.r.stamp=10.02
        self.assertEqual(self.g.tick(self.action(2,10.02),10.02,.01),'SIM_SENT')
        self.assertAlmostEqual(self.r.p[0],.00004)
    def test_invalid_reference_and_expiry_do_not_move(self):
        a=self.action(); self.r.p[0]=.001
        self.assertTrue(self.g.tick(a,10.,.01).startswith('BLOCKED'))
        self.assertFalse(self.r.moves)
        self.r.stamp=10.1
        a=self.action(1,10.01)
        self.assertTrue(self.g.tick(a,10.1,.01).startswith('BLOCKED'))
        self.assertFalse(self.r.moves)
    def test_fault_stays_blocked_and_cannot_send(self):
        self.g.tick(self.action(state='FAULT'),10.,.01)
        self.r.stamp=10.01
        self.g.tick(self.action(1,10.01),10.01,.01)
        self.assertFalse(self.r.moves)
        self.assertEqual(self.g.fault,'controller FAULT')
    def test_oversized_and_duplicate_proposals_denied(self):
        a=self.action(); a['displacement_m']=[.001,0,0]; a['proposed_position_m']=[.001,0,0]
        self.g.tick(a,10.,.01)
        self.assertFalse(self.r.moves)
        self.assertIsNotNone(self.g.fault)
        self.g=SimExecution(self.r,self.s)
        a=self.action(); self.g.tick(a,10.,.01); self.g.tick(a,10.01,.01)
        self.assertEqual(len(self.r.moves),1)
        self.assertIsNotNone(self.g.fault)
    def test_stale_measured_state_latches(self):
        self.r.stamp=9.
        self.g.tick(self.action(),10.,.01)
        self.assertFalse(self.r.moves)
        self.assertEqual(self.g.fault,'stale simulator feedback')
