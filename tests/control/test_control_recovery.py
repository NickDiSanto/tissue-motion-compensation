import json
import unittest
from pathlib import Path
import numpy as np
from liver_tracking.control.core import Target
from evaluation.controller.replay_diagnostics import replay
from tests.control.test_control_discontinuities import trace

ROOT=Path(__file__).resolve().parents[2]


class OfflineQuarantineTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/control/controller.json').read_text())

    def run_policy(self, records):
        rows, summary=replay(records,self.cfg,tail_s=0.,policy='quarantine')
        self.assertFalse(summary['motion_authorized'])
        self.assertTrue(summary['thresholds_unchanged'])
        for r in rows:
            self.assertLessEqual(r['ideal_servo_step_mm'],.03000001)
            if r['state']!='FOLLOW':
                self.assertEqual(r['ideal_servo_step_mm'],0.)
        return rows,summary

    def test_single_outlier_requires_return_and_reacquisition(self):
        records=trace([0]*6+[25]+[0]*15)
        _,base=replay(records,self.cfg,tail_s=0.)
        self.assertEqual(base['first_fault']['reason'],'target discontinuity')
        rows,s=self.run_policy(records)
        self.assertIsNone(s['first_fault'])
        self.assertEqual(s['quarantine_entries'],1)
        self.assertEqual(s['quarantine_recoveries'],1)
        holds=[i for i,r in enumerate(rows) if 'offline quarantine' in r['reason']]
        self.assertGreaterEqual(len(holds),20)
        self.assertTrue(any(r['state']=='REACQUIRE' for r in rows[max(holds)+1:]))
        self.assertEqual(rows[-1]['state'],'FOLLOW')

    def test_persistent_jump_remains_blocked(self):
        rows,s=self.run_policy(trace([0]*6+[25]*25))
        self.assertEqual(s['quarantine_entries'],1)
        self.assertEqual(s['quarantine_recoveries'],0)
        self.assertTrue(s['quarantine_active_end'])
        first=next(i for i,r in enumerate(rows) if 'offline quarantine' in r['reason'])
        self.assertTrue(all(r['state']=='HOLD' and r['ideal_servo_step_mm']==0. for r in rows[first:]))

    def test_invalid_and_outside_workspace_do_not_release(self):
        rows,s=self.run_policy(trace([0]*6+[25]+[0]*2+[60]*10+[0]*2,invalid=(8,)))
        self.assertTrue(s['quarantine_active_end'])
        self.assertEqual(s['quarantine_recoveries'],0)
        self.assertEqual(rows[-1]['state'],'HOLD')

    def test_single_packet_cannot_count_multiple_times(self):
        rows,s=self.run_policy(trace([0]*6+[25]+[0],skip=()))
        self.assertEqual(s['quarantine_recoveries'],0)
        self.assertTrue(s['quarantine_active_end'])

    def test_identity_change_still_latches(self):
        rows,s=self.run_policy(trace([0]*6+[25]+[0]*10,changed=(8,)))
        self.assertIsNotNone(s['first_fault'])
        first=s['first_fault']['elapsed_s']
        self.assertTrue(all(r['state']=='FAULT' and r['ideal_servo_step_mm']==0 for r in rows if r['elapsed_s']>=first))

    def test_modified_sequence_still_latches(self):
        records=trace([0]*6+[25]+[0]*10)
        receipt,data=records[7]
        msg=Target.from_json(data)
        altered=Target([.001,0,.1],msg.stamp,msg.frame,msg.target_id,msg.seq)
        records.insert(8,(receipt+.01,altered.to_json()))
        rows,s=self.run_policy(records)
        self.assertIn('sequence reused',s['first_fault']['reason'])

    def test_stable_shift_outside_original_anchor_not_rebased(self):
        rows,s=self.run_policy(trace([0]*6+[25]*5+[16]*20))
        self.assertTrue(s['quarantine_active_end'])
        self.assertEqual(s['quarantine_recoveries'],0)
        self.assertEqual(rows[-1]['state'],'HOLD')
