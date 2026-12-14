import json
import unittest
from pathlib import Path
import numpy as np
from liver_tracking.control.core import Target
from evaluation.controller.replay_diagnostics import replay, demo_records

ROOT = Path(__file__).resolve().parents[2]


def trace(xs, invalid=(), skip=(), changed=()):
    """Millimetre X positions, 10 Hz, with 1 s extra acquisition gap on request."""
    out = []
    t = 10.
    for k, x in enumerate(xs):
        t += 1. if k in skip else .1
        msg = Target(np.array([x/1000.,0,.1]),t,'left_optical',
                     'different' if k in changed else 'original',k,valid=k not in invalid)
        out.append((t,msg.to_json()))
    return out


class V9ReviewTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT/'configs/control/controller.json').read_text())

    def run_review(self, records):
        rows,s = replay(records,self.cfg,tail_s=0.,policy='review')
        self.assertFalse(s['motion_authorized'])
        self.assertTrue(s['thresholds_unchanged'])
        for row in rows:
            self.assertLessEqual(row['ideal_servo_step_mm'],.03000001)
            if row['state']!='FOLLOW':
                self.assertEqual(row['ideal_servo_step_mm'],0.)
        return rows,s

    def test_review_retains_genuine_jump_latch_and_identity(self):
        for records,reason in [(demo_records(scenario='jump'),'target discontinuity'),
                               (trace([0]*10,changed=(5,)),'target identity changed; restart/reselect required')]:
            rows,s=self.run_review(records)
            f=s['first_fault']
            self.assertEqual(f['reason'],reason)
            self.assertTrue(all(r['state']=='FAULT' for r in rows if r['elapsed_s']>=f['elapsed_s']))

    def test_excessive_error_hold_and_reacquisition(self):
        # All adjacent movements are below the jump threshold. The target's
        # diagonal displacement exceeds the error limit while still in the box.
        r=[]
        for k,v in enumerate([0]*6+[8,16,24,32,36]+[36]*6+[28,20,12,4,0]+[0]*12):
            t=10+k*.1
            r.append((t,Target([v/1000,v/1000,.1],t,'left_optical','a',k).to_json()))
        _,base=replay(r,self.cfg,tail_s=0.)
        self.assertEqual(base['first_fault']['reason'],'following discrepancy exceeds configured bound')
        rows,s=self.run_review(r)
        self.assertIsNone(s['first_fault'])
        self.assertGreater(s['lag_hold_ticks'],0)
        held=[i for i,x in enumerate(rows) if x['reason']=='following discrepancy: review HOLD']
        self.assertTrue(all(rows[i]['ideal_servo_step_mm']==0 for i in held))
        self.assertTrue(any(x['state']=='FOLLOW' for x in rows[max(held)+1:]))
        self.assertTrue(any(x['state']=='REACQUIRE' for x in rows[max(held)+1:]))

    def test_workspace_continuity_witness(self):
        # Choose a diagonal workspace excursion: leave the box across the X
        # face, then return at a different Y, with bounded adjacent jumps.
        positions=[(0,0)]*6+[(10,0),(20,0),(30,0),(39,0),(42,0),(42,10),(42,20),(42,29),(39,29)]+[(39,29)]*4+[(30,25),(20,20),(10,10),(0,0)]+[(0,0)]*10
        r=[(10+k*.1,Target([x/1000,y/1000,.1],10+k*.1,'left_optical','a',k).to_json()) for k,(x,y) in enumerate(positions)]
        # The baseline may latch from lag before the workspace excursion, so
        # the candidate's explicit evidence and non-motion are the invariants.
        rows,s=self.run_review(r)
        self.assertGreater(s['reviewed_stale_anchors'],0)
        self.assertIsNone(s['first_fault'])
        self.assertTrue(any(x['reason']=='target outside configured workspace' for x in rows))
        self.assertEqual(rows[-1]['state'],'FOLLOW')

    def test_gap_cannot_witness_continuity(self):
        positions=[(0,0)]*6+[(10,0),(20,0),(30,0),(39,0),(42,0),(42,10),(42,20),(42,29),(39,29)]+[(39,29)]*5
        r=[];t=10.
        for k,(x,y) in enumerate(positions):
            t+=1. if k==12 else .1
            r.append((t,Target([x/1000,y/1000,.1],t,'left_optical','a',k).to_json()))
        _,s=self.run_review(r)
        self.assertEqual(s['reviewed_stale_anchors'],0)
        self.assertEqual(s['first_fault']['reason'],'target discontinuity')

    def test_normal_dropout_recovers(self):
        _,s=self.run_review(demo_records())
        self.assertIsNone(s['first_fault'])
        self.assertGreater(s['state_samples']['FOLLOW'],0)
