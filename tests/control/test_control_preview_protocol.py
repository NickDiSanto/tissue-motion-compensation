import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from liver_tracking.control.feedback_contract import FeedbackSnapshot
from liver_tracking.control.preview_routing import PreviewRouting
from evaluation.controller.replay_diagnostics import demo_records, replay, load_messages

ROOT = Path(__file__).resolve().parents[2]

class OfflineV6Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/control/controller.json').read_text())

    def test_dropout_recovers_without_reset(self):
        rows,s=replay(demo_records(),self.cfg)
        self.assertIsNone(s['first_fault'])
        self.assertTrue(any(r['state']=='HOLD' and 1<=r['elapsed_s']<1.6 for r in rows))
        self.assertTrue(any(r['state']=='FOLLOW' and 1.8<=r['elapsed_s']<4 for r in rows))

    def test_discontinuity_reports_first_measurement_and_latches(self):
        rows,s=replay(demo_records(scenario='jump'),self.cfg)
        fault=s['first_fault']
        self.assertEqual(fault['reason'],'target discontinuity')
        self.assertGreater(fault['candidate_jump_mm'],15)
        self.assertTrue(all(r['state']=='FAULT' for r in rows if r['elapsed_s']>=fault['elapsed_s']))

    def test_following_error_reports_measurement_and_latches(self):
        rows,s=replay(demo_records(scenario='following'),self.cfg)
        self.assertEqual(s['first_fault']['reason'],'following discrepancy exceeds configured bound')
        self.assertGreater(s['first_fault']['candidate_following_error_mm'],40)
        self.assertLess(s['first_fault']['candidate_jump_mm'],15)
        self.assertFalse(s['motion_authorized'])

    def test_recorded_message_format_and_topic_filter(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'targets.jsonl'
            sample=demo_records()[:5]
            path.write_text('\n'.join(json.dumps(dict(recv_s=t,topic=topic,data=data)) for t,data in sample for topic in ('/liver_tracking/target','/liver_tracking/target_2')))
            self.assertEqual(load_messages(path,'/liver_tracking/target_2'),sample)

    def test_preview_routes_disjoint(self):
        first=PreviewRouting('psm1','/liver_tracking/target','/liver_control')
        second=PreviewRouting('psm2','/liver_tracking/target_2','/liver_control/psm2')
        self.assertNotEqual(first.node,second.node)
        self.assertFalse({first.preview,first.status,first.displacement}&{second.preview,second.status,second.displacement})
        with self.assertRaises(ValueError):
            PreviewRouting('psm2','/liver_control/psm2/preview','/liver_control/psm2')

    def test_offline_feedback_contract_has_no_actuation(self):
        f=FeedbackSnapshot.from_dict(dict(base_frame='example_base',stamp_s=10.,tool_in_base=np.eye(4),world_from_base=np.eye(4)))
        pose,stamp=f.measured(); self.assertEqual(stamp,10.)
        pose[0,3]=1
        self.assertEqual(f.measured()[0][0,3],0)
        with self.assertRaises(ValueError): f.candidate_joints([0,0,0])
        with self.assertRaises(ValueError): f.send_position([0,0,0])

    def test_offline_feedback_rejects_invalid_pose(self):
        with self.assertRaises(ValueError):
            FeedbackSnapshot.from_dict(dict(base_frame='example_base',stamp_s=10.,tool_in_base=np.zeros((4,4)),world_from_base=np.eye(4)))


    def test_separate_replay_state_after_other_target_fault(self):
        _, first = replay(demo_records(scenario='jump'),self.cfg)
        second_cfg = {**self.cfg,'arm':'psm2'}
        _, second = replay(demo_records(scenario='dropout'),second_cfg)
        self.assertIsNotNone(first['first_fault'])
        self.assertIsNone(second['first_fault'])
        self.assertGreater(second['state_samples']['FOLLOW'],0)
