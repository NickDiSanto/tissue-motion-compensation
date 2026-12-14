import json
import math
import unittest
from pathlib import Path

import numpy as np

from liver_tracking.control.core import Target
from evaluation.controller.replay_diagnostics import replay
from tests.control.test_control_discontinuities import trace

ROOT = Path(__file__).resolve().parents[2]


def wave(n, amp_mm=25., hz=1.5, start_k=0):
    return [amp_mm * math.sin(2 * math.pi * hz * (start_k + k) * 0.1) for k in range(n)]


class SettleReanchorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / 'configs/control/controller.json').read_text())

    def run_policy(self, records, **extra):
        cfg = {**self.cfg, **extra}
        rows, s = replay(records, cfg, tail_s=0., policy='settle')
        self.assertFalse(s['motion_authorized'])
        self.assertTrue(s['thresholds_unchanged'])
        for r in rows:
            self.assertLessEqual(r['ideal_servo_step_mm'], .03000001)
            if r['state'] != 'FOLLOW':
                self.assertEqual(r['ideal_servo_step_mm'], 0.)
        return rows, s

    def test_settled_displacement_reanchors_only_after_dwell(self):
        # 25 mm step that then stays put: V10 blocks forever, V11 re-anchors.
        rows, s = self.run_policy(trace([0] * 6 + [25] * 40))
        self.assertIsNone(s['first_fault'])
        self.assertEqual(s['settle_reanchors'], 1)
        self.assertFalse(s['quarantine_active_end'])
        ev = s['reanchor_events'][0]
        self.assertGreaterEqual(ev['dwell_samples'], 8)
        # First message of the step is k=6 at t=10.7; dwell 1 s => not before ~11.7 s
        self.assertGreaterEqual(ev['elapsed_stamp_s'], 11.7 - 1e-6)
        first_q = next(i for i, r in enumerate(rows) if 'offline quarantine' in r['reason'])
        first_follow_after = next(i for i, r in enumerate(rows) if i > first_q and r['state'] == 'FOLLOW')
        self.assertTrue(any(r['state'] == 'REACQUIRE' for r in rows[first_q:first_follow_after]))
        self.assertEqual(rows[-1]['state'], 'FOLLOW')

    def test_ongoing_oscillation_never_reanchors(self):
        rows, s = self.run_policy(trace([0] * 6 + wave(60)))
        self.assertEqual(s['settle_reanchors'], 0)
        self.assertTrue(s['quarantine_active_end'])

    def test_oscillation_then_rest_reanchors_at_rest(self):
        xs = [0] * 6 + wave(40) + [18] * 20
        rows, s = self.run_policy(trace(xs))
        self.assertEqual(s['settle_reanchors'], 1)
        self.assertAlmostEqual(s['reanchor_events'][0]['position_m'][0], 0.018, places=6)

    def test_jitter_above_stability_radius_never_reanchors(self):
        xs = [0] * 6 + [25 + (1.6 if k % 2 else -1.6) for k in range(40)]
        _, s = self.run_policy(trace(xs))
        self.assertEqual(s['settle_reanchors'], 0)
        self.assertTrue(s['quarantine_active_end'])

    def test_rest_outside_workspace_never_reanchors(self):
        _, s = self.run_policy(trace([0] * 6 + [60] * 40))
        self.assertEqual(s['settle_reanchors'], 0)
        self.assertTrue(s['quarantine_active_end'])

    def test_rest_beyond_following_bound_never_reanchors(self):
        # Inside a widened what-if workspace but 45 mm from the held tool.
        _, s = self.run_policy(trace([0] * 6 + [45] * 40), workspace_radius_about_start_m=0.08)
        self.assertEqual(s['settle_reanchors'], 0)

    def test_invalid_frames_and_gaps_restart_the_dwell(self):
        xs = [0] * 6 + [25] * 40
        # Invalid sample every 6th message keeps any run shorter than 8 samples.
        bad = tuple(range(12, 46, 6))
        _, s = self.run_policy(trace(xs, invalid=bad))
        self.assertEqual(s['settle_reanchors'], 0)
        _, s = self.run_policy(trace(xs, skip=tuple(range(12, 46, 6))))
        self.assertEqual(s['settle_reanchors'], 0)

    def test_identity_change_still_latches(self):
        # Identity change inside the dwell: latch, never re-anchor.
        rows, s = self.run_policy(trace([0] * 6 + [25] * 30, changed=(10,)))
        self.assertIsNotNone(s['first_fault'])
        self.assertEqual(s['settle_reanchors'], 0)
        # Identity change after a re-anchor: still latches, no motion afterwards.
        rows, s = self.run_policy(trace([0] * 6 + [25] * 40, changed=(30,)))
        self.assertIsNotNone(s['first_fault'])
        first = next(i for i, r in enumerate(rows) if r['state'] == 'FAULT')
        self.assertTrue(all(r['state'] == 'FAULT' and r['ideal_servo_step_mm'] == 0. for r in rows[first:]))

    def test_longer_dwell_delays_reanchor(self):
        _, a = self.run_policy(trace([0] * 6 + [25] * 40), settle_dwell_s=1.0)
        _, b = self.run_policy(trace([0] * 6 + [25] * 40), settle_dwell_s=2.0)
        self.assertGreater(b['reanchor_events'][0]['elapsed_stamp_s'],
                           a['reanchor_events'][0]['elapsed_stamp_s'] + 0.9)

    def test_invalid_settle_parameters_rejected(self):
        with self.assertRaises(ValueError):
            self.run_policy(trace([0] * 6 + [25] * 10), settle_min_samples=2)
        with self.assertRaises(ValueError):
            self.run_policy(trace([0] * 6 + [25] * 10), settle_dwell_s=0.)

    def test_v10_quarantine_behaviour_unchanged(self):
        rows, s = replay(trace([0] * 6 + [25] * 25), self.cfg, tail_s=0., policy='quarantine')
        self.assertTrue(s['quarantine_active_end'])
        self.assertEqual(s.get('settle_reanchors', 0), 0)


if __name__ == '__main__':
    unittest.main()
