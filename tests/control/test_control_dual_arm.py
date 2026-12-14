import json
import unittest
from pathlib import Path

import numpy as np

from liver_tracking.control.core import Decision
from liver_tracking.control.dual_arm import DualArmCoordinator
from evaluation.controller.replay_diagnostics import replay_steps, replay
from tests.control.test_control_discontinuities import trace

ROOT = Path(__file__).resolve().parents[2]


class FakeSup:
    def __init__(self):
        self.holds = []

    def hold(self, reason):
        d = Decision('HOLD', reason)
        self.holds.append(d)
        return d


def step(state, command, tool, sup, now=0.):
    d = Decision(state, 'x', None if command is None else np.array(command, float))
    return dict(now=now, decision=d, tool=np.array(tool, float), hold=sup.hold)


class CoordinatorUnitTests(unittest.TestCase):
    def test_fault_couples_and_latches(self):
        c = DualArmCoordinator(0.01)
        a, b = FakeSup(), FakeSup()
        out = c.arbitrate(step('FAULT', None, [0, 0, 0], a), step('FOLLOW', [.1, 0, 0], [.1, 0, 0], b))
        self.assertIsNone(out[0])
        self.assertEqual(out[1].state, 'HOLD')
        # Partner recovers later: still held, latched for the run.
        out = c.arbitrate(step('FOLLOW', [0, 0, 0], [0, 0, 0], a), step('FOLLOW', [.1, 0, 0], [.1, 0, 0], b))
        self.assertTrue(all(o is not None and o.state == 'HOLD' for o in out))

    def test_separation_holds_only_moving_arms(self):
        c = DualArmCoordinator(0.01)
        a, b = FakeSup(), FakeSup()
        out = c.arbitrate(step('FOLLOW', [0.005, 0, 0], [0.004, 0, 0], a), step('HOLD', None, [0, 0, 0], b))
        self.assertEqual(out[0].state, 'HOLD')
        self.assertIsNone(out[1])
        self.assertEqual(c.separation_holds, 1)
        out = c.arbitrate(step('FOLLOW', [0.02, 0, 0], [0.02, 0, 0], a), step('HOLD', None, [0, 0, 0], b))
        self.assertEqual(out, [None, None])

    def test_lockstep(self):
        c = DualArmCoordinator(0.01, require_both_following=True)
        a, b = FakeSup(), FakeSup()
        out = c.arbitrate(step('FOLLOW', [0, 0, 0], [0, 0, 0], a), step('REACQUIRE', None, [.1, 0, 0], b))
        self.assertEqual(out[0].state, 'HOLD')

    def test_uninitialized_partner_holds_other(self):
        c = DualArmCoordinator(0.01)
        a = FakeSup()
        out = c.arbitrate(step('FOLLOW', [0, 0, 0], [0, 0, 0], a), None)
        self.assertEqual(out[0].state, 'HOLD')

    def test_invalid_separation_rejected(self):
        for v in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                DualArmCoordinator(v)


class GeneratorContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / 'configs/control/controller.json').read_text())

    def test_generator_matches_replay(self):
        recs = trace([0] * 6 + [25] * 30)
        rows, s = replay(recs, self.cfg, tail_s=0., policy='settle')
        g = replay_steps(recs, self.cfg, 0., None, 'settle')
        try:
            next(g)
            while True:
                g.send(None)
        except StopIteration as stop:
            rows2, s2 = stop.value
        self.assertEqual([r['state'] for r in rows], [r['state'] for r in rows2])

    def test_override_must_be_a_hold_from_hold(self):
        g = replay_steps(trace([0] * 10), self.cfg, 0., None, 'baseline')
        item = next(g)
        while item is None:
            item = g.send(None)
        with self.assertRaises(ValueError):
            g.send(Decision('FOLLOW', 'forged', np.zeros(3)))

    def test_override_forces_zero_motion(self):
        g = replay_steps(trace([0.1 * k for k in range(40)]), self.cfg, 0., None, 'baseline')
        item = next(g)
        try:
            while True:
                item = g.send(None if item is None else item['hold']('test hold'))
        except StopIteration as stop:
            rows, _ = stop.value
        self.assertTrue(all(r['ideal_servo_step_mm'] == 0. for r in rows))
        self.assertTrue(all(r['state'] != 'FOLLOW' for r in rows))


if __name__ == '__main__':
    unittest.main()
