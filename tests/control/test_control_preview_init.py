import unittest
from dataclasses import replace
import numpy as np
from liver_tracking.control.core import Settings, Target
from liver_tracking.control.preview_init import initialize_target


class PreviewInitTests(unittest.TestCase):
    def setUp(self):
        self.target = Target([0.01, 0, 0], 9.95, 'left_optical', 'nick', 0)
        self.tool = np.array([0.02, 0, 0.005])
        self.wi = np.eye(4)
        self.wi[0, 3] = 0.03
        self.bw = np.eye(4)
        self.bw[0, 3] = -0.02

    def init(self, target=None, pose=9.99, limit=0.05, wi=None):
        return initialize_target(self.target if target is None else target, self.tool,
                                 pose, 10, self.wi if wi is None else wi,
                                 self.bw, Settings(), limit)

    def test_transformed_target_and_preserved_offset(self):
        p, offset = self.init()
        np.testing.assert_allclose(p, [0.02,0,0])
        np.testing.assert_allclose(offset, [0,0,0.005], atol=1e-12)
        np.testing.assert_allclose(p+offset, self.tool)

    def test_reject_bad_targets(self):
        for target in (replace(self.target, valid=False), replace(self.target, confidence=.5),
                       replace(self.target, stamp=8), replace(self.target, stamp=11),
                       replace(self.target, source='sim_ground_truth')):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.init(target)

    def test_reject_stale_pose(self):
        with self.assertRaisesRegex(ValueError, 'stale tool'):
            self.init(pose=9)

    def test_reject_excessive_offset(self):
        with self.assertRaisesRegex(ValueError, 'distance'):
            self.init(limit=.001)

    def test_reject_bad_transform(self):
        with self.assertRaises(ValueError):
            self.init(wi=np.zeros((4,4)))
