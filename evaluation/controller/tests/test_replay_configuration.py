import os

import pytest
from pathlib import Path
import unittest
import numpy as np

if "LIVER_CONTROLLER_INPUTS" not in os.environ:
    pytest.skip("requires the original controller scene and motion inputs", allow_module_level=True)

ROOT = Path(os.environ["LIVER_CONTROLLER_INPUTS"])


class ReplayConfiguration(unittest.TestCase):
    def test_gain_experiment_preserves_simulated_step_and_lead_limits(self):
        from evaluation.controller.experiment import simulate
        _, r = simulate(ROOT, ROOT/'motions.csv', 'continuous', 7, 0., 'clean',
                        dict(gain=12.,max_speed=.006,max_step=.00006,
                             target_hz_ground_truth=100.),noise_std_m=0.)
        self.assertLessEqual(r['max_command_step_mm'], .06+1e-9)
        self.assertLessEqual(r['max_command_lead_mm'], .20+1e-9)
        self.assertEqual(r['state_samples'].get('FAULT',0),0)

