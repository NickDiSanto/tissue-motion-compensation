import os

import pytest
from pathlib import Path
import unittest

import numpy as np

from liver_tracking.control.geometry import load_obj

if "LIVER_CONTROLLER_INPUTS" not in os.environ:
    pytest.skip("requires the original controller scene and motion inputs", allow_module_level=True)

ROOT = Path(os.environ["LIVER_CONTROLLER_INPUTS"])


class MeshTests(unittest.TestCase):
    def test_real_group_mesh_units(self):
        v, f, h = load_obj(ROOT / "Liver/high_res/Liver_scaled_from_mesh_0000.obj")
        self.assertAlmostEqual(np.ptp(v[:, 0]), 0.164)
        self.assertGreater(len(f), 100)
        self.assertEqual(len(h), 64)

