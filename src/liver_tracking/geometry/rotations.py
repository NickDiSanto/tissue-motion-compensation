"""Rotation construction after caller-specific input validation."""

import numpy as np


def rotation_from_unit_xyzw(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Construct a rotation from an already normalized XYZW quaternion."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
