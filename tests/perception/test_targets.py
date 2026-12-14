"""Tests for virtual tool-target lookup and compensation."""

import cv2
import numpy as np

from liver_tracking.geometry.disparity import disparity_to_points
from liver_tracking.targeting.anatomy import target_positions, transform_points

F, CX, CY, B = 1800.0, 960.0, 540.0, 0.006
Q = np.array([[1, 0, 0, -CX], [0, 1, 0, -CY], [0, 0, 0, F], [0, 0, 1 / B, 0]], float)


def test_transform_points_applies_known_transform():
    pts = np.array([[0.0, 0.0, 0.25], [0.01, -0.02, 0.24]])
    T = np.eye(4)
    T[:3, 3] = [0.002, -0.018, 0.024]
    np.testing.assert_allclose(transform_points(T, pts), pts + T[:3, 3])  # translation only

    R = cv2.Rodrigues(np.array([0.0, 0.0, np.pi / 2]))[0]  # 90 deg about z
    T[:3, :3] = R
    np.testing.assert_allclose(transform_points(T, pts), pts @ R.T + T[:3, 3])


def test_target_positions_exact_and_local_fallback():
    disp = np.full((200, 300), 45.0, np.float32)
    disp[100, 150] = np.nan  # invalid exact pixel -> local median of neighbours
    pts, lookup = target_positions(np.array([[50, 60], [150, 100]]), disp, Q, window_px=5)
    assert lookup == ["exact", "local median"]
    ref, _, pix = disparity_to_points(disp, Q)
    i = np.flatnonzero((pix[:, 0] == 50) & (pix[:, 1] == 60))[0]
    np.testing.assert_allclose(pts[0], ref[i])            # same as the point cloud
    np.testing.assert_allclose(pts[1, 2], F * B / 45.0)  # depth from neighbours
