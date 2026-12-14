"""Deterministic stereo image fixture with known metric plane motion."""

import cv2
import numpy as np

from liver_tracking.geometry.calibration import StereoCalibration, compute_rectification
from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig


# A textured plane rendered by exact stereo homographies. The texture is generated from a fixed seed.
F, W, H, B, Z = 600.0, 640, 480, 0.006, 0.15         # disparity f B / Z = 24 px
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
CFG = {"stereo": {"min_disparity": 0, "num_disparities": 48, "block_size": 9, "presmooth_sigma": 1.0},
       "liver_mask": {"hsv_hue": [115, 179], "min_saturation": 60, "min_value": 25, "open_kernel_px": 5, "close_kernel_px": 9},
       "targets": {"pixels": {}}}


def _calib():
    c = StereoCalibration(image_size=(W, H), K1=K, D1=np.zeros(5), K2=K, D2=np.zeros(5), R=np.eye(3),
                          T=np.array([[-B], [0], [0]]))
    return compute_rectification(c)


def render_scene(seed=0):
    """BGR texture: a purple 'liver' ellipse (hue 150) on a grey textured background."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 1.5)
    tex = np.clip((tex - tex.mean()) / tex.std() * 50 + 150, 30, 255).astype(np.uint8)
    inside = np.zeros((H, W), np.uint8)
    cv2.ellipse(inside, (W // 2, H // 2), (230, 170), 0, 0, 360, 1, -1)
    hsv = np.dstack([np.full((H, W), 150, np.uint8), np.where(inside > 0, 160, 10).astype(np.uint8), tex])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def known_pose(rot_deg=(0, 0, 0), t_mm=(0, 0, 0)):
    """Rigid motion about the plane centre (0, 0, Z)."""
    c = np.array([0, 0, Z])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.radians(np.asarray(rot_deg, float)))[0]
    T[:3, 3] = c - T[:3, :3] @ c + np.asarray(t_mm, float) / 1000
    return T


def stereo_views(img, T):
    """Left and right views of the plane z = Z moved by T (exact homographies)."""
    out = []
    for tx in (0.0, -B):
        A = np.eye(4)
        A[0, 3] = tx
        M = A @ T
        Hm = K @ (M[:3, :3] + np.outer(M[:3, 3], [0, 0, 1]) / Z) @ np.linalg.inv(K)
        out.append(cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128)))
    return out


def fixture_runtime(**rc):
    base = dict(reference_frames=5, max_reference_interval_s=0.2, pose_rate_hz=10.0, lk_gap_reset_s=0.5,
                target_source="anatomical")
    return RigidRuntime(CFG, _calib(), RuntimeConfig(**{**base, **rc}))
