"""Disparity and 3D reconstruction from a rectified stereo pair.

Coordinate frame and units (used throughout the project):
  3D points are in METERS in the RECTIFIED LEFT camera frame -- the frame that
  the calibration's Q matrix reprojects into: x to the right, y down (image
  rows), z forward along the optical axis. "Left" means the physical left
  camera (see ``StereoCalibration.meta['swap_lr']``).

Disparity convention: d = x_left - x_right > 0, in pixels; depth Z = f * B / d.

Tune the disparity range and matching settings for the input camera and motion.
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_disparity(rect_l: np.ndarray, rect_r: np.ndarray, *, min_disparity: int,
                      num_disparities: int, block_size: int = 5, presmooth_sigma: float = 0.0,
                      uniqueness_ratio: int = 10, speckle_window: int = 100,
                      speckle_range: int = 2) -> np.ndarray:
    """Dense disparity with OpenCV StereoSGBM.

    The search range [min_disparity, min_disparity + num_disparities) depends on
    the camera baseline and scene depth (d = f * B / Z), so it has no default:
    it must cover the scene, because content outside the range produces wrong
    in-range values rather than invalid pixels. ``presmooth_sigma`` > 0 applies
    a Gaussian blur before matching, which together with a larger
    ``block_size`` trades detail for robustness on noisy images.

    Returns float32 disparity in pixels (sub-pixel), NaN where invalid.
    """
    if num_disparities % 16:
        raise ValueError("num_disparities must be a multiple of 16")
    gray = [x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (rect_l, rect_r)]
    if presmooth_sigma > 0:
        gray = [cv2.GaussianBlur(g, (0, 0), presmooth_sigma) for g in gray]
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disparity, numDisparities=num_disparities, blockSize=block_size,
        # Standard smoothness penalties recommended by OpenCV for 1-channel input.
        P1=8 * block_size ** 2, P2=32 * block_size ** 2,
        disp12MaxDiff=1,                       # left-right consistency check
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=speckle_window, speckleRange=speckle_range,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(gray[0], gray[1]).astype(np.float32) / 16.0  # fixed-point -> px
    # SGBM marks invalid pixels with min_disparity - 1. Matches within 1 px of
    # either end of the search range are also dropped: the cost minimum sits on
    # the range boundary, so the true match is probably outside it (otherwise
    # these show up as flat "walls" of false points at the min/max depth).
    disp[(disp < min_disparity + 1) | (disp > min_disparity + num_disparities - 2)] = np.nan
    return disp


def disparity_to_points(disparity: np.ndarray, Q: np.ndarray, mask: np.ndarray | None = None,
                        image: np.ndarray | None = None
                        ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Reproject valid disparities to 3D.

    Args:
      disparity: HxW float disparity in px, NaN = invalid.
      Q: 4x4 reprojection matrix from ``cv2.stereoRectify`` (meters).
      mask: optional HxW bool; only these pixels are kept.
      image: optional HxW BGR rectified-left image for per-point colors.

    Returns ``(points, colors, pixels)``: (N,3) float64 meters, (N,3) RGB in
    [0,1] or None, and (N,2) int (u, v) pixel coordinates of each point.
    """
    xyz = cv2.reprojectImageTo3D(np.nan_to_num(disparity, nan=0.0), Q)
    keep = np.isfinite(disparity) & (xyz[..., 2] > 0)
    if mask is not None:
        keep &= mask.astype(bool)
    v, u = np.nonzero(keep)
    points = xyz[v, u].astype(np.float64)
    colors = None
    if image is not None:
        colors = image[v, u][:, ::-1].astype(np.float64) / 255.0  # BGR -> RGB
    return points, colors, np.stack([u, v], axis=1)


def project_points(points: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Project (N,3) points (meters, rectified-left frame) to (N,2) pixel
    coordinates with a 3x4 projection matrix (the calibration's ``P1``)."""
    uvw = points @ P[:, :3].T + P[:, 3]
    return uvw[:, :2] / uvw[:, 2:3]
