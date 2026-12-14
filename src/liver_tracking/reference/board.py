"""Checkerboard consistency checks on an organized RGB-D reference."""

from __future__ import annotations
import cv2
import numpy as np
from liver_tracking.geometry.calibration import StereoCalibration
from liver_tracking.geometry.depth import pixel_rays

def board_corner_points(image: np.ndarray, xyz_m: np.ndarray, calib: StereoCalibration, pattern: tuple[int, int]):
    """Sub-pixel checkerboard corners (OpenCV order), their depth and their depth-derived 3-D points in the colour
    optical frame (NaN where depth is missing), or None when the board is not found."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)).reshape(-1, 2)
    z = xyz_m[..., 2].astype(np.float32)
    zc = cv2.remap(z, corners[:, 0].astype(np.float32).reshape(-1, 1), corners[:, 1].astype(np.float32).reshape(-1, 1),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).ravel().astype(float)
    rays = pixel_rays(calib.K1, calib.D1, calib.image_size)
    rc = np.stack([cv2.remap(rays[..., k].astype(np.float32), corners[:, 0].astype(np.float32).reshape(-1, 1),
                             corners[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).ravel() for k in range(3)], 1)
    P = rc * zc[:, None]
    return corners, zc, P


def metric_board_check(image: np.ndarray, xyz_m: np.ndarray, calib: StereoCalibration, pattern: tuple[int, int],
                       square_m: float) -> dict:
    """Reference-reconstruction scale check on a flat checkerboard of KNOWN square size seen by the same camera with
    the same settings: (1) the depth-derived 3-D corners' neighbour distances vs the printed square (scale of depth +
    intrinsics), (2) their planarity, (3) the board distance from the intrinsics alone (solvePnP on the corners) vs
    from depth. Independent of the tracker; says nothing about tracking accuracy or the camera-to-robot transform."""
    found = board_corner_points(image, xyz_m, calib, pattern)
    if found is None:
        return {"ok": False, "reason": f"checkerboard {pattern[0]}x{pattern[1]} inner corners not found"}
    corners, zc, P = found
    cols, rows_ = pattern
    grid = P.reshape(rows_, cols, 3)
    d = np.concatenate([np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(), np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()])
    d = d[np.isfinite(d)]
    ok3 = np.isfinite(P).all(1)
    if d.size < 10 or ok3.sum() < 10:
        return {"ok": False, "reason": f"depth missing at most corners ({int(ok3.sum())}/{len(P)} with depth)"}
    c0 = P[ok3].mean(0)
    _, sv, vt = np.linalg.svd(P[ok3] - c0)
    plane_rms = float(np.sqrt(np.mean(((P[ok3] - c0) @ vt[2]) ** 2)))
    obj = np.zeros((rows_ * cols, 3))
    obj[:, :2] = np.mgrid[0:cols, 0:rows_].T.reshape(-1, 2) * square_m
    okp, rvec, tvec = cv2.solvePnP(obj, corners.reshape(-1, 1, 2), calib.K1, calib.D1)
    R, _ = cv2.Rodrigues(rvec)
    Xp = obj @ R.T + tvec.ravel()
    zr = zc[ok3] / Xp[ok3, 2]
    return {"ok": True, "corners": int(len(P)), "corners_with_depth": int(ok3.sum()), "square_mm_nominal": 1000 * square_m,
            "square_mm_from_depth_median": 1000 * float(np.median(d)), "scale_error_pct": 100 * (float(np.median(d)) / square_m - 1),
            "square_mm_spread_p90_p10": 1000 * float(np.percentile(d, 90) - np.percentile(d, 10)),
            "plane_rms_mm": 1000 * plane_rms, "board_distance_mm_depth": 1000 * float(np.median(zc[ok3])),
            "board_distance_mm_pnp": 1000 * float(np.median(Xp[:, 2])), "depth_over_pnp_pct": 100 * (float(np.median(zr)) - 1)}
