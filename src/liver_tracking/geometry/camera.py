"""Working-image pinhole projection and organized-cloud reprojection checks."""

from __future__ import annotations
import cv2
import numpy as np

class Camera:
    """Pinhole camera of the working image: full-resolution ``P1`` scaled by ``scale``.
    Area-averaged resizing maps pixel centres as u_full = (u + 0.5) / scale - 0.5."""

    def __init__(self, P1: np.ndarray, scale: float, size_wh: tuple[int, int]):
        self.scale, self.size = float(scale), (int(size_wh[0]), int(size_wh[1]))
        self.K = np.array([[P1[0, 0] * scale, 0, (P1[0, 2] + 0.5) * scale - 0.5],
                           [0, P1[1, 1] * scale, (P1[1, 2] + 0.5) * scale - 0.5], [0, 0, 1.0]])

    def project(self, X: np.ndarray, T: np.ndarray | None = None) -> np.ndarray:
        p = X if T is None else X @ T[:3, :3].T + T[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.c_[self.K[0, 0] * p[:, 0] / p[:, 2] + self.K[0, 2], self.K[1, 1] * p[:, 1] / p[:, 2] + self.K[1, 2]]
        uv[p[:, 2] <= 1e-6] = np.nan
        return uv

    def inside(self, uv: np.ndarray, border: float = 0.0) -> np.ndarray:
        w, h = self.size
        with np.errstate(invalid="ignore"):
            return ((uv[:, 0] >= border) & (uv[:, 0] <= w - 1 - border) & (uv[:, 1] >= border) & (uv[:, 1] <= h - 1 - border))

def xyz_reprojection_error(xyz: np.ndarray, K: np.ndarray, D: np.ndarray, valid: np.ndarray | None = None,
                           max_points: int = 200_000) -> dict:
    """Consistency of an organized point cloud with the intrinsics claimed for its pixel grid: each measured point
    projected with (K, D) should land on its own pixel (column, row). Returns the RMS / 95th percentile pixel error
    over (at most ``max_points`` evenly subsampled) valid points and their count. A pinhole-model mismatch (wrong
    intrinsics, another resolution, a resampled or registered-to-another-camera cloud) shows up here BEFORE it can
    become a metric error; a passing check does not prove metric accuracy of the depths themselves."""
    h, w = xyz.shape[:2]
    P = np.asarray(xyz, float).reshape(-1, 3)
    ok = np.isfinite(P).all(1) & (P[:, 2] > 0)
    if valid is not None:
        ok &= np.asarray(valid, bool).ravel()
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return {"n": 0, "rms_px": float("inf"), "p95_px": float("inf")}
    idx = idx[:: max(1, len(idx) // max_points)]
    uv = cv2.projectPoints(P[idx].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K, float),
                           np.asarray(D, float).ravel())[0].reshape(-1, 2)
    e = np.linalg.norm(uv - np.c_[idx % w, idx // w], axis=1)
    return {"n": int(len(idx)), "rms_px": float(np.sqrt(np.mean(e ** 2))), "p95_px": float(np.percentile(e, 95))}
