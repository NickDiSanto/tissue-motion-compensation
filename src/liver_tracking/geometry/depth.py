"""Depth unit conversion, colour registration, and pinhole back-projection."""

from __future__ import annotations
import cv2
import numpy as np

DEPTH_SCALE_RANGE_M = (1e-5, 1e-2)         # plausible metres per depth unit for 16-bit depth (D4xx default 0.001)

def depth_to_metres(raw: np.ndarray, encoding: str, depth_scale_m: float | None) -> np.ndarray:
    """Depth image -> metres (float64), NaN where there is no measurement.

    16-bit depth needs the camera's depth scale EXPLICITLY (metres per unit; a D4xx reports 0.001): a wrong guess
    would scale the whole reference. 32-bit float depth is metres (REP 118) and takes no scale."""
    enc = str(encoding).lower()
    a = np.asarray(raw)
    if enc in ("16uc1", "mono16") or a.dtype == np.uint16:
        if depth_scale_m is None or not DEPTH_SCALE_RANGE_M[0] <= float(depth_scale_m) <= DEPTH_SCALE_RANGE_M[1]:
            raise ValueError(f"16-bit depth needs an explicit depth scale in {DEPTH_SCALE_RANGE_M} m per unit, got "
                             f"{depth_scale_m}")
        z = a.astype(np.float64) * float(depth_scale_m)
        z[a == 0] = np.nan
        return z
    if enc == "32fc1" or a.dtype == np.float32:
        if depth_scale_m not in (None, 1.0):
            raise ValueError("32-bit float depth is metres; a depth scale is not applicable")
        z = a.astype(np.float64)
        z[~np.isfinite(z) | (z <= 0)] = np.nan
        return z
    raise ValueError(f"unsupported depth encoding {encoding} ({a.dtype})")


def pixel_rays(K: np.ndarray, D: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Undistorted normalized ray (x, y, 1) of every raw pixel, (h, w, 3), exact to ~1e-12 px."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    px = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    if np.any(D):
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        if hasattr(cv2, "undistortPointsIter"):          # OpenCV 4.x (the ROS system Python)
            r = cv2.undistortPointsIter(px, K, D, None, None, crit)
        else:                                            # OpenCV 5.x
            r = cv2.undistortPoints(px, K, D, criteria=crit)
        r = r.reshape(h, w, 2)
    else:
        r = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]])
    return np.dstack([r, np.ones((h, w))])


def organized_xyz(z: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Depth along the optical axis on the RAW pixel grid -> organized cloud (h, w, 3) in metres; NaN stays NaN."""
    h, w = z.shape
    return pixel_rays(K, D, (w, h)) * z[..., None]


def register_depth_to_colour(depth_m: np.ndarray, K_d: np.ndarray, D_d: np.ndarray, K_c: np.ndarray, D_c: np.ndarray,
                             R_c_d: np.ndarray, t_c_d: np.ndarray, colour_size: tuple[int, int]) -> np.ndarray:
    """Depth image of the DEPTH camera -> depth along the colour axis on the colour grid (for recordings whose depth
    was not aligned by the camera driver). Each measured depth pixel covers the colour pixels inside the projection of
    its own footprint (its corners), nearest surface wins (as the RealSense SDK's align does); colour pixels covered
    by no measured pixel stay NaN: nothing is interpolated across holes or occlusion edges."""
    hd, wd = depth_m.shape
    wc, hc = colour_size
    ok = np.isfinite(depth_m) & (depth_m > 0)
    vs, us = np.nonzero(ok)
    z = depth_m[vs, us]
    out = np.full((hc, wc), np.inf)
    R_c_d, t_c_d = np.asarray(R_c_d, float).reshape(3, 3), np.asarray(t_c_d, float).ravel()
    corners = []
    for du, dv in ((-0.5, -0.5), (0.5, 0.5)):
        px = np.stack([us + du, vs + dv], 1).astype(np.float64).reshape(-1, 1, 2)
        r = (cv2.undistortPoints(px, K_d, D_d) if np.any(D_d) else
             np.stack([(px[:, 0, 0] - K_d[0, 2]) / K_d[0, 0], (px[:, 0, 1] - K_d[1, 2]) / K_d[1, 1]], 1))
        X = np.hstack([np.asarray(r).reshape(-1, 2), np.ones((len(z), 1))]) * z[:, None]
        Xc = X @ R_c_d.T + t_c_d
        p, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_c, D_c)
        corners.append((p.reshape(-1, 2), Xc[:, 2]))
    (p0, z0), (p1, z1) = corners
    zc = 0.5 * (z0 + z1)
    u0 = np.ceil(np.minimum(p0[:, 0], p1[:, 0]) - 1e-9).astype(int)
    u1 = np.floor(np.maximum(p0[:, 0], p1[:, 0]) + 1e-9).astype(int)
    v0 = np.ceil(np.minimum(p0[:, 1], p1[:, 1]) - 1e-9).astype(int)
    v1 = np.floor(np.maximum(p0[:, 1], p1[:, 1]) + 1e-9).astype(int)
    good = (zc > 0) & (u1 >= 0) & (v1 >= 0) & (u0 < wc) & (v0 < hc) & (u1 - u0 < 8) & (v1 - v0 < 8)
    u0, u1, v0, v1, zc = u0[good], u1[good], v0[good], v1[good], zc[good]
    for dv in range(int((v1 - v0).max(initial=0)) + 1):
        for du in range(int((u1 - u0).max(initial=0)) + 1):
            uu, vv = u0 + du, v0 + dv
            m = (uu <= u1) & (vv <= v1) & (uu >= 0) & (vv >= 0) & (uu < wc) & (vv < hc)
            np.minimum.at(out, (vv[m], uu[m]), zc[m])
    out[~np.isfinite(out)] = np.nan
    return out
