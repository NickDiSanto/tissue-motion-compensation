

"""Virtual tool-tip targets attached to the liver.

Targets are 3D positions (meters, rectified left-camera frame) defined once on
the canonical liver. When the liver moves by ``T_current_from_canonical``, the
compensated targets are ``T @ p``. Orientation is not modelled: tool tips are
positions only, and a translation-only T leaves any orientation unchanged.

Pixel targets can be lifted using the reference disparity. Target orientation is outside this representation.
"""

from __future__ import annotations

import cv2
import numpy as np

from liver_tracking.reference.surface import ReferenceSurface


def target_positions(pixels_uv: np.ndarray, disparity: np.ndarray, Q: np.ndarray,
                     window_px: int) -> tuple[np.ndarray, list[str]]:
    """3D positions of image targets from a disparity map.

    Uses the disparity at the exact pixel when it is valid. Otherwise falls back
    to the median of the valid disparities in a ``window_px`` x ``window_px``
    window centred on the pixel, and raises if that window has no valid depth.

    Returns ``(points, lookup)``: (N,3) meters and, per target, "exact" or
    "local median".
    """
    half = window_px // 2
    points, lookup = [], []
    for u, v in np.asarray(pixels_uv, int):
        d = disparity[v, u]
        method = "exact"
        if not np.isfinite(d):
            patch = disparity[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1]
            if not np.isfinite(patch).any():
                raise ValueError(f"no valid disparity within {window_px} px of pixel ({u}, {v})")
            d, method = np.nanmedian(patch), "local median"
        h = Q @ np.array([u, v, d, 1.0])
        points.append(h[:3] / h[3])
        lookup.append(method)
    return np.array(points), lookup


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N,3) points: p' = R p + t."""
    return points @ T[:3, :3].T + T[:3, 3]


TARGET_FRACTIONS = {"centre": (.5, .5), "left": (.15, .6), "right": (.85, .6), "upper_left": (.35, .25), "upper_right": (.7, .35)}


def default_targets(mask_working: np.ndarray, surface: ReferenceSurface) -> dict[str, np.ndarray]:
    """Five points spread over the reference liver (fixed rule: fractions of the bounding box
    of the surface inside the eroded mask, moved to the nearest surface pixel)."""
    ok = np.isfinite(surface.X[..., 2]) & cv2.erode(mask_working.astype(np.uint8), np.ones((15, 15))).astype(bool)
    v, u = np.nonzero(ok)
    out = {}
    for name, (fx, fy) in TARGET_FRACTIONS.items():
        k = np.argmin((u - (u.min() + fx * np.ptp(u))) ** 2 + (v - (v.min() + fy * np.ptp(v))) ** 2)
        out[name] = surface.X[v[k], u[k]].copy()
    return out


TARGET_SNAP_PX = 6.0


def snap_surface_pixel(surface: ReferenceSurface, pixel: tuple[float, float],
                       max_snap_px: float = TARGET_SNAP_PX) -> tuple[np.ndarray, float]:
    """Lift a working-grid pixel to nearby finite, positive-depth geometry.

    Callers check bounds in the image where the pixel was specified. After a
    pixel-centre conversion, a valid full-resolution edge pixel can map just
    outside the span of the working-grid pixel centres.
    """
    if not np.isfinite(max_snap_px) or max_snap_px < 0:
        raise ValueError("max_snap_px must be finite and nonnegative")
    u, v = pixel
    valid = np.isfinite(surface.X).all(axis=-1) & (surface.X[..., 2] > 0)
    vv, uu = np.nonzero(valid)
    if len(uu) == 0:
        raise ValueError("no valid liver surface")
    k = int(np.argmin((uu - u) ** 2 + (vv - v) ** 2))
    snap = float(np.hypot(uu[k] - u, vv[k] - v))
    if snap > max_snap_px:
        raise ValueError(f"no liver surface within {max_snap_px:g} working px of ({u:g}, {v:g}) "
                         f"(nearest {snap:.2f} px)")
    return surface.X[vv[k], uu[k]].copy(), snap


def pixel_targets(pixels: dict, surface: ReferenceSurface, image_size: tuple[int, int]) -> dict[str, np.ndarray]:
    """Lift configured full-resolution rectified pixels with a six-working-pixel snap limit."""
    w, h = image_size
    scale = surface.camera.scale
    out = {}
    for name, pixel in pixels.items():
        try:
            uv = np.asarray(pixel, dtype=float)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"configured target {name!r}: expected two finite pixel coordinates") from e
        if uv.shape != (2,) or not np.isfinite(uv).all():
            raise ValueError(f"configured target {name!r}: expected two finite pixel coordinates")
        u, v = uv
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError(f"configured target {name!r}: pixel ({u:g}, {v:g}) outside the {w}x{h} reference image")
        working_pixel = ((u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5)
        try:
            out[str(name)], _ = snap_surface_pixel(surface, working_pixel)
        except ValueError as e:
            raise ValueError(f"configured target {name!r}: {e}") from e
    return out
