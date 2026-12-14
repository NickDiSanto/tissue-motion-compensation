"""Stationary intervals for recorded motion evaluation."""
import numpy as np


def stationary_segments(positions_m: np.ndarray, *, half_window: int, min_net_motion_m: float,
                        min_length: int, orientations_rad: np.ndarray | None = None,
                        min_net_rotation_deg: float | None = None) -> list[tuple[int, int]]:
    """Still intervals [start, stop) of a ground-truth position track (rows in time order).

    Row i counts as moving when the net displacement between rows i-half_window
    and i+half_window (clipped at the ends) exceeds ``min_net_motion_m``; runs
    of at least ``min_length`` non-moving rows are returned. Net displacement
    over a window (not per-step speed) ignores small back-and-forth jitter
    during holds. With ``orientations_rad`` (N, k angles, e.g. roll / pitch / yaw) and
    ``min_net_rotation_deg``, a row whose largest net angle change over the same window
    exceeds that threshold is moving too (so rotation-only motion is not a hold; the
    change of each recorded angle needs no Euler convention for this test).
    All settings are dataset-specific (config values).
    """
    p = np.asarray(positions_m, float)
    n = len(p)
    lo = np.clip(np.arange(n) - half_window, 0, n - 1)
    hi = np.clip(np.arange(n) + half_window, 0, n - 1)
    moving = np.linalg.norm(p[hi] - p[lo], axis=1) > min_net_motion_m
    if orientations_rad is not None and min_net_rotation_deg is not None:
        a = np.unwrap(np.asarray(orientations_rad, float), axis=0)
        moving |= np.degrees(np.abs(a[hi] - a[lo])).max(axis=1) > min_net_rotation_deg
    segments, start = [], None
    for i in range(n + 1):
        still = i < n and not moving[i]
        if still and start is None:
            start = i
        elif not still and start is not None:
            if i - start >= min_length:
                segments.append((start, i))
            start = None
    return segments
