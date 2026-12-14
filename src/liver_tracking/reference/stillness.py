"""Image motion used to reject moving windows during metric reference capture."""

from __future__ import annotations
import cv2
import numpy as np

def image_motion(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None) -> float:
    """Median image motion (px of these images) of corners in ``mask`` from ``a`` to ``b``;
    inf if it cannot be measured (too few trackable corners)."""
    p = cv2.goodFeaturesToTrack(a, 200, 0.02, 8, mask=None if mask is None else mask.astype(np.uint8))
    if p is None or len(p) < 10:
        return float("inf")
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    return float(np.linalg.norm(np.median((q - p).reshape(-1, 2)[ok], axis=0))) if ok.sum() >= 10 else float("inf")
