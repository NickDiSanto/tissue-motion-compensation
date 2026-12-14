"""Liver isolation.

Dataset-specific heuristic: the current phantom is red/purple and sits on a
blue surgical drape, so a hue threshold separates it well. This does not
transfer to other scenes or lighting, and instruments entering the view are not
handled. Thresholds live in each config's ``liver_mask`` block (tracking configs). The rest of the pipeline only
needs a boolean mask, so this module can be replaced by a better segmentation
method without other changes.

The HSV thresholds are supplied by the caller for the camera and phantom.
"""

from __future__ import annotations

import cv2
import numpy as np


def liver_mask_by_color(rect_bgr: np.ndarray, hsv_hue: tuple[int, int], min_saturation: int,
                        min_value: int, open_kernel_px: int, close_kernel_px: int) -> np.ndarray:
    """Bool mask of the liver: hue threshold -> open/close -> largest connected
    component -> fill interior holes (specular highlights, dark crevices).

    ``hsv_hue`` uses OpenCV's 0-179 hue scale. ``hsv_hue[0] > hsv_hue[1]`` wraps around red (e.g. [170, 10]:
    170-179 and 0-10), for a camera whose white balance shows the liver as red rather than magenta.
    """
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = hsv_hue
    in_hue = ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))
    m = (in_hue & (s >= min_saturation) & (v >= min_value))
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_kernel_px,) * 2, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_kernel_px,) * 2, np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros(m.shape, bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (labels == largest).astype(np.uint8)

    # Fill holes: anything not reachable from the border through background.
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)
