"""Outline of the reference liver moved by a rigid pose (overlays of the ROS2 node, figures, the
drape-edge alignment check)."""

from __future__ import annotations

import cv2
import numpy as np

from liver_tracking.reference.surface import ReferenceSurface


class OutlineModel:
    """The reference liver mask with a depth for every pixel (surface, or the nearest surface
    depth at the rim), moved by a pose and drawn as a silhouette at the working scale."""

    def __init__(self, surface: ReferenceSurface, mask: np.ndarray):
        self.camera = surface.camera
        Z = surface.X[..., 2]
        have = np.isfinite(Z) & mask
        _, lab = cv2.distanceTransformWithLabels((~have).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        table = np.zeros(lab.max() + 1)
        table[lab[have]] = Z[have]
        v, u = np.nonzero(mask)
        z = np.where(have, np.nan_to_num(Z), table[lab])[v, u]
        K = self.camera.K
        self.points = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]

    def silhouette(self, T: np.ndarray) -> np.ndarray:
        w, h = self.camera.size
        uv = self.camera.project(self.points, T)
        uv = np.round(uv[self.camera.inside(uv)]).astype(int)
        m = np.zeros((h, w), np.uint8)
        m[uv[:, 1], uv[:, 0]] = 1
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)

    def contour(self, T: np.ndarray):
        cs, _ = cv2.findContours(self.silhouette(T).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(cs, key=cv2.contourArea) if cs else None
