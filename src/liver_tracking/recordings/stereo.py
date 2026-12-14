"""Reading the recorded stereo sessions.

Each recording directory contains::

    stereo_left.mp4, stereo_right.mp4   -- one frame per capture, same frame count
    kinematics.csv, force.csv           -- one row per captured stereo frame

Important: the MP4 containers report 29.97 fps, but the true capture rate is
~20 Hz (see ``timestamp_ms`` in the CSVs). Always use ``load_timestamps`` for
anything time-related instead of the container frame rate.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np


def load_timestamps(recording_dir: str | Path) -> np.ndarray:
    """Per-frame capture timestamps in seconds (relative to the first frame)."""
    path = Path(recording_dir) / "kinematics.csv"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        ms = np.array([float(row["timestamp_ms"]) for row in reader])
    if not len(ms) or not np.isfinite(ms).all() or np.any(np.diff(ms) < 0):
        raise ValueError(f"{path}: expected finite, nondecreasing timestamp_ms rows")
    return (ms - ms[0]) / 1000.0


class StereoVideo:
    """Synchronous reader for a stereo_left.mp4 / stereo_right.mp4 pair.

    ``swap_lr=True`` returns ``stereo_right.mp4`` as the left image. Use it when calibration identifies reversed stream labels.
    The arrays returned as left and right always represent the physical cameras. Use ``StereoCalibration.meta['swap_lr']``.
    """

    def __init__(self, recording_dir: str | Path, swap_lr: bool = False):
        self.dir = Path(recording_dir)
        self.swap_lr = swap_lr
        names = ("stereo_right.mp4", "stereo_left.mp4") if swap_lr else \
                ("stereo_left.mp4", "stereo_right.mp4")
        self.left_path = self.dir / names[0]
        self.right_path = self.dir / names[1]
        for p in (self.left_path, self.right_path):
            if not p.exists():
                raise FileNotFoundError(p)
        cap = cv2.VideoCapture(str(self.left_path))
        self.num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.image_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))  # (w, h)
        cap.release()

    def __len__(self) -> int:
        return self.num_frames

    def frames(self, indices: Sequence[int] | None = None
               ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yield ``(index, left_bgr, right_bgr)``.

        Decodes sequentially (seeking in MPEG-4 Part 2 is slow and can be
        inexact). Frames not in ``indices`` are only grabbed (decoded but not
        copied out), which is cheaper than reading them.
        """
        wanted = None if indices is None else set(int(i) for i in indices)
        last = None if wanted is None else max(wanted, default=-1)
        cl = cv2.VideoCapture(str(self.left_path))
        cr = cv2.VideoCapture(str(self.right_path))
        i = 0
        try:
            while True:
                if last is not None and i > last:
                    break
                if wanted is None or i in wanted:
                    ok_l, left = cl.read()
                    ok_r, right = cr.read()
                    if not (ok_l and ok_r):
                        break
                    yield i, left, right
                elif not (cl.grab() and cr.grab()):
                    break
                i += 1
        finally:
            cl.release()
            cr.release()

    def read_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Convenience accessor for a single frame pair."""
        for _, left, right in self.frames([index]):
            return left, right
        raise IndexError(index)

    def mean_pair(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Temporal average of frames [start, stop) -- reduces the strong
        sensor noise when the scene is static.

        For offline checks on static scenes (calibration checks; the archived first proof of
        concept relied on averaging 8-56 still frames); a real-time
        pipeline cannot, so do not build new methods on top of this."""
        acc_l = acc_r = None
        n = 0
        for _, left, right in self.frames(range(start, stop)):
            if acc_l is None:
                acc_l = np.zeros(left.shape, np.float64)
                acc_r = np.zeros(right.shape, np.float64)
            acc_l += left
            acc_r += right
            n += 1
        if n == 0:
            raise ValueError("empty frame range")
        return ((acc_l / n).round().astype(np.uint8),
                (acc_r / n).round().astype(np.uint8))
