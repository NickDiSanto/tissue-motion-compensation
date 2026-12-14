"""Turning a stream of stereo frames into tracker observations.

An observation at frame ``i`` is the stereo pair at ``i``, or, with a window of
``w`` frames, the average of frames ``i-w+1 .. i``. The window is CAUSAL (only
past frames), so the same settings work on a live stream. Averaging reduces
sensor noise on a still scene but blurs a moving one, so ``window`` is a
setting to evaluate on data, not a fixed choice; ``window=1`` is single-frame.

``stride`` sets the processing cadence: one observation every ``stride``
source frames. Frames are any iterable of ``(index, timestamp_s, left, right)``,
so recordings, ROS replay and live input can all feed it.

"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Iterator, NamedTuple

import numpy as np

from liver_tracking.recordings.stereo import StereoVideo


class StereoObservation(NamedTuple):
    index: int                 # newest source frame in the observation
    timestamp_s: float         # its capture time (NaN if unknown)
    left: np.ndarray           # physical-left BGR image (averaged if window > 1)
    right: np.ndarray
    first_index: int           # oldest source frame in the observation


def step_indices(num_frames: int, *, window: int, stride: int, start: int = 0,
                 stop: int | None = None) -> list[int]:
    """Frames that produce an observation: ``start, start+stride, ...`` below
    ``stop``, skipping any whose window would reach before frame 0."""
    if window < 1 or stride < 1:
        raise ValueError("window and stride must be >= 1")
    stop = num_frames if stop is None else min(stop, num_frames)
    return [i for i in range(start, stop, stride) if i - window + 1 >= 0]


def frames_needed(steps: Iterable[int], window: int) -> list[int]:
    """All source frames inside the windows of ``steps`` (what must be decoded)."""
    return sorted({j for i in steps for j in range(i - window + 1, i + 1)})


def average_pairs(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-wise mean of stereo pairs, rounded back to uint8."""
    if len(pairs) == 1:
        return pairs[0]
    left = np.mean([p[0] for p in pairs], axis=0, dtype=np.float64)
    right = np.mean([p[1] for p in pairs], axis=0, dtype=np.float64)
    return left.round().astype(np.uint8), right.round().astype(np.uint8)


def observations(frames: Iterable[tuple[int, float, np.ndarray, np.ndarray]], steps: Iterable[int],
                 window: int) -> Iterator[StereoObservation]:
    """Yield one observation per step from a frame stream in increasing index order.

    ``frames`` must contain every frame of each step's window (see
    ``frames_needed``); a step whose window is incomplete raises, rather than
    silently averaging fewer frames.
    """
    pending = deque(sorted(steps))
    buffer: deque = deque()
    for index, timestamp_s, left, right in frames:
        buffer.append((index, timestamp_s, left, right))
        while buffer and buffer[0][0] <= index - window:  # older than any window still needed
            buffer.popleft()
        if pending and pending[0] < index:
            raise ValueError(f"frame {pending[0]} was never supplied")
        if pending and pending[0] == index:
            pending.popleft()
            members = [b for b in buffer if b[0] > index - window]
            if len(members) != window:
                raise ValueError(f"window for frame {index} has {len(members)} of {window} frames")
            left_avg, right_avg = average_pairs([(b[2], b[3]) for b in members])
            yield StereoObservation(index, timestamp_s, left_avg, right_avg, members[0][0])
        if not pending:
            return
    if pending:
        raise ValueError(f"stream ended before frame {pending[0]}")


def recording_frames(video: StereoVideo, timestamps_s: np.ndarray | None, indices: Iterable[int]
                     ) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    """``(index, timestamp_s, left, right)`` for selected frames of a recording."""
    for i, left, right in video.frames(indices):
        t = float(timestamps_s[i]) if timestamps_s is not None else float("nan")
        yield i, t, left, right
