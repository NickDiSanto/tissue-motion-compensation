"""Read the group's relative XYZ translations (meters) and timings (seconds)."""

import csv
import math
from pathlib import Path

import numpy as np


def rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def load_profile(path):
    segments = []
    position = np.zeros(3)
    elapsed = 0.0
    for row in load_moves(path):
        delta = np.array([row["d" + axis] for axis in "xyz"])
        end = elapsed + row["dt"]
        segments.append((elapsed, end, position.copy(), position + delta))
        elapsed = end
        position += delta
        if row["T"]:
            segments.append(
                (elapsed, elapsed + row["T"], position.copy(), position.copy())
            )
            elapsed += row["T"]
    return segments, elapsed


def position_at(elapsed, segments):
    for begin, end, start, finish in segments:
        if elapsed <= end:
            fraction = max(0.0, min(1.0, (elapsed - begin) / (end - begin)))
            return start + (finish - start) * fraction
    return segments[-1][3].copy()


COLUMNS = ("dx", "dy", "dz", "dt", "T")


def load_moves(path, max_speed=0.01):
    if not np.isfinite(max_speed) or max_speed <= 0:
        raise ValueError("Invalid speed limit")
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(COLUMNS).issubset(reader.fieldnames):
            raise ValueError("CSV requires dx,dy,dz,dt,T")
        moves = []
        for n, row in enumerate(reader, 2):
            if not any(v for v in row.values()):
                continue
            d = {k: float(row[k]) for k in COLUMNS}
            if (
                not all(math.isfinite(v) for v in d.values())
                or d["dt"] <= 0
                or d["T"] < 0
            ):
                raise ValueError(f"Invalid motion on row {n}")
            if np.linalg.norm([d["dx"], d["dy"], d["dz"]]) / d["dt"] > max_speed:
                raise ValueError(f"Row {n} exceeds {max_speed} m/s")
            moves.append(d)
    if not moves:
        raise ValueError("No motion rows")
    return moves
