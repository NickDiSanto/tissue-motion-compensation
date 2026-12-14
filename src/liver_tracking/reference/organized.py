"""Validated interchange and persistence for organized metric references."""

from __future__ import annotations
import json
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from liver_tracking.geometry.calibration import StereoCalibration, calibration_id

if TYPE_CHECKING:
    from liver_tracking.reference.rgbd import CaptureResult

GEOMETRY_FRAME = "camera_optical"
XYZ_UNITS = {"m": 1.0, "mm": 0.001}


def load_reference_geometry(path, calib: StereoCalibration) -> dict:
    """Read a reference-geometry file (.npz) for ``RigidRuntime.set_reference_geometry`` and convert it to metres.

    Required arrays: ``image`` (h, w, 3) uint8 BGR, the raw camera image; ``xyz`` (h, w, 3) float, one point per
    pixel of that image, NaN where missing; ``xyz_units`` "m" or "mm" (never guessed: Zivid point clouds are in mm);
    ``frame`` "camera_optical" (the image camera's own optical frame, OpenCV axes). Optional: ``valid`` (h, w) bool,
    ``stamp`` (s, acquisition time of the image), ``calibration_id`` (if present it must equal this calibration's,
    so a cloud recorded with another camera model is refused). A median depth outside 0.05-5 m after conversion is
    refused as a unit error."""
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    missing = [k for k in ("image", "xyz", "xyz_units", "frame") if k not in d]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    units, frame = str(d["xyz_units"]), str(d["frame"])
    if units not in XYZ_UNITS:
        raise ValueError(f"{path}: xyz_units must be one of {list(XYZ_UNITS)}, got {units!r}")
    if frame != GEOMETRY_FRAME:
        raise ValueError(f"{path}: frame must be {GEOMETRY_FRAME!r} (the image camera's optical frame), got {frame!r}")
    if "calibration_id" in d and str(d["calibration_id"]) != calibration_id(calib):
        raise ValueError(f"{path}: recorded with calibration {d['calibration_id']}, this calibration is {calibration_id(calib)}")
    image, xyz = d["image"], np.asarray(d["xyz"], np.float64) * XYZ_UNITS[units]
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or xyz.shape != image.shape[:2] + (3,):
        raise ValueError(f"{path}: image {image.shape} {image.dtype} and xyz {xyz.shape} must be (h, w, 3) uint8 and (h, w, 3)")
    valid = d["valid"].astype(bool) if "valid" in d else None
    if valid is not None and valid.shape != image.shape[:2]:
        raise ValueError(f"{path}: valid mask {valid.shape} must match image grid {image.shape[:2]}")
    z = xyz[..., 2][np.isfinite(xyz[..., 2]) & (valid if valid is not None else True)]
    if len(z) == 0 or not 0.05 <= float(np.median(z)) <= 5.0:
        raise ValueError(f"{path}: median depth {np.median(z) if len(z) else float('nan'):.4g} m after conversion from "
                         f"{units!r}: implausible, check xyz_units")
    return {"image": image, "xyz_m": xyz, "valid": valid, "stamp": float(d["stamp"]) if "stamp" in d else float("nan")}


def write_reference_npz(path: str | Path, result: CaptureResult, calib: StereoCalibration) -> Path:
    """Write the ``.npz`` the tracker loads, atomically (a reader never sees a partial file), only for an accepted
    capture: a refused capture leaves the previous file untouched."""
    if not result.ok:
        raise ValueError("refusing to write a refused capture: " + "; ".join(result.reasons))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
    os.close(fd)
    xyz = result.xyz_m.astype(np.float64) * 1000.0
    np.savez_compressed(tmp, image=result.image, xyz=xyz.astype(np.float32), xyz_units="mm", frame="camera_optical",
                        stamp=float(result.stamp), calibration_id=calibration_id(calib),
                        capture_diagnostics=json.dumps(_jsonable(result.diagnostics)),
                        written_wall_time=time.time())
    os.replace(tmp, path)
    return path



def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x

