"""Read timestamped RGB-D recordings using the supplied stream calibration."""

from __future__ import annotations
import glob
from pathlib import Path
import cv2
import numpy as np
from liver_tracking.configuration import load_yaml_mapping
from liver_tracking.geometry.depth import depth_to_metres, register_depth_to_colour
from liver_tracking.reference.rgbd import (
    CaptureResult, CaptureSettings, board_settings, build_reference, calibration_from_intrinsics,
    SDK_OPENCV_MODELS, _norm_model,
)

def load_streams(path: str | Path) -> dict:
    """The camera description of a recording (template: configs/sensors/rgbd-streams.example.yaml), filled
    from the camera's own report (e.g. ``rs-enumerate-devices -c``). Refuses placeholders and missing fields."""
    d = load_yaml_mapping(path)
    for sec in ("colour",) + (() if d.get("depth_aligned_to_colour") else ("depth",)):
        for k in ("width", "height", "fx", "fy", "ppx", "ppy", "model", "coeffs"):
            if d.get(sec, {}).get(k) in (None, ""):
                raise ValueError(f"{path}: {sec}.{k} is missing (copy it from the camera's report; never estimate it)")
    if d.get("depth_scale_m") in (None, ""):
        raise ValueError(f"{path}: depth_scale_m is missing")
    if not d.get("depth_aligned_to_colour"):
        ex = d.get("colour_from_depth") or {}
        R = np.asarray(ex.get("rotation", []), float)
        t = np.asarray(ex.get("translation_m", []), float)
        if R.size != 9 or t.size != 3:
            raise ValueError(f"{path}: unaligned depth needs colour_from_depth.rotation (9) and translation_m (3)")
        R = R.reshape(3, 3)
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1, atol=1e-4):
            raise ValueError(f"{path}: colour_from_depth.rotation is not a rotation")
        if not np.linalg.norm(t) < 0.2:
            raise ValueError(f"{path}: colour_from_depth translation {t.tolist()} m is implausible (metres expected)")
    return d


def _k(sec: dict) -> np.ndarray:
    return np.array([[sec["fx"], 0, sec["ppx"]], [0, sec["fy"], sec["ppy"]], [0, 0, 1]], float)


class Recording:
    """A recording of rgb/ and depth/ PNGs named by integer nanosecond stamps (one name per synchronized pair), with
    its streams file: colour images and depth on the colour grid in metres (registered when not aligned)."""

    def __init__(self, folder: str | Path, streams: dict):
        self.folder, self.streams = Path(folder), streams
        self.names = sorted(Path(p).stem for p in glob.glob(str(self.folder / "rgb" / "*.png")))
        if not self.names:
            raise ValueError(f"no rgb/*.png in {folder}")
        missing = [n for n in self.names if not (self.folder / "depth" / f"{n}.png").exists()]
        if missing:
            raise ValueError(f"{len(missing)} colour images without depth, e.g. {missing[0]}")
        c = streams["colour"]
        self.calib = calibration_from_intrinsics(c["width"], c["height"], c["fx"], c["fy"], c["ppx"], c["ppy"], c["model"],
                                                 c["coeffs"], source=f"camera report ({streams.get('device', {})})")

    def stamp(self, i: int) -> float:
        return int(self.names[i]) * 1e-9

    def colour(self, i: int) -> np.ndarray:
        img = cv2.imread(str(self.folder / "rgb" / f"{self.names[i]}.png"), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != self.calib.image_size[::-1]:
            raise ValueError(f"colour image {self.names[i]} unreadable or not {self.calib.image_size}")
        return img

    def depth(self, i: int) -> np.ndarray:
        raw = cv2.imread(str(self.folder / "depth" / f"{self.names[i]}.png"), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f"depth image {self.names[i]} is not 16-bit")
        z = depth_to_metres(raw, "16UC1", float(self.streams["depth_scale_m"]))
        if self.streams.get("depth_aligned_to_colour"):
            if z.shape != self.calib.image_size[::-1]:
                raise ValueError("aligned depth must have the colour image's size")
            return z
        d, ex = self.streams["depth"], self.streams["colour_from_depth"]
        if z.shape != (int(d["height"]), int(d["width"])):
            raise ValueError(f"depth image is {z.shape[::-1]}, streams file says {d['width']}x{d['height']}")
        Dd = np.asarray(d["coeffs"], float) if np.any(d["coeffs"]) else np.zeros(5)
        if np.any(Dd) and _norm_model(d["model"]) not in SDK_OPENCV_MODELS:
            raise ValueError(f"depth distortion model {d['model']} with non-zero coefficients is not supported")
        return register_depth_to_colour(z, _k(d), Dd, self.calib.K1, self.calib.D1,
                                        np.asarray(ex["rotation"], float).reshape(3, 3), ex["translation_m"],
                                        self.calib.image_size)


def capture_from_recording(rec: Recording, start: int, tracking_cfg: dict,
                           board: bool = False) -> tuple[CaptureResult, CaptureSettings]:
    s = CaptureSettings.from_config(tracking_cfg)
    s = board_settings(s) if board else s
    idx = list(range(start, start + s.num_frames))
    if idx[-1] >= len(rec.names):
        raise ValueError(f"frames {start}..{idx[-1]} exceed the recording ({len(rec.names)} frames)")
    res = build_reference([rec.colour(i) for i in idx], [rec.depth(i) for i in idx], [rec.stamp(i) for i in idx],
                          rec.calib, None if board else tracking_cfg["liver_mask"], s)
    res.diagnostics["frames_used"] = [idx[0], idx[-1]]
    return res, s
