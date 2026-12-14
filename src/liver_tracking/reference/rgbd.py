"""Calibrated RGB-D reference capture and colour/depth pairing."""

from __future__ import annotations
import os
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import cv2
import numpy as np
from liver_tracking.geometry.calibration import StereoCalibration, calibration_id, calibration_status, monocular_calibration
from liver_tracking.geometry.camera import xyz_reprojection_error
from liver_tracking.geometry.depth import organized_xyz
from liver_tracking.reference.segmentation import liver_mask_by_color
from liver_tracking.reference.stillness import image_motion

# librealsense distortion models whose coefficients are OpenCV's (k1, k2, p1, p2, k3). "Inverse Brown Conrady" (the
# usual model of a D4xx colour stream) maps the OTHER way and is only accepted when its coefficients are all zero.
SDK_OPENCV_MODELS = ("brown conrady", "none")
# sensor_msgs/CameraInfo models with OpenCV coefficients. The RealSense ROS driver reports its SDK models under these
# names too, so NON-ZERO coefficients from a CameraInfo are accepted only when the operator has confirmed the SDK model.
CAMERA_INFO_MODELS = ("plumb_bob", "rational_polynomial")

def _norm_model(name: str) -> str:
    return str(name or "").strip().lower().replace("_", " ").replace("-", " ")


def calibration_from_intrinsics(width: int, height: int, fx: float, fy: float, ppx: float, ppy: float,
                                model: str, coeffs, *, source: str, coeffs_are_opencv: bool = False,
                                meta: dict | None = None) -> StereoCalibration:
    """Monocular calibration of a colour camera from its reported intrinsics, refusing what cannot be represented.

    ``model`` is the reported distortion model (librealsense or CameraInfo name). All-zero coefficients are a pinhole
    whatever the model. Non-zero coefficients are accepted for librealsense "Brown Conrady" (OpenCV's model), or when
    ``coeffs_are_opencv`` says the operator confirmed it (needed for CameraInfo, whose model name does not say which
    SDK model produced the numbers). Anything else (Inverse Brown Conrady, Kannala-Brandt, ...) is refused."""
    c = np.asarray(coeffs if coeffs is not None else [], float).ravel()
    if not np.isfinite(c).all():
        raise ValueError(f"non-finite distortion coefficients {c.tolist()}")
    m = _norm_model(model)
    if c.size == 0 or not np.any(c):
        D = np.zeros(5)
    elif m in SDK_OPENCV_MODELS or (coeffs_are_opencv and m in (_norm_model(x) for x in CAMERA_INFO_MODELS)):
        if c.size not in (4, 5, 8, 12, 14):
            raise ValueError(f"{c.size} distortion coefficients cannot be OpenCV's")
        D = c.copy()
    elif m in (_norm_model(x) for x in CAMERA_INFO_MODELS):
        raise ValueError(f"non-zero '{model}' coefficients {c.tolist()} from a CameraInfo: the RealSense driver uses this "
                         "name for several SDK models. Check the SDK model with `rs-enumerate-devices -c`; only if it is "
                         "'Brown Conrady' accept them explicitly (accept_camera_info_distortion)")
    else:
        raise ValueError(f"distortion model '{model}' with non-zero coefficients {c.tolist()} is not supported "
                         "(only OpenCV / Brown-Conrady coefficients, or a pinhole)")
    K = np.array([[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]], float)
    return monocular_calibration((int(width), int(height)), K, D,
                                 meta={**(meta or {}), "source": source, "distortion_model_reported": str(model)})


def calibration_from_camera_info(info: dict, *, source: str, accept_distortion: bool = False) -> StereoCalibration:
    """``info`` = the CameraInfo fields as plain data: width, height, k (9), d, distortion_model."""
    k = np.asarray(info["k"], float).reshape(3, 3)
    if k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0, 0, 1]):
        raise ValueError(f"CameraInfo K is not a pinhole matrix without skew: {k.tolist()}")
    return calibration_from_intrinsics(info["width"], info["height"], k[0, 0], k[1, 1], k[0, 2], k[1, 2],
                                       info.get("distortion_model", ""), info.get("d", []), source=source,
                                       coeffs_are_opencv=accept_distortion)


def check_depth_on_colour_grid(calib: StereoCalibration, info: dict, rel_tol: float = 1e-6) -> None:
    """Aligned depth must be published on the colour camera's pixel grid (same size, same K): refuse otherwise."""
    w, h = calib.image_size
    k = np.asarray(info["k"], float).reshape(3, 3)
    if (int(info["width"]), int(info["height"])) != (w, h):
        raise ValueError(f"depth is {info['width']}x{info['height']}, colour {w}x{h}: is the depth topic the one ALIGNED "
                         "to colour (align_depth.enable:=true, .../aligned_depth_to_color/image_raw)?")
    if not np.allclose(k, calib.K1, rtol=rel_tol, atol=1e-9):
        raise ValueError(f"depth K {k.tolist()} differs from colour K {calib.K1.tolist()}: depth is not on the colour grid")


def write_or_verify_calibration(path: str | Path, calib: StereoCalibration) -> tuple[StereoCalibration, bool]:
    """Create the calibration file, or verify that an existing one has the same numbers (calibration id).

    Returns the calibration ON DISK (it may carry a recorded ``metric_verified``) and whether it was created. A
    different camera or setting must get a new file: a file that tracking configs point to is never overwritten."""
    path = Path(path)
    if path.exists():
        disk = StereoCalibration.load(path)
        if calibration_id(disk) != calibration_id(calib):
            raise ValueError(f"{path} (calibration id {calibration_id(disk)}) does not match the camera's reported "
                             f"intrinsics (id {calibration_id(calib)}): different camera, resolution or setting. Use a new "
                             "calibration file (and point the tracking config to it); this one is not overwritten")
        return disk, False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    calib.save(tmp)
    os.replace(tmp, path)
    return calib, True

@dataclass
class CaptureSettings:
    """Reference capture checks. Defaults are generic and conservative; the camera's values live in the tracking
    config (section ``rgbd_capture``), with ``min_mask_coverage`` taken from its ``reference_geometry`` section."""
    num_frames: int = 15                 # colour + depth pairs aggregated
    min_span_s: float = 0.5              # the pairs must cover at least this long (stillness is observed, not assumed)
    max_step_motion_px: float = 0.5      # liver image motion between consecutive pairs (as the stereo reference)
    max_drift_px: float = 2.0            # liver image motion first -> last pair
    max_liver_depth_change_m: float = 0.002   # spread of the per-frame median liver depth
    min_frame_valid_fraction: float = 0.8     # a pixel keeps depth only if measured in this fraction of the frames
    max_spread_m: float = 0.002          # ... and its measurements agree (p90 - p10) within max(this, fraction * z)
    max_spread_fraction: float = 0.01
    depth_range_m: tuple = (0.1, 2.0)    # measurements outside are not used (plausibility, not the camera's range)
    min_mask_pixels: int = 1000
    min_mask_coverage: float = 0.5       # fraction of the colour mask with consistent depth (runtime's default)
    max_unstable_fraction: float = 0.15  # measured-but-inconsistent pixels among measured liver pixels
    max_band_m: float = 0.10             # liver depth farther than this from its median depth is implausible
    max_band_outlier_fraction: float = 0.20

    @classmethod
    def from_config(cls, tracking_cfg: dict) -> "CaptureSettings":
        sec = dict(tracking_cfg.get("rgbd_capture") or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(sec) - names)
        if unknown:
            raise ValueError(f"unknown rgbd_capture settings {unknown}")
        geo = tracking_cfg.get("reference_geometry") or {}
        if "min_mask_coverage" in geo and "min_mask_coverage" not in sec:
            sec["min_mask_coverage"] = geo["min_mask_coverage"]
        if "depth_range_m" in sec:
            sec["depth_range_m"] = tuple(float(v) for v in sec["depth_range_m"])
        return cls(**sec)


@dataclass
class CaptureResult:
    ok: bool
    reasons: list
    image: np.ndarray | None = None
    xyz_m: np.ndarray | None = None
    mask: np.ndarray | None = None
    stamp: float = float("nan")
    diagnostics: dict | None = None


def aggregate_depth(depths_m: list, s: CaptureSettings) -> tuple[np.ndarray, dict]:
    """Per-pixel robust depth over the sequence: the median of the in-range measurements where the pixel was measured
    in at least ``min_frame_valid_fraction`` of the frames and they agree; NaN elsewhere (never filled)."""
    D = np.stack([np.asarray(d, float) for d in depths_m])
    lo, hi = s.depth_range_m
    measured = np.isfinite(D) & (D > 0)
    in_range = measured & (D >= lo) & (D <= hi)
    frac = in_range.mean(0)
    Dn = np.where(in_range, D, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        med = np.nanmedian(Dn, 0)
        spread = np.nanpercentile(Dn, 90, 0) - np.nanpercentile(Dn, 10, 0)
    with np.errstate(invalid="ignore"):
        stable = (frac >= s.min_frame_valid_fraction) & (spread <= np.maximum(s.max_spread_m, s.max_spread_fraction * med))
    z = np.where(stable, med, np.nan)
    return z, {"measured_any": measured.any(0), "out_of_range_any": (measured & ~in_range).any(0), "stable": stable}


def board_settings(s: CaptureSettings) -> CaptureSettings:
    """Capture settings for a checkerboard (metric check): the same stillness and per-pixel depth consistency, no
    liver-specific checks (mask coverage, liver depth band); use with ``liver_mask=None``."""
    return replace(s, min_mask_pixels=0, min_mask_coverage=0.0, max_unstable_fraction=1.0, max_band_m=1e9,
                   max_band_outlier_fraction=1.0)


def build_reference(colours: list, depths_m: list, stamps: list, calib: StereoCalibration, liver_mask: dict | None,
                    s: CaptureSettings) -> CaptureResult:
    """Reference image + organized cloud from a still RGB-D sequence (colour BGR raw images; depth in metres on the
    same raw colour grid, NaN = none; stamps in seconds). Evaluates every check and reports all failures."""
    reasons, diag = [], {"settings": asdict(s), "frames": len(colours)}
    w, h = calib.image_size
    if not (len(colours) == len(depths_m) == len(stamps)) or len(colours) < max(2, s.num_frames):
        return CaptureResult(False, [f"{len(colours)} colour / {len(depths_m)} depth images, need {s.num_frames} pairs"],
                             diagnostics=diag)
    for c, d in zip(colours, depths_m):
        if c.shape[:2] != (h, w) or np.shape(d) != (h, w):
            return CaptureResult(False, [f"image {c.shape[1]}x{c.shape[0]} / depth {np.shape(d)[::-1]} do not match the "
                                         f"calibration's {w}x{h}"], diagnostics=diag)
    span = float(stamps[-1] - stamps[0])
    diag["span_s"] = span
    if not span >= s.min_span_s or np.any(np.diff(stamps) <= 0):
        reasons.append(f"pairs span {span:.2f} s (minimum {s.min_span_s} s) or stamps are not increasing")
    # 1. stillness in the image (liver corners; the stereo reference's rule) and in depth
    # liver_mask None: the whole image (a checkerboard capture for the metric check, BOARD_SETTINGS)
    mask = liver_mask_by_color(colours[0], **liver_mask) if liver_mask is not None else np.ones((h, w), bool)
    diag["mask_pixels"] = int(mask.sum())
    if mask.sum() < s.min_mask_pixels:
        reasons.append(f"liver colour mask has {int(mask.sum())} pixels (minimum {s.min_mask_pixels}): liver not in view "
                       "or liver_mask thresholds wrong for this camera / lighting")
    grays = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in colours]
    m_er = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8))
    steps = [image_motion(a, b, m_er) for a, b in zip(grays[:-1], grays[1:])]
    drift = image_motion(grays[0], grays[-1], m_er)
    diag.update(max_step_motion_px=float(max(steps)), drift_px=float(drift))
    if not max(steps) <= s.max_step_motion_px or not drift <= s.max_drift_px:
        reasons.append(f"liver not still: largest step {max(steps):.2f} px (limit {s.max_step_motion_px}), drift "
                       f"{drift:.2f} px (limit {s.max_drift_px}); inf = too little texture to measure")
    # 2. per-pixel depth aggregation
    z, agg = aggregate_depth(depths_m, s)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        per_frame = np.array([np.nanmedian(np.where(mask, d, np.nan)) for d in depths_m], float)
    change = float(np.nanmax(per_frame) - np.nanmin(per_frame)) if np.isfinite(per_frame).any() else float("inf")
    diag["liver_depth_change_m"] = change
    if not change <= s.max_liver_depth_change_m:
        reasons.append(f"median liver depth changed by {1000 * change:.1f} mm over the sequence (limit "
                       f"{1000 * s.max_liver_depth_change_m:.1f} mm): liver or camera moving, or unstable depth")
    # 3. liver depth: plausibility band around the liver's median depth, coverage, consistency
    n_mask = max(int(mask.sum()), 1)
    zl = z[mask & np.isfinite(z)]
    zmed = float(np.median(zl)) if zl.size else float("nan")
    band = mask & np.isfinite(z) & (np.abs(z - zmed) > s.max_band_m)
    band_frac = float(band.sum() / max(zl.size, 1))
    z = np.where(band, np.nan, z)                              # implausible for the liver: removed, counted
    measured = int((agg["measured_any"] & mask).sum())
    unstable = int((agg["measured_any"] & mask & ~agg["stable"]).sum())
    coverage = float((mask & np.isfinite(z)).sum() / n_mask)
    unstable_frac = float(unstable / max(measured, 1))
    diag.update(liver_median_depth_m=zmed, mask_coverage=coverage, unstable_fraction=unstable_frac,
                band_outlier_fraction=band_frac, out_of_range_pixels=int((agg["out_of_range_any"] & mask).sum()))
    if not coverage >= s.min_mask_coverage:
        reasons.append(f"consistent depth covers {coverage:.0%} of the liver mask (minimum {s.min_mask_coverage:.0%}): "
                       "liver too close to the camera (below its minimum range depth is missing or WRONG), a hand / "
                       "instrument inside the liver mask, specular / dark surface, emitter off, or depth not aligned to colour")
    if not unstable_frac <= s.max_unstable_fraction:
        reasons.append(f"{unstable_frac:.0%} of the measured liver pixels have inconsistent depth over the sequence "
                       f"(limit {s.max_unstable_fraction:.0%}): typical below the camera's minimum range")
    if not band_frac <= s.max_band_outlier_fraction:
        reasons.append(f"{band_frac:.0%} of the liver's depths are more than {1000 * s.max_band_m:.0f} mm from its median "
                       f"(limit {s.max_band_outlier_fraction:.0%}): false depth, or the mask includes background")
    xyz = organized_xyz(z, calib.K1, calib.D1)
    check = xyz_reprojection_error(xyz, calib.K1, calib.D1)
    diag["xyz_reprojection_rms_px"] = check["rms_px"]
    if check["n"] >= 100 and not check["rms_px"] <= 1e-3:          # internal consistency (should be ~1e-9 px)
        reasons.append(f"internal: cloud does not reproject onto its pixels (RMS {check['rms_px']:.3g} px)")
    diag["calibration_id"] = calibration_id(calib)
    diag["calibration_status"] = calibration_status(calib)
    return CaptureResult(not reasons, reasons, colours[0].copy(), xyz, mask, float(stamps[0]), diag)


class PairCollector:
    """Pairs colour and depth images by header stamp for a capture: identical stamps by default (max_skew_s 0), or
    the nearest depth within max_skew_s; each depth image is used once; consecutive accepted pairs are at least
    min_interval_s apart (so the sequence spans real time). Images are opaque here (the node passes messages)."""

    def __init__(self, num_frames: int, max_skew_s: float = 0.0, min_interval_s: float = 0.0, buffer: int = 30):
        self.num_frames, self.max_skew_s, self.min_interval_s, self.buffer = num_frames, max_skew_s, min_interval_s, buffer
        self.depth: list = []                        # (stamp, depth) not yet used, oldest first
        self.colour: list = []                       # colour images waiting for their depth
        self.pairs: list = []                        # (stamp, colour, depth, skew_s)

    @property
    def done(self) -> bool:
        return len(self.pairs) >= self.num_frames

    def add_depth(self, stamp: float, depth) -> None:
        self.depth = (self.depth + [(stamp, depth)])[-self.buffer:]
        self._match()

    def add_colour(self, stamp: float, colour) -> None:
        self.colour = (self.colour + [(stamp, colour)])[-self.buffer:]
        self._match()

    def _match(self) -> None:
        keep = []
        for ts, c in self.colour:
            if self.done:
                break
            if self.pairs and ts - self.pairs[-1][0] < self.min_interval_s - 1e-9:
                continue                                 # too soon after the last pair: dropped
            if self.pairs and ts <= self.pairs[-1][0]:
                continue                                 # not newer than the last pair: dropped
            j = min(range(len(self.depth)), key=lambda k: abs(self.depth[k][0] - ts), default=None)
            if j is not None and abs(self.depth[j][0] - ts) <= self.max_skew_s + 1e-9:
                td, d = self.depth.pop(j)
                self.pairs.append((ts, c, d, td - ts))
            elif not self.depth or self.depth[-1][0] < ts + self.max_skew_s:
                keep.append((ts, c))                     # its depth may still arrive
        self.colour = keep[-self.buffer:]
