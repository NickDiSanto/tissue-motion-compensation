"""Stereo checkerboard calibration, rectification, and config I/O.

Conventions (OpenCV / ROS):
  * Units are meters.
  * ``R, T`` map points from the left camera frame to the right camera frame:
    ``X_right = R @ X_left + T``. For a normal left/right rig T[0] < 0 and
    ``|T|`` is the baseline.
  * ``R1, R2, P1, P2, Q`` are the outputs of ``cv2.stereoRectify``. The
    rectified left camera frame (``R1 @ X_left``) is the reference frame for
    all 3D geometry produced later in the pipeline.

Provisional calibrations (``meta.provisional_nov6`` or ``meta.provisional`` true) were NOT fitted on a checkerboard of their
session: only their rectified rows were realigned. They are fit for offline
relative-motion analysis only. Their ``P2`` is a map-generation matrix (it carries
the row shift): never use it to project into the corrected right image (use
``P1``'s cy), and never use such a file for live metric robot targeting
(``require_metric`` raises).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from liver_tracking.configuration import load_yaml_mapping, mapping_section

PROVISIONAL_META_KEYS = ("provisional_nov6", "provisional")


class ProvisionalCalibrationError(RuntimeError):
    """A provisional calibration was used where a verified metric one is required."""


# findChessboardCornersSB is much more robust than the classic detector on the
# noisy endoscope images; ACCURACY enables its sub-pixel refinement.
_SB_FLAGS = (cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
             | cv2.CALIB_CB_ACCURACY)


def board_object_points(pattern: tuple[int, int], square_m: float) -> np.ndarray:
    """3D corner coordinates on the board plane (z=0), row-major as OpenCV
    returns them. ``pattern`` = (inner corners per row, inner corners per col)."""
    cols, rows = pattern
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = grid * square_m
    return obj


def detect_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return (N, 2) float32 sub-pixel corners or None if the board is not found."""
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=_SB_FLAGS)
    return corners.reshape(-1, 2).astype(np.float32) if ok else None


def coverage(corners: np.ndarray, size: tuple[int, int], grid=(8, 6)) -> float:
    """Share of the cells of a ``grid`` over the image that contain at least one corner."""
    p = corners.reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    cx = np.clip((p[:, 0] / size[0] * grid[0]).astype(int), 0, grid[0] - 1)
    cy = np.clip((p[:, 1] / size[1] * grid[1]).astype(int), 0, grid[1] - 1)
    return float(len(set(zip(cx.tolist(), cy.tolist()))) / (grid[0] * grid[1]))


def board_scale(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """Similarity fit B ~ s R A + t (Umeyama): (s, tilt of the board normal from the optical axis, deg)."""
    a, b = A - A.mean(0), B - B.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    n = (U @ D @ Vt)[:, 2]                                    # board z axis in the camera frame
    return s, float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


def still_poses(still: np.ndarray, min_len: int = 10, max_gap: int = 2) -> list[tuple[int, int]]:
    """[start, stop) frame runs of ``still`` (gaps of at most ``max_gap`` frames bridged) lasting at
    least ``min_len`` frames: one entry per distinct still board pose."""
    idx = np.nonzero(still)[0]
    if not len(idx):
        return []
    runs, a = [], idx[0]
    for p, q in zip(idx[:-1], idx[1:]):
        if q - p > max_gap + 1:
            runs.append((int(a), int(p) + 1))
            a = q
    runs.append((int(a), int(idx[-1]) + 1))
    return [r for r in runs if r[1] - r[0] >= min_len]


@dataclass
class StereoCalibration:
    image_size: tuple[int, int]          # (width, height)
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    # Rectification (filled by ``compute_rectification``)
    R1: np.ndarray | None = None
    R2: np.ndarray | None = None
    P1: np.ndarray | None = None
    P2: np.ndarray | None = None
    Q: np.ndarray | None = None
    rectify_alpha: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def rectified_focal_px(self) -> float:
        return float(self.P1[0, 0])

    @property
    def is_monocular(self) -> bool:
        """A single camera (``monocular_calibration``): no right camera, ``R1`` = identity, so the "rectified left"
        frame used everywhere downstream IS this camera's own optical frame (undistorted, never rotated)."""
        return self.meta.get("camera_model") == "monocular"

    @property
    def is_provisional(self) -> bool:
        """True for calibrations marked provisional in ``meta`` (see module docstring)."""
        return any(bool(self.meta.get(k)) for k in PROVISIONAL_META_KEYS)

    def require_metric(self, purpose: str) -> None:
        """Raise ``ProvisionalCalibrationError`` if this calibration is provisional.
        Call before any use that needs verified metric geometry or a valid right
        projection matrix (live robot targeting, right-image projection)."""
        if self.is_provisional:
            raise ProvisionalCalibrationError(
                f"{purpose}: this calibration is PROVISIONAL ({self.meta.get('note', 'see meta')}); it is only "
                "valid for offline relative-motion analysis. Its P2 must not be used for right-image projection. "
                "Calibrate the session with a checkerboard first.")

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a, float).tolist()
        if self.is_monocular:
            return {"camera_model": "monocular", "image_size": list(self.image_size),
                    "camera": {"K": arr(self.K1), "D": arr(self.D1.ravel())},
                    "undistorted_K": arr(self.P1[:, :3]),
                    "meta": {k: v for k, v in self.meta.items() if k != "camera_model"}}
        return {
            "image_size": list(self.image_size),
            "left": {"K": arr(self.K1), "D": arr(self.D1.ravel())},
            "right": {"K": arr(self.K2), "D": arr(self.D2.ravel())},
            "extrinsics_left_to_right": {"R": arr(self.R), "T": arr(self.T.ravel())},
            "rectification": {
                "alpha": self.rectify_alpha,
                "R1": arr(self.R1), "R2": arr(self.R2),
                "P1": arr(self.P1), "P2": arr(self.P2), "Q": arr(self.Q),
            },
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("# Monocular camera model (units: meters; undistorted_K = the pinhole the tracker uses).\n"
                    if self.is_monocular else "# Stereo calibration (units: meters). Generated by "
                    "the original stereo calibration procedure using the native checkerboard pairs.\n")
            yaml.safe_dump(self.to_dict(), f, sort_keys=False,
                           default_flow_style=None, width=120)

    @classmethod
    def load(cls, path: str | Path) -> "StereoCalibration":
        """Load camera intrinsics and metric extrinsics from the calibration YAML."""
        d = load_yaml_mapping(path)

        def matrix(label: str, value, shape: tuple[int, ...]) -> np.ndarray:
            array = np.asarray(value, dtype=float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{label} must be a finite array of shape {shape}")
            return array

        try:
            size = tuple(d["image_size"])
            if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                raise ValueError("image_size must contain two positive integers (width, height)")
            meta = d.get("meta") or {}
            if not isinstance(meta, dict):
                raise ValueError("meta must be a mapping")
            if "camera_model" in d:
                if d["camera_model"] != "monocular":
                    raise ValueError(f"unknown camera_model {d['camera_model']!r} (expected 'monocular')")
                camera = d["camera"]
                return monocular_calibration(size, camera["K"], camera["D"],
                                             K_new=d.get("undistorted_K"), meta=meta)
            intrinsics, distortion = [], []
            for side in ("left", "right"):
                camera = d[side]
                K = matrix(f"{side}.K", camera["K"], (3, 3))
                D = np.asarray(camera["D"], dtype=float)
                if K[0, 0] <= 0 or K[1, 1] <= 0:
                    raise ValueError(f"{side}.K focal lengths must be positive")
                if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
                    raise ValueError(f"{side}.D must contain 4, 5, 8, 12, or 14 finite OpenCV coefficients")
                intrinsics.append(K)
                distortion.append(D)
            extrinsics = d["extrinsics_left_to_right"]
            rect = mapping_section(d, "rectification", source=path)
            shapes = {"R1": (3, 3), "R2": (3, 3), "P1": (3, 4), "P2": (3, 4), "Q": (4, 4)}
            rectified = {key: matrix(f"rectification.{key}", rect[key], shape) if rect.get(key) is not None else None
                         for key, shape in shapes.items()}
            translation = matrix("extrinsics_left_to_right.T",
                                 np.asarray(extrinsics["T"], dtype=float).ravel(), (3,)).reshape(3, 1)
            if not np.any(translation):
                raise ValueError("extrinsics_left_to_right.T must give a nonzero stereo baseline in metres")
            return cls(
                image_size=size, K1=intrinsics[0], D1=distortion[0], K2=intrinsics[1], D2=distortion[1],
                R=matrix("extrinsics_left_to_right.R", extrinsics["R"], (3, 3)),
                T=translation, rectify_alpha=rect.get("alpha"), meta=meta, **rectified,
            )
        except (KeyError, TypeError, ValueError) as exc:
            field = f"missing field {exc}" if isinstance(exc, KeyError) else str(exc)
            raise ValueError(f"{path}: {field}") from exc


def monocular_calibration(image_size, K, D, *, K_new=None, meta: dict | None = None) -> StereoCalibration:
    """A SINGLE camera (e.g. an RGB-D or structured-light sensor's colour camera) in the type every consumer takes.

    Conventions, chosen so that no downstream code changes meaning:
      * ``K, D``: the camera's own OpenCV intrinsics and distortion (raw sensor image, ``image_size`` = (w, h)).
      * ``R1`` = identity and ``P1`` = [K_new | 0]: ``Rectifier`` then only UNDISTORTS (to the pinhole ``K_new``,
        default ``K``) and never rotates, so the tracker's "rectified left" frame is this camera's optical frame
        (OpenCV axes, metres) and the target bridge's ``R1^T`` is the identity: geometry already expressed in the
        camera frame is never rotated by a stereo rectification.
      * No right camera: ``K2 D2 R T R2 P2 Q`` are None; stereo reconstruction refuses such a calibration.
      * Metric status is NOT implied by the source: ``calibration_status`` reports it as unverified unless
        ``meta.metric_verified`` records a held-out check (a sensor's factory intrinsics are not such a check)."""
    K = np.asarray(K, float).reshape(3, 3)
    D = np.asarray(D, float).ravel()
    Kn = K.copy() if K_new is None else np.asarray(K_new, float).reshape(3, 3)
    w, h = (int(v) for v in image_size)
    for name, M in (("K", K), ("undistorted_K", Kn)):
        if (not np.isfinite(M).all() or M[0, 0] <= 0 or M[1, 1] <= 0 or M[0, 1] != 0 or M[1, 0] != 0
                or not np.array_equal(M[2], [0.0, 0.0, 1.0])):
            raise ValueError(f"{name} must be a finite pinhole matrix without skew: {M.tolist()}")
    if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        raise ValueError(f"distortion must have 4, 5, 8, 12 or 14 finite OpenCV coefficients, got {D.size}")
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image size {image_size}")
    return StereoCalibration(image_size=(w, h), K1=K, D1=D, K2=None, D2=None, R=None, T=None,
                             R1=np.eye(3), P1=np.hstack([Kn, np.zeros((3, 1))]),
                             meta={**(meta or {}), "camera_model": "monocular"})


def calibrate_stereo(obj_pts: list[np.ndarray], pts_l: list[np.ndarray],
                     pts_r: list[np.ndarray], image_size: tuple[int, int],
                     dist_flags: int = 0) -> tuple[StereoCalibration, dict]:
    """Calibrate each camera independently, then solve for the stereo extrinsics
    with the intrinsics held fixed, then jointly refine everything.

    Returns the calibration plus a diagnostics dict: RMS reprojection errors
    (px) and the per-view stereo errors (n_views, 2) used to reject outliers.
    """
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
    mono_flags = dist_flags
    K_init = [None, None]
    if dist_flags & cv2.CALIB_FIX_ASPECT_RATIO:
        # FIX_ASPECT_RATIO keeps fx/fy from the initial matrix, so supply a
        # square-pixel guess (focal length value itself is refined).
        w, h = image_size
        K_init = [np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], float) for _ in range(2)]
        mono_flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(
        obj_pts, pts_l, image_size, K_init[0], None, flags=mono_flags, criteria=crit)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(
        obj_pts, pts_r, image_size, K_init[1], None, flags=mono_flags, criteria=crit)

    # Stage 1: extrinsics only.
    _, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj_pts, pts_l, pts_r, K1, D1, K2, D2, image_size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    # Stage 2: joint refinement starting from the stage-1 solution.
    rms_st, K1, D1, K2, D2, R, T, _, _, _, _, view_err_st = cv2.stereoCalibrateExtended(
        obj_pts, pts_l, pts_r, K1, D1, K2, D2, image_size, R, T,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | dist_flags, criteria=crit)

    calib = StereoCalibration(image_size=tuple(image_size), K1=K1, D1=D1,
                              K2=K2, D2=D2, R=R, T=T.reshape(3, 1))
    diag = {
        "rms_left_px": float(rms_l), "rms_right_px": float(rms_r),
        "rms_stereo_px": float(rms_st),
        "view_err_stereo": np.asarray(view_err_st).reshape(len(obj_pts), 2),
    }
    return calib, diag


def compute_rectification(calib: StereoCalibration, alpha: float = 0.0) -> StereoCalibration:
    """Fill R1/R2/P1/P2/Q in place (and return ``calib``).

    ``alpha=0`` crops to valid pixels only (no black borders), which keeps
    StereoSGBM from matching invalid regions; ``alpha=1`` keeps all pixels.
    ``CALIB_ZERO_DISPARITY`` makes both rectified principal points equal so that
    disparity = x_left - x_right directly.
    """
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        calib.K1, calib.D1, calib.K2, calib.D2, calib.image_size, calib.R, calib.T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    calib.R1, calib.R2, calib.P1, calib.P2, calib.Q = R1, R2, P1, P2, Q
    calib.rectify_alpha = float(alpha)
    return calib


def calibration_status(calib: StereoCalibration) -> str:
    """What is known about the calibration's metric validity (never inferred from the file existing)."""
    if calib.is_provisional:
        return "provisional: offline research only, not metric"
    if calib.meta.get("metric_verified"):
        return "verified: " + str(calib.meta.get("metric_verified"))
    if calib.is_monocular:
        return "unverified: monocular camera model (" + str(calib.meta.get("source", "source not recorded")) + \
            "), no held-out metric check recorded"
    return "unverified: fitted to a checkerboard, no held-out metric check recorded"


CALIBRATION_ID_FIELDS = ("K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q")


def calibration_id(calib: StereoCalibration) -> str:
    """Deterministic identity of a calibration's NUMBERS: 16 hex digits of a SHA-256 over the image size and
    ``CALIBRATION_ID_FIELDS`` (little-endian float64). Two nodes that loaded the same calibration get the same id
    whatever the file's path, comments or formatting; any changed parameter changes it. The perception nodes
    publish it in their status and the target bridge compares it with its own (its R1 must be the tracker's)."""
    h = hashlib.sha256(np.asarray(calib.image_size, "<i8").tobytes())
    for name in CALIBRATION_ID_FIELDS:
        v = getattr(calib, name)
        h.update(name.encode())
        if v is not None:
            h.update(np.asarray(v, "<f8").ravel().tobytes())
    return h.hexdigest()[:16]


class Rectifier:
    """Precomputes remap tables once; rectifying a pair is then two ``remap``s."""

    def __init__(self, calib: StereoCalibration):
        rectified = (calib.R1, calib.P1) if calib.is_monocular else (calib.R1, calib.R2, calib.P1, calib.P2)
        if any(matrix is None for matrix in rectified):
            raise ValueError("calibration has incomplete rectification; call compute_rectification for a stereo camera")
        self.calib = calib
        size = tuple(calib.image_size)
        self.map_l = cv2.initUndistortRectifyMap(calib.K1, calib.D1, calib.R1, calib.P1,
                                                 size, cv2.CV_16SC2)
        # a monocular calibration has no right camera: map_l only undistorts (R1 = identity)
        self.map_r = None if calib.is_monocular else cv2.initUndistortRectifyMap(calib.K2, calib.D2, calib.R2, calib.P2,
                                                                                 size, cv2.CV_16SC2)

    def rectify(self, left: np.ndarray, right: np.ndarray,
                interpolation: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, np.ndarray]:
        if self.map_r is None:
            raise ValueError("monocular calibration: there is no right image to rectify")
        return (cv2.remap(left, *self.map_l, interpolation),
                cv2.remap(right, *self.map_r, interpolation))

    def rectify_points(self, pts_l: np.ndarray, pts_r: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Map raw pixel coordinates (N, 2) to rectified pixel coordinates."""
        c = self.calib
        rl = cv2.undistortPoints(pts_l.reshape(-1, 1, 2).astype(np.float64),
                                 c.K1, c.D1, R=c.R1, P=c.P1).reshape(-1, 2)
        rr = cv2.undistortPoints(pts_r.reshape(-1, 1, 2).astype(np.float64),
                                 c.K2, c.D2, R=c.R2, P=c.P2).reshape(-1, 2)
        return rl, rr


def measure_row_alignment(rect_l: np.ndarray, rect_r: np.ndarray, border: int = 40
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense check of a rectified pair using DIS optical flow left -> right.

    Returns ``(dy, dx, mask)`` per left pixel: ``dy`` is the vertical
    misalignment (should be ~0 everywhere after good rectification), ``-dx`` is
    the disparity, and ``mask`` marks pixels where the flow is trustworthy
    (forward-backward consistent, textured, not in the black border).

    Sparse feature matching only finds ~100 matches on these noisy endoscope
    images; dense flow covers the whole field of view.
    """
    gl, gr = [cv2.GaussianBlur(x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (5, 5), 0)
              for x in (rect_l, rect_r)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fwd = dis.calc(gl, gr, None)
    bwd = dis.calc(gr, gl, None)
    h, w = gl.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x, map_y = xx + fwd[..., 0], yy + fwd[..., 1]
    bx = cv2.remap(bwd[..., 0], map_x, map_y, cv2.INTER_LINEAR)
    by = cv2.remap(bwd[..., 1], map_x, map_y, cv2.INTER_LINEAR)
    fb_err = np.hypot(fwd[..., 0] + bx, fwd[..., 1] + by)
    grad = np.hypot(cv2.Sobel(gl, cv2.CV_32F, 1, 0), cv2.Sobel(gl, cv2.CV_32F, 0, 1))
    texture = cv2.GaussianBlur(grad, (15, 15), 0)
    mask = (fb_err < 0.5) & (texture > np.percentile(texture, 40)) & (gl > 15)
    mask &= cv2.remap(gr, map_x, map_y, cv2.INTER_NEAREST) > 15
    mask[:border], mask[-border:], mask[:, :border], mask[:, -border:] = False, False, False, False
    return fwd[..., 1], fwd[..., 0], mask


def draw_epipolar_check(rect_l: np.ndarray, rect_r: np.ndarray, spacing: int = 60,
                        scale: float = 0.5) -> np.ndarray:
    """Side-by-side rectified pair with horizontal guide lines. Corresponding
    features should lie on the same line in both images."""
    vis = np.hstack([rect_l, rect_r])
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    colors = [(0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]
    for k, y in enumerate(range(spacing // 2, vis.shape[0], spacing)):
        cv2.line(vis, (0, y), (vis.shape[1] - 1, y), colors[k % len(colors)], 1, cv2.LINE_AA)
    return cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
