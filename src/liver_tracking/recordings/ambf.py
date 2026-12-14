"""Reading AMBF simulator recordings (the stereo recorder's PNG + CSV format).

A recording directory contains::

    left/NNNNNN_<stamp_ns>.png, right/NNNNNN_<stamp_ns>.png   one PNG per camera per pair
    liver_positions.csv   one row per stereo pair: pair_index, left_stamp_ns,
                          right_stamp_ns, position_sample_wall_ns, x, y, z,
                          left_file, right_file
    calibration.json      CameraInfo intrinsics + camera poses in AMBF camera axes
    motions.csv           the commanded motion script (not used here)

What the rows mean (from the recorder's code, checked on recordings):
  * The recorder writes a row only after BOTH PNGs were saved, so a row whose
    PNG is missing on disk lost it after recording (e.g. in a transfer). Such
    pairs are reported as unavailable, never silently skipped.
  * ``x, y, z`` is the liver's MEASURED position in AMBF WORLD coordinates
    (meters), read when the pair was matched, i.e. shortly AFTER the images
    were rendered (``position_sample_wall_ns``), not at exposure. Image stamps
    and sample times have been on the same wall clock in the recordings seen
    so far; ``ground_truth`` can interpolate the positions to image time.
  * Liver orientation and the camera's world pose are not recorded by the experiment_03 recorder.
    A recording whose CSV also has ``qx, qy, qz, qw`` (the liver's measured world orientation,
    quaternion x, y, z, w as in geometry_msgs) gets ``orientation_world_xyzw``; ``ground_truth``
    then also gives the rotation since the reference in the tracker's frame.
  * The December 2026 recorder writes ``roll, pitch, yaw`` instead (radians, the same representation
    as the ADF ``orientation: {r, p, y}`` of the liver body). They are kept as recorded
    (``orientation_world_rpy``); they become ``orientation_world_xyzw`` only when an Euler convention
    is named explicitly (``set_orientation_convention``, e.g. from the evaluation config), because
    the convention is not stated by the recorder. Other orientation columns are not guessed
    (``orientation_columns_unrecognised`` lists candidates).
  * The December 2026 recorder also writes the left camera's world pose (``T_world_left`` in
    calibration.json, AMBF camera axes): ``camera_pose_from_calibration``.

Coordinate frames:
  * AMBF camera axes (CHAI3D convention): the camera looks along -x, +z is up,
    +y is to the right. ``AMBF_TO_OPENCV`` maps them to OpenCV optical axes
    (x right, y down, z forward). Established on experiment_03 by fitting the
    liver mesh silhouettes and checked against stereo depth; see
    docs/TECHNICAL_NOTES.md.
  * Ground-truth translations for the tracker's frame (rectified left camera)
    need the world -> left-camera rotation, which must be SUPPLIED
    (``camera_rotation_from_config``): the recorder does not save it. Without
    it, only frame-independent quantities (displacement magnitude) can be
    compared.

No ROS imports: this reads files only.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from liver_tracking.geometry.calibration import StereoCalibration, compute_rectification

# Named Euler conventions for roll/pitch/yaw columns (scipy sequences; lower case = fixed / extrinsic axes).
#   extrinsic_xyz: R = Rz(yaw) Ry(pitch) Rx(roll), rotations about the FIXED world x, y, z (equivalently
#                  intrinsic z-y'-x''); the common robotics RPY.
#   intrinsic_xyz: R = Rx(roll) Ry(pitch) Rz(yaw), about the moving body axes x, y', z''.
EULER_CONVENTIONS = {"extrinsic_xyz": "xyz", "intrinsic_xyz": "XYZ"}

# Rows: OpenCV x, y, z expressed in AMBF camera axes (x_cv = +y_A, y_cv = -z_A, z_cv = -x_A).
AMBF_TO_OPENCV = np.array([[0.0, 1.0, 0.0],
                           [0.0, 0.0, -1.0],
                           [-1.0, 0.0, 0.0]])


class AmbfRecording:
    """One AMBF stereo recording. Frame index = the recorder's ``pair_index``
    (0..N-1, one per CSV row); ``timestamps_s`` are left-image header stamps
    relative to the first pair."""

    def __init__(self, recording_dir: str | Path):
        self.dir = Path(recording_dir)
        with open(self.dir / "liver_positions.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{self.dir}: liver_positions.csv has no rows")
        self.pair_index = np.array([int(r["pair_index"]) for r in rows])
        if not np.array_equal(self.pair_index, np.arange(len(rows))):
            # The recorder numbers saved pairs consecutively; anything else means
            # the CSV was edited or merged, and frame index != row would be ambiguous.
            raise ValueError(f"{self.dir}: pair_index is not 0..{len(rows) - 1} in order")
        self.left_stamp_ns = np.array([int(r["left_stamp_ns"]) for r in rows], dtype=np.int64)
        self.right_stamp_ns = np.array([int(r["right_stamp_ns"]) for r in rows], dtype=np.int64)
        self.position_sample_ns = np.array([int(r["position_sample_wall_ns"]) for r in rows], dtype=np.int64)
        self.position_world_m = np.array([[float(r[k]) for k in "xyz"] for r in rows])
        cols = set(rows[0])
        self.orientation_world_xyzw = None
        if {"qx", "qy", "qz", "qw"} <= cols:
            q = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in rows])
            n = np.linalg.norm(q, axis=1)
            if np.any(np.abs(n - 1) > 1e-2):
                raise ValueError(f"{self.dir}: qx..qw are not unit quaternions (norm {n.min():.3f}-{n.max():.3f})")
            self.orientation_world_xyzw = q / n[:, None]
        self.orientation_world_rpy = None
        self.orientation_convention = None
        if {"roll", "pitch", "yaw"} <= cols and self.orientation_world_xyzw is None:
            self.orientation_world_rpy = np.array([[float(r[k]) for k in ("roll", "pitch", "yaw")] for r in rows])
        known = {"pair_index", "left_stamp_ns", "right_stamp_ns", "position_sample_wall_ns", "x", "y", "z",
                 "left_file", "right_file", "qx", "qy", "qz", "qw", "roll", "pitch", "yaw"}
        self.orientation_columns_unrecognised = sorted(c for c in cols - known
                                                       if any(k in c.lower() for k in ("q", "rot", "roll", "pitch", "yaw", "orient")))
        self.left_paths = [self.dir / r["left_file"] for r in rows]
        self.right_paths = [self.dir / r["right_file"] for r in rows]
        self.has_left = np.array([p.exists() for p in self.left_paths])
        self.has_right = np.array([p.exists() for p in self.right_paths])
        self.timestamps_s = (self.left_stamp_ns - self.left_stamp_ns[0]) / 1e9

    def __len__(self) -> int:
        return len(self.pair_index)

    def set_orientation_convention(self, convention: str) -> None:
        """Convert the recorded roll / pitch / yaw (radians) with an EXPLICIT Euler convention
        (``EULER_CONVENTIONS``) into ``orientation_world_xyzw`` (world <- liver body)."""
        if self.orientation_world_rpy is None:
            raise ValueError(f"{self.dir}: no roll/pitch/yaw columns")
        from scipy.spatial.transform import Rotation
        seq = EULER_CONVENTIONS[convention]
        self.orientation_world_xyzw = Rotation.from_euler(seq, self.orientation_world_rpy).as_quat()
        self.orientation_convention = convention

    @property
    def available(self) -> np.ndarray:
        """Pairs with both images on disk (bool per frame)."""
        return self.has_left & self.has_right

    def missing_summary(self) -> dict:
        return {"rows": len(self), "complete_pairs": int(self.available.sum()),
                "missing_left": np.nonzero(~self.has_left)[0].tolist(),
                "missing_right": np.nonzero(~self.has_right)[0].tolist()}

    def read_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) BGR images; raises FileNotFoundError for an incomplete pair."""
        images = []
        for path in (self.left_paths[index], self.right_paths[index]):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"frame {index}: cannot read {path}")
            images.append(img)
        return images[0], images[1]

    def frames(self, indices: Iterable[int]) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
        """``(index, timestamp_s, left, right)``, the frame stream used by
        ``sequence.observations``. Request only available frames."""
        for i in indices:
            left, right = self.read_pair(int(i))
            yield int(i), float(self.timestamps_s[i]), left, right

    def load_calibration_json(self) -> dict:
        with open(self.dir / "calibration.json") as f:
            return json.load(f)


def calibration_from_ambf(cal: dict, alpha: float = 0.0) -> StereoCalibration:
    """``StereoCalibration`` (OpenCV conventions, rectified) from the recorder's calibration.json.

    ``T_right_left`` maps left-camera to right-camera coordinates in AMBF camera
    axes; conjugating with ``AMBF_TO_OPENCV`` gives OpenCV's R, T (left -> right).
    The simulated cameras are NOT parallel (experiment_03: toed out by 0.12 deg,
    ~1.3 px of disparity), so rectification is required. No lens distortion.
    """
    C = AMBF_TO_OPENCV
    R = C @ np.asarray(cal["R_right_left"], float) @ C.T
    T = C @ np.asarray(cal["t_right_left"], float)
    left, right = cal["cameras"]["left"], cal["cameras"]["right"]
    if (left["width"], left["height"]) != (right["width"], right["height"]):
        raise ValueError("left and right image sizes differ")
    if any(abs(d) > 0 for d in list(left["D"]) + list(right["D"])):
        raise ValueError("non-zero distortion in calibration.json; the plumb_bob model is not handled here")
    calib = StereoCalibration(
        image_size=(int(left["width"]), int(left["height"])),
        K1=np.asarray(left["K"], float), D1=np.zeros(5), K2=np.asarray(right["K"], float), D2=np.zeros(5),
        R=R, T=T.reshape(3, 1),
        meta={"swap_lr": False, "source": "AMBF recorder calibration.json",
              "axes": "AMBF camera axes converted with liver_tracking.ambf.AMBF_TO_OPENCV",
              "parent_frame": cal.get("parent_frame", "")})
    return compute_rectification(calib, alpha)


def camera_rotation_from_config(cfg: dict) -> np.ndarray:
    """World -> left OpenCV camera rotation (3x3) from an evaluation config block.

    Accepted forms (exactly one):
      * ``R_cam_from_world``: 3x3, OpenCV left-camera axes (e.g. a fitted estimate).
      * ``T_world_from_left_camera_ambf``: 4x4 world pose of the left camera
        in AMBF camera axes, as the simulator reports it; converted here.
    """
    keys = [k for k in ("R_cam_from_world", "T_world_from_left_camera_ambf") if cfg.get(k) is not None]
    if len(keys) != 1:
        raise ValueError("give exactly one of R_cam_from_world or T_world_from_left_camera_ambf")
    if keys[0] == "R_cam_from_world":
        R = np.asarray(cfg["R_cam_from_world"], float)
    else:
        R = AMBF_TO_OPENCV @ np.asarray(cfg["T_world_from_left_camera_ambf"], float)[:3, :3].T
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
        raise ValueError("camera rotation is not a proper rotation matrix")
    # Re-orthonormalise (configs hold rounded values).
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def camera_pose_from_calibration(cal: dict) -> np.ndarray | None:
    """The recorder's world pose of the LEFT camera (4x4: left-camera coordinates in AMBF camera axes ->
    world; the camera looks along -x, +y right, +z up; ``AMBF_TO_OPENCV`` converts), or None when not recorded.
    Checked against the CameraFrame pose composed with ``T_parent_left`` when both are present."""
    if cal.get("T_world_left") is None:
        return None
    T = np.asarray(cal["T_world_left"], float)
    if cal.get("T_world_camera_frame") is not None and cal.get("T_parent_left") is not None:
        T2 = np.asarray(cal["T_world_camera_frame"], float) @ np.asarray(cal["T_parent_left"], float)
        if not np.allclose(T, T2, atol=1e-6):
            raise ValueError("calibration.json: T_world_left != T_world_camera_frame @ T_parent_left")
    return T


def camera_position_from_config(cfg: dict) -> np.ndarray | None:
    """World position of the left camera from an evaluation config block (only with
    ``T_world_from_left_camera_ambf``; a fitted ``R_cam_from_world`` carries no position)."""
    T = cfg.get("T_world_from_left_camera_ambf")
    return None if T is None else np.asarray(T, float)[:3, 3].copy()


def orientations_at_image_time(rec: AmbfRecording) -> np.ndarray:
    """Liver orientations (xyzw) spherically interpolated from their sample times to the left-image
    stamps (clamped at the ends), as ``positions_at_image_time`` does for positions."""
    from scipy.spatial.transform import Rotation, Slerp
    if rec.orientation_world_xyzw is None:
        raise ValueError("no orientations (set_orientation_convention first)")
    origin = rec.left_stamp_ns[0]
    t = (rec.position_sample_ns - origin).astype(np.float64)
    q = np.clip((rec.left_stamp_ns - origin).astype(np.float64), t[0], t[-1])
    return Slerp(t, Rotation.from_quat(rec.orientation_world_xyzw))(q).as_quat()


def body_pose_in_camera(rec: AmbfRecording, R_cam_from_world: np.ndarray, camera_position_world: np.ndarray,
                        R_rect: np.ndarray | None = None, time_alignment: str = "recorded") -> tuple[np.ndarray, np.ndarray]:
    """Per frame, the liver body's orientation (N, 3, 3) and origin (N, 3) in the rectified left camera frame
    (metres), ASSUMING the recorded x, y, z is the body origin about which the recorded orientation turns.
    A reference point p (rectified camera frame at the reference) is then at
    ``o[f] + R[f] R[ref]^T (p - o[ref])`` in frame f."""
    from scipy.spatial.transform import Rotation
    Rr = np.eye(3) if R_rect is None else np.asarray(R_rect, float)
    M = Rr @ np.asarray(R_cam_from_world, float)
    pos = positions_at_image_time(rec) if time_alignment == "interpolated" else rec.position_world_m
    o = (pos - np.asarray(camera_position_world, float)) @ M.T
    if rec.orientation_world_xyzw is None:
        raise ValueError("no orientations (set_orientation_convention first)")
    q = orientations_at_image_time(rec) if time_alignment == "interpolated" else rec.orientation_world_xyzw
    Rb = np.einsum("ij,njk->nik", M, Rotation.from_quat(q).as_matrix())
    return Rb, o


def positions_at_image_time(rec: AmbfRecording) -> np.ndarray:
    """Liver world positions linearly interpolated from their sample times to
    the left-image stamps (clamped at the ends).

    Assumes the two stamps share a clock and the liver moves linearly between
    samples (~90 ms apart). It removes the sampling delay during smooth motion;
    it cannot fix positions that are themselves stale, or motion faster than
    the sampling (e.g. the hold-phase toggling seen in experiment_03).
    """
    # Subtract a common origin in integer ns first: float64 cannot hold ~1.8e18 ns exactly.
    origin = rec.left_stamp_ns[0]
    t = (rec.position_sample_ns - origin).astype(np.float64)
    q = (rec.left_stamp_ns - origin).astype(np.float64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("position sample times are not increasing")
    return np.stack([np.interp(q, t, rec.position_world_m[:, k]) for k in range(3)], axis=1)


def ground_truth(rec: AmbfRecording, reference_frames: Iterable[int], *, time_alignment: str = "recorded",
                 R_cam_from_world: np.ndarray | None = None, R_rect: np.ndarray | None = None) -> dict:
    """Ground-truth motion of every row relative to the reference state.

    Args:
      reference_frames: frames whose (mean) position defines the reference;
        use the same frames the tracker's reference was built from.
      time_alignment: "recorded" (positions as logged) or "interpolated"
        (``positions_at_image_time``); the reference uses the same choice.
      R_cam_from_world: world -> left OpenCV camera; enables ``tx_m..tz_m``.
      R_rect: the calibration's ``R1`` (left camera -> rectified left), the
        tracker's frame. Defaults to identity.

    Returns arrays keyed like ``evaluation.load_ground_truth``: ``frame_index``,
    ``timestamp_s``, ``dx_world_m..dz_world_m``, ``displacement_m`` and, with a
    camera rotation, ``tx_m, ty_m, tz_m`` in the rectified left frame. If the
    recording has orientations (and a camera rotation is given): ``R_rel`` (N, 3, 3),
    the liver rotation since the reference in the rectified left frame (the
    rotation part of the tracker's T_current_from_reference), and ``rotation_deg``.
    Orientations follow ``time_alignment`` too (slerp for "interpolated"); the reference
    orientation is that of the first reference frame.
    """
    if time_alignment == "recorded":
        pos = rec.position_world_m
    elif time_alignment == "interpolated":
        pos = positions_at_image_time(rec)
    else:
        raise ValueError(f"time_alignment must be 'recorded' or 'interpolated', not {time_alignment!r}")
    ref = pos[list(reference_frames)].mean(axis=0)
    d = pos - ref
    gt = {"frame_index": rec.pair_index.copy(), "timestamp_s": rec.timestamps_s.copy(),
          "dx_world_m": d[:, 0], "dy_world_m": d[:, 1], "dz_world_m": d[:, 2],
          "displacement_m": np.linalg.norm(d, axis=1)}
    if R_cam_from_world is not None:
        R = (np.eye(3) if R_rect is None else np.asarray(R_rect, float)) @ np.asarray(R_cam_from_world, float)
        t = d @ R.T
        gt.update({"tx_m": t[:, 0], "ty_m": t[:, 1], "tz_m": t[:, 2]})
        if rec.orientation_world_xyzw is not None:
            from scipy.spatial.transform import Rotation
            q = orientations_at_image_time(rec) if time_alignment == "interpolated" else rec.orientation_world_xyzw
            Rw = Rotation.from_quat(q).as_matrix()                                   # world <- liver body
            Rw0 = Rw[list(reference_frames)[0]]
            # a reference point p moves to R_w(t) R_w(ref)^T p (world, about the body origin); in the tracker's frame
            # the rotation part is R (R_w(t) R_w(ref)^T) R^T, with R = R_rect R_cam_from_world
            R_rel = np.einsum("ij,njk,lk->nil", R, Rw @ Rw0.T, R)
            gt["R_rel"] = R_rel
            gt["rotation_deg"] = np.degrees(np.arccos(np.clip((np.trace(R_rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return gt


def write_ground_truth_csv(path: str | Path, gt: dict) -> None:
    """CSV readable by ``evaluation.load_ground_truth`` (and evaluate_tracking)."""
    keys = [k for k in gt if np.ndim(gt[k]) == 1]          # per-frame scalars (not the R_rel matrices)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(len(gt["frame_index"])):
            w.writerow([int(gt[k][i]) if k == "frame_index" else repr(float(gt[k][i])) for k in keys])
