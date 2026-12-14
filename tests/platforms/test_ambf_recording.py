"""AMBF recording adapter: reading, calibration conversion, ground truth (synthetic files only)."""

import json

import cv2
import numpy as np
import pytest

from liver_tracking.recordings.ambf import (
    AMBF_TO_OPENCV, AmbfRecording, calibration_from_ambf, camera_rotation_from_config, ground_truth, positions_at_image_time, write_ground_truth_csv,
)
from liver_tracking.geometry.disparity import project_points

T0 = 1_795_552_360_000_000_000  # an arbitrary wall-clock stamp (ns)


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _calibration_json(toe_rad=0.0021):
    """Recorder-style calibration: left/right 2 mm apart along AMBF +y (camera right),
    right camera rotated about AMBF z (up) by ``toe_rad``."""
    T_rl = np.eye(4)
    T_rl[:3, :3] = _rotz(-toe_rad)
    T_rl[:3, 3] = [0.0, -0.002, 0.0]
    K = [[461.0, 0.0, 320.0], [0.0, 461.0, 240.0], [0.0, 0.0, 1.0]]
    cam = {"width": 640, "height": 480, "frame_id": "x", "distortion_model": "plumb_bob", "D": [], "K": K}
    return {"T_right_left": T_rl.tolist(), "R_right_left": T_rl[:3, :3].tolist(),
            "t_right_left": T_rl[:3, 3].tolist(), "parent_frame": "BODY CameraFrame",
            "cameras": {"left": cam, "right": dict(cam)}}


def _write_recording(tmp_path, n=6, missing_right=(2,), missing_left=()):
    """n pairs at ~90 ms; positions sampled 30 ms after each image; liver moving +x 2 mm per pair."""
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    lines = ["pair_index,left_stamp_ns,right_stamp_ns,position_sample_wall_ns,x,y,z,left_file,right_file"]
    for i in range(n):
        stamp = T0 + i * 90_000_000
        lf, rf = f"left/{i:06d}_{stamp}.png", f"right/{i:06d}_{stamp}.png"
        img = np.full((48, 64, 3), 10 * i, np.uint8)
        if i not in missing_left:
            cv2.imwrite(str(tmp_path / lf), img)
        if i not in missing_right:
            cv2.imwrite(str(tmp_path / rf), img + 1)
        x = 0.05 + 0.002 * i
        lines.append(f"{i},{stamp},{stamp},{stamp + 30_000_000},{x},0.26,0.74,{lf},{rf}")
    (tmp_path / "liver_positions.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "calibration.json").write_text(json.dumps(_calibration_json()))
    return tmp_path


def test_reads_rows_timestamps_and_flags_incomplete_pairs(tmp_path):
    rec = AmbfRecording(_write_recording(tmp_path, missing_right=(2,), missing_left=(4,)))
    assert len(rec) == 6
    np.testing.assert_allclose(rec.timestamps_s, 0.09 * np.arange(6))
    np.testing.assert_array_equal(rec.available, [True, True, False, True, False, True])
    assert rec.missing_summary() == {"rows": 6, "complete_pairs": 4, "missing_left": [4], "missing_right": [2]}
    frames = list(rec.frames([0, 3]))
    assert [f[0] for f in frames] == [0, 3] and frames[1][1] == pytest.approx(0.27)
    assert frames[1][2][0, 0, 0] == 30 and frames[1][3][0, 0, 0] == 31  # left / right files
    with pytest.raises(FileNotFoundError):
        rec.read_pair(2)


def test_rejects_non_consecutive_pair_index(tmp_path):
    _write_recording(tmp_path)
    p = tmp_path / "liver_positions.csv"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0]] + lines[2:]) + "\n")  # drop pair 0
    with pytest.raises(ValueError, match="pair_index"):
        AmbfRecording(tmp_path)


def test_axis_mapping_is_a_proper_rotation():
    C = AMBF_TO_OPENCV
    np.testing.assert_allclose(C @ C.T, np.eye(3))
    assert np.linalg.det(C) == pytest.approx(1.0)
    # AMBF camera looks along -x with +z up and +y right.
    np.testing.assert_allclose(C @ [-1, 0, 0], [0, 0, 1])   # forward -> OpenCV +z
    np.testing.assert_allclose(C @ [0, 0, 1], [0, -1, 0])   # up -> OpenCV -y
    np.testing.assert_allclose(C @ [0, 1, 0], [1, 0, 0])    # right -> OpenCV +x


def test_calibration_conversion_rectifies_toed_out_cameras():
    """A point 0.2 m ahead must project to the same row in both rectified images
    with disparity f*B/Z; without the 0.12 deg toe-out correction it would be off by ~1 px."""
    calib = calibration_from_ambf(_calibration_json())
    np.testing.assert_allclose(calib.T.ravel(), [-0.002, 0, 0], atol=1e-12)  # right camera at +x
    assert calib.baseline_m == pytest.approx(0.002)
    # Build the right-camera point with the recorder's AMBF transform directly, so the
    # test also checks the axis conversion, not just OpenCV's self-consistency.
    cal = _calibration_json()
    X_left = np.array([[0.01, -0.02, 0.2]])                          # left camera frame (OpenCV)
    X_left_ambf = X_left @ AMBF_TO_OPENCV                            # = (C.T @ x) per row
    T_rl = np.array(cal["T_right_left"])
    X_right = (X_left_ambf @ T_rl[:3, :3].T + T_rl[:3, 3]) @ AMBF_TO_OPENCV.T
    uv_l = project_points(X_left @ calib.R1.T, calib.P1)
    uv_r = project_points(X_right @ calib.R2.T, np.c_[calib.P2[:, :3], np.zeros(3)])  # right camera's own frame
    assert uv_l[0, 1] == pytest.approx(uv_r[0, 1], abs=1e-6)
    f_b = -calib.P2[0, 3]
    Z_rect = (X_left @ calib.R1.T)[0, 2]
    assert uv_l[0, 0] - uv_r[0, 0] == pytest.approx(f_b / Z_rect, rel=1e-6)
    parallel = calibration_from_ambf(_calibration_json(toe_rad=0.0))
    raw_disparity_change = 461.0 * 0.0021                            # what ignoring the rotation would cost
    assert abs(np.degrees(np.arccos((np.trace(calib.R) - 1) / 2)) - 0.1203) < 1e-3
    assert np.allclose(parallel.R, np.eye(3)) and raw_disparity_change > 0.9


def test_calibration_rejects_distortion():
    cal = _calibration_json()
    cal["cameras"]["left"]["D"] = [0.1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="distortion"):
        calibration_from_ambf(cal)


def test_camera_rotation_from_either_form():
    R_cw = AMBF_TO_OPENCV @ _rotz(0.3).T
    T_wc = np.eye(4)
    T_wc[:3, :3] = _rotz(0.3)
    np.testing.assert_allclose(camera_rotation_from_config({"T_world_from_left_camera_ambf": T_wc.tolist()}),
                               R_cw, atol=1e-12)
    np.testing.assert_allclose(camera_rotation_from_config({"R_cam_from_world": R_cw.tolist()}), R_cw,
                               atol=1e-12)
    with pytest.raises(ValueError):
        camera_rotation_from_config({"R_cam_from_world": R_cw.tolist(), "T_world_from_left_camera_ambf": T_wc})
    with pytest.raises(ValueError, match="rotation"):
        camera_rotation_from_config({"R_cam_from_world": (2 * np.eye(3)).tolist()})


def test_ground_truth_is_relative_to_the_reference_frames(tmp_path):
    rec = AmbfRecording(_write_recording(tmp_path))
    gt = ground_truth(rec, [1])                                        # reference = pair 1, not the start
    np.testing.assert_allclose(gt["dx_world_m"], 0.002 * (np.arange(6) - 1), atol=1e-12)
    np.testing.assert_allclose(gt["displacement_m"], np.abs(0.002 * (np.arange(6) - 1)), atol=1e-12)
    assert "tx_m" not in gt                                            # no rotation, no camera vectors
    gt2 = ground_truth(rec, [0, 1, 2])                                 # mean of a window
    assert gt2["dx_world_m"][1] == pytest.approx(0.0)


def test_ground_truth_camera_frame_vectors(tmp_path):
    rec = AmbfRecording(_write_recording(tmp_path))
    R_cw = AMBF_TO_OPENCV @ _rotz(0.4).T
    R1 = _rotz(0.01)
    gt = ground_truth(rec, [0], R_cam_from_world=R_cw, R_rect=R1)
    expected = (R1 @ R_cw @ np.array([0.002 * 3, 0, 0]))
    np.testing.assert_allclose([gt["tx_m"][3], gt["ty_m"][3], gt["tz_m"][3]], expected, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(np.c_[gt["tx_m"], gt["ty_m"], gt["tz_m"]], axis=1),
                               gt["displacement_m"], atol=1e-12)    # rotation keeps the magnitude


def test_interpolation_to_image_time(tmp_path):
    """Positions are sampled 30 ms after each image while moving 2 mm per 90 ms:
    at image time the liver was 2/3 mm behind the logged value (ends clamped)."""
    rec = AmbfRecording(_write_recording(tmp_path))
    p = positions_at_image_time(rec)
    assert p[0, 0] == pytest.approx(rec.position_world_m[0, 0])                    # clamped
    np.testing.assert_allclose(rec.position_world_m[1:, 0] - p[1:, 0], 0.002 / 3, rtol=0, atol=1e-12)
    gt = ground_truth(rec, [0], time_alignment="interpolated")
    assert gt["dx_world_m"][3] == pytest.approx(0.006 - 0.002 / 3)
    with pytest.raises(ValueError):
        ground_truth(rec, [0], time_alignment="nearest")












def test_recorded_orientation_gives_the_rotation_in_the_trackers_frame(tmp_path):
    """Optional qx..qw columns: the liver turning about world z by 2 deg per pair. The rotation since
    the reference, in the rectified left frame, is R R_w(t) R_w(ref)^T R^T (R = R_rect R_cam_from_world);
    without orientation columns nothing changes (and the ground-truth CSV keeps its scalar columns)."""
    from scipy.spatial.transform import Rotation
    _write_recording(tmp_path)
    p = tmp_path / "liver_positions.csv"
    lines = p.read_text().splitlines()
    out = [lines[0] + ",qx,qy,qz,qw"]
    for i, line in enumerate(lines[1:]):
        q = Rotation.from_euler("z", 2.0 * i, degrees=True).as_quat()
        out.append(line + "," + ",".join(repr(float(v)) for v in q))
    p.write_text("\n".join(out) + "\n")
    rec = AmbfRecording(tmp_path)
    R_cw, R1 = AMBF_TO_OPENCV @ _rotz(0.4).T, _rotz(0.01)
    gt = ground_truth(rec, [1], R_cam_from_world=R_cw, R_rect=R1)
    R = R1 @ R_cw
    np.testing.assert_allclose(gt["R_rel"][4], R @ _rotz(np.radians(6.0)) @ R.T, atol=1e-9)
    np.testing.assert_allclose(gt["rotation_deg"], np.abs(2.0 * (np.arange(6) - 1)), atol=1e-6)
    write_ground_truth_csv(tmp_path / "gt.csv", gt)
    assert "R_rel" not in (tmp_path / "gt.csv").read_text().splitlines()[0]
    (tmp_path / "plain").mkdir()
    assert AmbfRecording(_write_recording(tmp_path / "plain")).orientation_world_xyzw is None


def _add_rpy(tmp_path, rpy_of_i):
    p = tmp_path / "liver_positions.csv"
    lines = p.read_text().splitlines()
    out = [lines[0].replace(",left_file", ",roll,pitch,yaw,left_file")]
    for i, line in enumerate(lines[1:]):
        f = line.split(",")
        out.append(",".join(f[:7] + [repr(float(v)) for v in rpy_of_i(i)] + f[7:]))
    p.write_text("\n".join(out) + "\n")


def test_roll_pitch_yaw_are_kept_until_a_convention_is_named(tmp_path):
    """December recorder: roll/pitch/yaw columns (radians). Nothing is converted silently; with an explicit
    convention, extrinsic_xyz = Rz(yaw) Ry(pitch) Rx(roll) and intrinsic_xyz = Rx Ry Rz."""
    from scipy.spatial.transform import Rotation
    _write_recording(tmp_path)
    _add_rpy(tmp_path, lambda i: (1.5708 + 0.01 * i, -0.02, 0.5 + 0.03 * i))
    rec = AmbfRecording(tmp_path)
    assert rec.orientation_world_xyzw is None and rec.orientation_world_rpy.shape == (6, 3)
    assert rec.orientation_columns_unrecognised == []
    r, p, y = rec.orientation_world_rpy[3]
    Rx, Ry, Rz = (Rotation.from_euler(a, v).as_matrix() for a, v in (("x", r), ("y", p), ("z", y)))
    rec.set_orientation_convention("extrinsic_xyz")
    np.testing.assert_allclose(Rotation.from_quat(rec.orientation_world_xyzw[3]).as_matrix(), Rz @ Ry @ Rx, atol=1e-12)
    rec.set_orientation_convention("intrinsic_xyz")
    np.testing.assert_allclose(Rotation.from_quat(rec.orientation_world_xyzw[3]).as_matrix(), Rx @ Ry @ Rz, atol=1e-12)
    with pytest.raises(KeyError):
        rec.set_orientation_convention("zyx_guess")


def test_recorded_camera_pose_is_checked_and_gives_rotation_and_position(tmp_path):
    from liver_tracking.recordings.ambf import camera_pose_from_calibration, camera_position_from_config
    cal = _calibration_json()
    assert camera_pose_from_calibration(cal) is None                       # experiment_03-style file
    T_wf = np.eye(4)
    T_wf[:3, :3] = _rotz(0.3)
    T_wf[:3, 3] = [0.02, 0.4, 0.95]
    T_pl = np.eye(4)
    T_pl[:3, 3] = [0.0, -0.003, 0.0]
    cal.update(T_world_camera_frame=T_wf.tolist(), T_parent_left=T_pl.tolist(), T_world_left=(T_wf @ T_pl).tolist())
    T = camera_pose_from_calibration(cal)
    cfg = {"T_world_from_left_camera_ambf": T.tolist()}
    np.testing.assert_allclose(camera_rotation_from_config(cfg), AMBF_TO_OPENCV @ T[:3, :3].T, atol=1e-12)
    np.testing.assert_allclose(camera_position_from_config(cfg), T[:3, 3])
    assert camera_position_from_config({"R_cam_from_world": np.eye(3).tolist()}) is None
    cal["T_world_left"] = T_wf.tolist()                                    # inconsistent with the composition
    with pytest.raises(ValueError):
        camera_pose_from_calibration(cal)


def test_body_pose_in_camera_moves_reference_points_about_the_body_origin(tmp_path):
    """A point fixed on the liver: p(f) = o(f) + R(f) R(ref)^T (p - o(ref)), with the body turning about its origin."""
    from scipy.spatial.transform import Rotation
    from liver_tracking.recordings.ambf import body_pose_in_camera
    _write_recording(tmp_path)
    _add_rpy(tmp_path, lambda i: (0.0, 0.0, np.radians(5.0 * i)))
    rec = AmbfRecording(tmp_path)
    rec.set_orientation_convention("extrinsic_xyz")
    R_cw, cpos = AMBF_TO_OPENCV @ _rotz(0.2).T, np.array([0.03, 0.40, 0.90])
    Rb, o = body_pose_in_camera(rec, R_cw, cpos)
    v = np.array([0.01, -0.02, 0.005])                                      # a vertex in body coordinates
    for f in (0, 4):
        Rw = Rotation.from_euler("xyz", rec.orientation_world_rpy[f]).as_matrix()
        p_true = R_cw @ (Rw @ v + rec.position_world_m[f] - cpos)          # independent: world -> camera
        np.testing.assert_allclose(o[f] + Rb[f] @ v, p_true, atol=1e-12)
    p_ref = o[0] + Rb[0] @ v
    np.testing.assert_allclose(o[4] + Rb[4] @ Rb[0].T @ (p_ref - o[0]), o[4] + Rb[4] @ v, atol=1e-12)


