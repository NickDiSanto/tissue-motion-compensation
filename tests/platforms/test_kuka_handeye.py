"""Eye-to-hand calibration (board on the flange, fixed camera): SYNTHETIC poses, transforms and noise only."""

import json
import math

import numpy as np
import pytest

from liver_tracking.platforms.kuka.handeye import (
    CalibrationRefused, angle_deg, charuco_inner_corners, exp_so3, fit, hom, inv, main, opencv_cross_check, solve,
)

X_TRUE = hom(exp_so3(np.array([2.2, -0.4, 0.9])), [0.65, -0.30, 0.55])      # T_B<-C (camera in base)
Y_TRUE = hom(exp_so3(np.array([0.3, 1.1, -0.5])), [0.02, -0.04, 0.09])      # T_F<-T (board NOT aligned)
GATES = dict(max_rms_mm=3.0, max_pose_mm=5.0, max_holdout_mm=5.0)


def _poses(n=12, seed=0, max_deg=35.0, axes=None, noise_mm=0.0, noise_deg=0.0):
    rng = np.random.default_rng(seed)
    base = hom(exp_so3(np.array([math.pi, 0, 0])), [0.5, 0.0, 0.4])
    A, M = [], []
    for k in range(n):
        ax = rng.normal(size=3) if axes is None else np.asarray(axes, float)
        ax /= np.linalg.norm(ax)
        a = base @ hom(exp_so3(ax * math.radians(rng.uniform(-max_deg, max_deg))), rng.uniform(-0.08, 0.08, 3))
        m = inv(X_TRUE) @ a @ Y_TRUE                                         # exact camera observation
        m = hom(exp_so3(rng.normal(size=3) * math.radians(noise_deg)) @ m[:3, :3],
                m[:3, 3] + rng.normal(size=3) * noise_mm / 1000)
        A.append(a)
        M.append(m)
    return [str(i) for i in range(n)], A, M


def _err(x, y):
    return (1000 * np.linalg.norm(x[:3, 3] - X_TRUE[:3, 3]), angle_deg(x[:3, :3].T @ X_TRUE[:3, :3]),
            1000 * np.linalg.norm(y[:3, 3] - Y_TRUE[:3, 3]), angle_deg(y[:3, :3].T @ Y_TRUE[:3, :3]))


def test_exact_data_recovers_both_unknown_transforms():
    _, A, M = _poses()
    x, y, cond = solve(A, M)
    assert max(_err(x, y)) < 1e-6 and cond["rotation_nullspace_ratio"] > 1e-2


def test_equation_direction_is_the_physical_chain():
    """Board point p: robot chain A Y p equals camera chain X M p for every pose (not just a fitted identity)."""
    _, A, M = _poses(n=3)
    p = np.array([0.03, 0.05, 0.0, 1.0])
    for a, m in zip(A, M):
        np.testing.assert_allclose(a @ Y_TRUE @ p, X_TRUE @ m @ p, atol=1e-12)


def test_realistic_noise_passes_with_bounded_error_and_holdout():
    ids, A, M = _poses(n=14, noise_mm=0.5, noise_deg=0.15, seed=3)
    r = fit(ids, A, M, holdout=["12", "13"], **GATES)
    ex = _err(np.array(r["camera_to_base_m"]), np.array(r["flange_from_board_m"]))
    assert ex[0] < 3 and ex[1] < 0.6 and ex[2] < 3
    assert r["holdout_translation_mm"] and max(r["holdout_translation_mm"].values()) < 5
    assert r["loo_camera_shift_mm_max"] < 3 and r["absolute_positions_valid"] is True


def test_insufficient_rotation_is_refused():
    ids, A, M = _poses(max_deg=5.0)
    with pytest.raises(CalibrationRefused, match="tilt the flange more"):
        fit(ids, A, M, **GATES)


def test_single_rotation_axis_is_refused():
    ids, A, M = _poses(axes=[0, 0, 1])
    with pytest.raises(CalibrationRefused, match="nearly parallel"):
        fit(ids, A, M, **GATES)


def test_too_few_poses_is_refused():
    ids, A, M = _poses(n=5)
    with pytest.raises(CalibrationRefused, match="fitted poses"):
        fit(ids, A, M, **GATES)


@pytest.mark.parametrize("which", ["board_inverted", "flange_inverted"])
def test_wrong_transform_convention_is_refused(which):
    ids, A, M = _poses(noise_mm=0.3, noise_deg=0.1)
    if which == "board_inverted":
        M = [inv(m) for m in M]          # T_T<-C instead of T_C<-T (tf2_echo arguments swapped)
    else:
        A = [inv(a) for a in A]          # base-in-flange instead of flange-in-base
    with pytest.raises(CalibrationRefused, match="residuals too large"):
        fit(ids, A, M, **GATES)


def test_outlier_pose_is_named_and_refused_then_passes_without_it():
    ids, A, M = _poses(n=13, noise_mm=0.3, noise_deg=0.1, seed=5)
    M[7] = hom(M[7][:3, :3], M[7][:3, 3] + [0.015, 0, 0])               # board pose 15 mm off (e.g. moved robot)
    with pytest.raises(CalibrationRefused, match="worst pose 7"):
        fit(ids, A, M, **GATES)
    keep = [k for k in range(13) if k != 7]
    r = fit([ids[k] for k in keep], [A[k] for k in keep], [M[k] for k in keep], **GATES)
    assert r["rms_probe_mm"] < 1.5


def test_holdout_gate_refuses():
    ids, A, M = _poses(n=12, noise_mm=0.3, noise_deg=0.1, seed=6)
    M[11] = hom(M[11][:3, :3], M[11][:3, 3] + [0, 0.01, 0])
    with pytest.raises(CalibrationRefused, match="held-out error"):
        fit(ids, A, M, holdout=["11"], **GATES)


def test_opencv_solver_mapping_matches_the_derived_equation():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "calibrateRobotWorldHandEye"):
        pytest.skip(f"OpenCV {cv2.__version__} lacks calibrateRobotWorldHandEye")
    _, A, M = _poses(seed=9)
    x, y = opencv_cross_check(A, M)
    assert max(_err(x, y)) < 1e-4


def test_charuco_corner_ids_match_opencv_board():
    cv2 = pytest.importorskip("cv2")
    a = cv2.aruco
    for legacy in (True, False):
        b = a.CharucoBoard((4, 12), 0.020, 0.016, a.getPredefinedDictionary(a.DICT_4X4_50))
        b.setLegacyPattern(legacy)
        np.testing.assert_allclose(np.asarray(b.getChessboardCorners()), charuco_inner_corners(4, 12, 0.020), atol=1e-7)


def test_cli_fit_and_corners(tmp_path):
    from scipy.spatial.transform import Rotation as R  # only to write quaternions in the test
    ids, A, M = _poses(n=12, noise_mm=0.3, noise_deg=0.1, seed=11)
    lines = ["id,flange_x,flange_y,flange_z,flange_qx,flange_qy,flange_qz,flange_qw,"
             "board_x,board_y,board_z,board_qx,board_qy,board_qz,board_qw"]
    for i, a, m in zip(ids, A, M):
        q = lambda t: ",".join(f"{v:.9f}" for v in [*t[:3, 3], *R.from_matrix(t[:3, :3]).as_quat()])
        lines.append(f"{i},{q(a)},{q(m)}")
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text("\n".join(lines) + "\n")
    out = tmp_path / "he.json"
    args = ["fit", str(csv_path), "--base-frame", "b", "--flange-frame", "f", "--camera-frame", "c",
            "--board", "synthetic", "--holdout", "10,11", "--max-rms-mm", "3", "--max-pose-mm", "5",
            "--max-holdout-mm", "5", "--out", str(out)]
    assert main(args) == 0
    r = json.loads(out.read_text())
    assert _err(np.array(r["camera_to_base_m"]), np.array(r["flange_from_board_m"]))[0] < 3
    assert main(["fit", str(csv_path), "--base-frame", "b", "--flange-frame", "f", "--camera-frame", "c", "--board",
                 "s", "--max-rms-mm", "0.01", "--max-pose-mm", "0.01", "--max-holdout-mm", "5",
                 "--out", str(tmp_path / "x.json")]) == 1                 # refused: nothing written
    assert not (tmp_path / "x.json").exists()
    c = tmp_path / "corners.csv"
    assert main(["corners", "--board-pose", "0,0,0.4,0,0,0,1", "--squares", "4x12", "--square-mm", "20",
                 "--out", str(c)]) == 0
    rows = c.read_text().splitlines()
    assert len(rows) == 34 and rows[1].startswith("0,0.020000,0.020000,0.400000")


def test_recorder_average_accepts_still_and_refuses_motion():
    from liver_tracking.platforms.kuka.handeye_record import average_still
    q = [0.0, 0.0, math.sin(0.3), math.cos(0.3)]
    still = [[0.5 + 1e-5 * k, 0.1, 0.4, *q] for k in range(10)]
    pose, mm, deg = average_still(still, 0.5, 0.2)
    np.testing.assert_allclose(pose[3:], q, atol=1e-9)
    assert mm < 0.1
    moving = [[0.5 + 0.001 * k, 0.1, 0.4, *q] for k in range(10)]
    with pytest.raises(ValueError, match="not still"):
        average_still(moving, 0.5, 0.2)


def test_live_diagnostic_accepts_a_hand_eye_report():
    from liver_tracking.platforms.kuka.live_diagnostic import registration_from_report
    t, tool, mode = registration_from_report({"mode": "hand-eye", "base_frame": "b", "flange_frame": "f",
                                              "camera_to_base_m": X_TRUE.tolist()}, "b", "f")
    np.testing.assert_allclose(t, X_TRUE) and np.testing.assert_allclose(tool, np.eye(4))


def test_cli_requires_two_held_out_poses():
    ids, A, M = _poses(n=12, noise_mm=0.3, noise_deg=0.1, seed=11)
    with pytest.raises(CalibrationRefused, match="held-out poses < 2"):
        fit(ids, A, M, holdout=["11"], min_holdout=2, **GATES)
