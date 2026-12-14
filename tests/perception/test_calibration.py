"""Sanity tests for the calibration module using a synthetic stereo rig."""

import cv2
import numpy as np
import pytest

from liver_tracking.geometry.calibration import (
    Rectifier, StereoCalibration, board_object_points, calibrate_stereo, compute_rectification, measure_row_alignment,
)

SIZE = (1920, 1080)
PATTERN = (9, 6)
SQUARE = 0.02


def _synthetic_rig():
    """Roughly the real endoscope: f~1800px, 6 mm baseline, slight rotation."""
    K1 = np.array([[1800.0, 0, 940], [0, 1800.0, 530], [0, 0, 1]])
    K2 = np.array([[1770.0, 0, 1110], [0, 1770.0, 535], [0, 0, 1]])
    D1 = np.array([-0.30, 0.25, 0.001, -0.002, 0.0])
    D2 = np.array([-0.28, 0.20, -0.002, -0.004, 0.0])
    R = cv2.Rodrigues(np.radians([0.2, -0.15, 0.05]))[0]
    T = np.array([[-0.006], [0.0001], [0.0003]])
    return K1, D1, K2, D2, R, T


def _project(K, D, R, T, pts):
    rvec = cv2.Rodrigues(R)[0]
    return cv2.projectPoints(pts, rvec, T, K, D)[0].reshape(-1, 2).astype(np.float32)


@pytest.fixture(scope="module")
def synthetic_calibration():
    rng = np.random.default_rng(0)
    K1, D1, K2, D2, R, T = _synthetic_rig()
    obj = board_object_points(PATTERN, SQUARE)
    center = obj.mean(axis=0)
    objs, pl, pr = [], [], []
    while len(objs) < 30:
        # Random board pose ~0.25 m in front of the left camera, tilted <=40 deg.
        Rb = cv2.Rodrigues(np.radians(rng.uniform(-40, 40, 3)))[0]
        tb = np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.04, 0.04), rng.uniform(0.2, 0.3)])
        X = (obj - center) @ Rb.T + tb  # board points in left camera frame
        a = _project(K1, D1, np.eye(3), np.zeros((3, 1)), X)
        b = _project(K2, D2, R, T, X)
        inside = lambda p: np.all((p > 20) & (p < np.array(SIZE) - 20))  # noqa: E731
        if inside(a) and inside(b):
            objs.append(obj)
            pl.append(a + rng.normal(0, 0.1, a.shape).astype(np.float32))
            pr.append(b + rng.normal(0, 0.1, b.shape).astype(np.float32))
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    calib, diag = calibrate_stereo(objs, pl, pr, SIZE, dist_flags=flags)
    compute_rectification(calib, alpha=0.0)
    return calib, diag


def test_recovers_baseline_and_focal(synthetic_calibration):
    calib, diag = synthetic_calibration
    K1, _, K2, _, _, T = _synthetic_rig()
    assert diag["rms_stereo_px"] < 0.3
    assert calib.baseline_m == pytest.approx(np.linalg.norm(T), rel=0.02)
    assert calib.T[0, 0] < 0  # right camera is to the right
    assert calib.K1[0, 0] == pytest.approx(K1[0, 0], rel=0.01)
    assert calib.K2[0, 0] == pytest.approx(K2[0, 0], rel=0.01)


def test_rectified_points_share_rows(synthetic_calibration):
    """The core rectification property: a 3D point lands on the same row in
    both rectified images, with positive disparity."""
    calib, _ = synthetic_calibration
    K1, D1, K2, D2, R, T = _synthetic_rig()
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-0.05, 0.05, 200), rng.uniform(-0.03, 0.03, 200), rng.uniform(0.2, 0.3, 200)]
    a = _project(K1, D1, np.eye(3), np.zeros((3, 1)), X)
    b = _project(K2, D2, R, T, X)
    rl, rr = Rectifier(calib).rectify_points(a, b)
    assert np.max(np.abs(rl[:, 1] - rr[:, 1])) < 0.5
    assert np.all(rl[:, 0] - rr[:, 0] > 0)


def test_save_load_roundtrip(tmp_path, synthetic_calibration):
    calib, _ = synthetic_calibration
    calib.meta = {"swap_lr": True, "square_size_m": SQUARE}
    path = tmp_path / "calib.yaml"
    calib.save(path)
    loaded = StereoCalibration.load(path)
    for name in ("K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q"):
        np.testing.assert_allclose(np.asarray(getattr(loaded, name)).ravel(),
                                   np.asarray(getattr(calib, name)).ravel(), rtol=1e-12)
    assert loaded.image_size == SIZE
    assert loaded.meta["swap_lr"] is True


def test_row_alignment_detects_known_shift():
    """measure_row_alignment should report a pure vertical offset correctly."""
    rng = np.random.default_rng(2)
    tex = cv2.GaussianBlur((rng.random((540, 960)) * 255).astype(np.uint8), (7, 7), 0)
    tex = cv2.normalize(tex, None, 30, 230, cv2.NORM_MINMAX)
    shift_x, shift_y = -12.0, 1.5  # right image content moved left 12px, down 1.5px
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    right = cv2.warpAffine(tex, M, (960, 540), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    dy, dx, mask = measure_row_alignment(tex, right)
    assert mask.sum() > 10000
    assert np.median(dy[mask]) == pytest.approx(shift_y, abs=0.15)
    assert np.median(dx[mask]) == pytest.approx(shift_x, abs=0.15)


def test_provisional_calibration_is_flagged_and_refused_for_metric_use(tmp_path, synthetic_calibration):
    from dataclasses import replace

    from liver_tracking.geometry.calibration import ProvisionalCalibrationError

    calibration, _ = synthetic_calibration
    for flag in ("provisional", "provisional_nov6"):
        path = tmp_path / f"{flag}.yaml"
        replace(calibration, meta={flag: True}).save(path)
        provisional = StereoCalibration.load(path)
        assert provisional.is_provisional
        with pytest.raises(ProvisionalCalibrationError):
            provisional.require_metric("right-image projection")
    path = tmp_path / "standard.yaml"
    replace(calibration, meta={}).save(path)
    standard = StereoCalibration.load(path)
    assert not standard.is_provisional
    standard.require_metric("right-image projection")


def test_board_coverage_counts_image_cells_that_contain_corners():
    from liver_tracking.geometry.calibration import coverage
    size = (800, 600)
    one_corner = np.array([[[10.0, 10.0]]])
    assert coverage(one_corner, size) == pytest.approx(1 / 48)
    u, v = np.meshgrid(np.linspace(0, 799, 40), np.linspace(0, 599, 30))
    assert coverage(np.c_[u.ravel(), v.ravel()], size) == 1.0
    assert coverage(np.array([[np.nan, np.nan], [5.0, 5.0]]), size) == pytest.approx(1 / 48)


def test_still_board_poses_are_separate_runs():
    from liver_tracking.geometry.calibration import still_poses
    still = np.zeros(100, bool)
    still[5:30] = True
    still[31:33] = False                     # (already False) a 2-frame dip inside a run is bridged
    still[12:14] = False
    still[60:66] = True                      # too short
    still[70:95] = True
    assert still_poses(still, min_len=10, max_gap=2) == [(5, 30), (70, 95)]


def test_board_scale_recovers_scale_and_tilt():
    import cv2
    from liver_tracking.geometry.calibration import board_scale
    A = np.c_[np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.02, np.zeros(54)]
    R = cv2.Rodrigues(np.radians([40.0, 0, 0]).reshape(3, 1))[0]
    s, tilt = board_scale(A, 1.01 * A @ R.T + [0.0, 0.0, 0.3])
    assert abs(s - 1.01) < 1e-9 and abs(tilt - 40.0) < 1e-6
