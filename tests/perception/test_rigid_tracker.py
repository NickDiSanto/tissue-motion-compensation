"""Anchored rigid tracker (liver_tracking.tracking.conventional): geometry on known data, recovery after a lost
image, honest failures, and the independent checks that judge it."""

import cv2
import numpy as np
import pytest

from liver_tracking.tracking.conventional import DIRECT, AnchoredFeatureTracker, Settings
from liver_tracking.geometry.camera import Camera
from liver_tracking.reference.surface import ReferenceSurface, fit_disparity_surface, sparse_disparity
from liver_tracking.tracking.pose import balanced_subset, rotation_deg, solve_pose

W, H, F, Z0 = 480, 360, 450.0, 0.25
P1 = np.array([[F, 0, W / 2, 0], [0, F, H / 2, 0], [0, 0, 1, 0]], float)


def _camera():
    cam = Camera(P1, 1.0, (W, H))
    np.testing.assert_allclose(cam.K, P1[:3, :3])
    return cam


def _pose(rot_deg=0.0, axis=(0, 0, 1), t_mm=(0, 0, 0)):
    """Rotation about the surface centre (0, 0, Z0), then translation."""
    c = np.array([0, 0, Z0])
    R = cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(rot_deg))[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c - R @ c + np.asarray(t_mm) / 1000
    return T


def _plane_surface(cam):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    X = np.stack([(u - cam.K[0, 2]) * Z0 / F, (v - cam.K[1, 2]) * Z0 / F, np.full(u.shape, Z0)], -1)
    return ReferenceSurface(X, cam)


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 1.6)
    return np.clip((img - img.mean()) / img.std() * 45 + 128, 0, 255).astype(np.uint8)


def _view(img, cam, T, rng):
    """The textured plane seen at pose T (exact homography for a plane z = Z0), plus noise."""
    n_t = np.outer(T[:3, 3], [0, 0, 1]) / Z0
    Hm = cam.K @ (T[:3, :3] + n_t) @ np.linalg.inv(cam.K)
    out = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=128)
    return np.clip(out + rng.normal(0, 3, out.shape), 0, 255).astype(np.uint8)


def test_balancing_stops_a_dense_wrong_cluster_from_deciding_the_pose():
    cam, rng = _camera(), np.random.default_rng(0)
    T, T_wrong = _pose(6, (0, 1, 0), (5, -3, 4)), _pose(0, t_mm=(10, -3, 4))    # 5 mm = 9 px sideways
    X = np.c_[rng.uniform(-.11, .11, 150), rng.uniform(-.08, .08, 150), Z0 + rng.uniform(-.015, .015, 150)]
    Xc = np.c_[rng.uniform(-.008, .008, 400), rng.uniform(-.008, .008, 400), Z0 + rng.uniform(-.003, .003, 400)]
    pts = np.r_[X, Xc]
    uv = np.r_[cam.project(X, T), cam.project(Xc, T_wrong)] + rng.normal(0, 0.2, (len(pts), 2))
    kw = dict(threshold_px=2.0, iterations=2000)
    plain, _ = solve_pose(pts, uv, cam.K, **kw)
    bal, inl = solve_pose(pts, uv, cam.K, **kw, balance=(32, 10))
    err = lambda A: np.linalg.norm(cam.project(X, A) - cam.project(X, T), axis=1).mean()  # noqa: E731
    assert err(plain) > 3.0                     # the cluster outvotes the rest of the object
    assert err(bal) < 0.5 and inl[:150].mean() > 0.95 and abs(rotation_deg(bal) - 6) < 0.3


def test_balanced_subset_limits_each_cell_and_is_deterministic():
    rng = np.random.default_rng(1)
    uv = np.r_[rng.uniform(0, 30, (500, 2)), rng.uniform(100, 400, (60, 2))]
    a = balanced_subset(uv, 32, 10)
    cells, n = np.unique(np.floor(uv[a] / 32), axis=0, return_counts=True)
    assert n.max() <= 10 and len(a) == len(set(a.tolist())) and np.array_equal(a, balanced_subset(uv, 32, 10))


def test_surface_lookup_is_the_inverse_of_projection_at_a_moved_pose():
    cam = _camera()
    s = _plane_surface(cam)
    T = _pose(8, (1, 0, 0), (6, -4, 10))
    X = np.c_[np.linspace(-.08, .08, 40), np.linspace(.05, -.05, 40), np.full(40, Z0)]
    uv = cam.project(X, T)
    got = s.lookup(uv, T)
    assert np.nanmax(np.linalg.norm(got - X, axis=1)) < 0.0004             # < 0.4 mm
    assert np.isnan(s.lookup(np.array([[-50.0, 10.0]]), T)).all()          # outside the image: no point


def test_sparse_disparity_is_subpixel_and_rejects_untextured_points():
    img = _texture(3).astype(np.float32)
    d_true = 20.4
    M = np.float32([[1, 0, -d_true], [0, 1, 0]])
    right = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    left = img.copy()
    left[:, 300:] = right[:, 300:] = 100
    uv = np.r_[np.c_[np.linspace(90, 250, 20), np.linspace(60, 300, 20)], [[380.0, 180.0]]]
    d = sparse_disparity(left.astype(np.uint8), right.astype(np.uint8), uv, (5, 60))
    assert np.isfinite(d[:20]).mean() > 0.9 and np.nanmax(np.abs(d[:20] - d_true)) < 0.1
    assert np.isnan(d[20])


def test_surface_fit_recovers_a_slope_drops_outliers_and_does_not_extrapolate():
    rng = np.random.default_rng(4)
    uv = rng.uniform([20, 20], [200, 200], (1500, 2))
    d = 40 + 0.02 * uv[:, 0] - 0.01 * uv[:, 1]
    bad = rng.random(len(d)) < 0.03
    d[bad] += 8
    mask = np.zeros((300, 400), bool)
    mask[20:200, 20:] = True
    s = fit_disparity_surface(uv, d, mask)
    v, u = np.mgrid[60:160, 60:160]
    assert np.abs(s[60:160, 60:160] - (40 + 0.02 * u - 0.01 * v)).mean() < 0.1
    assert np.isnan(s[~mask]).all() and np.isnan(s[100, 399])


@pytest.mark.parametrize("settings", [Settings(), Settings(lk=False), Settings(keyframes=0)])
def test_tracker_follows_known_rigid_motion_without_accumulating_error(settings):
    cam, rng, img = _camera(), np.random.default_rng(5), _texture()
    tr = AnchoredFeatureTracker(cam, settings)
    surf = _plane_surface(cam)
    tr.set_reference(img, np.ones((H, W), bool), surf)
    pts, errors = surf.points[::4000], []
    steps = [*np.linspace(0, 1, 8), *np.linspace(1, 0, 8)]                 # out and back
    for s in steps:
        T = _pose(10 * s, (0, 1, 1), (12 * s, -6 * s, 8 * s))
        e = tr.process(_view(img, cam, T, rng), None)
        assert e.T is not None, e.reason
        errors.append(np.linalg.norm((pts @ e.T[:3, :3].T + e.T[:3, 3]) - (pts @ T[:3, :3].T + T[:3, 3]), axis=1).mean() * 1000)
    assert max(errors) < 1.0 and errors[-1] < 0.3                          # mm; back at the reference


def test_lost_image_is_a_failure_not_a_held_pose_and_tracking_recovers():
    cam, rng, img = _camera(), np.random.default_rng(6), _texture()
    tr = AnchoredFeatureTracker(cam, Settings())
    tr.set_reference(img, np.ones((H, W), bool), _plane_surface(cam))
    T = _pose(3, (0, 0, 1), (5, 0, 0))
    assert tr.process(_view(img, cam, T, rng), None).T is not None
    blank = tr.process(np.full((H, W), 128, np.uint8), None)
    assert blank.T is None and blank.reason != "ok"
    other = tr.process(_texture(99), None)                                  # a different scene
    assert other.T is None
    back = tr.process(_view(img, cam, T, rng), None)
    assert back.T is not None and np.linalg.norm(back.T[:3, 3] - T[:3, 3]) < 0.001
    assert (back.source[back.inliers] == DIRECT).sum() >= 12                # recovered from the original reference


def test_small_cluster_of_matches_is_rejected():
    cam, rng, img = _camera(), np.random.default_rng(7), _texture()
    tr = AnchoredFeatureTracker(cam, Settings(lk=False, keyframes=0))
    tr.set_reference(img, np.ones((H, W), bool), _plane_surface(cam))
    e = tr.process(_view(img, cam, _pose(), rng), None)
    assert e.T is not None
    patch = np.full((H, W), 128, np.uint8)
    patch[150:200, 200:250] = img[150:200, 200:250]                         # only a 50 px patch is visible
    e = tr.process(patch, None)
    assert e.T is None


# ------------------------------------------------------------------ tracking policies







def test_keyframe_interval_limits_keyframe_cadence_in_image_time_and_is_off_by_default():
    """``kf_min_interval_s`` (opt-in): at most one new keyframe per interval of image time, so
    keyframe churn does not double when the pose rate doubles. 0 (default) = no limit."""
    cam, img = _camera(), _texture()
    surf = _plane_surface(cam)
    added = {}
    for interval in (0.0, 0.075):
        rng = np.random.default_rng(7)
        tr = AnchoredFeatureTracker(cam, Settings(kf_new_below=10 ** 6, kf_min_interval_s=interval))   # every pose qualifies
        tr.set_reference(img, np.ones((H, W), bool), surf)
        n = 0
        for k, s in enumerate(np.linspace(0, 1, 10)):
            e = tr.process(_view(img, cam, _pose(4 * s, (0, 1, 0), (6 * s, 0, 0)), rng), None, frame=k + 1, stamp=0.05 * (k + 1))
            assert e.T is not None, e.reason
            n += "added_keyframe" in e.info
        added[interval] = n
    assert added[0.0] == 10 and added[0.075] == 5                          # 20 Hz poses -> keyframes at 10 Hz



def test_sigma_redundancy_rejects_few_twice_observed_landmarks_and_leaves_well_supported_poses():
    """The AMBF Dec4 failure: 8 unique landmarks each seen twice (track + learned) pass min_inliers 12 as 16
    observations; the opt-in redundancy correction applies the acceptance limit to sigma / sqrt(1 - 3/n)."""
    cam, rng, img = _camera(), np.random.default_rng(3), _texture()
    T = _pose(2, (0, 1, 0), (2, 1, 0))

    def decide(n_unique, redundancy, limit_factor):
        st = Settings(lk=False, keyframes=0, acceptance_sigma="conditional", sigma_redundancy=redundancy, max_target_sigma_mm=1e9)
        tr = AnchoredFeatureTracker(cam, st)
        tr.set_reference(img, np.ones((H, W), bool), _plane_surface(cam))
        X = np.c_[rng.uniform(-.10, .10, n_unique), rng.uniform(-.07, .07, n_unique), np.full(n_unique, Z0)]
        X, lid = np.r_[X, X], np.r_[np.arange(n_unique), np.arange(n_unique)]           # every landmark twice
        uv = cam.project(X, T) + rng.normal(0, 0.7, (len(X), 2))
        src, inl = np.r_[np.zeros(n_unique, int), np.ones(n_unique, int)], np.ones(len(X), bool)
        info = {}
        assert tr._accept(T, inl, X, uv, info, src, lid) == "ok"                        # no limit: accepted
        sigma = info["sigma_conditional_mm"]
        tr.s = Settings(**{**st.__dict__, "max_target_sigma_mm": sigma * limit_factor})
        return tr._accept(T, inl, X, uv, {}, src, lid), info

    for redundancy, expect in ((False, "ok"), (True, "ill_conditioned")):           # x1.26 at n = 8 > the 1.1 margin
        assert decide(8, redundancy, 1.1)[0] == expect
    assert decide(200, True, 1.05)[0] == "ok"                                          # x1.008 at n = 200
    assert Settings().sigma_redundancy is False                                        # opt-in


def test_unique_observations_empty_and_duplicate_support():
    from liver_tracking.tracking.pose import unique_observations

    none = np.empty(0, dtype=np.int64)
    keep = unique_observations(none, none)
    assert keep.shape == (0,) and keep.dtype == np.intp
    np.testing.assert_array_equal(
        unique_observations(np.array([1, 2, 0, 2, 1, 1]), np.array([4, 8, 4, 3, 8, 8])),
        [2, 3, 4],
    )
    tracker = AnchoredFeatureTracker(_camera(), Settings(support_mode="unique"))
    tracker.set_reference(_texture(), np.ones((H, W), bool), _plane_surface(tracker.camera))
    pose, inliers = tracker._solve(np.empty((0, 3)), np.empty((0, 2)), none, none)
    assert pose is None and inliers.shape == (0,) and inliers.dtype == np.bool_


@pytest.mark.parametrize(("name", "value"), [
    ("threshold_px", 0),
    ("reference_depth_sigma_mm", -1),
    ("max_target_sigma_mm", float("nan")),
    ("min_spread", -0.1),
])
def test_invalid_pose_thresholds_fail_at_configuration(name, value):
    with pytest.raises(ValueError, match=name):
        Settings(**{name: value})
