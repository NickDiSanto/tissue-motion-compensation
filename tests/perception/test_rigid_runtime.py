"""Rigid tracking runtime shared by recorded replay and the ROS 2 tracker:
causal reference capture, restarts, reset and reference ids, target propagation and its
conventions, missing images, timestamps, the pose schedule, the image queue, unique landmark
support and the conditional uncertainty. A synthetic textured plane seen by an exact stereo rig."""

import cv2
import numpy as np
import pytest

from liver_tracking.geometry.calibration import StereoCalibration, compute_rectification
from liver_tracking.tracking.conventional import DIRECT, KEYFRAME, TRACK
from liver_tracking.tracking.pose import conditional_target_sigma, unique_observations
from liver_tracking.tracking.runtime import ImageQueue, RigidRuntime, RuntimeConfig
from liver_tracking.geometry.calibration import calibration_status

F, W, H, B, Z = 600.0, 640, 480, 0.006, 0.15         # disparity f B / Z = 24 px
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
CFG = {"stereo": {"min_disparity": 0, "num_disparities": 48, "block_size": 9, "presmooth_sigma": 1.0},
       "liver_mask": {"hsv_hue": [115, 179], "min_saturation": 60, "min_value": 25, "open_kernel_px": 5, "close_kernel_px": 9},
       "targets": {"pixels": {}}}


def _calib():
    c = StereoCalibration(image_size=(W, H), K1=K, D1=np.zeros(5), K2=K, D2=np.zeros(5), R=np.eye(3),
                          T=np.array([[-B], [0], [0]]))
    return compute_rectification(c)


def _scene(seed=0):
    """BGR texture: a purple 'liver' ellipse (hue 150) on a grey textured background."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 1.5)
    tex = np.clip((tex - tex.mean()) / tex.std() * 50 + 150, 30, 255).astype(np.uint8)
    inside = np.zeros((H, W), np.uint8)
    cv2.ellipse(inside, (W // 2, H // 2), (230, 170), 0, 0, 360, 1, -1)
    hsv = np.dstack([np.full((H, W), 150, np.uint8), np.where(inside > 0, 160, 10).astype(np.uint8), tex])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _pose(rot_deg=(0, 0, 0), t_mm=(0, 0, 0)):
    """Rigid motion about the plane centre (0, 0, Z)."""
    c = np.array([0, 0, Z])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.radians(np.asarray(rot_deg, float)))[0]
    T[:3, 3] = c - T[:3, :3] @ c + np.asarray(t_mm, float) / 1000
    return T


def _views(img, T):
    """Left and right views of the plane z = Z moved by T (exact homographies)."""
    out = []
    for tx in (0.0, -B):
        A = np.eye(4)
        A[0, 3] = tx
        M = A @ T
        Hm = K @ (M[:3, :3] + np.outer(M[:3, 3], [0, 0, 1]) / Z) @ np.linalg.inv(K)
        out.append(cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128)))
    return out


def _runtime(**rc):
    base = dict(reference_frames=5, max_reference_interval_s=0.2, pose_rate_hz=10.0, lk_gap_reset_s=0.5,
                target_source="anatomical")
    return RigidRuntime(CFG, _calib(), RuntimeConfig(**{**base, **rc}))


def _feed(rt, img, T, stamp, right=True, **kw):
    L, R = _views(img, T)
    if right:
        rt.add_right(R, stamp)
    return rt.process_left(L, stamp, **kw)


@pytest.fixture(scope="module")
def scene():
    return _scene()


@pytest.fixture(scope="module")
def tracked(scene):
    """A runtime that captured its reference from 5 still pairs and then tracked a motion."""
    rt = _runtime()
    outs, truth, stamp = [], {}, 0.0
    for _ in range(5):
        stamp += 0.05
        outs += _feed(rt, scene, np.eye(4), stamp)
    for k in range(1, 13):
        stamp += 0.05
        T = _pose((0, 0.4 * k, 0.3 * k), (0.6 * k, -0.3 * k, 0.5 * k))
        truth[round(stamp, 6)] = T
        outs += _feed(rt, scene, T, stamp, right=False)
    return rt, outs, truth


def test_reference_is_captured_causally_from_still_pairs(tracked):
    rt, outs, _ = tracked
    ready = [o for o in outs if o.values.get("event") == "reference_ready"]
    assert len(ready) == 1 and ready[0].reference_id == 1 and rt.reference_id == 1
    first_pose = min(o.stamp for o in outs if o.kind == "pose")
    assert ready[0].stamp < first_pose                      # no pose before (or from) the reference images
    assert rt.reference_info["pairs"] == 5 and rt.calibration_status.startswith("unverified")


def test_poses_follow_the_motion_and_target_displacement_obeys_the_conventions(tracked):
    rt, outs, truth = tracked
    poses = [o for o in outs if o.kind == "pose" and o.valid]
    assert len(poses) >= 5
    for o in poses:
        T = truth[round(o.stamp, 6)]
        assert np.abs(o.T[:3, 3] - T[:3, 3]).max() < 0.002
        for t in o.targets.values():
            p_ref = t["reference"]
            # p_current = R p_ref + t ; displacement = p_current - p_ref (NOT the raw translation t)
            assert np.allclose(t["now"], o.T[:3, :3] @ p_ref + o.T[:3, 3])
            assert np.allclose(t["displacement"], t["now"] - p_ref)
            assert np.linalg.norm(t["now"] - (T[:3, :3] @ p_ref + T[:3, 3])) < 0.002
    off_centre = [t for o in poses for n, t in o.targets.items() if n != "centre"]
    assert any(np.linalg.norm(t["displacement"] - poses[-1].T[:3, 3]) > 1e-4 for t in off_centre)


def test_pose_rate_schedule_and_deferred_poses(tracked, scene):
    rt, outs, _ = tracked
    st = sorted(o.stamp for o in outs if o.kind == "pose")
    assert np.all(np.diff(st) >= 0.075 - 1e-9)              # 10 Hz on 20 Hz input: every other image
    n = rt.counters["poses_attempted"]
    _feed(rt, scene, _pose(t_mm=(7, -3.5, 6)), max(st) + 0.2, right=False, defer_pose=True)
    assert rt.counters["poses_attempted"] == n              # optical flow only


def test_out_of_order_and_duplicate_stamps_give_no_pose(scene):
    rt = _runtime()
    for k in range(5):
        _feed(rt, scene, np.eye(4), 0.05 * (k + 1))
    _feed(rt, scene, np.eye(4), 0.30, right=False)
    for s in (0.30, 0.10):
        out = _feed(rt, scene, np.eye(4), s, right=False)
        assert [o.values["event"] for o in out] == ["out_of_order"] and not any(o.kind == "pose" for o in out)
    assert rt.counters["left_rejected_order"] == 2


def test_motion_and_missing_right_images_restart_the_reference_collection(scene):
    rt = _runtime()
    _feed(rt, scene, np.eye(4), 0.05)
    _feed(rt, scene, np.eye(4), 0.10)
    out = _feed(rt, scene, _pose(t_mm=(3, 0, 0)), 0.15)                     # the liver moved
    assert any(o.values.get("event") == "reference_restarted" and "moving" in o.message for o in out)
    out = _feed(rt, scene, _pose(t_mm=(3, 0, 0)), 0.20, right=False)        # left without right: not counted
    assert out[-1].values["event"] == "reference_missing_right"
    out = _feed(rt, scene, _pose(t_mm=(3, 0, 0)), 0.60, right=False)        # too long without any image
    assert any(o.values.get("event") == "reference_restarted" for o in out)
    assert rt.state == "collecting_reference" and rt.reference_id is None


def test_lost_right_images_do_not_restart_the_collection_but_motion_on_left_images_does(scene):
    rt = _runtime(reference_frames=6)
    stamps = np.arange(1, 13) * 0.05
    for k, s in enumerate(stamps[:9]):
        _feed(rt, scene, np.eye(4), s, right=k % 3 != 1)                  # every third right image lost
    assert rt.counters["reference_restarts"] == 0 and rt.reference_id == 1   # 6 pairs from 9 images
    rt = _runtime(reference_frames=6)
    _feed(rt, scene, np.eye(4), 0.05)
    _feed(rt, scene, np.eye(4), 0.10)
    out = _feed(rt, scene, _pose(t_mm=(3, 0, 0)), 0.15, right=False)     # moved, seen only on the left
    assert any(o.values.get("event") == "reference_restarted" and "moving" in o.message for o in out)


def test_image_size_mismatch_is_rejected(scene):
    rt = _runtime()
    out = rt.process_left(np.zeros((H // 2, W // 2, 3), np.uint8), 0.05)
    assert out[0].values["event"] == "image_size_mismatch" and rt.counters["left_rejected_size"] == 1


def test_reset_and_new_capture_give_a_new_reference_id_and_never_reuse_the_old_one(scene):
    rt = _runtime()
    stamp = 0.0
    for _ in range(5):
        stamp += 0.05
        _feed(rt, scene, np.eye(4), stamp)
    assert rt.reference_id == 1
    e0 = rt.epoch
    rt.reset()
    assert rt.state == "waiting" and rt.reference_id is None and rt.epoch == e0 + 1
    stamp += 0.05
    assert _feed(rt, scene, np.eye(4), stamp, right=False) == []            # waiting: nothing published
    rt.capture_reference()
    outs = []
    for _ in range(5):
        stamp += 0.05
        outs += _feed(rt, scene, _pose(t_mm=(2, 0, 0)), stamp)
    assert rt.reference_id == 2 and rt.epoch == e0 + 2
    stamp += 0.05
    out = _feed(rt, scene, _pose(t_mm=(2, 0, 0)), stamp, right=False)
    assert all(o.reference_id == 2 for o in outs[-1:] + out)
    pose = [o for o in out if o.kind == "pose"][0]
    assert pose.valid and np.abs(pose.T[:3, 3]).max() < 0.001               # relative to the NEW reference


def test_a_gap_drops_the_optical_flow_tracks_but_not_the_reference(scene):
    rt = _runtime()
    stamp = 0.0
    for _ in range(5):
        stamp += 0.05
        _feed(rt, scene, np.eye(4), stamp)
    for k in range(3):
        stamp += 0.05
        _feed(rt, scene, _pose(t_mm=(0.5 * k, 0, 0)), stamp, right=False)
    assert len(rt.tracker.tracks_uv) > 0
    stamp += 1.0
    out = _feed(rt, scene, _pose(t_mm=(4, 0, 0)), stamp, right=False)
    assert out[0].values["event"] == "input_gap" and rt.counters["input_gaps"] == 1
    pose = [o for o in out if o.kind == "pose"][0]
    assert pose.valid and pose.reference_id == 1 and abs(pose.T[0, 3] - 0.004) < 0.002


def test_a_lost_image_is_invalid_not_a_held_pose(scene):
    rt = _runtime()
    stamp = 0.0
    for _ in range(5):
        stamp += 0.05
        _feed(rt, scene, np.eye(4), stamp)
    stamp += 0.1
    blank = np.full((H, W, 3), 128, np.uint8)
    out = rt.process_left(blank, stamp)
    pose = [o for o in out if o.kind == "pose"][0]
    assert not pose.valid and pose.T is None and pose.targets == {}


def test_image_queue_drops_the_oldest_and_keeps_a_build_backlog():
    q = ImageQueue(3, build_size=8)
    dropped = [q.push(i, collecting=False) for i in range(5)]
    assert dropped == [None, None, None, 0, 1] and list(q.items) == [2, 3, 4]
    q = ImageQueue(3, build_size=8)
    dropped = [q.push(i, collecting=True) for i in range(10)]
    assert dropped[-2:] == [0, 1] and len(q) == 8
    q.processed(was_collecting=True, collecting=False)       # reference built: work off the backlog
    assert q.draining and q.push(10, collecting=False) == 2
    while len(q) > 3:
        q.pop()
        q.processed(False, False)
    assert not q.draining and q.push(11, collecting=False) is not None


def test_unique_observations_keep_one_per_landmark_by_source_priority():
    src = np.array([KEYFRAME, TRACK, DIRECT, TRACK, KEYFRAME + 1])
    lid = np.array([7, 7, 7, 3, 5])
    u = unique_observations(src, lid)
    assert sorted(lid[u].tolist()) == [3, 5, 7] and src[u][lid[u] == 7][0] == DIRECT


def test_conditional_sigma_does_not_shrink_with_duplicated_observations_and_grows_with_depth_error():
    from liver_tracking.geometry.camera import Camera
    cam = Camera(np.c_[K, np.zeros(3)], 1.0, (W, H))
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-.05, .05, 60), rng.uniform(-.04, .04, 60), Z + rng.uniform(-.01, .01, 60)]
    T = _pose((0, 2, 0), (1, 0, 0))
    uv = cam.project(X, T)
    pts = np.array([[0, 0, Z], [0.03, 0.02, Z]])
    img, _, both = conditional_target_sigma(X, uv, cam.K, T, pts, 0.5, 0.0)
    img2, _, _ = conditional_target_sigma(np.r_[X, X], np.r_[uv, uv], cam.K, T, pts, 0.5, 0.0)
    assert img2 < img                                         # naive duplicates would look more certain ...
    lid = np.r_[np.arange(60), np.arange(60)]
    u = unique_observations(np.zeros(120, int), lid)
    img3, _, _ = conditional_target_sigma(np.r_[X, X][u], np.r_[uv, uv][u], cam.K, T, pts, 0.5, 0.0)
    assert np.isclose(img3, img)                              # ... so sigma is computed on unique landmarks
    _, ref, both1 = conditional_target_sigma(X, uv, cam.K, T, pts, 0.5, 0.001)
    assert ref > 0 and both1 > both


def test_calibration_status_reports_provisional_and_unverified():
    c = _calib()
    assert calibration_status(c).startswith("unverified")


def test_pairing_is_exact_by_default_and_bounded_approximate_when_configured():
    from liver_tracking.tracking.runtime import match_right
    rights = {1.000: "a", 1.050: "b"}
    assert match_right(rights, 1.000, 0.0) == 1.000 and match_right(rights, 1.004, 0.0) is None
    assert match_right(rights, 1.004, 0.010) == 1.000 and match_right(rights, 1.025, 0.010) is None
    assert match_right({}, 1.0, 0.1) is None


def test_approximate_reference_pairs_report_their_skew_and_use_each_right_image_once(scene):
    rt = _runtime(max_pair_skew_s=0.012)
    outs = []
    for k in range(5):
        s = 0.05 * (k + 1)
        L, R = _views(scene, np.eye(4))
        rt.add_right(R, s + 0.008)                       # right stamps 8 ms after the left ones
        outs += rt.process_left(L, s)
    skews = [o.values["pair_skew_ms"] for o in outs if o.values.get("event") == "collecting_reference"]
    assert np.allclose(skews, 8.0) and rt.reference_id == 1 and abs(rt.reference_info["max_pair_skew_ms"] - 8.0) < 1e-6
    rt = _runtime(max_pair_skew_s=0.012)
    L, R = _views(scene, np.eye(4))
    rt.add_right(R, 0.058)
    rt.process_left(L, 0.050)
    out = rt.process_left(L, 0.060)                      # the only right image is already paired
    assert out[-1].values["event"] == "reference_missing_right" and len(rt.ref_pairs) == 1
    rt = _runtime(max_pair_skew_s=0.012)
    rt.add_right(R, 0.080)
    assert rt.process_left(L, 0.050)[-1].values["event"] == "reference_missing_right"   # 30 ms: too far


def test_working_scale_default_is_the_automatic_rule_and_an_override_is_explicit():
    """0 = automatic (unchanged behaviour); an explicit scale is applied as given (opt-in, another camera)."""
    from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
    r = _runtime(reference_frames=5)
    auto = r.scale
    assert auto == (0.5 if max(r.calib.image_size) > 1000 else 1.0)
    r2 = RigidRuntime(r.cfg, r.calib, RuntimeConfig(reference_frames=5, working_scale=0.5), r.settings)
    assert r2.scale == 0.5 and r2.size == tuple(int(round(v * 0.5)) for v in r.calib.image_size)
    with pytest.raises(ValueError):
        RigidRuntime(r.cfg, r.calib, RuntimeConfig(working_scale=1.5), r.settings)


def test_colour_mask_hue_range_may_wrap_around_red():
    import cv2
    from liver_tracking.reference.segmentation import liver_mask_by_color
    img = np.zeros((60, 60, 3), np.uint8)
    hsv = np.zeros_like(img)
    hsv[..., 1:] = 200
    hsv[:, :30, 0] = 5                                            # red (hue 5)
    hsv[:, 30:, 0] = 60                                           # green
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    kw = dict(min_saturation=25, min_value=25, open_kernel_px=3, close_kernel_px=3)
    assert not liver_mask_by_color(img, (115, 179), **kw)[:, :30].any()             # the default window misses red
    m = liver_mask_by_color(img, (170, 10), **kw)                                    # wrap-around: 170-179 and 0-10
    assert m[:, :30].all() and not m[:, 32:].any()


@pytest.mark.parametrize(("name", "value"), [
    ("pose_rate_hz", 0),
    ("pose_every", -1),
    ("reference_frames", 0),
    ("right_buffer", 0),
    ("build_threads", -1),
    ("max_pair_skew_s", float("nan")),
    ("max_reference_interval_s", 0),
    ("max_reference_speed_px", -1),
    ("max_reference_drift_px", float("inf")),
    ("lk_gap_reset_s", -0.1),
])
def test_invalid_runtime_settings_fail_at_configuration(name, value):
    with pytest.raises(ValueError, match=name):
        RuntimeConfig(**{name: value})


def test_frame_cadence_and_build_queue_sentinels_are_supported():
    runtime = _runtime(pose_every=2, pose_rate_hz=0, build_threads=0, working_scale=0, max_pair_skew_s=0)
    runtime.last_pose_attempt = 1.0
    runtime.images_since_pose = 1
    assert not runtime._pose_due(1.1)
    runtime.images_since_pose = 2
    assert runtime._pose_due(1.2)
    assert ImageQueue(2, build_size=0).build_size == 2
    with pytest.raises(ValueError, match="queue_size"):
        ImageQueue(0)
    with pytest.raises(ValueError, match="build_queue_size"):
        ImageQueue(2, build_size=-1)
