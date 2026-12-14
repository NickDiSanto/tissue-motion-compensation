"""ReferenceFlowTracker (``learned.mode: every_pose``)
with a fake matcher: learned reference matches at every pose update + optical flow, no ORB, no keyframes.
No PyTorch needed."""

import functools
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import yaml

import tests.perception.test_learned_reacquisition as tl
import tests.perception.test_rigid_runtime as trt
import tests.perception.test_rigid_tracker as tt
from liver_tracking.tracking.learned import (
    LearnedConfig, LearnedReacquireTracker, ReferenceFlowTracker, learned_tracker_factory, tracker_class,
)
from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
from liver_tracking.tracking.conventional import DIRECT, TRACK, Settings

SIMPLE = dict(direct=False, keyframes=0, acceptance_sigma="conditional")


def _setup(**matcher_kw):
    cam, img = tt._camera(), tt._texture()
    T = tt._pose(4, (0, 1, 0), (6, -3, 2))
    H = cam.K @ (T[:3, :3] + np.outer(T[:3, 3], [0, 0, 1]) / tt.Z0) @ np.linalg.inv(cam.K)
    m = tl.FakeMatcher(H, **matcher_kw)
    tr = ReferenceFlowTracker(cam, Settings(**SIMPLE), matcher=m, config=LearnedConfig(enabled=True, mode="every_pose", max_failures=2))
    tr.set_reference(img, np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
    other = tt._view(tt._texture(55), cam, T, np.random.default_rng(4))   # only the matcher can relate it to the reference
    return tr, m, T, other


def test_every_pose_update_uses_the_original_reference_and_the_flow_tracks():
    tr, m, T, other = _setup()
    for k in range(1, 4):
        e = tr.process(other, None, frame=k, stamp=0.1 * k)
        assert e.T is not None and np.linalg.norm(e.T[:3, 3] - T[:3, 3]) < 0.001
        assert m.calls == k                                                   # matched at EVERY pose update
        assert e.info["n_learned"] == e.info["n_direct"] > 0 and e.info["in_learned"] >= 12
        assert e.info["keyframes"] == 0 and not tr.keyframes                 # no derived keyframes
        assert set(np.unique(e.source)) <= {DIRECT, TRACK} and (e.generation == 0).all()   # original-reference landmarks only
    assert e.info["in_track"] >= 12 and (tr.tracks_gen == 0).all()          # learned inliers seeded the optical flow
    assert e.info["learned_state"] == "active" and tr.attempts == tr.successes == 3


def test_simplified_mode_refuses_orb_or_keyframes():
    cam = tt._camera()
    for bad in ({}, {"direct": False}, {"keyframes": 0}):
        with pytest.raises(ValueError, match="no ORB, no keyframes"):
            ReferenceFlowTracker(cam, Settings(**bad), matcher=tl.FakeMatcher(np.eye(3)), config=LearnedConfig(enabled=True))
    with pytest.raises(ValueError):
        LearnedConfig.from_dict({"mode": "always"})
    assert tracker_class(LearnedConfig.from_dict({"mode": "every_pose"})) is ReferenceFlowTracker
    assert tracker_class(LearnedConfig.from_dict({})) is LearnedReacquireTracker          # the established default


def test_bad_matches_never_produce_a_pose():
    tr, m, _, other = _setup(garbage=True)
    for k in range(1, 3):
        assert tr.process(other, None, frame=k, stamp=0.1 * k).T is None


def test_without_a_matcher_there_is_no_pose_and_the_reason_says_so():
    """No CPU-only equivalent: without the matcher the tracker reports tracking loss, never a pose."""
    cam = tt._camera()
    tr = ReferenceFlowTracker(cam, Settings(**SIMPLE), matcher=None, config=LearnedConfig(enabled=True, mode="every_pose"))
    tr.set_reference(tt._texture(), np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
    e = tr.process(tt._texture(), None, frame=1, stamp=0.1)
    assert e.T is None and e.reason == "learned_unavailable" and e.info["learned_state"] == "off"


def test_matcher_exceptions_leave_only_the_existing_tracks_then_tracking_is_lost():
    tr, m, T, other = _setup()
    assert tr.process(other, None, frame=1, stamp=0.1).T is not None
    m.fail = True
    for k in (2, 3):                                                          # existing reference tracks carry the pose
        e = tr.process(other, None, frame=k, stamp=0.1 * k)
        assert e.T is not None and e.info["learned_reason"] == "learned_error" and e.info["in_learned"] == 0
        assert np.linalg.norm(e.T[:3, 3] - T[:3, 3]) < 0.001
    assert tr.state.startswith("disabled") and m.calls == 3                  # max_failures 2: switched off, no more calls
    tr.drop_tracks()                                                          # e.g. an input gap: nothing left
    e = tr.process(other, None, frame=4, stamp=0.4)
    assert e.T is None and e.reason == "learned_unavailable" and e.info["learned_state"].startswith("disabled") and m.calls == 3


def test_a_stalled_match_is_abandoned_once_and_the_tracks_carry_the_frames():
    tr, m, T, other = _setup()
    assert tr.process(other, None, frame=1, stamp=0.1).T is not None
    tr.learned = sm = tl.SleepingMatcher(m.H, sleep=1.5)
    tr.lc.max_inference_s = 0.2
    t0 = time.perf_counter()
    e = tr.process(other, None, frame=2, stamp=0.2)
    assert time.perf_counter() - t0 < 1.0 and e.info["learned_reason"] == "learned_too_slow" and tr.slow == 1
    assert e.T is not None and e.info["in_track"] >= 12                       # never a stale learned result; tracks only
    t0 = time.perf_counter()
    e = tr.process(other, None, frame=3, stamp=0.3)
    assert e.info["learned_reason"] == "learned_busy" and tr.busy == 1 and time.perf_counter() - t0 < 0.5
    time.sleep(1.6)
    sm.sleep = 0.0
    e = tr.process(other, None, frame=4, stamp=0.4)
    assert e.T is not None and e.info["in_learned"] >= 12 and "learned_reason" not in e.info


def test_runtime_reset_recapture_and_input_gap_with_the_simplified_tracker():
    """New references build a fresh tracker (a matcher switched off for one reference is active again);
    after an input gap the tracks are dropped and the learned reference match alone re-anchors the pose."""
    m = tl.FakeMatcher(np.eye(3))
    factory = functools.partial(ReferenceFlowTracker, matcher=m, config=LearnedConfig(enabled=True, mode="every_pose", max_failures=1))
    rt = RigidRuntime(trt.CFG, trt._calib(), RuntimeConfig(reference_frames=3, target_source="anatomical", lk_gap_reset_s=0.5),
                      Settings(**SIMPLE), tracker_factory=factory)
    stamp, scene = 0.0, trt._scene()

    def feed(n, step=0.05):
        nonlocal stamp
        out = []
        for _ in range(n):
            stamp += step
            out += trt._feed(rt, scene, np.eye(4), stamp)
        return [o for o in out if o.kind == "pose"]
    poses = feed(8)
    first, ref1 = rt.tracker, rt.reference_id
    assert poses and all(p.valid for p in poses) and m.calls == len(poses)
    stamp += 1.0                                                              # input gap: tracks dropped
    poses = feed(1)
    assert poses[0].valid and poses[0].values["n_track"] == 0 and poses[0].values["in_learned"] >= 12
    m.fail = True
    poses = feed(4)
    assert first.state.startswith("disabled")
    m.fail = False
    rt.capture_reference()
    poses = feed(8)
    assert rt.tracker is not first and rt.tracker.state == "active" and rt.reference_id == ref1 + 1
    assert poses and poses[-1].valid
    rt.reset()
    assert rt.tracker is None and rt.state == "waiting" and feed(2) == []


def test_recapture_refuses_the_reference_while_a_timed_out_match_still_owns_the_backend():
    """The abandoned match can finish, but cannot overlap reference extraction or update a new reference."""
    release = threading.Event()

    class BlockingMatcher(tl.FakeMatcher):
        def view(self, gray, mask):
            self.views += 1
            return super().view(gray, mask)

        def match(self, view, gray, mask):
            self.worker = threading.current_thread()
            if not release.wait(timeout=5):
                raise AssertionError("test did not release the matcher")
            return super().match(view, gray, mask)

    matcher = BlockingMatcher(np.eye(3))
    matcher.worker, matcher.views = None, 0
    config = LearnedConfig(enabled=True, mode="every_pose", max_inference_s=0.1)
    runtime = RigidRuntime(trt.CFG, trt._calib(), RuntimeConfig(reference_frames=3, target_source="anatomical"),
                           Settings(**SIMPLE), tracker_factory=learned_tracker_factory(config, matcher))
    scene = trt._scene()
    stamp = 0.0

    def feed(count):
        nonlocal stamp
        events = []
        for _ in range(count):
            stamp += 0.05
            events.extend(trt._feed(runtime, scene, np.eye(4), stamp))
        return events

    try:
        feed(3)
        reference = runtime.reference_id
        assert reference is not None and matcher.views == 1
        pose, = [o for o in feed(1) if o.kind == "pose"]
        assert not pose.valid and pose.values["learned_reason"] == "learned_too_slow"
        assert matcher.worker is not None
        runtime.capture_reference()
        events = feed(3)
        assert any("still busy" in event.message for event in events)
        assert runtime.reference_id is None and matcher.views == 1
    finally:
        release.set()
        if matcher.worker is not None:
            matcher.worker.join(timeout=2)

    config.max_inference_s = 2.0
    events = feed(4)
    assert matcher.views == 2 and runtime.reference_id == reference + 1
    assert any(o.kind == "pose" and o.valid and o.reference_id == reference + 1 for o in events)


def test_default_profiles_preserve_canonical_runtime_and_correspondence_settings():
    config_dir = Path(__file__).resolve().parents[2] / "configs/tracking"
    cpu = yaml.safe_load((config_dir / "conventional.yaml").read_text())
    learned = yaml.safe_load((config_dir / "learned.yaml").read_text())
    assert cpu["runtime"] == learned["runtime"]
    assert learned["features"] == {**cpu["features"], "direct": False, "keyframes": 0}
    backend = LearnedConfig.from_dict(learned["learned"])
    assert backend.enabled and backend.mode == "every_pose"
    assert backend.matcher == "aliked+lightglue" and backend.device == "cuda"
    assert backend.max_inference_s == 0.5
    assert Settings(**learned["features"]).max_target_sigma_mm == 4.0


def test_low_texture_matcher_options_are_opt_in_and_validated():
    """learned.matcher_input / detection_threshold (AMBF low-texture options): defaults keep the physical behaviour."""
    import pytest as _pt
    from liver_tracking.tracking.learned import LearnedConfig
    c = LearnedConfig.from_dict({"enabled": True, "mode": "every_pose"})
    assert c.matcher_input == "raw" and c.detection_threshold == 0.2
    assert LearnedConfig.from_dict({"matcher_input": "prepared", "detection_threshold": 0.05}).matcher_input == "prepared"
    for bad in ({"matcher_input": "clahe"}, {"detection_threshold": 0.0}, {"detection_threshold": 1.5}):
        with _pt.raises(ValueError):
            LearnedConfig.from_dict(bad)


# ------------------------------------------------------------------ reference acceptance on learned support

class PointsMatcher(tl.FakeMatcher):
    """FakeMatcher whose reference view holds only the given keypoints (inside the mask)."""

    def __init__(self, uv, H=None):
        super().__init__(np.eye(3) if H is None else H)
        self.uv = np.asarray(uv, float).reshape(-1, 2)

    def view(self, g, m):
        u, v = np.round(self.uv).astype(int).T
        return self.uv[m[np.clip(v, 0, m.shape[0] - 1), np.clip(u, 0, m.shape[1] - 1)] > 0]


def _simple(matcher):
    return ReferenceFlowTracker(tt._camera(), Settings(**SIMPLE), matcher=matcher, config=LearnedConfig(enabled=True, mode="every_pose"))


def test_reference_without_orb_features_is_accepted_on_learned_support_and_tracks():
    """A reference ORB finds nothing in (a flat image) used to be refused by the inherited ORB check although
    the simplified tracker never matches ORB. It is now accepted on its learned landmarks, and tracks."""
    from liver_tracking.tracking.conventional import AnchoredFeatureTracker
    cam, flat, full = tt._camera(), np.full((tt.H, tt.W), 128, np.uint8), np.ones((tt.H, tt.W), bool)
    with pytest.raises(ValueError, match="reference has 0 features with depth"):
        AnchoredFeatureTracker(cam, Settings()).set_reference(flat, full, tt._plane_surface(cam))     # conventional: unchanged
    T = tt._pose(4, (0, 1, 0), (6, -3, 2))
    H = cam.K @ (T[:3, :3] + np.outer(T[:3, 3], [0, 0, 1]) / tt.Z0) @ np.linalg.inv(cam.K)
    tr = _simple(tl.FakeMatcher(H))
    info = tr.set_reference(flat, full, tt._plane_surface(cam))
    assert info["with_depth"] > 12 and len(tr.reference.uv) == 0                     # no ORB reference at all
    e = tr.process(flat, None, frame=1, stamp=0.1)
    assert e.T is not None and np.linalg.norm(e.T[:3, 3] - T[:3, 3]) < 0.001


@pytest.mark.parametrize("uv, reason", [
    (np.c_[np.linspace(40, 440, 8), np.tile([40, 320], 4)], "few_inliers"),          # well spread, but 8 < min_inliers
    (np.stack(np.meshgrid(np.arange(200, 240, 4), np.arange(160, 200, 4)), -1).reshape(-1, 2), "clustered_inliers"),
    (np.c_[np.linspace(30, 450, 60), np.full(60, 180.0)], "clustered_inliers"),      # collinear: degenerate
    (np.empty((0, 2)), "no_solution"),
])
def test_insufficient_or_degenerate_learned_support_is_refused_by_the_trackers_own_acceptance(uv, reason):
    cam = tt._camera()
    with pytest.raises(ValueError, match=rf"learned features with depth.*\({reason}\)"):
        _simple(PointsMatcher(uv)).set_reference(tt._texture(), np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))


def test_learned_landmarks_without_reference_depth_or_outside_the_support_do_not_count():
    cam = tt._camera()
    grid = np.stack(np.meshgrid(np.arange(20, 460, 12), np.arange(20, 340, 12)), -1).reshape(-1, 2)
    surf = tt._plane_surface(cam)
    surf.X[:, 60:] = np.nan                                       # depth only in a 60 px wide strip
    with pytest.raises(ValueError, match="clustered_inliers"):
        _simple(PointsMatcher(grid)).set_reference(tt._texture(), np.ones((tt.H, tt.W), bool), surf)
    mask = np.zeros((tt.H, tt.W), bool)
    mask[150:210, 200:260] = True                                 # a small liver: few landmarks inside its support
    with pytest.raises(ValueError, match="learned features with depth"):
        _simple(PointsMatcher(grid)).set_reference(tt._texture(), mask, tt._plane_surface(cam))
    info = _simple(PointsMatcher(grid)).set_reference(tt._texture(), np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
    assert info["with_depth"] == int(((grid >= 4) & (grid < [tt.W - 4, tt.H - 4])).all(1).sum())   # 9x9 erosion


def test_research_variant_with_orb_matches_keeps_the_orb_reference():
    """``direct`` True (research only, ``simplified_only`` False): the ORB reference is detected and required."""
    class WithOrb(ReferenceFlowTracker):
        simplified_only = False
    cam = tt._camera()
    tr = WithOrb(cam, Settings(direct=True, keyframes=0), matcher=tl.FakeMatcher(np.eye(3)), config=LearnedConfig(enabled=True))
    info = tr.set_reference(tt._texture(), np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
    assert len(tr.reference.uv) == info["with_depth"] > 100
    with pytest.raises(ValueError, match="reference has 0 features with depth"):
        tr.set_reference(np.full((tt.H, tt.W), 128, np.uint8), np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
