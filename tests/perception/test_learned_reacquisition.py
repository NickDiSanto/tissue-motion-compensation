"""Learned reacquisition with a fake matcher: no PyTorch needed."""

import sys

import numpy as np
import pytest

import tests.perception.test_rigid_tracker as tt
from liver_tracking.tracking.learned import LearnedConfig, LearnedReacquireTracker
from liver_tracking.tracking.lightglue import Matches
from liver_tracking.tracking.conventional import Settings


class FakeMatcher:
    """Reference grid points mapped into the current image by a known homography (or garbage);
    optionally raises, or reports a slow match."""

    def __init__(self, H=None, garbage=False, fail=False, seconds=0.0):
        self.H, self.garbage, self.fail, self.seconds, self.calls = H, garbage, fail, seconds, 0

    def view(self, g, m):
        v, u = np.nonzero(m[::12, ::12])
        return np.c_[u, v].astype(float) * 12

    @staticmethod
    def view_keypoints(view):
        return view

    def match(self, uv_ref, g, m):
        self.calls += 1
        if self.fail:
            raise RuntimeError("CUDA error: device lost")
        rng = np.random.default_rng(1)
        if self.garbage:
            cur = rng.uniform([0, 0], [g.shape[1], g.shape[0]], (len(uv_ref), 2))
        else:
            p = np.c_[uv_ref, np.ones(len(uv_ref))] @ self.H.T
            cur = p[:, :2] / p[:, 2:] + rng.normal(0, 0.3, (len(uv_ref), 2))
        ok = (cur[:, 0] > 0) & (cur[:, 0] < g.shape[1] - 1) & (cur[:, 1] > 0) & (cur[:, 1] < g.shape[0] - 1)
        return Matches(uv_ref[ok], cur[ok], self.seconds, np.nonzero(ok)[0])


def _setup(trigger="rejected", **matcher_kw):
    cam, img = tt._camera(), tt._texture()
    T = tt._pose(4, (0, 1, 0), (6, -3, 2))
    H = cam.K @ (T[:3, :3] + np.outer(T[:3, 3], [0, 0, 1]) / tt.Z0) @ np.linalg.inv(cam.K)
    m = FakeMatcher(H, **matcher_kw)
    tr = LearnedReacquireTracker(cam, Settings(), matcher=m, config=LearnedConfig(enabled=True, trigger=trigger, max_failures=2))
    tr.set_reference(img, np.ones((tt.H, tt.W), bool), tt._plane_surface(cam))
    # the scene moved by T, but with a texture ORB cannot match to the reference: only the matcher can
    other = tt._view(tt._texture(55), cam, T, np.random.default_rng(4))
    return tr, m, T, other


def test_module_imports_without_pytorch():
    """Conventional operation must never need PyTorch: importing the module loads none of it."""
    import subprocess
    code = "import sys, liver_tracking.tracking.learned, liver_tracking.tracking.runtime; " \
           "assert not {'torch', 'lightglue'} & set(sys.modules), sorted({'torch', 'lightglue'} & set(sys.modules))"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(tt.__file__).rsplit("/tests/", 1)[0] + "/src")


def test_rejected_frame_is_reacquired_immediately_through_the_reference_geometry():
    tr, m, T, other = _setup()
    e = tr.process(other, None, frame=1, stamp=0.1)
    assert e.T is not None and e.info["reacquired"] and e.info["conventional_reason"] != "ok"
    assert e.info["n_inliers"] == e.info["reacq_inliers"] == int(e.inliers.sum())          # the learned solve's diagnostics
    assert np.linalg.norm(e.T[:3, 3] - T[:3, 3]) < 0.001                     # metres, reference coordinates
    assert len(tr.tracks_uv) > 12 and (tr.tracks_gen == 0).all()            # optical flow re-seeded from reference landmarks
    nxt = tr.process(other, None, frame=2, stamp=0.2)                        # the next ordinary frame: tracks carry it
    assert nxt.T is not None and not nxt.info.get("reacq_attempt") and nxt.info["in_track"] >= 12


def test_bad_matches_never_produce_a_pose():
    tr, m, _, other = _setup(garbage=True)
    e = tr.process(other, None, frame=1, stamp=0.1)
    assert e.T is None and e.info["reacq_attempt"] and e.info["reacq_reason"] != "ok"


def test_previous_rule_waits_for_a_second_failure():
    tr, m, _, other = _setup(trigger="after_rejection")
    assert tr.process(other, None, frame=1, stamp=0.1).T is None and m.calls == 0
    assert tr.process(other, None, frame=2, stamp=0.2).T is not None and m.calls == 1


def test_matcher_failure_keeps_the_conventional_result_and_switches_off():
    tr, m, _, other = _setup(fail=True)
    for k in range(4):
        e = tr.process(other, None, frame=k, stamp=0.1 * (k + 1))
        assert e.T is None                                                   # never a pose from a failed matcher
    assert m.calls == 2 and tr.state.startswith("disabled") and e.info["learned_state"] == tr.state


def test_slow_match_is_discarded():
    tr, m, _, other = _setup(seconds=1.0)
    e = tr.process(other, None, frame=1, stamp=0.1)
    assert e.T is None and e.info["reacq_reason"] == "learned_too_slow" and tr.slow == 1


class SleepingMatcher(FakeMatcher):
    """A matcher that really blocks (a stalled GPU) for ``sleep`` seconds."""

    def __init__(self, H, sleep):
        super().__init__(H)
        self.sleep = sleep

    def match(self, uv_ref, g, m):
        import time
        time.sleep(self.sleep)
        return super().match(uv_ref, g, m)


def test_a_stalled_match_blocks_at_most_max_inference_s_once():
    import time
    tr, _, T, other = _setup()
    tr.learned = m = SleepingMatcher(tr.learned.H, sleep=1.5)
    tr.lc.max_inference_s = 0.2
    t0 = time.perf_counter()
    e = tr.process(other, None, frame=1, stamp=0.1)
    assert time.perf_counter() - t0 < 1.0                                    # waited ~0.2 s, not 1.5 s
    assert e.T is None and e.info["reacq_reason"] == "learned_too_slow" and tr.slow == 1
    t0 = time.perf_counter()
    e = tr.process(other, None, frame=2, stamp=0.2)                          # the stalled match is still running
    assert e.T is None and e.info["reacq_reason"] == "learned_busy" and tr.attempts == 1 and tr.busy == 1
    assert time.perf_counter() - t0 < 0.5                                    # no second wait behind it
    time.sleep(1.6)
    m.sleep = 0.0
    e = tr.process(other, None, frame=3, stamp=0.3)                          # finished: matching resumes
    assert e.T is not None and e.info["reacquired"] and m.calls == 2


def test_missing_weights_fail_before_pytorch_is_imported(tmp_path, monkeypatch):
    """No download at run time: without cached weights the matcher refuses to load (the node then tracks
    conventionally), and the check runs before PyTorch is imported."""
    import subprocess
    # with PyTorch + LightGlue installed: the missing weights are named; without them (the venv): the missing module
    code = ("import sys, importlib.util, liver_tracking.tracking.learned as L\nfrom liver_tracking.tracking.lightglue import load_matcher\n"
            "have = all(importlib.util.find_spec(m) for m in ('torch', 'lightglue'))\n"
            "try:\n    load_matcher(L.LearnedConfig(enabled=True))\nexcept (FileNotFoundError, ModuleNotFoundError) as e:\n"
            "    assert isinstance(e, FileNotFoundError if have else ModuleNotFoundError), e\n"
            "    assert ('aliked' in str(e) if have else 'learned' in str(e)) and 'torch' not in sys.modules\n"
            "else:\n    raise SystemExit('loaded')")
    env = {**__import__("os").environ, "TORCH_HOME": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=str(tt.__file__).rsplit("/tests/", 1)[0] + "/src")


def test_config_rejects_unknown_settings():
    with pytest.raises(ValueError):
        LearnedConfig.from_dict({"enabled": True, "treshold": 3})
    with pytest.raises(ValueError):
        LearnedConfig.from_dict({"trigger": "always"})
    assert LearnedConfig.from_dict(None).enabled is False


def test_runtime_builds_the_given_tracker_for_each_new_reference():
    import tests.perception.test_rigid_runtime as trt
    from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
    from liver_tracking.tracking.conventional import AnchoredFeatureTracker
    built = []

    def factory(camera, settings):
        built.append(AnchoredFeatureTracker(camera, settings))
        return built[-1]
    rt = RigidRuntime(trt.CFG, trt._calib(), RuntimeConfig(reference_frames=3, target_source="anatomical"), tracker_factory=factory)
    img, stamp = trt._scene(), 0.0
    for _ in range(2):                                           # two captures: a new tracker each time
        for _ in range(3):
            stamp += 0.05
            trt._feed(rt, img, np.eye(4), stamp)
        assert rt.tracker is built[-1]
        rt.capture_reference()
    assert len(built) == 2 and built[0] is not built[1]
    assert RigidRuntime(trt.CFG, trt._calib()).tracker_factory is AnchoredFeatureTracker     # the default is unchanged
