

"""Learned reference matching (ALIKED + LightGlue) for the anchored rigid tracker.

Two trackers live here. ``ReferenceFlowTracker`` (``learned.mode: every_pose``) is the PRIMARY method: learned
matches to the original reference image at every pose update plus optical flow, no ORB, no keyframes (see its
class docstring). ``LearnedReacquireTracker`` (``mode: reacquire``)
is the established baseline described below: the conventional tracker, with a learned match only after a rejection.

The conventional tracker never needs this module's dependencies: PyTorch and LightGlue are
imported only when a matcher is constructed (``load_matcher``), which happens only when a rigid
profile enables learned matching. An explicitly selected learned profile requires its matcher and device.

Reacquisition (the baseline). Ordinary frames are the conventional tracker's, unchanged. When the conventional pose
of the CURRENT image is rejected (``trigger: rejected``), the current image is matched against the
ORIGINAL reference image with ALIKED + LightGlue (reference features computed once per reference).
Matched reference pixels get the 3D point of the reference surface (none outside its support:
such matches are dropped, never given an invented depth), and the pose is solved and accepted by
the tracker's own ``_solve`` / ``_accept`` (balanced robust PnP; inliers, spread, conditional
target sigma, plausibility) without a motion prior. The matcher's confidence is never used. An
accepted pose replaces the rejection and its inliers re-seed the optical-flow tracks (reference
landmarks, generation 0), so ordinary tracking continues from correct support. A rejected attempt
leaves the frame invalid: nothing is invented.

The reference (image, surface, identity, targets) never changes; nothing resets or re-captures it.
The match belongs to the image being processed: ``process`` waits for it (at most
``max_inference_s``) before returning, so a result can never be applied to another image or
overwrite a newer one, and a new reference builds a new tracker (old state cannot leak).

Failures and time. The match runs in a daemon thread and ``process`` waits for it at most
``max_inference_s``: a slower match is abandoned (its result, whenever it arrives, is never read)
and the frame keeps the conventional result. While an abandoned match is still running, no new
one is started ("learned_busy"), so a stalled GPU costs one wait of ``max_inference_s``, not one per
frame. A new reference waits for a fresh capture attempt if the shared matcher is still busy.
A matcher exception is counted; after ``max_failures`` consecutive exceptions learned
reacquisition switches itself off for this tracker (``learned_state`` says so). The reference
features (once per reference, during the reference build) are computed without a time limit.

Simplified mode (``learned.mode: every_pose``, ``ReferenceFlowTracker``; the PRIMARY method). The same
matcher, cached reference features, bounded wait and failure accounting, but the learned reference
match runs at EVERY pose update and is solved jointly with the optical-flow tracks; no ORB, no
keyframes. Its landmarks are the learned reference keypoints, and a reference is accepted only if they
can support a pose (``ReferenceFlowTracker.set_reference``). It has no conventional pose source to fall
back to (see the class docstring).

Offline commands require checkpoints to be present in ``$TORCH_HOME/hub/checkpoints`` before tracking.
"""

from __future__ import annotations

import functools
import threading
import time
from dataclasses import dataclass, fields

import cv2
import numpy as np

from liver_tracking.tracking.lightglue import inside_feature_mask, load_matcher

from liver_tracking.tracking.conventional import DIRECT, TRACK, AnchoredFeatureTracker, Estimate, _View

LEARNED_ID = 7 * 10 ** 9            # landmark ids of learned reference features (distinct from ORB / keyframe ids)
TRIGGERS = ("rejected", "rejected_or_weak", "after_rejection")
# "reacquire": the established selective reacquisition (LearnedReacquireTracker). "every_pose": the
# simplified tracker (ReferenceFlowTracker, the primary method): learned reference matches at every pose update,
# solved together with the optical-flow tracks; no ORB, no keyframes
MODES = ("reacquire", "every_pose")


@dataclass
class LearnedConfig:
    """The ``learned`` section of a rigid config (all optional)."""
    enabled: bool = False
    mode: str = "reacquire"         # MODES; "every_pose" ignores trigger / weak_below / max_seed_tracks
    matcher: str = "aliked+lightglue"
    max_keypoints: int = 2048
    device: str = "cuda"
    # "rejected": the current image's conventional pose was rejected (the default).
    # "rejected_or_weak": also when an accepted pose rests on fewer than ``weak_below`` direct +
    #   keyframe inliers (optical-flow tracks carry the rest). "after_rejection": an alternative
    #   rule (the previous attempt failed or was weak AND the current one fails or is weak).
    trigger: str = "rejected"
    weak_below: int = 0
    max_seed_tracks: int = 400
    max_inference_s: float = 0.5    # a slower match is discarded (counted), never used
    max_failures: int = 3           # consecutive matcher exceptions before switching off
    # Low-texture options (opt-in; defaults = the physical behaviour, unchanged):
    # detection_threshold: ALIKED's keypoint score threshold (0.2 = its own default). On the texture-poor rendered
    #   AMBF liver the default keeps ~60 clustered keypoints; lower values keep more, weaker ones.
    # matcher_input: "raw" (the grey image) or "prepared" (the tracker's own preprocessed image, i.e. CLAHE when
    #   features.clahe is on, for the reference view and every current image alike).
    detection_threshold: float = 0.2
    matcher_input: str = "raw"

    @classmethod
    def from_dict(cls, d: dict | None) -> "LearnedConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown learned settings {sorted(bad)}")
        c = cls(**d)
        if c.trigger not in TRIGGERS:
            raise ValueError(f"learned.trigger must be one of {TRIGGERS}")
        if c.mode not in MODES:
            raise ValueError(f"learned.mode must be one of {MODES}")
        if c.matcher_input not in ("raw", "prepared"):
            raise ValueError("learned.matcher_input must be 'raw' or 'prepared'")
        if not 0 < c.detection_threshold < 1:
            raise ValueError("learned.detection_threshold must be in (0, 1)")
        return c

class _MatcherBusy(RuntimeError):
    """Another reference or pose update still owns the shared matcher."""


class LearnedReacquireTracker(AnchoredFeatureTracker):
    """``AnchoredFeatureTracker`` plus selective learned reacquisition (see the module docstring).
    ``matcher``: an object with ``view(gray, mask)`` and ``match(view, gray, mask)`` (``Matches``)."""

    def __init__(self, camera, settings, matcher=None, config: LearnedConfig | None = None, *, matcher_lock=None):
        super().__init__(camera, settings)
        self.learned, self.lc = matcher, config or LearnedConfig(enabled=True)
        self.attempts = self.successes = self.failures = self.slow = 0
        self._consecutive_failures = 0
        self.state = "active" if matcher is not None else "off"
        self._last_ok, self._last_support = True, 10 ** 6
        self._matcher_lock = matcher_lock if matcher_lock is not None else threading.Lock()
        self.busy = 0

    def set_reference(self, gray, mask, surface, frame=0):
        out = super().set_reference(gray, mask, surface, frame)
        self.support = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))   # as the reference features
        self.ref_view = None
        if self.state == "active":
            # A timed-out worker may outlive its tracker and still be using this backend.
            if not self._matcher_lock.acquire(blocking=False):
                raise ValueError("learned matcher is still busy; retry reference capture")
            try:
                self.ref_view = self.learned.view(np.ascontiguousarray(self._matcher_image(gray)), self.support)
            except Exception as e:                       # noqa: BLE001 -- any matcher failure -> conventional
                self._fail(e)
            finally:
                self._matcher_lock.release()
        self._last_ok, self._last_support = True, 10 ** 6
        return out

    def _fail(self, e: Exception) -> None:
        self.failures += 1
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.lc.max_failures or self.ref_view is None:
            self.state = f"disabled: {type(e).__name__}: {e}"[:200]

    def _weak(self, e: Estimate) -> bool:
        return bool(self.lc.weak_below) and e.T is not None and \
            e.info.get("in_direct", 0) + e.info.get("in_keyframe", 0) < self.lc.weak_below

    def _due(self, e: Estimate) -> bool:
        if self.state != "active" or self.ref_view is None:
            return False
        now = e.T is None or self._weak(e)
        if self.lc.trigger == "after_rejection":
            before = (not self._last_ok) or (bool(self.lc.weak_below) and self._last_support < self.lc.weak_below)
            return before and now
        if self.lc.trigger == "rejected":
            return e.T is None
        return now

    def _match_bounded(self, gray, mask):
        """The match, waited for at most ``max_inference_s`` (None if abandoned; exceptions re-raised)."""
        box = {}
        view, g = self.ref_view, np.ascontiguousarray(gray)
        m = mask if mask is not None else np.ones_like(gray)

        def work():
            try:
                box["m"] = self.learned.match(view, g, m)
            except Exception as e:                       # noqa: BLE001 -- handed to the caller
                box["e"] = e
            finally:
                self._matcher_lock.release()

        th = threading.Thread(target=work, name="learned_match", daemon=True)
        if not self._matcher_lock.acquire(blocking=False):
            raise _MatcherBusy
        try:
            th.start()
        except Exception:
            self._matcher_lock.release()
            raise
        th.join(self.lc.max_inference_s)
        if th.is_alive():
            return None
        if "e" in box:
            raise box["e"]
        return box["m"]

    def _matcher_image(self, gray):
        """What the matcher sees (``learned.matcher_input``): the grey image, or the tracker's preprocessed one."""
        return self._prepare(gray) if self.lc.matcher_input == "prepared" else gray

    def _pairs(self, gray, mask):
        m = self._match_bounded(self._matcher_image(gray), mask)
        if m is None:
            return None
        X = self.surface.lookup(m.uv_view)
        X[~inside_feature_mask(m.uv_view, self.support)] = np.nan
        ok = np.isfinite(X).all(1)
        lid = np.asarray(m.view_id).astype(np.int64) + LEARNED_ID
        return X[ok], m.uv_cur[ok], lid[ok], m.seconds

    def process(self, gray, mask, *, frame: int = -1, stamp: float | None = None) -> Estimate:
        e = super().process(gray, mask, frame=frame, stamp=stamp)
        if self._due(e):
            e = self._reacquire(e, gray, mask)
        self._last_ok = e.T is not None
        if e.T is not None:
            self._last_support = e.info.get("in_direct", 0) + e.info.get("in_keyframe", 0) + \
                (e.info.get("reacq_inliers", 0) if e.info.get("reacquired") else 0)
        e.info.update(reacq_attempts_total=self.attempts, reacq_successes_total=self.successes,
                      reacq_failures_total=self.failures, learned_state=self.state)
        return e

    def _attempt_match(self, gray, mask):
        """One bounded learned match with its bookkeeping (shared by both modes): ``(pairs, None)``,
        or ``(None, reason)`` with reason "learned_busy" (an abandoned match still runs: none is
        queued behind it; not counted as an attempt), "learned_error" (counted towards
        ``max_failures``) or "learned_too_slow" (abandoned after ``max_inference_s``)."""
        try:
            got = self._pairs(gray, mask)
        except _MatcherBusy:
            self.busy += 1
            return None, "learned_busy"
        except Exception as ex:                          # noqa: BLE001 -- the caller keeps its other evidence
            self.attempts += 1
            self._fail(ex)
            return None, "learned_error"
        self.attempts += 1
        self._consecutive_failures = 0
        if got is None:
            self.slow += 1
            return None, "learned_too_slow"
        return got, None

    def _reacquire(self, e: Estimate, gray, mask) -> Estimate:
        t0 = time.perf_counter()
        got, why = self._attempt_match(gray, mask)
        if why == "learned_busy":
            e.info.update(reacq_attempt=False, reacq_reason=why)
            return e
        if got is None:                                  # error or abandoned: keep the conventional result
            e.info.update(reacq_attempt=True, reacq_reason=why, reacq_s=time.perf_counter() - t0)
            return e
        X, uv, lid, dt = got
        info = {}
        T, inl, reason = None, np.zeros(len(X), bool), "no_solution"
        if dt > self.lc.max_inference_s:
            self.slow += 1
            reason = "learned_too_slow"
        elif len(X) >= 6:
            prior, self.last_T = self.last_T, None       # reacquisition: no motion prior
            T, inl = self._solve(X, uv, np.full(len(X), DIRECT), lid)
            reason = self._accept(T, inl, X, uv, info, np.full(len(X), DIRECT), lid)
            self.last_T = prior
        e.info.update(reacq_attempt=True, reacq_s=dt, reacq_pairs=int(len(X)), reacq_inliers=int(inl.sum()), reacq_reason=reason)
        if reason != "ok":
            return e
        self.successes += 1
        self.last_T = T
        k = np.nonzero(inl)[0][: self.lc.max_seed_tracks]
        self.tracks_uv, self.tracks_X = uv[k].astype(np.float32), X[k]
        self.strikes, self.ages = np.zeros(len(k), int), np.zeros(len(k), int)
        self.tracks_gen, self.tracks_id = np.zeros(len(k), int), lid[k]
        self.prev_img = self._prepare(gray)
        # the learned solve's own diagnostics (inliers, spread, sigma, ...) describe this pose; the rejected
        # conventional attempt's values are kept only where the learned solve has none (timings, counts per source)
        out = {**e.info, **info, "reacquired": True, "conventional_reason": e.reason,
               "conventional_n_inliers": e.info.get("n_inliers", 0)}
        return Estimate(T, "ok", out, uv, X, np.full(len(X), DIRECT), inl, np.zeros(len(X), int), lid)


class ReferenceFlowTracker(LearnedReacquireTracker):
    """Simplified tracker, the primary method (``learned.mode: every_pose``; configs/tracking/learned.yaml).

    At EVERY pose update the current image is matched to the ORIGINAL reference image with ALIKED +
    LightGlue (the same bounded, cached matcher as reacquisition), and those pairs are solved TOGETHER
    with the optical-flow tracks in one balanced robust PnP with the motion prior; the tracker's own
    ``_accept`` decides (inliers, spread, conditional target sigma). If that pose is rejected, the
    learned pairs alone are solved once more without the prior (the same no-prior solve as the
    established reacquisition). Accepted learned inliers start / re-anchor optical-flow tracks.

    There is no ORB matching and there are no keyframes (``Settings.direct`` False, ``keyframes`` 0,
    enforced): every landmark's 3D point was read from the reference surface at a pixel of the
    REFERENCE image, so a wrong pose can never be written into the landmark set. The landmarks are
    the learned reference keypoints, so the reference is accepted on THEIR support (``set_reference``),
    not on ORB features the tracker never matches.

    No CPU-only equivalent. Without the matcher (not loaded, switched off after ``max_failures``
    exceptions) only existing optical-flow tracks remain, and once they are gone no pose is
    accepted: the rejection reason is "learned_unavailable" and ``learned_state`` says why. A
    match slower than ``max_inference_s`` is abandoned for that image ("learned_too_slow"; the tracks
    alone are solved) and no new match starts while it still runs ("learned_busy").
    """

    use_prior = True                # research variants: False = history-free solve at every update
    simplified_only = True          # research variants with ORB set False

    def __init__(self, camera, settings, matcher=None, config: LearnedConfig | None = None, *, matcher_lock=None):
        if self.simplified_only and (settings.direct or settings.keyframes):
            raise ValueError("learned.mode every_pose needs features {direct: false, keyframes: 0} (no ORB, no keyframes)")
        super().__init__(camera, settings, matcher=matcher, config=config, matcher_lock=matcher_lock)

    def _reference_landmarks(self, gray, mask, surface, frame) -> dict:
        """No ORB reference landmarks: they are never matched here (``Settings.direct`` False). Research
        variants that do match them (``direct`` True, ``simplified_only`` False) keep the ORB reference."""
        if self.s.direct:
            return super()._reference_landmarks(gray, mask, surface, frame)
        self.reference = _View(frame, np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 32), np.uint8), np.eye(4), 0)
        return {"detected": 0, "with_depth": 0}

    def set_reference(self, gray, mask, surface, frame=0):
        out = super().set_reference(gray, mask, surface, frame)          # geometry, support mask, learned view
        return out if self.s.direct else self._learned_reference_support()

    def _learned_reference_support(self) -> dict:
        """Refuse (ValueError) a reference whose learned landmarks cannot support an accepted pose.

        The landmarks are the learned reference keypoints inside the support mask with reference-surface
        depth: exactly the reference side of every pair ``_pairs`` can return, and the optical-flow tracks
        are seeded from those pairs, so every later pose is solved from a subset of them. The full set must
        pass the tracker's own acceptance (``_accept``: inliers, spread, conditional target sigma,
        plausibility) at the reference pose, where nothing is occluded and every landmark fits: if it fails
        there, no pose can ever be accepted. No threshold of its own. Without a matcher (or after its failure
        on the reference image) there are no landmarks to check: the reference is kept and every update
        reports "learned_unavailable" (no CPU-only equivalent; the node says so)."""
        if self.state != "active" or self.ref_view is None:
            return {"detected": 0, "with_depth": 0}
        uv = np.asarray(self.learned.view_keypoints(self.ref_view), float).reshape(-1, 2)
        X = self.surface.lookup(uv)
        X[~inside_feature_mask(uv, self.support)] = np.nan
        ok = np.isfinite(X).all(1)
        X, uv_ok, lid = X[ok], uv[ok], np.nonzero(ok)[0].astype(np.int64) + LEARNED_ID
        info: dict = {}
        reason = self._accept(np.eye(4), np.ones(len(X), bool), X, uv_ok, info, np.full(len(X), DIRECT), lid) \
            if len(X) else "no_solution"
        if reason != "ok":
            raise ValueError(f"reference has {len(X)} learned features with depth; at the reference pose they fail "
                             f"the tracker's acceptance ({reason})")
        return {"detected": int(len(uv)), "with_depth": int(len(X))}

    def _reference_parts(self, img, gray, mask, info) -> list:
        """Correspondences added before the learned ones, as (uv, X, src, gen, lid) tuples: none here."""
        return []

    def _learned_pairs(self, gray, mask, info: dict):
        """This image's learned reference pairs ``(X, uv, lid, seconds)``, or None with ``info["learned_reason"]``."""
        if self.state != "active" or self.ref_view is None:
            info["learned_reason"] = "learned_unavailable"
            return None
        got, why = self._attempt_match(gray, mask)                      # failures: the tracks carry on
        if why:
            info["learned_reason"] = why
        return got

    def process(self, gray, mask, *, frame: int = -1, stamp: float | None = None) -> Estimate:
        self._stamp = stamp
        t_start = time.perf_counter()
        img = self._prepare(gray)
        info = self.propagate(gray, prepared=img)
        parts = self._reference_parts(img, gray, mask, info)              # (uv, X, src, gen, lid)
        t0 = time.perf_counter()
        got = self._learned_pairs(gray, mask, info)
        n_learned = 0
        if got is not None:
            Xl, uvl, lidl, dt = got
            n_learned = len(Xl)
            parts.append((uvl, Xl, DIRECT, 0, lidl))
            info["learned_s"] = dt
        info["learned_wall_s"] = time.perf_counter() - t0
        if self.s.lk and len(self.tracks_uv):
            parts.append((self.tracks_uv.astype(float), self.tracks_X, TRACK, self.tracks_gen, self.tracks_id))
        uv = np.concatenate([p[0] for p in parts]) if parts else np.empty((0, 2))
        X = np.concatenate([p[1] for p in parts]) if parts else np.empty((0, 3))
        src = np.concatenate([np.full(len(p[0]), p[2]) for p in parts]) if parts else np.empty(0, int)
        gen = np.concatenate([np.broadcast_to(p[3], len(p[0])) for p in parts]).astype(int) if parts else np.empty(0, int)
        lid = np.concatenate([p[4] for p in parts]).astype(np.int64) if parts else np.empty(0, np.int64)
        learned_mask = lid >= LEARNED_ID
        info.update(n_direct=int((src == DIRECT).sum()), n_track=int((src == TRACK).sum()), n_learned=int(n_learned),
                    n_keyframe=0, keyframes=0)
        prior = self.last_T if self.use_prior else None
        self.last_T = prior                                               # _solve reads the prior from last_T
        t0 = time.perf_counter()
        T, inl = self._solve(X, uv, src, lid) if len(X) >= 6 else (None, np.zeros(len(X), bool))
        reason = self._accept(T, inl, X, uv, info, src, lid) if T is not None else "no_solution"
        if reason != "ok" and prior is not None:
            # the reference pairs alone, without the motion prior (as the established reacquisition solve)
            sel = src == DIRECT
            if sel.sum() >= 6:
                self.last_T = None
                T2, i2 = self._solve(X[sel], uv[sel], src[sel], lid[sel])
                info2 = {}
                r2 = self._accept(T2, i2, X[sel], uv[sel], info2, src[sel], lid[sel]) if T2 is not None else "no_solution"
                if r2 == "ok":
                    inl = np.zeros(len(X), bool)
                    inl[np.nonzero(sel)[0]] = i2
                    T, reason = T2, "ok"
                    info.update(info2, reacquired=True)
        info["solve_s"] = time.perf_counter() - t0
        info.update(in_direct=int((inl & (src == DIRECT)).sum()), in_track=int((inl & (src == TRACK)).sum()),
                    in_learned=int((inl & learned_mask & (src == DIRECT)).sum()),
                    in_learned_landmarks=int((inl & learned_mask).sum()), in_keyframe=0)
        ok = reason == "ok"
        self.last_T = T if ok else prior
        if ok:
            self.successes += bool(info.get("in_learned"))
            self._update_tracks(T, uv, X, src, gen, inl, lid)
        elif self.state != "active":
            reason = "learned_unavailable"                                # say why, not only "too few inliers"
        info.update(total_s=time.perf_counter() - t_start, reacq_attempts_total=self.attempts,
                    reacq_successes_total=self.successes, reacq_failures_total=self.failures, learned_state=self.state)
        return Estimate(T if ok else None, reason, info, uv, X, src, inl, gen, lid)


def tracker_class(cfg: LearnedConfig):
    """The tracker class for a learned config's ``mode``."""
    return ReferenceFlowTracker if cfg.mode == "every_pose" else LearnedReacquireTracker


def learned_tracker_factory(cfg: LearnedConfig, matcher):
    """Share the matcher and its work lock across all references of one runtime."""
    return functools.partial(tracker_class(cfg), matcher=matcher, config=cfg, matcher_lock=threading.Lock())


def configured_tracker_factory(profile: dict):
    """Build the optional matcher once and reuse it across reference epochs."""
    section = profile.get("learned") or {}
    if not section.get("enabled"):
        return None
    lc = LearnedConfig.from_dict(section)
    return learned_tracker_factory(lc, load_matcher(lc))
