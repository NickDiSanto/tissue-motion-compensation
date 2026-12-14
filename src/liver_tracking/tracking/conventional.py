"""Anchored rigid feature tracker: the full rigid pose of the liver from the LEFT images, with
every observation anchored to one fixed reference. The learned and conventional trackers share this geometry
and pose solver.

Every 2D observation, however it is found, is paired with a 3D point expressed in the
ORIGINAL reference state, and each frame's pose is solved from scratch:

    minimise  sum_i rho(|| project(R X_i + t) - u_i ||)     X_i fixed, T_current_from_reference

Poses are therefore never composed or accumulated. What can still drift is the 2D side
(a track sliding off its point), or the 3D side of keyframe points (below).

Where 2D-3D pairs come from (each can be switched on or off). The PRIMARY configuration uses only ``lk`` here
(``direct`` False, ``keyframes`` 0) plus the learned reference matches that ``learned.ReferenceFlowTracker`` adds;
``direct`` (ORB / SIFT) and ``keyframes`` are the conventional CPU fallback. Reference surface, ``solve_pose`` and
``_accept`` are shared by all of them.

  direct    descriptors of the current image matched to the reference image. Drift-free.
  lk        tracks: image points that had an accepted 2D-3D pair are followed from the
            previous image to the current one with pyramidal Lucas-Kanade and a
            forward-backward check (causal: both images are already available). A track keeps
            its original X_i. It dies when the check fails, it leaves the image, or it
            disagrees with ``max_strikes`` accepted poses in a row.
  keyframes descriptors matched to a few recent, trusted images. A keyframe feature's X is
            read from the ORIGINAL reference surface through the keyframe's estimated
            pose (``ReferenceSurface.lookup``), never from the keyframe's own depth. Its
            error therefore includes the keyframe's pose error: this is the part that can
            drift, so a keyframe is only added after a pose supported by enough DIRECT
            matches (``kf_min_direct``) or, if allowed, by older keyframes
            (``kf_generations`` > 1; 1 = only poses confirmed by direct matches).

Acceptance does not depend on how many pairs a source returned, only on the solution:
enough inliers, inliers spread over the liver, and a predicted target uncertainty
(reprojection covariance propagated to points on the liver) below a limit.

Coordinates: image points are pixels of the working image (``Camera.scale`` times the
full-resolution rectified left image); X are metres in the rectified left camera frame.
Frames without an accepted pose return ``T`` None: nothing is held or predicted.
"""


from __future__ import annotations

import time
from numbers import Real
from dataclasses import dataclass, field

import cv2
import numpy as np
from liver_tracking.geometry.camera import Camera
from liver_tracking.reference.surface import ReferenceSurface
from liver_tracking.tracking.pose import (
    reprojection_error, rotation_deg, solve_pose, support_diagnostics,
    target_sigma_mm, unique_observations,
)

def make_detector(name: str, n_features: int):
    """(OpenCV detector, descriptor distance) for ``"orb"`` or ``"sift"``."""
    if name == "orb":
        return cv2.ORB_create(n_features), cv2.NORM_HAMMING
    if name == "sift":
        return cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.02), cv2.NORM_L2
    raise ValueError(f"detector must be 'orb' or 'sift', not {name!r}")

# ------------------------------------------------------------------ settings and results

@dataclass
class Settings:
    """All distances in working-image pixels unless named otherwise."""
    # features and direct matching
    detector: str = "orb"
    n_features: int = 2000
    ratio: float = 0.85
    mutual: bool = False            # keep only mutually nearest descriptors
    clahe: bool = False             # local contrast normalization before detection and LK
    specular_threshold: int = 0     # > 0: ignore features within 5 px of pixels brighter than this
    # sources
    direct: bool = True
    lk: bool = True
    keyframes: int = 3              # number of keyframes kept (0 = off)
    # Lucas-Kanade tracks
    lk_window: int = 21
    lk_levels: int = 4
    fb_px: float = 0.7
    max_tracks: int = 600
    max_strikes: int = 2            # consecutive accepted poses a track may disagree with
    # keyframes
    kf_min_inliers: int = 40
    kf_min_direct: int = 12         # DIRECT inliers (generation-0 support) needed for a keyframe
    kf_generations: int = 9         # 1 = keyframes only from poses confirmed by direct matches
    kf_new_below: int = 80          # add a keyframe when the best source gives fewer inliers than this
    # at most one new keyframe per this much IMAGE time (needs the image stamp in process(); 0 = off,
    # the default). Opt-in for pose rates above 10 Hz: keyframe churn otherwise grows with the pose
    # rate and a drifted keyframe chain can build up on fast motion.
    # At 0.075 s, keyframes can never be added more often than at the 10 Hz default.
    kf_min_interval_s: float = 0.0
    # pose and acceptance
    threshold_px: float = 2.0
    iterations: int = 3000
    balance_cell_px: int = 32       # spatial balancing of the pairs before solving (0 = off)
    balance_per_cell: int = 10
    min_inliers: int = 12
    min_spread: float = 0.08        # minor-axis std of the inliers / sqrt(reference liver area)
    max_target_sigma_mm: float = 4.0
    # which target sigma max_target_sigma_mm limits: "formal" (all observations, image noise only; the
    # baseline, never above ~2 mm in practice) or "conditional" (unique landmarks + reference-depth
    # error, conditional_target_sigma): rejects estimates with weak or spatially clustered support.
    acceptance_sigma: str = "formal"
    # Landmark support: "all" counts every observation; "unique" keeps one per landmark in _solve.
    support_mode: str = "all"
    reference_depth_sigma_mm: float = 1.0   # assumed 1-sigma reference depth error per ~image region (diagnostic only)
    # Experimental (opt-in, conditional acceptance only): small-support
    # redundancy correction. The conditional sigma
    # is a first-order 1-sigma model whose noise level comes from the fit residual; with n unique landmarks the
    # 6-parameter pose absorbs 6 of the 2n residual degrees of freedom, so the residual (and a wrong pose that
    # still fits a few clustered landmarks) looks better than it is. The limit is applied to
    # sigma / sqrt(1 - 3/n) (n <= 3: rejected): x1.41 at 6 landmarks, x1.02 at 100, so well-supported poses
    # are unaffected. Simulated partial-visibility runs motivated this diagnostic option.
    sigma_redundancy: bool = False

    def __post_init__(self):
        for name in ("min_spread", "max_target_sigma_mm", "reference_depth_sigma_mm", "threshold_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.threshold_px == 0:
            raise ValueError("threshold_px must be positive")



@dataclass
class Estimate:
    """One frame. ``T`` is None when no pose was accepted (``reason`` says why)."""
    T: np.ndarray | None
    reason: str
    info: dict = field(default_factory=dict)
    uv: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    X: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    source: np.ndarray = field(default_factory=lambda: np.empty(0, int))    # 0 direct, 1 LK track, 2.. keyframe
    inliers: np.ndarray = field(default_factory=lambda: np.empty(0, bool))
    # where each X came from: 0 = matched in the original reference image, g >= 1 = read
    # through the pose of a generation-g keyframe. A track keeps the value it started with.
    generation: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    # stable landmark identity: reference feature i -> i; feature j of keyframe k -> (k + 1) * KF_ID + j.
    # A track keeps the identity of the match it started from (re-anchored tracks: the reference id).
    landmark: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))


@dataclass
class _View:
    """Descriptors of an image with reference-state 3D points (the reference or a keyframe)."""
    frame: int
    uv: np.ndarray
    X: np.ndarray
    desc: np.ndarray
    T: np.ndarray | None
    generation: int
    uid: int = -1                 # -1: the reference; else a running keyframe number (landmark ids)


DIRECT, TRACK, KEYFRAME = 0, 1, 2
KF_ID = 1_000_000              # landmark ids of keyframe features: (uid + 1) * KF_ID + index
SUPPORT_MODES = ("all", "unique")


class AnchoredFeatureTracker:
    """Usage: ``set_reference`` once; then per image ``process`` (or ``propagate`` for an
    image that should only advance the LK tracks, without a pose)."""

    def __init__(self, camera: Camera, settings: Settings):
        self.camera, self.s = camera, settings
        if settings.support_mode not in SUPPORT_MODES:
            raise ValueError(f"support_mode must be one of {SUPPORT_MODES}")
        if settings.acceptance_sigma not in ("formal", "conditional"):
            raise ValueError("acceptance_sigma must be 'formal' or 'conditional'")
        self.detector, norm = make_detector(settings.detector, settings.n_features)
        self.matcher = cv2.BFMatcher(norm)
        self._stamp = self._last_kf_stamp = None

    # -------------------------------------------------------- images
    def _prepare(self, gray: np.ndarray) -> np.ndarray:
        gray = np.ascontiguousarray(gray)
        return cv2.createCLAHE(2.0, (8, 8)).apply(gray) if self.s.clahe else gray

    def _detect(self, img: np.ndarray, raw: np.ndarray, mask: np.ndarray | None):
        # 0/255: OpenCV 4.x ORB resizes the mask per pyramid level and loses most of a 0/1 mask
        # (434 instead of 1775 reference features with OpenCV 4.11; identical on OpenCV 5)
        m = None if mask is None else (mask > 0).astype(np.uint8) * 255
        if self.s.specular_threshold > 0:
            bright = cv2.dilate((raw >= self.s.specular_threshold).astype(np.uint8), np.ones((11, 11), np.uint8))
            m = (1 - bright) * 255 if m is None else m * (1 - bright)
        kps, desc = self.detector.detectAndCompute(img, m)
        if desc is None or len(kps) == 0:
            return np.empty((0, 2)), None
        return np.array([k.pt for k in kps], float).reshape(-1, 2), desc

    # -------------------------------------------------------- reference
    def set_reference(self, gray: np.ndarray, mask: np.ndarray, surface: ReferenceSurface, frame: int = 0) -> dict:
        """``mask``: liver mask at the working scale (eroded here by 4 px before detection)."""
        self.surface = surface
        info = self._reference_landmarks(gray, mask, surface, frame)
        self.keyframes: list[_View] = []
        self.liver_size = float(np.sqrt(mask.sum()))
        P = surface.points
        c = np.median(P, 0)
        ext = [P[np.argmin(np.linalg.norm(P - (c + s * np.percentile(np.abs(P[:, a] - c[a]), 80) * np.eye(3)[a]), axis=1))]
               for a in (0, 1) for s in (-1, 1)]
        self.check_points = np.array([c, *ext])          # centre + four outer surface points (acceptance only)
        self.centre = c
        self.prev_img, self.tracks_uv, self.tracks_X = None, np.empty((0, 2), np.float32), np.empty((0, 3))
        self.strikes, self.ages = np.empty(0, int), np.empty(0, int)
        self.tracks_gen = np.empty(0, int)
        self.tracks_id = np.empty(0, np.int64)
        self.kf_counter = 0
        self._last_kf_stamp = None                        # kf_min_interval_s
        self.last_T = None
        return info

    def _reference_landmarks(self, gray: np.ndarray, mask: np.ndarray, surface: ReferenceSurface, frame: int) -> dict:
        """The reference's ORB landmarks (``self.reference``), matched directly at every pose update: at
        least 6 with surface depth (the PnP minimum), otherwise the reference is refused (ValueError).
        ReferenceFlowTracker overrides this to use learned reference landmarks."""
        img = self._prepare(gray)
        inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
        uv, desc = self._detect(img, gray, inner)
        X = surface.lookup(uv)
        ok = np.isfinite(X).all(1)
        if ok.sum() < 6:
            raise ValueError(f"reference has {int(ok.sum())} features with depth")
        self.reference = _View(frame, uv[ok], X[ok], desc[ok], np.eye(4), 0)
        return {"detected": int(len(uv)), "with_depth": int(ok.sum())}

    # -------------------------------------------------------- sources
    def _match(self, view: _View, uv: np.ndarray, desc) -> tuple[np.ndarray, np.ndarray]:
        """(view feature index, current feature index) of ratio-test matches, one per view feature."""
        if desc is None or len(view.desc) < 2 or len(desc) < 2:
            return np.empty(0, int), np.empty(0, int)
        knn = self.matcher.knnMatch(desc, view.desc, k=2)
        best: dict[int, tuple[float, int]] = {}
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < self.s.ratio * pair[1].distance:
                m = pair[0]
                if m.trainIdx not in best or m.distance < best[m.trainIdx][0]:
                    best[m.trainIdx] = (m.distance, m.queryIdx)
        if not best:
            return np.empty(0, int), np.empty(0, int)
        vi, ci = np.array(list(best)), np.array([q for _, q in best.values()])
        if self.s.mutual:
            back = self.matcher.match(view.desc[vi], desc)
            keep = np.array([b.trainIdx == c for b, c in zip(back, ci)])
            vi, ci = vi[keep], ci[keep]
        return vi, ci

    def propagate(self, gray: np.ndarray, *, prepared: np.ndarray | None = None) -> dict:
        """Advance the LK tracks to ``gray`` (no pose). Cheap; usable on skipped frames."""
        t0 = time.perf_counter()
        img = self._prepare(gray) if prepared is None else prepared
        n0 = len(self.tracks_uv)
        flow = None
        if self.s.lk and self.prev_img is not None and n0:
            kw = dict(winSize=(self.s.lk_window,) * 2, maxLevel=self.s.lk_levels,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            p0 = self.tracks_uv.reshape(-1, 1, 2).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_img, img, p0, None, **kw)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev_img, p1, None, **kw)
            fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
            new = p1.reshape(-1, 2)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.s.fb_px) & self.camera.inside(new, 4)
            if ok.sum() >= 10:       # image motion of the liver since the previous image (reported only)
                flow = np.median(new[ok] - self.tracks_uv[ok], axis=0)
            self.tracks_uv, self.tracks_X = new[ok], self.tracks_X[ok]
            self.strikes, self.ages = self.strikes[ok], self.ages[ok] + 1
            self.tracks_gen, self.tracks_id = self.tracks_gen[ok], self.tracks_id[ok]
        self.prev_img = img
        return {"tracks_before": int(n0), "tracks": int(len(self.tracks_uv)), "flow_px": flow,
                "lk_s": time.perf_counter() - t0}

    def drop_tracks(self) -> None:
        """Forget the Lucas-Kanade tracks and the previous image (after an input gap: motion
        across the gap cannot be followed). Reference, keyframes and the last pose stay."""
        self.prev_img = None
        self.tracks_uv, self.tracks_X = np.empty((0, 2), np.float32), np.empty((0, 3))
        self.strikes, self.ages = np.empty(0, int), np.empty(0, int)
        self.tracks_gen, self.tracks_id = np.empty(0, int), np.empty(0, np.int64)

    # -------------------------------------------------------- one frame
    def process(self, gray: np.ndarray, mask: np.ndarray | None, *, frame: int = -1, stamp: float | None = None) -> Estimate:
        """Pose of one image. ``mask``: where features may be detected (None = everywhere).
        ``stamp``: image time in seconds (only used by ``kf_min_interval_s``)."""
        s = self.s
        self._stamp = stamp
        t_start = time.perf_counter()
        img = self._prepare(gray)
        info = self.propagate(gray, prepared=img)
        uv_all, X_all, src, gen, lid = [], [], [], [], []
        t0 = time.perf_counter()
        cur_uv, cur_desc = self._detect(img, gray, mask) if (s.direct or s.keyframes) else (np.empty((0, 2)), None)
        info.update({"n_current": int(len(cur_uv)), "detect_s": time.perf_counter() - t0})
        t0 = time.perf_counter()
        views = ([(DIRECT, self.reference)] if s.direct else []) + \
            [(KEYFRAME + k, kf) for k, kf in enumerate(self.keyframes)]
        for code, view in views:
            vi, ci = self._match(view, cur_uv, cur_desc)
            uv_all.append(cur_uv[ci])
            X_all.append(view.X[vi])
            src.append(np.full(len(vi), code))
            gen.append(np.full(len(vi), view.generation))
            lid.append(vi.astype(np.int64) + (view.uid + 1) * KF_ID)
        info["match_s"] = time.perf_counter() - t0
        if s.lk and len(self.tracks_uv):
            uv_all.append(self.tracks_uv.astype(float))
            X_all.append(self.tracks_X)
            src.append(np.full(len(self.tracks_uv), TRACK))
            gen.append(self.tracks_gen)
            lid.append(self.tracks_id)
        uv = np.concatenate(uv_all) if uv_all else np.empty((0, 2))
        X = np.concatenate(X_all) if X_all else np.empty((0, 3))
        src = np.concatenate(src) if src else np.empty(0, int)
        gen = np.concatenate(gen) if gen else np.empty(0, int)
        lid = np.concatenate(lid) if lid else np.empty(0, np.int64)
        info.update({"n_direct": int((src == DIRECT).sum()), "n_track": int((src == TRACK).sum()),
                     "n_keyframe": int((src >= KEYFRAME).sum()), "keyframes": len(self.keyframes)})
        t0 = time.perf_counter()
        T, inl = self._solve(X, uv, src, lid)
        info["solve_s"] = time.perf_counter() - t0
        reason = self._accept(T, inl, X, uv, info, src, lid)
        info.update({"in_direct": int((inl & (src == DIRECT)).sum()), "in_track": int((inl & (src == TRACK)).sum()),
                     "in_keyframe": int((inl & (src >= KEYFRAME)).sum())})
        accepted = reason == "ok"
        if accepted:
            self.last_T = T
            t0 = time.perf_counter()
            self._update_tracks(T, uv, X, src, gen, inl, lid)
            self._maybe_add_keyframe(frame, T, cur_uv, cur_desc, src, inl, info)
            info["update_s"] = time.perf_counter() - t0
        info["total_s"] = time.perf_counter() - t_start
        return Estimate(T if accepted else None, reason, info, uv, X, src, inl, gen, lid)

    def _solve(self, X, uv, src, lid):
        """Pose and inlier mask over ALL pairs. ``support_mode`` "all" (preferred): every
        observation counts. "unique" (support study only): one observation per landmark (direct
        match before track before keyframe match) is used to find and refine the pose."""
        s = self.s
        bal = (s.balance_cell_px, s.balance_per_cell) if s.balance_cell_px else None
        if s.support_mode == "all":
            return solve_pose(X, uv, self.camera.K, threshold_px=s.threshold_px, iterations=s.iterations, prior=self.last_T, balance=bal)
        u = unique_observations(src, lid)
        T, _ = solve_pose(X[u], uv[u], self.camera.K, threshold_px=s.threshold_px, iterations=s.iterations, prior=self.last_T, balance=bal)
        if T is None:
            return None, np.zeros(len(X), bool)
        return T, reprojection_error(X, uv, self.camera.K, T) < s.threshold_px

    def _accept(self, T, inl, X, uv, info, src=None, lid=None) -> str:
        """Accept or reject pose ``T`` (rectified left frame, maps reference points to now) given its inlier mask
        over the pairs ``(X, uv)``. Returns "ok" or the first failed test, in this order: ``no_solution`` (no pose
        or < 6 inliers), ``few_inliers`` (< ``min_inliers`` inlier observations), ``clustered_inliers`` (minor-axis
        std of the inlier pixels / sqrt(reference liver area in pixels) < ``min_spread``: support from one small
        patch, e.g. when the liver is mostly out of view), ``ill_conditioned`` (target uncertainty in mm above
        ``max_target_sigma_mm``; with ``acceptance_sigma`` "conditional" it is the CONDITIONAL sigma of
        ``conditional_target_sigma`` at the centre and four outer surface points), ``implausible_pose`` (liver
        centre behind or within 2 cm of the camera, or a rotation above 60 deg). ``info`` receives the
        diagnostics published in the status. No test depends on how many pairs each source contributed."""
        s = self.s
        n = int(inl.sum())
        info["n_inliers"] = n
        info["n_pairs"] = int(len(inl))
        if lid is not None and len(lid):
            info["n_landmarks"] = int(len(np.unique(lid)))
            info["n_unique_inliers"] = int(len(np.unique(lid[inl]))) if n else 0
        if T is None or n < 6:
            return "no_solution"
        e = np.linalg.norm(self.camera.project(X[inl], T) - uv[inl], axis=1)
        rmse = float(np.sqrt(np.mean(e ** 2)))
        spread = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(uv[inl].T))[0], 0.0))) / self.liver_size
        # at least 0.5 px, so that a handful of exactly fitting pairs is not "perfectly certain"
        sigma = target_sigma_mm(X[inl], self.camera.K, T, self.check_points, max(rmse, 0.5))
        info.update({"reproj_rmse_px": rmse, "spread": spread, "target_sigma_mm": sigma, "rotation_deg": rotation_deg(T)})
        if lid is not None:
            info.update(support_diagnostics(X, uv, inl, src, lid, T, self.camera, self.check_points, s.reference_depth_sigma_mm))
        c = T[:3, :3] @ self.centre + T[:3, 3]
        if s.support_mode != "all":
            n = info.get("n_unique_inliers", n)                  # count landmarks, not observations
        if n < s.min_inliers:
            return "few_inliers"
        if spread < s.min_spread:
            return "clustered_inliers"
        limit_sigma = info.get("sigma_conditional_mm", sigma) if s.acceptance_sigma == "conditional" else sigma
        if s.sigma_redundancy and s.acceptance_sigma == "conditional":
            n_u = int(info.get("unique_inlier_landmarks", 0))
            limit_sigma = limit_sigma / np.sqrt(1.0 - 3.0 / n_u) if n_u > 3 else float("inf")
            info["sigma_limited_mm"] = limit_sigma
        if limit_sigma > s.max_target_sigma_mm:
            return "ill_conditioned"
        if c[2] <= 0.02 or rotation_deg(T) > 60:
            return "implausible_pose"
        return "ok"

    # -------------------------------------------------------- state after an accepted pose
    def _update_tracks(self, T, uv, X, src, gen, inl, lid) -> None:
        if not self.s.lk:
            return
        is_track = src == TRACK
        n = int(is_track.sum())
        if n:                                             # tracks: strike, reset, drop
            good = inl[is_track]
            self.strikes = np.where(good, 0, self.strikes + 1)
            keep = self.strikes < self.s.max_strikes
            self.tracks_uv, self.tracks_X = self.tracks_uv[keep], self.tracks_X[keep]
            self.strikes, self.ages = self.strikes[keep], self.ages[keep]
            self.tracks_gen, self.tracks_id = self.tracks_gen[keep], self.tracks_id[keep]
        # descriptor inliers start new tracks (at most one per 4x4 px cell, direct matches
        # first); a direct match in an occupied cell re-anchors that cell's track instead
        tc = np.floor_divide(self.tracks_uv, 4).astype(int)
        cells = {c: j for j, c in reversed(list(enumerate(zip(tc[:, 0].tolist(), tc[:, 1].tolist()))))}
        used, add = set(cells), []
        cand = inl & (src != TRACK) & self.camera.inside(uv, 4)          # elementwise: as per point
        uc = np.floor_divide(uv, 4).astype(int)
        for k in np.argsort(src, kind="stable"):
            if not cand[k]:
                continue
            c = (int(uc[k, 0]), int(uc[k, 1]))
            if src[k] == DIRECT and c in used:
                if c in cells:
                    j = cells[c]
                    self.tracks_uv[j], self.tracks_X[j] = uv[k], X[k]
                    self.strikes[j], self.ages[j], self.tracks_gen[j], self.tracks_id[j] = 0, 0, 0, lid[k]
            elif c not in used and len(self.tracks_uv) + len(add) < self.s.max_tracks:
                used.add(c)
                add.append(k)
        if add:
            self.tracks_uv = np.r_[self.tracks_uv, uv[add].astype(np.float32)].astype(np.float32)
            self.tracks_X = np.r_[self.tracks_X, X[add]]
            self.strikes = np.r_[self.strikes, np.zeros(len(add), int)]
            self.ages = np.r_[self.ages, np.zeros(len(add), int)]
            self.tracks_gen = np.r_[self.tracks_gen, gen[add]].astype(int)
            self.tracks_id = np.r_[self.tracks_id, lid[add]].astype(np.int64)

    def _maybe_add_keyframe(self, frame, T, cur_uv, cur_desc, src, inl, info) -> None:
        s = self.s
        if not s.keyframes or cur_desc is None:
            return
        n_by_view = {c: int((inl & (src == c)).sum()) for c in [DIRECT] + [KEYFRAME + k for k in range(len(self.keyframes))]}
        best = max(n_by_view.values())
        # generation: 1 + the generation of the descriptor views that support this pose
        if n_by_view[DIRECT] >= s.kf_min_direct:
            generation = 1
        else:
            sup = [self.keyframes[c - KEYFRAME].generation for c, k in n_by_view.items() if c >= KEYFRAME and k >= s.kf_min_direct]
            generation = min(sup) + 1 if sup else 10 ** 6
        if inl.sum() < s.kf_min_inliers or generation > s.kf_generations or best >= s.kf_new_below:
            return
        stamp = self._stamp
        if s.kf_min_interval_s > 0 and stamp is not None and self._last_kf_stamp is not None \
                and stamp - self._last_kf_stamp < s.kf_min_interval_s - 1e-9:
            return
        X = self.surface.lookup(cur_uv, T)
        ok = np.isfinite(X).all(1)
        if ok.sum() < 50:
            return
        if len(self.keyframes) >= s.keyframes:
            # replace the keyframe closest to the new pose or to another keyframe (keep views diverse)
            poses = [kf.T for kf in self.keyframes] + [T]
            pts = [self.check_points @ P[:3, :3].T + P[:3, 3] for P in poses]
            D = np.array([[np.linalg.norm(a - b, axis=1).mean() if i != j else np.inf for j, b in enumerate(pts)]
                          for i, a in enumerate(pts)])
            self.keyframes.pop(int(np.argmin(D[:-1].min(1))))
        self.keyframes.append(_View(frame, cur_uv[ok], X[ok], cur_desc[ok], T.copy(), generation, self.kf_counter))
        self.kf_counter += 1
        self._last_kf_stamp = stamp
        info["added_keyframe"] = generation
