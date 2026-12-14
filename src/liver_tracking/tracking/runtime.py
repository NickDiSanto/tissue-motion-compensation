

"""Streaming runtime of the anchored rigid tracker (no ROS imports).

One object per camera setup. It owns the whole tracking state and is driven by images in
time order, so adapters, offline replay, and tests can all use the same runtime:

    rt = RigidRuntime(tracking_cfg, calibration, RuntimeConfig(...))
    rt.add_right(right_bgr, stamp)                 # right images: only needed for the reference
    outputs = rt.process_left(left_bgr, stamp)     # every left image, in time order
    rt.capture_reference(); rt.reset()

States: ``waiting`` (no reference requested), ``collecting_reference`` (gathering still
stereo pairs), ``tracking`` (reference ready, last pose attempt succeeded), ``lost``
(reference ready, last pose attempt failed). STALE input is decided by the caller (it knows
when images stop arriving).

Reference (causal): ``reference_frames`` consecutive left images, each paired with a right image
(identical stamp, or the nearest unused one within ``max_pair_skew_s``), at most ``max_reference_interval_s`` apart, the liver
moving less than ``max_reference_speed_px`` per frame and ``max_reference_drift_px`` in total
(image motion of corners on the liver; low image motion does NOT prove physical stillness).
A violation restarts the collection. The pairs are averaged into the reference surface;
the FIRST pair is the reference image. Tracking starts with the first left image after the
last reference pair. Nothing is published as a pose before the reference exists.

Tracking: left images only. Lucas-Kanade on every image; a full pose when one is due
(``pose_rate_hz`` from the image stamps, or every ``pose_every``-th image). After an input
gap longer than ``lk_gap_reset_s`` the tracks are dropped (the reference and keyframes are
kept). Images whose stamp is not later than the previous one are rejected.

Reference identity: every successful capture gets a new ``reference_id``; ``reset`` and a new
capture clear tracks, keyframes, targets and the pose history. ``epoch`` changes on every
reset/capture request so that a caller can drop results computed for an older reference.

Outputs: one ``RigidOutput`` per pose attempt (``kind`` "pose") and per event (reference
progress, rejections). A pose is ``valid`` only when the tracker accepted it; there are no
held poses here (the caller reports pose age between updates). Conventions: rectified left
camera frame of the calibration in use, metres; ``T`` maps a point on the reference liver to
its position now, ``p_now = R p_ref + t``; each target's displacement is ``p_now - p_ref``
(the translation of ``T`` alone is NOT the displacement of the targets under rotation).
"""

from __future__ import annotations

import collections
import time
from numbers import Integral, Real
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from liver_tracking.geometry.calibration import Rectifier, StereoCalibration, calibration_id, calibration_status
from liver_tracking.reference.stillness import image_motion
from liver_tracking.targeting.anatomy import TARGET_SNAP_PX, default_targets, pixel_targets, snap_surface_pixel
from liver_tracking.reference.segmentation import liver_mask_by_color
from liver_tracking.recordings.sequence import average_pairs
from liver_tracking.tracking.conventional import AnchoredFeatureTracker, Settings
from liver_tracking.geometry.camera import Camera, xyz_reprojection_error
from liver_tracking.reference.surface import ReferenceSurface
from liver_tracking.tracking.pose import rotation_deg

STATES = ("waiting", "collecting_reference", "tracking", "lost")
REFERENCE_SOURCES = ("stereo", "geometry")
# reference_source "geometry" (opt-in, tracking config): limits on the external organized point cloud, see
# set_reference_geometry. Defaults are conservative starting values, not tuned on any sensor.
GEOMETRY_DEFAULTS = {"max_reprojection_rms_px": 0.5, "max_depth_step_m": 0.005, "min_mask_coverage": 0.5}

@dataclass
class RuntimeConfig:
    reference_frames: int = 25
    max_pair_skew_s: float = 0.0              # reference pairs only: 0 = identical stamps (exact); > 0 = the
                                              # nearest unused right image within this many s (approximate)
    max_reference_interval_s: float = 0.2     # between consecutive reference pairs
    max_reference_speed_px: float = 0.5       # liver image motion per frame (full-resolution px)
    max_reference_drift_px: float = 2.0       # from the first reference pair
    pose_rate_hz: float = 10.0                # full pose this often (from the image stamps) ...
    pose_every: int = 0                       # ... or on every N-th image if > 0 (offline comparisons)
    lk_gap_reset_s: float = 0.5
    detection_mask: str = "full"              # "full": production colour mask (as offline), "none"
    auto_reference: bool = True
    target_source: str = "config"             # "config" (tracking config's targets.pixels) or "anatomical"
    right_buffer: int = 30
    coarse_surface_blur: bool = False         # faster reference build (fit_disparity_surface coarse_blur)
    build_threads: int = 0                    # OpenCV threads during the reference build (0: unchanged), and
                                              # threads for the surface fit's blurs (identical result)
    # tracking resolution / camera resolution. 0 (default): automatic, 0.5 when the larger image dimension exceeds 1000 px (the 1080p
    # endoscope -> 960x540), else 1.0. Opt-in override for another camera, e.g. 1.0 for a 1280x720 camera whose
    # liver covers few pixels (the automatic rule would halve it to 640x360). Validated values: the automatic ones.
    working_scale: float = 0.0

    def __post_init__(self):
        for name in ("reference_frames", "right_buffer", "pose_every", "build_threads"):
            value = getattr(self, name)
            minimum = 1 if name in ("reference_frames", "right_buffer") else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("max_pair_skew_s", "max_reference_speed_px", "max_reference_drift_px",
                     "lk_gap_reset_s", "pose_rate_hz", "working_scale", "max_reference_interval_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.pose_every == 0 and self.pose_rate_hz == 0:
            raise ValueError("pose_rate_hz must be positive when pose_every is 0")
        if self.max_reference_interval_s == 0 and self.reference_frames > 1:
            raise ValueError("max_reference_interval_s must be positive when collecting multiple reference frames")
        if self.working_scale > 1:
            raise ValueError("working_scale must be 0 (automatic) or in (0, 1]")
        if self.detection_mask not in ("full", "none"):
            raise ValueError("detection_mask must be 'full' or 'none'")
        if self.target_source not in ("config", "anatomical"):
            raise ValueError("target_source must be 'config' or 'anatomical'")


def match_right(right_stamps, stamp: float, max_skew_s: float) -> float | None:
    """Stamp of the right image paired with a left image: identical stamps when max_skew_s is 0,
    else the nearest one within max_skew_s; None if there is none. One-to-one: the caller
    removes a paired right image. Matching stamps do not prove simultaneous exposure."""
    if not right_stamps:
        return None
    k = min(right_stamps, key=lambda s: abs(s - stamp))
    return k if abs(k - stamp) <= max_skew_s + 1e-9 else None


class ImageQueue:
    """Bounded FIFO of left images between the subscriber and the worker (no ROS: unit-tested).

    Every image is processed in order, so optical flow sees the intermediate frames. When it is
    full the OLDEST image is dropped (and returned, to be counted). While a reference is being
    collected and built, and until the backlog from that time is worked off, the limit is
    ``build_size``: a tracker that must see every image after its reference gets them all."""

    def __init__(self, size: int, build_size: int = 0):
        if isinstance(size, bool) or not isinstance(size, Integral) or size <= 0:
            raise ValueError("queue_size must be a positive integer")
        if isinstance(build_size, bool) or not isinstance(build_size, Integral) or build_size < 0:
            raise ValueError("build_queue_size must be a nonnegative integer")
        self.size, self.build_size = size, max(build_size, size)
        self.items: collections.deque = collections.deque()
        self.draining = False

    def __len__(self) -> int:
        return len(self.items)

    def push(self, item, collecting: bool):
        """Append; returns the dropped oldest item or None."""
        limit = self.build_size if (collecting or self.draining) else self.size
        dropped = self.items.popleft() if len(self.items) >= limit else None
        self.items.append(item)
        return dropped

    def pop(self):
        return self.items.popleft() if self.items else None

    def processed(self, was_collecting: bool, collecting: bool) -> None:
        """Call after each image: a finished reference starts draining the backlog."""
        if was_collecting and not collecting:
            self.draining = True
        if self.draining and len(self.items) <= self.size:
            self.draining = False


@dataclass
class RigidOutput:
    """One runtime event or pose attempt with its acquisition stamp in seconds.

    An accepted pose carries a 4×4 reference-to-current transform and named
    target coordinates in metres. An invalid attempt carries no transform.
    """

    kind: str                          # "pose" or "event"
    stamp: float
    state: str
    reference_id: int | None
    valid: bool = False
    T: np.ndarray | None = None
    targets: dict = field(default_factory=dict)       # name -> {"reference", "now", "displacement"} (m)
    message: str = ""
    values: dict = field(default_factory=dict)        # diagnostics (flat, for the status record)


class RigidRuntime:
    def __init__(self, tracking_cfg: dict, calib: StereoCalibration, rc: RuntimeConfig | None = None,
                 settings: Settings | None = None,
                 tracker_factory: Callable[[Camera, Settings], AnchoredFeatureTracker] | None = None):
        """``tracker_factory(camera, settings)``: the tracker built for each new reference (default
        ``AnchoredFeatureTracker``; learned profiles supply their own tracker factory)."""
        self.tracker_factory = tracker_factory or AnchoredFeatureTracker
        self.cfg, self.calib, self.rc = tracking_cfg, calib, rc or RuntimeConfig()
        self.settings = settings or Settings()
        self.rect = Rectifier(calib)
        self.scale = self.rc.working_scale or (0.5 if max(calib.image_size) > 1000 else 1.0)
        self.size = tuple(int(round(v * self.scale)) for v in calib.image_size)
        if min(self.size) < 1:
            raise ValueError("working_scale must leave at least one pixel on each image axis")
        self.camera = Camera(calib.P1, self.scale, self.size)
        # Reference geometry source (tracking config ``reference_source``; default "stereo", the established path):
        # "geometry" = an externally measured organized point cloud of ONE camera (set_reference_geometry). Each
        # source requires its own calibration type, so geometry in a camera's own optical frame can never be rotated
        # by a stereo R1 (here or in the target bridge, which reads the same calibration file).
        self.reference_source = tracking_cfg.get("reference_source", "stereo")
        if self.reference_source not in REFERENCE_SOURCES:
            raise ValueError(f"reference_source must be one of {REFERENCE_SOURCES}, got {self.reference_source!r}")
        if self.reference_source == "geometry":
            if not calib.is_monocular:
                raise ValueError("reference_source 'geometry' requires a monocular calibration (camera_model: monocular)")
            self.d_range = None
            self.geometry_cfg = {**GEOMETRY_DEFAULTS, **(tracking_cfg.get("reference_geometry") or {})}
            for name in GEOMETRY_DEFAULTS:
                value = self.geometry_cfg[name]
                if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                    raise ValueError(f"reference_geometry.{name} must be finite and nonnegative")
            if self.geometry_cfg["min_mask_coverage"] > 1:
                raise ValueError("reference_geometry.min_mask_coverage must be in [0, 1]")
        else:
            if calib.is_monocular:
                raise ValueError("a monocular calibration cannot build a stereo reference (set reference_source: geometry)")
            sc = tracking_cfg["stereo"]
            low, count = sc["min_disparity"], sc["num_disparities"]
            if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in (low, count)):
                raise ValueError("stereo.min_disparity and stereo.num_disparities must be finite numbers")
            self.d_range = (max(low, 0) + 1, low + count - 2)
            if self.d_range[0] >= self.d_range[1]:
                raise ValueError("stereo.min_disparity and stereo.num_disparities must define a nonempty positive search range")
        self.calibration_status = calibration_status(calib)
        self.epoch = 0
        self.next_reference_id = 1
        self.counters = {k: 0 for k in ("left_received", "right_received", "left_rejected_order", "left_rejected_size",
                                        "reference_restarts", "reference_missing_right", "poses_attempted", "poses_valid",
                                        "input_gaps", "poses_deferred")}
        self._clear()
        self.state = "collecting_reference" if (self.rc.auto_reference and self.reference_source == "stereo") else "waiting"

    # ------------------------------------------------------------ control
    def _clear(self):
        self.tracker: AnchoredFeatureTracker | None = None
        self.reference_id: int | None = None
        self.targets: dict[str, np.ndarray] = {}
        self.selections: dict[str, tuple] = {}            # operator selections on the current reference: (u, v, z_m)
        self.ref_pairs: list = []
        self.ref_skews: list = []
        self.last_pair_skew_s = None
        self.ref_prev = None
        self.ref_first_gray = None
        self.right: dict[float, np.ndarray] = {}
        self.last_stamp = None
        self.last_pose_attempt = None
        self.images_since_pose = 0
        self.last_valid_stamp = None

    def reset(self) -> None:
        """Forget everything about the current reference (state ``waiting``)."""
        self.epoch += 1
        self._clear()
        self.state = "waiting"

    def select_target(self, name: str, pixel_working: tuple[float, float], max_snap_px: float = TARGET_SNAP_PX) -> dict:
        """Define (or replace) target ``name`` at a pixel of the CURRENT REFERENCE image (working
        resolution, as published on ``~/reference_image``), lifted to the reference surface exactly
        as the tracking config's ``targets.pixels`` are. Refused (ValueError) without a reference or
        when no surface point lies within ``max_snap_px`` working pixels (no invented depth). NOTE:
        a background pixel can pass if the colour mask retains valid geometry there. Check the
        confirmed marker. The target then moves with every accepted pose like the configured
        ones. A new reference rebuilds the configured targets only: selections are not carried
        over (the anatomy under a pixel changes when the liver moved)."""
        if self.tracker is None or self.reference_id is None:
            raise ValueError("no reference: capture one first")
        if not name or not str(name).replace("_", "").isalnum():
            raise ValueError("target names are letters, digits and '_'")
        u, v = (float(c) for c in pixel_working)
        h, w = self.surface.X.shape[:2]
        if not np.isfinite([u, v]).all():
            raise ValueError("expected two finite pixel coordinates")
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError(f"pixel ({u:.0f}, {v:.0f}) outside the {w}x{h} reference image")
        p, snap = snap_surface_pixel(self.surface, (u, v), max_snap_px)
        self.targets[str(name)] = p
        self.selections[str(name)] = (u, v, float(p[2]))            # reported in the node's heartbeat
        return {"name": str(name), "reference_id": self.reference_id, "pixel_working": [u, v],
                "pixel_full": [(u + 0.5) / self.scale - 0.5, (v + 0.5) / self.scale - 0.5], "snap_px": snap,
                "reference_m": [float(c) for c in p]}

    def reference_image(self) -> np.ndarray | None:
        """The current reference image (rectified left, working resolution, BGR) or None."""
        return None if self.tracker is None else getattr(self, "reference_bgr", None)

    def capture_reference(self) -> None:
        """Start collecting a new reference from the next images (clears the current one). With reference_source
        "geometry" nothing is collected from images: the state is ``waiting`` until ``set_reference_geometry``."""
        self.epoch += 1
        self._clear()
        self.state = "collecting_reference" if self.reference_source == "stereo" else "waiting"

    # ------------------------------------------------------------ images
    def _check_size(self, img) -> bool:
        w, h = (int(v) for v in self.calib.image_size)
        return img.shape[:2] == (h, w)

    def add_right(self, img: np.ndarray, stamp: float) -> None:
        self.counters["right_received"] += 1
        if self.state != "collecting_reference":
            return                                        # left-only tracking: right images are not needed
        self.right[float(stamp)] = img
        while len(self.right) > self.rc.right_buffer:
            self.right.pop(min(self.right))

    def _right_for(self, stamp: float):
        k = match_right(self.right, stamp, self.rc.max_pair_skew_s)
        self.last_pair_skew_s = None if k is None else abs(k - stamp)
        return None if k is None else self.right[k]

    def _working(self, rect_bgr: np.ndarray):
        gray = cv2.resize(cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY), self.size, interpolation=cv2.INTER_AREA)
        return gray

    def _mask(self, rect_bgr: np.ndarray) -> np.ndarray:
        m = liver_mask_by_color(rect_bgr, **self.cfg["liver_mask"])
        return cv2.resize(m.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def process_left(self, left: np.ndarray, stamp: float, frame_index: int = -1, *,
                     defer_pose: bool = False) -> list[RigidOutput]:
        """One left image (with its stamp, seconds). Returns the outputs it produced.
        ``defer_pose``: optical flow only, even if a pose is due (a caller catching up on a
        backlog keeps the tracks continuous and computes the pose on a fresh image instead)."""
        self.counters["left_received"] += 1
        stamp = float(stamp)
        if not self._check_size(left):
            self.counters["left_rejected_size"] += 1
            return [self._event(stamp, "image_size_mismatch", f"left image {left.shape[1]}x{left.shape[0]}, calibration "
                                f"{self.calib.image_size[0]}x{self.calib.image_size[1]}")]
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.counters["left_rejected_order"] += 1
            return [self._event(stamp, "out_of_order", f"stamp {stamp:.6f} not after {self.last_stamp:.6f}")]
        gap = None if self.last_stamp is None else stamp - self.last_stamp
        self.last_stamp = stamp
        if self.state == "waiting":
            return []
        if self.state == "collecting_reference":
            return self._collect(left, stamp, gap, frame_index)
        return self._track(left, stamp, gap, frame_index, defer_pose)

    # ------------------------------------------------------------ reference
    def _restart(self, why: str, stamp: float) -> RigidOutput:
        self.counters["reference_restarts"] += 1
        self.ref_pairs, self.ref_skews, self.ref_prev, self.ref_first_gray = [], [], None, None
        return self._event(stamp, "reference_restarted", why)

    def _collect(self, left, stamp, gap, frame_index) -> list[RigidOutput]:
        # Stillness is checked on EVERY left image; a left image without its right image is not
        # averaged but still checked, so lost right images do not restart the collection. A
        # restart needs motion, or no left image at all for longer than max_reference_interval_s.
        out = []
        right = self._right_for(stamp)
        missing = [self._event(stamp, "reference_missing_right", "left image without a right image of the same stamp")]
        if right is None:
            self.counters["reference_missing_right"] += 1
            if not self.ref_pairs:
                return missing
        elif not self._check_size(right):
            return out + [self._restart("right image size does not match the calibration", stamp)]
        if self.ref_pairs and gap is not None and gap > self.rc.max_reference_interval_s:
            out.append(self._restart(f"no image for {gap:.2f} s", stamp))
            if right is None:
                return out + missing
        rect_l = self._rectify_left(left)
        gray = self._working(rect_l)
        if self.ref_prev is not None and self.ref_pairs:
            mask = self.ref_mask
            step = image_motion(self.ref_prev, gray, mask) / self.scale
            drift = image_motion(self.ref_first_gray, gray, mask) / self.scale
            if not (step <= self.rc.max_reference_speed_px and drift <= self.rc.max_reference_drift_px):
                out.append(self._restart(f"liver image moving ({step:.2f} px/frame, {drift:.2f} px in total)", stamp))
        if right is None:
            if self.ref_pairs:                          # (a motion restart above emptied it)
                self.ref_prev = gray
            return out + missing
        if not self.ref_pairs:
            self.ref_mask = cv2.erode(self._mask(rect_l).astype(np.uint8), np.ones((15, 15), np.uint8))
            self.ref_first_gray = gray
        self.ref_prev = gray
        self.ref_pairs.append((left, right, stamp, frame_index))
        self.ref_skews.append(self.last_pair_skew_s or 0.0)
        self.right.pop(min(self.right, key=lambda s: abs(s - stamp)), None)       # one-to-one
        if len(self.ref_pairs) < self.rc.reference_frames:
            out.append(self._event(stamp, "collecting_reference", f"{len(self.ref_pairs)}/{self.rc.reference_frames} still pairs",
                                   level="progress", values={"pair_skew_ms": 1000 * (self.last_pair_skew_s or 0.0)}))
            return out
        return out + self._build(stamp)

    def _build(self, stamp) -> list[RigidOutput]:
        t0 = time.perf_counter()
        pairs = self.ref_pairs
        threads = cv2.getNumThreads()
        if self.rc.build_threads > 0:              # per-point LK results do not depend on the thread count
            cv2.setNumThreads(self.rc.build_threads)
        try:
            # Keep the first left image as the appearance anchor. Only the averaged
            # still pair supplies depth, via subpixel disparity fitted on the working grid.
            rect_l = self._rectify_left(pairs[0][0])
            mask = liver_mask_by_color(rect_l, **self.cfg["liver_mask"])
            L, R = self.rect.rectify(*average_pairs([(a, b) for a, b, _, _ in pairs]))
            surface = ReferenceSurface.from_still_pair(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY),
                                                       mask, self.calib.Q, self.camera, self.d_range,
                                                       window=41 if self.scale < 1 else 21,
                                                       coarse_blur=self.rc.coarse_surface_blur,
                                                       workers=max(1, self.rc.build_threads))
            gray0 = self._working(rect_l)
            mask0 = cv2.resize(mask.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST).astype(bool)
            # a new tracker per reference (no state leaks between references); set_reference raises ValueError when
            # the reference cannot support a pose (the primary tracker checks its learned landmarks), which
            # restarts the collection below
            tracker = self.tracker_factory(self.camera, self.settings)
            info = tracker.set_reference(gray0, mask0, surface, pairs[0][3])
        except ValueError as e:
            return [self._restart(f"reference could not be built: {e}", stamp)]
        finally:
            cv2.setNumThreads(threads)
        try:
            targets = self._reference_targets(mask0, surface)
        except ValueError as e:
            self._clear()
            self.state = "waiting"
            self.counters["reference_restarts"] += 1
            return [self._event(stamp, "reference_failed", f"reference targets refused: {e}", level="error")]
        self.tracker, self.surface, self.targets = tracker, surface, targets
        # the reference image in colour (rectified left, working size), for target selection
        self.reference_bgr = cv2.resize(rect_l, self.size, interpolation=cv2.INTER_AREA)
        self.reference_id, self.next_reference_id = self.next_reference_id, self.next_reference_id + 1
        self.ref_mask_working, self.reference_frames_used = mask0, [p[3] for p in pairs]
        self.state = "lost"                                # ready; no pose yet
        self.ref_pairs, self.right = [], {}
        build_s = time.perf_counter() - t0
        self.reference_info = {"reference_id": self.reference_id, "pairs": len(pairs), "first_stamp": pairs[0][2],
                               "last_stamp": pairs[-1][2], "max_pair_skew_ms": 1000 * max(self.ref_skews or [0.0]), "build_s": build_s, "reference_features": info["with_depth"],
                               "surface_points": int(len(surface.points)), "targets": list(targets)}
        return [self._event(stamp, "reference_ready", f"reference {self.reference_id} from {len(pairs)} pairs "
                            f"({pairs[-1][2] - pairs[0][2]:.2f} s), built in {build_s:.2f} s", level="ok",
                            values=self.reference_info)]

    def set_reference_geometry(self, image: np.ndarray, xyz_m: np.ndarray, valid: np.ndarray | None = None,
                               stamp: float = float("nan"), frame_index: int = -1) -> list[RigidOutput]:
        """Build the reference from ONE raw camera image and the organized point cloud measured with it
        (reference_source "geometry"): ``xyz_m`` (h, w, 3) metres, this camera's optical frame, one point per raw
        pixel of ``image`` (NaN / ``valid`` False = no measurement). The caller guarantees that image and cloud show
        the same still scene from the camera that later supplies the tracking images (not checkable here).

        Checks, each refusing the reference with a ``reference_failed`` event (state ``waiting``; nothing is held):
        the cloud's points must reproject onto their own pixels with the calibration's K1, D1 (RMS <=
        ``max_reprojection_rms_px``: catches wrong intrinsics, resolution or a cloud on another pixel grid); the
        surface must cover at least ``min_mask_coverage`` of the colour mask; the tracker must accept the reference
        (enough landmarks with depth). Then exactly as after a stereo build: undistorted reference image and colour
        mask, targets, a new reference_id, state ``lost`` until the first pose. Passing these checks does NOT make the
        geometry metrically verified (``calibration_status`` is unchanged)."""
        if self.reference_source != "geometry":
            raise ValueError("set_reference_geometry needs reference_source: geometry in the tracking config")
        self.epoch += 1
        self._clear()
        self.state = "waiting"
        t0 = time.perf_counter()
        gc = self.geometry_cfg
        w, h = (int(v) for v in self.calib.image_size)
        try:
            if image.shape[:2] != (h, w) or np.shape(xyz_m) != (h, w, 3):
                raise ValueError(f"image {image.shape[:2][::-1]} / xyz {np.shape(xyz_m)} do not match the calibration's "
                                 f"{w}x{h} image")
            check = xyz_reprojection_error(xyz_m, self.calib.K1, self.calib.D1, valid)
            if check["n"] < 100 or not check["rms_px"] <= gc["max_reprojection_rms_px"]:
                raise ValueError(f"point cloud does not reproject onto its pixels with this calibration (RMS "
                                 f"{check['rms_px']:.3g} px over {check['n']} points, limit {gc['max_reprojection_rms_px']} px)")
            rect = self._rectify_left(image)                 # monocular calibration: undistortion only (R1 = I)
            surface = ReferenceSurface.from_xyz(xyz_m, self.camera, self.calib.K1, self.calib.D1, valid=valid,
                                                max_depth_step_m=gc["max_depth_step_m"])
            mask0 = self._mask(rect)                         # colour mask, as in the stereo build
            coverage = float((np.isfinite(surface.X[..., 2]) & mask0).sum() / max(int(mask0.sum()), 1))
            if not coverage >= gc["min_mask_coverage"]:
                raise ValueError(f"the point cloud covers {coverage:.0%} of the liver mask (minimum "
                                 f"{gc['min_mask_coverage']:.0%})")
            gray0 = self._working(rect)
            tracker = self.tracker_factory(self.camera, self.settings)
            targets = self._reference_targets(mask0, surface)
            info = tracker.set_reference(gray0, mask0, surface, frame_index)
        except ValueError as e:
            self.counters["reference_restarts"] += 1
            return [self._event(stamp, "reference_failed", f"reference geometry refused: {e}", level="error")]
        self.tracker, self.surface, self.targets = tracker, surface, targets
        self.reference_bgr = cv2.resize(rect, self.size, interpolation=cv2.INTER_AREA)
        self.reference_id, self.next_reference_id = self.next_reference_id, self.next_reference_id + 1
        self.ref_mask_working, self.reference_frames_used = mask0, [frame_index]
        self.state = "lost"
        self.last_stamp = None if not np.isfinite(stamp) else float(stamp)
        build_s = time.perf_counter() - t0
        self.reference_info = {"reference_id": self.reference_id, "reference_source": "geometry",
                               "geometry_status": "external organized XYZ: metric accuracy not verified",
                               "xyz_reprojection_rms_px": check["rms_px"], "xyz_reprojection_p95_px": check["p95_px"],
                               "mask_coverage": coverage, "first_stamp": stamp, "last_stamp": stamp, "build_s": build_s,
                               "reference_features": info["with_depth"], "surface_points": int(len(surface.points)),
                               "targets": list(targets)}
        return [self._event(stamp, "reference_ready", f"reference {self.reference_id} from external geometry "
                            f"(reprojection RMS {check['rms_px']:.2f} px, mask coverage {coverage:.0%}), built in "
                            f"{build_s:.2f} s", level="ok", values=self.reference_info)]

    def _reference_targets(self, mask: np.ndarray, surface: ReferenceSurface) -> dict[str, np.ndarray]:
        if self.rc.target_source == "config":
            settings = self.cfg.get("targets")
            if settings is not None:
                if not isinstance(settings, dict):
                    raise ValueError("targets must be a mapping")
                pixels = settings.get("pixels")
                if pixels is not None and not isinstance(pixels, dict):
                    raise ValueError("targets.pixels must map target names to full-resolution coordinates")
                if pixels:
                    return pixel_targets(pixels, surface, self.calib.image_size)
        return default_targets(mask, surface)

    def _rectify_left(self, left: np.ndarray) -> np.ndarray:
        """Left image only (``Rectifier.rectify`` would also remap a right image: ~4 ms wasted)."""
        return cv2.remap(left, *self.rect.map_l, cv2.INTER_LINEAR)

    # ------------------------------------------------------------ tracking
    def _pose_due(self, stamp) -> bool:
        if self.last_pose_attempt is None:
            return True
        if self.rc.pose_every > 0:
            return self.images_since_pose >= self.rc.pose_every
        return stamp - self.last_pose_attempt >= 0.75 / self.rc.pose_rate_hz

    def _track(self, left, stamp, gap, frame_index, defer_pose=False) -> list[RigidOutput]:
        out = []
        if gap is not None and gap > self.rc.lk_gap_reset_s:
            self.counters["input_gaps"] += 1
            self.tracker.drop_tracks()
            out.append(self._event(stamp, "input_gap", f"{gap:.2f} s since the previous processed image: optical-flow tracks dropped"))
        t0 = time.perf_counter()
        rect_l = self._rectify_left(left)
        gray = self._working(rect_l)
        t_pre = time.perf_counter() - t0
        self.images_since_pose += 1
        if defer_pose or not self._pose_due(stamp):
            self.counters["poses_deferred"] += int(defer_pose and self._pose_due(stamp))
            self.tracker.propagate(gray)
            return out
        self.images_since_pose, self.last_pose_attempt = 0, stamp
        t1 = time.perf_counter()
        mask = None
        if self.rc.detection_mask == "full":
            mask = cv2.dilate(self._mask(rect_l).astype(np.uint8), np.ones((15, 15), np.uint8))
        t_mask = time.perf_counter() - t1
        e = self.tracker.process(gray, mask, frame=frame_index, stamp=stamp)
        self.counters["poses_attempted"] += 1
        valid = e.T is not None
        self.state = "tracking" if valid else "lost"
        vals = {k: v for k, v in e.info.items() if isinstance(v, (int, float, str, bool)) and v is not None}
        if "unique_by_source" in e.info:
            vals.update({f"unique_{k}": v for k, v in e.info["unique_by_source"].items()})
        vals.update(preprocess_s=t_pre, mask_s=t_mask, frame_index=frame_index, reason=e.reason,
                    calibration_status=self.calibration_status)
        targets = {}
        if valid:
            self.counters["poses_valid"] += 1
            self.last_valid_stamp = stamp
            R, t = e.T[:3, :3], e.T[:3, 3]
            for n, p in self.targets.items():          # p: reference-time position (fixed); now: absolute position now
                now = R @ p + t
                targets[n] = {"reference": p, "now": now, "displacement": now - p}
            vals["rotation_deg"] = rotation_deg(e.T)
        out.append(RigidOutput("pose", stamp, self.state, self.reference_id, valid, e.T if valid else None, targets,
                               "pose" if valid else e.reason, vals))
        return out

    def _event(self, stamp, kind, message, level="warn", values=None) -> RigidOutput:
        return RigidOutput("event", stamp, self.state, self.reference_id, False, None, {}, message,
                           {"event": kind, "level": level, **(values or {})})
