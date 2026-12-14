"""Perception -> tool-targeting controller bridge (no ROS; the node is liver_tracking_ros/target_bridge.py).

Turns the output of ONE perception estimator, chosen before the run, into absolute target
positions in the controller's ``liver_target/v1`` JSON schema:

  estimator "icp"   (/liver_perception/status):        p_now = p_ref + t_filtered
  estimator "rigid" (/liver_rigid_research/pose+status): p_now = R @ p_ref + t

Targets are defined HERE, once, by an anchor: the target's position in the rectified left
camera frame at the moment the bridge is ARMED. Arming uses the newest fresh valid
observation (pose T_arm, reference id); the bridge stores p_ref = T_arm^-1 p_arm and from then
on publishes p_now for every valid observation of that same reference. Both estimators thus
follow the anatomical point that was at p_arm when armed; neither estimator's own target
choice is assumed to match the other's.

Rules (each is a test in tests/test_target_bridge.py):
- Every message carries the acquisition (image) stamp of the observation it came from; an
  estimate is never re-stamped or re-sent.
- Observations not newer than the last one (duplicates, reordering), older than
  ``max_age_s`` (e.g. a startup backlog), from the future or with an implausible clock
  offset are dropped, never forwarded.
- An invalid observation while armed gives one ``valid: false`` message (the controller holds).
- A different ``reference_id`` (reset or recapture in perception) DISARMS the bridge (one
  ``valid: false`` message per target); publishing resumes only after a deliberate re-arm,
  which issues a new ``target_id``, so the controller cannot continue with an old offset.
- ``confidence`` is a BINARY validity encoding (1.0 valid, 0.0 invalid), not a calibrated
  probability: the controller's ``min_confidence`` threshold then only tests validity.
- Output frame ``left_optical`` (the unrectified left camera, OpenCV axes): p_left = R1^T p_rect
  with R1 from the calibration (p_rect = R1 @ p_left, ``liver_tracking.geometry.calibration``).
  ``stereo_rect_left_optical`` publishes the rectified point unchanged. No camera-to-robot
  transform is applied here: that is the controller's job.
- Calibration identity (``calibration_id``, ``liver_tracking.geometry.calibration.calibration_id``): the
  estimator reports the id of the calibration it loaded in every status record. A record with a
  DIFFERENT id than the bridge's is never forwarded: the bridge disarms (one ``valid: false``) and
  refuses to arm until the estimator reports the bridge's id again, because the bridge's R1 would
  rotate the estimator's points into a wrong frame. An estimator that reports no id (an older node)
  is accepted, and ``calibration_check`` says "unverified".
- One or more targets (one per instrument): a one-instrument session configures one target,
  never a dummy second one. ``require_selection`` (opt-in, rigid estimator): arming is refused
  unless every ``anchor_from_target`` target was SELECTED by the operator on the current
  reference (the tracker reports its selections), so a tracking config's default
  ``targets.pixels`` can never be armed by mistake on a live camera.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from liver_tracking.targeting.revisions import SelectionRevision

SCHEMA = "liver_target/v1"
ESTIMATORS = ("icp", "rigid")
FRAMES = ("left_optical", "stereo_rect_left_optical")
RECT = "stereo_rect_left_optical"
REFERENCE_EVENTS = ("reset", "capture_requested", "reference_captured", "reference_ready", "reference_failed", "no_reference")


@dataclass
class Observation:
    """One estimator output: pose and status of the SAME image (same stamp, same reference)."""
    stamp_ns: int
    reference_id: str | None
    valid: bool
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))   # m, rectified left camera frame
    reason: str = ""
    values: dict = field(default_factory=dict)                    # the status record (strings)

    def apply(self, p: np.ndarray) -> np.ndarray:
        return self.R @ p + self.t

    def invert(self, p: np.ndarray) -> np.ndarray:
        return self.R.T @ (p - self.t)


def _ref(values: dict) -> str | None:
    r = values.get("reference_id")
    return None if r in (None, "", "None") else str(r)


def observation_from_icp_status(stamp_ns: int, values: dict[str, str], use: str = "filtered") -> Observation | None:
    """Production status record -> Observation (None for anything but an estimate)."""
    if values.get("event") != "estimate":
        return None
    valid = values.get("valid") == "True"
    obs = Observation(int(stamp_ns), _ref(values), valid, reason=values.get("status", ""), values=dict(values))
    if valid:
        keys = ("tx_filtered_mm", "ty_filtered_mm", "tz_filtered_mm") if use == "filtered" else ("tx_mm", "ty_mm", "tz_mm")
        try:
            obs.t = np.array([float(values[k]) for k in keys]) / 1000.0
        except (KeyError, ValueError):
            obs.valid, obs.reason = False, "translation missing from status"
    return obs


def observation_from_rigid(stamp_ns: int, values: dict[str, str], pose: tuple | None) -> Observation | None:
    """Rigid-tracker status record (+ the pose published for the same stamp) -> Observation.
    pose: (R 3x3, t 3) or None; a valid status without its pose is not usable."""
    if values.get("event") != "pose":
        return None
    valid = values.get("valid") == "True"
    obs = Observation(int(stamp_ns), _ref(values), valid, reason=values.get("message", "") or "", values=dict(values))
    if valid:
        if pose is None:
            return None                       # wait for the pose (the caller matches by stamp)
        obs.R, obs.t = np.asarray(pose[0], float), np.asarray(pose[1], float)
    return obs


def quaternion_to_rotation(x: float, y: float, z: float, w: float) -> np.ndarray:
    q = np.array([x, y, z, w], float)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class StampMatcher:
    """Pairs the rigid tracker's pose and status messages by identical header stamp (they are
    published separately for one image, in either arrival order). Bounded."""

    def __init__(self, keep: int = 64):
        self.keep, self.poses, self.statuses = keep, {}, {}

    def _trim(self, d: dict) -> None:
        while len(d) > self.keep:
            d.pop(min(d))

    def add_pose(self, stamp_ns: int, pose) -> tuple | None:
        if stamp_ns in self.statuses:
            return self.statuses.pop(stamp_ns), pose
        self.poses[stamp_ns] = pose
        self._trim(self.poses)
        return None

    def add_status(self, stamp_ns: int, values: dict) -> tuple | None:
        if values.get("event") != "pose":
            return None
        if values.get("valid") != "True":
            return values, None                    # an invalid result has no pose
        if stamp_ns in self.poses:
            return values, self.poses.pop(stamp_ns)
        self.statuses[stamp_ns] = values
        self._trim(self.statuses)
        return None


@dataclass
class TargetSpec:
    name: str
    topic: str = "/liver_tracking/target"
    anchor: np.ndarray | None = None               # rectified frame, position at arming
    anchor_from_target: str | None = None          # or: the estimator's own published target_<name> at arming


@dataclass
class Message:
    topic: str
    data: str                                       # liver_target/v1 JSON


class TargetBridge:
    def __init__(self, estimator: str, R1: np.ndarray, targets: list[TargetSpec], *, output_frame: str = "left_optical",
                 max_age_s: float = 0.5, future_tolerance_s: float = 0.02, max_clock_offset_s: float = 10.0,
                 require_selection: bool = False, calibration_id: str | None = None,
                 require_selection_revision: bool = False):
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")
        if output_frame not in FRAMES:
            raise ValueError(f"output_frame must be one of {FRAMES}")
        R1 = np.asarray(R1, float)
        if R1.shape != (3, 3) or not np.allclose(R1.T @ R1, np.eye(3), atol=1e-6) or np.linalg.det(R1) < 0:
            raise ValueError("R1 must be a rotation")
        names = [t.name for t in targets]
        if not targets or len(set(names)) != len(names):
            raise ValueError("targets need unique names")
        if require_selection and estimator != "rigid":
            raise ValueError("require_selection needs the rigid estimator (the only one with operator selections)")
        self.estimator, self.R1, self.frame = estimator, R1, output_frame
        # None: no check (offline tools that build the bridge from the tracker's own calibration object)
        self.calibration_id = calibration_id
        self.calibration_check = "not checked" if calibration_id is None else "unverified: no estimator record yet"
        self.require_selection = bool(require_selection)
        self.require_selection_revision = bool(require_selection_revision or require_selection)
        self.selection_revision: SelectionRevision | None = None
        self.recovery_stamp_ns = None
        self.targets = {t.name: t for t in targets}
        self.max_age_s, self.future_s, self.max_clock_s = max_age_s, future_tolerance_s, max_clock_offset_s
        self.state, self.reason = "disarmed", "not armed"
        self.reference_id = None
        self.p_ref: dict[str, np.ndarray] = {}
        self.target_ids: dict[str, str] = {}
        self.arm_count, self.seq = 0, 0
        self.last_stamp_ns = None
        self.latest_fresh_valid: tuple[Observation, float] | None = None     # (obs, receipt time)
        self.counters = {k: 0 for k in ("received", "forwarded_valid", "forwarded_invalid", "dropped_out_of_order",
                                        "dropped_stale", "dropped_future", "dropped_clock", "disarmed_reference_change",
                                        "dropped_calibration_mismatch")}

    # ------------------------------------------------------------ anchors and arming
    def set_anchor(self, name: str, point, frame: str = RECT) -> None:
        if self.state == "armed":
            raise ValueError("disarm before changing a target")
        if frame not in FRAMES:
            raise ValueError(f"anchor frame must be one of {FRAMES}")
        p = np.asarray(point, float)
        if p.shape != (3,) or not np.isfinite(p).all() or p[2] <= 0:
            raise ValueError("anchor must be a finite point in front of the camera")
        self.targets[name].anchor = self.R1 @ p if frame == "left_optical" else p      # stored rectified
        self.targets[name].anchor_from_target = None

    def arm(self, now_s: float) -> tuple[bool, str, list[Message]]:
        """Arm on the newest fresh valid observation: fixes the reference, p_ref of every target,
        new target ids, and publishes the first message (p_now = p_arm) with that observation's stamp."""
        if self.calibration_check.startswith("MISMATCH"):
            return False, self.calibration_check, []
        if self.latest_fresh_valid is None:
            return False, "no valid observation received yet", []
        obs, _ = self.latest_fresh_valid
        age = now_s - obs.stamp_ns * 1e-9
        if age < -self.future_s:
            return False, "newest valid observation is ahead of the bridge clock", []
        if age > self.max_age_s:
            return False, f"newest valid observation is {age:.2f} s old (> {self.max_age_s} s)", []
        p_ref = {}
        for name, spec in self.targets.items():
            if spec.anchor_from_target and self.require_selection and (
                    self.selection_revision is None or spec.anchor_from_target not in self.selection_revision.names):
                return False, (f"target '{spec.anchor_from_target}' was not selected on reference {obs.reference_id} "
                               "(require_selection: select it in the target selector first)"), []
            if spec.anchor_from_target:
                try:
                    p_arm = np.array([float(obs.values[f"target_{spec.anchor_from_target}_{a}_m"]) for a in "xyz"])
                except (KeyError, ValueError):
                    return False, f"the estimator publishes no target '{spec.anchor_from_target}'", []
            elif spec.anchor is not None:
                p_arm = spec.anchor
            else:
                return False, f"target '{name}' has no anchor", []
            p_ref[name] = obs.invert(p_arm)        # R^T (p_arm - t): the reference-time point that is at p_arm now
        self.arm_count += 1
        self.p_ref, self.reference_id, self.state, self.reason = p_ref, obs.reference_id, "armed", "armed"
        self.target_ids = {n: f"{n}/ref{obs.reference_id}/arm{self.arm_count}" for n in self.targets}
        return True, f"armed on reference {obs.reference_id} (image stamp {obs.stamp_ns * 1e-9:.3f})", self._messages(obs)

    def disarm(self, reason: str, stamp_ns: int | None = None) -> list[Message]:
        """Stop publishing; one valid:false message per target (if armed) so the controller holds now."""
        # an invalid message is not a measurement: it reuses the newest stamp (never a new one)
        stamp_ns = stamp_ns if stamp_ns is not None else self.last_stamp_ns
        out = self._messages(None, stamp_ns) if (self.state == "armed" and stamp_ns is not None) else []
        self.state, self.reason, self.p_ref = "disarmed", reason, {}
        return out

    # ------------------------------------------------------------ observations
    def _calibration_ok(self, values: dict) -> bool:
        """Compare the record's ``calibration_id`` with the bridge's (see the module docstring)."""
        theirs = values.get("calibration_id")
        if self.calibration_id is None:
            return True
        if theirs is None:
            if not self.calibration_check.startswith("verified"):
                self.calibration_check = "unverified: the estimator reports no calibration_id"
            return True
        if str(theirs) == self.calibration_id:
            self.calibration_check = f"verified: {self.calibration_id}"
            return True
        self.calibration_check = (f"MISMATCH: estimator calibration {theirs}, bridge calibration {self.calibration_id} "
                                  "(start both with the same tracking_config)")
        return False

    def _calibration_mismatch(self, stamp_ns: int | None) -> list[Message]:
        self.counters["dropped_calibration_mismatch"] += 1
        self.latest_fresh_valid = None                 # never arm on an estimate made with another calibration
        if self.state == "armed":
            return self.disarm(self.calibration_check, stamp_ns)
        self.reason = self.calibration_check
        return []

    def perception_event(self, values: dict, stamp_ns: int | None = None) -> list[Message]:
        """Any other status record of the selected estimator (reset, capture, reference events,
        heartbeats): while armed, a reset / capture / new reference, or a record whose
        reference_id differs from the armed one, disarms (a tracker that was reset publishes no
        estimates, so waiting for one would leave the bridge armed on a reference that is gone)."""
        event = values.get("event", "")
        if self.require_selection_revision:
            accepted, out = self._check_selection_revision(values)
            if not accepted:
                return out
            if not self._calibration_ok(values):
                return out + self._calibration_mismatch(None)
            if event in ("input_gap", "internal_error") or (event == "heartbeat" and values.get("state") == "stale"):
                if stamp_ns is not None and (self.last_stamp_ns is None or stamp_ns >= self.last_stamp_ns):
                    self.latest_fresh_valid = None
                    # A gap event can precede a fresh accepted pose on the same image.
                    watermark = stamp_ns + int(event != "input_gap")
                    self.recovery_stamp_ns = max(self.recovery_stamp_ns or 0, watermark)
            return out
        if not self._calibration_ok(values):
            return self._calibration_mismatch(None)
        changed = event in REFERENCE_EVENTS or ("reference_id" in values and self.latest_fresh_valid is not None
                                                and _ref(values) != self.latest_fresh_valid[0].reference_id)
        if changed:
            self.latest_fresh_valid = None             # never arm on an estimate of a reference that is gone
        if self.state != "armed":
            return []
        if event in REFERENCE_EVENTS or ("reference_id" in values and _ref(values) != self.reference_id):
            self.counters["disarmed_reference_change"] += 1
            return self.disarm(f"perception {event or 'status'}: reference {self.reference_id} -> {_ref(values)}; re-arm")
        return []

    def _check_selection_revision(self, values: dict) -> tuple[bool, list[Message]]:
        """Advance the current revision, or refuse an observation from an older snapshot."""
        version = SelectionRevision.from_values(values)
        current = self.selection_revision
        if version is not None and current is not None and version.order < current.order:
            return False, []
        if (version is None or version.reference_id != _ref(values)
                or (current is not None and version.order == current.order and version != current)
                or (current is not None and version.generation == current.generation
                    and version.reference_id != current.reference_id)):
            self.latest_fresh_valid = None
            return False, self.disarm("inconsistent tracker selection metadata; re-arm")
        if current != version:
            self.selection_revision = version
            self.latest_fresh_valid = None
            self.recovery_stamp_ns = None
            reason = "perception selection or reference changed; re-arm"
            return True, self.disarm(reason) if self.state == "armed" else []
        return True, []

    def prepare_pose_status(self, values: dict) -> list[Message]:
        """Apply a revision barrier immediately, even if the pose transport is delayed."""
        if not self.require_selection_revision:
            return []
        _, messages = self._check_selection_revision(values)
        return messages

    def update(self, obs: Observation, now_s: float) -> list[Message]:
        messages = []
        if self.require_selection_revision:
            # Some callers construct Observation directly. Check the same contract
            # here as on the ROS status path, before matching can revive old data.
            accepted, messages = self._check_selection_revision(obs.values)
            if not accepted or self.selection_revision.reference_id is None:
                return messages
            if self.recovery_stamp_ns is not None and obs.stamp_ns < self.recovery_stamp_ns:
                return messages
        self.counters["received"] += 1
        age = now_s - obs.stamp_ns * 1e-9
        if self.last_stamp_ns is not None and obs.stamp_ns <= self.last_stamp_ns:
            self.counters["dropped_out_of_order"] += 1
            return messages
        if abs(age) > self.max_clock_s:
            self.counters["dropped_clock"] += 1
            self.reason = f"clock mismatch: observation stamp {age:+.1f} s from this node's clock"
            return messages
        if age < -self.future_s:
            self.counters["dropped_future"] += 1
            return messages
        self.last_stamp_ns = obs.stamp_ns
        if not self._calibration_ok(obs.values):
            return messages + self._calibration_mismatch(obs.stamp_ns)
        if not obs.valid:
            self.latest_fresh_valid = None
        if age > self.max_age_s:
            self.counters["dropped_stale"] += 1
            return messages
        if obs.valid:
            self.latest_fresh_valid = (obs, now_s)
        if self.state != "armed":
            return messages
        if obs.reference_id != self.reference_id:
            self.counters["disarmed_reference_change"] += 1
            return self.disarm(f"perception reference changed ({self.reference_id} -> {obs.reference_id}): re-arm",
                               obs.stamp_ns)
        return self._messages(obs if obs.valid else None, obs.stamp_ns)

    def _messages(self, obs: Observation | None, stamp_ns: int | None = None) -> list[Message]:
        """valid (obs given): p_now of each target; invalid: valid:false with the given stamp."""
        stamp_ns = obs.stamp_ns if obs is not None else stamp_ns
        out = []
        for name, spec in self.targets.items():
            if obs is not None:
                p = obs.apply(self.p_ref[name])     # R p_ref + t: absolute position now, rectified left frame
                if self.frame == "left_optical":
                    p = self.R1.T @ p                 # rectified -> unrectified left camera frame (p_rect = R1 p_left)
                position, valid = [float(v) for v in p], True
                self.counters["forwarded_valid"] += 1
            else:
                position, valid = [0.0, 0.0, 0.0], False
                self.counters["forwarded_invalid"] += 1
            sec, nsec = divmod(int(stamp_ns), 1_000_000_000)
            out.append(Message(spec.topic, json.dumps({
                "schema": SCHEMA, "units": "m", "stamp": {"sec": int(sec), "nanosec": int(nsec)}, "position": position,
                "frame_id": self.frame, "target_id": self.target_ids.get(name, name), "seq": self.seq, "valid": valid,
                "confidence": 1.0 if valid else 0.0, "source": "vision"}, allow_nan=False)))
            self.seq += 1
        return out

    def status(self, now_s: float) -> dict:
        last = self.latest_fresh_valid
        return {"state": self.state, "reason": self.reason, "estimator": self.estimator, "output_frame": self.frame,
                "calibration_id": self.calibration_id or "", "calibration_check": self.calibration_check,
                "reference_id": self.reference_id, "target_ids": ",".join(self.target_ids.values()),
                "targets": ",".join(self.targets), "require_selection": self.require_selection,
                "selected": ",".join(sorted(self.selection_revision.names)) if self.selection_revision else "",
                "newest_valid_age_s": (now_s - last[0].stamp_ns * 1e-9) if last else float("nan"), **self.counters}
