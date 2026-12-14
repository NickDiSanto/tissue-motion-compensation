"""Dependency-light controller. All coordinates and limits are SI meters.
No robot communication or ground-truth substitution takes place in this module.
"""

import json
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

CV_FROM_AMBF = np.array(
    [[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 0], [0, 0, 0, 1.0]], float
)


def rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8)
    ):
        raise ValueError("Expected a finite homogeneous 4x4 transform")
    if not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(m[:3, :3]), 1.0, atol=1e-5
    ):
        raise ValueError("Transform rotation must be orthonormal with determinant +1")
    return m


def xyz(point):
    a = np.asarray(point, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite coordinates")
    return a


def transform(matrix, point):
    m = rigid(matrix)
    return m[:3, :3] @ xyz(point) + m[:3, 3]


def frame_matrix(pose):
    # SRC measured_cp() returns PyKDL.Frame in the inspected upstream version.
    if hasattr(pose, "M") and hasattr(pose, "p"):
        a = np.eye(4)
        a[:3, :3] = [[pose.M[i, j] for j in range(3)] for i in range(3)]
        a[:3, 3] = [pose.p[i] for i in range(3)]
        return rigid(a)
    return rigid(pose)


@dataclass(frozen=True)
class Target:
    position: object
    stamp: float
    frame: str
    target_id: str
    seq: int
    valid: bool = True
    confidence: float = 1.0
    source: str = "vision"

    @classmethod
    def from_json(cls, data):
        d = json.loads(data) if isinstance(data, str) else data
        if d.get("schema") != "liver_target/v1":
            raise ValueError("Wrong target schema")
        if d.get("units") != "m":
            raise ValueError("Target units must be m")
        stamp = d["stamp"]
        sec = stamp["sec"]
        ns = stamp["nanosec"]
        if (
            type(sec) is not int
            or type(ns) is not int
            or sec < 0
            or not 0 <= ns < 1000000000
        ):
            raise ValueError("Invalid ROS timestamp")
        if sec == 0 and ns == 0:
            raise ValueError("Zero source timestamp is invalid")
        if type(d["seq"]) is not int or d["seq"] < 0:
            raise ValueError("Invalid sequence")
        if type(d["valid"]) is not bool:
            raise ValueError("valid must be boolean")
        if not isinstance(d["target_id"], str) or not d["target_id"]:
            raise ValueError("Missing target identity")
        if d.get("source") not in ("vision", "sim_ground_truth"):
            raise ValueError("Explicit source required")
        c = float(d["confidence"])
        if not np.isfinite(c) or not 0 <= c <= 1:
            raise ValueError("Invalid confidence")
        p = xyz(d["position"]) if d["valid"] else np.zeros(3)
        return cls(
            p,
            sec + ns * 1e-9,
            str(d["frame_id"]),
            d["target_id"],
            d["seq"],
            d["valid"],
            c,
            d["source"],
        )

    def to_json(self):
        sec = math.floor(self.stamp)
        ns = round((self.stamp - sec) * 1e9)
        if ns == 1000000000:
            sec += 1
            ns = 0
        return json.dumps(
            dict(
                schema="liver_target/v1",
                units="m",
                stamp={"sec": sec, "nanosec": ns},
                position=xyz(self.position).tolist(),
                frame_id=self.frame,
                target_id=self.target_id,
                seq=self.seq,
                valid=self.valid,
                confidence=self.confidence,
                source=self.source,
            ),
            allow_nan=False,
        )


@dataclass
class Settings:
    gain: float = 6.0
    max_speed: float = 0.003
    max_step: float = 0.00003
    # Largest distance the rate-limited setpoint may lead the measured tool.
    # Lets a lagging tool reach max_speed while keeping the command near it.
    max_lead: float = 0.0002
    max_age: float = 0.75  # 3.7 Hz / ~0.27 s processing pilot, simulation setting only
    max_pose_age: float = 0.10
    future_tolerance: float = 0.02
    min_confidence: float = 0.8
    reacquire_samples: int = 3
    stability_radius: float = 0.002
    mode: str = "stabilized"  # or continuous after measured timing permits
    jump_limit: float = 0.015
    lower: tuple = (-1.0, -1.0, -1.0)
    upper: tuple = (1.0, 1.0, 1.0)

    def check(self):
        for name in [
            "gain",
            "max_speed",
            "max_step",
            "max_lead",
            "max_age",
            "max_pose_age",
            "stability_radius",
            "jump_limit",
        ]:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError("Invalid " + name)
        if not np.isfinite(self.future_tolerance) or self.future_tolerance < 0:
            raise ValueError("Invalid future tolerance")
        if type(self.reacquire_samples) is not int or self.reacquire_samples < 1:
            raise ValueError("Invalid reacquire count")
        if not 0 <= self.min_confidence <= 1 or self.mode not in (
            "stabilized",
            "continuous",
        ):
            raise ValueError("Invalid supervisor setting")
        if np.any(xyz(self.lower) >= xyz(self.upper)):
            raise ValueError("Invalid workspace")
        if self.max_step > self.max_lead:
            raise ValueError("max_step must not exceed max_lead")


@dataclass
class Decision:
    state: str
    reason: str
    command: object = None
    desired: object = None
    age: float = float("nan")


class Supervisor:
    def __init__(self, settings, offset):
        settings.check()
        self.s = settings
        self.offset = xyz(offset)
        self.state = "REACQUIRE"
        self.fault = None
        self.identity = None
        self.last_seq = -1
        self.last_stamp = -float("inf")
        self.last_position = None
        self.last_packet = None
        self.window = deque(maxlen=settings.reacquire_samples)
        self.setpoint = None  # last FOLLOW command; cleared by any non-FOLLOW decision

    def invalidate(self, reason):
        if self.fault:
            return Decision("FAULT", self.fault)
        self.window.clear()
        self.setpoint = None
        self.state = "HOLD"
        return Decision("HOLD", reason)

    def fail(self, reason):
        if self.fault:
            return Decision("FAULT", self.fault)
        self.fault = reason
        self.window.clear()
        self.setpoint = None
        self.state = "FAULT"
        return Decision("FAULT", reason)

    def inside(self, p):
        return bool(np.all(p >= self.s.lower) and np.all(p <= self.s.upper))

    def step(
        self, target, tool, pose_stamp, now, dt, world_from_input, base_from_world
    ):
        if self.fault:
            return Decision("FAULT", self.fault)
        if not np.isfinite(now) or not 0 < dt <= 0.05:
            return self.invalidate("invalid control timestep")
        try:
            tool = xyz(tool)
            bw = rigid(base_from_world)
        except ValueError:
            return self.fail("invalid robot pose or base transform")
        if (
            not np.isfinite(pose_stamp)
            or not -self.s.future_tolerance <= now - pose_stamp <= self.s.max_pose_age
        ):
            return self.invalidate("stale tool measurement")
        if not self.inside(tool):
            return self.fail("tool outside configured workspace")
        if target is None:
            return self.invalidate("no target")
        if (
            not target.valid
            or not np.isfinite(target.confidence)
            or not self.s.min_confidence <= target.confidence <= 1
        ):
            return self.invalidate("invalid/low confidence target")
        if not np.isfinite(target.stamp):
            return self.invalidate("nonfinite source timestamp")
        age = now - target.stamp
        if not -self.s.future_tolerance <= age <= self.s.max_age:
            d = self.invalidate("stale/future target")
            d.age = age
            return d
        if self.identity is not None and target.target_id != self.identity:
            return self.fail("target identity changed; restart/reselect required")
        try:
            p = transform(bw, transform(world_from_input, target.position))
            desired = p + self.offset
        except (ValueError, TypeError):
            return self.fail("invalid/missing target transform")
        if not self.inside(desired) or not self.inside(p):
            return self.invalidate("target outside configured workspace")
        if target.seq < self.last_seq or target.stamp < self.last_stamp:
            return self.invalidate("out-of-order target")
        if target.seq > self.last_seq and target.stamp == self.last_stamp:
            return self.invalidate("repeated acquisition timestamp")
        if target.seq == self.last_seq and target.stamp != self.last_stamp:
            return self.invalidate("sequence reused with changed timestamp")
        if target.seq == self.last_seq and self.last_packet is not None:
            old = self.last_packet
            if (
                target.frame != old.frame
                or target.source != old.source
                or not np.array_equal(target.position, old.position)
            ):
                return self.fail("sequence reused with modified data")
        new = target.seq > self.last_seq
        if new:
            if (
                self.last_position is not None
                and np.linalg.norm(p - self.last_position) > self.s.jump_limit
            ):
                return self.fail("target discontinuity")
            self.identity = target.target_id
            self.last_seq = target.seq
            self.last_stamp = target.stamp
            self.last_position = p.copy()
            self.last_packet = target
            self.window.append(p.copy())
        was_following = self.state == "FOLLOW"
        if not was_following:
            self.setpoint = None
        if self.state != "FOLLOW" or self.s.mode == "stabilized":
            if len(self.window) < self.s.reacquire_samples:
                self.setpoint = None
                self.state = "REACQUIRE"
                return Decision(
                    self.state,
                    "waiting for distinct valid observations",
                    desired=desired,
                    age=age,
                )
            spread = max(np.linalg.norm(v - self.window[-1]) for v in self.window)
            if spread > self.s.stability_radius:
                self.setpoint = None
                self.state = "HOLD"
                return Decision(
                    "HOLD",
                    "target not stable enough for update",
                    desired=desired,
                    age=age,
                )
        self.state = "FOLLOW"
        # Rate-limit the setpoint, not the gap to the measured tool. Stepping from
        # the measured position lets plant lag eat each step, which capped the
        # modeled tool at about one third of max_speed.
        #
        # Guarantees for every command issued here:
        #   (1) |command - measured tool| <= max_lead
        #   (2) |command - previous command| <= max_step within one uninterrupted
        #       FOLLOW run; the first command of a run is within max_step of the
        #       measured tool (max_step <= max_lead is enforced in Settings.check).
        # (2) follows from (1) because projection onto the lead ball is
        # non-expansive, provided the previous command is still inside the ball.
        # If the tool has moved so that it is not, both cannot hold, so HOLD.
        if self.setpoint is None:
            base = tool.copy()
        else:
            lead = self.setpoint - tool
            if not np.all(np.isfinite(lead)) or float(np.linalg.norm(lead)) > self.s.max_lead + 1e-12:
                return self.invalidate("tool diverged from setpoint")
            base = self.setpoint.copy()
        delta = desired - base
        norm = float(np.linalg.norm(delta))
        step = min(
            self.s.gain * norm * dt, self.s.max_speed * dt, self.s.max_step, norm
        )
        command = base.copy() if norm == 0 else base + delta * (step / norm)
        offset = command - tool
        offset_norm = float(np.linalg.norm(offset))
        if offset_norm > self.s.max_lead:
            command = tool + offset * (self.s.max_lead / offset_norm)
        self.setpoint = command.copy()
        return Decision("FOLLOW", "valid target", command, desired, age)
