"""OFFLINE PROTOTYPE, proposed for team review: step-and-settle around the controller team's KUKA pipeline.

Not wired to ROS or to any robot. It exists to evaluate, with simulated execution and feedback only, how the
controller team's ``kuka_follow.PreviewPipeline`` (unchanged: Supervisor, offset initialization, original/settle
policy, Med14 feedback checks, cell monitor) could drive an executor that plans and executes one discrete move at a
time (MoveIt plan + execute) instead of consuming a 100 Hz stream of ~30 um, 50 ms-expiry displacements.

Why not only bigger steps / longer expiry: the core keeps its setpoint within ``max_lead`` (0.2 mm) of the measured
tool and ``displacement_message`` expires 50 ms after generation, both by design for a streaming servo. A blocking
executor needs (a) a proposal that stays meaningful for one plan, (b) a feasibility answer before any motion is
allowed, (c) an explicit authorization bound to that exact plan and to fresh evidence, (d) completion status, and
(e) fresh feedback and a fresh target before the next move. That is a protocol, not a parameter change.

Handshake (one move at a time; every message names run_id and step seq):

    runner                              executor (e.g. MoveIt)
    kuka_step_proposal/v1   ------->    validate, PLAN ONLY (no motion)
    (valid_for_execution=false)
                            <-------    kuka_step_status/v1 PLANNED (plan_id, planned end, max joint delta)
                                        or REJECTED
    re-check fresh evidence (pipeline FOLLOW with preview this tick, tool not moved, target unchanged,
    plan end == proposal, joint delta bound)
    kuka_step_authorization/v1  --->    execute exactly plan_id if received before expires_at_s and locally enabled
    (motion_authorized=true)    <---    EXECUTING, then SUCCEEDED / FAILED / ABORTED
    kuka_step_abort/v1 at any time ->   stop now (target lost/changed/moved, pipeline FAULT, timeout)
    SETTLING: measured flange at rest for settle_time_s, then the pipeline's own reacquisition before the next proposal.
    kuka_step_supervisor/v1 every tick: heartbeat for the executor's watchdog.

The existing ``liver_displacement/v1`` (always invalid for KUKA) and ``kuka_displacement_preview/v1`` (diagnostic)
outputs are returned unchanged and are never used to command motion.

Every StepPolicy value is a physical or timing limit that the lab must review: there are no defaults.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np

PROPOSAL = "kuka_step_proposal/v1"
AUTHORIZATION = "kuka_step_authorization/v1"
ABORT = "kuka_step_abort/v1"
HEARTBEAT = "kuka_step_supervisor/v1"
STATUS = "kuka_step_status/v1"
STATUSES = ("PLANNED", "REJECTED", "EXECUTING", "SUCCEEDED", "FAILED", "ABORTED")


def _positive(v) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) and v > 0


@dataclass(frozen=True)
class StepPolicy:
    step_limit_m: float              # largest displacement of one executed move
    deadband_m: float                # no move is proposed when the tool is this close to the desired position
    proposal_ttl_s: float            # the executor must report PLANNED/REJECTED before this
    authorization_ttl_s: float       # the executor must start the authorized plan before this
    execution_timeout_s: float       # terminal status (and rest after an abort) must arrive before this
    reference_tolerance_m: float     # measured tool vs proposal reference at authorization (robot must not have moved)
    target_tolerance_m: float        # desired position may move this much before authorization/abort
    endpoint_tolerance_m: float      # planned end (executor FK) vs proposed position
    max_plan_joint_delta_rad: float  # largest joint change in the plan (catches null-space swings of the 7-axis arm)
    settle_radius_m: float           # measured flange "at rest" radius
    settle_time_s: float             # ... for this long
    max_consecutive_failures: int    # then HALT until restart

    @classmethod
    def from_dict(cls, d: dict) -> "StepPolicy":
        names = [f.name for f in fields(cls)]
        if set(d) != set(names):
            raise ValueError(f"step policy needs exactly these reviewed fields: {names}")
        for n in names[:-1]:
            if not _positive(d[n]):
                raise ValueError(f"reviewed positive value required: {n}")
        if type(d["max_consecutive_failures"]) is not int or d["max_consecutive_failures"] < 1:
            raise ValueError("max_consecutive_failures must be a positive integer")
        if d["deadband_m"] >= d["step_limit_m"]:
            raise ValueError("deadband_m must be smaller than step_limit_m")
        return cls(**{n: d[n] for n in names})


def parse_status(data) -> dict:
    s = json.loads(data) if isinstance(data, str) else dict(data)
    if s.get("schema") != STATUS or s.get("status") not in STATUSES:
        raise ValueError("expected kuka_step_status/v1 with a known status")
    if not isinstance(s.get("run_id"), str) or type(s.get("seq")) is not int:
        raise ValueError("status must name run_id and integer seq")
    return s


class StepCycle:
    """One-move-at-a-time coordinator. ``tick`` at the pipeline's control rate; feed executor statuses to
    ``on_status``. Returns the pipeline's own two messages unchanged plus this protocol's outgoing messages."""

    def __init__(self, pipe, policy: StepPolicy):
        self.pipe = pipe
        self.p = policy
        self.run_id = uuid.uuid4().hex
        self.state = "IDLE"
        self.halt_reason = None
        self.seq = -1
        self.active = None           # the current proposal (dict) plus bookkeeping
        self.inbox = []
        self.failures = 0
        self.rest = []               # (stamp, position) of measured flange while settling
        self.deadline = None
        self.events = []             # (now, event, detail) for test/diagnostic replay
        self.completed = 0

    # ------------------------------------------------------------------ inputs
    def on_status(self, data) -> None:
        try:
            self.inbox.append(parse_status(data))
        except Exception as e:  # malformed executor output is ignored, never acted on
            self.events.append((None, "status_malformed", str(e)))

    def tick(self, now: float, dt: float):
        v1, diag = self.pipe.tick(now, dt)
        out = []
        statuses = [s for s in self.inbox if s["run_id"] == self.run_id and self.active is not None
                    and s["seq"] == self.active["seq"]]
        self.inbox = []
        if self.state != "HALTED":
            self._advance(now, diag, statuses, out)
        out.append(dict(schema=HEARTBEAT, run_id=self.run_id, stamp_s=float(now), state=self.state,
                        active_seq=self.active["seq"] if self.active else None, halt_reason=self.halt_reason,
                        pipeline_state=diag["state"]))
        return v1, diag, out

    # ------------------------------------------------------------------ helpers
    def _log(self, now, event, detail=""):
        self.events.append((now, event, detail))

    def _desired(self):
        """Desired tool position in base from the latest target and the PRESERVED initial offset."""
        t, sup = self.pipe.target, self.pipe.sup
        if t is None or sup is None or not t.valid:
            return None
        from liver_tracking.control.core import transform  # the controller team's own transform (loaded with the pipeline)
        return transform(self.pipe.base_from_camera, t.position) + sup.offset

    def _target_problem(self, now):
        t, s = self.pipe.target, self.pipe.settings
        if t is None or not t.valid or not s.min_confidence <= t.confidence <= 1:
            return "target lost or invalid"
        if not -s.future_tolerance <= now - t.stamp <= s.max_age:
            return "target stale"
        if t.target_id != self.active["target_id"]:
            return "target identity changed"
        desired = self._desired()
        if desired is None or np.linalg.norm(desired - self.active["desired"]) > self.p.target_tolerance_m:
            return "target moved"
        return None

    def _message(self, schema, now, **kw):
        return dict(schema=schema, run_id=self.run_id, seq=self.active["seq"], stamp_s=float(now), **kw)

    def _halt(self, now, reason, out):
        if self.active is not None and self.state in ("PROPOSED", "AUTHORIZED", "EXECUTING", "SETTLING"):
            out.append(self._message(ABORT, now, reason=reason))
        self.state, self.halt_reason = "HALTED", reason
        self._log(now, "halt", reason)

    def _fail(self, now, reason, out, abort: bool, settle: bool):
        """A move did not complete: stop it if needed, discard the controller's window, re-measure."""
        self.failures += 1
        self._log(now, "fail", reason)
        self.pipe.interrupt("step cycle: " + reason)
        if self.failures >= self.p.max_consecutive_failures:
            return self._halt(now, f"{self.failures} consecutive step failures (last: {reason})", out)  # sends ABORT
        if abort:
            out.append(self._message(ABORT, now, reason=reason))
        self._enter_settling(now) if settle else self._idle()

    def _idle(self):
        self.state, self.active, self.deadline = "IDLE", None, None

    def _enter_settling(self, now):
        self.state, self.rest, self.deadline = "SETTLING", [], now + self.p.execution_timeout_s

    # ------------------------------------------------------------------ state machine
    def _advance(self, now, diag, statuses, out):
        if diag["state"] == "FAULT":
            return self._halt(now, "pipeline FAULT: " + str(diag["reason"]), out)
        if self.state == "IDLE":
            return self._propose(now, diag, out)
        if self.state == "PROPOSED":
            return self._on_proposed(now, diag, statuses, out)
        if self.state in ("AUTHORIZED", "EXECUTING"):
            return self._on_moving(now, statuses, out)
        if self.state == "SETTLING":
            return self._on_settling(now, out)

    def _propose(self, now, diag, out):
        # Only when the unchanged pipeline itself would emit a preview this tick: FOLLOW, fresh measured
        # feedback, cell checks passed, stable fresh target, workspace and lead checks passed.
        if diag["state"] != "FOLLOW" or not diag["preview_available"]:
            return
        tool = np.asarray(diag["reference_position_m"], float)
        desired = self._desired()
        if desired is None:
            return
        residual = desired - tool
        n = float(np.linalg.norm(residual))
        if n <= self.p.deadband_m:
            return
        delta = residual * min(1.0, self.p.step_limit_m / n)
        end = tool + delta
        if not (self.pipe.sup.inside(tool) and self.pipe.sup.inside(end)):
            return
        self.seq += 1
        t = self.pipe.target
        self.active = dict(seq=self.seq, reference=tool, desired=desired, end=end, target_id=t.target_id,
                           expires=now + self.p.proposal_ttl_s)
        out.append(self._message(
            PROPOSAL, now, frame_id=self.pipe.c["base_frame"], units="m", reference_position_m=tool.tolist(),
            displacement_m=delta.tolist(), proposed_position_m=end.tolist(), pose_stamp_s=diag["pose_stamp_s"],
            target_id=t.target_id, target_seq=t.seq, expires_at_s=self.active["expires"], orientation="hold_measured",
            valid_for_execution=False, motion_authorized=False, requires_executor_feasibility=True))
        self.state = "PROPOSED"
        self._log(now, "propose", f"seq={self.seq} |d|={np.linalg.norm(delta)*1e3:.2f}mm residual={n*1e3:.2f}mm")

    def _on_proposed(self, now, diag, statuses, out):
        a = self.active
        for s in statuses:
            if s["status"] == "REJECTED":
                return self._fail(now, "executor rejected plan: " + str(s.get("reason")), out, abort=False, settle=False)
            if s["status"] == "PLANNED":
                problem = self._plan_problem(now, diag, s)
                if problem:
                    return self._fail(now, "not authorized: " + problem, out, abort=True, settle=False)
                expires = now + self.p.authorization_ttl_s
                out.append(self._message(AUTHORIZATION, now, plan_id=s["plan_id"], expires_at_s=expires,
                                         proposed_position_m=a["end"].tolist(), motion_authorized=True))
                a["plan_id"], a["auth_expires"] = s["plan_id"], expires
                # The executor now owns motion; restart the controller's setpoint/window from fresh evidence.
                self.pipe.interrupt("step cycle: executor owns motion")
                self.state = "AUTHORIZED"
                self._log(now, "authorize", f"seq={a['seq']}")
                return
            return self._fail(now, f"unexpected status {s['status']} before authorization", out, abort=True, settle=True)
        if now > a["expires"]:
            return self._fail(now, "proposal expired without a plan", out, abort=True, settle=False)

    def _plan_problem(self, now, diag, s):
        a, p = self.active, self.p
        if now > a["expires"]:
            return "proposal expired"
        if diag["state"] != "FOLLOW" or not diag["preview_available"]:
            return "pipeline not following with fresh evidence: " + str(diag["reason"])
        tool = np.asarray(diag["reference_position_m"], float)
        if np.linalg.norm(tool - a["reference"]) > p.reference_tolerance_m:
            return "measured tool moved since proposal"
        if self._target_problem(now):
            return self._target_problem(now)
        if not isinstance(s.get("plan_id"), str) or not s["plan_id"]:
            return "plan_id missing"
        try:
            end = np.asarray(s.get("planned_end_position_m"), float)
            jd = float(s.get("max_joint_delta_rad"))
        except (TypeError, ValueError):
            return "plan endpoint or joint delta missing"
        if end.shape != (3,) or not np.isfinite(end).all() or np.linalg.norm(end - a["end"]) > p.endpoint_tolerance_m:
            return "planned end differs from proposal"
        if not math.isfinite(jd) or jd < 0 or jd > p.max_plan_joint_delta_rad:
            return "plan joint change exceeds reviewed bound"
        return None

    def _on_moving(self, now, statuses, out):
        a = self.active
        for s in statuses:
            if s["status"] == "EXECUTING" and self.state == "AUTHORIZED":
                if s.get("plan_id") != a["plan_id"]:
                    return self._fail(now, "executor started a different plan", out, abort=True, settle=True)
                self.state, self.deadline = "EXECUTING", now + self.p.execution_timeout_s
                self._log(now, "executing", f"seq={a['seq']}")
            elif s["status"] == "SUCCEEDED":
                self.failures, self.completed = 0, self.completed + 1
                self._log(now, "succeeded", f"seq={a['seq']}")
                return self._enter_settling(now)
            elif s["status"] in ("FAILED", "ABORTED"):
                return self._fail(now, f"execution {s['status'].lower()}: {s.get('reason')}", out, abort=False, settle=True)
        if self.state == "AUTHORIZED" and now > a["auth_expires"]:
            return self._fail(now, "authorized plan not started before expiry", out, abort=True, settle=True)
        if self.state == "EXECUTING" and now > self.deadline:
            return self._fail(now, "execution timeout", out, abort=True, settle=True)
        problem = self._target_problem(now)
        if problem:
            return self._fail(now, problem + " during motion", out, abort=True, settle=True)

    def _on_settling(self, now, out):
        try:
            pose, stamp = self.pipe.adapter.measured()   # the controller's own checked feedback path
        except Exception as e:
            return self._halt(now, "feedback rejected while settling: " + str(e), out)
        pos = np.asarray(pose, float)[:3, 3]
        if not self.rest or stamp > self.rest[-1][0]:
            self.rest.append((stamp, pos))
        newest = self.rest[-1][1]
        while self.rest and np.linalg.norm(self.rest[0][1] - newest) > self.p.settle_radius_m:
            self.rest.pop(0)
        if self.rest and self.rest[-1][0] - self.rest[0][0] >= self.p.settle_time_s:
            self._log(now, "settled", f"seq={self.active['seq']}")
            return self._idle()
        if now > self.deadline:
            return self._halt(now, "robot did not come to rest", out)
