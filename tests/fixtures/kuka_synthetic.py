"""SYNTHETIC fixtures for the KUKA integration utilities: invented geometry, joint names, joint values, cell
evidence, executor and robot. None of these values describes the lab's KUKA, its driver or its safety system,
and none may be copied into a lab configuration.
"""

from __future__ import annotations

import json
import math

import numpy as np

from liver_tracking.platforms.kuka import kuka_follow
from liver_tracking.platforms.kuka.state_adapter import CONTROLLER, MODEL, AdapterConfig, StateAdapter
from liver_tracking.platforms.kuka.step_cycle import ABORT, AUTHORIZATION, PROPOSAL, STATUS

KF = kuka_follow

SYNTH_JOINTS = [f"synthetic_joint_{i}" for i in range(1, 8)]
SYNTH_Q = [0.1, -0.2, 0.3, -1.2, 0.05, 0.6, -0.1]
CAMERA_FRAME = "left_optical"
TARGET_ID = "tool_1/ref_0/arm_1"


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def quat_xyzw(r):
    """3x3 rotation -> (x, y, z, w) via the symmetric 4x4 eigenproblem (valid for any rotation)."""
    k = np.array([[r[0, 0] - r[1, 1] - r[2, 2], r[1, 0] + r[0, 1], r[2, 0] + r[0, 2], r[2, 1] - r[1, 2]],
                  [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], r[2, 1] + r[1, 2], r[0, 2] - r[2, 0]],
                  [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]) / 3
    q = np.linalg.eigh(k)[1][:, -1]
    return tuple(float(v) for v in q)


BASE_FROM_CAMERA = np.eye(4)
BASE_FROM_CAMERA[:3, :3] = rot("z", 30) @ rot("x", 160)
BASE_FROM_CAMERA[:3, 3] = [0.55, -0.10, 0.62]
FLANGE_FROM_TOOL = np.eye(4)
FLANGE_FROM_TOOL[:3, 3] = [0.0, 0.0, 0.12]
FLANGE_R = rot("y", 180) @ rot("z", 15)            # fixed flange orientation (orientation is held)
TARGET_CAM = np.array([0.01, 0.02, 0.30])          # initial target in the camera frame
INITIAL_OFFSET = np.array([0.003, -0.002, 0.004])  # tool - target at start (base frame)


def target_base(cam):
    return BASE_FROM_CAMERA[:3, :3] @ cam + BASE_FROM_CAMERA[:3, 3]


START_TOOL = target_base(TARGET_CAM) + INITIAL_OFFSET

ADAPTER = dict(driver_joint_names=SYNTH_JOINTS, joint_position_units="rad", base_frame="synthetic_base",
               flange_frame="synthetic_flange", tool_or_mount_id="synthetic_tool", clock_id="synthetic_ros_clock",
               safety_config_id="synthetic_safety_config", max_stamp_skew_s=0.0)


def cell_evidence(stamp, **override):
    """SYNTHETIC interlock evidence for offline tests only."""
    e = dict(model=MODEL, controller=CONTROLLER, safety_config_id="synthetic_safety_config", tool_id="synthetic_tool",
             clock_id="synthetic_ros_clock", acquired_s=stamp, guard_closed=True, estop_clear=True,
             safety_link_ok=True, protective_stop_clear=True, space_monitor_ok=True, speed_monitor_ok=True,
             separation_lower_m=1.0, kuka_stopping_travel_upper_m=0.1, psm_stopping_travel_upper_m=0.0)
    e.update(override)
    return e


def runner_config(policy="original"):
    """A SYNTHETIC kuka_follow configuration (all fields filled, as the runner demands)."""
    ws = 0.10
    settings = dict(gain=6.0, max_speed=0.003, max_step=3e-5, max_lead=2e-4, max_age=0.75, max_pose_age=0.1,
                    future_tolerance=0.02, min_confidence=0.8, reacquire_samples=3, stability_radius=0.002,
                    mode="stabilized", jump_limit=0.015,
                    lower=(START_TOOL - ws).tolist(), upper=(START_TOOL + ws).tolist())
    return dict(feedback_topic="/synthetic/kuka_state", target_topic="/liver_tracking/target",
                camera_frame=CAMERA_FRAME, base_frame="synthetic_base", clock_id="synthetic_ros_clock",
                interface="synthetic", tool_id="synthetic_tool", safety_config_id="synthetic_safety_config",
                limits_source="synthetic test fixture", calibration_reference="synthetic",
                calibration_confirmed=True, camera_to_base_m=BASE_FROM_CAMERA.tolist(),
                flange_from_tool_m=FLANGE_FROM_TOOL.tolist(), joint_lower_rad=[-3.0] * 7, joint_upper_rad=[3.0] * 7,
                max_state_age_s=0.1, registration_margin_m=0.05, control_hz=100.0, max_initial_offset_m=0.05,
                max_allowed_tracking_error_m=0.04, policy=policy, settings=settings)


STEP_POLICY = dict(step_limit_m=0.002, deadband_m=0.0005, proposal_ttl_s=1.0, authorization_ttl_s=0.3,
                   execution_timeout_s=3.0, reference_tolerance_m=0.0002, target_tolerance_m=0.002,
                   endpoint_tolerance_m=0.0002, max_plan_joint_delta_rad=0.2, settle_radius_m=0.0001,
                   settle_time_s=0.2, max_consecutive_failures=3)


def target_json(cam, stamp, seq, valid=True, target_id=TARGET_ID):
    sec = int(stamp)
    return json.dumps(dict(schema="liver_target/v1", units="m", stamp=dict(sec=sec, nanosec=int(round((stamp - sec) * 1e9)) % 1000000000),
                           position=list(map(float, cam)), frame_id=CAMERA_FRAME, target_id=target_id, seq=seq,
                           valid=valid, confidence=1.0 if valid else 0.0, source="vision"))


class SimRobot:
    """SYNTHETIC tool-carrying arm: straight-line moves at a fixed speed, orientation held."""

    def __init__(self, tool):
        self.tool = np.asarray(tool, float).copy()
        self.goal = None
        self.speed = None

    def move(self, goal, speed):
        self.goal, self.speed = np.asarray(goal, float).copy(), speed

    def stop(self):
        self.goal = None

    def advance(self, dt):
        if self.goal is None:
            return False
        d = self.goal - self.tool
        n = float(np.linalg.norm(d))
        if n <= self.speed * dt:
            self.tool, self.goal = self.goal.copy(), None
            return True        # arrived this tick
        self.tool = self.tool + d * (self.speed * dt / n)
        return False

    def flange(self):
        m = np.eye(4)
        m[:3, :3] = FLANGE_R
        m[:3, 3] = self.tool
        return m @ np.linalg.inv(FLANGE_FROM_TOOL)


class SimExecutor:
    """SYNTHETIC executor following the proposed handshake. It records every motion start, so tests can check
    that motion only ever follows a matching, unexpired authorization."""

    def __init__(self, robot, plan_delay=0.2, speed=0.005, mode="ok", endpoint_error=0.0, joint_delta=0.05,
                 respond=True, early_success=False):
        self.robot, self.plan_delay, self.speed = robot, plan_delay, speed
        self.mode, self.endpoint_error, self.joint_delta, self.respond = mode, endpoint_error, joint_delta, respond
        self.early_success = early_success   # reports SUCCEEDED while the arm is still moving
        self.pending = []          # (due_time, status dict)
        self.plans = {}            # seq -> proposal
        self.executing = None
        self.starts = []           # (now, seq, authorization)
        self.aborts = 0

    def status(self, msg, status, **kw):
        return dict(schema=STATUS, run_id=msg["run_id"], seq=msg["seq"], status=status, **kw)

    def receive(self, msg, now):
        if msg["schema"] == PROPOSAL and self.respond:
            assert msg["valid_for_execution"] is False and msg["motion_authorized"] is False
            self.plans[msg["seq"]] = msg
            if self.mode == "reject":
                self.pending.append((now + self.plan_delay, self.status(msg, "REJECTED", reason="no plan")))
            else:
                end = np.asarray(msg["proposed_position_m"]) + [self.endpoint_error, 0, 0]
                self.pending.append((now + self.plan_delay, self.status(
                    msg, "PLANNED", plan_id=f"plan-{msg['seq']}", planned_end_position_m=end.tolist(),
                    max_joint_delta_rad=self.joint_delta)))
        elif msg["schema"] == AUTHORIZATION:
            p = self.plans.get(msg["seq"])
            if p is None or now > msg["expires_at_s"] or msg["plan_id"] != f"plan-{msg['seq']}":
                return
            self.starts.append((now, msg["seq"], msg))
            self.executing = msg
            self.robot.move(p["proposed_position_m"], self.speed)
            self.pending.append((now, self.status(msg, "EXECUTING", plan_id=msg["plan_id"])))
            if self.early_success:
                self.pending.append((now, self.status(msg, "SUCCEEDED")))
                self.executing = None
        elif msg["schema"] == ABORT:
            self.aborts += 1
            if self.executing is not None and self.executing["seq"] == msg["seq"]:
                self.robot.stop()
                self.pending.append((now, self.status(msg, "ABORTED", reason=msg["reason"])))
                self.executing = None

    def step(self, now, arrived):
        out = []
        if arrived and self.executing is not None:
            out.append(self.status(self.executing, "SUCCEEDED"))
            self.executing = None
        due = [s for t, s in self.pending if t <= now]
        self.pending = [(t, s) for t, s in self.pending if t > now]
        return due + out


class Sim:
    """100 Hz ROS-clock simulation: SYNTHETIC feedback via StateAdapter, ~30 Hz targets, simulated executor."""

    def __init__(self, policy="original", executor_kw=None, step_policy=None):
        from liver_tracking.platforms.kuka.step_cycle import StepCycle, StepPolicy
        self.robot = SimRobot(START_TOOL)
        self.exe = SimExecutor(self.robot, **(executor_kw or {}))
        self.pipe = KF.PreviewPipeline(runner_config(policy))
        self.cycle = StepCycle(self.pipe, StepPolicy.from_dict(step_policy or STEP_POLICY))
        self.adapter = StateAdapter(AdapterConfig.from_dict(ADAPTER, allow_synthetic=True))
        self.now, self.dt, self.k, self.seq = 1000.0, 0.01, 0, 0
        self.cam = TARGET_CAM.copy()
        self.target_valid, self.target_id, self.feedback_on, self.cell_on = True, TARGET_ID, True, True
        self.v1, self.previews, self.outs = [], [], []
        self.moving_at_proposal = []

    def run(self, seconds, hook=None):
        for _ in range(int(round(seconds / self.dt))):
            self.k += 1
            self.now = 1000.0 + self.k * self.dt
            if hook:
                hook(self)
            arrived = self.robot.advance(self.dt)
            if self.feedback_on:
                stamp = round(self.now - 0.002, 6)
                f = self.robot.flange()
                try:
                    state = self.adapter.build(SYNTH_JOINTS, SYNTH_Q, stamp, "synthetic_base", "synthetic_flange",
                                               f[:3, 3], quat_xyzw(f[:3, :3]), stamp,
                                               cell_evidence(stamp) if self.cell_on else None)
                    self.pipe.receive_state(json.dumps(state))
                except ValueError:
                    pass       # StateUnavailable: nothing is published
            if self.k % 3 == 0:
                self.seq += 1
                self.pipe.receive_target(target_json(self.cam, round(self.now - 0.03, 6), self.seq,
                                                     self.target_valid, self.target_id))
            for s in self.exe.step(self.now, arrived):
                self.cycle.on_status(json.dumps(s))
            v1, diag, out = self.cycle.tick(self.now, self.dt)
            self.v1.append(v1)
            self.previews.append(diag)
            for m in out:
                if m["schema"] == PROPOSAL:
                    self.moving_at_proposal.append(self.robot.goal is not None)
                self.outs.append((self.now, m))
                self.exe.receive(m, self.now)
        return self

    def desired(self):
        return target_base(self.cam) + INITIAL_OFFSET

    def of(self, schema):
        return [(t, m) for t, m in self.outs if m["schema"] == schema]
