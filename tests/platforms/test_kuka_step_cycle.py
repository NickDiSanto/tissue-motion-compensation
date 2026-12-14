"""OFFLINE step-and-settle prototype around the controller team's UNMODIFIED kuka_follow pipeline.

Everything here is SYNTHETIC (kuka_synthetic.py): geometry, feedback, cell evidence, executor, robot and limits.
These tests check protocol logic only; they say nothing about the lab robot, MoveIt timing or safety.
"""

import numpy as np
import pytest

from tests.fixtures import kuka_synthetic as S
from liver_tracking.platforms.kuka.step_cycle import ABORT, AUTHORIZATION, PROPOSAL, StepPolicy

HAND_MOVE = np.array([0.008, 0.0, -0.004])       # SYNTHETIC ~9 mm liver move in the camera frame


def _moved(policy="original", seconds=15.0, **kw):
    s = S.Sim(policy, **kw).run(3.0)
    s.cam = s.cam + HAND_MOVE
    return s.run(seconds)


def _motion_only_after_authorization(s):
    """Each motion start follows PLANNED -> AUTHORIZATION for the same seq, before its expiry."""
    auths = {m["seq"]: (t, m) for t, m in s.of(AUTHORIZATION)}
    for start_t, seq, auth in s.exe.starts:
        t, m = auths[seq]
        assert t <= start_t <= m["expires_at_s"] and m["motion_authorized"] is True


@pytest.mark.parametrize("policy", ["original", "settle"])
def test_converges_in_bounded_steps_and_preserves_the_initial_offset(policy):
    s = _moved(policy)
    assert s.cycle.state == "IDLE" and s.cycle.halt_reason is None
    assert np.linalg.norm(s.robot.tool - s.desired()) <= S.STEP_POLICY["deadband_m"]
    # the tool keeps the INITIAL tool-to-target offset (not re-initialized by any step)
    offset = s.robot.tool - S.target_base(s.cam)
    assert np.linalg.norm(offset - S.INITIAL_OFFSET) <= S.STEP_POLICY["deadband_m"]
    for _, m in s.of(PROPOSAL):
        assert np.linalg.norm(m["displacement_m"]) <= S.STEP_POLICY["step_limit_m"] + 1e-12
        assert m["valid_for_execution"] is False and m["motion_authorized"] is False
    assert s.cycle.completed >= 4
    _motion_only_after_authorization(s)


def test_existing_outputs_stay_non_executable():
    """The pipeline's own liver_displacement/v1 stays invalid and the preview stays diagnostic."""
    s = _moved()
    assert s.v1 and not any(m["valid"] or m["motion_authorized"] or m["valid_for_execution"] for m in s.v1)
    assert all(p["motion_authorized"] is False and p["valid_for_execution"] is False for p in s.previews)


def test_no_proposal_without_feedback_cell_evidence():
    s = S.Sim()
    s.cell_on = False                 # no genuine evidence -> adapter publishes nothing
    s.run(3.0)
    s.cam = s.cam + HAND_MOVE
    s.run(5.0)
    assert not s.of(PROPOSAL) and not s.exe.starts
    assert s.previews[-1]["reason"] == "waiting for measured KUKA feedback"


def test_target_loss_during_motion_aborts_then_recovers():
    def hook(sim):
        if sim.exe.executing is not None and not hasattr(sim, "lost"):
            sim.lost = sim.now
        if hasattr(sim, "lost"):
            sim.target_valid = not (sim.lost + 0.05 <= sim.now < sim.lost + 1.0)
    s = S.Sim().run(3.0)
    s.cam = s.cam + HAND_MOVE
    s.run(15.0, hook)
    assert s.of(ABORT) and any("target lost" in e[2] for e in s.cycle.events if e[1] == "fail")
    assert s.cycle.state == "IDLE" and np.linalg.norm(s.robot.tool - s.desired()) <= S.STEP_POLICY["deadband_m"]
    _motion_only_after_authorization(s)


def test_liver_moved_again_during_motion_aborts_and_replans():
    def hook(sim):
        if sim.exe.executing is not None and not hasattr(sim, "pushed"):
            sim.pushed = True
            sim.cam = sim.cam + np.array([0.0, 0.004, 0.0])
    s = S.Sim().run(3.0)
    s.cam = s.cam + HAND_MOVE
    s.run(15.0, hook)
    assert any("target moved" in e[2] for e in s.cycle.events if e[1] == "fail")
    assert np.linalg.norm(s.robot.tool - s.desired()) <= S.STEP_POLICY["deadband_m"]


def test_target_identity_change_halts_and_stops_motion():
    def hook(sim):
        if sim.exe.executing is not None:
            sim.target_id = "tool_1/ref_1/arm_1"     # e.g. the bridge re-referenced
    s = S.Sim().run(3.0)
    s.cam = s.cam + HAND_MOVE
    s.run(5.0, hook)
    assert s.cycle.state == "HALTED" and "FAULT" in s.cycle.halt_reason
    assert s.of(ABORT) and s.robot.goal is None
    n = len(s.exe.starts)
    s.target_id = S.TARGET_ID
    s.run(3.0)
    assert len(s.exe.starts) == n                    # latched: no further motion without a restart


def test_silent_executor_expires_proposals_and_halts_without_motion():
    s = _moved(executor_kw=dict(respond=False), seconds=6.0)
    assert s.cycle.state == "HALTED" and "consecutive" in s.cycle.halt_reason
    assert not s.exe.starts and not s.of(AUTHORIZATION)


def test_rejected_plans_never_authorize():
    s = _moved(executor_kw=dict(mode="reject"), seconds=6.0)
    assert s.cycle.state == "HALTED" and "rejected" in s.cycle.halt_reason
    assert not s.of(AUTHORIZATION) and not s.exe.starts


@pytest.mark.parametrize("kw, reason", [(dict(endpoint_error=0.001), "planned end differs"),
                                        (dict(joint_delta=0.5), "joint change exceeds")])
def test_inconsistent_plans_are_not_authorized(kw, reason):
    s = _moved(executor_kw=kw, seconds=6.0)
    assert not s.of(AUTHORIZATION) and not s.exe.starts
    assert any(reason in e[2] for e in s.cycle.events if e[1] == "fail")


def test_feedback_loss_latches_and_aborts():
    def hook(sim):
        if sim.exe.executing is not None:
            sim.feedback_on = False
    s = S.Sim().run(3.0)
    s.cam = s.cam + HAND_MOVE
    s.run(3.0, hook)
    assert s.cycle.state == "HALTED" and s.of(ABORT) and s.robot.goal is None


def test_slow_executor_times_out_and_stops():
    s = _moved(executor_kw=dict(speed=0.0005), seconds=8.0)    # 2 mm at 0.5 mm/s > 3 s timeout
    assert any("execution timeout" in e[2] for e in s.cycle.events if e[1] == "fail")
    assert s.of(ABORT)


def test_policy_requires_every_reviewed_value():
    with pytest.raises(ValueError):
        StepPolicy.from_dict({k: v for k, v in S.STEP_POLICY.items() if k != "step_limit_m"})
    with pytest.raises(ValueError):
        StepPolicy.from_dict({**S.STEP_POLICY, "deadband_m": 0.003})


def test_waits_for_measured_rest_before_the_next_proposal():
    """An executor that reports SUCCEEDED while the arm still moves must not trigger the next move early."""
    s = _moved(executor_kw=dict(early_success=True))
    assert s.cycle.completed >= 4 and not any(s.moving_at_proposal)
    succeeded = [t for t, e, _ in s.cycle.events if e == "succeeded"]
    proposals = [t for t, m in s.of(PROPOSAL)]
    for t in succeeded:
        later = [p for p in proposals if p > t]
        assert not later or later[0] - t >= S.STEP_POLICY["settle_time_s"]
