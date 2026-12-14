"""kuka_med_state/v1 adapter: SYNTHETIC joint names, poses and cell evidence (kuka_synthetic.py), checked against
the controller team's own feedback parser and Med14 adapter."""

import json
from dataclasses import fields

import numpy as np
import pytest

from tests.fixtures import kuka_synthetic as S
from liver_tracking.platforms.kuka.state_adapter import (
    CELL_FIELDS, CONTROLLER, MODEL, AdapterConfig, StateAdapter, StateUnavailable,
)

KF = S.KF


def _adapter(**override):
    return StateAdapter(AdapterConfig.from_dict({**S.ADAPTER, **override}, allow_synthetic=True))


def _build(a, stamp=100.0, names=None, q=None, parent="synthetic_base", child="synthetic_flange", flange=None,
           flange_stamp=None, cell="default"):
    f = S.SimRobot(S.START_TOOL).flange() if flange is None else flange
    return a.build(names or S.SYNTH_JOINTS, q or S.SYNTH_Q, stamp, parent, child, f[:3, 3], S.quat_xyzw(f[:3, :3]),
                   stamp if flange_stamp is None else flange_stamp,
                   S.cell_evidence(stamp) if cell == "default" else cell)


def test_contract_constants_match_the_controller_code():
    from liver_tracking.control.kuka_cell import CellObservation
    from liver_tracking.platforms.kuka import kuka_med_adapter as M
    assert CELL_FIELDS == tuple(f.name for f in fields(CellObservation))
    assert (MODEL, CONTROLLER) == (M.MODEL, M.CONTROLLER)


def test_state_passes_the_controller_parser_and_med14_adapter():
    """End to end through the UNMODIFIED kuka_follow parser and the Med14 adapter's checks."""
    state = _build(_adapter())
    pipe = KF.PreviewPipeline(S.runner_config())
    pipe.receive_state(json.dumps(state))
    assert pipe.adapter.fault is None and pipe.feedback is not None
    pipe.now = 100.0 + 0.01
    measured, stamp = pipe.adapter.measured()
    assert stamp == 100.0
    np.testing.assert_allclose(measured[:3, 3], S.START_TOOL, atol=1e-9)    # flange x flange_from_tool = tool tip
    assert state["joint_names"] == [f"A{i}" for i in range(1, 8)]


def test_driver_names_are_reordered_through_the_explicit_list_and_extras_ignored():
    names = list(reversed(S.SYNTH_JOINTS)) + ["synthetic_gripper"]
    q = list(reversed(S.SYNTH_Q)) + [9.9]
    assert _build(_adapter(), names=names, q=q)["joint_position_rad"] == S.SYNTH_Q


@pytest.mark.parametrize("change, match", [
    (dict(names=S.SYNTH_JOINTS[:6], q=S.SYNTH_Q[:6]), "missing"),
    (dict(parent="world"), "must be"),
    (dict(child="synthetic_tcp"), "must be"),
    (dict(flange_stamp=100.004), "same instant"),
    (dict(cell=None), "genuine source"),
    (dict(cell=S.cell_evidence(99.99)), "same acquisition instant"),
    (dict(cell=S.cell_evidence(100.0, tool_id="other_tool")), "identity"),
    (dict(cell={k: v for k, v in S.cell_evidence(100.0).items() if k != "guard_closed"}), "exactly"),
])
def test_refuses_instead_of_inferring(change, match):
    with pytest.raises(StateUnavailable, match=match):
        _build(_adapter(), **change)


def test_refuses_backwards_and_changed_same_stamp_samples():
    a = _adapter()
    _build(a, stamp=100.0)
    _build(a, stamp=100.0)                                  # identical repeat is allowed (the controller allows it)
    with pytest.raises(StateUnavailable, match="identical acquisition stamp"):
        _build(a, stamp=100.0, q=[v + 0.01 for v in S.SYNTH_Q])
    with pytest.raises(StateUnavailable, match="backwards"):
        _build(a, stamp=99.0)


def test_rejects_non_unit_quaternion_and_incomplete_config():
    a = _adapter()
    f = S.SimRobot(S.START_TOOL).flange()
    with pytest.raises(StateUnavailable, match="unit quaternion"):
        a.build(S.SYNTH_JOINTS, S.SYNTH_Q, 1.0, "synthetic_base", "synthetic_flange", f[:3, 3], (0, 0, 0, 2), 1.0,
                S.cell_evidence(1.0))
    for bad in (dict(joint_position_units="deg"), dict(driver_joint_names=S.SYNTH_JOINTS[:6]),
                dict(max_stamp_skew_s=None), dict(flange_frame="")):
        with pytest.raises(ValueError):
            AdapterConfig.from_dict({**S.ADAPTER, **bad}, allow_synthetic=True)


def test_synthetic_false_interlock_is_passed_through_and_vetoed_by_the_controller():
    """The adapter never edits evidence: a false guard reaches the controller's cell monitor, which latches."""
    state = _build(_adapter(), cell=S.cell_evidence(100.0, guard_closed=False))
    pipe = KF.PreviewPipeline(S.runner_config())
    pipe.receive_state(json.dumps(state))
    pipe.now = 100.01
    with pytest.raises(ValueError, match="KUKA_GUARD_OR_UNKNOWN"):
        pipe.adapter.measured()


def test_synthetic_fixture_values_are_refused_by_default():
    with pytest.raises(ValueError, match="synthetic"):
        AdapterConfig.from_dict(S.ADAPTER)
