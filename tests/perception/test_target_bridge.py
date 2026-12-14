"""Perception -> controller target bridge (liver_tracking.targeting.bridge): target semantics, frames,
stamps, validity, freshness, ordering, reference changes and arming."""

import json

import numpy as np
import pytest

from liver_tracking.targeting.bridge import (
    Observation, StampMatcher, TargetBridge, TargetSpec, observation_from_icp_status, observation_from_rigid, quaternion_to_rotation,
)


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.radians(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


R1 = rot([0.2, 1.0, -0.3], 12.5)           # a strongly non-identity rectification (October-like size)
A1, A2 = np.array([0.012, -0.020, 0.21]), np.array([-0.035, 0.018, 0.24])     # asymmetric anchors (rectified)
NS = 1_000_000_000


def obs(t_s, t_mm=(0, 0, 0), R=np.eye(3), valid=True, ref="1", values=None):
    return Observation(int(round(t_s * NS)), ref, valid, np.asarray(R, float), np.asarray(t_mm, float) / 1000,
                       values=values or {})


def bridge(estimator="icp", frame="left_optical", **kw):
    return TargetBridge(estimator, R1, [TargetSpec("tool_1", anchor=A1), TargetSpec("tool_2", "/liver_tracking/target_2", A2)],
                        output_frame=frame, **kw)


def pos(m):
    d = json.loads(m.data)
    return np.array(d["position"]), d


def armed(b, t_s=100.0, **o):
    b.update(obs(t_s, **o), t_s + 0.05)
    ok, why, msgs = b.arm(t_s + 0.06)
    assert ok, why
    return msgs


def test_arming_publishes_the_anchor_unchanged_in_the_unrectified_left_frame_with_the_image_stamp():
    b = bridge()
    msgs = armed(b, 100.0, t_mm=(3, -2, 5))                  # any pose at arming: p_now = p_arm
    p, d = pos(msgs[0])
    assert np.allclose(p, R1.T @ A1) and np.allclose(R1 @ p, A1)       # p_left = R1^T p_rect
    assert d["frame_id"] == "left_optical" and d["units"] == "m" and d["schema"] == "liver_target/v1"
    assert d["stamp"] == {"sec": 100, "nanosec": 0} and d["valid"] is True and d["confidence"] == 1.0
    assert [m.topic for m in msgs] == ["/liver_tracking/target", "/liver_tracking/target_2"]
    assert d["target_id"] == "tool_1/ref1/arm1"


def test_icp_displacement_is_reference_relative_not_cumulative():
    b = bridge(frame="stereo_rect_left_optical")
    armed(b, 100.0, t_mm=(1, 1, 1))
    out = []
    for k in range(5):                                       # the same estimate five times (new images)
        out.append(pos(b.update(obs(100.1 + 0.1 * k, t_mm=(6, 1, 1)), 100.15 + 0.1 * k)[0])[0])
    assert all(np.allclose(p, A1 + [0.005, 0, 0]) for p in out)


def test_rigid_rotation_moves_targets_at_different_places_differently():
    b = bridge("rigid", frame="stereo_rect_left_optical")
    armed(b, 100.0)                                          # armed at the reference pose (identity)
    R, t = rot([0, 1, 0.2], 8.0), np.array([0.002, -0.001, 0.004])
    m1, m2 = b.update(obs(100.1, t * 1000, R), 100.15)
    (p1, _), (p2, _) = pos(m1), pos(m2)
    assert np.allclose(p1, R @ A1 + t) and np.allclose(p2, R @ A2 + t)
    assert np.linalg.norm((p1 - A1) - (p2 - A2)) > 0.003     # NOT one common displacement t


def test_rigid_arming_away_from_the_reference_inverts_the_arming_pose():
    b = bridge("rigid", frame="stereo_rect_left_optical")
    Ra, ta = rot([1, 0, 0], 5.0), np.array([0.01, 0, 0.002])
    armed(b, 100.0, t_mm=ta * 1000, R=Ra)
    Rb, tb = rot([0, 0, 1], -6.0) @ Ra, np.array([0.004, 0.003, 0.0])
    p, _ = pos(b.update(obs(100.1, tb * 1000, Rb), 100.15)[0])
    p_ref = Ra.T @ (A1 - ta)
    assert np.allclose(p, Rb @ p_ref + tb)


def test_anchor_can_be_the_estimators_own_published_target():
    vals = {"target_tool_1_x_m": "0.01", "target_tool_1_y_m": "-0.02", "target_tool_1_z_m": "0.2"}
    b = TargetBridge("icp", np.eye(3), [TargetSpec("tool_1", anchor_from_target="tool_1")], output_frame="stereo_rect_left_optical")
    b.update(obs(100.0, values=vals), 100.05)
    ok, _, msgs = b.arm(100.06)
    assert ok and np.allclose(pos(msgs[0])[0], [0.01, -0.02, 0.2])


def test_stale_backlog_duplicates_reordering_and_bad_clocks_are_never_forwarded():
    b = bridge(max_age_s=0.5)
    armed(b, 100.0)
    assert b.update(obs(100.2), 101.0) == []                 # 0.8 s old: stale (e.g. startup backlog)
    assert b.update(obs(100.3), 100.35) != []
    assert b.update(obs(100.3), 100.36) == []                # duplicate stamp
    assert b.update(obs(100.25), 100.37) == []               # reordered
    assert b.update(obs(100.6), 100.4) == []                 # 0.2 s in the future
    assert b.update(obs(130.0), 100.5) == []                 # sim time vs wall time
    c = b.counters
    assert (c["dropped_stale"], c["dropped_out_of_order"], c["dropped_future"], c["dropped_clock"]) == (1, 2, 1, 1)
    assert "clock mismatch" in b.reason


def test_arming_needs_a_fresh_valid_observation_and_an_anchor():
    b = bridge()
    assert not b.arm(100.0)[0]                               # nothing received
    b.update(obs(100.0), 100.05)
    assert not b.arm(101.0)[0]                               # newest valid is 1 s old
    c = TargetBridge("icp", R1, [TargetSpec("tool_1")])
    c.update(obs(100.0), 100.05)
    assert "no anchor" in c.arm(100.06)[1]


def test_invalid_observation_gives_a_valid_false_message_with_its_own_stamp():
    b = bridge()
    armed(b, 100.0)
    m = b.update(obs(100.1, valid=False), 100.15)
    d = json.loads(m[0].data)
    assert d["valid"] is False and d["confidence"] == 0.0 and d["stamp"] == {"sec": 100, "nanosec": 100_000_000}


def test_reference_change_disarms_and_only_a_deliberate_rearm_resumes_with_a_new_target_id():
    b = bridge()
    armed(b, 100.0)
    m = b.update(obs(100.1, ref="2"), 100.15)
    assert [json.loads(x.data)["valid"] for x in m] == [False, False] and b.state == "disarmed"
    assert b.update(obs(100.2, ref="2"), 100.25) == []       # nothing more until re-armed
    ok, _, msgs = b.arm(100.3)
    assert ok and json.loads(msgs[0].data)["target_id"] == "tool_1/ref2/arm2"
    with pytest.raises(ValueError):
        b.set_anchor("tool_1", [0, 0, 0.2])                  # targets cannot change while armed


def test_disarm_holds_the_controller_without_inventing_a_new_stamp():
    b = bridge()
    armed(b, 100.0)
    b.update(obs(100.1), 100.15)
    m = b.disarm("operator")
    assert all(json.loads(x.data)["stamp"] == {"sec": 100, "nanosec": 100_000_000} for x in m)


def test_status_parsing_of_both_estimators():
    vals = {"event": "estimate", "valid": "True", "reference_id": "3", "tx_filtered_mm": "1.5", "ty_filtered_mm": "-2",
            "tz_filtered_mm": "10", "tx_mm": "9", "ty_mm": "9", "tz_mm": "9", "status": "ok"}
    o = observation_from_icp_status(5 * NS, vals)
    assert o.valid and o.reference_id == "3" and np.allclose(o.t, [0.0015, -0.002, 0.01]) and np.allclose(o.R, np.eye(3))
    assert observation_from_icp_status(5 * NS, {"event": "heartbeat"}) is None
    assert not observation_from_icp_status(5 * NS, {"event": "estimate", "valid": "False", "reference_id": "3"}).valid
    rv = {"event": "pose", "valid": "True", "reference_id": "1"}
    assert observation_from_rigid(5 * NS, rv, None) is None                  # valid needs its pose
    q = quaternion_to_rotation(0.1, -0.2, 0.05, 0.97)
    o = observation_from_rigid(5 * NS, rv, (q, [0.01, 0, 0]))
    assert o.valid and np.allclose(o.R @ o.R.T, np.eye(3))


def test_stamp_matcher_pairs_pose_and_status_in_either_order_and_is_bounded():
    m = StampMatcher(keep=4)
    assert m.add_pose(1, "P1") is None and m.add_status(1, {"event": "pose", "valid": "True"})[1] == "P1"
    assert m.add_status(2, {"event": "pose", "valid": "True"}) is None and m.add_pose(2, "P2")[1] == "P2"
    assert m.add_status(3, {"event": "pose", "valid": "False"})[1] is None    # invalid: no pose exists
    for k in range(10, 20):
        m.add_pose(k, k)
    assert len(m.poses) == 4


def test_perception_reset_capture_or_heartbeat_with_another_reference_disarms():
    for values in ({"event": "reset"}, {"event": "capture_requested"}, {"event": "heartbeat", "reference_id": "None"},
                   {"event": "reference_captured", "reference_id": "2"}):
        b = bridge()
        armed(b, 100.0)
        m = b.perception_event(values)
        assert b.state == "disarmed" and [json.loads(x.data)["valid"] for x in m] == [False, False], values
    b = bridge()
    armed(b, 100.0)
    assert b.perception_event({"event": "heartbeat", "reference_id": "1"}) == [] and b.state == "armed"
    assert b.perception_event({"event": "input_gap", "reference_id": "1"}) == [] and b.state == "armed"


def _published_target(p_est_ref, R, t):
    """What the estimator itself publishes as target_<name> (rigid: R p + t; ICP: R = I)."""
    p = R @ p_est_ref + t
    return {f"target_tool_1_{a}_m": repr(float(v)) for a, v in zip("xyz", p)}


@pytest.mark.parametrize("estimator", ["icp", "rigid"])
def test_anchor_from_the_estimators_own_target_after_motion_applies_the_motion_once(estimator):
    p_est = np.array([0.03, -0.01, 0.22])                     # the estimator's own reference target
    rotate = estimator == "rigid"
    Ra = rot([0.3, 1, 0], 9.0) if rotate else np.eye(3)
    ta = np.array([0.012, -0.004, 0.009])                     # armed AFTER motion
    b = TargetBridge(estimator, R1, [TargetSpec("tool_1", anchor_from_target="tool_1")], output_frame="stereo_rect_left_optical")
    b.update(obs(100.0, ta * 1000, Ra, values=_published_target(p_est, Ra, ta)), 100.05)
    ok, _, msgs = b.arm(100.06)
    assert ok and np.allclose(pos(msgs[0])[0], Ra @ p_est + ta)          # the target where it is NOW, once
    for k in range(1, 4):
        Rk = rot([1, 0.2, 0], -4.0 * k) @ Ra if rotate else np.eye(3)
        tk = ta + np.array([0.003, 0.002, -0.004]) * k
        m = b.update(obs(100.0 + 0.1 * k, tk * 1000, Rk, values=_published_target(p_est, Rk, tk)), 100.05 + 0.1 * k)
        assert np.allclose(pos(m[0])[0], Rk @ p_est + tk)               # equals the estimator's own target


def test_explicit_anchor_after_motion_is_the_arming_position_then_follows_relative_motion():
    b = bridge("rigid", frame="stereo_rect_left_optical")
    Ra, ta = rot([0, 0, 1], 12.0), np.array([0.02, 0.01, -0.005])
    msgs = armed(b, 100.0, t_mm=ta * 1000, R=Ra)
    assert np.allclose(pos(msgs[0])[0], A1)                    # anchor = position at arming, not at the reference
    Rb, tb = rot([0, 1, 0], 5.0) @ Ra, ta + [0.004, 0, 0]
    p, _ = pos(b.update(obs(100.1, tb * 1000, Rb), 100.15)[0])
    assert np.allclose(p, Rb @ Ra.T @ (A1 - ta) + tb)          # T_now T_arm^-1 anchor


def test_a_reset_while_disarmed_prevents_arming_on_the_old_references_estimate():
    b = bridge()
    b.update(obs(100.0), 100.02)
    b.perception_event({"event": "reset"})
    assert not b.arm(100.05)[0]                                # the old estimate is still < 0.5 s old
    b.update(obs(100.1, ref="2"), 100.12)
    b.perception_event({"event": "heartbeat", "reference_id": "1"})   # a late heartbeat of the old reference
    assert not b.arm(100.15)[0]
    b.update(obs(100.2, ref="2"), 100.22)
    ok, why, _ = b.arm(100.25)
    assert ok and "reference 2" in why


def test_no_valid_message_after_invalid_reset_or_stale_input_until_a_new_fresh_valid_estimate():
    b = bridge()
    armed(b, 100.0)
    assert not json.loads(b.update(obs(100.1, valid=False), 100.12)[0].data)["valid"]
    assert b.update(obs(100.2), 101.5) == []                   # late valid estimate: dropped, not forwarded
    assert json.loads(b.update(obs(100.3), 100.32)[0].data)["valid"]  # a fresh one is
    b.perception_event({"event": "reset"})
    assert b.update(obs(100.4), 100.42) == [] and b.state == "disarmed"


# ------------------------------------------------------------------ calibration identity (tracker vs bridge)

def _calib(baseline=0.006):
    from tests.perception.test_rigid_runtime import _calib as synthetic_calibration

    calibration = synthetic_calibration()
    calibration.T[0, 0] = -baseline
    return calibration


def test_calibration_id_is_deterministic_and_changes_with_any_parameter():
    import copy
    from liver_tracking.geometry.calibration import calibration_id
    a, b = _calib(), _calib()
    assert calibration_id(a) == calibration_id(b) and len(calibration_id(a)) == 16
    for name in ("K1", "T", "R1", "P2", "Q"):
        c = copy.deepcopy(a)
        v = np.asarray(getattr(c, name), float).copy()
        v.flat[0] += 1e-9                                         # any change, however small
        setattr(c, name, v)
        assert calibration_id(c) != calibration_id(a), name
    c = copy.deepcopy(a)
    c.meta = {"note": "comments and metadata do not matter"}
    assert calibration_id(c) == calibration_id(a)
    assert calibration_id(_calib(0.012)) != calibration_id(a)


def test_matching_calibration_ids_are_verified_and_forwarded():
    b = bridge(calibration_id="abc")
    msgs = armed(b, 100.0, values={"calibration_id": "abc"})
    assert msgs and b.status(100.1)["calibration_check"] == "verified: abc"
    assert pos(b.update(obs(100.1, t_mm=(1, 0, 0), values={"calibration_id": "abc"}), 100.12)[0])[1]["valid"]


def test_a_different_estimator_calibration_is_never_forwarded_and_blocks_arming():
    b = bridge(calibration_id="abc")
    armed(b, 100.0, values={"calibration_id": "abc"})
    out = b.update(obs(100.1, t_mm=(1, 0, 0), values={"calibration_id": "xyz"}), 100.12)
    assert out and all(not json.loads(m.data)["valid"] for m in out)          # disarmed: the controller holds
    assert b.state == "disarmed" and b.status(100.2)["calibration_check"].startswith("MISMATCH")
    assert b.update(obs(100.2, values={"calibration_id": "xyz"}), 100.22) == []
    ok, why, msgs = b.arm(100.23)
    assert not ok and why.startswith("MISMATCH") and not msgs
    # a heartbeat with another calibration (e.g. the tracker restarted with another tracking_config) disarms too
    b2 = bridge(calibration_id="abc")
    armed(b2, 100.0, values={"calibration_id": "abc"})
    out = b2.perception_event({"event": "heartbeat", "reference_id": "1", "calibration_id": "xyz"})
    assert out and b2.state == "disarmed" and b2.counters["dropped_calibration_mismatch"] == 1
    # once the estimator reports the bridge's calibration again, a deliberate re-arm works
    b.update(obs(100.3, values={"calibration_id": "abc"}), 100.32)
    ok, why, _ = b.arm(100.33)
    assert ok, why


def test_an_estimator_without_a_calibration_id_is_accepted_but_unverified():
    b = bridge(calibration_id="abc")
    assert armed(b, 100.0)                                          # older nodes: backward compatible
    assert b.status(100.1)["calibration_check"].startswith("unverified")
    assert bridge().status(0.0)["calibration_check"] == "not checked"     # offline tools: no id given, no check


