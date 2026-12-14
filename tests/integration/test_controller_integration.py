"""Bridge messages -> the tool-targeting controller's OWN core (read-only import) -> synthetic plant.

Skipped when the controller folder is absent. The plant and the camera-to-base transform are
synthetic (tools/controller_harness.py); no test can reach a robot (last test)."""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from liver_tracking.targeting.bridge import Observation, TargetBridge, TargetSpec
from evaluation.controller import controller_harness as H
from liver_tracking.control import core as controller_core

NS = 1_000_000_000
R1 = H.rotation([0.2, 1.0, -0.3], 12.5)
A1, A2 = np.array([0.012, -0.020, 0.21]), np.array([-0.035, 0.018, 0.24])


@pytest.fixture(scope="module")
def core():
    return controller_core


def observations(track, t0=1000.0, rate=10.0, latency=0.07, valid=lambda k: True, ref=lambda k: "1"):
    """track(k) -> (R, t_m) of observation k; receipt = stamp + latency."""
    out = []
    for k in range(len(track)):
        R, t = track[k]
        st = t0 + k / rate
        out.append((st + latency, Observation(int(round(st * NS)), ref(k), valid(k), np.asarray(R), np.asarray(t))))
    return out


def run_bridge(core, obs, estimator="icp", targets=None, **kw):
    b = TargetBridge(estimator, R1, targets or [TargetSpec("tool_1", anchor=A1)])
    msgs = H.bridged_messages(b, obs, arm_at_s=obs[0][0])
    rows, summary = H.run(msgs, core=core, **kw)
    return rows, summary, msgs, b


def vec(r, name):
    return np.array([r[f"{name}_{a}_m"] for a in "xyz"], float) if r[f"{name}_x_m"] != "" else None


def still(n, t=(0, 0, 0)):
    return [(np.eye(3), np.asarray(t, float)) for _ in range(n)]


def test_stationary_target_gives_a_stable_desired_position_and_no_initial_bias(core):
    rows, s, _, _ = run_bridge(core, observations(still(40)))
    follow = [r for r in rows if r["state"] == "FOLLOW"]
    assert follow and s["fault"] is None
    D = np.array([vec(r, "desired") for r in follow])
    assert np.ptp(D, axis=0).max() < 1e-9                         # stable
    assert np.linalg.norm(D[0] - vec(follow[0], "tool")) < 1e-9   # offset from the SAME target: zero error at start


def test_reference_relative_icp_displacement_is_not_accumulated(core):
    track = still(10) + still(60, (0.004, 0, 0))                  # a 4 mm step, then the same estimate repeatedly
    rows, s, _, _ = run_bridge(core, observations(track), tail_s=4.0)
    first = next(r for r in rows if r["state"] == "FOLLOW")
    last = [r for r in rows if r["state"] == "FOLLOW"][-1]
    rig = H.SyntheticRig()
    shift = vec(last, "desired") - vec(first, "desired")
    expected = rig.to_base(R1.T @ (A1 + [0.004, 0, 0])) - rig.to_base(R1.T @ A1)
    assert np.allclose(shift, expected, atol=1e-9) and abs(np.linalg.norm(shift) - 0.004) < 1e-9   # 4 mm, metres
    assert np.linalg.norm(vec(last, "tool") - vec(last, "desired")) < 1e-4                         # reached, not overshot


def test_rigid_rotation_reaches_the_controller_as_different_target_motions(core):
    R, c = H.rotation([0, 1, 0.2], 6.0), (A1 + A2) / 2              # a liver rotation about a point on it
    track = still(5) + [(R, c - R @ c)] * 30
    targets = [TargetSpec("tool_1", anchor=A1), TargetSpec("tool_2", "/liver_tracking/target_2", A2)]
    b = TargetBridge("rigid", R1, targets)
    msgs = H.bridged_messages(b, observations(track), arm_at_s=0)
    by_topic = {}
    for recv, data in msgs:
        by_topic.setdefault("2" if '"tool_2/' in data else "1", []).append((recv, data))
    disp = []
    for k in ("1", "2"):
        rows, s = H.run(by_topic[k], core=core)
        f = [r for r in rows if r["state"] == "FOLLOW"]
        disp.append(vec(f[-1], "desired") - vec(f[0], "desired"))
    assert np.linalg.norm(disp[0] - disp[1]) > 0.002              # two instruments, two different motions


def test_rectification_and_synthetic_camera_to_base_compose_exactly(core):
    t = np.array([0.003, -0.002, 0.005])
    rows, s, msgs, _ = run_bridge(core, observations(still(5) + still(40, t)), tail_s=3.0)
    rig = H.SyntheticRig()
    f = [r for r in rows if r["state"] == "FOLLOW"]
    offset = vec(f[0], "desired") - rig.to_base(R1.T @ A1)
    expected = rig.to_base(R1.T @ (A1 + t)) + offset              # B W R1^T (p_ref + t) + offset
    assert np.allclose(vec(f[-1], "desired"), expected, atol=1e-12)
    assert np.allclose(offset, rig.initial_offset_base_m)


def test_repeated_control_ticks_reuse_the_latest_message_without_counting_it_as_new(core):
    rows, s, msgs, _ = run_bridge(core, observations(still(30), rate=5.0))
    assert s["valid_messages"] == 30 and s["control_ticks"] > 500  # 100 Hz control on 5 Hz targets
    follow = [r for r in rows if r["state"] == "FOLLOW"]
    seqs = [r["seq"] for r in follow]
    assert len(set(seqs)) < len(seqs) / 10                        # the same message on many ticks, still FOLLOW


def test_invalid_and_missing_perception_make_the_controller_hold(core):
    rows, s, _, _ = run_bridge(core, observations(still(60), valid=lambda k: not 20 <= k < 30))
    reasons = s["hold_reasons"]
    assert any("invalid" in r for r in reasons) and s["fault"] is None
    gap = still(20) + still(20)
    obs = observations(gap)
    obs = obs[:20] + [(r + 2.0, o) for r, o in obs[20:]]           # 2 s with no messages at all
    for o in obs[20:]:
        o[1].stamp_ns += 2 * NS
    rows, s, _, _ = run_bridge(core, obs)
    assert any("stale" in r for r in s["hold_reasons"]) and s["state_share"]["FOLLOW"] > 0.3   # held, then resumed


def test_stale_observations_and_input_cessation_are_rejected(core):
    b = TargetBridge("icp", R1, [TargetSpec("tool_1", anchor=A1)])
    obs = observations(still(20), latency=0.9)                        # every estimate 0.9 s old (backlog)
    assert H.bridged_messages(b, obs, arm_at_s=obs[0][0]) == [] and b.counters["dropped_stale"] == 20
    rows, s, _, _ = run_bridge(core, observations(still(20)), tail_s=2.0)       # input stops
    tail = [r for r in rows if r["t_s"] > rows[-1]["t_s"] - 1.0]
    assert all(r["state"] == "HOLD" and "stale" in r["reason"] for r in tail)


def test_a_reference_change_cannot_continue_from_the_previous_anchor(core):
    obs = observations(still(40), ref=lambda k: "1" if k < 20 else "2")
    b = TargetBridge("icp", R1, [TargetSpec("tool_1", anchor=A1)])
    msgs = H.bridged_messages(b, obs, arm_at_s=obs[0][0])
    assert b.state == "disarmed" and json.loads(msgs[-1][1])["valid"] is False   # nothing after the change
    rows, s = H.run(msgs, core=core)
    assert s["state_share"]["FOLLOW"] > 0 and rows[-1]["state"] == "HOLD"
    ok, _, again = b.arm(obs[-1][0] + 0.01)                        # deliberate re-arm: a NEW target id
    rows, s = H.run(msgs + [(obs[-1][0] + 0.01, m.data) for m in again], core=core)
    assert s["fault"]["reason"].startswith("target identity changed")            # the controller requires a restart


def test_large_target_jumps_trigger_the_controllers_existing_fault(core):
    track = still(10) + still(10, (0.020, 0, 0))                   # 20 mm between consecutive estimates (> 15 mm)
    rows, s, _, _ = run_bridge(core, observations(track))
    assert s["fault"]["reason"] == "target discontinuity"


def test_the_entry_points_preview_barrier_latches_fault_at_the_first_command(core):
    rows, s, _, _ = run_bridge(core, observations(still(30)), preview_barrier=True)
    assert s["fault"]["reason"].startswith("Safety preview blocked") and s["state_share"]["FOLLOW"] == 0


def test_the_harness_cannot_reach_a_robot():
    src = Path(H.__file__).read_text()
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not any(n.split(".")[0] in ("rclpy", "surgical_robotics_challenge", "PyKDL", "ambf_client", "crtk", "dvrk")
                   for n in names)
    loaded = [m for m in sys.modules if m.startswith("liver_tracking.control.")]
    assert "liver_tracking.control.ambf_adapter" not in loaded and "liver_tracking.control.cameras" not in loaded


def test_generated_stereo_poses_drive_two_offline_supervisors(tmp_path, core):
    from liver_tracking.cli.demo import main

    assert main(["--out-dir", str(tmp_path)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    poses = [row for row in rows if row["kind"] == "pose"]
    first = next(row for row in poses if row["valid"])
    targets = [
        TargetSpec("left", anchor=np.array(first["targets_m"]["left"]["now"])),
        TargetSpec("right", "/liver_tracking/target_2", np.array(first["targets_m"]["right"]["now"])),
    ]
    bridge = TargetBridge("rigid", np.eye(3), targets)
    by_identity = {spec.name: [] for spec in targets}
    for row in poses:
        t = row["stamp_s"] + 1000
        transform = np.array(row["T_current_from_reference"]) if row["valid"] else np.eye(4)
        observation = Observation(round(t * NS), str(row["reference_id"]), row["valid"],
                                  transform[:3, :3], transform[:3, 3])
        packets = bridge.update(observation, t + 0.07)
        if row is first:
            ok, _, packets = bridge.arm(t + 0.07)
            assert ok
        for packet in packets:
            target = core.Target.from_json(packet.data)
            by_identity[target.target_id.split("/")[0]].append((t + 0.07, packet.data))
    for messages in by_identity.values():
        ticks, summary = H.run(messages, core=core)
        assert summary["invalid_messages"] == 3
        assert any("invalid" in reason for reason in summary["hold_reasons"])
        # This moving fixture never settles within the default reacquisition radius.
        assert summary["state_share"]["REACQUIRE"] > 0 and summary["fault"] is None
        assert all(tick["command_x_m"] == "" for tick in ticks if tick["state"] != "FOLLOW")
