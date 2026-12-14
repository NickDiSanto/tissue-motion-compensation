"""Deterministic publication ordering checks using the real bridge and synthetic data."""

import json

import numpy as np
import pytest

from liver_tracking.targeting.bridge import Observation, TargetBridge, TargetSpec
from liver_tracking.targeting.revisions import SelectionRevision, validate_click


def bridge():
    specs = [TargetSpec(name, f"/{name}", anchor_from_target=name) for name in ("left", "right")]
    return TargetBridge("rigid", np.eye(3), specs, require_selection=True)


def status(ref, event="pose", **extra):
    return {"event": event, "reference_id": ref.reference_id, **ref.values(), **extra}


def pose(b, ref, stamp, *, valid=True, x=0.12):
    points = {f"target_{name}_{axis}_m": str(value)
              for name in ("left", "right") for axis, value in zip("xyz", (x, 0.0, 0.3))}
    return b.update(Observation(stamp, ref.reference_id, valid, values=status(ref, **points)), stamp * 1e-9 + 0.01)


def packet_rows(messages):
    return [json.loads(msg.data) for msg in messages]


def test_queued_click_cannot_cross_repeated_recaptures_or_apply_twice():
    shown = SelectionRevision(10, "1")
    validate_click(shown, 10, 3, 0, (10.0, 10.0))
    for current in (SelectionRevision(11), SelectionRevision(12, "2"), SelectionRevision(13, "3")):
        with pytest.raises(ValueError, match="obsolete"):
            validate_click(current, 10, 4, 0, (10.0, 10.0))
    with pytest.raises(ValueError, match="out of order"):
        validate_click(shown, 10, 3, 4, (10.0, 10.0))


def test_reselection_disarms_and_requires_a_pose_from_its_revision():
    b = bridge()
    before = SelectionRevision(10, "1", 2, frozenset({"left", "right"}))
    after = SelectionRevision(10, "1", 3, before.names)
    pose(b, before, 1_000_000_000)
    assert all(row["valid"] for row in packet_rows(b.arm(1.01)[2]))
    invalid = b.perception_event(status(after, "target_selected"))
    assert len(invalid) == 2 and all(not row["valid"] for row in packet_rows(invalid))
    assert not b.arm(1.02)[0]
    # Delayed old status and pose are harmless even with a later arrival stamp.
    b.perception_event(status(before, "target_selected"))
    assert pose(b, before, 1_035_000_000) == []
    assert not b.arm(1.045)[0]
    # A valid status for the current selection is only half of a pose.
    b.prepare_pose_status(status(after))
    assert not b.arm(1.05)[0]
    assert pose(b, after, 1_060_000_000, x=0.25) == []
    rows = packet_rows(b.arm(1.08)[2])
    assert len(rows) == 2 and all(row["position"][0] == 0.25 for row in rows)
    assert all(row["target_id"].endswith("arm2") for row in rows)


def test_loss_blocks_rearming_until_valid_recovery_and_disarm_is_explicit():
    b = bridge()
    ref = SelectionRevision(10, "1", 2, frozenset({"left", "right"}))
    pose(b, ref, 1_000_000_000)
    assert b.arm(1.01)[0]
    assert all(not r["valid"] for r in packet_rows(pose(b, ref, 1_030_000_000, valid=False)))
    assert not b.arm(1.05)[0]
    assert pose(b, ref, 1_020_000_000) == []
    assert not b.arm(1.055)[0]
    # Existing arms may recover with current valid evidence. Recovery creates no new arm.
    assert all(r["valid"] and r["target_id"].endswith("arm1")
               for r in packet_rows(pose(b, ref, 1_060_000_000)))
    assert all(not r["valid"] for r in packet_rows(b.disarm("operator")))
    assert pose(b, ref, 1_070_000_000) == []


def test_new_pose_status_blocks_old_arming_before_pose_transport_arrives():
    b = bridge()
    ref = SelectionRevision(10, "1", 2, frozenset({"left", "right"}))
    updated = SelectionRevision(10, "1", 3, ref.names)
    pose(b, ref, 1_000_000_000)
    b.prepare_pose_status(status(updated))
    assert not b.arm(1.03)[0]
    assert pose(b, ref, 1_025_000_000) == []
    pose(b, updated, 1_035_000_000)
    assert b.arm(1.04)[0]


def test_reference_reset_and_stale_heartbeat_fence_delayed_poses():
    b = bridge()
    old = SelectionRevision(10, "1", 2, frozenset({"left", "right"}))
    new = SelectionRevision(12, "2", 2, old.names)
    pose(b, old, 1_000_000_000)
    b.perception_event(status(SelectionRevision(11), "capture_requested"))
    assert pose(b, old, 1_030_000_000) == []
    pose(b, new, 1_050_000_000)
    b.perception_event(status(SelectionRevision(11), "reset"))
    b.perception_event(status(new, "heartbeat", state="stale"), 1_100_000_000)
    assert pose(b, new, 1_090_000_000) == []
    assert not b.arm(1.11)[0]
    pose(b, new, 1_120_000_000)
    assert b.arm(1.125)[0]
