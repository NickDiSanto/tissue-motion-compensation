"""Integrated-session analysis (tools/session_report.py) on SYNTHETIC session files: tracker log, bridge messages and
controller logs in both supported column layouts (the controller's ambf_follow.py control_log.csv and controller_harness.py)."""

import csv
import json

import numpy as np
import pytest

from evaluation.perception import session_report as SR

T0 = 1000.0


def _msg(topic, tid, stamp, pos, valid, seq, recv_delay=0.06):
    sec, frac = divmod(stamp, 1.0)
    return {"node_s": stamp + recv_delay, "topic": topic, "data": json.dumps({
        "schema": "liver_target/v1", "units": "m", "stamp": {"sec": int(sec), "nanosec": int(round(frac * 1e9))},
        "position": list(pos), "frame_id": "left_optical", "target_id": tid, "seq": seq, "valid": valid,
        "confidence": 1.0 if valid else 0.0, "source": "vision"})}


def _session(tmp_path, arms=("tool_1", "tool_2"), ambf_follow_columns=True):
    """10 s at 10 Hz: still 0-3 s, 20 mm lateral motion 3-5 s, still 5-10 s; tracking lost 6.0-6.5 s (invalid), a
    recapture at 8 s (reference 2, re-armed: new target ids). Controller: ideal follower with one HOLD (the outage)."""
    (tmp_path / "rigid" / "bridge").mkdir(parents=True)
    t = T0 + np.arange(0, 10, 0.1)
    x = np.clip((t - T0 - 3) / 2, 0, 1) * 0.020
    lost = (t >= T0 + 6.0) & (t < T0 + 6.5)
    ref = np.where(t < T0 + 8, "1", "2")
    with open(tmp_path / "rigid" / "rigid_outputs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "stamp_s", "frame_index", "state", "reference_id", "valid", "latency_ms",
                                          "processing_ms", "message"])
        w.writeheader()
        for k, tk in enumerate(t):
            w.writerow({"kind": "pose", "stamp_s": tk, "frame_index": k, "state": "tracking", "reference_id": ref[k],
                        "valid": str(not lost[k]), "latency_ms": 60 + k % 5, "processing_ms": 30,
                        "message": "pose" if not lost[k] else "few_inliers"})
    base = {"tool_1": np.array([0.0, 0.0, 0.15]), "tool_2": np.array([0.03, 0.0, 0.16])}
    topics = {"tool_1": "/liver_tracking/target", "tool_2": "/liver_tracking/target_2"}
    msgs, seq = [], 0
    for k, tk in enumerate(t):
        for arm in arms:
            p = base[arm] + [x[k], 0, 0]
            if arm == "tool_1" and T0 + 6.5 <= tk < T0 + 6.6:
                p = p + [0.0015, 0, 0]                       # the first pose after the outage is 1.5 mm off
            arm_id = 1 if ref[k] == "1" else 2
            msgs.append(_msg(topics[arm], f"{arm}/ref{ref[k]}/arm{arm_id}", float(tk), p, not lost[k], seq))
            seq += 1
    with open(tmp_path / "rigid" / "bridge" / "bridge_messages.jsonl", "w") as f:
        f.writelines(json.dumps(m) + "\n" for m in msgs)
    logs = {}
    for arm in arms:
        rows = []
        for m in msgs:
            d = json.loads(m["data"])
            if m["topic"] != topics[arm]:
                continue
            p = np.array(d["position"])
            state = "FOLLOW" if d["valid"] else "HOLD"
            tool = p + [0, 0, 0.005] - ([0.0005, 0, 0] if state == "FOLLOW" else 0)   # 0.5 mm lag while following
            desired = p + [0, 0, 0.005] if state == "FOLLOW" else None
            stamp = d["stamp"]["sec"] + d["stamp"]["nanosec"] * 1e-9
            row = {("ros_time_s" if ambf_follow_columns else "t_s"): m["node_s"] + 0.01, "state": state, "reason": "",
                   "target_id": d["target_id"], ("source_stamp_s" if ambf_follow_columns else "target_stamp_s"): stamp, "target_age_s": 0.07}
            for name, v in (("tool", tool), ("desired", desired)):
                for j, a in enumerate("xyz"):
                    row[f"{name}_{a}_m"] = "" if v is None else float(v[j])
            rows.append(row)
        path = tmp_path / f"control_{arm}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        logs[arm] = path
    return logs


@pytest.mark.parametrize("arms,ambf_follow", [(("tool_1", "tool_2"), True), (("tool_1",), False)])
def test_session_report_one_and_two_instruments(tmp_path, arms, ambf_follow):
    logs = _session(tmp_path, arms, ambf_follow)
    s = SR.load_session(tmp_path, logs)
    rep = SR.analyse(s)
    tr = rep["tracking"]
    assert tr["pose_attempts"] == 100 and tr["valid_share"] == pytest.approx(0.95)
    assert len(tr["outages"]) == 1 and tr["longest_outage_s"] == pytest.approx(0.5, abs=1e-6)
    assert [r["reference_id"] for r in tr["references"]] == ["1", "2"]
    expected = {"tool_1": "/liver_tracking/target", "tool_2": "/liver_tracking/target_2"}
    assert set(rep["instruments"]) == {expected[a] for a in arms}          # one instrument per target, never a dummy
    i1 = rep["instruments"]["/liver_tracking/target"]
    assert i1["target_ids"] == ["tool_1/ref1/arm1", "tool_1/ref2/arm2"]
    assert i1["segments"][0]["max_displacement_mm"] == pytest.approx(21.5, abs=0.1)     # 20 mm + the 1.5 mm offset pose
    assert i1["age_at_receipt_s"]["median"] == pytest.approx(0.06, abs=1e-6)
    assert i1["still_p95_dev_mm"]["n"] == 1 and i1["still_p95_dev_mm"]["max"] < 0.01    # 0-3 s (later ones: < 2 s or broken)
    assert [round(j["jump_mm"], 3) for j in i1["recovery_jumps"]] == [1.5]               # the jump across the outage
    for arm in arms:
        c = rep["controllers"][arm]
        assert c["target_topic"] == {"tool_1": "/liver_tracking/target", "tool_2": "/liver_tracking/target_2"}[arm]
        assert c["following_error_follow_mm"]["median"] == pytest.approx(0.5, abs=1e-6)   # tool vs desired, same row only
        assert c["following_error_mm"]["n"] == 95                                          # HOLD rows have no desired
        assert c["hold_intervals"] == 1 and c["fault"] is None
        assert c["used_messages_matched"] == 100 and c["used_messages_not_sent_by_bridge"] == 0   # incl. the 5 valid:false
    figs = SR.figures(s, rep, tmp_path)
    assert {"1_target_trajectories.png", "2_following_error.png", "3_timeline.png", "4_latency.png"} <= set(figs)
    md = SR.report_md(rep, figs)
    assert "not independently verified anatomical accuracy" in md


def test_controller_rows_with_foreign_identity_are_reported_not_matched(tmp_path):
    logs = _session(tmp_path, ("tool_1",))
    rows = SR.load_controller_log(logs["tool_1"])
    rows[10]["target_id"] = "tool_1/ref9/arm9"                    # a message the bridge never sent
    s = SR.load_session(tmp_path)
    c = SR.controller_summary(rows, s["targets"]["/liver_tracking/target"])
    assert c["used_messages_not_sent_by_bridge"] == 1


def test_still_intervals_need_the_estimate_itself_to_be_still():
    t = np.arange(0, 6, 0.1)
    P = np.zeros((len(t), 3))
    P[30:, 0] = np.linspace(0, 0.01, len(t) - 30)                 # moving from 3 s
    st = SR.still_intervals(t, P)
    assert len(st) == 1 and st[0][0] == 0 and t[st[0][1] - 1] < 3.1
