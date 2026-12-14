"""Report-quality results of one integrated laboratory session (offline; reads logs, never commands a robot).

    python -m evaluation.perception.session_report outputs/live/<session> [--arm tool_1=<control_log.csv> [--arm tool_2=<...>]]
        [--tracking-config configs/tracking/<setup>.yaml] [--out <dir>]

Inputs (found under the session folder; the live launch writes them with out_dir:=<session>/rigid):
  rigid/rigid_outputs.csv           tracker log: every pose attempt (valid, reference id, latency) and event
  rigid/bridge/bridge_messages.jsonl or bridge/bridge_messages.jsonl or targets.jsonl
                                    the liver_target/v1 messages per instrument topic (receipt time + message)
  manifest.json / session/manifest.json   provenance written by session_record.py record (git, configs, calibration)
  export/                           optional, from ``session_record.py export`` (ROS Python): left camera frames for the
                                    synchronized view (estimated targets projected with the calibration)
  --arm NAME=CSV                    one controller log per instrument: the controller's ambf_follow.py ``control_log.csv``
                                    (ros_time_s, source_stamp_s, state, tool_*/desired_*) or controller_harness.py's
                                    (t_s, target_stamp_s, ...). The column names are mapped by ``controller_columns``.

What is computed, per instrument (one or two; the instrument count comes from the target topics present):
  estimated anatomical target displacement (from the position at arming, per target_id), validity, message age at
  receipt, stationary jitter (still intervals of the ESTIMATE itself), position jumps across invalid gaps (recovery
  consistency); with a controller log: state intervals (FOLLOW / HOLD / REACQUIRE / FAULT), desired and measured tool
  trajectories, and following error |tool - desired| (both in the controller's own frame, row by row: no frame
  transform and no interpolation), the controller's target age, and whether its target ids are the bridge's.
  Session-wide: tracking availability, outages, processing latency, reference changes and operator events.

Rules: nothing is interpolated across invalid intervals, target_id changes or reference changes; controller rows are
joined to the bridge messages by (target_id, acquisition stamp), never by clock proximity; the following error is
relative to the ESTIMATED goal (what the controller was asked to do), not independently verified anatomical accuracy.
Measured tool poses from other sources (robot feedback topics) need a confirmed schema and frame: not assumed here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

STATES = ("FOLLOW", "HOLD", "REACQUIRE", "FAULT")
STATE_COLOURS = {"FOLLOW": "#2a9d55", "HOLD": "#e0a020", "REACQUIRE": "#6a8fd0", "FAULT": "#d03030"}
# controller log columns: (time on the controller clock, acquisition stamp of the target it used); first match wins
CONTROLLER_COLUMNS = {"time": ("ros_time_s", "t_s"), "stamp": ("source_stamp_s", "target_stamp_s")}


# ------------------------------------------------------------------ loading
def _first(d: Path, *names: str) -> Path | None:
    return next((d / n for n in names if (d / n).exists()), None)


def load_tracker_log(path: Path) -> dict:
    """rigid_outputs.csv -> pose attempts (stamp, valid, reference, latency) and events (stamp, state, message)."""
    poses, events = [], []
    for r in csv.DictReader(open(path)):
        f = lambda k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
        if r["kind"] == "pose":
            poses.append({"stamp_s": f("stamp_s"), "valid": r["valid"] == "True", "reference_id": r["reference_id"],
                          "latency_ms": f("latency_ms"), "processing_ms": f("processing_ms"), "reason": r["message"]})
        else:
            events.append({"stamp_s": f("stamp_s"), "state": r["state"], "reference_id": r["reference_id"], "message": r["message"]})
    return {"poses": poses, "events": events}


def load_target_messages(path: Path) -> dict:
    """{topic: [message dict + "recv_s"]} from bridge_messages.jsonl (node_s) or target_recorder JSONL (recv_s)."""
    out: dict = {}
    for line in open(path):
        r = json.loads(line)
        m = json.loads(r["data"])
        m["recv_s"] = float(r.get("node_s", r.get("recv_s")))
        m["stamp_s"] = m["stamp"]["sec"] + m["stamp"]["nanosec"] * 1e-9
        out.setdefault(r["topic"], []).append(m)
    return out


def load_controller_log(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return []
    cols = {k: next((c for c in v if c in rows[0]), None) for k, v in CONTROLLER_COLUMNS.items()}
    if cols["time"] is None:
        raise ValueError(f"{path}: no time column ({CONTROLLER_COLUMNS['time']})")

    def num(r, k):
        try:
            return float(r[k])
        except (KeyError, TypeError, ValueError):
            return float("nan")
    out = []
    for r in rows:
        row = {"t_s": num(r, cols["time"]), "state": r.get("state", ""), "reason": r.get("reason", ""),
               "target_id": r.get("target_id", ""), "stamp_s": num(r, cols["stamp"]) if cols["stamp"] else float("nan"),
               "target_age_s": num(r, "target_age_s")}
        for name in ("tool", "desired", "command"):
            v = np.array([num(r, f"{name}_{a}_m") for a in "xyz"])
            row[name] = v if np.isfinite(v).all() else None
        out.append(row)
    return out


def load_session(d: Path, arms: dict[str, Path] | None = None) -> dict:
    tracker = _first(d, "rigid/rigid_outputs.csv", "rigid_outputs.csv")
    targets = _first(d, "rigid/bridge/bridge_messages.jsonl", "bridge/bridge_messages.jsonl", "targets.jsonl")
    manifest = _first(d, "manifest.json", "session/manifest.json")
    run_config = _first(d, "rigid/run_config.json", "run_config.json")
    if tracker is None and targets is None:
        raise SystemExit(f"{d}: neither a tracker log (rigid/rigid_outputs.csv) nor target messages found")
    return {"dir": d, "tracker": load_tracker_log(tracker) if tracker else None, "tracker_path": tracker,
            "targets": load_target_messages(targets) if targets else {}, "targets_path": targets,
            "manifest": json.loads(manifest.read_text()) if manifest else None,
            "run_config": json.loads(run_config.read_text()) if run_config else None,
            "controllers": {k: load_controller_log(Path(v)) for k, v in (arms or {}).items()},
            "controller_paths": {k: str(v) for k, v in (arms or {}).items()}}


# ------------------------------------------------------------------ analysis (ROS-free, tested)
def _q(x) -> dict | None:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return None if not len(x) else {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()), "n": int(len(x))}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[a, b) index runs where mask is True."""
    out, a = [], None
    for i, m in enumerate(mask):
        if m and a is None:
            a = i
        elif not m and a is not None:
            out.append((a, i))
            a = None
    if a is not None:
        out.append((a, len(mask)))
    return out


def tracking_summary(tracker: dict) -> dict:
    p = tracker["poses"]
    if not p:
        return {"pose_attempts": 0}
    t = np.array([x["stamp_s"] for x in p])
    v = np.array([x["valid"] for x in p])
    outages = []
    for a, b in _runs(~v):
        end = t[b] if b < len(t) else t[-1]
        outages.append({"start_s": float(t[a]), "duration_s": float(end - t[a]), "attempts": int(b - a),
                        "reasons": sorted({p[i]["reason"][:40] for i in range(a, b)})[:4]})
    refs = []
    for x in p:
        if not refs or refs[-1]["reference_id"] != x["reference_id"]:
            refs.append({"reference_id": x["reference_id"], "first_s": x["stamp_s"], "attempts": 0, "valid": 0})
        refs[-1]["attempts"] += 1
        refs[-1]["valid"] += int(x["valid"])
    ev = {}
    for e in tracker["events"]:
        key = e["state"] or "event"
        ev[key] = ev.get(key, 0) + 1
    dt = np.diff(t)
    return {"pose_attempts": len(p), "valid_share": float(v.mean()), "duration_s": float(t[-1] - t[0]),
            "pose_rate_hz": float(len(p) / (t[-1] - t[0])) if t[-1] > t[0] else None,
            "longest_outage_s": max((o["duration_s"] for o in outages), default=0.0), "outages": outages,
            "latency_ms": _q([x["latency_ms"] for x in p]), "processing_ms": _q([x["processing_ms"] for x in p]),
            "max_pose_interval_s": float(dt.max()) if len(dt) else None, "references": refs, "event_states": ev}


def still_intervals(t: np.ndarray, P: np.ndarray, *, window_s: float = 1.0, max_range_mm: float = 1.0,
                    min_length_s: float = 2.0) -> list[tuple[int, int]]:
    """Still intervals [a, b) of an ESTIMATED trajectory: every sample whose centred window of window_s has an xyz
    range below max_range_mm counts as still (the estimate's own stillness: there is no ground truth in the lab)."""
    still = np.zeros(len(t), bool)
    for i in range(len(t)):
        m = np.abs(t - t[i]) <= window_s / 2
        still[i] = m.sum() >= 3 and float(np.ptp(P[m], axis=0).max()) * 1000 <= max_range_mm
    return [(a, b) for a, b in _runs(still) if t[b - 1] - t[a] >= min_length_s]


def instrument_summary(msgs: list[dict], *, still_kw: dict | None = None, max_age_s: float = 0.5) -> dict:
    """One instrument's target messages: per arming (target_id) displacement, validity, age, jitter, recovery jumps."""
    msgs = sorted(msgs, key=lambda m: (m["recv_s"], m["seq"]))
    out = {"messages": len(msgs), "valid_share": float(np.mean([m["valid"] for m in msgs])) if msgs else None,
           "target_ids": [], "segments": []}
    ages = [m["recv_s"] - m["stamp_s"] for m in msgs if m["valid"]]
    out["age_at_receipt_s"] = _q(ages)
    out["older_than_max_age"] = int(sum(a > max_age_s for a in ages))
    jit, jumps = [], []
    for tid in dict.fromkeys(m["target_id"] for m in msgs):          # arming order
        seg = [m for m in msgs if m["target_id"] == tid]
        val = [m for m in seg if m["valid"]]
        s = {"target_id": tid, "messages": len(seg), "valid": len(val), "invalid": len(seg) - len(val)}
        if val:
            t = np.array([m["stamp_s"] for m in val])
            P = np.array([m["position"] for m in val])
            disp = (P - P[0]) * 1000
            s.update(first_s=float(t[0]), last_s=float(t[-1]), max_displacement_mm=float(np.linalg.norm(disp, axis=1).max()),
                     frame_id=val[0]["frame_id"])
            stills = still_intervals(t, P, **(still_kw or {}))
            s["still_intervals"] = []
            for a, b in stills:
                dev = np.linalg.norm(P[a:b] - P[a:b].mean(0), axis=1) * 1000
                sd = (P[a:b].std(0) * 1000).tolist()
                s["still_intervals"].append({"start_s": float(t[a]), "duration_s": float(t[b - 1] - t[a]), "std_mm_xyz": sd,
                                             "p95_dev_mm": float(np.percentile(dev, 95))})
                jit.append(float(np.percentile(dev, 95)))
            # recovery consistency: the jump between the last valid before and the first valid after each invalid gap
            # of this arming, reported with the gap length (only meaningful where the liver was still across the gap)
            flags = [m["valid"] for m in seg]
            for a, b in _runs(~np.array(flags)):
                if a > 0 and b < len(seg):
                    p0, p1 = np.array(seg[a - 1]["position"]), np.array(seg[b]["position"])
                    jumps.append({"target_id": tid, "gap_start_s": seg[a - 1]["stamp_s"], "gap_s": seg[b]["stamp_s"] - seg[a - 1]["stamp_s"],
                                  "jump_mm": float(np.linalg.norm(p1 - p0) * 1000)})
        out["segments"].append(s)
        out["target_ids"].append(tid)
    out["still_p95_dev_mm"] = _q(jit)
    out["recovery_jumps"] = jumps
    return out


def controller_summary(rows: list[dict], msgs: list[dict] | None = None) -> dict:
    """State intervals, following error |tool - desired| (controller frame, same row), target age, identity match."""
    if not rows:
        return {"rows": 0}
    t = np.array([r["t_s"] for r in rows])
    st = [r["state"] for r in rows]
    intervals = []
    for i, s in enumerate(st):
        if not intervals or intervals[-1]["state"] != s:
            intervals.append({"state": s, "start_s": float(t[i]), "end_s": float(t[i]), "reason": rows[i]["reason"][:60]})
        intervals[-1]["end_s"] = float(t[i])
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    share = {s: float(np.mean([x == s for x in st])) for s in dict.fromkeys(st)}
    fe = [float(np.linalg.norm(r["tool"] - r["desired"]) * 1000) for r in rows if r["tool"] is not None and r["desired"] is not None]
    fe_follow = [float(np.linalg.norm(r["tool"] - r["desired"]) * 1000) for r in rows
                 if r["state"] == "FOLLOW" and r["tool"] is not None and r["desired"] is not None]
    out = {"rows": len(rows), "duration_s": float(t[-1] - t[0]), "state_share": share,
           "intervals": [dict(i, duration_s=i["end_s"] - i["start_s"] + dt) for i in intervals],
           "hold_intervals": sum(i["state"] == "HOLD" for i in intervals), "fault": next((i for i in intervals if i["state"] == "FAULT"), None),
           "following_error_mm": _q(fe), "following_error_follow_mm": _q(fe_follow),
           "target_age_s": _q([r["target_age_s"] for r in rows])}
    if msgs is not None:                                 # identity / stamp join with what the bridge actually sent
        sent = {(m["target_id"], round(m["stamp_s"], 6)) for m in msgs}         # valid or valid:false: both were sent
        used = {(r["target_id"], round(r["stamp_s"], 6)) for r in rows if r["target_id"] and np.isfinite(r["stamp_s"])}
        out["controller_target_ids"] = sorted({r["target_id"] for r in rows if r["target_id"]})
        out["used_messages_not_sent_by_bridge"] = len(used - sent)
        out["used_messages_matched"] = len(used & sent)
    return out


def analyse(session: dict, *, still_kw: dict | None = None) -> dict:
    rep = {"session": str(session["dir"]), "tracking": tracking_summary(session["tracker"]) if session["tracker"] else None,
           "instruments": {}, "controllers": {}}
    for topic, msgs in sorted(session["targets"].items()):
        rep["instruments"][topic] = instrument_summary(msgs, still_kw=still_kw)
    for arm, rows in session["controllers"].items():
        topic = next((tp for tp, ms in session["targets"].items() if any(m["target_id"].split("/")[0] == arm for m in ms)), None)
        rep["controllers"][arm] = controller_summary(rows, session["targets"].get(topic) if topic else None)
        rep["controllers"][arm]["target_topic"] = topic
    m = session["manifest"] or {}
    rep["provenance"] = {"manifest": {k: m.get(k) for k in ("git_commit", "git_uncommitted", "tracking_config", "rigid_config",
                                                            "calibration", "created_unix", "end")} if m else None,
                         "run_config": session["run_config"], "tracker_log": str(session["tracker_path"]),
                         "target_messages": str(session["targets_path"]), "controller_logs": session["controller_paths"]}
    notes = []
    if m and "end" not in m:
        notes.append("the session manifest has no end record: the recording did not finish cleanly (inspect the bag)")
    if not session["controllers"]:
        notes.append("no controller log given: tool trajectories, following error and controller states are not reported")
    if m and str((m.get("calibration") or {}).get("status", "")).startswith("provisional"):
        notes.append("the calibration is PROVISIONAL")
    rep["notes"] = notes + ["following error is relative to the ESTIMATED goal (the controller's desired position), "
                            "not independently verified anatomical accuracy"]
    return rep


# ------------------------------------------------------------------ figures and report
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def figures(session: dict, rep: dict, out: Path) -> list[str]:
    plt = _plt()
    names = []
    t0 = min([p["stamp_s"] for p in (session["tracker"] or {"poses": []})["poses"]] +
             [m["stamp_s"] for ms in session["targets"].values() for m in ms] or [0.0])
    topics = sorted(session["targets"])
    arm_of = {tp: (session["targets"][tp][0]["target_id"].split("/")[0] if session["targets"][tp] else tp) for tp in topics}
    # 1. per instrument: estimated target displacement (+ desired / tool displacement with a controller log)
    if topics:
        fig, axs = plt.subplots(len(topics), 1, figsize=(11, 3.0 * len(topics)), squeeze=False)
        for ax, tp in zip(axs[:, 0], topics):
            for tid in rep["instruments"][tp]["target_ids"]:
                val = [m for m in session["targets"][tp] if m["target_id"] == tid and m["valid"]]
                if not val:
                    continue
                samples = [m for m in session["targets"][tp] if m["target_id"] == tid]
                t = np.array([m["stamp_s"] for m in samples]) - t0
                points = [m["position"] if m["valid"] else np.full(3, np.nan) for m in samples]
                P = (np.asarray(points) - val[0]["position"]) * 1000
                for k, (a, c) in enumerate(zip("xyz", ("#1f77b4", "#2ca02c", "#9467bd"))):
                    # gaps (invalid or missing) are left as gaps: a new line piece after each invalid interval
                    tt, pp = _gapped(t, P[:, k], 0.5)
                    ax.plot(tt, pp, color=c, lw=1.4, label=f"target {a}" if tid == rep["instruments"][tp]["target_ids"][0] else None)
            rows = session["controllers"].get(arm_of[tp])
            if rows:
                # the controller works in ITS frame (e.g. the robot base): its trajectories are shown as distance from
                # their first value, on the acquisition time axis through the stamps of the targets it used
                t_c0, off = rows[0]["t_s"], _ctrl_offset(session, arm_of[tp], t0)
                for key, style, label in (("desired", dict(color="#444", ls="--"), "|desired - desired at start| (controller frame)"),
                                          ("tool", dict(color="#d07020"), "|tool - tool at start| (controller frame)")):
                    pts = [(k, r["t_s"], r[key]) for k, r in enumerate(rows) if r[key] is not None]
                    if pts:
                        idx = np.array([p[0] for p in pts])
                        tt = np.array([p[1] for p in pts]) - t_c0 + off
                        yy = np.linalg.norm(np.array([p[2] for p in pts]) - pts[0][2], axis=1) * 1000
                        cut = np.nonzero(np.diff(idx) > 1)[0] + 1           # rows without a value (e.g. HOLD): a gap
                        ax.plot(np.insert(tt, cut, np.nan), np.insert(yy, cut, np.nan), lw=1, label=label, **style)
            ax.set_ylabel("mm")
            ax.set_title(f"{arm_of[tp]} ({tp}): estimated anatomical target displacement since arming (left optical axes)", loc="left")
            ax.legend(loc="upper right", fontsize=7, ncol=3)
        axs[-1, 0].set_xlabel("acquisition time since session start (s)")
        fig.tight_layout()
        fig.savefig(out / "1_target_trajectories.png", dpi=150)
        plt.close(fig)
        names.append("1_target_trajectories.png")
    # 2. following error per arm
    if session["controllers"]:
        fig, ax = plt.subplots(figsize=(11, 3.2))
        for arm, rows in session["controllers"].items():
            r2 = [r for r in rows if r["tool"] is not None and r["desired"] is not None]
            if r2:
                t = np.array([r["t_s"] for r in r2])
                ax.plot(t - rows[0]["t_s"] + _ctrl_offset(session, arm, t0), [np.linalg.norm(r["tool"] - r["desired"]) * 1000 for r in r2], lw=1.2, label=arm)
        ax.set_ylabel("|tool - desired| (mm)")
        ax.set_xlabel("time since session start (s)")
        ax.set_title("Following error relative to the ESTIMATED goal (controller frame; not anatomical accuracy)", loc="left")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "2_following_error.png", dpi=150)
        plt.close(fig)
        names.append("2_following_error.png")
    # 3. timeline: tracking validity, publication per instrument, controller state per arm, reference changes
    lanes = []
    if session["tracker"]:
        lanes.append("tracking")
    lanes += [f"published {arm_of[tp]}" for tp in topics] + [f"controller {a}" for a in session["controllers"]]
    if lanes:
        fig, ax = plt.subplots(figsize=(11, 0.55 * len(lanes) + 1.4))
        y = 0
        if session["tracker"]:
            p = session["tracker"]["poses"]
            t = np.array([x["stamp_s"] for x in p]) - t0
            v = np.array([x["valid"] for x in p])
            # each attempt colours the time until the next one, at most 0.5 s: no attempts (no images) stay blank
            for k in range(len(t)):
                dur = min((t[k + 1] - t[k]) if k + 1 < len(t) else 0.1, 0.5)
                ax.broken_barh([(t[k], dur)], (y - 0.35, 0.7), color="#2a9d55" if v[k] else "#d03030", lw=0)
            last = None
            for x in p:
                if x["reference_id"] != last:
                    ax.axvline(x["stamp_s"] - t0, color="#555", lw=0.8, ls=":")
                    ax.text(x["stamp_s"] - t0, len(lanes) - 0.4, f"ref {x['reference_id']}", fontsize=7, color="#555")
                    last = x["reference_id"]
            y += 1
        for tp in topics:
            ms = sorted(session["targets"][tp], key=lambda m: m["recv_s"])
            for m in ms:
                ax.plot(m["stamp_s"] - t0, y, "|", color="#2a9d55" if m["valid"] else "#d03030", ms=9 if not m["valid"] else 6)
            y += 1
        for arm, rows in session["controllers"].items():
            off = _ctrl_offset(session, arm, t0)
            if not rows:
                y += 1
                continue
            tr = rows[0]["t_s"]
            for iv in rep["controllers"][arm]["intervals"]:
                ax.broken_barh([(iv["start_s"] - tr + off, max(iv["duration_s"], 0.01))], (y - 0.35, 0.7),
                               color=STATE_COLOURS.get(iv["state"], "#999"))
            y += 1
        ax.set_yticks(range(len(lanes)), lanes)
        ax.set_xlabel("time since session start (s)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLOURS.values()]
        ax.legend(handles, [f"{s} (controller)" for s in STATE_COLOURS], fontsize=7, ncol=4, loc="lower right")
        ax.set_title("Timeline: tracking valid (green) / not (red), published target messages (red = valid:false), controller states",
                     loc="left")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(out / "3_timeline.png", dpi=150)
        plt.close(fig)
        names.append("3_timeline.png")
    # 4. latency and target age
    if session["tracker"] and session["tracker"]["poses"]:
        fig, axs = plt.subplots(1, 2, figsize=(11, 3))
        axs[0].hist([x["latency_ms"] for x in session["tracker"]["poses"] if np.isfinite(x["latency_ms"])], bins=40, color="#4a7ab0")
        axs[0].set_xlabel("tracker latency: image stamp -> pose (ms)")
        for tp in topics:
            axs[1].hist([(m["recv_s"] - m["stamp_s"]) * 1000 for m in session["targets"][tp] if m["valid"]], bins=40, alpha=0.6, label=arm_of[tp])
        axs[1].set_xlabel("target message age at bridge output (ms)")
        axs[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "4_latency.png", dpi=150)
        plt.close(fig)
        names.append("4_latency.png")
    return names


def _gapped(t: np.ndarray, y: np.ndarray, max_gap_s: float):
    """Insert NaN where samples are more than max_gap_s apart, so a plot never draws across an outage."""
    if len(t) < 2:
        return t, y
    cut = np.nonzero(np.diff(t) > max_gap_s)[0]
    return np.insert(t.astype(float), cut + 1, np.nan), np.insert(y.astype(float), cut + 1, np.nan)


def _ctrl_offset(session: dict, arm: str, t0: float) -> float:
    """Where the controller's first row sits on the acquisition time axis: the stamp of the first target it used
    (its own clock is not assumed to be the camera's)."""
    rows = session["controllers"].get(arm) or []
    first = next((r for r in rows if np.isfinite(r["stamp_s"])), None)
    if first is None:
        return 0.0
    return first["stamp_s"] - t0 - (first["t_s"] - rows[0]["t_s"])


def synchronized_view(session: dict, out: Path, tracking_config: str | None, max_frames: int = 400) -> str | None:
    """Left camera frames from ``export/`` (session_record.py export) with the estimated targets of the newest message
    at or before each frame's stamp (same acquisition clock) projected through the calibration. None without frames."""
    import cv2
    frames = sorted((session["dir"] / "export" / "left").glob("*.jpg")) if (session["dir"] / "export" / "left").exists() else []
    if not frames or not tracking_config:
        return None
    import yaml
    from liver_tracking.geometry.calibration import StereoCalibration
    cal = StereoCalibration.load(yaml.safe_load(Path(tracking_config).read_text())["calibration"])
    K, D = cal.K1, cal.D1
    msgs = {tp: sorted([m for m in ms], key=lambda m: m["stamp_s"]) for tp, ms in session["targets"].items()}
    cols = [(255, 255, 0), (255, 0, 255), (0, 200, 255)]
    writer, size = None, None
    for f in frames[:max_frames]:
        stamp = int(f.stem) * 1e-9
        img = cv2.imread(str(f))
        if img is None:
            continue
        for k, (tp, ms) in enumerate(sorted(msgs.items())):
            st = [m["stamp_s"] for m in ms]
            i = int(np.searchsorted(st, stamp + 1e-6)) - 1
            if i < 0 or stamp - ms[i]["stamp_s"] > 0.5 or not ms[i]["valid"]:      # nothing current: no marker drawn
                continue
            uv = cv2.projectPoints(np.array([ms[i]["position"]], float), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
            sx = img.shape[1] / cal.image_size[0]
            cv2.drawMarker(img, (int(uv[0] * sx), int(uv[1] * sx)), cols[k % 3], cv2.MARKER_CROSS, 28, 3)
            cv2.putText(img, ms[i]["target_id"], (int(uv[0] * sx) + 14, int(uv[1] * sx) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cols[k % 3], 2)
        cv2.putText(img, f"t = {stamp:.2f} (estimated targets; not ground truth)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if writer is None:
            size = (img.shape[1] // 2 * 2, img.shape[0] // 2 * 2)
            writer = cv2.VideoWriter(str(out / "5_synchronized_view.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, size)
        writer.write(cv2.resize(img, size))
    if writer is not None:
        writer.release()
        return "5_synchronized_view.mp4"
    return None


def report_md(rep: dict, figs: list[str]) -> str:
    L = [f"# Session results: {rep['session']}", ""]
    tr = rep["tracking"]
    L += ["## Summary", "", "| quantity | value |", "|---|---|"]
    if tr and tr.get("pose_attempts"):
        rate, latency = tr["pose_rate_hz"], tr["latency_ms"]
        rate_text = f"{rate:.1f} Hz over {tr['duration_s']:.1f} s" if rate is not None else "unavailable"
        latency_text = f"{latency['median']:.0f} / {latency['p95']:.0f} ms" if latency else "unavailable"
        L += [f"| tracking: valid pose attempts | {100 * tr['valid_share']:.1f} % of {tr['pose_attempts']} |",
              f"| tracking: all pose attempts, rate | {rate_text} |",
              f"| tracking: longest outage | {tr['longest_outage_s']:.2f} s ({len(tr['outages'])} outages) |",
              f"| tracker attempt latency median / p95 | {latency_text} |",
              f"| references | {', '.join(str(r['reference_id']) for r in tr['references'])} |"]
    for tp, s in rep["instruments"].items():
        age = s["age_at_receipt_s"] or {}
        jit = s["still_p95_dev_mm"]
        L += [f"| {tp}: messages / valid | {s['messages']} / {100 * (s['valid_share'] or 0):.1f} % (ids {', '.join(s['target_ids'])}) |",
              f"| {tp}: age at bridge output median / p95 | {1000 * age.get('median', float('nan')):.0f} / {1000 * age.get('p95', float('nan')):.0f} ms |",
              f"| {tp}: still-interval jitter (p95 deviation, median over intervals) | " +
              (f"{jit['median']:.2f} mm over {jit['n']} intervals |" if jit else "no still interval >= 2 s |"),
              f"| {tp}: max displacement per arming | " + ", ".join(f"{x.get('max_displacement_mm', float('nan')):.1f} mm" for x in s["segments"]) + " |"]
    for arm, c in rep["controllers"].items():
        if not c.get("rows"):
            continue
        fe = c["following_error_follow_mm"] or {}
        L += [f"| controller {arm}: state share | " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in c["state_share"].items()) + " |",
              f"| controller {arm}: following error in FOLLOW median / p95 / max | {fe.get('median', float('nan')):.2f} / {fe.get('p95', float('nan')):.2f} / {fe.get('max', float('nan')):.2f} mm |",
              f"| controller {arm}: HOLD intervals / FAULT | {c['hold_intervals']} / {c['fault']['reason'] if c['fault'] else 'none'} |"]
        if "used_messages_matched" in c:
            L.append(f"| controller {arm}: target messages matched to the bridge's | {c['used_messages_matched']} (unmatched {c['used_messages_not_sent_by_bridge']}) |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    if tr and tr.get("outages"):
        L += ["", "## Tracking outages (longest first)", "", "| start s | duration s | attempts | reasons |", "|---|---|---|---|"]
        for o in sorted(tr["outages"], key=lambda o: -o["duration_s"])[:10]:
            L.append(f"| {o['start_s']:.2f} | {o['duration_s']:.2f} | {o['attempts']} | {'; '.join(o['reasons'])} |")
    jumps = [j for s in rep["instruments"].values() for j in s["recovery_jumps"]]
    if jumps:
        L += ["", "## Position jumps across invalid gaps (recovery consistency; meaningful where the liver was still)", "",
              "| target id | gap start s | gap s | jump mm |", "|---|---|---|---|"]
        L += [f"| {j['target_id']} | {j['gap_start_s']:.2f} | {j['gap_s']:.2f} | {j['jump_mm']:.2f} |" for j in jumps[:20]]
    L += ["", "## Figures", ""] + [f"- [{f}]({f})" for f in figs]
    p = rep["provenance"]
    L += ["", "## Provenance", "", "```", json.dumps(p, indent=1, default=str)[:4000], "```"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--arm", action="append", default=[], help="NAME=control_log.csv (one per instrument)")
    ap.add_argument("--tracking-config", help="for the synchronized view (calibration); default: the manifest's")
    ap.add_argument("--out", type=Path, help="default: <session>/report")
    a = ap.parse_args(argv)
    arms = dict(x.split("=", 1) for x in a.arm)
    session = load_session(a.session, {k: Path(v) for k, v in arms.items()})
    out = a.out or a.session / "report"
    out.mkdir(parents=True, exist_ok=True)
    rep = analyse(session)
    figs = figures(session, rep, out)
    tc = (session["manifest"] or {}).get("tracking_config")
    tcfg = a.tracking_config or (tc.get("path") if isinstance(tc, dict) else tc)
    v = synchronized_view(session, out, tcfg)
    if v:
        figs.append(v)
    (out / "summary.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / "REPORT.md").write_text(report_md(rep, figs))
    print((out / "REPORT.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
