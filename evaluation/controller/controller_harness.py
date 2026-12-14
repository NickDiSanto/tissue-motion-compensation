"""Replay recorded target messages through the supervisor and a synthetic plant.

Frame transforms and feedback are synthetic. The preview barrier can veto proposals.
This driver writes numerical traces only.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from liver_tracking.control import core as controller_core

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/control/controller.json"
ENTRY_POINT_VISION_MODE = "continuous"


def rotation(axis, deg) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.radians(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def homogeneous(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


@dataclass
class SyntheticRig:
    """SYNTHETIC frames (not a calibration): left optical -> world -> PSM base, both non-identity."""
    world_from_left: np.ndarray = field(default_factory=lambda: homogeneous(rotation([1, -2, 0.5], 120), [0.05, -0.30, 0.90]))
    base_from_world: np.ndarray = field(default_factory=lambda: homogeneous(rotation([0.3, 0.2, 1], -65), [-0.13, -0.40, -0.88]))
    initial_offset_base_m: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.005]))
    label: str = "SYNTHETIC camera-to-base transform and ideal position-servo plant (not AMBF, not a robot)"

    def to_base(self, p_left: np.ndarray) -> np.ndarray:
        T = self.base_from_world @ self.world_from_left
        return T[:3, :3] @ p_left + T[:3, 3]

    def to_left(self, p_base: np.ndarray) -> np.ndarray:
        """Inverse of ``to_base`` (for drawing a virtual tool in the camera image)."""
        T = np.linalg.inv(self.base_from_world @ self.world_from_left)
        return T[:3, :3] @ p_base + T[:3, 3]



def controller_settings(core, controller_json: Path, overrides: dict | None = None):
    cfg = json.loads(Path(controller_json).read_text())
    cfg.update({k: v for k, v in (overrides or {}).items() if k not in core.Settings.__dataclass_fields__})
    params = {k: v for k, v in cfg.items() if k in core.Settings.__dataclass_fields__}
    params.update({k: v for k, v in (overrides or {}).items() if k in core.Settings.__dataclass_fields__})
    return cfg, params


def run(messages: list[tuple[float, str]], *, core=None, rig: SyntheticRig | None = None,
        controller_json: Path = DEFAULT_CONFIG, settings: dict | None = None,
        dt: float = 0.01, tail_s: float = 2.0, preview_barrier: bool = False, truth=None,
        restart_after_s: float | None = None) -> tuple[list[dict], dict]:
    """messages: (receipt time on the controller's clock [s], liver_target/v1 JSON), any order.
    truth: optional callable now_s -> TRUE target position (left optical, m) for evaluation only.
    Returns per-tick rows and a summary. The controller runs at 1/dt from the first message."""
    core = core or controller_core
    rig = rig or SyntheticRig()
    cfg, params = controller_settings(core, controller_json, settings)
    if "mode" not in (settings or {}):
        params["mode"] = ENTRY_POINT_VISION_MODE
    max_initial = float(cfg.get("max_initial_offset_m", float("inf")))
    messages = sorted(messages)
    if not messages:
        raise ValueError("no messages")
    parsed, parse_errors = [], 0
    for recv, data in messages:
        try:
            parsed.append((recv, core.Target.from_json(data)))
        except (ValueError, KeyError, TypeError) as e:     # the controller's own schema checks
            parse_errors += 1
            parsed.append((recv, e))
    radius, max_err = float(cfg["workspace_radius_about_start_m"]), float(cfg["max_allowed_tracking_error_m"])
    sup, offset, tool, last_cmd, rows, k = None, None, None, None, [], 0
    first_valid = next(((r, m) for r, m in parsed if not isinstance(m, Exception) and m.valid), None)
    if first_valid is None:
        raise ValueError("no valid target message")
    t, t_end = parsed[0][0], parsed[-1][0] + tail_s
    latest, events, fault = None, [], None
    new_identity_since = None
    while t <= t_end:
        while k < len(parsed) and parsed[k][0] <= t:
            latest = parsed[k][1]
            k += 1
        valid_target = latest is not None and not isinstance(latest, Exception) and latest.valid
        # OPERATOR restart (modelled): only after the identity-change FAULT, a delay, and a valid target of the new identity
        if sup is not None and restart_after_s is not None and sup.fault and "identity" in sup.fault and valid_target \
                and latest.target_id != sup.identity:
            new_identity_since = t if new_identity_since is None else new_identity_since
            if t - new_identity_since >= restart_after_s:
                events.append((t, "controller restarted (operator)", f"new target {latest.target_id}"))
                sup, fault, new_identity_since, last_cmd = None, None, None, None
        if sup is None and valid_target:
            # ARMING: offset from the same target that is tracked afterwards (no constant bias); after a restart the
            # tool stays where it is and the offset is re-initialized from it
            p0 = rig.to_base(np.asarray(latest.position, float)) if latest.frame == "left_optical" else None
            if p0 is None:
                raise ValueError(f"harness supports frame left_optical, got {latest.frame}")
            tool = p0 + rig.initial_offset_base_m if tool is None else tool
            offset = tool - p0
            if np.linalg.norm(offset) > max_initial:
                raise ValueError("initial tool-to-target distance exceeds the controller's max_initial_offset_m")
            p = dict(params, lower=tuple(np.minimum(tool, p0) - radius), upper=tuple(np.maximum(tool, p0) + radius))
            sup = core.Supervisor(core.Settings(**p), offset)
            events.append((t, "armed", f"offset {np.round(offset * 1000, 3).tolist()} mm (base frame)"))
        if sup is None:
            t += dt
            continue
        if last_cmd is not None:
            tool = last_cmd.copy()                         # ideal servo: reached one tick later
        target = None if isinstance(latest, Exception) else latest
        if isinstance(latest, Exception):
            d = sup.invalidate(f"malformed target message: {latest}")
        else:
            d = sup.step(target, tool, t, t, dt, rig.world_from_left, rig.base_from_world)
        if d.desired is not None and np.linalg.norm(d.desired - tool) > max_err:
            d = sup.fail("following discrepancy exceeds configured bound")    # ambf_follow.py check
        if preview_barrier and d.command is not None:
            d = sup.fail("Safety preview blocked (ambf_follow.py preview-only barrier)")
        last_cmd = d.command.copy() if d.command is not None else None
        if d.state == "FAULT" and fault is None:
            fault = (t, d.reason)
            events.append((t, "FAULT", d.reason))
        row = {"t_s": t, "state": d.state, "reason": d.reason, "seq": getattr(target, "seq", ""),
               "target_id": getattr(target, "target_id", ""), "target_stamp_s": getattr(target, "stamp", ""),
               "target_age_s": d.age if np.isfinite(d.age) else ""}
        tgt_base = rig.to_base(np.asarray(target.position, float)) if (target is not None and target.valid) else None
        true_desired = None
        if truth is not None:
            tp = truth(t)
            true_desired = rig.to_base(tp) + offset if tp is not None else None
        row["tool_left"] = rig.to_left(tool).tolist()                       # for drawing (camera frame)
        for name, v in (("target_base", tgt_base), ("desired", d.desired), ("command", d.command), ("tool", tool),
                        ("true_desired", true_desired)):
            for j, a in enumerate("xyz"):
                row[f"{name}_{a}_m"] = float(v[j]) if v is not None else ""
        rows.append(row)
        t += dt
    out = summarize(rows, parsed, events, parse_errors, rig)
    out["controller"] = {"dir": str(core.__file__), "mode": params["mode"], "limits": {k: params.get(k) for k in (
        "max_speed", "max_step", "max_lead", "jump_limit", "max_age", "stability_radius")}}
    return rows, out


def run_arms(streams: dict, rigs: dict, **kw) -> dict:
    """Two (or more) ISOLATED single-arm controllers: {arm: (rows, summary)} for {arm: messages}, {arm: rig}."""
    core = kw.pop("core", None) or controller_core
    return {arm: run(msgs, core=core, rig=rigs[arm], **kw) for arm, msgs in streams.items()}


def summarize(rows, parsed, events, parse_errors, rig) -> dict:
    states = [r["state"] for r in rows]
    n = max(len(states), 1)
    valid = [m for _, m in parsed if not isinstance(m, Exception) and m.valid]
    ages = np.array([recv - m.stamp for recv, m in parsed if not isinstance(m, Exception)])

    def vec(r, name):
        return np.array([r[f"{name}_{a}_m"] for a in "xyz"], float) if r[f"{name}_x_m"] != "" else None

    lag = [np.linalg.norm(vec(r, "desired") - vec(r, "tool")) * 1000 for r in rows if vec(r, "desired") is not None]
    true_err = [np.linalg.norm(vec(r, "true_desired") - vec(r, "tool")) * 1000 for r in rows if vec(r, "true_desired") is not None]
    # target motion between consecutive valid messages (frame-independent: norms survive rigid transforms)
    P = np.array([m.position for m in valid]) if valid else np.zeros((0, 3))
    T = np.array([m.stamp for m in valid]) if valid else np.zeros(0)
    jumps = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1000 if len(P) > 1 else np.zeros(0)
    speed = jumps / np.maximum(np.diff(T), 1e-3) if len(P) > 1 else np.zeros(0)
    out = {
        "plant": rig.label,
        "target_motion": {"jumps_over_15mm": int((jumps > 15).sum()), "max_jump_mm": float(jumps.max()) if len(jumps) else None,
                          "speed_mm_s_p50": float(np.median(speed)) if len(speed) else None,
                          "speed_mm_s_p95": float(np.percentile(speed, 95)) if len(speed) else None,
                          "share_of_intervals_over_3mm_s": float((speed > 3).mean()) if len(speed) else None},
        "messages": len(parsed), "valid_messages": len(valid), "invalid_messages": len(parsed) - len(valid) - parse_errors,
        "schema_rejections": parse_errors,
        "message_age_at_receipt_ms": {"median": float(np.median(ages) * 1000), "p95": float(np.percentile(ages, 95) * 1000),
                                      "max": float(ages.max() * 1000)} if len(ages) else None,
        "valid_messages_per_s": ((len(valid) - 1) / (valid[-1].stamp - valid[0].stamp)
                                 if len(valid) > 1 and valid[-1].stamp > valid[0].stamp else None),
        "control_ticks": len(rows),
        "state_share": {s: states.count(s) / n for s in ("FOLLOW", "HOLD", "REACQUIRE", "FAULT")},
        "hold_reasons": _count([r["reason"] for r in rows if r["state"] in ("HOLD", "REACQUIRE")]),
        "fault": next(({"t_s": t, "reason": why} for t, e, why in events if e == "FAULT"), None),
        "events": [{"t_s": t, "event": e, "detail": why} for t, e, why in events],
        "desired_minus_tool_mm": {"median": float(np.median(lag)), "p95": float(np.percentile(lag, 95)),
                                  "max": float(np.max(lag))} if lag else None,
        "tool_vs_true_target_mm": {"median": float(np.median(true_err)), "p95": float(np.percentile(true_err, 95)),
                                   "max": float(np.max(true_err))} if true_err else None,
    }
    return out


def _count(items) -> dict:
    out = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ------------------------------------------------------------------ message sources

def recorded_messages(path: Path, topic: str) -> list[tuple[float, str]]:
    """target_recorder JSONL: one {"recv_s", "topic", "data"} per line."""
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["topic"] == topic:
            out.append((float(r["recv_s"]), r["data"]))
    return out


def bridged_messages(bridge, observations, arm_at_s: float | None = None) -> list[tuple[float, str]]:
    """Offline use of the bridge: observations = [(receipt time, Observation)] in receipt order.
    Arms at the first receipt at or after arm_at_s (None: never; the caller arms)."""
    out = []
    for recv, obs in observations:
        for m in bridge.update(obs, recv):
            out.append((recv, m.data))
        if arm_at_s is not None and bridge.state != "armed" and recv >= arm_at_s and bridge.arm_count == 0:
            ok, _, msgs = bridge.arm(recv)
            out += [(recv, m.data) for m in msgs] if ok else []
    return out










def write(rows: list[dict], summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "control_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--messages", type=Path, required=True, help="target_recorder JSONL")
    ap.add_argument("--topic", default="/liver_tracking/target")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview-barrier", action="store_true")
    ap.add_argument("--truth", type=Path, help="CSV now_s,x,y,z, left optical metres, evaluation only")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} already holds results")
    msgs = recorded_messages(a.messages, a.topic)
    truth = None
    if a.truth:
        T = np.loadtxt(a.truth, delimiter=",", skiprows=1, ndmin=2)
        if T.shape[1] != 4 or not len(T) or not np.isfinite(T).all() or np.any(np.diff(T[:, 0]) <= 0):
            ap.error("--truth requires finite t,x,y,z rows in strictly increasing time order")
        truth = lambda now: T[np.searchsorted(T[:, 0], now, side="right") - 1, 1:4] if now >= T[0, 0] else None  # noqa: E731
    rows, summary = run(msgs, controller_json=a.config,
                        preview_barrier=a.preview_barrier, truth=truth)
    write(rows, summary, a.out)
    print(json.dumps({k: summary[k] for k in ("messages", "valid_messages", "state_share", "fault", "desired_minus_tool_mm")}, indent=1))


if __name__ == "__main__":
    main()
