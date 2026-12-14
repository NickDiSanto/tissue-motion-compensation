"""Score rigid anatomical targets against a recorded AMBF scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
import yaml

from liver_tracking.recordings.ambf import AmbfRecording, camera_rotation_from_config
from liver_tracking.geometry.calibration import StereoCalibration


def run_variant(tcfg: dict, calib: StereoCalibration, rec: AmbfRecording, rcfg: dict, start: int, *,
                stop: int | None = None) -> dict:
    """The node's runtime on every stereo pair from ``start`` (ideal clock), with per-pose diagnostics and wall cost."""
    import time
    from liver_tracking.tracking.learned import configured_tracker_factory
    from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
    from liver_tracking.tracking.conventional import Settings

    factory = configured_tracker_factory(rcfg)
    rt = RigidRuntime(tcfg, calib, RuntimeConfig(**rcfg.get("runtime", {})), Settings(**rcfg.get("features", {})),
                      tracker_factory=factory)
    poses, missing, ref_info = [], 0, None
    keep = ("n_inliers", "n_unique_inliers", "unique_inlier_landmarks", "n_learned", "in_learned", "n_track", "in_track",
            "n_direct", "in_direct", "n_keyframe", "in_keyframe", "sigma_conditional_mm", "reacquired", "learned_reason", "spread")
    for i in range(start, len(rec) if stop is None else stop):
        if not rec.available[i]:
            missing += 1
            continue
        L, Rimg = rec.read_pair(i)
        t = float(rec.timestamps_s[i])
        rt.add_right(Rimg, t)
        t0 = time.perf_counter()
        outs = rt.process_left(L, t, i)
        cost = time.perf_counter() - t0
        for o in outs:
            if o.kind == "pose":
                info = dict(o.values) if o.values else {}
                poses.append({"frame": i, "valid": bool(o.valid), "T": None if o.T is None else np.asarray(o.T).tolist(),
                              "reason": o.message, "cost_s": cost, **{k: info.get(k) for k in keep if k in info}})
        if ref_info is None and rt.tracker is not None:
            surf = rt.surface
            ref_info = {"frames": [int(f) for f in rt.reference_frames_used], "surface_points": int(np.isfinite(surf.X[..., 2]).sum()),
                        "tracker_info": {k: v for k, v in (rt.reference_info or {}).items() if isinstance(v, (int, float, str))},
                        "targets": {k: np.asarray(v).tolist() for k, v in rt.targets.items()}}
            view = getattr(rt.tracker, "ref_view", None)
            if view is not None:
                kp = view["keypoints"][0].cpu().numpy() if hasattr(view["keypoints"], "cpu") else np.asarray(view["keypoints"])[0]
                X = surf.lookup(kp)
                ref_info["learned_reference_keypoints"] = int(len(kp))
                ref_info["learned_reference_keypoints_with_depth"] = int(np.isfinite(X).all(1).sum())
    return {"poses": poses, "reference": ref_info, "missing_pairs": missing, "start": start,
            "learned_state": getattr(rt.tracker, "state", "off") if rt.tracker is not None else "no reference"}


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = Path(path).read_text().splitlines()
    V = np.array([[float(x) for x in l.split()[1:4]] for l in lines if l.startswith("v ")])
    F = np.array([[int(x.split("/")[0]) - 1 for x in l.split()[1:4]] for l in lines if l.startswith("f ")])
    return V, F


def _segments(rec: AmbfRecording, holds: list) -> list[dict]:
    """Holds and the motions between them, in time order, with frame ranges [a, b)."""
    segs, prev = [], 0
    for k, (a, b) in enumerate(holds):
        if a > prev:
            segs.append({"kind": "motion", "a": prev, "b": a})
        segs.append({"kind": "hold", "a": a, "b": b})
        prev = b
    if prev < len(rec):
        segs.append({"kind": "motion", "a": prev, "b": len(rec)})
    return segs


def truth_model(rec: AmbfRecording, ecfg: dict, calib: StereoCalibration) -> dict:
    """Body orientation and origin per frame in the rectified left camera (needs the evaluation config's camera pose
    and orientation convention); the reasons are recorded with the results."""
    from liver_tracking.recordings.ambf import body_pose_in_camera, camera_position_from_config
    o = ecfg.get("orientation") or {}
    if rec.orientation_world_xyzw is None:
        rec.set_orientation_convention(o["convention"])
    cpos = camera_position_from_config(ecfg["camera"])
    if cpos is None:
        raise ValueError("the evaluation config has no camera world POSITION (T_world_from_left_camera_ambf)")
    Rb, org = body_pose_in_camera(rec, camera_rotation_from_config(ecfg["camera"]), cpos, calib.R1,
                                  time_alignment=ecfg.get("primary_time_alignment", "recorded"))
    return {"Rb": Rb, "o": org, "convention": o.get("convention"), "convention_verified": bool(o.get("verified")),
            "camera_source": ecfg["camera"].get("source"), "time_alignment": ecfg.get("primary_time_alignment", "recorded")}


def mesh_points(tm: dict, calib: StereoCalibration, ref: int, mesh: Path) -> dict:
    """Mesh vertices visible at the reference (z-buffer), in the rectified camera at the reference; the two targets
    are the visible vertices nearest the image points at 30 % / 70 % of the liver's width on its middle row."""
    V, F = load_mesh(mesh)
    P = tm["o"][ref] + V @ tm["Rb"][ref].T
    K = calib.P1[:3, :3]
    uv = (P[:, :2] / P[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    w, h = calib.image_size
    zbuf = np.full((h, w), np.inf)
    ui, vi = np.round(uv).astype(int).T
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    import cv2
    for f in F:                                                     # triangle depth raster (nearest surface per pixel)
        tri = uv[f]
        x0, y0 = np.floor(tri.min(0)).astype(int)
        x1, y1 = np.ceil(tri.max(0)).astype(int)
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillConvexPoly(m, np.round(tri - [x0, y0]).astype(np.int32), 1)
        z = P[f, 2].mean()
        ys, xs = np.nonzero(m)
        ys, xs = ys + y0, xs + x0
        k = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        zbuf[ys[k], xs[k]] = np.minimum(zbuf[ys[k], xs[k]], z)
    vis = ok.copy()
    vis[ok] = P[ok, 2] <= zbuf[vi[ok], ui[ok]] + 0.002
    idx = np.nonzero(vis)[0]
    vu, vv = uv[idx, 0], uv[idx, 1]
    mid = np.median(vv)
    tg = {}
    for name, fx in (("PSM1 (mesh)", 0.3), ("PSM2 (mesh)", 0.7)):
        u0 = vu.min() + fx * np.ptp(vu)
        tg[name] = int(idx[np.argmin((vu - u0) ** 2 + (vv - mid) ** 2)])
    return {"V": V, "visible": idx, "targets": tg}


def score(runs: dict, rec: AmbfRecording, calib: StereoCalibration, ecfg: dict, mesh: Path, *, start: int = 0, stop: int | None = None,
          ok_mm: float = 2.0) -> dict:
    """Per variant and per phase: reliability (attempts, valid share, outages, frames within ok_mm with the held pose)
    separately from accuracy on valid poses (body origin = translation, rotation, mesh targets, all visible mesh
    vertices, the tracker's own targets), jitter and accuracy in holds, recovery, and cost per image."""
    from .segments import stationary_segments
    tm = truth_model(rec, ecfg, calib)
    stop = len(rec) if stop is None else stop
    h = ecfg["holds"]
    holds = stationary_segments(rec.position_world_m, half_window=int(h["half_window"]), min_net_motion_m=h["min_net_motion_mm"] / 1000,
                                min_length=int(h["min_length"]), orientations_rad=rec.orientation_world_rpy,
                                min_net_rotation_deg=h.get("min_net_rotation_deg"))
    first = max(max(r["reference"]["frames"]) for r in runs.values() if r.get("reference")) + 1
    frames = np.array([f for f in range(max(first, start), stop) if rec.available[f]])
    ref = start                                                     # liver still at every candidate's reference
    mp = mesh_points(tm, calib, ref, mesh)
    Rb, o = tm["Rb"], tm["o"]
    Rrel = np.einsum("nij,kj->nik", Rb, Rb[ref])                    # R(f) R(ref)^T
    # visibility of the reference-visible mesh vertices under the TRUE motion (independent of every tracker)
    Pvis = o[ref] + mp["V"][mp["visible"]] @ Rb[ref].T
    K = calib.P1[:3, :3]
    w, hh = calib.image_size
    vis = np.zeros(len(rec))
    depth_ratio = np.zeros(len(rec))
    for f in range(len(rec)):
        P = o[f] + (Pvis - o[ref]) @ Rrel[f].T
        uv = (P[:, :2] / P[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        vis[f] = np.mean((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < hh))
        depth_ratio[f] = np.median(Pvis[:, 2]) / np.median(P[:, 2])          # apparent scale vs the reference
    segs = _segments(rec, holds)
    for s in segs:
        a, b = s["a"], s["b"]
        do = (o[b - 1] - o[a]) * 1000
        ang = np.degrees(np.arccos(np.clip((np.trace(Rrel[b - 1] @ Rrel[a].T) - 1) / 2, -1, 1)))
        s.update(t0=float(rec.timestamps_s[a]), t1=float(rec.timestamps_s[b - 1]), d_cam_mm=do.round(1).tolist(),
                 rot_deg=float(ang), min_visible=float(vis[a:b].min()), depth_ratio_range=[float(depth_ratio[a:b].min()), float(depth_ratio[a:b].max())])
        if s["kind"] == "motion":
            parts = []
            for ax, nm in ((0, "lateral"), (1, "vertical"), (2, "depth")):
                if abs(do[ax]) > 5:
                    parts.append(f"{nm} {do[ax]:+.0f} mm")
            if ang > 1:
                parts.append(f"rotation {ang:.1f} deg")
            s["label"] = ", ".join(parts) or "small motion"
            if vis[a:b].min() < 0.97:
                s["label"] += f" (partly out of frame, {100 * vis[a:b].min():.0f} % visible)"
        else:
            s["label"] = f"hold at {float(np.linalg.norm(o[a] - o[ref]) * 1000):.0f} mm, {float(np.degrees(np.arccos(np.clip((np.trace(Rrel[a]) - 1) / 2, -1, 1)))):.1f} deg"
            if vis[a:b].min() < 0.97:
                s["label"] += f" (partly out of frame, {100 * vis[a:b].min():.0f} % visible)"
    pts_mesh = o[ref] + mp["V"] @ Rb[ref].T                         # every vertex at the reference (camera frame)
    tgt_idx = list(mp["targets"].values())
    true_o = o
    res = {"truth": {k: tm[k] for k in ("convention", "convention_verified", "camera_source", "time_alignment")},
           "segments": segs, "frames": [int(frames[0]), int(frames[-1]), int(len(frames))], "variants": {},
           "per_frame": {"t": rec.timestamps_s.tolist(), "visible": vis.tolist(), "depth_ratio": depth_ratio.tolist(),
                         "true_origin_mm": ((o - o[ref]) * 1000).tolist(),
                         "true_rot_deg": np.degrees(np.arccos(np.clip((np.trace(Rrel, axis1=1, axis2=2) - 1) / 2, -1, 1))).tolist(),
                         "true_targets_mm": {}, "est": {}}}
    for nm, j in mp["targets"].items():
        res["per_frame"]["true_targets_mm"][nm] = ((o[:, None] + np.einsum("nij,j->ni", Rrel, pts_mesh[j] - o[ref])[:, None])[:, 0] * 1000).tolist()
    for name, r in runs.items():
        est = {}
        if "icp" in r:
            for p in r["icp"]["poses"]:
                if p["valid"]:
                    T = np.eye(4)
                    T[:3, 3] = p["t"]
                    est[p["frame"]] = T
            attempts = {p["frame"] for p in r["icp"]["poses"]}
            costs = []
        else:
            for p in r["poses"]:
                if p["valid"]:
                    est[p["frame"]] = np.asarray(p["T"])
            attempts = {p["frame"] for p in r["poses"]}
            costs = [p["cost_s"] for p in r["poses"]]
        def err_at(T, f, P):                                         # P reference points (k,3) -> errors (k,) mm
            tp = o[f] + (P - o[ref]) @ Rrel[f].T
            return np.linalg.norm(P @ T[:3, :3].T + T[:3, 3] - tp, axis=1) * 1000
        rows = {}
        held, last = {}, None
        for f in frames:
            if f in est:
                last = est[f]
            held[f] = last
        def block(fs):
            fs = [f for f in fs if f in set(frames.tolist())]
            if not fs:
                return None
            v = [f for f in fs if f in est]
            eo = [err_at(est[f], f, o[ref][None])[0] for f in v]
            et = [err_at(est[f], f, pts_mesh[tgt_idx]).max() for f in v]
            es = [np.percentile(err_at(est[f], f, pts_mesh[mp["visible"]]), 95) for f in v]
            er = [np.degrees(np.arccos(np.clip((np.trace(est[f][:3, :3].T @ Rrel[f]) - 1) / 2, -1, 1))) for f in v] if "icp" not in r else []
            hv = [err_at(held[f], f, pts_mesh[tgt_idx]).max() if held[f] is not None else np.inf for f in fs]
            inv = np.array([f not in est for f in fs])
            longest, cur = 0, 0
            for k, bad in enumerate(inv):
                cur = cur + 1 if bad else 0
                longest = max(longest, cur)
            per_axis = np.median(np.abs([(est[f][:3, :3] @ o[ref] + est[f][:3, 3] - o[f]) * 1000 for f in v]), 0).tolist() if v else None
            q = lambda a: None if not len(a) else {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(np.max(a))}  # noqa: E731
            return {"frames": len(fs), "valid_share": float(1 - inv.mean()), "longest_outage_s": float(longest * np.median(np.diff(rec.timestamps_s))),
                    "within_ok_held": float(np.mean(np.array(hv) <= ok_mm)), "held_target_err_mm": q([x for x in hv if np.isfinite(x)]),
                    "translation_err_mm": q(eo), "translation_abs_xyz_median_mm": per_axis, "target_err_mm": q(et),
                    "surface_p95_err_mm": q(es), "rotation_err_deg": q(er)}
        res["variants"][name] = {"overall": block(frames.tolist()), "segments": [block(list(range(s["a"], s["b"]))) for s in segs],
                                 "reference": r.get("reference"), "learned_state": r.get("learned_state"), "calibration": r.get("calibration"),
                                 "cost_ms": None if not costs else {"median": float(np.median(costs) * 1000), "p95": float(np.percentile(costs, 95) * 1000)},
                                 "rejections": dict(__import__("collections").Counter(p["reason"] for p in r.get("poses", []) if not p["valid"]))}
        # hold jitter (estimated mesh-target positions, std per camera axis) and hold accuracy
        jit, hacc = [], []
        for s in segs:
            if s["kind"] != "hold":
                continue
            v = [f for f in range(s["a"], s["b"]) if f in est and f in set(frames.tolist())]
            if len(v) > 5:
                X = np.array([pts_mesh[tgt_idx] @ est[f][:3, :3].T + est[f][:3, 3] for f in v]) * 1000
                jit.append(X.std(0).mean(0))
                hacc.append(float(np.mean([err_at(est[f], f, pts_mesh[tgt_idx]).max() for f in v])))
        res["variants"][name]["hold_jitter_mm_xyz"] = np.median(jit, 0).tolist() if jit else None
        res["variants"][name]["hold_mean_target_err_mm"] = hacc
        res["per_frame"]["est"][name] = {"valid": [int(f in est) for f in range(len(rec))],
                                         "origin_mm": [None if f not in est else ((est[f][:3, :3] @ o[ref] + est[f][:3, 3] - o[ref]) * 1000).tolist() for f in range(len(rec))],
                                         "rot_deg": [None if f not in est else float(np.degrees(np.arccos(np.clip((np.trace(est[f][:3, :3]) - 1) / 2, -1, 1)))) for f in range(len(rec))],
                                         "targets_mm": {nm: [None if f not in est else ((pts_mesh[j] @ est[f][:3, :3].T + est[f][:3, 3]) * 1000).tolist() for f in range(len(rec))]
                                                        for nm, j in mp["targets"].items()},
                                         "diag": {f"{p['frame']}": {k: p.get(k) for k in ("n_learned", "in_learned", "n_track", "in_track", "unique_inlier_landmarks", "reason")}
                                                  for p in r.get("poses", [])}}
    res["mesh_targets_vertex"] = mp["targets"]
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path, help="AMBF recording directory containing liver_positions.csv and stereo pairs")
    parser.add_argument("--calibration", required=True, type=Path, help="camera calibration YAML for the recording")
    parser.add_argument("--truth-config", required=True, type=Path, help="simulator camera, body orientation and hold settings YAML")
    parser.add_argument("--mesh", required=True, type=Path, help="liver mesh used by the simulator truth model")
    parser.add_argument("--out", required=True, type=Path, help="new JSON score report with frame-wise truth and estimates")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--tracking-config", type=Path, help="replay the recording using the named profiles")
    modes.add_argument("--trusted-runs", type=Path, help="score a trusted original candidate-run pickle")
    parser.add_argument("--variant", action="append", required=True, metavar="LABEL=PROFILE_OR_ARCHIVE_KEY")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    try:
        variants = dict(spec.split("=", 1) for spec in args.variant)
    except ValueError:
        parser.error("use --variant LABEL=PROFILE_OR_ARCHIVE_KEY")
    if len(variants) != len(args.variant) or not all(variants) or not all(variants.values()):
        parser.error("each variant needs a unique nonempty label and an input")
    rec = AmbfRecording(args.recording)
    if not 0 <= args.start < (args.stop if args.stop is not None else len(rec)) <= len(rec):
        parser.error("invalid frame interval")
    calib = StereoCalibration.load(args.calibration)
    truth = yaml.safe_load(args.truth_config.read_text())
    cv2.setNumThreads(4)
    if args.trusted_runs:
        with args.trusted_runs.open("rb") as stream:
            saved = pickle.load(stream)
        runs = {name: saved[key] for name, key in variants.items()}
        if any(run["start"] != args.start for run in runs.values()):
            parser.error("the start frame must match the saved reference epoch")
    else:
        config = yaml.safe_load(args.tracking_config.read_text())
        runs = {name: run_variant(config, calib, rec, yaml.safe_load(Path(profile).read_text()),
                                  args.start, stop=args.stop)
                for name, profile in variants.items()}
    if any(not run.get("reference") for run in runs.values()):
        parser.error("at least one variant did not initialize its reference")
    if any(min(run["reference"]["frames"]) != args.start for run in runs.values()):
        parser.error("truth scoring requires each reference to start at --start; choose a shared still interval")
    if not any(rec.available[max(max(run["reference"]["frames"]) for run in runs.values()) + 1:args.stop]):
        parser.error("no available pairs after the latest reference")
    report = score(runs, rec, calib, truth, args.mesh, start=args.start, stop=args.stop)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
