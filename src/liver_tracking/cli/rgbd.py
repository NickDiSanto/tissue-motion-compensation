

"""RGB-D reference acquisition for the rigid tracker's ``reference_source: geometry`` (no ROS, no sensor SDK).

An RGB-D camera (e.g. an Intel RealSense D4xx) supplies colour images and depth. This module turns a short STILL
sequence of colour images plus depth ALIGNED to the colour pixel grid into the two files the tracker already reads:

  * a monocular calibration YAML (``calibration.monocular_calibration``: the colour camera's K, D; R1 = I), created
    once from the camera's reported intrinsics and afterwards only VERIFIED against them (never silently replaced);
  * a reference-geometry ``.npz`` (``runtime.load_reference_geometry``): the reference colour image and the organized
    point cloud in the colour camera's optical frame, metres, with the calibration's identity.

Conventions (the tracker's): metres internally, OpenCV optical axes (x right, y down, z forward), the cloud has one
point per RAW colour pixel (the tracker undistorts). Aligned depth is depth along the colour camera's optical axis.

Philosophy, as for the stereo reference: the reference is built only from a sequence in which the liver is verifiably
still (image motion and liver depth), and every check that fails is reported together, so the operator knows what to
change. Depth is aggregated per pixel over the sequence; a pixel keeps a depth only if it was measured in most frames
and its measurements agree. Nothing is interpolated or filled: missing and inconsistent pixels stay NaN, and depth
discontinuities are left to ``ReferenceSurface.from_xyz`` (which removes, never smooths, them). Measured depth that is
implausible for the liver (outside the configured range, or far from the liver's median depth inside the colour mask)
is removed and counted. Passing these checks says the geometry is CONSISTENT, not that it is metrically correct:
metric verification is a separate, recorded check (``metric_board_check``).

``liver-rgbd`` applies the same code to
recordings on disk (e.g. a RealSense dataset of rgb/ depth/ PNGs named by timestamp) and to verification data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace

import time

from pathlib import Path

import cv2
import numpy as np
import sys

from liver_tracking.configuration import load_yaml_mapping, mapping_section
from liver_tracking.geometry.calibration import StereoCalibration, calibration_id, calibration_status
from liver_tracking.recordings.rgbd import Recording, capture_from_recording, load_streams
from liver_tracking.reference.board import board_corner_points, metric_board_check
from liver_tracking.reference.organized import _jsonable, write_reference_npz
from liver_tracking.reference.rgbd import write_or_verify_calibration
from liver_tracking.visualization.rgbd import _target_sheet, report_capture


def _cmd_convert(a) -> int:
    tcfg = load_yaml_mapping(a.tracking_config)
    rec = Recording(a.recording, load_streams(a.streams))
    calib, created = write_or_verify_calibration(a.calibration, rec.calib)
    print(f"calibration {a.calibration}: {'created' if created else 'verified'} (id {calibration_id(calib)}; "
          f"{calibration_status(calib)})")
    res, _ = capture_from_recording(rec, a.start, tcfg, board=a.board)
    report_capture(res, Path(a.out).parent)
    if not res.ok:
        return 1
    write_reference_npz(a.out, res, calib)
    print(f"reference geometry -> {a.out}")
    return 0


def _cmd_evaluate(a) -> int:
    """Offline end-to-end check on a recording: capture the reference at --start (the same checks as live), load the
    written .npz through the tracker's own loader, track every later colour image, and summarize. Without a metric
    check these are functional results (validity, rate, still-period jitter, displacement CONSISTENCY), not accuracy."""
    from liver_tracking.tracking.learned import configured_tracker_factory
    from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
    from liver_tracking.reference.organized import load_reference_geometry
    from liver_tracking.tracking.conventional import Settings
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty (choose a new --out-dir)")
    out.mkdir(parents=True)
    tcfg = load_yaml_mapping(a.tracking_config)
    rcfg = load_yaml_mapping(a.rigid_config)
    rec = Recording(a.recording, load_streams(a.streams))
    calib = rec.calib
    calib.save(out / "calibration.yaml")
    res, _ = capture_from_recording(rec, a.start, tcfg)
    report_capture(res, out)
    if not res.ok:
        return 1
    write_reference_npz(out / "reference_geometry.npz", res, calib)
    g = load_reference_geometry(out / "reference_geometry.npz", calib)
    rt = RigidRuntime({**tcfg, "reference_source": "geometry"}, calib, RuntimeConfig(**mapping_section(rcfg, "runtime", source=a.rigid_config)),
                      Settings(**mapping_section(rcfg, "features", source=a.rigid_config)), tracker_factory=configured_tracker_factory(rcfg))
    ev = rt.set_reference_geometry(g["image"], g["xyz_m"], g["valid"], stamp=g["stamp"], frame_index=a.start)[0]
    print(ev.values.get("event"), "|", ev.message)
    if ev.values.get("event") != "reference_ready":
        return 1
    K = calib.P1[:, :3]
    rows = []
    first = a.start + res.diagnostics["frames_used"][1] - res.diagnostics["frames_used"][0] + 1
    for i in range(first, len(rec.names)):
        t0 = time.perf_counter()
        for o in rt.process_left(rec.colour(i), rec.stamp(i), i):
            if o.kind != "pose":
                continue
            row = {"frame": i, "t_s": rec.stamp(i), "valid": bool(o.valid), "proc_ms": 1000 * (time.perf_counter() - t0)}
            for n, d in (o.targets or {}).items():
                if o.valid:
                    p = np.asarray(d["now"], float)
                    uv = K @ p
                    row.update({f"{n}_x_m": p[0], f"{n}_y_m": p[1], f"{n}_z_m": p[2], f"{n}_u": uv[0] / uv[2],
                                f"{n}_v": uv[1] / uv[2],
                                f"{n}_disp_mm": 1000 * float(np.linalg.norm(d["displacement"]))})
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("frame", "t_s", "valid", "proc_ms"), k))
    with open(out / "poses.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    valid = [r for r in rows if r["valid"]]
    summary = {"recording": str(a.recording), "streams": str(a.streams), "rigid_config": str(a.rigid_config),
               "calibration_status": calibration_status(calib), "reference": _jsonable(
                   {k: v for k, v in rt.reference_info.items() if isinstance(v, (int, float, str, list))}),
               "pose_attempts": len(rows), "valid": len(valid),
               "proc_ms_median": float(np.median([r["proc_ms"] for r in rows])) if rows else None,
               "targets": list(rt.targets),
               "metric_status": "functional only unless calibration_status is 'verified' and displacement was measured"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    _target_sheet(rec, rows, list(rt.targets), K, res, out / "targets.jpg")
    print(json.dumps({k: v for k, v in summary.items() if k != "reference"}, indent=1))
    return 0

def _cmd_metric_board(a) -> int:
    """Board check from a reference-geometry .npz of a checkerboard (captured like a liver reference, with the
    board's own capture config) and the calibration it was written with. --record writes a COPY of the calibration
    with ``metric_verified`` only when every limit passes; the numbers (and so the calibration id) are unchanged."""
    from liver_tracking.reference.organized import load_reference_geometry
    calib = StereoCalibration.load(a.calibration)
    g = load_reference_geometry(a.npz, calib)
    cols, rows_ = (int(v) for v in a.pattern.lower().split("x"))
    r = metric_board_check(g["image"], g["xyz_m"], calib, (cols, rows_), a.square_mm / 1000.0)
    limits = {"scale_error_pct": a.max_scale_error_pct, "depth_over_pnp_pct": a.max_scale_error_pct,
              "plane_rms_mm": a.max_plane_rms_mm}
    r["limits"] = limits
    r["pass"] = bool(r.get("ok") and all(abs(r[k]) <= v for k, v in limits.items()))
    r.update(npz=str(a.npz), calibration=str(a.calibration), calibration_id=calibration_id(calib),
             date=time.strftime("%Y-%m-%d %H:%M"))
    out = Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(r), indent=1))
    print(json.dumps(_jsonable(r), indent=1))
    if a.record_verified:
        if not r["pass"]:
            print("NOT recorded: the check did not pass")
            return 1
        target = Path(a.record_verified)
        if target.exists() and target.resolve() != Path(a.calibration).resolve():
            raise SystemExit(f"{target} exists and is not the checked calibration (write a new file)")
        note = (f"checkerboard {cols}x{rows_} {a.square_mm} mm, {r['date']}: scale {r['scale_error_pct']:+.2f} %, depth vs "
                f"PnP {r['depth_over_pnp_pct']:+.2f} %, plane RMS {r['plane_rms_mm']:.2f} mm (report {out})")
        verified = replace(calib, meta={**calib.meta, "metric_verified": note})
        assert calibration_id(verified) == calibration_id(calib)          # only the record changes, never a number
        tmp = target.with_name(f".{target.name}.tmp")
        verified.save(tmp)
        os.replace(tmp, target)
        print(f"recorded -> {a.record_verified}: {note}")
    return 0 if r["pass"] else 1


def _cmd_board_corners(a) -> int:
    """Camera-frame checkerboard corners of a board capture, for the camera-to-KUKA registration
    (``liver_tracking.platforms.kuka.camera_base_fit``): a CSV with blank base columns to fill while touching corners, and an
    image with the corner indices. Camera points from depth (default) or from solvePnP with the measured square size.
    Corners without valid depth have blank camera columns: do not touch those."""
    from liver_tracking.reference.organized import load_reference_geometry
    calib = StereoCalibration.load(a.calibration)
    g = load_reference_geometry(a.npz, calib)
    cols, rows_ = (int(v) for v in a.pattern.lower().split("x"))
    found = board_corner_points(g["image"], g["xyz_m"], calib, (cols, rows_))
    if found is None:
        raise SystemExit(f"checkerboard {cols}x{rows_} inner corners not found")
    corners, _, P = found
    if a.square_mm:
        obj = np.zeros((rows_ * cols, 3))
        obj[:, :2] = np.mgrid[0:cols, 0:rows_].T.reshape(-1, 2) * a.square_mm / 1000.0
        _, rvec, tvec = cv2.solvePnP(obj, corners.reshape(-1, 1, 2), calib.K1, calib.D1)
        P = obj @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "camera_base_pairs.csv"
    if csv_path.exists():
        raise SystemExit(f"{csv_path} exists; use a new --out-dir")
    with open(csv_path, "w") as f:
        f.write("id,cam_x,cam_y,cam_z,flange_x,flange_y,flange_z,flange_qx,flange_qy,flange_qz,flange_qw,pixel_u,pixel_v\n")
        for i, (p, c) in enumerate(zip(P, corners)):
            cam = ",".join("" if not np.isfinite(v) else f"{v:.6f}" for v in p)
            f.write(f"{i},{cam},,,,,,,,{c[0]:.2f},{c[1]:.2f}\n")
    img = g["image"].copy()
    for i, c in enumerate(corners):
        u, v = int(round(c[0])), int(round(c[1]))
        cv2.circle(img, (u, v), 3, (0, 0, 255), -1)
        cv2.putText(img, str(i), (u + 4, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "corner_ids.png"), img)
    print(f"{len(P)} corners ({'solvePnP' if a.square_mm else 'depth'}; colour optical frame, metres) -> {csv_path}; "
          f"indices -> {out / 'corner_ids.png'}. Fill the flange columns (tf2_echo translation + quaternion) for the touched corners; leave the rest blank.")
    return 0


def _cmd_displacement(a) -> int:
    """Independently measured displacement vs what the controller received: the target position published by the
    bridge (bridge_messages.jsonl) in two still windows (seconds of message stamp), against a measured distance."""
    msgs = []
    for line in Path(a.bridge_log).read_text().splitlines():
        rec = json.loads(line)
        d = json.loads(rec["data"])
        if d.get("valid") and d["target_id"].split("/")[0] == a.target:
            msgs.append((d["stamp"]["sec"] + d["stamp"]["nanosec"] * 1e-9, np.asarray(d["position"], float)))
    if not msgs:
        print(f"no valid messages for {a.target}")
        return 1
    t = np.array([m[0] for m in msgs]) - (msgs[0][0] if a.relative else 0.0)
    P = np.array([m[1] for m in msgs])

    def window(spec):
        lo, hi = (float(v) for v in spec.split(":"))
        sel = (t >= lo) & (t <= hi)
        if sel.sum() < 3:
            raise SystemExit(f"window {spec}: {int(sel.sum())} valid messages")
        return np.median(P[sel], 0), float(np.linalg.norm(P[sel].std(0))), int(sel.sum())

    p0, j0, n0 = window(a.before)
    p1, j1, n1 = window(a.after)
    meas = 1000 * float(np.linalg.norm(p1 - p0))
    r = {"target": a.target, "before": a.before, "after": a.after, "n_before": n0, "n_after": n1,
         "jitter_mm_before": 1000 * j0, "jitter_mm_after": 1000 * j1, "displacement_mm_published": meas,
         "displacement_vector_mm_camera": (1000 * (p1 - p0)).tolist(), "displacement_mm_measured": a.measured_mm,
         "error_mm": meas - a.measured_mm if a.measured_mm is not None else None}
    print(json.dumps(r, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(r, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="recording -> calibration (create or verify) + reference .npz")
    e = sub.add_parser("evaluate", help="recording -> reference + offline tracking of the rest (functional check)")
    for s_ in (c, e):
        s_.add_argument("--recording", required=True, help="folder with rgb/ and depth/ PNGs named by ns stamps")
        s_.add_argument("--streams", required=True, help="camera description (a filled rgbd-streams.example.yaml)")
        s_.add_argument("--tracking-config", required=True, help="sensor, masking, and reference-capture YAML")
        s_.add_argument("--start", type=int, required=True, help="first frame of the still reference sequence")
    c.add_argument("--calibration", required=True, help="calibration YAML to create, or to verify if it exists")
    c.add_argument("--out", required=True, help="reference-geometry .npz")
    c.add_argument("--board", action="store_true", help="checkerboard capture for metric-board (no liver checks)")
    e.add_argument("--rigid-config", required=True, help="tracker profile such as configs/tracking/conventional.yaml")
    e.add_argument("--out-dir", required=True)
    m = sub.add_parser("metric-board", help="checkerboard scale check of a captured reference geometry")
    m.add_argument("--npz", required=True)
    m.add_argument("--calibration", required=True)
    m.add_argument("--pattern", required=True, help="inner corners, e.g. 9x6")
    m.add_argument("--square-mm", type=float, required=True, help="MEASURED square size (ruler / calliper)")
    m.add_argument("--max-scale-error-pct", type=float, default=1.0)
    m.add_argument("--max-plane-rms-mm", type=float, default=1.5)
    m.add_argument("--report", required=True)
    m.add_argument("--record-verified", help="calibration file to record metric_verified in (only on PASS): the checked "
                   "file itself, or a new file; the numbers are unchanged")
    b = sub.add_parser("board-corners", help="camera-frame checkerboard corners from an RGB-D reference")
    b.add_argument("--npz", required=True)
    b.add_argument("--calibration", required=True)
    b.add_argument("--pattern", required=True, help="inner corners, e.g. 9x6")
    b.add_argument("--square-mm", type=float, help="MEASURED square size: use solvePnP points instead of depth")
    b.add_argument("--out-dir", required=True)
    d = sub.add_parser("displacement", help="published target displacement between two still windows vs a measured one")
    d.add_argument("--bridge-log", required=True, help="<out_dir>/bridge/bridge_messages.jsonl")
    d.add_argument("--target", default="tool_1")
    d.add_argument("--before", required=True, help="t0:t1 seconds")
    d.add_argument("--after", required=True, help="t2:t3 seconds")
    d.add_argument("--relative", action="store_true", help="windows relative to the first valid message")
    d.add_argument("--measured-mm", type=float)
    d.add_argument("--report")
    a = p.parse_args(argv)
    return {"convert": _cmd_convert, "evaluate": _cmd_evaluate, "metric-board": _cmd_metric_board,
            "board-corners": _cmd_board_corners, "displacement": _cmd_displacement}[a.cmd](a)



def cli_main() -> int:
    """Report input and backend errors from the command without a traceback."""
    try:
        return main()
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"liver-rgbd: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
