"""Camera -> KUKA base registration from touched checkerboard corners (rigid fit, no scale).

Input CSV (written by ``liver-rgbd board-corners``, one row per corner; fill the flange columns for the
corners the tool tip touched, leave the others blank):
    id, cam_x, cam_y, cam_z, flange_x, flange_y, flange_z, flange_qx, flange_qy, flange_qz, flange_qw[, pixel_u, pixel_v]
cam_* = corner in the RealSense colour optical frame (m); flange_* = ``tf2_echo <base> <flange>`` translation (m) and
rotation quaternion while the tool tip touches that corner.

Two modes, deliberately different outputs:

``tool-tip``  (true camera-to-base calibration)
    Needs a flange->tool-tip transform from an independent source (measured / CAD / pivot calibration; ``--tool``
    JSON with ``flange_from_tool_m`` and ``source``). Base points = flange pose x tool offset, so the orientation may
    vary between touches (better geometry). Output ``camera_to_base_m`` (T_base_from_camera) for kuka_follow; its
    accuracy is bounded by the tool transform's accuracy, which this fit cannot check.

``fixed-orientation``  (displacement-only diagnostics; tool offset unknown)
    Base points = flange ORIGINS. Valid only when every touch has the same flange orientation R_f: then
    flange_i = R cam_i + (t - R_f t_tool), i.e. the rotation R is exact and the translation absorbs the unknown
    offset. Output ``T_base_from_camera_offset_absorbed`` (NOT ``camera_to_base_m``): its rotation gives the direction
    and size of target displacements in the base frame; its translation is not the camera position, so absolute
    positions are not valid. The orientation spread between touches is measured and must stay under the explicit
    ``--max-orientation-spread-deg``; the induced error is about spread[rad] x tool length (reported per 100 mm).
    Use it only with the flange as the tracked point, the same orientation during the session, and say so.

Both modes report residuals, leave-one-out errors, errors on held-out touches (``--holdout``: not used in the fit;
the independent check of the registration) and the correspondence geometry (spans along the principal axes).
Acceptance is a lab decision; this tool does not decide it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from liver_tracking.geometry.rotations import rotation_from_unit_xyzw

COLUMNS = ("id", "cam_x", "cam_y", "cam_z", "flange_x", "flange_y", "flange_z",
           "flange_qx", "flange_qy", "flange_qz", "flange_qw")
MODES = ("tool-tip", "fixed-orientation")


def rigid_fit(cam: np.ndarray, base: np.ndarray) -> np.ndarray:
    """4x4 T with base ~= R cam + t (Kabsch/Horn, proper rotation). Needs >= 3 non-collinear points."""
    cam, base = np.asarray(cam, float), np.asarray(base, float)
    if cam.shape != base.shape or cam.ndim != 2 or cam.shape[1] != 3 or len(cam) < 3:
        raise ValueError("need N >= 3 paired 3-D points")
    cc, cb = cam.mean(0), base.mean(0)
    s = np.linalg.svd(cam - cc, compute_uv=False)
    if s[1] < 1e-3 * max(s[0], 1e-12):
        raise ValueError("points are (nearly) collinear: the rotation is not determined")
    u, _, vt = np.linalg.svd((cam - cc).T @ (base - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, cb - r @ cc
    return t


def apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p, float) @ t[:3, :3].T + t[:3, 3]


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or abs(n - 1.0) > 1e-3:
        raise ValueError("flange rotation is not a unit quaternion (copy all four tf2_echo values)")
    x, y, z, w = x / n, y / n, z / n, w / n
    return rotation_from_unit_xyzw(x, y, z, w)


def orientation_spread_deg(rotations: list) -> float:
    """Largest rotation angle between any two touch orientations."""
    worst = 0.0
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            c = (np.trace(rotations[i].T @ rotations[j]) - 1) / 2
            worst = max(worst, math.degrees(math.acos(min(1.0, max(-1.0, c)))))
    return worst


def geometry(cam: np.ndarray) -> dict:
    """Spread of the fitted points: spans (max-min) along their principal axes, in mm. A board gives two in-plane
    spans and ~0 out of plane; small in-plane spans make the rotation sensitive to touch errors."""
    c = cam - cam.mean(0)
    _, _, vt = np.linalg.svd(c)
    proj = c @ vt.T
    return {"principal_spans_mm": [round(1000 * float(proj[:, k].max() - proj[:, k].min()), 1) for k in range(3)]}


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or tuple(rows[0].keys())[:len(COLUMNS)] != COLUMNS:
        raise ValueError(f"CSV header must start with {','.join(COLUMNS)}")
    touched = [r for r in rows if any(r[c].strip() for c in COLUMNS[4:])]       # untouched corners stay blank
    for r in touched:
        if not all(r[c].strip() for c in COLUMNS):
            raise ValueError(f"row {r['id']}: fill all flange columns (or none) and keep the camera columns")
    return touched


def fit_report(rows: list[dict], mode: str, holdout: list[str], flange_from_tool: np.ndarray | None,
               max_spread_deg: float | None) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    ids = [r["id"] for r in rows]
    unknown = sorted(set(holdout) - set(ids))
    if unknown:
        raise ValueError(f"held-out ids not among the touched rows: {unknown}")
    cam = np.array([[float(r[c]) for c in COLUMNS[1:4]] for r in rows])
    pos = np.array([[float(r[c]) for c in COLUMNS[4:7]] for r in rows])
    rots = [quat_matrix([float(r[c]) for c in COLUMNS[7:11]]) for r in rows]
    if not (np.isfinite(cam).all() and np.isfinite(pos).all()):
        raise ValueError("non-finite coordinate")
    spread = orientation_spread_deg(rots)
    out = {"mode": mode, "orientation_spread_deg": round(spread, 3)}
    if mode == "tool-tip":
        if flange_from_tool is None:
            raise ValueError("tool-tip mode needs the independently measured flange->tool-tip transform (--tool)")
        base = np.array([r @ flange_from_tool[:3, 3] + p for r, p in zip(rots, pos)])
    else:
        if flange_from_tool is not None:
            raise ValueError("fixed-orientation mode uses flange origins; do not pass --tool")
        if max_spread_deg is None or not max_spread_deg > 0:
            raise ValueError("fixed-orientation mode needs an explicit --max-orientation-spread-deg")
        if spread > max_spread_deg:
            raise ValueError(f"touch orientations differ by {spread:.2f} deg > {max_spread_deg} deg: the unknown tool "
                             "offset no longer cancels; re-touch with one orientation or use tool-tip mode")
        base = pos
        out["translation_error_per_100mm_tool_mm"] = round(100 * math.radians(spread), 3)
    fit_idx = [i for i, k in enumerate(ids) if k not in holdout]
    hold_idx = [i for i, k in enumerate(ids) if k in holdout]
    if len(fit_idx) < 4:
        raise ValueError("use at least 4 fitted touches (6+ spread over the board recommended) plus held-out ones")
    t = rigid_fit(cam[fit_idx], base[fit_idx])
    res = np.linalg.norm(apply(t, cam[fit_idx]) - base[fit_idx], axis=1)
    loo = []
    for i in range(len(fit_idx)):
        keep = [fit_idx[j] for j in range(len(fit_idx)) if j != i]
        loo.append(float(np.linalg.norm(apply(rigid_fit(cam[keep], base[keep]), cam[fit_idx[i]]) - base[fit_idx[i]])))
    hold = np.linalg.norm(apply(t, cam[hold_idx]) - base[hold_idx], axis=1) if hold_idx else np.zeros(0)
    key = "camera_to_base_m" if mode == "tool-tip" else "T_base_from_camera_offset_absorbed"
    out.update({
        key: t.tolist(),
        "absolute_positions_valid": mode == "tool-tip",
        "fitted_points": len(fit_idx), "geometry": geometry(cam[fit_idx]),
        "residual_mm": {ids[i]: round(1000 * float(v), 3) for i, v in zip(fit_idx, res)},
        "rms_mm": round(1000 * float(np.sqrt(np.mean(res ** 2))), 3), "max_mm": round(1000 * float(res.max()), 3),
        "leave_one_out_mm": {ids[i]: round(1000 * v, 3) for i, v in zip(fit_idx, loo)},
        "leave_one_out_max_mm": round(1000 * max(loo), 3),
        "holdout_mm": {ids[i]: round(1000 * float(v), 3) for i, v in zip(hold_idx, hold)},
        "holdout_max_mm": round(1000 * float(hold.max()), 3) if hold_idx else None,
        "validation_still_required": [
            "held-out touches (>= 2) not used in the fit" + ("" if hold_idx else ": NONE GIVEN"),
            "ruler-measured liver displacement vs the live diagnostic residual (displacement direction and size)",
        ] + (["the flange->tool-tip transform itself (its error enters every absolute position)"]
             if mode == "tool-tip" else
             ["absolute positions are NOT validated by this mode; keep the touch orientation during the session"]),
        "note": ("camera_to_base_m = T_base_from_camera for kuka_follow / the diagnostic"
                 if mode == "tool-tip" else
                 "rotation valid for displacements only; translation absorbs the unknown tool offset; use with the "
                 "flange as the tracked point and the same orientation; never as kuka_follow camera_to_base_m"),
    })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", type=Path, help="CSV from liver-rgbd board-corners with flange columns filled")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--tool", type=Path, help="tool-tip mode: JSON {flange_from_tool_m: 4x4, source: text}")
    ap.add_argument("--max-orientation-spread-deg", type=float, help="fixed-orientation mode: reviewed bound")
    ap.add_argument("--holdout", default="", help="comma-separated corner ids kept out of the fit (validation)")
    ap.add_argument("--base-frame", required=True, help="TF base frame of the flange readings")
    ap.add_argument("--flange-frame", required=True, help="TF frame whose pose was read")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tool = None
    if a.tool:
        spec = json.loads(a.tool.read_text())
        if not str(spec.get("source", "")).strip():
            raise SystemExit("--tool JSON needs a 'source' (how the tool offset was measured)")
        tool = np.asarray(spec["flange_from_tool_m"], float)
        if tool.shape != (4, 4) or not np.allclose(tool[3], [0, 0, 0, 1]):
            raise SystemExit("flange_from_tool_m must be a 4x4 homogeneous transform")
    holdout = [h.strip() for h in a.holdout.split(",") if h.strip()]
    r = fit_report(read_rows(a.pairs), a.mode, holdout, tool, a.max_orientation_spread_deg)
    r.update(pairs=str(a.pairs), base_frame=a.base_frame, flange_frame=a.flange_frame,
             tool=None if tool is None else {"flange_from_tool_m": tool.tolist(), "source": spec["source"]},
             date=time.strftime("%Y-%m-%d %H:%M"))
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; write a new file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    return 0
