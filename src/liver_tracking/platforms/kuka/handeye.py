"""Eye-to-hand calibration: fixed camera, calibration board rigidly mounted on the KUKA flange (offline, no robot I/O).

Frames: B = robot base, F = flange, C = camera colour optical frame, T = board (ChArUco board frame).
Measured per stationary robot pose i:
    A_i = T_B<-F   flange pose in the base   (``tf2_echo <base> <flange>``)
    M_i = T_C<-T   board pose in the camera  (``tf2_echo camera_color_optical_frame charuco_board``)
Unknown, constant:
    X = T_B<-C     camera in the base (what kuka_follow calls camera_to_base_m)
    Y = T_F<-T     board on the flange (NOT assumed aligned with the flange)
A board point p (board coordinates) seen two ways gives, for every i,
    A_i Y p = X M_i p      =>      A_i Y = X M_i                                      (AY = XB form)

Solution: (1) rotations from the null space of the stacked linear system
        (I (x) R_Ai) vec(R_Y) - (R_Mi^T (x) I) vec(R_X) = 0     (column-major vec),
projected onto SO(3); (2) translations by least squares from R_Ai t_Y + t_Ai = R_X t_Mi + t_X; (3) Gauss-Newton
refinement of all 12 parameters on board-point residuals. OpenCV's ``calibrateRobotWorldHandEye`` solves the same
problem; the tests prove the argument mapping on synthetic data (``opencv_cross_check``): world2cam = M_i,
base2gripper = A_i, then X = inv(gripper2cam), Y = inv(base2world).

The solution is only determined when the flange ROTATES about at least two clearly different axes between poses.
``fit`` refuses (raises) on too few poses, too little rotation, nearly parallel rotation axes, an ill-conditioned
rotation null space, or residuals / held-out errors above the operator's explicit limits. Acceptance of a passing
result is still a lab decision; nothing here marks a calibration as confirmed.

CSV (one row per stationary pose): id, flange_x, flange_y, flange_z, flange_qx, flange_qy, flange_qz, flange_qw,
board_x, board_y, board_z, board_qx, board_qy, board_qz, board_qw   (metres, ROS quaternion order x y z w).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from liver_tracking.platforms.kuka.camera_base_fit import quat_matrix

COLUMNS = ("id", "flange_x", "flange_y", "flange_z", "flange_qx", "flange_qy", "flange_qz", "flange_qw",
           "board_x", "board_y", "board_z", "board_qx", "board_qy", "board_qz", "board_qw")
# Probe points on the board (m) for residuals: a 10 cm square around the board origin, covering rotation errors.
PROBE = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]], float)


class CalibrationRefused(ValueError):
    """The data do not determine a trustworthy calibration; nothing is written as a result."""


# ---------------------------------------------------------------- small SE(3) helpers
def hom(r, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def inv(m):
    r, t = m[:3, :3], m[:3, 3]
    return hom(r.T, -r.T @ t)


def exp_so3(w):
    th = float(np.linalg.norm(w))
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + math.sin(th) / th * k + (1 - math.cos(th)) / th ** 2 * k @ k


def log_so3(r):
    c = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if math.pi - th < 1e-6:                       # near 180 deg: axis from the symmetric part
        a = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        i = int(np.argmax(a))
        a[(i + 1) % 3] = math.copysign(a[(i + 1) % 3], r[i, (i + 1) % 3])
        a[(i + 2) % 3] = math.copysign(a[(i + 2) % 3], r[i, (i + 2) % 3])
        return th * a / np.linalg.norm(a)
    return th / (2 * math.sin(th)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def angle_deg(r):
    return math.degrees(float(np.linalg.norm(log_so3(r))))


def project_so3(m):
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


# ---------------------------------------------------------------- solver
def rotation_diversity(a_list) -> dict:
    """Relative flange rotations between all pose pairs: largest angle and how spread their axes are.
    axis_spread = sqrt(lambda2 / lambda1) of the angle-weighted axis scatter (0 = one axis only)."""
    s, worst = np.zeros((3, 3)), 0.0
    for i in range(len(a_list)):
        for j in range(i + 1, len(a_list)):
            w = log_so3(a_list[i][:3, :3].T @ a_list[j][:3, :3])
            th = float(np.linalg.norm(w))
            worst = max(worst, math.degrees(th))
            if th > math.radians(2):
                s += th * np.outer(w / th, w / th)
    ev = np.sort(np.linalg.eigvalsh(s))[::-1]
    return {"max_pair_rotation_deg": round(worst, 2),
            "axis_spread": round(float(math.sqrt(max(ev[1], 0) / ev[0])) if ev[0] > 0 else 0.0, 3)}


def linear_solution(a_list, m_list):
    rows = []
    for a, m in zip(a_list, m_list):
        rows.append(np.hstack([np.kron(np.eye(3), a[:3, :3]), -np.kron(m[:3, :3].T, np.eye(3))]))
    sv_full = np.linalg.svd(np.vstack(rows), compute_uv=False)
    _, _, vt = np.linalg.svd(np.vstack(rows))
    v = vt[-1]
    ry, rx = v[:9].reshape(3, 3, order="F"), v[9:].reshape(3, 3, order="F")
    scale = np.cbrt(np.linalg.det(rx))
    if abs(scale) < 1e-9:
        raise CalibrationRefused("rotation null space degenerate")
    rx, ry = project_so3(rx / scale), project_so3(ry / scale)
    lhs = np.vstack([np.hstack([a[:3, :3], -np.eye(3)]) for a in a_list])
    rhs = np.hstack([rx @ m[:3, 3] - a[:3, 3] for a, m in zip(a_list, m_list)])
    sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    tsv = np.linalg.svd(lhs, compute_uv=False)
    # sv_full[-1] ~ 0 (the solution); a second near-zero value means a second solution direction.
    return hom(rx, sol[3:]), hom(ry, sol[:3]), {
        "rotation_nullspace_ratio": float(sv_full[-2] / sv_full[0]),
        "translation_condition": float(tsv[0] / tsv[-1])}


def residuals(x, y, a_list, m_list) -> np.ndarray:
    """Per pose: board probe points via the robot chain minus via the camera chain (m), shape (N, 4, 3)."""
    out = []
    for a, m in zip(a_list, m_list):
        p1 = (a @ y)[:3, :3] @ PROBE.T + (a @ y)[:3, 3:4]
        p2 = (x @ m)[:3, :3] @ PROBE.T + (x @ m)[:3, 3:4]
        out.append((p1 - p2).T)
    return np.array(out)


def refine(x, y, a_list, m_list, iterations=20):
    def unpack(p):
        return hom(exp_so3(p[0:3]) @ x[:3, :3], x[:3, 3] + p[3:6]), hom(exp_so3(p[6:9]) @ y[:3, :3], y[:3, 3] + p[9:12])
    p = np.zeros(12)
    for _ in range(iterations):
        r0 = residuals(*unpack(p), a_list, m_list).ravel()
        jac = np.empty((r0.size, 12))
        for k in range(12):
            dp = np.zeros(12)
            dp[k] = 1e-7
            jac[:, k] = (residuals(*unpack(p + dp), a_list, m_list).ravel() - r0) / 1e-7
        step, *_ = np.linalg.lstsq(jac, -r0, rcond=None)
        p = p + step
        if np.linalg.norm(step) < 1e-12:
            break
    return unpack(p)


def solve(a_list, m_list):
    x, y, cond = linear_solution(a_list, m_list)
    x, y = refine(x, y, a_list, m_list)
    return x, y, cond


def per_pose(x, y, a_list, m_list):
    rot = [angle_deg((a @ y)[:3, :3].T @ (x @ m)[:3, :3]) for a, m in zip(a_list, m_list)]
    tr = [1000 * float(np.linalg.norm((a @ y)[:3, 3] - (x @ m)[:3, 3])) for a, m in zip(a_list, m_list)]
    return rot, tr


def fit(ids, a_list, m_list, holdout=(), *, max_rms_mm, max_pose_mm, max_holdout_mm, min_poses=8,
        min_pair_rotation_deg=20.0, min_axis_spread=0.2, min_nullspace_ratio=1e-3, min_holdout=0) -> dict:
    """Calibrate X = T_B<-C and Y = T_F<-T, or raise CalibrationRefused with the reason."""
    ids = [str(i) for i in ids]
    unknown = sorted(set(holdout) - set(ids))
    if unknown:
        raise CalibrationRefused(f"held-out ids not in the data: {unknown}")
    fi = [k for k, i in enumerate(ids) if i not in holdout]
    hi = [k for k, i in enumerate(ids) if i in holdout]
    A, M = [a_list[k] for k in fi], [m_list[k] for k in fi]
    if len(hi) < min_holdout:
        raise CalibrationRefused(f"{len(hi)} held-out poses < {min_holdout}: keep at least {min_holdout} poses out "
                                 "of the fit (--holdout) as the independent check")
    if len(fi) < min_poses:
        raise CalibrationRefused(f"{len(fi)} fitted poses < {min_poses}")
    div = rotation_diversity(A)
    if div["max_pair_rotation_deg"] < min_pair_rotation_deg:
        raise CalibrationRefused(f"flange rotation between poses only {div['max_pair_rotation_deg']} deg "
                                 f"(< {min_pair_rotation_deg}): tilt the flange more between poses")
    if div["axis_spread"] < min_axis_spread:
        raise CalibrationRefused(f"rotation axes nearly parallel (axis_spread {div['axis_spread']} < {min_axis_spread}):"
                                 " rotate about at least two clearly different axes")
    x, y, cond = solve(A, M)
    if cond["rotation_nullspace_ratio"] < min_nullspace_ratio:
        raise CalibrationRefused(f"rotation solution not unique (null-space ratio {cond['rotation_nullspace_ratio']:.2e})")
    rot, tr = per_pose(x, y, A, M)
    res = residuals(x, y, A, M)
    rms = 1000 * float(np.sqrt(np.mean(np.sum(res ** 2, axis=2))))
    # Leave-one-out: how much the camera pose estimate moves when each pose is dropped (observability).
    loo_pos, loo_rot = [], []
    for k in range(len(A)):
        keep = [j for j in range(len(A)) if j != k]
        xk, _, _ = solve([A[j] for j in keep], [M[j] for j in keep])
        loo_pos.append(1000 * float(np.linalg.norm(xk[:3, 3] - x[:3, 3])))
        loo_rot.append(angle_deg(xk[:3, :3].T @ x[:3, :3]))
    hold_rot, hold_tr = per_pose(x, y, [a_list[k] for k in hi], [m_list[k] for k in hi]) if hi else ([], [])
    out = {
        "mode": "hand-eye", "camera_to_base_m": x.tolist(), "flange_from_board_m": y.tolist(),
        "absolute_positions_valid": True, "fitted_poses": len(fi), "diversity": div,
        "conditioning": {k: float(f"{v:.4g}") for k, v in cond.items()},
        "rms_probe_mm": round(rms, 3),
        "pose_translation_mm": {ids[k]: round(v, 3) for k, v in zip(fi, tr)},
        "pose_rotation_deg": {ids[k]: round(v, 3) for k, v in zip(fi, rot)},
        "loo_camera_shift_mm_max": round(max(loo_pos), 3), "loo_camera_rotation_deg_max": round(max(loo_rot), 3),
        "holdout_translation_mm": {ids[k]: round(v, 3) for k, v in zip(hi, hold_tr)},
        "holdout_rotation_deg": {ids[k]: round(v, 3) for k, v in zip(hi, hold_rot)},
        "limits": {"max_rms_mm": max_rms_mm, "max_pose_mm": max_pose_mm, "max_holdout_mm": max_holdout_mm},
        "validation_still_required": [
            "held-out poses (>= 2) not used in the fit" + ("" if hi else ": NONE GIVEN"),
            "independent check: a ruler-measured liver displacement through the live diagnostic, and/or a tool-tip "
            "touch of a known point compared with camera_to_base_m",
            "the board dimensions/pattern used by the tracker equal the physical board (calliper)"],
        "note": "camera_to_base_m = T_base_from_camera. Not confirmed by this tool; never connected to an executor."}
    worst = max(tr)
    if rms > max_rms_mm or worst > max_pose_mm:
        bad = max(zip(tr, [ids[k] for k in fi]))[1]
        raise CalibrationRefused(f"residuals too large (rms {rms:.2f} mm, worst pose {bad}: {worst:.2f} mm; limits "
                                 f"{max_rms_mm}/{max_pose_mm} mm): check that pose, the frames and the conventions "
                                 f"| report: {json.dumps(out)}")
    if hi and max(hold_tr) > max_holdout_mm:
        raise CalibrationRefused(f"held-out error {max(hold_tr):.2f} mm > {max_holdout_mm} mm | report: {json.dumps(out)}")
    return out


def opencv_cross_check(a_list, m_list):
    """The same problem through OpenCV (mapping proven in the tests). Returns (X, Y)."""
    import cv2
    if not hasattr(cv2, "calibrateRobotWorldHandEye"):      # absent from some OpenCV 5 builds
        raise RuntimeError(f"OpenCV {cv2.__version__} has no calibrateRobotWorldHandEye (cross-check only)")
    rw, tw = [m[:3, :3] for m in m_list], [m[:3, 3] for m in m_list]
    rb, tb = [a[:3, :3] for a in a_list], [a[:3, 3] for a in a_list]
    r_b2w, t_b2w, r_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(rw, tw, rb, tb)
    return inv(hom(r_g2c, t_g2c.ravel())), inv(hom(r_b2w, t_b2w.ravel()))


# ---------------------------------------------------------------- ChArUco corners for the touch workflow
def charuco_inner_corners(squares_x: int, squares_y: int, square_m: float) -> np.ndarray:
    """Inner-corner coordinates in the board frame, indexed by ChArUco corner id (row-major, as OpenCV numbers and
    draws them); independent of the legacy-pattern flag (that only moves the markers)."""
    g = np.mgrid[1:squares_x, 1:squares_y].T.reshape(-1, 2) * square_m
    return np.c_[g, np.zeros(len(g))]


# ---------------------------------------------------------------- CSV / CLI
def read_rows(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or tuple(rows[0].keys())[:len(COLUMNS)] != COLUMNS:
        raise ValueError(f"CSV header must start with {','.join(COLUMNS)}")
    ids, A, M = [], [], []
    for r in rows:
        v = {c: float(r[c]) for c in COLUMNS[1:]}
        ids.append(r["id"])
        A.append(hom(quat_matrix([v[f"flange_q{k}"] for k in "xyzw"]), [v["flange_x"], v["flange_y"], v["flange_z"]]))
        M.append(hom(quat_matrix([v[f"board_q{k}"] for k in "xyzw"]), [v["board_x"], v["board_y"], v["board_z"]]))
    return ids, A, M


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="eye-to-hand fit from paired stationary poses")
    f.add_argument("pairs", type=Path)
    f.add_argument("--base-frame", required=True)
    f.add_argument("--flange-frame", required=True)
    f.add_argument("--camera-frame", required=True)
    f.add_argument("--board", required=True, help="board as measured, e.g. '4x12 squares, 20.0 mm, 16.0 mm markers'")
    f.add_argument("--holdout", default="")
    f.add_argument("--max-rms-mm", type=float, required=True)
    f.add_argument("--max-pose-mm", type=float, required=True)
    f.add_argument("--max-holdout-mm", type=float, required=True)
    f.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("corners", help="camera-frame ChArUco inner corners from one board pose (touch workflow)")
    c.add_argument("--board-pose", required=True, help="x,y,z,qx,qy,qz,qw of tf2_echo <camera frame> charuco_board")
    c.add_argument("--squares", required=True, help="e.g. 4x12")
    c.add_argument("--square-mm", type=float, required=True, help="MEASURED square size")
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; write a new file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "corners":
        v = [float(s) for s in a.board_pose.split(",")]
        t = hom(quat_matrix(v[3:7]), v[:3])
        sx, sy = (int(s) for s in a.squares.lower().split("x"))
        p = charuco_inner_corners(sx, sy, a.square_mm / 1000) @ t[:3, :3].T + t[:3, 3]
        with open(a.out, "w") as fh:     # same columns as liver-rgbd board-corners -> fit_camera_to_base.py
            fh.write("id,cam_x,cam_y,cam_z,flange_x,flange_y,flange_z,flange_qx,flange_qy,flange_qz,flange_qw\n")
            for i, q in enumerate(p):
                fh.write(f"{i},{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},,,,,,,\n")
        print(f"{len(p)} ChArUco inner corners (ids as drawn by charuco_tracker) -> {a.out}")
        return 0
    ids, A, M = read_rows(a.pairs)
    holdout = [h.strip() for h in a.holdout.split(",") if h.strip()]
    try:
        r = fit(ids, A, M, holdout, max_rms_mm=a.max_rms_mm, max_pose_mm=a.max_pose_mm, max_holdout_mm=a.max_holdout_mm, min_holdout=2)
    except CalibrationRefused as e:
        print(f"REFUSED: {e}")
        return 1
    r.update(pairs=str(a.pairs), base_frame=a.base_frame, flange_frame=a.flange_frame, camera_frame=a.camera_frame,
             board=a.board, date=time.strftime("%Y-%m-%d %H:%M"))
    a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    return 0
