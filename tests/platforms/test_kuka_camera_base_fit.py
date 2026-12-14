"""Camera -> KUKA base fit: tool-tip vs fixed-orientation modes (SYNTHETIC transform, board, tool and touches)."""

import json
import math

import numpy as np
import pytest

from liver_tracking.platforms.kuka.camera_base_fit import COLUMNS, apply, fit_report, main, rigid_fit


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def _quat(r):
    w = math.sqrt(max(0.0, 1 + np.trace(r))) / 2         # fine for the rotations used here (angle < 180 deg)
    return [(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w]


T = np.eye(4)
T[:3, :3] = _rot("z", 25) @ _rot("x", 150)
T[:3, 3] = [0.5, -0.2, 0.7]
TOOL = np.eye(4)
TOOL[:3, 3] = [0.01, -0.005, 0.12]                        # SYNTHETIC flange -> tool tip
R0 = _rot("x", 170) @ _rot("z", 10)                       # touch orientation


def _board(n_cols=7, n_rows=5, sq=0.02, z=0.3):
    g = np.mgrid[0:n_cols, 0:n_rows].T.reshape(-1, 2) * sq
    return np.c_[g - g.mean(0), np.full(len(g), z)]


def _rows(ids, rotations=None, noise=0.0, seed=0):
    """Touch rows: the TIP is at the corner; the flange pose is what tf2_echo would show."""
    rng = np.random.default_rng(seed)
    cam = _board()
    rows = []
    for k, i in enumerate(ids):
        r = R0 if rotations is None else rotations[k]
        tip = apply(T, cam[i]) + rng.normal(scale=noise, size=3)
        flange = tip - r @ TOOL[:3, 3]
        rows.append(dict(zip(COLUMNS, [str(i), *map(str, cam[i]), *map(str, flange), *map(str, _quat(r))])))
    return rows


IDS = [0, 6, 17, 28, 34, 3, 31, 20]


def test_rigid_fit_recovers_a_planar_board_transform():
    cam = _board()
    np.testing.assert_allclose(rigid_fit(cam, apply(T, cam)), T, atol=1e-9)
    with pytest.raises(ValueError, match="collinear"):
        rigid_fit(cam[:7], cam[:7])


def test_tool_tip_mode_gives_a_true_transform_even_with_varied_orientation():
    rots = [_rot("x", 170 + 4 * k) @ _rot("z", 10 * k) for k in range(len(IDS))]
    r = fit_report(_rows(IDS, rots), "tool-tip", ["3", "20"], TOOL, None)
    np.testing.assert_allclose(r["camera_to_base_m"], T, atol=1e-9)
    assert r["absolute_positions_valid"] and r["holdout_max_mm"] < 1e-6 and "T_base_from_camera_offset_absorbed" not in r
    assert r["geometry"]["principal_spans_mm"][0] > 100 and r["geometry"]["principal_spans_mm"][2] < 1e-6


def test_fixed_orientation_mode_recovers_rotation_only_and_is_labelled_so():
    r = fit_report(_rows(IDS), "fixed-orientation", ["3"], None, 1.0)
    t = np.asarray(r["T_base_from_camera_offset_absorbed"])
    np.testing.assert_allclose(t[:3, :3], T[:3, :3], atol=1e-9)            # displacement directions are exact
    np.testing.assert_allclose(t[:3, 3], T[:3, 3] - R0 @ TOOL[:3, 3], atol=1e-9)   # translation absorbs the offset
    assert "camera_to_base_m" not in r and r["absolute_positions_valid"] is False
    assert any("NOT validated" in v for v in r["validation_still_required"])


def test_fixed_orientation_refuses_varied_orientations_and_identity_assumptions():
    rots = [R0 @ _rot("y", 3 * (k % 2)) for k in range(len(IDS))]          # 3 deg between touches
    with pytest.raises(ValueError, match="orientations differ"):
        fit_report(_rows(IDS, rots), "fixed-orientation", [], None, 1.0)
    with pytest.raises(ValueError, match="explicit"):
        fit_report(_rows(IDS), "fixed-orientation", [], None, None)
    with pytest.raises(ValueError, match="do not pass"):
        fit_report(_rows(IDS), "fixed-orientation", [], TOOL, 1.0)
    with pytest.raises(ValueError, match="needs the independently measured"):
        fit_report(_rows(IDS), "tool-tip", [], None, None)


def test_holdout_and_leave_one_out_expose_a_bad_touch():
    rows = _rows(IDS, noise=0.0003, seed=1)
    bad = rows[2]
    bad["flange_x"] = str(float(bad["flange_x"]) + 0.004)                  # 4 mm mis-touch
    r = fit_report(rows, "tool-tip", ["3", "20"], TOOL, None)
    assert max(r["leave_one_out_mm"], key=r["leave_one_out_mm"].get) == "17"
    with pytest.raises(ValueError, match="not among"):
        fit_report(rows, "tool-tip", ["99"], TOOL, None)
    with pytest.raises(ValueError, match="at least 4"):
        fit_report(rows[:5], "tool-tip", ["0", "6"], TOOL, None)


def test_cli_reads_board_corner_csv_with_blank_rows_and_never_overwrites(tmp_path):
    cam = _board()
    touched = {r["id"]: r for r in _rows(IDS)}
    lines = [",".join(COLUMNS) + ",pixel_u,pixel_v"]
    for i, c in enumerate(cam):
        r = touched.get(str(i))
        flange = ",".join(r[k] for k in COLUMNS[4:]) if r else ",,,,,,"
        lines.append(f"{i},{c[0]},{c[1]},{c[2]},{flange},0,0")
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text("\n".join(lines) + "\n")
    tool = tmp_path / "tool.json"
    tool.write_text(json.dumps({"flange_from_tool_m": TOOL.tolist(), "source": "synthetic"}))
    out = tmp_path / "fit.json"
    args = [str(csv_path), "--mode", "tool-tip", "--tool", str(tool), "--holdout", "3,20",
            "--base-frame", "b", "--flange-frame", "f", "--out", str(out)]
    assert main(args) == 0
    r = json.loads(out.read_text())
    assert r["fitted_points"] == 6 and r["tool"]["source"] == "synthetic"
    np.testing.assert_allclose(r["camera_to_base_m"], T, atol=1e-5)
    with pytest.raises(SystemExit, match="exists"):
        main(args)
