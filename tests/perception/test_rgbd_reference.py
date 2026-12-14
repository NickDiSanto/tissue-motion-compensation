"""RGB-D reference acquisition (liver_tracking/reference/rgbd.py) for reference_source: geometry: depth units,
calibration from reported intrinsics and its file identity, pixel correspondence and back-projection, registration of
unaligned depth without filling, robust aggregation, stillness / coverage / false-depth refusals, atomic writes,
recapture with a new reference id, the offline converter, and checkerboard scale checks. Synthetic data only."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from liver_tracking.geometry.calibration import (
    StereoCalibration, calibration_id, calibration_status, monocular_calibration,
)
from liver_tracking.cli.rgbd import main
from liver_tracking.geometry.depth import depth_to_metres, organized_xyz, register_depth_to_colour
from liver_tracking.recordings.rgbd import load_streams
from liver_tracking.reference.board import metric_board_check
from liver_tracking.reference.organized import write_reference_npz
from liver_tracking.reference.rgbd import (
    CaptureSettings, PairCollector, aggregate_depth, build_reference, calibration_from_camera_info,
    calibration_from_intrinsics, check_depth_on_colour_grid, write_or_verify_calibration,
)
from liver_tracking.reference.segmentation import liver_mask_by_color
from liver_tracking.visualization.rgbd import diagnostic_image
from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
from liver_tracking.reference.organized import load_reference_geometry
from liver_tracking.geometry.camera import xyz_reprojection_error
from liver_tracking.targeting.bridge import Observation, TargetBridge, TargetSpec
from tests.perception.test_rigid_runtime import CFG as STEREO_CFG
from tests.perception.test_rigid_runtime import K, H, W, Z, _pose, _scene, _views

REPO = Path(__file__).resolve().parents[2]
D5 = np.array([-0.12, 0.05, 0.001, -0.0005, 0.0])
MASK = STEREO_CFG["liver_mask"]
TCFG = {"reference_source": "geometry", "liver_mask": MASK, "targets": {"pixels": {}},
        "rgbd_capture": {"num_frames": 6, "min_span_s": 0.2}}
RC = dict(pose_rate_hz=10.0, lk_gap_reset_s=0.5, target_source="anatomical")


def _info(k=K, d=(0, 0, 0, 0, 0), model="plumb_bob", w=W, h=H):
    return {"width": w, "height": h, "k": np.asarray(k, float).ravel().tolist(), "d": list(d), "distortion_model": model}


def _pinhole():
    return calibration_from_camera_info(_info(), source="synthetic")


def _still_sequence(scene, n=6, noise_m=0.0003, seed=0):
    """n identical colour views of the reference plane, depth = Z (+ small noise), 0.1 s apart."""
    g = np.random.default_rng(seed)
    img = _views(scene, np.eye(4))[0]
    depths = [np.full((H, W), Z) + g.normal(0, noise_m, (H, W)) for _ in range(n)]
    return [img.copy() for _ in range(n)], depths, [1.0 + 0.1 * k for k in range(n)]


@pytest.fixture(scope="module")
def scene():
    return _scene()


# ------------------------------------------------------------------ depth units
def test_depth_units_are_explicit_and_invalid_depth_is_nan():
    raw = np.array([[0, 1000], [300, 65535]], np.uint16)
    z = depth_to_metres(raw, "16UC1", 0.001)
    assert np.isnan(z[0, 0]) and z[0, 1] == pytest.approx(1.0) and z[1, 0] == pytest.approx(0.3)
    for bad in (None, 1.0, 1e-7):                         # missing or implausible scale: refused, never guessed
        with pytest.raises(ValueError, match="depth scale"):
            depth_to_metres(raw, "16UC1", bad)
    f = np.array([[0.3, np.nan], [-1.0, 0.0]], np.float32)
    zf = depth_to_metres(f, "32FC1", None)
    assert zf[0, 0] == pytest.approx(0.3) and np.isnan(zf[0, 1]) and np.isnan(zf[1]).all()
    with pytest.raises(ValueError, match="not applicable"):
        depth_to_metres(f, "32FC1", 0.001)
    with pytest.raises(ValueError, match="unsupported"):
        depth_to_metres(np.zeros((2, 2), np.uint8), "mono8", 0.001)


# ------------------------------------------------------------------ calibration
def test_calibration_from_camera_info_accepts_a_pinhole_and_refuses_ambiguous_distortion():
    c = _pinhole()
    assert c.is_monocular and np.array_equal(c.K1, K) and not np.any(c.D1)
    assert calibration_status(c).startswith("unverified")              # factory intrinsics are not a metric check
    with pytest.raises(ValueError, match="rs-enumerate-devices"):     # non-zero CameraInfo coefficients: ambiguous
        calibration_from_camera_info(_info(d=D5), source="x")
    ok = calibration_from_camera_info(_info(d=D5), source="x", accept_distortion=True)
    assert np.allclose(ok.D1, D5)
    with pytest.raises(ValueError, match="not supported"):            # inverse model with real coefficients
        calibration_from_intrinsics(W, H, 500, 500, 320, 256, "Inverse Brown Conrady", D5, source="x")
    assert np.allclose(calibration_from_intrinsics(W, H, 500, 500, 320, 256, "Brown Conrady", D5, source="x").D1, D5)
    assert not np.any(calibration_from_intrinsics(W, H, 500, 500, 320, 256, "Inverse Brown Conrady", [0] * 5,
                                                     source="x").D1)
    skew = K.copy()
    skew[0, 1] = 1.0
    with pytest.raises(ValueError, match="skew"):
        calibration_from_camera_info(_info(k=skew), source="x")


def test_aligned_depth_must_be_on_the_colour_grid():
    c = _pinhole()
    check_depth_on_colour_grid(c, _info())
    with pytest.raises(ValueError, match="ALIGNED"):
        check_depth_on_colour_grid(c, _info(w=W // 2, h=H // 2))
    k2 = K.copy()
    k2[0, 0] *= 0.7                                                   # the raw depth camera's own intrinsics
    with pytest.raises(ValueError, match="not on the colour grid"):
        check_depth_on_colour_grid(c, _info(k=k2))


def test_calibration_file_is_created_once_then_only_verified(tmp_path):
    path = tmp_path / "cam.yaml"
    c = _pinhole()
    disk, created = write_or_verify_calibration(path, c)
    assert created and calibration_id(disk) == calibration_id(c)
    text = path.read_text()
    verified = StereoCalibration(**{**c.__dict__, "meta": {**c.meta, "metric_verified": "board check (test)"}})
    verified.save(path)                                                 # a recorded verification is kept ...
    disk, created = write_or_verify_calibration(path, c)
    assert not created and disk.meta["metric_verified"] == "board check (test)"
    assert calibration_id(disk) == calibration_id(c)                    # ... and does not change the identity
    other = calibration_from_camera_info(_info(k=K * [[1.01], [1], [1]]), source="x")
    with pytest.raises(ValueError, match="not overwritten"):
        write_or_verify_calibration(path, other)
    assert path.read_text() != text and "board check" in path.read_text()


# ------------------------------------------------------------------ pixel correspondence
def test_backprojection_puts_each_depth_on_its_own_pixel_ray_through_distortion():
    g = np.random.default_rng(1)
    z = 0.25 + 0.1 * g.random((H, W))
    z[10:40, 10:40] = np.nan
    xyz = organized_xyz(z, K, D5)
    assert np.allclose(xyz[..., 2], z, equal_nan=True) and np.isnan(xyz[10:40, 10:40]).all()
    assert xyz_reprojection_error(xyz, K, D5)["rms_px"] < 1e-6
    pin = organized_xyz(z, K, np.zeros(5))
    u, v = 100, 200
    assert np.allclose(pin[v, u], z[v, u] * np.linalg.inv(K) @ [u, v, 1])


def test_unaligned_depth_is_registered_without_filling_or_blending_across_edges():
    """Depth camera with its own K, 15 mm beside the colour camera; background plane 0.30 m, a box at 0.25 m."""
    Kd = np.array([[400.0, 0, W / 2], [0, 400.0, H / 2], [0, 0, 1]])
    t = np.array([0.015, 0.0, 0.0])                    # colour = depth + t (pure translation)
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    x, y = (u - Kd[0, 2]) / Kd[0, 0], (v - Kd[1, 2]) / Kd[1, 1]
    box = (np.abs(x * 0.25) < 0.02) & (np.abs(y * 0.25) < 0.02)       # 4 x 4 cm box at the depth camera's centre
    zd = np.where(box, 0.25, 0.30)
    zd[:, :20] = np.nan                                                # a hole in the measurement
    zc = register_depth_to_colour(zd, Kd, np.zeros(5), K, np.zeros(5), np.eye(3), t, (W, H))
    vals = np.unique(np.round(zc[np.isfinite(zc)], 9))
    assert set(vals) <= {0.25, 0.30}                                   # no interpolated depth across the edge
    bu = np.nonzero(np.isclose(zc, 0.25))[1]
    expect = K[0, 2] + K[0, 0] * (0.0 + t[0]) / 0.25                   # box centre (x = 0) seen by the colour camera
    assert abs(0.5 * (bu.min() + bu.max()) - expect) < 1.5
    # the background strip the depth camera cannot see behind the box (occlusion shadow) stays empty
    row = zc[int(K[1, 2])]
    left_edge = bu.min()
    shadow = row[left_edge - 8:left_edge - 2]
    assert np.isnan(shadow).any()
    assert np.isfinite(zc[:, 300:]).mean() > 0.95


# ------------------------------------------------------------------ aggregation
def test_aggregation_keeps_consistent_depth_and_never_fills():
    s = CaptureSettings(num_frames=10)
    frames = [np.full((4, 6), 0.30) for _ in range(10)]
    for k, f in enumerate(frames):
        f[0, 0] = 0.30 if k % 2 else 0.40           # flicker between two depths: inconsistent
        f[0, 1] = np.nan if k < 5 else 0.30         # measured in only half the frames
        f[0, 2] = 5.0                               # out of the plausible range
        f[1, 3] = 0.25                              # a real step next to 0.30: kept, not smoothed
        f[2, 2] = 0.30 + 0.0005 * (k % 3)           # small noise: consistent
    z, agg = aggregate_depth(frames, s)
    assert np.isnan(z[0, 0]) and np.isnan(z[0, 1]) and np.isnan(z[0, 2])
    assert z[1, 3] == pytest.approx(0.25) and z[1, 4] == pytest.approx(0.30) and np.isfinite(z[2, 2])
    assert agg["measured_any"][0, 0] and not agg["stable"][0, 0] and agg["out_of_range_any"][0, 2]


# ------------------------------------------------------------------ capture: accept, refuse, write, track
def test_still_capture_is_accepted_written_atomically_and_tracked(scene, tmp_path):
    calib = _pinhole()
    colours, depths, stamps = _still_sequence(scene)
    res = build_reference(colours, depths, stamps, calib, MASK, CaptureSettings.from_config(TCFG))
    assert res.ok, res.reasons
    assert res.diagnostics["mask_coverage"] > 0.95 and res.diagnostics["liver_median_depth_m"] == pytest.approx(Z, abs=1e-3)
    path = write_reference_npz(tmp_path / "ref.npz", res, calib)
    assert [p.name for p in tmp_path.iterdir()] == ["ref.npz"]           # no temporary file left
    g = load_reference_geometry(path, calib)                             # the tracker's own loader
    assert np.nanmedian(g["xyz_m"][..., 2]) == pytest.approx(Z, abs=1e-3)
    rt = RigidRuntime(TCFG, calib, RuntimeConfig(**RC))
    ev = rt.set_reference_geometry(g["image"], g["xyz_m"], g["valid"], stamp=1.0)[0]
    assert ev.values["event"] == "reference_ready", ev.message
    T = _pose((0, 0.5, 0.3), (1.0, -0.5, 0.5))
    pose = [o for o in rt.process_left(_views(scene, T)[0], 1.5) if o.kind == "pose"][0]
    assert pose.valid and np.linalg.norm(pose.T[:3, 3] - T[:3, 3]) < 0.002


def test_motion_low_coverage_false_and_unstable_depth_are_all_reported_and_nothing_is_written(scene, tmp_path):
    calib = _pinhole()
    s = CaptureSettings.from_config({**TCFG, "reference_geometry": {"min_mask_coverage": 0.85}})
    assert s.min_mask_coverage == 0.85
    colours = [_views(scene, _pose((0, 0, 0), (0.4 * k, 0, 0)))[0] for k in range(6)]       # liver moving
    _, depths, stamps = _still_sequence(scene)
    res = build_reference(colours, depths, stamps, calib, MASK, s)
    assert not res.ok and any("not still" in r for r in res.reasons)
    colours, depths, stamps = _still_sequence(scene)
    m = liver_mask_by_color(colours[0], **MASK)
    cum = np.cumsum(m.sum(1)) / m.sum()
    cut = np.searchsorted(cum, [0.25, 0.5, 0.75])                      # rows splitting the mask PIXELS in quarters
    g = np.random.default_rng(3)
    false = [d.copy() for d in depths]
    for k, d in enumerate(depths):
        d[: cut[0]] = np.nan                                       # a quarter of the liver without depth
        d[cut[2]:] += np.where(g.random((H - cut[2], W)) < 0.5, 0.0, 0.03)    # flickering depth
    res = build_reference(colours, depths, stamps, calib, MASK, s)
    joined = " | ".join(res.reasons)
    assert not res.ok and "consistent depth covers" in joined and "inconsistent depth" in joined
    for d in false:
        d[cut[0]:cut[1]] = Z + 0.15                                # a false patch 150 mm off on a quarter of the liver
    res_false = build_reference(colours, false, stamps, calib, MASK, s)
    assert not res_false.ok and any("from its median" in r for r in res_false.reasons)
    assert res_false.diagnostics["band_outlier_fraction"] == pytest.approx(0.25, abs=0.05)
    old = tmp_path / "ref.npz"
    old.write_bytes(b"previous reference")
    with pytest.raises(ValueError, match="refused"):
        write_reference_npz(old, res, calib)
    assert old.read_bytes() == b"previous reference"
    img = diagnostic_image(res)
    assert img.shape == (H, W, 3)


def test_wrong_size_and_too_few_pairs_are_refused(scene):
    calib = _pinhole()
    colours, depths, stamps = _still_sequence(scene)
    assert not build_reference(colours[:3], depths[:3], stamps[:3], calib, MASK, CaptureSettings.from_config(TCFG)).ok
    small = [d[:-2] for d in depths]
    res = build_reference(colours, small, stamps, calib, MASK, CaptureSettings.from_config(TCFG))
    assert not res.ok and "do not match" in res.reasons[0]
    with pytest.raises(ValueError, match="unknown"):
        CaptureSettings.from_config({"rgbd_capture": {"num_frame": 3}})


def test_recapture_gives_a_new_reference_id_new_targets_and_the_bridge_disarms(scene, tmp_path):
    calib = _pinhole()
    s = CaptureSettings.from_config(TCFG)
    rt = RigidRuntime(TCFG, calib, RuntimeConfig(**RC))
    ids, targets = [], []
    for k, T in enumerate((np.eye(4), _pose((0, 0, 2), (3, 0, 0)))):
        colours = [_views(scene, T)[0]] * 6
        _, depths, stamps = _still_sequence(scene, seed=k)
        res = build_reference(colours, depths, [10 * k + t for t in stamps], calib, MASK, s)
        assert res.ok, res.reasons
        g = load_reference_geometry(write_reference_npz(tmp_path / "ref.npz", res, calib), calib)
        ev = rt.set_reference_geometry(g["image"], g["xyz_m"], g["valid"], stamp=10 * k + 1.0)[0]
        assert ev.values["event"] == "reference_ready"
        ids.append(rt.reference_id)
        targets.append({n: p.copy() for n, p in rt.targets.items()})
    assert ids[0] != ids[1]
    br = TargetBridge("rigid", calib.R1, [TargetSpec("tool_1", anchor=np.array([0.0, 0.0, Z]))],
                      output_frame="left_optical", calibration_id=calibration_id(calib))
    vals = lambda r: {"reference_id": str(r), "calibration_id": calibration_id(calib)}  # noqa: E731
    br.update(Observation(1_000_000_000, str(ids[0]), True, np.eye(3), np.zeros(3), values=vals(ids[0])), 1.0)
    assert br.arm(1.0)[0] and br.state == "armed"
    br.update(Observation(1_100_000_000, str(ids[1]), True, np.eye(3), np.zeros(3), values=vals(ids[1])), 1.1)
    assert br.state != "armed"


# ------------------------------------------------------------------ pairing
def test_pairs_need_identical_or_bounded_stamps_and_real_time_between_them():
    pc = PairCollector(3, max_skew_s=0.0, min_interval_s=0.1)
    for t in (1.00, 1.033, 1.066, 1.10, 1.20):
        pc.add_depth(t, f"d{t}")
        pc.add_colour(t, f"c{t}")
    assert [p[0] for p in pc.pairs] == [1.00, 1.10, 1.20] and all(p[3] == 0 for p in pc.pairs) and pc.done
    pc = PairCollector(2, max_skew_s=0.0)
    pc.add_colour(1.0, "c")
    pc.add_depth(1.004, "d")                                         # 4 ms apart: not identical
    assert not pc.pairs
    pc = PairCollector(2, max_skew_s=0.005)
    pc.add_colour(1.0, "c")
    pc.add_depth(1.004, "d")
    pc.add_colour(1.1, "c2")
    pc.add_depth(1.1, "d2")
    assert [(p[1], p[2]) for p in pc.pairs] == [("c", "d"), ("c2", "d2")] and pc.pairs[0][3] == pytest.approx(0.004)


# ------------------------------------------------------------------ offline converter
def _write_recording(folder, scene, n=8, scale=0.001):
    (folder / "rgb").mkdir(parents=True)
    (folder / "depth").mkdir()
    img = _views(scene, np.eye(4))[0]
    for k in range(n):
        name = str(1_800_000_000_000_000_000 + k * 100_000_000)
        cv2.imwrite(str(folder / "rgb" / f"{name}.png"), img)
        cv2.imwrite(str(folder / "depth" / f"{name}.png"), np.full((H, W), round(Z / scale), np.uint16))


def _streams(path, aligned=True, fx=None):
    c = {"width": W, "height": H, "fx": float(fx or K[0, 0]), "fy": float(K[1, 1]), "ppx": float(K[0, 2]),
         "ppy": float(K[1, 2]), "model": "Inverse Brown Conrady", "coeffs": [0, 0, 0, 0, 0]}
    d = {"depth_scale_m": 0.001, "depth_aligned_to_colour": aligned, "colour": c}
    if not aligned:
        d.update(depth=dict(c, model="Brown Conrady"), colour_from_depth={"rotation": np.eye(3).ravel().tolist(),
                                                                         "translation_m": [0, 0, 0]})
    path.write_text(yaml.safe_dump(d))
    return path


def test_converter_writes_verified_files_and_refuses_placeholders_and_mismatches(scene, tmp_path):
    rec = tmp_path / "rec"
    _write_recording(rec, scene)
    tc = tmp_path / "track.yaml"
    tc.write_text(yaml.safe_dump(TCFG))
    calib, out = tmp_path / "cal.yaml", tmp_path / "out" / "ref.npz"
    args = ["convert", "--recording", str(rec), "--tracking-config", str(tc), "--start", "0", "--calibration", str(calib),
            "--out", str(out)]
    assert main(args + ["--streams", str(_streams(tmp_path / "s.yaml"))]) == 0
    g = load_reference_geometry(out, StereoCalibration.load(calib))
    assert np.nanmedian(g["xyz_m"][..., 2]) == pytest.approx(Z, abs=1e-3)
    assert json.loads((out.parent / "reference_capture.json").read_text())["ok"]
    # the same recording described as UNALIGNED depth with identity extrinsics: the same geometry
    out2 = tmp_path / "out2" / "ref.npz"
    assert main(args[:-1] + [str(out2), "--streams", str(_streams(tmp_path / "u.yaml", aligned=False))]) == 0
    g2 = load_reference_geometry(out2, StereoCalibration.load(calib))
    both = np.isfinite(g["xyz_m"][..., 2]) & np.isfinite(g2["xyz_m"][..., 2])
    assert both.mean() > 0.95 and np.allclose(g["xyz_m"][both], g2["xyz_m"][both], atol=1e-6)
    with pytest.raises(ValueError, match="not overwritten"):         # other intrinsics vs the existing file
        main(args + ["--streams", str(_streams(tmp_path / "f.yaml", fx=K[0, 0] * 1.02))])
    template = REPO / "configs/sensors/rgbd-streams.example.yaml"
    with pytest.raises(ValueError, match="missing"):                 # the unfilled template is refused
        load_streams(template)


# ------------------------------------------------------------------ metric board check
def _board_image(sq=0.02, cols=7, rows=5):
    canvas = np.full((H, W), 255, np.uint8)                          # board on the plane z = Z, facing the camera
    px = K[0, 0] * sq / Z
    x0, y0 = W / 2 - (cols + 1) * px / 2, H / 2 - (rows + 1) * px / 2
    for i in range(cols + 1):
        for j in range(rows + 1):
            if (i + j) % 2 == 0:
                cv2.rectangle(canvas, (int(round(x0 + i * px)), int(round(y0 + j * px))),
                              (int(round(x0 + (i + 1) * px)) - 1, int(round(y0 + (j + 1) * px)) - 1), 0, -1)
    return cv2.cvtColor(cv2.GaussianBlur(canvas, (3, 3), 0.7), cv2.COLOR_GRAY2BGR)


def test_board_capture_check_and_verified_record_keep_the_calibration_identity(tmp_path):
    rec = tmp_path / "board"
    (rec / "rgb").mkdir(parents=True)
    (rec / "depth").mkdir()
    for k in range(8):
        name = str(1_800_000_000_000_000_000 + k * 100_000_000)
        cv2.imwrite(str(rec / "rgb" / f"{name}.png"), _board_image())
        cv2.imwrite(str(rec / "depth" / f"{name}.png"), np.full((H, W), round(Z / 0.001), np.uint16))
    tc = tmp_path / "track.yaml"
    tc.write_text(yaml.safe_dump(TCFG))
    cal, npz = tmp_path / "cal.yaml", tmp_path / "b" / "board.npz"
    base = ["convert", "--recording", str(rec), "--streams", str(_streams(tmp_path / "s.yaml")), "--tracking-config",
            str(tc), "--start", "0", "--calibration", str(cal), "--out", str(npz)]
    assert main(base) == 1                                        # a board is not a liver: refused as a reference
    assert main(base + ["--board"]) == 0
    before = calibration_id(StereoCalibration.load(cal))
    chk = ["metric-board", "--npz", str(npz), "--calibration", str(cal), "--pattern", "7x5", "--report",
           str(tmp_path / "r.json")]
    assert main(chk + ["--square-mm", "25", "--record-verified", str(cal)]) == 1      # wrong square: FAIL, nothing recorded
    assert "metric_verified" not in StereoCalibration.load(cal).meta
    assert main(chk + ["--square-mm", "20", "--record-verified", str(cal)]) == 0
    after = StereoCalibration.load(cal)
    assert calibration_id(after) == before and calibration_status(after).startswith("verified")
    with pytest.raises(SystemExit, match="not the checked"):         # another existing file is never overwritten
        main(chk + ["--square-mm", "20", "--record-verified", str(tc)])
    # camera-frame corners for the camera-to-KUKA registration (depth and solvePnP agree on this flat board)
    for extra, d in (([], "c_depth"), (["--square-mm", "20"], "c_pnp")):
        assert main(["board-corners", "--npz", str(npz), "--calibration", str(cal), "--pattern", "7x5",
                        "--out-dir", str(tmp_path / d)] + extra) == 0
    rows = [ln.split(",") for ln in (tmp_path / "c_depth" / "camera_base_pairs.csv").read_text().splitlines()[1:]]
    pnp = [ln.split(",") for ln in (tmp_path / "c_pnp" / "camera_base_pairs.csv").read_text().splitlines()[1:]]
    assert len(rows) == 35 and all(r[4:11] == [""] * 7 for r in rows)
    assert all(abs(float(r[3]) - Z) < 1e-4 for r in rows)
    assert max(abs(float(a[k]) - float(b[k])) for a, b in zip(rows, pnp) for k in (1, 2, 3)) < 5e-4
    assert (tmp_path / "c_depth" / "corner_ids.png").exists()
    with pytest.raises(SystemExit, match="exists"):
        main(["board-corners", "--npz", str(npz), "--calibration", str(cal), "--pattern", "7x5",
                 "--out-dir", str(tmp_path / "c_depth")])


def test_board_check_measures_depth_scale_against_the_printed_square():
    sq, cols, rows = 0.02, 7, 5
    canvas = np.full((H, W), 255, np.uint8)                          # board on the plane z = Z, facing the camera
    px = K[0, 0] * sq / Z
    x0, y0 = W / 2 - (cols + 1) * px / 2, H / 2 - (rows + 1) * px / 2
    for i in range(cols + 1):
        for j in range(rows + 1):
            if (i + j) % 2 == 0:
                cv2.rectangle(canvas, (int(round(x0 + i * px)), int(round(y0 + j * px))),
                              (int(round(x0 + (i + 1) * px)) - 1, int(round(y0 + (j + 1) * px)) - 1), 0, -1)
    img = cv2.cvtColor(cv2.GaussianBlur(canvas, (3, 3), 0.7), cv2.COLOR_GRAY2BGR)
    calib = _pinhole()
    good = metric_board_check(img, organized_xyz(np.full((H, W), Z), K, np.zeros(5)), calib, (cols, rows), sq)
    assert good["ok"] and abs(good["scale_error_pct"]) < 0.5 and abs(good["depth_over_pnp_pct"]) < 0.5
    assert good["plane_rms_mm"] < 0.1
    far = metric_board_check(img, organized_xyz(np.full((H, W), 1.02 * Z), K, np.zeros(5)), calib, (cols, rows), sq)
    assert far["scale_error_pct"] == pytest.approx(2.0, abs=0.5) and far["depth_over_pnp_pct"] == pytest.approx(2.0, abs=0.5)
