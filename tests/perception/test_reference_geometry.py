"""Opt-in external reference geometry (tracking config ``reference_source: geometry``): the monocular calibration, the
reference surface from an organized point cloud, its checks and refusals, known-motion tracking through a DISTORTED
single camera, equivalence with the stereo reference on the same scene, and the target bridge frame for one camera."""

import cv2
import numpy as np
import pytest

from liver_tracking.geometry.calibration import (
    Rectifier, StereoCalibration, calibration_id, calibration_status, monocular_calibration,
)
from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
from liver_tracking.reference.organized import load_reference_geometry
from liver_tracking.geometry.camera import Camera, xyz_reprojection_error
from liver_tracking.reference.surface import ReferenceSurface
from liver_tracking.targeting.bridge import Observation, TargetBridge, TargetSpec
from tests.perception.test_rigid_runtime import CFG as STEREO_CFG
from tests.perception.test_rigid_runtime import K, H, W, Z, _calib, _pose, _scene, _views

D = np.array([-0.12, 0.05, 0.001, -0.0005, 0.0])           # visible barrel distortion (~4 px at the corners)
GEO_CFG = {"reference_source": "geometry", "liver_mask": STEREO_CFG["liver_mask"], "targets": {"pixels": {}}}
RC = dict(pose_rate_hz=10.0, lk_gap_reset_s=0.5, target_source="anatomical")


def _mono(**kw):
    return monocular_calibration((W, H), K, D, meta={"source": "synthetic test"}, **kw)


def _raw_pixels_to_rays(K_, D_):
    """Undistorted normalized ray (x, y, 1) of every raw pixel (h, w, 3)."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xd, yd = (u - K_[0, 2]) / K_[0, 0], (v - K_[1, 2]) / K_[1, 1]
    k1, k2, p1, p2, k3 = D_
    x, y = xd.copy(), yd.copy()
    for _ in range(100):           # exact fixed-point inversion of OpenCV's 5-coefficient model
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x = (xd - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / rad
        y = (yd - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / rad
    return np.dstack([x, y, np.ones((H, W))])


RAYS = _raw_pixels_to_rays(K, D)
MAP = (K[0, 0] * RAYS[..., 0] + K[0, 2]).astype(np.float32), (K[1, 1] * RAYS[..., 1] + K[1, 2]).astype(np.float32)


def _raw_view(img, T):
    """What the DISTORTED camera sees: the exact pinhole (K) view of the moved plane, then lens distortion D."""
    pinhole = _views(img, T)[0]
    return cv2.remap(pinhole, MAP[0], MAP[1], cv2.INTER_CUBIC, borderValue=(128, 128, 128))


def _plane_xyz():
    """Organized cloud of the reference plane z = Z on the raw (distorted) pixel grid, metres, camera frame."""
    return RAYS * Z


@pytest.fixture(scope="module")
def scene():
    return _scene()


@pytest.fixture(scope="module")
def tracked(scene):
    rt = RigidRuntime(GEO_CFG, _mono(), RuntimeConfig(**RC))
    outs = rt.set_reference_geometry(_raw_view(scene, np.eye(4)), _plane_xyz(), stamp=1.0)
    truth, stamp = {}, 1.0
    for k in range(1, 13):
        stamp += 0.05
        T = _pose((0, 0.4 * k, 0.3 * k), (0.6 * k, -0.3 * k, 0.5 * k))
        truth[round(stamp, 6)] = T
        outs += rt.process_left(_raw_view(scene, T), stamp)
    return rt, outs, truth


# ------------------------------------------------------------------ monocular calibration
def test_monocular_calibration_only_undistorts_and_round_trips(tmp_path):
    c = _mono()
    assert c.is_monocular and np.array_equal(c.R1, np.eye(3)) and np.array_equal(c.P1[:, :3], K) and c.K2 is None
    img = _scene()
    rect = Rectifier(c)
    assert rect.map_r is None
    with pytest.raises(ValueError, match="monocular"):
        rect.rectify(img, img)
    und = cv2.remap(img, *rect.map_l, cv2.INTER_LINEAR)
    ref = cv2.undistort(img, K, D, None, K)
    assert np.mean(np.abs(und.astype(int) - ref.astype(int))) < 2.0      # plain undistortion to K, no rotation
    c.save(tmp_path / "mono.yaml")
    back = StereoCalibration.load(tmp_path / "mono.yaml")
    assert back.is_monocular and calibration_id(back) == calibration_id(c) != calibration_id(_calib())
    assert calibration_status(back).startswith("unverified: monocular camera model (synthetic test)")
    assert calibration_status(monocular_calibration((W, H), K, D, meta={"metric_verified": "ruler 12-09"})).startswith("verified")
    with pytest.raises(ValueError, match="skew"):
        monocular_calibration((W, H), np.array([[600, 1, 320], [0, 600, 240], [0, 0, 1.0]]), D)
    with pytest.raises(ValueError, match="distortion"):
        monocular_calibration((W, H), K, [0.1, 0.2, 0.3])


def test_each_reference_source_requires_its_calibration_type():
    with pytest.raises(ValueError, match="requires a monocular calibration"):
        RigidRuntime(GEO_CFG, _calib())
    with pytest.raises(ValueError, match="cannot build a stereo reference"):
        RigidRuntime(STEREO_CFG, _mono())
    with pytest.raises(ValueError, match="reference_source"):
        RigidRuntime({**GEO_CFG, "reference_source": "rgbd"}, _mono())
    stereo = RigidRuntime(STEREO_CFG, _calib())
    with pytest.raises(ValueError, match="reference_source: geometry"):
        stereo.set_reference_geometry(_scene(), _plane_xyz())
    assert stereo.reference_source == "stereo" and stereo.state == "collecting_reference"      # unchanged default


# ------------------------------------------------------------------ reference surface from an organized cloud
def test_surface_from_xyz_lies_on_the_undistorted_rays_at_the_measured_depth():
    c = _mono()
    cam = Camera(c.P1, 1.0, (W, H))
    s = ReferenceSurface.from_xyz(_plane_xyz(), cam, K, D)
    ok = np.isfinite(s.X[..., 2])
    assert ok.mean() > 0.95                                   # all but the distortion-cropped border
    assert np.abs(s.X[..., 2][ok] - Z).max() < 1e-6           # the plane's depth
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    uv = cam.project(s.X[ok])
    assert np.abs(uv - np.c_[u[ok], v[ok]]).max() < 1e-6      # each point projects onto its own working pixel


def test_surface_from_xyz_invents_no_depth_at_holes_or_occlusion_edges():
    c = _mono()
    cam = Camera(c.P1, 1.0, (W, H))
    xyz = _plane_xyz().copy()
    xyz[200:240, 300:340] = np.nan                            # a specular hole
    valid = np.ones((H, W), bool)
    valid[:, :40] = False                                     # invalid by the sensor's own mask
    xyz[:, 400:] *= 1.05                                      # a 7.5 mm depth step at column 400
    s = ReferenceSurface.from_xyz(xyz, cam, K, D, valid=valid)
    x = cam.project(_plane_xyz()[220, 320][None])[0]
    assert not np.isfinite(s.X[int(round(x[1])), int(round(x[0]))]).any()
    ok = np.isfinite(s.X[..., 2])
    raw_u = cv2.projectPoints(s.X[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)[:, 0]
    # nothing interpolated from the invalid raw columns. OpenCV 4.x remap (the ROS system Python) quantizes sample
    # positions to 1/32 px: a ray within 1/64 px of column 40 is sampled AT column 40 (a valid pixel).
    assert raw_u.min() >= 40 - 1 / 32
    col = cam.project(_plane_xyz()[240, 400][None])[0]
    assert not np.isfinite(s.X[240, int(round(col[0])) - 1:int(round(col[0])) + 1, 2]).any()


def test_reprojection_check_detects_wrong_intrinsics():
    xyz = _plane_xyz()
    assert xyz_reprojection_error(xyz, K, D)["rms_px"] < 1e-3
    K_bad = K.copy()
    K_bad[0, 0] *= 1.01
    assert xyz_reprojection_error(xyz, K_bad, D)["rms_px"] > 1.0
    assert xyz_reprojection_error(xyz, K, np.zeros(5))["rms_px"] > 1.0          # distortion ignored


# ------------------------------------------------------------------ runtime: geometry reference and known motion
def test_geometry_runtime_waits_for_its_reference_and_never_collects_stereo(scene):
    rt = RigidRuntime(GEO_CFG, _mono(), RuntimeConfig(**RC))
    assert rt.state == "waiting"
    assert rt.process_left(_raw_view(scene, np.eye(4)), 0.5) == [] and rt.state == "waiting"
    rt.capture_reference()
    assert rt.state == "waiting"


def test_known_motion_through_a_distorted_single_camera(tracked):
    rt, outs, truth = tracked
    ready = [o for o in outs if o.values.get("event") == "reference_ready"]
    assert len(ready) == 1 and rt.reference_id == 1
    info = rt.reference_info
    assert info["reference_source"] == "geometry" and info["xyz_reprojection_rms_px"] < 1e-3
    assert "not verified" in info["geometry_status"] and rt.calibration_status.startswith("unverified")
    poses = [o for o in outs if o.kind == "pose" and o.valid]
    assert len(poses) >= 5
    for o in poses:
        T = truth[round(o.stamp, 6)]
        assert np.abs(o.T[:3, 3] - T[:3, 3]).max() < 0.002
        for t in o.targets.values():
            assert np.allclose(t["now"], o.T[:3, :3] @ t["reference"] + o.T[:3, 3])
            assert np.linalg.norm(t["now"] - (T[:3, :3] @ t["reference"] + T[:3, 3])) < 0.002


def test_images_older_than_the_geometry_reference_are_refused(tracked, scene):
    rt = RigidRuntime(GEO_CFG, _mono(), RuntimeConfig(**RC))
    rt.set_reference_geometry(_raw_view(scene, np.eye(4)), _plane_xyz(), stamp=2.0)
    out = rt.process_left(_raw_view(scene, np.eye(4)), 1.9)
    assert out[0].values["event"] == "out_of_order"


@pytest.mark.parametrize("case", ["wrong_intrinsics", "low_coverage", "wrong_size"])
def test_inconsistent_geometry_is_refused_not_used(scene, case):
    rt = RigidRuntime(GEO_CFG, _mono(), RuntimeConfig(**RC))
    img, xyz = _raw_view(scene, np.eye(4)), _plane_xyz()
    if case == "wrong_intrinsics":
        xyz = _raw_pixels_to_rays(K * np.array([[1.02], [1.02], [1.0]]), D) * Z     # cloud from another lens model
    elif case == "low_coverage":
        xyz = xyz.copy()
        xyz[:, : int(W * 0.7)] = np.nan
    else:
        xyz = xyz[:-2]
    out = rt.set_reference_geometry(img, xyz, stamp=1.0)
    assert [o.values["event"] for o in out] == ["reference_failed"] and out[0].values["level"] == "error"
    assert rt.state == "waiting" and rt.tracker is None and rt.reference_id is None
    assert rt.process_left(img, 1.1) == []                                         # no pose without a reference


def test_reference_geometry_file_units_frame_and_calibration_identity(tmp_path, scene):
    c = _mono()
    img = _raw_view(scene, np.eye(4))
    np.savez(tmp_path / "ok.npz", image=img, xyz=_plane_xyz() * 1000, xyz_units="mm", frame="camera_optical",
             stamp=3.5, calibration_id=calibration_id(c))
    g = load_reference_geometry(tmp_path / "ok.npz", c)
    assert np.allclose(g["xyz_m"], _plane_xyz()) and g["stamp"] == 3.5
    bad = {"unitless": dict(xyz_units="cm"), "mm_as_m": dict(xyz_units="m"), "frame": dict(frame="stereo_rect_left_optical"),
           "calibration": dict(calibration_id="0123456789abcdef")}
    for name, kw in bad.items():
        args = dict(image=img, xyz=_plane_xyz() * 1000, xyz_units="mm", frame="camera_optical", **{})
        args.update(kw)
        np.savez(tmp_path / f"{name}.npz", **args)
        with pytest.raises(ValueError):
            load_reference_geometry(tmp_path / f"{name}.npz", c)
    np.savez(tmp_path / "nounits.npz", image=img, xyz=_plane_xyz(), frame="camera_optical")
    with pytest.raises(ValueError, match="missing"):
        load_reference_geometry(tmp_path / "nounits.npz", c)


# ------------------------------------------------------------------ equivalence with the stereo reference
def stereo_surface_as_organized_xyz(rt) -> np.ndarray:
    """The stereo runtime's reference surface (rectified left frame, working grid) as an organized cloud on the RAW
    left pixel grid in the LEFT camera frame: raw pixel -> rectified working pixel (bilinear sample) -> R1^T X."""
    c, s = rt.calib, rt.scale
    w, h = c.image_size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    r = cv2.undistortPoints(np.c_[u.ravel(), v.ravel()].reshape(-1, 1, 2), c.K1, c.D1, R=c.R1, P=c.P1).reshape(h, w, 2)
    r = ((r + 0.5) * s - 0.5).astype(np.float32)
    X = np.dstack([cv2.remap(rt.surface.X[..., k].astype(np.float32), r[..., 0], r[..., 1], cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) for k in range(3)]).astype(float)
    return X @ c.R1                                            # rows: (R1^T X)^T = X^T R1


def test_geometry_reference_reproduces_the_stereo_reference_and_its_tracking(scene):
    st = RigidRuntime(STEREO_CFG, _calib(), RuntimeConfig(reference_frames=5, **RC))
    stamp = 0.0
    for _ in range(5):
        stamp += 0.05
        L, R = _views(scene, np.eye(4))
        st.add_right(R, stamp)
        st.process_left(L, stamp)
    assert st.reference_id == 1
    c = st.calib
    mono = monocular_calibration(c.image_size, c.K1, c.D1, K_new=c.P1[:, :3])
    geo = RigidRuntime(GEO_CFG, mono, RuntimeConfig(**RC))
    out = geo.set_reference_geometry(_views(scene, np.eye(4))[0], stereo_surface_as_organized_xyz(st), stamp=stamp)
    assert out[0].values["event"] == "reference_ready", out[0].message
    # the same anatomical targets in both: the stereo targets expressed in the left camera frame
    geo.targets = {n: c.R1.T @ p for n, p in st.targets.items()}
    errs = []
    for k in range(1, 9):
        stamp += 0.05
        T = _pose((0, 0.4 * k, 0.3 * k), (0.6 * k, -0.3 * k, 0.5 * k))
        L = _views(scene, T)[0]
        a = [o for o in st.process_left(L, stamp) if o.kind == "pose" and o.valid]
        b = [o for o in geo.process_left(L, stamp) if o.kind == "pose" and o.valid]
        assert len(a) == len(b)
        for oa, ob in zip(a, b):
            for n in oa.targets:
                errs.append(np.linalg.norm(c.R1.T @ oa.targets[n]["now"] - ob.targets[n]["now"]))
    assert len(errs) >= 4 * len(st.targets) and max(errs) < 2e-4                   # < 0.2 mm on every target


# ------------------------------------------------------------------ target bridge: one camera, no rotation


def test_bridge_with_a_monocular_calibration_publishes_the_camera_frame_unrotated():
    import json
    c = _mono()
    p_ref = np.array([0.01, -0.02, 0.15])
    br = TargetBridge("rigid", c.R1, [TargetSpec("tool_1", anchor=p_ref)], output_frame="left_optical",
                      calibration_id=calibration_id(c))
    T = _pose((0, 3, 2), (4, -2, 1))
    vals = {"reference_id": "1", "calibration_id": calibration_id(c)}
    br.update(Observation(1_000_000_000, "1", True, np.eye(3), np.zeros(3), values=vals), 1.0)
    ok, _, msgs = br.arm(1.0)
    assert ok and np.allclose(json.loads(msgs[0].data)["position"], p_ref)
    msgs = br.update(Observation(1_100_000_000, "1", True, T[:3, :3], T[:3, 3], values=vals), 1.1)
    assert np.allclose(json.loads(msgs[0].data)["position"], T[:3, :3] @ p_ref + T[:3, 3])


def test_invalid_configured_target_refuses_rgbd_reference(scene):
    cfg = {**GEO_CFG, "targets": {"pixels": {"tip": (float("nan"), 200)}}}
    runtime = RigidRuntime(cfg, _mono(), RuntimeConfig())
    image = _raw_view(scene, np.eye(4))
    failure, = runtime.set_reference_geometry(image, _plane_xyz(), stamp=1.0)
    assert failure.values["event"] == "reference_failed" and "configured target 'tip'" in failure.message
    assert runtime.state == "waiting" and runtime.reference_id is None and not runtime.targets
    assert runtime.process_left(image, 1.1) == []
