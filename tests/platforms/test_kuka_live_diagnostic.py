"""Read-only live diagnostic (SYNTHETIC geometry from kuka_synthetic.py)."""

import json

import numpy as np
import pytest

from tests.fixtures import kuka_synthetic as S
from liver_tracking.platforms.kuka.live_diagnostic import LiveDiagnostic


def _report(mode="tool-tip"):
    c = S.runner_config()
    r = dict(mode=mode, base_frame="synthetic_base", flange_frame="synthetic_flange")
    if mode == "tool-tip":
        r.update(camera_to_base_m=c["camera_to_base_m"],
                 tool=dict(flange_from_tool_m=c["flange_from_tool_m"], source="synthetic"))
    else:   # offset-absorbed: same rotation, translation shifted by -R_f t_tool
        t = np.array(c["camera_to_base_m"])
        t[:3, 3] -= S.FLANGE_R @ S.FLANGE_FROM_TOOL[:3, 3]
        r.update(T_base_from_camera_offset_absorbed=t.tolist())
    return r


def _cfg(mode="tool-tip"):
    c = S.runner_config()
    if mode == "fixed-orientation":     # the workspace box then bounds the FLANGE origin, not the tip
        shift = S.FLANGE_R @ S.FLANGE_FROM_TOOL[:3, 3]
        c["settings"]["lower"] = (np.array(c["settings"]["lower"]) - shift).tolist()
        c["settings"]["upper"] = (np.array(c["settings"]["upper"]) - shift).tolist()
    return dict(target_topic="/liver_tracking/target", camera_frame=S.CAMERA_FRAME, base_frame="synthetic_base",
                flange_frame="synthetic_flange", registration_report=_report(mode), max_initial_offset_m=0.05,
                settings=c["settings"])


@pytest.mark.parametrize("mode", ["tool-tip", "fixed-orientation"])
def test_reports_the_controllers_residual_without_any_command_field(mode):
    d = LiveDiagnostic(_cfg(mode), allow_synthetic=True)
    robot, cam, now, out = S.SimRobot(S.START_TOOL), S.TARGET_CAM.copy(), 1000.0, None
    for k in range(60):
        now += 0.1
        if k == 30:
            cam = cam + np.array([0.008, 0.0, -0.004])          # SYNTHETIC hand move; the robot stays put
        d.on_target(S.target_json(cam, now - 0.03, k + 1))
        d.on_flange(robot.flange(), now - 0.002)
        out = d.tick(now, 0.1)
        if k == 29:
            assert out["controller_state"] == "FOLLOW" and out["residual_norm_mm"] < 1e-6
            np.testing.assert_allclose(out["initial_offset_m"], S.INITIAL_OFFSET, atol=1e-9)
    moved = S.target_base(cam) - S.target_base(S.TARGET_CAM)
    np.testing.assert_allclose(out["residual_m"], moved, atol=1e-9)    # direction and size of the compensation
    assert out["diagnostic_only"] is True and out["interlocks_evaluated"] is False
    assert out["absolute_positions_valid"] is (mode == "tool-tip")
    assert not {"displacement_m", "valid", "motion_authorized", "valid_for_execution"} & set(out)
    json.dumps(out, allow_nan=False)


def test_holds_without_flange_pose_and_refuses_synthetic_config_by_default():
    d = LiveDiagnostic(_cfg(), allow_synthetic=True)
    d.on_target(S.target_json(S.TARGET_CAM, 999.97, 1))
    assert d.tick(1000.0, 0.1)["controller_state"] == "HOLD"
    with pytest.raises(ValueError, match="synthetic"):
        LiveDiagnostic(_cfg())


def test_report_frames_must_match_the_config():
    cfg = _cfg()
    cfg["base_frame"] = "synthetic_other_base"
    with pytest.raises(ValueError, match="frames differ"):
        LiveDiagnostic(cfg, allow_synthetic=True)


def test_compose_registration_writes_two_valid_read_only_configs(tmp_path):
    from dataclasses import asdict

    from liver_tracking.control.core import Settings
    from liver_tracking.platforms.kuka.compose_registration import main

    link = {"translation_m": None, "quaternion_xyzw": None}
    inputs = {
        "base_frame": "base", "flange_frame": "flange", "calibration_world_frame": "base",
        "calibration_camera_frame": "colour_optical", "color_optical_frame": "colour_optical",
        "target_frame": "left_optical", "calibration_source": "unit-test fixture",
        "validation_summary": "unit test", "max_initial_offset_m": 0.05,
        "workspace_lower_m": [-0.2, -0.3, -0.4], "workspace_upper_m": [0.2, 0.3, 0.4],
        "base_from_calibration_world": link, "calibration_camera_from_color_optical": link,
        "calibration_world_from_camera": {
            "translation_m": [0.1, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
        },
    }
    observations, settings = tmp_path / "inputs.json", tmp_path / "settings.json"
    observations.write_text(json.dumps(inputs))
    settings.write_text(json.dumps(asdict(Settings())))
    out = tmp_path / "result"
    main([str(observations), "--settings", str(settings), "--out-dir", str(out)])

    for name, topic in (("kuka_target1", "/liver_tracking/target"), ("kuka_target2", "/liver_tracking/target_2")):
        cfg = json.loads((out / f"{name}.json").read_text())
        diagnostic = LiveDiagnostic(cfg)
        assert cfg["target_topic"] == topic
        assert cfg["camera_frame"] == "left_optical"
        np.testing.assert_allclose(diagnostic.base_from_camera[:3, 3], [0.1, 0, 0])
        with pytest.raises(ValueError, match="camera frame differs"):
            LiveDiagnostic(dict(cfg, registration_camera_frame="unverified"))
