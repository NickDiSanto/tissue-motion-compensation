"""Compose a verified eye-to-hand calibration and write read-only configs for both targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from liver_tracking.platforms.kuka.camera_base_fit import quat_matrix
from liver_tracking.platforms.kuka.live_diagnostic import LiveDiagnostic


def vector(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} needs {size} finite numbers")
    return a


def transform(inputs, key, parent, child):
    record = inputs[key]
    supplied = record["translation_m"] is not None or record["quaternion_xyzw"] is not None
    if parent == child:
        if supplied:
            raise ValueError(f"{key}: leave both values null when the frame names are identical")
        return np.eye(4)
    t = vector(record["translation_m"], 3, f"{key}.translation_m")
    q = vector(record["quaternion_xyzw"], 4, f"{key}.quaternion_xyzw")
    matrix = np.eye(4)
    matrix[:3, :3] = quat_matrix(q)
    matrix[:3, 3] = t
    return matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--settings", required=True, type=Path,
                        help="reviewed controller settings JSON with diagnostic workspace bounds")
    args = parser.parse_args(argv)
    inputs = json.loads(args.inputs.read_text())
    for key in ("base_frame", "flange_frame", "calibration_world_frame", "calibration_camera_frame",
                "color_optical_frame", "target_frame", "calibration_source", "validation_summary"):
        if not isinstance(inputs[key], str) or not inputs[key].strip():
            parser.error(f"fill {key} with confirmed information")
    base, flange = inputs["base_frame"], inputs["flange_frame"]
    world, camera, optical = (inputs[k] for k in ("calibration_world_frame", "calibration_camera_frame",
                                                  "color_optical_frame"))
    corrected = (transform(inputs, "base_from_calibration_world", base, world)
                 @ transform(inputs, "calibration_world_from_camera", world, camera)
                 @ transform(inputs, "calibration_camera_from_color_optical", camera, optical))
    out = args.out_dir.resolve()
    fit_path = out / "camera_to_base_report.json"
    report = dict(mode="hand-eye", base_frame=base, flange_frame=flange, camera_frame=optical,
                  camera_to_base_m=corrected.tolist(), source=inputs["calibration_source"],
                  validation_summary=inputs["validation_summary"], transform_inputs=inputs)
    config = json.loads(Path(__file__).with_name("diagnostic.example.json").read_text())
    bound = inputs["max_initial_offset_m"]
    if not isinstance(bound, (int, float)) or isinstance(bound, bool) or not np.isfinite(bound) or bound <= 0:
        parser.error("fill max_initial_offset_m with a reviewed positive bound in metres")
    config.update(base_frame=base, flange_frame=flange, max_initial_offset_m=bound,
                  camera_frame=inputs["target_frame"], registration_camera_frame=optical,
                  registration_report=str(fit_path), settings=json.loads(args.settings.read_text()))
    config["settings"].update(
        lower=vector(inputs["workspace_lower_m"], 3, "workspace_lower_m").tolist(),
        upper=vector(inputs["workspace_upper_m"], 3, "workspace_upper_m").tolist(),
    )
    # Validate with the same parser the ROS node uses without starting ROS.
    LiveDiagnostic(dict(config, registration_report=report))
    files = {fit_path: report,
             out / "kuka_target1.json": config,
             out / "kuka_target2.json": dict(config, target_topic="/liver_tracking/target_2")}
    if any(path.exists() for path in files):
        parser.error("output files already exist; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        print(path)


if __name__ == "__main__":
    main()
