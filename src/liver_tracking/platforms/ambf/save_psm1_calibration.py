#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy

from liver_tracking.platforms.ambf.ambf_adapter import AmbfRobot
from liver_tracking.platforms.ambf.cameras import make_reader
from liver_tracking.control.core import frame_matrix




def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--controller-output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--rectification",
        type=Path,
        required=True,
        help="JSON containing the actual left rectification matrix R1"
    )

    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())

    rectification = json.loads(
        args.rectification.read_text()
    )

    R1 = np.asarray(
        rectification["R1"], dtype=float
    ).reshape(3, 3)

    if not np.allclose(R1.T @ R1, np.eye(3), atol=1e-5):
        raise ValueError("Invalid rectification rotation")

    if not np.isclose(np.linalg.det(R1), 1.0, atol=1e-5):
        raise ValueError("Invalid rectification determinant")

    rclpy.init()
    reader = None

    try:

        # Connect to PSM1 without using the liver pose.
        robot = AmbfRobot("psm1", None)

        reader = make_reader()

        parent = robot.sim.get_obj_handle(
            cfg["camera_parent"],
            required=True
        )

        print("Waiting for camera calibration...")

        deadline = time.monotonic() + 20.0
        cal = None
        last_error = "No camera messages received"

        while time.monotonic() < deadline:

            rclpy.spin_once(reader, timeout_sec=0.1)

            now = (
                reader.get_clock().now().nanoseconds * 1e-9
            )

            try:

                T_world_parent = frame_matrix(
                    parent.get_pose()
                )

                cal = reader.calibration(
                    T_world_parent,
                    robot.units_per_m,
                    cfg["camera_pose_reference"],
                    now,
                    cfg["camera_transform_max_age_s"]
                )

                if cal is not None:
                    break

            except ValueError as exc:
                last_error = str(exc)

        if cal is None:
            raise RuntimeError(
                f"Camera calibration unavailable: {last_error}"
            )

        # PSM1 base pose in AMBF world coordinates.
        T_world_psm1_base = np.asarray(
            robot.base_world(), dtype=float
        )

        # Raw OpenCV optical camera poses.
        T_world_left_optical = np.asarray(
            cal["T_world_left_optical"], dtype=float
        )

        T_world_right_optical = np.asarray(
            cal["T_world_right_optical"], dtype=float
        )

        # Convert rectified left optical coordinates
        # back to raw left optical coordinates.
        T_optical_from_rectified = np.eye(4)
        T_optical_from_rectified[:3, :3] = R1.T

        # Rectified left camera pose in world.
        T_world_left_rectified = (
            T_world_left_optical
            @ T_optical_from_rectified
        )

        # World -> PSM1 base.
        T_psm1_base_world = np.linalg.inv(
            T_world_psm1_base
        )

        # Camera -> PSM1 base transformations.
        T_psm1_base_left_optical = (
            T_psm1_base_world
            @ T_world_left_optical
        )

        T_psm1_base_left_rectified = (
            T_psm1_base_world
            @ T_world_left_rectified
        )

        result = {

            "arm": "psm1",

            "units": "m",

            "source": "AMBF ground truth",

            "calibration_confirmed": False,

            "baseline_m": float(cal["baseline"]),

            "T_world_psm1_base":
                T_world_psm1_base.tolist(),

            "T_world_left_optical":
                T_world_left_optical.tolist(),

            "T_world_right_optical":
                T_world_right_optical.tolist(),

            "R1":
                R1.tolist(),

            "T_world_left_rectified":
                T_world_left_rectified.tolist(),

            "T_psm1_base_left_optical":
                T_psm1_base_left_optical.tolist(),

            "T_psm1_base_left_rectified":
                T_psm1_base_left_rectified.tolist(),

            "T_left_rectified_psm1_base":
                np.linalg.inv(
                    T_psm1_base_left_rectified
                ).tolist(),

            # TargetBridge publishes left_optical after undoing stereo rectification.
            "world_from_left_optical":
                T_world_left_optical.tolist(),

            "K_left":
                cal["K_left"].tolist(),

            "K_right":
                cal["K_right"].tolist(),

            "D_left":
                cal["D_left"].tolist(),

            "D_right":
                cal["D_right"].tolist(),

            "T_right_left":
                cal["T_right_left"].tolist(),

            "left_pose_stamp":
                float(cal["left_pose_stamp"]),

            "right_pose_stamp":
                float(cal["right_pose_stamp"]),

            "camera_position_world_m":
                T_world_left_rectified[:3, 3].tolist(),

            "psm1_base_position_world_m":
                T_world_psm1_base[:3, 3].tolist()
        }

        # Save standalone hand-eye calibration.
        args.output.parent.mkdir(
            parents=True, exist_ok=True
        )

        args.output.write_text(
            json.dumps(result, indent=4) + "\n"
        )

        # Generate controller-compatible configuration.
        cfg["arm"] = "psm1"

        cfg["world_from_left_optical"] = result["world_from_left_optical"]

        # Remain unconfirmed until independently validated.
        cfg["calibration_confirmed"] = False

        args.controller_output.parent.mkdir(
            parents=True, exist_ok=True
        )

        args.controller_output.write_text(
            json.dumps(cfg, indent=4) + "\n"
        )

        print("\nStereo baseline:")
        print(f"{cal['baseline'] * 1000:.3f} mm")

        print("\nWorld from PSM1 base:")
        print(T_world_psm1_base)

        print("\nWorld from rectified left camera:")
        print(T_world_left_rectified)

        print("\nPSM1 base from rectified left camera:")
        print(T_psm1_base_left_rectified)

        print("\nSaved hand-eye calibration:")
        print(args.output.resolve())

        print("\nSaved controller configuration:")
        print(args.controller_output.resolve())

        print("\nCalibration requires independent validation.")

    finally:

        if reader is not None:
            reader.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()