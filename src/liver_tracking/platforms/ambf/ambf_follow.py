#!/usr/bin/env python3
"""Connect the group's liver and PSM1 to the bounded target-following controller.
Default read-only preview; --execute is blocked. Reviewed isolated AMBF PSM1 opt-in only.
"""

import argparse
import csv
import json
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np

from liver_tracking.platforms.ambf.ambf_adapter import AmbfRobot, source_stamp
from liver_tracking.platforms.ambf.cameras import make_reader
from liver_tracking.control.core import (
    Settings,
    Supervisor,
    Target,
    frame_matrix,
    rigid,
    transform,
    xyz,
)
from liver_tracking.control.geometry import load_obj, pixel_to_surface, project
from liver_tracking.control.metrics import RunMetrics
from liver_tracking.control.preview_init import initialize_target, preview_message
from liver_tracking.control.displacement import displacement_message
from liver_tracking.control.preview_routing import PreviewRouting
from liver_tracking.control.live_settle_preview import LiveSettlePreview
from liver_tracking.platforms.ambf.sim_execution import SimExecution, check_sim_profile
from liver_tracking.control.robot_safety import SafetyGate
from liver_tracking.control.kuka_cell import KukaCellMonitor



def main():
    with ExitStack() as resources:
        run(resources)


def run(resources):
    if "--execute" in sys.argv[1:]:
        raise SystemExit("Safety upgrade is preview-only: model/geometry/stop evidence not verified.")
    import rclpy
    from rclpy.node import Node
    from rclpy.utilities import remove_ros_args
    from std_msgs.msg import String

    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--source", choices=["liver", "vision"], default="liver")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--execute-sim", action="store_true", help="Reviewed isolated AMBF PSM1 only; never hardware")
    ap.add_argument("--arm", choices=["psm1", "psm2"], help="AMBF preview arm")
    ap.add_argument("--target-topic", help="Absolute input topic for this arm")
    ap.add_argument("--output-prefix", help="Absolute preview topic prefix for this arm")
    ap.add_argument("--mode", choices=["stabilized", "continuous"], help="Preview policy; default continuous for vision")
    ap.add_argument("--policy", choices=["original", "settle"], default="original",
                    help="Opt-in experimental settle recovery for vision mode (preview by default)")
    ap.add_argument("--init-timeout", type=float, default=30.0)
    ap.add_argument("--display", action="store_true")
    ap.add_argument(
        "--select-click",
        action="store_true",
        help="Select visible mesh surface in stereo image; no commands until selected",
    )
    ap.add_argument("--vertex-index", type=int)
    ap.add_argument("--anchor", type=Path)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--mesh", type=Path, help="External liver mesh for simulator ground-truth mode")
    a = ap.parse_args(remove_ros_args(args=sys.argv)[1:])
    if a.source == "liver" and a.mesh is None:
        ap.error("--mesh is required with --source liver")
    if a.execute:
        raise SystemExit("Safety upgrade is preview-only.")
    if a.policy == "settle" and a.source != "vision":
        ap.error("settle policy is vision-only, not mesh-anchor mode")
    if a.source == "vision" and (a.anchor or a.select_click or a.vertex_index is not None):
        ap.error("vision initializes from published target; mesh selection is liver-only")
    if not np.isfinite(a.init_timeout) or a.init_timeout <= 0:
        ap.error("--init-timeout must be positive")
    cfg = json.loads(a.config.read_text())
    cfg["arm"] = a.arm or cfg["arm"]
    cfg["target_topic"] = a.target_topic or ("/liver_tracking/target_2" if a.arm == "psm2" else cfg["target_topic"])
    routing = PreviewRouting(cfg["arm"], cfg["target_topic"],
                             a.output_prefix or cfg.get("output_prefix") or
                             ("/liver_control" if cfg["arm"] == "psm1" else "/liver_control/psm2"))
    if cfg["arm"] == "psm2" and (routing.target == "/liver_tracking/target" or routing.prefix == "/liver_control"):
        ap.error("psm2 requires a distinct target topic and output prefix")
    cfg["output_prefix"] = routing.prefix
    sim_joint_step_limits = None
    if a.execute_sim:
        sim_joint_step_limits = check_sim_profile(cfg, cfg["arm"], a.source)
        if cfg.get("world_from_left_optical") is None:
            ap.error("simulation execution requires explicit reviewed static camera transform")
        rigid(cfg["world_from_left_optical"])
    limit = float(cfg["max_allowed_tracking_error_m"])
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid following discrepancy bound")
    cfg["mode"] = a.mode or ("continuous" if a.source == "vision" else cfg["mode"])
    if not np.isfinite(a.seconds) or a.seconds <= 0:
        raise ValueError("seconds must be positive")
    hz = float(cfg["control_hz"])
    if not 20 <= hz <= 200:
        raise ValueError("Review control_hz: expected 20..200")
    if (
        not np.isfinite(float(cfg["target_hz_ground_truth"]))
        or float(cfg["target_hz_ground_truth"]) <= 0
    ):
        raise ValueError("Invalid ground-truth target rate")
    if not rclpy.ok():
        rclpy.init()
        resources.callback(lambda: rclpy.shutdown() if rclpy.ok() else None)
    robot = (AmbfRobot(cfg["arm"], None, simulation_execution=True, sim_joint_step_limits=sim_joint_step_limits) if a.execute_sim
             else AmbfRobot(cfg["arm"], cfg["liver_object"] if a.source == "liver" else None))
    safety = SafetyGate(None, "AMBF_" + cfg["arm"].upper())
    # The team export supplies no KUKA configuration or cell status channel.
    cell = KukaCellMonitor(None)

    class TargetNode(Node):
        def __init__(self):
            super().__init__(routing.node)
            self.lock = threading.Lock()
            self.latest = None
            self.error = None
            self.packet_count = 0
            self.preview = self.create_publisher(String, routing.preview, 10)
            self.status = self.create_publisher(String, routing.status, 10)
            self.displacement = self.create_publisher(String, routing.displacement, 1)
            self.sim_status = self.create_publisher(String, routing.prefix + "/sim_execution", 1) if a.execute_sim else None
            if a.source == "vision":
                self.create_subscription(String, cfg["target_topic"], self.callback, 1)

        def callback(self, msg):
            try:
                t = Target.from_json(msg.data)
                if t.source != "vision":
                    raise ValueError("Vision mode rejects ground-truth messages")
                with self.lock:
                    self.latest = t
                    self.packet_count += 1
                    self.error = None
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                OverflowError,
            ) as exc:
                with self.lock:
                    self.latest = None
                    self.packet_count += 1
                    self.error = str(exc)

    node = TargetNode()
    resources.callback(node.destroy_node)
    cameras = make_reader("liver_stereo_reader" if cfg["arm"] == "psm1" else "liver_stereo_reader_psm2") if a.display or a.select_click else None
    if cameras:
        resources.callback(cameras.destroy_node)
    if a.display or a.select_click:
        import cv2

        resources.callback(cv2.destroyAllWindows)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    if cameras:
        executor.add_node(cameras)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    resources.callback(thread.join, timeout=2)
    resources.callback(executor.shutdown)

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    out = a.out or Path("outputs") / "ambf" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": a.source,
        "policy": a.policy,
        "node_name": routing.node,
        "displacement_topic": routing.displacement,
        "preview_topic": routing.preview,
        "status_topic": routing.status,
        "commands_enabled": a.execute_sim,
        "simulation_only_execution": a.execute_sim,
        "sim_execution_status_topic": routing.prefix + "/sim_execution" if a.execute_sim else None,
        "ground_truth_used_for_control": a.source == "liver",
        "runtime_validation": "Must be validated in the installed AMBF setup; not physical dVRK code",
        "config": cfg,
        "units_per_m": robot.units_per_m,
        "offset_semantics": "Constant vector in PSM base frame; vision always preserves initial measured offset",
        "clock": "ROS node clock, compared with original AMBF/vision acquisition stamps",
    }
    with (out / "run_metadata.json").open("x") as metadata_file:
        json.dump(manifest, metadata_file, indent=2)
    fixed_camera = None
    def resolve_input(target, wb, t):
        nonlocal fixed_camera
        if target is None:
            return None
        if target.frame == "world":
            return np.eye(4)
        if target.frame == cfg["arm"] + "_base":
            return wb
        if target.frame != "left_optical":
            raise ValueError("Unsupported target frame " + target.frame)
        if cfg.get("world_from_left_optical") is not None:
            if not cfg.get("calibration_confirmed"):
                raise ValueError("Static camera transform not confirmed")
            return rigid(cfg["world_from_left_optical"])
        if cameras:
            parent = robot.sim.get_obj_handle(cfg["camera_parent"], required=True)
            cal = cameras.calibration(frame_matrix(parent.get_pose()), robot.units_per_m,
                                      cfg["camera_pose_reference"], t,
                                      cfg["camera_transform_max_age_s"])
            if cal:
                observed = cal["T_world_left_optical"]
                if fixed_camera is None:
                    fixed_camera = observed.copy()
                if (np.linalg.norm(fixed_camera[:3, 3] - observed[:3, 3]) > 0.0001
                    or not np.allclose(fixed_camera[:3, :3], observed[:3, :3], atol=0.001)):
                    raise ValueError("Camera moved in fixed-rig mode; publish acquisition-time world/base coordinates")
                return fixed_camera
        raise ValueError("Need confirmed camera transform or --display fixed-rig camera reader")

    setting_keys = set(Settings.__dataclass_fields__)
    params = {k: v for k, v in cfg.items() if k in setting_keys}
    initial_settings = Settings(**params)
    initial_settings.check()
    if a.source == "liver":
        verts, faces, digest = load_obj(
            a.mesh, robot.units_per_m
        )
    start_wait = time.monotonic()
    tool = None
    last_pose_issue = "no fresh source timestamp"
    while time.monotonic() - start_wait < 8:
        try:
            tool, stamp = robot.measured()
            if 0 <= now() - stamp < 0.1:
                break
        except (ValueError, RuntimeError, TypeError, AttributeError, IndexError) as exc:
            last_pose_issue = str(exc)
        time.sleep(0.05)
    else:
        raise RuntimeError(f"No fresh AMBF tool state within 8 s ({last_pose_issue})")
    if a.source == "vision":
        deadline = time.monotonic() + a.init_timeout
        issue = "no published target"
        print("Waiting for valid published target on " + cfg["target_topic"], flush=True)
        while rclpy.ok() and time.monotonic() < deadline:
            t = now()
            with node.lock:
                initial = node.latest
                error = node.error
            try:
                if error:
                    raise ValueError(error)
                if initial is None:
                    raise ValueError("no published target")
                tool, pose_stamp = robot.measured()
                wb = robot.base_world()
                bw = np.linalg.inv(wb)
                initial_target_base, offset = initialize_target(
                    initial, tool[:3, 3], pose_stamp, t, resolve_input(initial, wb, t),
                    bw, initial_settings, float(cfg["max_initial_offset_m"]))
            except (ValueError, TypeError, RuntimeError) as exc:
                issue = str(exc)
                time.sleep(0.05)
                continue
            break
        else:
            raise RuntimeError("Vision initialization timed out: " + issue)
        target_id = initial.target_id
        robot.start_orientation = tool[:3, :3].copy()
        local = None
        anchor = dict(target_id=target_id, source="published_vision", seq=initial.seq,
                      acquisition_stamp_s=initial.stamp, pose_stamp_s=pose_stamp,
                      input_frame=initial.frame, target_base_m=initial_target_base.tolist(),
                      tool_base_m=tool[:3, 3].tolist(), offset_base_m=offset.tolist())
    else:
        wb = robot.base_world()
        bw = np.linalg.inv(wb)
        wl = robot.liver_world()
        if a.anchor:
            anchor = json.loads(a.anchor.read_text())
            if anchor["mesh_sha256"] != digest or not np.isclose(
                anchor["raw_units_per_m"], robot.units_per_m
            ):
                raise ValueError("Anchor mesh/unit mismatch")
            local = xyz(anchor["point_liver_m"])
            target_id = anchor["target_id"]
            if not isinstance(target_id, str) or not target_id:
                raise ValueError("Missing anchor identity")
        elif a.select_click:
            if not a.display:
                a.display = True
            import cv2

            parent = robot.sim.get_obj_handle(cfg["camera_parent"], required=True)
            clicked = []
            cv2.namedWindow("Select liver surface")
            cv2.setMouseCallback(
                "Select liver surface",
                lambda event, x, y, flags, param: (
                    clicked.append((x, y)) if event == cv2.EVENT_LBUTTONDOWN else None
                ),
            )
            local = None
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and local is None:
                pair = cameras.snapshot()
                cal = cameras.calibration(
                    frame_matrix(parent.get_pose()),
                    robot.units_per_m,
                    cfg["camera_pose_reference"],
                    now(),
                    cfg["camera_transform_max_age_s"],
                )
                if pair is not None and cal is not None and 0 <= now() - pair[0] < 0.2:
                    cv2.imshow("Select liver surface", pair[1])
                    key = cv2.waitKey(15) & 255
                    if key == ord("q"):
                        raise KeyboardInterrupt
                    if clicked:
                        hit = pixel_to_surface(
                            clicked.pop(),
                            cal["K_left"],
                            cal["D_left"],
                            cal["T_world_left_optical"],
                            robot.liver_world(),
                            verts,
                            faces,
                        )
                        if hit is not None:
                            local, face_index = hit
                        else:
                            print(
                                "Click did not intersect the liver mesh; select a liver surface pixel."
                            )
                else:
                    time.sleep(0.05)
            cv2.destroyWindow("Select liver surface")
            if local is None:
                raise RuntimeError("No surface selected within 60 s")
            target_id = "liver_surface_1"
        else:
            if a.vertex_index is None:
                tool_local = transform(np.linalg.inv(wl), transform(wb, tool[:3, 3]))
                index = int(np.argmin(np.linalg.norm(verts - tool_local, axis=1)))
            else:
                index = a.vertex_index
            if not 0 <= index < len(verts):
                raise ValueError("Invalid mesh vertex index")
            local = verts[index]
            target_id = "liver_vertex_" + str(index)
        # Live selection uses the mesh and current body pose; no video-derived depth is assumed.
        # Selection can take a minute. Re-read both poses before deriving the offset.
        tool, pose_stamp = robot.measured()
        bw = np.linalg.inv(robot.base_world())
        wl = robot.liver_world()
        liver_stamp = source_stamp(robot.liver)
        selected_time = now()
        if not (
            0 <= selected_time - pose_stamp < 0.1 and 0 <= selected_time - liver_stamp < 0.1
        ):
            raise RuntimeError("Need fresh tool and liver poses when anchoring")
        robot.start_orientation = tool[:3, :3].copy()
        initial_target_base = transform(bw, transform(wl, local))
        offset = (
            tool[:3, 3] - initial_target_base
            if cfg["offset_mode"] == "preserve_initial"
            else np.asarray(cfg["fixed_offset_base_m"], float)
        )
        if cfg["offset_mode"] not in ("preserve_initial", "fixed"):
            raise ValueError("Invalid offset mode")
        max_offset = float(cfg["max_initial_offset_m"])
        if not np.isfinite(max_offset) or max_offset <= 0:
            raise ValueError("Invalid max_initial_offset_m")
        if a.execute and np.linalg.norm(tool[:3, 3] - initial_target_base) > max_offset:
            raise ValueError(
                "Initial tool-to-anchor distance exceeds the configured limit. Position the simulated tool nearer first."
            )
        anchor = dict(
            target_id=target_id,
            point_liver_m=local.tolist(),
            mesh_sha256=digest,
            raw_units_per_m=robot.units_per_m,
            selected_world_m=transform(robot.liver_world(), local).tolist(),
            offset_base_m=offset.tolist(),
        )
    (out / "target_anchor.json").write_text(json.dumps(anchor, indent=2))
    manifest["anchor"] = anchor
    (out / "run_metadata.json").write_text(json.dumps(manifest, indent=2))
    print("Target:", json.dumps(anchor), flush=True)
    radius = float(cfg["workspace_radius_about_start_m"])
    if not 0 < radius <= 0.1:
        raise ValueError(
            "Workspace radius must be 0..0.1 m for this simulation adapter"
        )
    params["lower"] = tuple(np.minimum(tool[:3, 3], initial_target_base) - radius)
    params["upper"] = tuple(np.maximum(tool[:3, 3], initial_target_base) + radius)
    supervisor = Supervisor(Settings(**params), offset)
    supervisor.identity = target_id
    if a.source == "vision":
        # Use the initialization observation as the discontinuity reference, without
        # counting it as a later acquisition or generating a startup proposal.
        supervisor.last_seq = initial.seq
        supervisor.last_stamp = initial.stamp
        supervisor.last_position = initial_target_base.copy()
        supervisor.last_packet = initial
        supervisor.window.append(initial_target_base.copy())
    recovery = (LiveSettlePreview(supervisor, initial, initial_target_base)
                if a.policy == "settle" else None)
    sim_exec = SimExecution(robot, supervisor.s) if a.execute_sim else None
    fields = [
        "ros_time_s",
        "pose_stamp_s",
        "liver_stamp_s",
        "elapsed_s",
        "source",
        "state",
        "reason",
        "target_id",
        "seq",
        "source_stamp_s",
        "target_age_s",
        "input_frame",
        "input_valid",
        "input_confidence",
        "input_x_m",
        "input_y_m",
        "input_z_m",
        "target_x_base_m",
        "target_y_base_m",
        "target_z_base_m",
        "desired_x_m",
        "desired_y_m",
        "desired_z_m",
        "tool_x_m",
        "tool_y_m",
        "tool_z_m",
        "command_x_m",
        "command_y_m",
        "command_z_m",
        "following_estimate_error_mm",
        "candidate_jump_mm",
        "candidate_acquisition_gap_s",
        "candidate_following_error_mm",
        "known_anchor_error_mm",
        "fixed_baseline_known_anchor_error_mm",
        "commands_enabled",
        "safety_verdict",
        "kuka_cell_verdict",
        "motion_authorized",
        "candidate_joint_positions",
        "ik_verdict",
        "action_seq",
        "action_valid",
        "action_dx_m",
        "action_dy_m",
        "action_dz_m",
        "sim_execution_status",
    ]
    f = (out / "control_log.csv").open("w", newline="")
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    start_tool = tool[:3, 3].copy()
    latest = None
    seq = 0
    next_gt = -float("inf")
    start_wall = time.monotonic()
    last_wall = start_wall - 1 / hz
    last_state = None
    last_ros = None
    summary_errors = []
    state_samples = {}
    state_time_s = {}
    fault_reasons = {}
    sim_command_ages_ms = []
    oracle_errors = []
    baseline_errors = []
    held = 0
    metrics = RunMetrics()
    elapsed = 0.0
    action_run_id = uuid.uuid4().hex
    action_seq = 0
    if a.display:
        import cv2
    try:
        while rclpy.ok() and time.monotonic() - start_wall < a.seconds:
            tick = time.monotonic()
            dt = tick - last_wall
            last_wall = tick
            t = now()
            elapsed = tick - start_wall
            if last_ros is not None and t < last_ros - 0.001:
                supervisor.fail("ROS clock reset: restart required")
            last_ros = t
            tool, pose_stamp = robot.measured()
            wb = robot.base_world()
            bw = np.linalg.inv(wb)
            wl = robot.liver_world() if a.source == "liver" else None
            liver_stamp = source_stamp(robot.liver) if a.source == "liver" else None
            if a.source == "liver" and t >= next_gt:
                latest = Target(
                    transform(wl, local),
                    liver_stamp,
                    "world",
                    target_id,
                    seq,
                    True,
                    1.0,
                    "sim_ground_truth",
                )
                seq += 1
                next_gt = t + 1 / float(cfg["target_hz_ground_truth"])
            error = None
            if a.source == "vision":
                with node.lock:
                    latest = node.latest
                    error = node.error
                    packet_count = node.packet_count
                    node.packet_count = 0
            world_from_input = None
            jump_mm = gap_s = candidate_error_mm = None
            try:
                if latest is not None and latest.target_id != target_id:
                    supervisor.fail("Target identity changed; restart/reselect required")
                if latest is not None and latest.valid and latest.confidence >= supervisor.s.min_confidence:
                    world_from_input = resolve_input(latest, wb, t)
                    # Diagnostic only; never overrides the supervisor's decisions.
                    p_candidate = transform(bw, transform(world_from_input, latest.position))
                    candidate_error_mm = float(np.linalg.norm(p_candidate + offset - tool[:3, 3])) * 1000
                    if supervisor.last_position is not None and latest.seq > supervisor.last_seq:
                        jump_mm = float(np.linalg.norm(p_candidate - supervisor.last_position)) * 1000
                        gap_s = latest.stamp - supervisor.last_stamp
                if error:
                    decision = (recovery.interrupt("malformed perception message: " + error)
                                if recovery else supervisor.invalidate("malformed perception message: " + error))
                elif recovery:
                    decision = recovery.step(latest, tool[:3, 3], pose_stamp, t, dt,
                                             world_from_input, bw, packet_count, limit)
                else:
                    decision = supervisor.step(
                        latest, tool[:3, 3], pose_stamp, t, dt, world_from_input, bw
                    )
            except ValueError as e:
                decision = supervisor.fail(str(e))
            if (
                not recovery and decision.desired is not None
                and np.linalg.norm(decision.desired - tool[:3, 3])
                > cfg["max_allowed_tracking_error_m"]
            ):
                decision = supervisor.fail(
                    "following discrepancy exceeds configured bound"
                )
            # Audit candidate IK; the published vector is visualization-only.
            cell_verdict = cell.evaluate(None, t)
            safety_verdict = safety.fault or "NO_CANDIDATE"
            candidate_joints = None
            ik_verdict = "NO_CANDIDATE"
            if decision.command is not None:
                try:
                    candidate_joints = robot.candidate_joints(decision.command).tolist()
                    ik_verdict = "IK_CHECK_PASSED"
                except Exception as exc:
                    ik_verdict = "IK_REJECTED: " + str(exc)
                verdict = safety.evaluate(candidate_joints, decision.command, None, None, t, dt)
                safety_verdict = verdict.reason
            # Authorization is intentionally independent of geometric preview state.
            # Missing safety evidence never grants permission; tracking faults still latch.
            state_samples[decision.state] = state_samples.get(decision.state, 0) + 1
            state_time_s[decision.state] = state_time_s.get(decision.state, 0.0) + (dt if np.isfinite(dt) and dt > 0 else 0.0)
            if decision.state == "FAULT":
                fault_reasons[decision.reason] = fault_reasons.get(decision.reason, 0) + 1
            if decision.state != "FOLLOW":
                held += 1
            estimate_error = (
                float(np.linalg.norm(decision.desired - tool[:3, 3])) * 1000
                if decision.desired is not None
                else None
            )
            # Independent mesh reference is available only in the legacy liver mode.
            oracle_desired = (transform(bw, transform(wl, local)) + offset
                              if a.source == "liver" else None)
            oracle_error = (
                float(np.linalg.norm(oracle_desired - tool[:3, 3])) * 1000
                if oracle_desired is not None and 0 <= t - liver_stamp <= 0.1
                else None
            )
            baseline_error = (
                float(np.linalg.norm(oracle_desired - start_tool)) * 1000
                if oracle_error is not None
                else None
            )
            if (
                not -supervisor.s.future_tolerance
                <= t - pose_stamp
                <= supervisor.s.max_pose_age
            ):
                estimate_error = oracle_error = baseline_error = None
            if estimate_error is not None:
                summary_errors.append(estimate_error)
            if oracle_error is not None:
                oracle_errors.append(oracle_error)
                baseline_errors.append(baseline_error)
            metrics.record(supervisor.last_packet, decision, t, elapsed)
            row = dict(
                ros_time_s=t,
                pose_stamp_s=pose_stamp,
                liver_stamp_s=liver_stamp,
                elapsed_s=elapsed,
                source=a.source,
                state=decision.state,
                reason=decision.reason,
                target_id=latest.target_id if latest else "",
                seq=latest.seq if latest else "",
                source_stamp_s=latest.stamp if latest else "",
                target_age_s=decision.age,
                input_frame=latest.frame if latest else "",
                input_valid=latest.valid if latest else "",
                input_confidence=latest.confidence if latest else "",
                following_estimate_error_mm=estimate_error,
                candidate_jump_mm=jump_mm,
                candidate_acquisition_gap_s=gap_s,
                candidate_following_error_mm=candidate_error_mm,
                known_anchor_error_mm=oracle_error,
                fixed_baseline_known_anchor_error_mm=baseline_error,
                commands_enabled=a.execute_sim,
                safety_verdict=safety_verdict,
                kuka_cell_verdict=cell_verdict.reason,
                motion_authorized=False,
                candidate_joint_positions=json.dumps(candidate_joints),
                ik_verdict=ik_verdict,
            )
            for prefix, vec in [
                ("input", latest.position if latest and latest.valid else None),
                ("tool", tool[:3, 3]),
                ("desired", decision.desired),
                ("command", decision.command),
            ]:
                for j, axis in enumerate("xyz"):
                    row[f"{prefix}_{axis}_m"] = float(vec[j]) if vec is not None else ""
            p_base = decision.desired - offset if decision.desired is not None else None
            for j, axis in enumerate("xyz"):
                row[f"target_{axis}_base_m"] = (
                    float(p_base[j]) if p_base is not None else ""
                )
            action = displacement_message(decision, tool[:3, 3], pose_stamp, t, dt,
                                          supervisor.s, cfg["arm"], action_run_id,
                                          action_seq, latest, ik_verdict)
            action_seq += 1
            row.update(action_seq=action["seq"], action_valid=action["valid"])
            for axis, value in zip("xyz", action["displacement_m"]):
                row[f"action_d{axis}_m"] = value
            row["sim_execution_status"] = sim_exec.tick(action, now(), dt) if sim_exec else "PREVIEW_ONLY"
            if sim_exec:
                if row["sim_execution_status"] == "SIM_SENT" and latest is not None:
                    sim_command_ages_ms.append(1000 * (now() - latest.stamp))
                node.sim_status.publish(String(data=json.dumps(dict(schema="liver_sim_execution/v1",
                    simulation_only=True, physical_motion_authorized=False, run_id=action["run_id"],
                    seq=action["seq"], stamp_s=now(), status=row["sim_execution_status"],
                    state=decision.state, measured_position_m=tool[:3,3].tolist()), allow_nan=False)))
            writer.writerow(row)
            node.displacement.publish(String(data=json.dumps(action, allow_nan=False)))
            preview = preview_message(decision, cfg["arm"], a.source,
                                      safety_verdict, cell_verdict.reason, ik_verdict)
            node.preview.publish(String(data=json.dumps(preview)))
            node.status.publish(String(data=decision.state + ": " + decision.reason))
            if decision.state != last_state:
                print(decision.state, decision.reason, flush=True)
                last_state = decision.state
            if a.display:
                pair = cameras.snapshot()
                if pair is not None:
                    view = pair[1]
                    parent = robot.sim.get_obj_handle(
                        cfg["camera_parent"], required=True
                    )
                    try:
                        cal = cameras.calibration(
                            frame_matrix(parent.get_pose()),
                            robot.units_per_m,
                            cfg["camera_pose_reference"],
                            t,
                            cfg["camera_transform_max_age_s"],
                        )
                        if cal:
                            markers = [
                                (transform(wb, tool[:3, 3]), (0, 255, 0)),
                            ]
                            if a.source == "liver":
                                markers.append((transform(wl, local), (0, 220, 255)))
                            if a.source == "vision" and p_base is not None:
                                markers.append((transform(wb, p_base), (255, 160, 30)))
                            for p, color in markers:
                                uv = project(
                                    p,
                                    cal["T_world_left_optical"],
                                    cal["K_left"],
                                    cal["D_left"],
                                )
                                if uv is not None:
                                    cv2.drawMarker(
                                        view, uv, color, cv2.MARKER_CROSS, 18, 2
                                    )
                        cv2.putText(
                            view,
                            a.source
                            + " | "
                            + decision.state
                            + " | "
                            + ("AMBF SIM ONLY" if a.execute_sim else "PREVIEW"),
                            (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1,
                        )
                        cv2.imshow(
                            "Read-only preview: yellow model anchor, blue vision, green tool",
                            view,
                        )
                        if cv2.waitKey(1) & 255 == ord("q"):
                            break
                    except ValueError:
                        pass
            time.sleep(max(0, 1 / hz - (time.monotonic() - tick)))
    finally:
        if sim_exec:
            try:
                sim_exec.stop("runner exit", now())
            except Exception as exc:
                sim_exec.fault = sim_exec.fault or ("shutdown hold unavailable: " + str(exc))
        f.close()
        report = dict(
            source=a.source,
            policy=a.policy,
            commands_enabled=a.execute_sim,
            sim_commands_sent=sim_exec.sent if sim_exec else 0,
            sim_hold_requests=sim_exec.holds if sim_exec else 0,
            sim_execution_fault=sim_exec.fault if sim_exec else None,
            settle_reanchors=recovery.policy.reanchors if recovery else 0,
            settle_quarantine_active_end=recovery.policy.active if recovery else False,
            hold_cycles=held,
            state_samples=state_samples,
            state_time_s=state_time_s,
            fault_reason_samples=fault_reasons,
            estimate_error_median_mm=float(np.median(summary_errors)) if summary_errors else None,
            estimate_error_p95_mm=float(np.percentile(summary_errors,95)) if summary_errors else None,
            sim_command_age_p95_ms=float(np.percentile(sim_command_ages_ms,95)) if sim_command_ages_ms else None,
            estimate_rmse_mm=float(np.sqrt(np.mean(np.square(summary_errors))))
            if summary_errors
            else None,
            known_anchor_rmse_mm=float(np.sqrt(np.mean(np.square(oracle_errors))))
            if oracle_errors
            else None,
            fixed_baseline_known_anchor_rmse_mm=float(
                np.sqrt(np.mean(np.square(baseline_errors)))
            )
            if baseline_errors
            else None,
            paired_known_anchor_samples=len(oracle_errors),
            **metrics.summary(elapsed),
            limitation="Simulation-only execution or read-only preview; no physical validation. Known-anchor metrics are liver mode only; vision has no independent ground truth.",
        )
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        print("Results:", out.resolve())


if __name__ == "__main__":
    main()
