"""Numerical tests of the shared controller with declared synthetic observations."""

import json
import math
from collections import Counter, deque

import numpy as np
import yaml

from liver_tracking.control.core import Settings, Supervisor, Target
from liver_tracking.control.geometry import load_obj
from liver_tracking.control.metrics import RunMetrics
from liver_tracking.control.motion import load_profile, position_at, rpy


def scene_geometry(root):
    scene = yaml.safe_load((root / "Liver/liver.yaml").read_text())["BODY Liver"][
        "location"
    ]
    rotation = rpy(*[scene["orientation"][axis] for axis in ("r", "p", "y")])
    vertices, faces, digest = load_obj(
        root / "Liver/high_res/Liver_scaled_from_mesh_0000.obj"
    )
    rotated = vertices @ rotation.T
    projected = rotated @ rpy(0.85, 0, -0.45).T
    index = int(
        np.argmax(projected[:, 2] - 0.5 * np.linalg.norm(projected[:, :2], axis=1))
    )
    return rotated, faces, digest, index, [scene["position"][axis] for axis in "xyz"]


def simulate(
    root, motions, mode="stabilized", seed=7, delay=0.27, condition="dropout", overrides=None, noise_std_m=0.00005
):
    allowed = {
        "clean",
        "dropout",
        "low_confidence",
        "workspace",
        "identity",
        "local_motion",
    }
    if condition not in allowed or not np.isfinite(delay) or delay < 0:
        raise ValueError("Invalid experiment condition or delay")
    if not np.isfinite(noise_std_m) or noise_std_m < 0:
        raise ValueError("Invalid noise standard deviation")
    cfg = json.loads((root / "config/controller.json").read_text())
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError("Unknown configuration override: " + ", ".join(sorted(unknown)))
        cfg = {**cfg, **overrides}
    settings = Settings(
        **{
            key: value
            for key, value in cfg.items()
            if key in Settings.__dataclass_fields__
        }
    )
    settings.mode = mode
    # The standalone test uses the same fixed world axes as the original mesh demo.
    settings.lower, settings.upper = (-0.3, -0.3, -0.3), (0.3, 0.3, 0.3)
    settings.check()
    vertices, _, digest, index, origin = scene_geometry(root)
    anchor = vertices[index]
    offset = np.array([0.0, 0.0, 0.005])
    tool = anchor + offset
    baseline = tool.copy()
    segments, duration = load_profile(motions)
    supervisor = Supervisor(settings, offset)
    metrics = RunMetrics()
    dt, hz, plant_tau = 0.01, float(cfg["target_hz_ground_truth"]), 0.025
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid target rate")
    rng = np.random.default_rng(seed)
    queued, latest, next_observation, sequence = deque(), None, 0.0, 0
    rows, delivery_ages = [], []
    max_command_step, non_follow_displacement = 0.0, 0.0
    max_command_lead, max_tool_speed, previous_command = 0.0, 0.0, None
    for tick in range(round(duration / dt) + 1):
        elapsed = tick * dt
        rigid_point = anchor + position_at(elapsed, segments)
        truth = rigid_point.copy()
        if condition == "local_motion" and 6.0 <= elapsed <= 14.0:
            truth[2] += 0.002 * math.sin(math.pi * (elapsed - 6.0) / 8.0) ** 2
        desired = truth + offset
        if elapsed >= next_observation - 1e-9:
            if condition != "dropout" or not 8.0 <= elapsed < 9.0:
                observed = rigid_point + rng.normal(0.0, noise_std_m, 3)
                confidence = (
                    0.2
                    if condition == "low_confidence" and 8.0 <= elapsed < 9.0
                    else 1.0
                )
                identity = "mesh_vertex_" + str(index)
                if condition == "workspace" and elapsed >= 8.0:
                    observed[0] = 2.0
                if condition == "identity" and elapsed >= 8.0:
                    identity = "different_point"
                queued.append(
                    (
                        elapsed + delay,
                        Target(
                            observed,
                            1.0 + elapsed,
                            "world",
                            identity,
                            sequence,
                            confidence=confidence,
                            source="sim_ground_truth",
                        ),
                    )
                )
            sequence += 1
            next_observation += 1.0 / hz
        delivered = 0
        while queued and queued[0][0] <= elapsed + 1e-9:
            _, latest = queued.popleft()
            delivery_ages.append((1.0 + elapsed - latest.stamp) * 1000.0)
            delivered += 1
        decision = supervisor.step(
            latest, tool, 1.0 + elapsed, 1.0 + elapsed, dt, np.eye(4), np.eye(4)
        )
        metrics.record(supervisor.last_packet, decision, 1.0 + elapsed, elapsed)
        old_tool = tool.copy()
        command_step = 0.0
        if decision.command is not None:
            # Increment between consecutive setpoints (restarts at the measured tool).
            reference = tool if previous_command is None else previous_command
            command_step = float(np.linalg.norm(decision.command - reference))
            max_command_step = max(max_command_step, command_step)
            max_command_lead = max(
                max_command_lead, float(np.linalg.norm(decision.command - tool))
            )
            previous_command = decision.command.copy()
            tool += (1.0 - math.exp(-dt / plant_tau)) * (decision.command - tool)
        else:
            previous_command = None
        max_tool_speed = max(max_tool_speed, float(np.linalg.norm(tool - old_tool)) / dt)
        if decision.state != "FOLLOW":
            non_follow_displacement = max(
                non_follow_displacement, float(np.linalg.norm(tool - old_tool))
            )
        row = dict(
            time_s=elapsed,
            state=decision.state,
            reason=decision.reason,
            source="sim_ground_truth_delayed",
            error_mm=float(np.linalg.norm(tool - desired)) * 1000.0,
            baseline_error_mm=float(np.linalg.norm(baseline - desired)) * 1000.0,
            target_age_s=decision.age if np.isfinite(decision.age) else None,
            vertex_index=index,
            source_seq=latest.seq if latest else None,
            acquisition_s=latest.stamp - 1.0 if latest else None,
            delivered_packets=delivered,
            command_step_m=command_step,
        )
        for label, vector in [
            ("target", truth),
            ("rigid_target", rigid_point),
            ("tool", tool),
        ]:
            row.update(
                {f"{label}_{axis}_m": float(vector[i]) for i, axis in enumerate("xyz")}
            )
        rows.append(row)
    errors = np.array([row["error_mm"] for row in rows])
    baseline_errors = np.array([row["baseline_error_mm"] for row in rows])
    states = Counter(row["state"] for row in rows)
    # Sample fractions are reported separately from discrete-event recovery intervals.
    summary = dict(
        evidence="Offline point-plant simulation on group mesh",
        mesh_sha256=digest,
        vertex_index=index,
        motion_profile=motions.name,
        seed=seed,
        condition=condition,
        known_liver_yaml_world_origin_m=origin,
        control_frame="world-aligned origin at initial liver origin",
        observation_hz=hz,
        artificial_delay_s=delay,
        mode=mode,
        simulation_dt_s=dt,
        controlled_rmse_mm=float(np.sqrt(np.mean(errors**2))),
        stationary_rmse_mm=float(np.sqrt(np.mean(baseline_errors**2))),
        p95_error_mm=float(np.percentile(errors, 95)),
        max_error_mm=float(errors.max()),
        hold_cycles=len(rows) - states["FOLLOW"],
        state_samples=dict(states),
        follow_sample_fraction=states["FOLLOW"] / len(rows),
        max_command_step_mm=max_command_step * 1000.0,
        max_command_speed_mm_s=max_command_step * 1000.0 / dt,
        max_command_lead_mm=max_command_lead * 1000.0,
        max_tool_speed_mm_s=max_tool_speed * 1000.0,
        max_tool_displacement_in_non_follow_mm=non_follow_displacement * 1000.0,
        delivered_targets=len(delivery_ages),
        delivered_target_rate_hz=len(delivery_ages) / duration,
        acquisition_to_arrival_p95_ms=float(np.percentile(delivery_ages, 95))
        if delivery_ages
        else None,
        final_state=rows[-1]["state"],
        **metrics.summary(duration),
        assumptions=f"Known rigid pose, {noise_std_m*1000:g} mm noise, 5 mm Z offset, 25 ms point plant, immediate modeled hold",
        local_motion_assumption="2 mm unobserved local Z displacement over t=6..14 s"
        if condition == "local_motion"
        else None,
    )
    return rows, summary
