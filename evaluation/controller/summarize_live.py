"""Analyze one ambf_follow.py run using measured positions and recorded source times."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def summarize(folder):
    metadata = json.loads((folder / "run_metadata.json").read_text())
    if type(metadata.get("commands_enabled")) is not bool or metadata.get(
        "source"
    ) not in ("liver", "vision"):
        raise ValueError("Need an unmodified ambf_follow.py metadata record")
    with (folder / "control_log.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The run has no logged control cycles")
    for row in rows:
        if row["source"] != metadata["source"] or row["commands_enabled"] != str(
            metadata["commands_enabled"]
        ):
            raise ValueError("Run metadata and log command/source flags differ")
    elapsed = np.array([float(row["elapsed_s"]) for row in rows])
    if not np.isfinite(elapsed).all() or np.any(np.diff(elapsed) < 0):
        raise ValueError("Invalid elapsed time ordering")
    pairs = [
        (
            number(row["known_anchor_error_mm"]),
            number(row["fixed_baseline_known_anchor_error_mm"]),
        )
        for row in rows
    ]
    paired = np.array([pair for pair in pairs if None not in pair])
    observed_ages = []
    sequences = set()
    for row in rows:
        if not row["seq"] or row["seq"] in sequences:
            continue
        sequences.add(row["seq"])
        now, stamp = number(row["ros_time_s"]), number(row["source_stamp_s"])
        if now is not None and stamp is not None:
            observed_ages.append((now - stamp) * 1000.0)
    existing = (
        json.loads((folder / "summary.json").read_text())
        if (folder / "summary.json").exists()
        else {}
    )
    report = dict(
        evidence="vision_simulator"
        if metadata["source"] == "vision"
        else "known_pose_simulator",
        commands_enabled=metadata["commands_enabled"],
        source=metadata["source"],
        interpretation="Measured tool performance"
        if metadata["commands_enabled"]
        else "Command preview with measured scene/tool observations",
        paired_samples=len(paired),
        known_anchor_rmse_mm=float(np.sqrt(np.mean(paired[:, 0] ** 2)))
        if len(paired)
        else None,
        stationary_rmse_same_samples_mm=float(np.sqrt(np.mean(paired[:, 1] ** 2)))
        if len(paired)
        else None,
        first_observed_source_age_p95_ms=float(np.percentile(observed_ages, 95))
        if observed_ages
        else None,
        valid_target_updates_per_s=existing.get("valid_target_updates_per_s"),
        acquisition_to_first_accept_p95_ms=existing.get(
            "acquisition_to_first_accept_p95_ms"
        ),
        completed_hold_to_follow_s=existing.get("completed_hold_to_follow_s"),
        hold_still_active_at_end=existing.get("hold_still_active_at_end"),
        timing_assumption="ROS acquisition and controller clocks aligned; first-observed ages include rejected targets",
        accuracy_reference=("None: vision preview discrepancy is relative to the published target, not independent truth"
                            if metadata["source"] == "vision" else "Simulator mesh anchor"),
        physical_robot_evidence=False,
    )
    return rows, elapsed, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    args = parser.parse_args()
    rows, elapsed, report = summarize(args.run_folder)
    out = args.run_folder / "analysis"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    traces = ([ ("following_estimate_error_mm", "Published target offset discrepancy (no motion)", "#247b76") ]
              if report["source"] == "vision" else [
        ("known_anchor_error_mm", "Measured tool to known offset anchor", "#247b76"),
        ("fixed_baseline_known_anchor_error_mm", "Stationary baseline", "#b15c50"),
    ])
    for key, label, color in traces:
        values = [number(row[key]) for row in rows]
        axes[0].plot(
            elapsed,
            [value if value is not None else np.nan for value in values],
            label=label,
            color=color,
        )
    axes[0].set(ylabel="Error (mm)", title=report["interpretation"])
    axes[0].legend()
    states = {"FOLLOW": 0, "HOLD": 1, "REACQUIRE": 2, "FAULT": 3}
    axes[1].step(
        elapsed, [states[row["state"]] for row in rows], where="post", color="#7065a2"
    )
    axes[1].set(
        yticks=list(states.values()),
        yticklabels=list(states),
        xlabel="Elapsed time (s)",
        ylabel="Decision",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(out / "live_run.png", dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print("Analysis saved to", out.resolve())


if __name__ == "__main__":
    main()
