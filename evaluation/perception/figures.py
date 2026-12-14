"""Render quantitative figures from evaluation/results.json or an AMBF score."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK = "#182337"
BLUE = "#1b68a6"
ORANGE = "#a85417"
NEUTRAL = "#54657a"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bcc4ce", "grid.color": "#dce2ea",
    "figure.facecolor": "white", "svg.fonttype": "none", "svg.hashsalt": "liver-tracking-results",
}
PROFILE_NAMES = {"ambf_conventional": "Conventional", "ambf_simplified": "Learned",
                 "conventional": "Conventional", "learned": "Learned"}


def _pair_bars(ax, cases, pairs, metric, *, scale=1, suffix="", digits=2, ymax=None):
    x = np.arange(len(cases))
    for shift, (method, label, color) in zip((-.18, .18), pairs, strict=True):
        values = [scale * row[method][metric] for row in cases]
        bars = ax.bar(x + shift, values, .32, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.{digits}f}{suffix}" for v in values], fontsize=10, padding=3)
    ax.set_xticks(x, [row["label"] for row in cases])
    ax.set_ylim(0, ymax or 1.2 * max(bar.get_height() for bar in ax.patches))
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def ambf_figure(summary):
    """Show per-method accepted-pose error and shared-window availability together."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), layout="constrained")
    cases = [{**row, "label": f"{row['label']}\n{row['shared_frames']} frames"}
             for row in summary["ambf"]["cases"]]
    methods = [("conventional", "Conventional", NEUTRAL), ("learned", "Learned", BLUE)]
    _pair_bars(axes[0], cases, methods, "p95_mm", ymax=6.3)
    axes[0].set(title="Error on accepted poses", ylabel="Worst-anchor P95 error (mm)")
    axes[0].legend(loc="upper right", frameon=False, fontsize=9)
    _pair_bars(axes[1], cases, methods, "availability", scale=100, suffix="%", digits=1, ymax=115)
    axes[1].set(title="Availability on the shared window", ylabel="Accepted frames (%)", yticks=[0, 25, 50, 75, 100])
    fig.suptitle("AMBF pose-induced error at two truth anchors", fontweight="bold")
    return fig


def rotation_figure(score, start_s, end_s=None):
    """Plot signed camera-y displacement with a shared truth origin per target."""
    series = score["per_frame"]
    time = np.asarray(series["t"])
    start = int(np.searchsorted(time, start_s))
    end = len(time) if end_s is None else int(np.searchsorted(time, end_s, side="right"))
    if start >= end:
        raise ValueError("rotation window contains no frames")
    window = slice(start, end)
    elapsed = time[window] - time[start]
    truth = series["true_targets_mm"]
    fig, axes = plt.subplots(1, len(truth), figsize=(8.6, 3.75), sharey=True, squeeze=False)
    for number, (ax, (name, coordinates)) in enumerate(zip(axes[0], truth.items()), start=1):
        origin = coordinates[start][1]
        ax.plot(elapsed, np.asarray(coordinates)[window, 1] - origin, color=INK, linewidth=2.5, label="AMBF truth")
        for tag, estimates in series["est"].items():
            values = estimates["targets_mm"][name][window]
            validity = estimates["valid"][window]
            position = [xyz[1] - origin if flag and xyz is not None else np.nan
                        for xyz, flag in zip(values, validity, strict=True)]
            label = PROFILE_NAMES.get(tag, tag)
            color, style = (BLUE, "--") if label == "Learned" else (NEUTRAL, ":")
            ax.plot(elapsed, position, style, color=color, label=label, linewidth=2)
        ax.set(title=f"Target {number}", xlabel="Time from window start (s)")
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("Camera vertical displacement (mm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=len(labels), frameon=False)
    fig.suptitle("Two truth-anchored target trajectories during AMBF rotation", y=0.98, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    return fig


def timing_figure(summary):
    replay = summary["ros_replay"]
    live = summary["lab_rgbd"]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.5), layout="constrained")
    ax = axes[0]
    lo, hi = replay["valid_poses_hz_range"]
    ax.hlines(1, lo, hi, color=BLUE, linewidth=5)
    ax.scatter([lo, hi], [1, 1], color=BLUE, zorder=3)
    ax.text((lo + hi) / 2, 1.15, f"{lo:.1f}–{hi:.1f}", ha="center")
    ax.scatter(live["pose_hz"], 0, marker="D", color=ORANGE)
    ax.text(live["pose_hz"], .15, f"{live['pose_hz']:.1f}", ha="center")
    ax.set(title="Accepted-pose rate", xlabel="Poses/s", yticks=[0, 1],
           yticklabels=["Live RGB-D¹", "Stereo ROS replay"], ylim=(-.4, 1.55))
    ax.grid(axis="x")

    ax = axes[1]
    for y, metric, color in ((2, "median", BLUE), (1, "p95", NEUTRAL)):
        lo, hi = replay[f"{metric}_stamp_to_publication_ms_range"]
        ax.hlines(y, lo, hi, color=color, linewidth=5)
        ax.scatter([lo, hi], [y, y], color=color, zorder=3)
        ax.text((lo + hi) / 2, y + .17, f"{lo:.0f}–{hi:.0f}", ha="center")
    latency = live["median_image_to_pose_receipt_ms"]
    ax.scatter(latency, 0, marker="D", color=ORANGE)
    ax.text(latency, .17, f"{latency:.0f}", ha="center")
    ax.set(title="Image-to-pose latency", xlabel="Latency (ms)", yticks=[0, 1, 2],
           yticklabels=["Live receipt median¹", "Replay publication P95", "Replay publication median"],
           ylim=(-.4, 2.55))
    ax.grid(axis="x")
    fig.suptitle("Perception timing across separate experiments", fontweight="bold")
    fig.supxlabel("¹ Team-reported live session. Stereo ranges span 12 CUDA workstation replays.", fontsize=9)
    return fig


def controller_figure(summary):
    ctrl = summary["controller"]
    replay = ctrl["recorded_target_replay"]
    cases = [{**row, "label": row["label"].replace(" + ", " +\n")} for row in ctrl["cases"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.05), width_ratios=[1.45, 1], layout="constrained")
    _pair_bars(axes[0], cases, [("stationary", "Stationary", NEUTRAL), ("compensated", "Supervised", BLUE)],
               "rms_mm", ymax=16)
    axes[0].set(title="Numerical plant", ylabel="Following error RMS (mm)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1]
    policies = ("original", "settle")
    occupancies = [100 * replay[key]["follow_fraction_mean"] for key in policies]
    bars = ax.bar([0, 1], occupancies, .55, color=[NEUTRAL, BLUE])
    labels = [f"{value:.1f}%\n{replay[key]['latched_fault_streams']}/{replay['streams']} faulted"
              for key, value in zip(policies, occupancies, strict=True)]
    ax.bar_label(bars, labels=labels, padding=5, fontsize=9)
    ax.set(title="Archived ideal-servo replay", ylabel="Mean FOLLOW occupancy (%)",
           ylim=(0, 113), yticks=[0, 25, 50, 75, 100], xticks=[0, 1], xticklabels=["Original", "Settle"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.suptitle("Motion compensation under simulated execution", fontweight="bold")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--summary", type=Path, help="compact results JSON, normally evaluation/results.json")
    inputs.add_argument("--rotation-score", type=Path, help="full AMBF score with per-frame truth and poses")
    plots = {"ambf": ambf_figure, "timing": timing_figure, "controller": controller_figure}
    parser.add_argument("--figure", choices=plots, help="chart to render with --summary (default: ambf)")
    parser.add_argument("--start-s", type=float, default=0, help="first included time for --rotation-score")
    parser.add_argument("--end-s", type=float, help="last included time for --rotation-score")
    parser.add_argument("--out", required=True, type=Path, help="new .png, .svg or .pdf output file")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("choose a new output path")
    if args.out.suffix.lower() not in {".png", ".svg", ".pdf"}:
        parser.error("--out must have a .png, .svg or .pdf extension")
    if args.rotation_score and args.figure:
        parser.error("--figure requires --summary")
    try:
        data = json.loads((args.summary or args.rotation_score).read_text(encoding="utf-8"))
        with plt.rc_context(STYLE):
            fig = plots[args.figure or "ambf"](data) if args.summary else rotation_figure(data, args.start_s, args.end_s)
            try:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(args.out, dpi=210, metadata={"Date": None} if args.out.suffix.lower() == ".svg" else None)
            finally:
                plt.close(fig)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
