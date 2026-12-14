"""Run repeatable offline controller trials and write the evaluation report."""

import argparse
import csv
import json
import os
import hashlib
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.controller.experiment import simulate
from liver_tracking.control import core

ROOT = Path(__file__).resolve().parent
CASES = [
    ("slow_clean", "Slow motion", "motions_slow.csv", "clean", 0.27, "stabilized"),
    (
        "slow_dropout",
        "Slow + dropout",
        "motions_slow.csv",
        "dropout",
        0.27,
        "stabilized",
    ),
    (
        "original_dropout",
        "Original + dropout",
        "motions.csv",
        "dropout",
        0.27,
        "stabilized",
    ),
    ("slow_late", "900 ms delay", "motions_slow.csv", "clean", 0.90, "stabilized"),
    (
        "slow_quality",
        "Low confidence",
        "motions_slow.csv",
        "low_confidence",
        0.27,
        "stabilized",
    ),
    (
        "slow_workspace",
        "Outside workspace",
        "motions_slow.csv",
        "workspace",
        0.27,
        "stabilized",
    ),
    (
        "slow_identity",
        "Changed point ID",
        "motions_slow.csv",
        "identity",
        0.27,
        "stabilized",
    ),
    (
        "slow_local_motion",
        "Unobserved local motion",
        "motions_slow.csv",
        "local_motion",
        0.27,
        "stabilized",
    ),
    (
        "original_continuous",
        "Original, continuous",
        "motions.csv",
        "dropout",
        0.27,
        "continuous",
    ),
]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_trial(rows, summary):
    if (
        summary["max_command_step_mm"] > 0.03000001
        or summary["max_command_speed_mm_s"] > 3.000001
        or summary["max_command_lead_mm"] > 0.20000001
        or summary["max_tool_speed_mm_s"] > 3.000001
    ):
        raise RuntimeError("The configured command limit was exceeded")
    if summary["max_tool_displacement_in_non_follow_mm"] > 1e-9:
        raise RuntimeError("The modeled tool moved without a FOLLOW decision")
    if summary["condition"] == "identity" and summary["final_state"] != "FAULT":
        raise RuntimeError("The identity fault did not remain latched")
    if summary["condition"] == "workspace" and summary["final_state"] != "HOLD":
        raise RuntimeError("The out-of-workspace target was accepted")
    if summary["artificial_delay_s"] > 0.75 and summary["follow_sample_fraction"] != 0:
        raise RuntimeError("A stale target produced motion")
    if not all(np.isfinite(row["error_mm"]) for row in rows):
        raise RuntimeError("Nonfinite experiment error")


def aggregate(trials):
    grouped = []
    for case, label, *_ in CASES:
        selected = [trial for trial in trials if trial["case"] == case]
        if not selected:
            continue
        errors = [trial["controlled_rmse_mm"] for trial in selected]
        recoveries = [
            value for trial in selected for value in trial["completed_hold_to_follow_s"]
        ]
        first = selected[0]
        grouped.append(
            dict(
                case=case,
                label=label,
                trials=len(selected),
                rms_mean_mm=float(np.mean(errors)),
                rms_seed_sd_mm=float(np.std(errors, ddof=1))
                if len(errors) > 1
                else 0.0,
                stationary_rms_mm=first["stationary_rmse_mm"],
                updates_hz_mean=float(
                    np.mean([t["valid_target_updates_per_s"] for t in selected])
                ),
                arrival_p95_ms=first["acquisition_to_arrival_p95_ms"],
                first_accept_p95_ms=first["acquisition_to_first_accept_p95_ms"],
                completed_hold_mean_s=float(np.mean(recoveries))
                if recoveries
                else None,
                hold_still_active_at_end=any(
                    t["hold_still_active_at_end"] for t in selected
                ),
                follow_sample_fraction_mean=float(
                    np.mean([t["follow_sample_fraction"] for t in selected])
                ),
                final_states="/".join(sorted({t["final_state"] for t in selected})),
            )
        )
    return grouped


def make_plots(out, table, traces):
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    positions = np.arange(len(table))
    ax.barh(
        positions - 0.18,
        [r["stationary_rms_mm"] for r in table],
        0.34,
        color="#b15c50",
        label="Stationary tool",
    )
    ax.barh(
        positions + 0.18,
        [r["rms_mean_mm"] for r in table],
        0.34,
        xerr=[r["rms_seed_sd_mm"] for r in table],
        capsize=3,
        color="#247b76",
        label="Controller, mean ± seed SD",
    )
    ax.set_yticks(positions, [r["label"] for r in table])
    ax.invert_yaxis()
    ax.set_xlabel("RMS distance to desired offset position (mm)")
    ax.set_title("Offline controller experiments on the group liver mesh")
    ax.grid(axis="x", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.savefig(out / "error_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for ax, case, title in zip(
        axes,
        ["slow_dropout", "original_dropout"],
        ["Slow motion", "Original group motion"],
    ):
        rows = traces[case]
        time = [r["time_s"] for r in rows]
        ax.plot(
            time,
            [r["baseline_error_mm"] for r in rows],
            color="#b15c50",
            label="Stationary tool",
        )
        ax.plot(
            time,
            [r["error_mm"] for r in rows],
            color="#247b76",
            label="Modeled following tool",
        )
        ax.axvspan(8, 9, color="gray", alpha=0.15, label="New observations withheld")
        ax.fill_between(
            time,
            0,
            1,
            where=[r["state"] != "FOLLOW" for r in rows],
            transform=ax.get_xaxis_transform(),
            color="#d4a644",
            alpha=0.15,
            label="Controller waiting or holding",
        )
        ax.set(title=title, xlabel="Simulated time (s)", ylabel="Position error (mm)")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2, fontsize=8)
    fig.savefig(out / "following_and_dropout.png", dpi=180)
    plt.close(fig)


def fmt(value, places=2):
    return "—" if value is None else f"{value:.{places}f}"


def write_report(out, table, seeds):
    markdown = [
        "# Offline motion-compensation evaluation",
        "",
        "These experiments use the group’s rigid liver mesh and translation files. Observations are generated numerically. Actual stereo perception, AMBF transport, and robot dynamics remain to be tested together.",
        "",
        f"There are {len(table)} conditions and {len(seeds)} fixed noise seeds ({', '.join(map(str, seeds))}). Each trial uses a 100 Hz numerical step, a proportional gain of 6/s, a 3 mm/s command limit, a 0.03 mm step limit, a 5 mm offset along world Z, and a 25 ms first-order point plant. Observations arrive at 3.7 Hz with 0.05 mm Gaussian noise. The update rate comes from pilot perception measurements. The 270 ms delay is a modeling assumption based on the pilot processing time.",
        "",
        "| Trial | Tool RMS mean ± seed SD (mm) | Fixed RMS (mm) | Valid updates/s | Arrival p95 (ms) | Final state |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in table:
        markdown.append(
            f"| {r['label']} | {fmt(r['rms_mean_mm'])} ± {fmt(r['rms_seed_sd_mm'], 3)} | {fmt(r['stationary_rms_mm'])} | {fmt(r['updates_hz_mean'])} | {fmt(r['arrival_p95_ms'], 0)} | {r['final_states']} |"
        )
    markdown += [
        "",
        "![RMS error comparison](error_comparison.png)",
        "",
        "![Following and dropout](following_and_dropout.png)",
        "",
        "The noise seeds quantify numerical sensitivity to the specified noise model. They do not represent independent phantom or patient experiments. Error includes initialization, commanded holds, recovery, and any unrecovered interval. Valid-update rate counts distinct acquisitions accepted by the supervisor over the entire run. The arrival-delay statistic includes rejected packets, so the 900 ms case remains visible even when no target is accepted.",
        "Time traces use the first listed noise seed. The numerical workspace extends from -0.3 to +0.3 m on each world-aligned axis to contain the complete mesh trajectory. Live AMBF uses a separate workspace derived from the measured start and anchor, with the configured 0.04 m margin.",
        "",
        "Dropout withholds acquisitions during t=8–9 s. Low-confidence packets in the same interval carry a score of 0.2, below the configured threshold of 0.8. The workspace trial supplies a position 2 m along X after t=8 s. The identity trial changes the anatomical point ID after t=8 s. Its fault requires restarting the run. Commands in non-FOLLOW states are absent, and the idealized point plant stops immediately in those states.",
        "",
        "The local-motion trial adds an unobserved 2 mm local Z displacement over t=6–14 s while the observer continues to report the rigid anchor. It measures sensitivity to a biased rigid estimate. It supplies a numerical failure case for the rigid assumption. Tissue deformation physics and recovery from deformation require a separate experiment.",
        "",
        "The continuous trial changes only the update policy. Its actual error and hold behavior are in the table. This comparison does not establish that continuous control is appropriate for the live image stream.",
        "",
        "For the live study, align the selected physical point, camera and robot frames, source clock, and units. Run preview, known-pose following, and vision following on the same trajectories. Use actual measured robot poses for tool error and an independent known anchor or optical tracker for target accuracy. The included summarize_live.py reads the current AMBF log format and plots the available quantities. Trial manifests explicitly identify numerical, ground-truth-driven, preview, or vision evidence.",
        "",
        "The source-dependent hold policy, provisional 750 ms age limit, 2 mm consistency threshold, and command limits need validation in the group simulator. The current evidence supports an offline controller study. Physical testing, moving-camera calibration, force control, and deforming-tissue tracking remain outside the demonstrated results.",
    ]
    (out / "RESULTS.md").write_text("\n".join(markdown) + "\n")
    lines = [
        r"% Insert into the group final report. Figures are relative to this results folder.",
        r"\subsection{Tool Control and Decision Logic}",
        r"The tool controller accepts the updated three-dimensional target, acquisition time, point identity, and tracking quality. It transforms the target into the robot base frame and maintains a declared offset. A proportional update is limited to 3 mm/s and 0.03 mm per numerical step. Stale or low-quality estimates trigger a hold. Three distinct observations within a 2 mm neighborhood are required to resume. A changed point identity produces a latched fault.",
        r"\subsection{Offline Evaluation}",
        f"We evaluated {len(table)} conditions using {len(seeds)} fixed noise seeds on the supplied rigid liver mesh. Observations were generated at 3.7 Hz with 0.05 mm noise and an imposed 270 ms delay, except for the 900 ms delay trial. The tool was modeled as a Cartesian point with a 25 ms first-order response. These trials quantify numerical controller behavior.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Offline RMS position error over each complete trial. Values are mean $\pm$ standard deviation across noise seeds.}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{p{0.43\linewidth}rr}",
        r"\hline",
        r"Condition & Tool (mm) & Fixed (mm) \\",
        r"\hline",
    ]
    for r in table:
        lines.append(
            f"{r['label']} & ${r['rms_mean_mm']:.2f} \\pm {r['rms_seed_sd_mm']:.3f}$ & {r['stationary_rms_mm']:.2f} "
            + r"\\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        r"\begin{figure}[t]",
        r"\centering",
        r"\includegraphics[width=\linewidth]{following_and_dropout.png}",
        r"\caption{Offline position error under slow and original group motion for the first listed noise seed. Gray indicates withheld observations. Shaded yellow intervals indicate waiting or holding.}",
        r"\end{figure}",
        r"RMS error was computed against the known target plus offset at every numerical step, including startup, hold, and recovery. Replaying a packet cannot satisfy reacquisition. Commands remained within the configured step and speed limits and the modeled tool remained stationary outside FOLLOW.",
        r"The original motion sequence includes 5 mm/s translation, exceeding the configured tool command limit. The 900 ms delay trial exceeds the 750 ms target-age limit and therefore supplies no accepted targets. The local-motion trial adds a 2 mm displacement unseen by the rigid observer, testing sensitivity to local motion beyond that estimate.",
        r"\subsection{Remaining System Validation}",
        r"The next experiment connects the accepted targets from the stereo pipeline to the simulated PSM1. Calibration, source clock alignment, tool feedback, dropout recovery, and complete image-to-tool performance must be measured in AMBF. The numerical trials do not establish physical robot performance.",
    ]
    (out / "blaine_final_report.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="directory with config, motion profiles, and scene geometry")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("Use distinct nonnegative noise seeds")
    inputs = args.inputs
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    experiment_files = (Path(__file__), ROOT / "experiment.py")
    core_files = sorted(Path(core.__file__).parent.glob("*.py"))
    input_files = ("config/controller.json", "motions.csv", "motions_slow.csv",
                   "Liver/liver.yaml", "Liver/high_res/Liver_scaled_from_mesh_0000.obj")
    marker = out / "experiment_manifest.json"
    with marker.open("x") as stream:
        json.dump(
            dict(
                evidence="offline_numerical_controller",
                seeds=args.seeds,
                cases=CASES,
                live_ambf_executed=False,
                vision_stream_connected=False,
                python=platform.python_version(),
                numpy=np.__version__,
                controller_config=json.loads(
                    (inputs / "config/controller.json").read_text()
                ),
                source_sha256={
                    f"{label}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
                    for label, files in (("evaluation/controller", experiment_files),
                                         ("liver_tracking/control", core_files))
                    for path in files
                },
                input_sha256={
                    name: hashlib.sha256((inputs / name).read_bytes()).hexdigest()
                    for name in input_files
                },
            ),
            stream,
            indent=2,
        )
    trials, traces = [], {}
    for case, label, profile, condition, delay, mode in CASES:
        for seed in args.seeds:
            print(f"{label}, seed {seed}", flush=True)
            rows, summary = simulate(inputs, inputs / profile, mode, seed, delay, condition)
            check_trial(rows, summary)
            summary["case"] = case
            destination = out / case / f"seed_{seed}"
            destination.mkdir(parents=True)
            write_csv(destination / "control_results.csv", rows)
            (destination / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )
            trials.append(summary)
            if seed == args.seeds[0]:
                traces[case] = rows
    table = aggregate(trials)
    write_csv(out / "experiment_summary.csv", table)
    (out / "all_trials.json").write_text(
        json.dumps(trials, indent=2, allow_nan=False) + "\n"
    )
    make_plots(out, table, traces)
    write_report(out, table, args.seeds)
    print(
        f"Completed {len(trials)} trials. Open {out.resolve() / 'RESULTS.md'}",
        flush=True,
    )
    if os.name == "nt" and not args.no_open:
        try:
            os.startfile(str(out.resolve()))
        except OSError:
            pass


if __name__ == "__main__":
    main()
