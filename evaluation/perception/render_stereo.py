"""Render a stereo replay's saved poses and anatomical trajectories without running inference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.perception.figures import plt
from liver_tracking.geometry.calibration import Rectifier, StereoCalibration, calibration_id
from liver_tracking.geometry.camera import Camera
from liver_tracking.recordings.stereo import StereoVideo, load_timestamps
from liver_tracking.reference.surface import ReferenceSurface
from liver_tracking.visualization.overlay import OutlineModel

TARGET_COLORS = ("#008b9a", "#a22183", "#bf6a16", "#3f579e")
TARGET_MARKERS = ("o", "s", "^", "D")


def load_replay(run_dir, recording, calibration):
    """Check coordinate frame, calibration, and capture stamps before drawing image overlays."""
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary["coordinate_frame"] != "stereo_rect_left_optical" or summary["units"] != "m":
        raise ValueError("expected metre-valued stereo replay output in the rectified left optical frame")
    if summary["calibration_id"] != calibration_id(calibration):
        raise ValueError("the calibration does not match the one used by the saved replay")
    rows = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    poses = [row for row in rows if row["kind"] == "pose"]
    stamps = load_timestamps(recording)
    frames = [row["frame"] for row in poses]
    if not frames or frames != sorted(set(frames)) or not 0 <= frames[0] <= frames[-1] < len(stamps):
        raise ValueError("expected ordered pose attempts within the supplied recording")
    if not np.allclose(stamps[frames], [row["stamp_s"] for row in poses], atol=1e-6, rtol=0):
        raise ValueError("recording capture stamps do not match the saved replay")
    return poses, summary.get("working_scale")


def write_trajectories(poses, names, out):
    fields = ("frame", "stamp_s", "reference_id", "target", "pose_valid", "target_available",
              "x_m", "y_m", "z_m", "dx_m", "dy_m", "dz_m")
    with (out / "targets.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in poses:
            for name in names:
                target = row["targets_m"].get(name) if row["valid"] else None
                coordinates = [*target["now"], *target["displacement"]] if target else [""] * 6
                writer.writerow((row["frame"], row["stamp_s"], row["reference_id"], name,
                                 row["valid"], target is not None, *coordinates))

    stamps = [row["stamp_s"] for row in poses]
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    for index, name in enumerate(names):
        color = TARGET_COLORS[index % len(TARGET_COLORS)]
        for segment, ref_id in enumerate(dict.fromkeys(row["reference_id"] for row in poses)):
            values = np.full(len(poses), np.nan)
            for i, row in enumerate(poses):
                if row["valid"] and row["reference_id"] == ref_id and name in row["targets_m"]:
                    values[i] = 1000 * np.linalg.norm(row["targets_m"][name]["displacement"])
            ax.plot(stamps, values, ".-", color=color, label=name if segment == 0 else None)
    invalid = [row["stamp_s"] for row in poses if not row["valid"]]
    if invalid:
        ax.plot(invalid, np.full(len(invalid), .04), "|", color="#ae2e2e",
                transform=ax.get_xaxis_transform(), label="Pose unavailable")
    ax.set(title="Estimated target displacement from the reference", xlabel="Capture time (s)",
           ylabel="Displacement magnitude (mm)")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(out / "trajectories.png", dpi=165)
    plt.close(fig)


def select_examples(poses):
    """Space the examples across the run and include a rejected attempt when one exists."""
    indices = np.linspace(0, len(poses) - 1, min(6, len(poses)), dtype=int).tolist()
    rejected = next((i for i, row in enumerate(poses) if not row["valid"]), None)
    if rejected is not None and not any(not poses[i]["valid"] for i in indices):
        nearest = min(range(len(indices)), key=lambda i: abs(indices[i] - rejected))
        indices[nearest] = rejected
    return {poses[i]["frame"]: poses[i] for i in sorted(indices)}


def make_contact_sheet(poses, names, recording, calibration, run_dir, out, working_scale):
    rectifier = Rectifier(calibration)
    video = StereoVideo(recording, swap_lr=bool(calibration.meta.get("swap_lr")))
    examples = select_examples(poses)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5), layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    references = {}
    decoded = 0
    for ax, (frame, left, _) in zip(axes.flat, video.frames(list(examples))):
        decoded += 1
        row = examples[frame]
        ref_id = row["reference_id"]
        if ref_id not in references:
            with np.load(run_dir / f"reference-{int(ref_id)}.npz", allow_pickle=False) as raw:
                h, w = raw["mask"].shape
                # Older exports omitted the scale. Their default working grid was either full size or half size.
                default_scale = 0.5 if max(calibration.image_size) > 1000 else 1.0
                scale = default_scale if working_scale is None else float(working_scale)
                if (w, h) != tuple(round(v * scale) for v in calibration.image_size):
                    raise ValueError("the reference grid does not match the archived working scale")
                camera = Camera(calibration.P1, scale, (w, h))
                references[ref_id] = OutlineModel(ReferenceSurface(raw["xyz_m"], camera), raw["mask"])
        outline = references[ref_id]
        image = cv2.remap(left, *rectifier.map_l, cv2.INTER_LINEAR)
        image = cv2.resize(image, outline.camera.size, interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if row["valid"]:
            contour = outline.contour(np.asarray(row["T_current_from_reference"]))
            if contour is not None:
                xy = contour.reshape(-1, 2)
                ax.plot(*np.vstack((xy, xy[:1])).T, color="#8ef3a5", linewidth=1.1)
            for index, name in enumerate(names):
                target = row["targets_m"].get(name)
                if target:
                    uv = outline.camera.project(np.asarray(target["now"])[None])
                    if outline.camera.inside(uv)[0]:
                        ax.scatter(*uv[0], s=37, color=TARGET_COLORS[index % len(TARGET_COLORS)],
                                   marker=TARGET_MARKERS[index % len(TARGET_MARKERS)], edgecolor="white")
        status = "accepted" if row["valid"] else "unavailable"
        ax.set_title(f"{row['stamp_s']:.2f} s · {status}", fontsize=11, loc="left")
    if decoded != len(examples):
        raise ValueError("the recording ended before the last requested overlay")
    fig.suptitle("Recorded stereo replay · estimated outline and anatomical targets", fontweight="bold")
    fig.savefig(out / "tracking.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="output directory from liver-track stereo")
    parser.add_argument("--recording", type=Path, required=True, help="original paired images and timing table")
    parser.add_argument("--calibration", type=Path, required=True, help="same calibration as the replay")
    parser.add_argument("--out-dir", type=Path, required=True, help="new or empty visualization directory")
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("choose a new or empty output directory")
    try:
        calibration = StereoCalibration.load(args.calibration)
        poses, working_scale = load_replay(args.run, args.recording, calibration)
        names = sorted({name for row in poses if row["valid"] for name in row["targets_m"]})
        if not names:
            raise ValueError("the replay contains no accepted anatomical targets")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_trajectories(poses, names, args.out_dir)
        make_contact_sheet(poses, names, args.recording, calibration, args.run, args.out_dir, working_scale)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
