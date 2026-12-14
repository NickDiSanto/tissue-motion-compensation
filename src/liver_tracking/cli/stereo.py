"""Run the metric tracking runtime on recorded stereo pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from liver_tracking.configuration import load_yaml_mapping, mapping_section

from liver_tracking.geometry.calibration import StereoCalibration, calibration_id
from liver_tracking.recordings.events import event_record
from liver_tracking.tracking.learned import configured_tracker_factory
from liver_tracking.tracking.runtime import RigidRuntime, RuntimeConfig
from liver_tracking.tracking.conventional import Settings
from liver_tracking.recordings.stereo import StereoVideo, load_timestamps


def _replay(args: argparse.Namespace) -> int:
    tracking = load_yaml_mapping(args.tracking_config)
    profile = load_yaml_mapping(args.rigid_config)
    runtime_settings = mapping_section(profile, "runtime", source=args.rigid_config)
    features = mapping_section(profile, "features", source=args.rigid_config)
    if tracking.get("reference_source", "stereo") != "stereo":
        raise ValueError("stereo replay requires a stereo reference (use liver-rgbd for RGB-D recordings)")
    calibration = StereoCalibration.load(args.calibration)
    video = StereoVideo(args.recording, swap_lr=bool(calibration.meta.get("swap_lr")))
    stamps = load_timestamps(args.recording)
    available = min(len(video), len(stamps))
    stop = args.stop if args.stop is not None else available
    if not 0 <= args.start < stop <= available:
        raise ValueError(f"frame range [{args.start}, {stop}) must fit in the {available} available pairs")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"output directory {args.out_dir} is not empty")

    cv2.setNumThreads(4)
    runtime = RigidRuntime(
        tracking, calibration, RuntimeConfig(**runtime_settings),
        Settings(**features), tracker_factory=configured_tracker_factory(profile),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    references = []
    decoded = 0
    with (args.out_dir / "events.jsonl").open("x", encoding="utf-8") as stream:
        for frame, left, right in video.frames(range(args.start, stop)):
            decoded += 1
            stamp = float(stamps[frame])
            runtime.add_right(right, stamp)
            for event in runtime.process_left(left, stamp, frame):
                record = event_record(frame, event)
                if event.values.get("event") == "reference_ready":
                    filename = f"reference-{event.reference_id}.npz"
                    np.savez_compressed(
                        args.out_dir / filename, mask=runtime.ref_mask_working, xyz_m=runtime.surface.X,
                        image=runtime.reference_bgr,
                    )
                    references.append({
                        "frame": frame, "frames_used": list(runtime.reference_frames_used),
                        "reference_id": event.reference_id, "geometry": filename,
                    })
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    summary = {
        "calibration_id": calibration_id(calibration),
        "calibration_status": runtime.calibration_status,
        "frame_range": [args.start, stop],
        "decoded_pairs": decoded,
        "working_scale": runtime.scale,
        "coordinate_frame": "stereo_rect_left_optical",
        "units": "m",
        "references": references,
        "counters": runtime.counters,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if decoded != stop - args.start:
        raise ValueError(f"decoded {decoded} of {stop - args.start} requested stereo pairs")
    if not references:
        raise ValueError("the recording window did not produce a reference; see events.jsonl")
    if not runtime.counters["poses_valid"]:
        raise ValueError("no valid poses were produced; see events.jsonl")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stereo = commands.add_parser("stereo", help="capture a reference and track an existing stereo recording")
    stereo.add_argument("--recording", required=True, type=Path, help="directory with stereo videos and timestamps")
    stereo.add_argument("--calibration", required=True, type=Path, help="stereo calibration YAML")
    stereo.add_argument("--tracking-config", required=True, type=Path, help="stereo, masking, and target settings YAML")
    stereo.add_argument("--rigid-config", required=True, type=Path, help="rigid runtime and tracker profile YAML")
    stereo.add_argument("--start", default=0, type=int, help="first frame to feed, inclusive")
    stereo.add_argument("--stop", type=int, help="end of the frame window, exclusive")
    stereo.add_argument("--out-dir", required=True, type=Path, help="new or empty results directory")
    args = parser.parse_args(argv)
    try:
        return _replay(args)
    except (OSError, KeyError, TypeError, ValueError, ImportError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
