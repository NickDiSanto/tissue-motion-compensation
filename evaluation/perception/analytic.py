"""Repeat the frozen synthetic plane and tracking-loss fixture."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from liver_tracking.recordings import synthetic as spec

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda a: a.tolist(), allow_nan=False) + "\n")


def synthetic_and_loss(out):
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    image = spec.render_scene(0)
    runtime = spec.fixture_runtime()
    results = []
    for i in range(21):
        if i < 5:
            stage, truth = "reference", np.eye(4)
        elif i in (12, 13, 14):
            stage, truth = "blank", None
        else:
            stage = "before_loss" if i < 12 else "after_loss"
            truth = spec.known_pose((0, 0.4 * (i - 4), 0.3 * (i - 4)),
                               (0.6 * (i - 4), -0.3 * (i - 4), 0.5 * (i - 4)))
        stamp = (i + 1) * 0.1
        events = (runtime.process_left(np.full_like(image, 128), stamp, i)
                  if truth is None else feed(runtime, image, truth, stamp, i))
        for event in events:
            targets = {}
            if event.kind == "pose" and event.valid:
                for name, item in event.targets.items():
                    true_point = truth[:3, :3] @ item["reference"] + truth[:3, 3]
                    targets[name] = {**item, "truth_m": true_point,
                                     "err_mm": 1000 * np.linalg.norm(item["now"] - true_point)}
            results.append({"frame": i, "stamp_s": stamp, "stage": stage, "kind": event.kind,
                            "reference_id": event.reference_id, "valid": bool(event.valid),
                            "reason": event.message, "T": event.T, "true_T": truth,
                            "targets": targets})
    poses = [e for e in results if e["kind"] == "pose"]
    assert all(not e["valid"] and e["T"] is None and not e["targets"] for e in poses if e["stage"] == "blank")
    assert any(e["valid"] and e["reference_id"] == 1 for e in poses if e["stage"] == "after_loss")
    err = [t["err_mm"] for e in poses for t in e["targets"].values()]
    xyz = runtime.surface.X
    finite = np.isfinite(xyz).all(axis=-1)
    data = {"events": results, "reference_frames": runtime.reference_frames_used,
            "depth_median_m": float(np.median(xyz[finite, 2])), "truth_depth_m": spec.Z,
            "xyz_valid_count": int(finite.sum()), "xyz_shape": xyz.shape,
            "valid_frames": [e["frame"] for e in poses if e["valid"]],
            "invalid_frames": [e["frame"] for e in poses if not e["valid"]],
            "p95_target_error_mm": float(np.percentile(err, 95)), "max_target_error_mm": max(err),
            "counters": runtime.counters}
    write_json(out, data)


def feed(runtime, image, transform, stamp, frame):
    left, right = spec.stereo_views(image, transform)
    if frame < 5:
        runtime.add_right(right, stamp)
    return runtime.process_left(left, stamp, frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new JSON report with geometry, error and recovery evidence")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    synthetic_and_loss(args.out)
