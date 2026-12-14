"""Self-contained analytic stereo demo with two target trajectories and tracking loss."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from liver_tracking.recordings.events import event_record
from liver_tracking.visualization.overlay import OutlineModel
from liver_tracking.recordings.synthetic import (
    fixture_runtime, known_pose, render_scene, stereo_views,
)


PANEL_SIZE = (480, 360)


def _tile(image: np.ndarray, title: str, detail: str) -> np.ndarray:
    """Keep analytical labels readable above the synthetic image."""
    panel = np.full((PANEL_SIZE[1] + 60, PANEL_SIZE[0], 3), 255, np.uint8)
    panel[60:] = cv2.resize(image, PANEL_SIZE, interpolation=cv2.INTER_AREA)
    cv2.putText(panel, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (53, 37, 24), 2, cv2.LINE_AA)
    cv2.putText(panel, detail, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (92, 77, 63), 1, cv2.LINE_AA)
    return panel


def _contact_sheet(tiles: list[np.ndarray]) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    sheet = np.full((2 * h + 114, 3 * w + 48, 3), 243, np.uint8)
    cv2.putText(sheet, "Metric stereo tracking on a generated plane", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (53, 37, 24), 2, cv2.LINE_AA)
    cv2.putText(sheet, "Conventional CPU profile  |  synthetic stereo  |  displacement relative to the original reference",
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.61, (92, 77, 63), 1, cv2.LINE_AA)
    for index, tile in enumerate(tiles):
        row, col = divmod(index, 3)
        y, x = 78 + row * (h + 12), 12 + col * (w + 12)
        sheet[y:y+h, x:x+w] = tile
    return sheet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("choose a new or empty output directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    image = render_scene()
    tracker = fixture_runtime()
    names = ("left", "right")
    colours = ((0, 190, 255), (255, 220, 50))
    tiles = []
    outline = None
    with (args.out_dir / "events.jsonl").open("x", encoding="utf-8") as stream:
        for frame in range(21):
            stamp = (frame + 1) * 0.1
            if frame in (12, 13, 14):
                left = np.full_like(image, 128)
            else:
                k = max(0, frame - 4)
                truth = known_pose((0, 0.4 * k, 0.3 * k), (0.6 * k, -0.3 * k, 0.5 * k))
                left, right = stereo_views(image, truth)
                if frame < 5:
                    tracker.add_right(right, stamp)
            for event in tracker.process_left(left, stamp, frame):
                stream.write(json.dumps(event_record(frame, event), allow_nan=False) + "\n")
                if event.values.get("event") == "reference_ready":
                    outline = OutlineModel(tracker.surface, tracker.ref_mask_working)
                    reference = tracker.reference_image().copy()
                    for name, colour in zip(names, colours):
                        u, v = np.rint(tracker.camera.project(tracker.targets[name][None])[0]).astype(int)
                        cv2.circle(reference, (u, v), 7, colour, -1, lineType=cv2.LINE_AA)
                    tiles.append(_tile(reference, "Metric reference",
                                       f"Built from {len(tracker.reference_frames_used)} still pairs"))
                if event.kind != "pose" or frame not in (5, 11, 13, 15, 20):
                    continue
                panel = left.copy()
                detail = "Blank input, no pose or targets emitted"
                if event.valid:
                    labels = []
                    silhouette = outline.silhouette(event.T)
                    edges, _ = cv2.findContours(silhouette.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(panel, edges, -1, (180, 250, 170), 2)
                    for name, colour in zip(names, colours):
                        target = event.targets[name]
                        u, v = np.rint(tracker.camera.project(np.array([target["now"]]))[0]).astype(int)
                        displacement = np.linalg.norm(target["displacement"]) * 1000
                        cv2.circle(panel, (u, v), 7, colour, -1, lineType=cv2.LINE_AA)
                        labels.append(f"{name}: {displacement:.1f} mm")
                    detail = "   /   ".join(labels)
                title = {5: "First pose", 11: "Before loss", 13: "Tracking lost",
                         15: "Recovered on the same reference", 20: "Later motion"}[frame]
                tiles.append(_tile(panel, f"{title}  |  frame {frame}", detail))
    if len(tiles) != 6:
        parser.exit(1, "the demo did not produce six representative observations; see events.jsonl\n")
    if not cv2.imwrite(str(args.out_dir / "tracking.png"), _contact_sheet(tiles)):
        parser.exit(1, f"could not write {args.out_dir / 'tracking.png'}\n")
    print(f"{tracker.counters['poses_valid']}/{tracker.counters['poses_attempted']} accepted poses")
    print(args.out_dir / "tracking.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
