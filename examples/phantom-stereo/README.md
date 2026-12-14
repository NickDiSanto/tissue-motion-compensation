# Learned stereo replay on a physical liver phantom

Use the companion archive `liver-phantom-stereo-280.zip` for this checkout. Its top-level directory is `sample/`. The archive is distributed separately to keep the Git checkout small. The opening cut of the README demonstration uses the same checkerboard-calibrated stereo recording and extends beyond the companion window. The later cuts come from separate physical recordings. Use the paired sample videos for numerical work.

## Inputs and reference

Extract `liver-phantom-stereo-280.zip` at the repository root so the top-level directory `sample/` sits alongside `src/`. From the root, run `(cd sample && sha256sum -c SHA256SUMS)` to verify the inputs and archived outputs.

- `sample/stereo/{stereo_left.mp4,stereo_right.mp4}` are the original first 280 frames from each 1920 × 1080 video stream, copied without re-encoding. Both decoded frame sequences were compared against the original. The recorded names are retained. The calibration's `swap_lr: true` corrects the acquisition labels.
- `sample/stereo/kinematics.csv` preserves frame indices and exact timestamp differences from the capture. Its origin is shifted to zero and unused robot fields are omitted. Use those timestamps for numerical work. MP4 frame-rate metadata is only a container property.
- [Calibration](calibration.yaml) is the original checkerboard fit, with metre extrinsics. Rectification was checked. Independent metric accuracy for physical target positions was unavailable. [Tracking settings](tracking.yaml) keep the original colour mask, disparity search, and the two configured target pixels in the full-resolution rectified left image.
- Start at frame 20 after the settling margin. The archived reference uses frames 20–44 inclusive. The early-motion window ends before frame 280. It supports the complete learned path from still-pair reconstruction into motion, while the full evaluation uses additional recordings and conditions.

## Run the archived learned workflow

From the repository root, set up the [pinned CUDA interpreter and checkpoints](../../docs/installation.md#learned-environment), then run the installed CLI. Install `.[evaluation]` separately if you want the plots below.

```sh
liver-track stereo --recording sample/stereo \
  --calibration examples/phantom-stereo/calibration.yaml \
  --tracking-config examples/phantom-stereo/tracking.yaml \
  --rigid-config configs/tracking/learned.yaml \
  --start 20 --stop 280 --out-dir outputs/phantom-learned
```

`reference-1.npz` holds the reference image, valid surface mask and organized XYZ grid. `events.jsonl` holds the acquisition stamps, rigid transforms, accepted targets and unavailable estimates. `summary.json` records the calibration, reference frame indices, and counts. The archived learned run accepted 118 of 118 attempts on this window. The supplied output in `sample/expected/learned` comes from the historical CUDA replay and is provided for comparison. Fresh CUDA replay on the current branch remains pending. To inspect `sample/expected/learned` on CPU, follow the renderer command below. The archived replay already includes its 25-pair reference and accepted pose outputs. The demo clip and calibration do not establish independent physical position accuracy.

## Render geometry and target motion

![Archived learned displacement magnitudes for the two targets in the actual stereo sample](../../assets/research/sample-trajectories.png)

The recorded translation begins after the still interval. These are estimates from the checkerboard calibration.

Use the saved historical outputs in `sample/expected/learned` with any CPU installation of `.[evaluation]`. For a fresh run, change the `--run` value to `outputs/phantom-learned`.

```sh
python -m evaluation.perception.render_stereo \
  --run sample/expected/learned --recording sample/stereo \
  --calibration examples/phantom-stereo/calibration.yaml \
  --out-dir outputs/phantom-visuals
```

The command opens the original rectified frames at sampled pose attempts, projects saved targets and the reference outline, and writes `tracking.png`, `trajectories.png` and `targets.csv`. Trajectories use capture timestamps and have gaps for unavailable estimates. The coordinate origin and axes are those of the rectified left optical frame. RGB-D acquisition and the ROS 2 integration use the same target semantics. [Recorded RGB-D workflow](../../docs/evaluation.md#stereo-and-rgb-d-replay) · [Robot-frame registration and proposal interfaces](../../docs/platforms.md)
