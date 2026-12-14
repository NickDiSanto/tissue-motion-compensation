# Evaluation and reproducibility

Start with the [CPU demo](#cpu-demo-and-analytic-geometry) or the [learned stereo workflow](#learned-stereo).
The [result summary](../evaluation/results.json) keeps reported values,
denominators, and evidence status together. The command paths under `inputs/`
illustrate files you supply.

| Research question | Evidence | How to reproduce |
|---|---|---|
| Does the implementation recover metric motion and recover after loss? | Generated stereo plane with known motion. Independently specified ray-cast translation, rotation, and combined motion. | Run the analytic fixture directly. Rescore ray-cast cases with original trusted run bundles. |
| How do learned and conventional profiles trade accuracy for availability? | Saved poses and simulator ground truth from two AMBF runs. | Replay with original images, scene geometry and calibration, or rescore original trusted poses. |
| Does tracking work on real phantom images? | Ten archived learned stereo replays and a reproduced conventional RGB-D recording. | Use the [companion stereo sample](../examples/phantom-stereo/README.md) or compatible calibrated recordings. |
| What pose rate and latency were observed? | Archived stereo ROS replay timing and team-reported live RGB-D timing. | Analyze exported logs. The original live session logs are pending. |
| How does supervision affect following and dropout recovery? | Numerical plant trials and archived ideal-servo replay of recorded targets. | The generated dropout case runs locally. The 27 trials need the original scene and mesh. |
| What did the physical robot demonstrate? | Team-reported discrete KUKA movement after phantom displacement. | Qualitative evidence. As-run deployment details and independent robot accuracy remain unresolved. |

## Synthetic geometry and recovery

![Generated stereo plane with metric reference and estimated target paths](../assets/figures/synthetic-geometry.png)

The deterministic plane fixture provides known stereo homographies, baseline,
depth and motion. Five still pairs build the original reference. The
conventional CPU profile accepts **13/16** pose attempts, rejects the three
blank frames (12–14), and resumes on frame 15 without changing reference.
The **0.132 mm** P95 is the 95th percentile over accepted target errors
conditional on the estimated reference anchors.

The independent ray-cast benchmark uses separately specified surface geometry
and camera motion. Target-displacement P95 was **0.036 mm** for translation,
**0.090 mm** for rotation, and **0.059 mm** for combined motion. These values
were recomputed from saved poses. They quantify error against synthetic truth.

## AMBF ground-truth scoring

![Conventional and learned AMBF tracking profiles compared by P95 and shared-window availability](../assets/figures/ambf.png)

The shared score set starts after the latest reference across variants and
excludes unrecorded pairs. A missing valid pose on an included frame counts
against availability. To isolate pose error, the scorer applies each accepted
estimated pose to two reference vertices from the simulator's mesh. It compares
those propagated points with their true 3D positions in rectified left-camera
coordinates and takes the larger of the two Euclidean errors per frame. This
metric excludes error from reconstructing or lifting the reference targets.
Each profile's median and P95 use its own accepted frames. Conventional availability
on run 002 was **87.7%** on the shared set and **88.2%** on its own replay set.

| Run | Shared frames | Conventional median / P95 | Learned median / P95 | Jointly accepted P95, conventional / learned |
|---|---:|---:|---:|---:|
| 002 | 559 | 0.77 / 4.59 mm | 0.71 / 2.49 mm | 4.59 / 2.65 mm (469 frames) |
| 004 | 558 | 0.66 / 4.45 mm | 0.62 / 2.40 mm | 4.45 / 2.40 mm (467 frames) |

This is a comparison of whole tracking profiles. They differ in reference
pair count (one versus 25), matching strategy, and keyframe behavior. The
joint subset controls for accepted-frame membership and remains conditional
on both profiles accepting an estimate. To reproduce the archived joint
summary, restrict the score report's `per_frame` arrays to its shared
post-reference frames, intersect the two profiles' `valid` masks,
then recompute the worst-of-two 3D error from `targets_mm` and
`true_targets_mm` before taking each P95.

[Rotation with simulator frames](../README.md#experimental-results) · [Trajectory plot PNG](../assets/figures/rotation.png) · [Trajectory plot SVG](../assets/figures/rotation.svg)

The scorer selects two visible mesh vertices and aligns the recorded body pose
with image time. Silhouette agreement supports the extrinsic xyz convention
and the recorded body pivot. Run 004 uses run 002's camera world pose. This
illustrative run 002 window covers frames **468–583**, all accepted by both
profiles. Both pose series propagate the same simulator-truth anchors. Final-hold
median truth displacement in camera y was **+0.04 mm** and **−10.37 mm**. The
three-dimensional worst-target P95 in this selected window was **0.727 mm**
learned and **4.592 mm** conventional. The plot shows only the vertical component. The full-run figure includes the
availability effects of clipping and outages.

## Phantom tracking and perception timing

The ten archived learned stereo recordings had **98.6–100% availability**
after reference initialization. They included translation, rotation, holds,
fast motion and physical instruments. The fast-depth recording had the lowest
availability and some wrong accepted poses. A corrupted frontal instrument
recording, calibration-only captures and derived clips were excluded. This
cohort measured tracking availability and did not have independent physical
target truth.

Recorded RGB-D used a factory calibration assignment that remains unconfirmed
for the recorded camera. The reproduced conventional replay accepted
**444/444** poses. The capture mask had **92.98%** consistent depth coverage
and the runtime mask **90.24%**. The masks use different denominators.

![Accepted pose rates and timing endpoints across stereo ROS replay and the reported live RGB-D session](../assets/figures/timing.png)

The stereo timing ranges span **12 runs** across four recordings on the CUDA
workstation. The primary learned profile delivered **9.7–10.3 valid poses/s**.
Run medians were **62–70 ms** and within-run P95 values **75–129 ms** from the
replayed image header stamp to pose publication. The player used recorded
capture intervals for pacing and stamped images at replay publication. These
ranges are run extrema and differ from pooled latency quantiles.

For live RealSense RGB-D the team reported **1,042 accepted poses at 8.7 Hz**,
**91 ms** median image-to-pose receipt latency, and **9.9 Hz** target publication
with **87.6%** valid observations. Consistent reference-mask depth coverage was
**92%** and the maximum inter-pose gap was **4.54 s**. No valid target packet was
older than 500 ms at receipt. Target 1 was reselected, creating an identity
boundary. The original logs and exact live host configuration are pending.
Receipt latency and replay publication latency use different endpoints.
Neither includes physical robot response. A separate reported recorded RGB-D
ROS run (443 poses, 7.9 Hz, 115 ms median) lacks a matched timing artifact and
was excluded from the figure.

## Motion compensation and physical integration

![Synthetic following RMS and archived replay fault and FOLLOW occupancy comparisons](../assets/figures/controller.png)

The numerical plant measures RMS position error relative to the known target
plus the initial tool offset over replay ticks. In 27 trials across nine
scenarios, slow-motion RMS was **4.932 → 0.502 mm**, an **89.8%** reduction
relative to a stationary tool. Slow motion with a one-second dropout gave
**0.654 mm** RMS and **1.40 s** mean completed recovery. Fast motion with
dropout gave **11.016 → 6.122 mm**.

In a separate archived ideal-servo comparison of **24 target streams** across
12 recordings at gain 6/s and a 3 mm/s cap, the number of streams with a latched
fault changed from **14/24 to 0/24** and mean FOLLOW occupancy from **63.3% to
79.2%** with settle. Occupancy is the average share of replay samples spent
in FOLLOW per stream. Two streams remained quarantined at the end. The
archived speed sweep reported median RMS **13.7 → 11.7 mm** at 3 and 6 mm/s.
The separate simulator-derived run 003 proxy gave **0.64 → 0.46 mm** at the
same caps under ideal tracking, translation only and an assumed 100 ms delay.
These are offline or simulated execution results.

The physical KUKA demonstration used operator-triggered, discrete movements
of the bare end effector after phantom displacement. As-run execution and
calibration provenance remain unresolved. Neither independent physical
positioning accuracy nor continuous autonomous compensation was established.

## Reproduction

Install the plotting tools from the repository root with `python -m pip install '.[evaluation]'`. The evaluation modules run from this checkout.

### CPU demo and analytic geometry

```sh
mkdir -p outputs
liver-demo --out-dir outputs/demo
python -m evaluation.perception.analytic --out outputs/analytic.json
```

Open `outputs/demo/tracking.png` for the reference, two targets, blank input
and same-reference recovery. [Preview the generated contact sheet](../assets/demo/synthetic-demo.jpg).
`events.jsonl` contains the acquisition stamps,
pose validity and target coordinates. The analytic report adds known motion,
metric errors and reference depth. Both workflows run without private data,
model weights, ROS or a simulator.

### Stereo and RGB-D replay

```sh
liver-track stereo --recording inputs/stereo --calibration inputs/stereo-calibration.yaml \
  --tracking-config inputs/stereo-tracking.yaml --rigid-config configs/tracking/conventional.yaml \
  --start 20 --stop 280 --out-dir outputs/stereo

liver-rgbd evaluate --recording inputs/rgbd --streams inputs/rgbd-streams.yaml \
  --tracking-config inputs/rgbd-tracking.yaml --rigid-config configs/tracking/conventional.yaml \
  --start 10 --out-dir outputs/rgbd
```

Stereo recordings use `stereo_left.mp4`, `stereo_right.mp4`, and `kinematics.csv` with acquisition `timestamp_ms`. The calibration determines stream order, resolution, extrinsics and rectification. Supply tracking settings for disparity and masking, and optional target pixels. Stereo output includes `summary.json`, `events.jsonl`, and per-reference NPZ geometry.

RGB-D recordings use timestamp-named images in `rgb/` and `depth/`. The [stream template](../configs/sensors/rgbd-streams.example.yaml) captures intrinsics, aligned status, native depth scale and depth-to-colour transform. The captured NPZ stores the colour image, organized metric XYZ, frame, stamp and calibration ID. `reference_capture.json`, `summary.json` and `poses.csv` expose the capture decision and trajectory. Learned replays use `configs/tracking/learned.yaml` and the optional CUDA environment.

### Learned stereo

For the archived physical window, follow the [sample instructions](../examples/phantom-stereo/README.md). For another recording, follow the [pinned CUDA setup](installation.md#learned-environment), then
supply calibrated stereo frames and a tracking YAML based on the
[endoscope template](../configs/sensors/endoscope.example.yaml). Preserve the
recording's left/right assignment and choose a still starting window. The
flagship profile builds its reference from 25 pairs and uses ALIKED and
LightGlue matches at each pose update with reference-anchored optical flow.

```sh
liver-track stereo --recording inputs/stereo --calibration inputs/stereo-calibration.yaml \
  --tracking-config inputs/stereo-tracking.yaml --rigid-config configs/tracking/learned.yaml \
  --start 20 --stop 280 --out-dir outputs/learned
```

The frame range is an example. Set it for your recording. The command writes
`events.jsonl` (attempts, validity, transforms, targets and diagnostics),
`summary.json` (counts and reference IDs), and `reference-*.npz`
(organized reference geometry). If reference initialization fails, inspect the
reasons in the event log and check calibration and stillness. For missing
models or unavailable CUDA, verify the Python environment and checkpoint cache.
The [companion archive](../examples/phantom-stereo/README.md) contains the calibrated physical sample and archived estimates for rendering. A fresh learned CUDA replay remains pending.

### AMBF scoring

```sh
python -m evaluation.perception.ambf_score --recording inputs/ambf-run \
  --calibration inputs/ambf-calibration.yaml --truth-config inputs/ambf-truth.yaml \
  --mesh inputs/liver.obj --tracking-config inputs/ambf-tracking.yaml \
  --variant conventional=configs/tracking/ambf-conventional.yaml \
  --variant learned=configs/tracking/ambf-learned.yaml --out outputs/ambf.json
```

Choose `--start` at a still interval shared by all variants. The scorer checks that the first captured reference frame matches that truth anchor. The AMBF recorder directory contains stereo image paths, acquisition stamps, and body poses indexed by pair in `liver_positions.csv`. The truth YAML supplies `camera` (including `T_world_from_left_camera_ambf`), `orientation` (`convention` and `verified`), `primary_time_alignment`, and `holds` (`half_window`, `min_net_motion_mm`, `min_length`, and optional `min_net_rotation_deg`). The learned variant requires CUDA. With `--trusted-runs` instead of `--tracking-config`, variant values name keys in an original saved run. This rescoring route does not need CUDA. Use only trusted pickles. Output includes shared frame bounds, truth conventions, scores, validity, and trajectories.

### Regenerate plots and rescore ray-cast outputs

```sh
for figure in ambf timing controller; do
  python -m evaluation.perception.figures --summary evaluation/results.json \
    --figure "$figure" --out "outputs/figures/$figure.svg"
done
python -m evaluation.perception.figures --rotation-score outputs/ambf.json \
  --start-s 42.036142592 --end-s 52.336216576 --out outputs/figures/rotation.svg
python -m evaluation.perception.synthetic_score inputs/trusted-raycast-run.pkl \
  --out outputs/raycast.json
```

The [generated reconstruction and target paths](method.md#metric-reference)
and the synthetic hero can be rebuilt from the installed demo's event log:

```sh
python -m evaluation.perception.portfolio_figures --events outputs/demo/events.jsonl \
  --out-dir outputs/figures/portfolio
```

For the quantitative plots, choose PNG or SVG by the output extension. The three
aggregate plots regenerate from the repository summary alone. The rotation plot requires the
matching full AMBF run 002 score, and missing poses are left as gaps.
The ray-cast command reads a trusted saved run only. Fresh rendering would
require the original renderer and appearance assets.

### ROS timing and validity

```sh
python -m evaluation.perception.session_report inputs/recorded-session --out outputs/session-report
```

Supply exported `rigid_outputs.csv`, `bridge/bridge_messages.jsonl` or an equivalent `targets.jsonl`. Optional `--arm NAME=control_log.csv` relates target and control times only when identity and clock support matching. The report writes a metrics JSON, Markdown and plots. It does not read a raw bag. Acquisition time, publication time, and receipt time serve separate metrics.

### Controller

```sh
python -m evaluation.controller.run_experiments --inputs inputs/controller-scene \
  --out outputs/trials --seeds 7 17 27 --no-open
python -m evaluation.controller.replay_diagnostics --demo dropout --policy settle --out outputs/dropout
python -m evaluation.controller.controller_harness --messages inputs/targets.jsonl --out outputs/controller-replay
```

The original scene experiment expects `config/controller.json`, `motions.csv`, `motions_slow.csv`, `Liver/liver.yaml`, and `Liver/high_res/Liver_scaled_from_mesh_0000.obj` under `--inputs`. The corresponding controller config and motion CSVs are in `configs/control/` and `evaluation/controller/`. Supply the matching external scene YAML and mesh. The run manifest fingerprints both the input files and the controller source. The runners emit summary and per-tick CSVs and plot the trials when supported. The generated dropout case needs only the repository. The recorded target log uses `{recv_s, topic, data}` JSONL, where `data` is the serialized `liver_target/v1` message. It includes metre coordinates, frame, acquisition stamp, identity, sequence, confidence and validity. The MED14 preview consumes `kuka_med_state/v1` with measured flange pose, joint positions, source stamps and independently supplied cell checks. No evaluation driver publishes motion commands.
