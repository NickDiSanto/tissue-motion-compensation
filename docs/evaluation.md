# Evaluation

The results cover physical phantom tracking, simulator and synthetic ground truth, and numerical feedback control. [Machine-readable results](../evaluation/results.json) record the metric definitions and denominators. For setup and the calibrated example, see [Usage](usage.md).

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

### Physical examples and failure modes

| Stereo excerpt | Capture time | What is visible |
| --- | ---: | --- |
| Rotation | 12–18 s | The same rigid motion produces distinct target displacements. |
| Motion in depth | 20–25 s | Apparent scale changes as the phantom moves in depth. |
| Lateral motion with instruments | 9.5–14.5 s | Instrument tips obscure parts of the phantom. |

![Tracked phantom before and after translation, rotation, and motion with instruments](../assets/research/physical-tracking.jpg)

The montage shows estimated motion in rectified image pixels. In the [README animation](../README.md#real-time-tissue-tracking-and-motion-compensation), the two curves show Euclidean 3D displacement from the reference anchors. The camera overlay and surface use the latest valid saved pose for that frame. The oblique view stays fixed and omits extreme depths and cells without support. Rejected or expired poses clear the overlays. T1 and T2 keep their identities within each cut. The depth and instrument cuts use provisional calibration.

![Recorded RealSense reference with RGB-aligned depth support in green](../assets/research/rgbd-reference.jpg)

This recording shows aligned depth support on the phantom. It is a different session from the live timing measurements above. The camera's factory calibration assignment was not independently confirmed for this recording.

![During fast axial motion, an accepted pose can diverge from the visible phantom contour](../assets/research/physical-fast-depth.jpg)

The green outline in this case is visibly wrong despite pose acceptance. PSM1 and PSM2 are the replay's labels for two tracked phantom points.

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

[Rotation with simulator frames](../README.md#results) · [Vector trajectory plot](../assets/figures/rotation.svg)

The scorer selects two visible mesh vertices and aligns the recorded body pose
with image time. Silhouette agreement supports the extrinsic xyz convention
and the recorded body pivot. Run 004 uses run 002's camera world pose. This
illustrative run 002 window covers frames **468–583**, all accepted by both
profiles. Both pose series propagate the same simulator-truth anchors. Final-hold
median truth displacement in camera y was **+0.04 mm** and **−10.37 mm**. The
three-dimensional worst-target P95 in this selected window was **0.727 mm**
learned and **4.592 mm** conventional. The plot shows only the vertical component. The full-run figure includes the
availability effects of clipping and outages.

![AMBF run 004 shows an accepted estimate, a rejected pose during clipping and recovery on the same reference](../assets/research/ambf-interruption.jpg)

When the phantom clips out of view, run 004 shows a rejected pose and no published target estimate. The availability denominator still includes these frames.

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

In the physical demonstration, the operator used live perception to trigger the bare KUKA end effector to reposition after moving the phantom. The exact executor and calibration artifact from that session were unavailable for independent replay. The physical test and the simulated feedback scores are separate results.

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

### Companion sample trajectory

![Estimated 3D displacement magnitudes over the calibrated 280-pair stereo sample](../assets/research/sample-trajectories.png)

These curves come from the accepted poses included with the [companion sample](usage.md#calibrated-stereo-sample). The early still interval initializes the reference. Both trajectories show displacement from their own original anchors.

## Geometry and feedback conventions

### Metric reference

Stereo uses left/right calibration with metre-valued extrinsics. Rectification aligns corresponding rows, and disparity with the calibrated reprojection matrix $Q$ yields points in the rectified left optical frame. Runtime capture requires a still window. The first image provides the reference appearance and mask, while the averaged pairs support sparse subpixel disparity and reference surface fitting. Depth holes remain invalid where the surface has insufficient support. The included phantom mask uses a calibrated colour range and connected-component filtering. A different surface or lighting setup needs separately validated segmentation.

RGB-D starts from colour camera intrinsics and native depth. Depth in another camera grid is transformed to colour coordinates with calibrated extrinsics and occlusion-aware projection. Stillness, coverage, uncertainty, depth range, and temporal consistency determine reference acceptance. The organized array stores one XYZ value per raw colour pixel. The runtime checks calibration identity and reprojection before using it and keeps the source calibration attached to the reference.

The [stereo depth map and 3D surface](../assets/research/metric-reconstruction.png) use 25 still pairs from the physical rotation sequence. Unsupported depths are blank. The depth color range is clipped at robust percentiles for display and the calibration is provisional.

### Correspondence and rigid pose

The reference stores appearance features and their metric 3D samples. At a pose update, ALIKED supplies local features and LightGlue matches the current view to the fixed reference. Optical-flow tracks reuse 3D reference identities. The shared solver balances the spatial distribution of correspondences and fits $T_{\mathrm{now}\leftarrow\mathrm{ref}} = [R,t]$ using robust PnP. Inliers, spread, pose plausibility, and conditional target uncertainty inform acceptance. The conditional estimate uses distinct landmarks and groups correlated reference-depth errors by their current-image cells as a spatial approximation. It assumes calibration and a reference noise model, so it is a pose acceptance diagnostic. Loss can produce invalid frames while the original reference remains available for recovery. The conventional profile uses classical reference matching, flow and the configured keyframe policy.

![Metric reference in millimetres and corresponding numbered ALIKED features in the saved reference and current images](../assets/research/learned-geometry.jpg)

The 227 plotted matches from physical stereo frame 995 have valid reference depth and an observed position within 2 px of the projection under the saved pose. Numbered points identify the same landmarks in both images. The green outline shows the pose-propagated reference, and the white dashed outline shows its original position. The 2 px screen applies to this visualization. The estimator uses its own robust inlier and acceptance checks. The stereo depth scale is provisional.

Each target remains attached to its reference coordinate $p_i$. Its current position is $Rp_i+t$, and its displacement is $Rp_i+t-p_i$. Translation alone cannot represent target motion during rotation. The bridge converts stereo estimates back to the original left optical axes via $R_1^\mathsf{T}$, or keeps monocular optical axes for RGB-D. It carries acquisition time, reference/arming identity, validity, and positions in metres. Calibration changes and reference resets require target re-establishment. Configured target pixels use the full-resolution rectified image. The runtime checks those bounds, applies the half-pixel scale conversion and requires valid depth within six working-image pixels.

### Compensation

For target $p_C$, the registered base-frame point is $p_B = T_{B\leftarrow C}p_C$ in homogeneous coordinates. At initialization the controller stores the offset $d = x_{\mathrm{tool},B,0} - p_{B,0}$. The desired tool position is $x_d(t_j)=p_B(t_j)+d$.

During uninterrupted FOLLOW, [`Supervisor.step`](../src/liver_tracking/control/core.py) updates the previous commanded Cartesian setpoint $s_{j-1}$. On the first FOLLOW tick, including after recovery, it starts from the measured tool position. For $e_j=x_d(t_j)-s_{j-1}$ with $\lVert e_j\rVert>0$, the candidate is

$$
\tilde{s}_j = s_{j-1}+\alpha_j e_j,\qquad
\alpha_j=\min\left(K_p\Delta t,\frac{v_{\max}\Delta t}{\lVert e_j\rVert},
\frac{s_{\max}}{\lVert e_j\rVert},1\right).
$$

The gain, speed and step limits bound the increment, and the final term prevents overshoot along the update direction. Zero error gives a zero increment. The command is the projection of $\tilde{s}_j$ onto the permitted lead ball centered at the measured tool. If the previous setpoint falls outside that ball beyond numerical tolerance, the supervisor enters HOLD and issues no setpoint. While the previous setpoint is inside the ball, projection cannot increase the step from it. The tool, target and desired position also pass workspace checks.

HOLD clears the previous setpoint. Invalid or stale input also clears the recovery window. Recovery requires distinct, sufficiently stable valid target observations, and stabilized mode continues checking their spread during FOLLOW. Identity changes and other latched FAULTs require intervention. These rules describe the controller evaluated in numerical trials. Continuous physical following remains unverified.

ROS transports observations and feedback. See the [platform interfaces](usage.md#calibration-and-platform-interfaces) for registration and execution boundaries.

## Reproduction

Install the plotting tools from the repository root with `python -m pip install '.[evaluation]'`. The evaluation modules run from this checkout.

### CPU demo and analytic geometry

```sh
mkdir -p outputs
liver-demo --out-dir outputs/demo
python -m evaluation.perception.analytic --out outputs/analytic.json
```

Open `outputs/demo/tracking.png` for the reference, two targets, blank input
and same-reference recovery.
`events.jsonl` contains the acquisition stamps,
pose validity and target coordinates. The analytic report adds known motion,
metric errors and reference depth. Both workflows run without private data,
model weights, ROS or a simulator.

### Other recordings

The [usage guide](usage.md#other-stereo-and-rgb-d-recordings) provides stereo and RGB-D replay commands. The [companion sample](usage.md#calibrated-stereo-sample) includes outputs for the 280-pair physical sequence and a CPU renderer for inspecting them.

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

The synthetic geometry plot and recovery animation can be rebuilt from the installed demo's event log:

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

The original scene experiment expects `config/controller.json`, `motions.csv`, `motions_slow.csv`, `Liver/liver.yaml`, and `Liver/high_res/Liver_scaled_from_mesh_0000.obj` under `--inputs`. The corresponding controller config and motion CSVs are in `configs/control/` and `evaluation/controller/`. Supply the matching external scene YAML and mesh. The run manifest fingerprints both the input files and the controller source. To run the scene-backed tests, set `LIVER_CONTROLLER_INPUTS=inputs/controller-scene` and run `python -m pytest evaluation/controller/tests`. The runners emit summary and per-tick CSVs and plot the trials when supported. The generated dropout case needs only the repository. The recorded target log uses `{recv_s, topic, data}` JSONL, where `data` is the serialized `liver_target/v1` message. It includes metre coordinates, frame, acquisition stamp, identity, sequence, confidence and validity. The MED14 preview consumes `kuka_med_state/v1` with measured flange pose, joint positions, source stamps and independently supplied cell checks. No evaluation driver publishes motion commands.
