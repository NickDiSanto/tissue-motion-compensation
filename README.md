# Real-Time Tissue Tracking and Motion Compensation

A computer vision system for tracking anatomical targets in 3D as tissue moves. We demonstrated live tracking with a **RealSense D415** and vision-guided repositioning of a physical **KUKA LBR Med 14** through ROS 2. The system combines metric reconstruction, learned feature matching and rigid pose estimation.

<img src="assets/demo/research-demo.gif" alt="Learned tracking on recorded endoscope stereo. Rotation, motion in depth and lateral motion with instruments show two anatomical targets and their estimated displacement from the reference." width="826">

*Recorded dVRK stereo endoscope experiments with the learned tracker. The camera view, transformed reference surface and target displacements use the same pose estimates.* [Higher-quality video](assets/demo/research-demo.mp4)

## Live integration

A stationary RealSense D415 tracked the liver phantom and published anatomical targets over ROS 2. Eye-to-hand calibration registered the color camera to the robot base. After we moved the phantom by hand, an operator triggered the KUKA to reposition its bare end effector using the updated target. This checkout provides calibration and read-only KUKA diagnostics. We evaluated the continuous feedback controller separately in simulation and numerical replay.

## Method

A point selected on the liver can move even when the organ’s center barely shifts. To estimate its current position in millimetres, we first build a fixed metric reference from 25 still stereo pairs or registered RGB-D. Once each reference landmark has a 3D coordinate, subsequent frames need only one color image. The tracker can recover against the same reference after losing sight of the phantom.

![One-time metric reference and anatomical landmarks, per-frame tracking, target propagation, and offset-preserving compensation. Dashed arrows indicate the proposed command and feedback interfaces.](assets/research/methodology.png)

ALIKED detects keypoints and LightGlue matches the current image to the reference. Lucas–Kanade optical flow carries those landmark identities between pose updates. Robust PnP fits a rigid transform to the 3D landmarks and their current image positions. The tracker withholds the pose when the observations provide weak support.

Each target moves from its reference position `p` to `Rp + t`. The displacement `Rp + t − p` depends on the target’s location when the phantom rotates. In robot coordinates, the controller preserves the initial tool-to-target offset and bounds how far the commanded setpoint can move or lead the measured tool.

## Results

| Experiment | Result |
| --- | --- |
| Live RGB-D | 8.7 accepted poses/s, 91 ms median image-to-pose receipt latency, 9.9 Hz target publication |
| Physical stereo recordings | 98.6–100% tracking availability across 10 recordings |
| Learned stereo ROS 2 replay | 9.7–10.3 accepted poses/s, 62–70 ms median image-to-pose publication latency |
| AMBF simulator truth | About 46% lower accepted-pose P95 3D error on both runs. Availability changed from 87.7% to 96.2% and from 98.7% to 83.7%. |
| Numerical controller | Slow-motion following RMS error fell from 4.932 mm with a stationary tool to 0.502 mm with feedback. |

![AMBF rotation with camera-vertical displacement in millimetres for two corresponding anatomical targets. Simulator truth, conventional tracking and learned tracking are shown.](assets/research/ambf-rotation.png)

The rotation plot shows one displacement component in a selected window. The full-run P95 compares complete tracking profiles at two simulator-truth anchors on accepted poses, excluding initial anchor localization error. The timing measurements end at perception receipt or publication. Physical tracking availability measures how often the tracker returned a pose. [Evaluation protocols and supporting results](docs/evaluation.md)

## Getting started

Use Python 3.10 or newer and run from the repository root. Start with a CPU smoke test.

```sh
python -m pip install .
liver-demo --out-dir outputs/demo
```

For learned stereo replay, use a CUDA-enabled PyTorch environment with the [pinned LightGlue revision and model weights](docs/usage.md#learned-environment). The 280-pair stereo sample is prepared as a separate release attachment. Once you have `liver-phantom-stereo-280.zip`, extract it here and run the tracker.

```sh
unzip liver-phantom-stereo-280.zip
(cd sample && sha256sum -c SHA256SUMS)

liver-track stereo --recording sample/stereo \
  --calibration examples/phantom-stereo/calibration.yaml \
  --tracking-config examples/phantom-stereo/tracking.yaml \
  --rigid-config configs/tracking/learned.yaml \
  --start 20 --stop 280 --out-dir outputs/phantom-learned
```

The tracker saves the reference surface, frame-by-frame poses and targets, and acceptance diagnostics. The [usage guide](docs/usage.md) covers visualization, recorded RGB-D and ROS 2.

## Acknowledgments and scope

Nick DiSanto developed metric reconstruction, learned tracking, anatomical targeting, perception evaluation and ROS 2 perception integration. Blaine Swieder developed robot-frame targeting, bounded feedback, recovery and controller evaluation, and contributed to the execution interfaces. Lowell Lobo developed the AMBF environment and robot interfaces and contributed RealSense acquisition, eye-to-hand calibration and KUKA integration.

This research prototype assumes a rigid phantom and a stationary camera. The physical demonstration established operator-triggered repositioning. Independent physical positioning accuracy and continuous autonomous following remain unverified.
