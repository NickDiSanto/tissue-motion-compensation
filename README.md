# Real-Time Vision-Guided Tissue Tracking and Motion Compensation

We estimate 3D motion on a liver phantom from stereo or RGB-D images. Learned correspondence and robust pose estimation propagate anatomical targets for offset-preserving robotic compensation. The perception pipeline runs live with RGB-D in ROS 2.

## Research demonstration

<img src="assets/demo/research-demo.gif" alt="Three physical phantom recordings show rotation, depth motion, and lateral motion with instruments, synchronized with a pose-transformed metric reference and two target displacement curves" width="826">

*Saved learned estimates from three physical stereo recordings. The camera overlay, oblique metric surface and displacement curves share the same rigid poses. [Watch the full-quality video](assets/demo/research-demo.mp4).*

## Research highlights

- **Live RGB-D.** The team reported **8.7 accepted poses/s**, **91 ms** median image-to-pose receipt latency and **9.9 Hz** target publication.
- **Recorded physical stereo.** The learned profile accepted **98.6–100%** of post-reference pose attempts across ten recordings. Archived ROS 2 stereo replay delivered **9.7–10.3 accepted poses/s**.
- **AMBF simulator truth.** The learned profile reduced accepted-pose **P95 error by about 46%** on both evaluated recordings. Availability rose on one run and fell on the other.

## Methodology

![Stereo or RGB-D initializes a metric reference and fixed ALIKED landmarks. Current images feed optical flow and robust learned pose updates. Propagated targets feed bounded compensation proposals with dashed execution and feedback links.](assets/research/methodology.png)

Stereo builds a fixed metric reference from 25 stationary pairs. Registered RGB-D provides the same pixel-to-3D reference. Lucas–Kanade flow can run at the image rate. At the configured pose cadence, LightGlue matches fixed ALIKED landmarks and robust PnP estimates the rigid pose. Each anatomical target's new position is `p′ = R p + t`. In the robot base frame, bounded feedback proposals preserve the initial tool-to-target offset. Dashed links indicate the proposed execution and feedback path.

[Read the method and inspect the saved correspondences](docs/method.md).

## Experimental results

![AMBF rotation images and camera-vertical displacement of two anatomical targets, comparing simulator truth with conventional and learned estimates](assets/research/ambf-rotation.png)

This selected rotation window shows signed displacement along the camera’s vertical axis, in millimetres. The headline P95 summarizes the full scored runs. It uses the larger 3D error at two simulator-truth anchors on each accepted pose, excluding initial reference localization error, and compares complete tracking profiles. The physical recordings establish tracking availability and timing. Independent physical position accuracy remains unmeasured.

[Full evaluation, including availability, timing and controller results](docs/evaluation.md) · [Additional demonstrations](docs/demonstrations.md) · [Machine-readable results](evaluation/results.json)

## Run the research pipeline

1. Set up the [calibrated stereo sample](examples/phantom-stereo/README.md) from the separately distributed 280-pair companion archive.
2. Install the [pinned environment and learned model checkpoints](docs/installation.md#learned-environment), then run the [learned replay and render its outputs](examples/phantom-stereo/README.md#run-the-archived-learned-workflow).
3. Inspect the reconstructed reference, target displacements and rejected pose attempts. The renderer also accepts the supplied archived estimates.

The [CPU installation check](docs/installation.md#core-and-offline-evaluation) runs without recordings or learned weights. Fresh learned CUDA verification remains pending.

## Documentation

[Installation](docs/installation.md) · [Methodology](docs/method.md) · [Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Demonstrations](docs/demonstrations.md) · [Platform integration](docs/platforms.md)

## Acknowledgments and research scope

**Nick DiSanto** developed stereo and RGB-D reconstruction, learned correspondence, pose and target estimation, ROS 2 perception, evaluation and visualization, and maintains the release. **Blaine Swieder** developed robot-frame targeting, bounded feedback and recovery, controller evaluation, AMBF execution interfaces and KUKA diagnostics. **Lowell Lobo** developed the AMBF environment and robot interfaces and contributed data acquisition, RealSense setup, eye-to-hand calibration and physical KUKA integration.

The method assumes a rigid phantom and a stationary camera. Physical KUKA evidence covers operator-triggered repositioning. Continuous physical following, exact as-run executor provenance and clinical performance remain unverified.
