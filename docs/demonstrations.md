# Research demonstrations

The physical examples use saved estimates and recorded images from the liver phantom. Source display clips may be cropped, denoised or recompressed. The [paired stereo sample](../examples/phantom-stereo/README.md) preserves decoded camera pixels and capture intervals for numerical work.

## Physical stereo tracking

[Watch the three-cut demonstration](../assets/demo/research-demo.mp4). The camera overlay, oblique surface and two target traces share the latest accepted pose associated with each displayed frame. The surface is the fixed metric reference transformed by that pose. Its mesh connects only supported depth cells and suppresses extreme depth for display. The view and depth color range stay fixed within each cut. Target displacements are Euclidean distances from the original 3D anchors, in millimetres. Rejected or expired poses clear the current overlays and measurements. T1 and T2 keep their identities within a cut and denote different selected locations across recordings.

| Cut | Source window | What to inspect |
|---|---:|---|
| Rotation separates two targets | 12–18 s | The same rotation produces distinct target displacements. The checkerboard calibration was checked for rectification. |
| Motion in depth | 20–25 s | Apparent scale changes as the phantom moves along the optical axis. Metric scale uses provisional calibration. |
| Lateral motion with instruments | 9.5–14.5 s | Instruments obscure parts of the phantom while the tracker follows both targets. Metric scale uses provisional calibration. |

![Physical phantom translation, rotation and instrument interference shown as paired tracked images](../assets/research/physical-tracking.jpg)

Paired rectified frames show estimated target motion in the image. In the longer instrument clip and the fast-motion failure below, the PSM1 and PSM2 overlay labels identify tracked phantom points. The [longer instrument sequence](../assets/research/instrument-tracking.mp4) shows additional frames from the third case. These recordings establish tracking consistency. Independent physical positional accuracy remains unmeasured.

## Metric reconstruction

The [stereo reference, depth map and 3D cloud](../assets/research/metric-reconstruction.png) use 25 stationary pairs from the physical rotation sequence and leave unsupported depths blank. The [methodology](method.md#metric-reference) explains the stereo geometry and provisional depth scale.

![Recorded RealSense RGB-D reference with valid RGB-aligned depth over the phantom shown in green](../assets/research/rgbd-reference.jpg)

This recorded RGB-D capture shows valid depth aligned to the colour image. The factory calibration assignment remains unconfirmed for the recorded device. In a separate live RGB-D session, the team reported 8.7 accepted poses/s, 91 ms median image-to-pose receipt latency and 9.9 Hz target publication. The original live logs are pending. [Coverage, availability and timing definitions](evaluation.md#phantom-tracking-and-perception-timing)

## Robustness

![Three frames from AMBF run 004 show valid tracking, rejected tracking after clipping, and recovery on the same reference](../assets/research/ambf-interruption.jpg)

In AMBF run 004, the learned tracker withholds targets when the phantom clips out of view and resumes after it returns. The [AMBF scoring protocol](evaluation.md#ambf-ground-truth-scoring) accounts for unavailable poses separately from accepted-pose error.

![An accepted pose visibly misaligns the estimated liver outline during fast axial motion in a physical stereo recording](../assets/research/physical-fast-depth.jpg)

During fast axial motion in a physical recording, an accepted estimate can visibly diverge from the liver. The green outline shows such a failure. Availability alone therefore cannot establish positional accuracy.
