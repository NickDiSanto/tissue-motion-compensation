# Architecture and extension points

Start with the [physical learned replay](../examples/phantom-stereo/README.md) to follow one experiment from paired images through reference geometry, pose, and targets.

The two reference paths supply the same tracking runtime. Stereo rectifies and
reconstructs a metric surface from still image pairs. RGB-D validates and
registers depth into the colour-camera grid before the runtime loads the
organized reference. Each tracker estimates reference-to-current motion. The
targeting package lifts anatomical points to the reference surface and produces
stamped observations that the control package consumes.

| Responsibility | Entry point |
|---|---|
| Camera geometry | [geometry/calibration.py](../src/liver_tracking/geometry/calibration.py) loads calibration and builds rectification. [geometry/camera.py](../src/liver_tracking/geometry/camera.py) handles working-image projection and cloud reprojection checks. [geometry/depth.py](../src/liver_tracking/geometry/depth.py) handles RGB-D registration and back-projection. |
| Reference construction | [reference/surface.py](../src/liver_tracking/reference/surface.py) builds a stereo surface. [reference/rgbd.py](../src/liver_tracking/reference/rgbd.py) validates and aggregates RGB-D capture. [reference/organized.py](../src/liver_tracking/reference/organized.py) reads and writes the reference interchange format. |
| Learned and conventional tracking | [tracking/learned.py](../src/liver_tracking/tracking/learned.py) combines reference matches from [tracking/lightglue.py](../src/liver_tracking/tracking/lightglue.py) with optical flow. The [conventional tracker](../src/liver_tracking/tracking/conventional.py) provides the shared tracking machinery and the CPU profile. [tracking/pose.py](../src/liver_tracking/tracking/pose.py) contains the shared metric pose solver and support diagnostics. |
| Runtime and reference identity | [RigidRuntime](../src/liver_tracking/tracking/runtime.py) handles image order, reference capture, pose scheduling, and accepted or rejected observations. It is used by offline commands and ROS. |
| Anatomical targets | [targeting/anatomy.py](../src/liver_tracking/targeting/anatomy.py) lifts targets to the reference. [targeting/selector.py](../src/liver_tracking/targeting/selector.py) models operator selection. [targeting/bridge.py](../src/liver_tracking/targeting/bridge.py) owns arming, freshness, reference and calibration checks, and target message semantics. |
| Feedback control | [control/core.py](../src/liver_tracking/control/core.py) contains the supervisor and target contract. The adjacent modules implement feedback validation, bounded displacement, and recovery policies. |
| Platforms and I/O | [ROS packages](../ros2/) provide transport, capture and UI. [platforms](../src/liver_tracking/platforms/) contains optional AMBF and KUKA interfaces. [recordings](../src/liver_tracking/recordings/) holds offline readers, event serialization and the analytic demo fixture. [visualization](../src/liver_tracking/visualization/) holds diagnostic overlays. |

`RigidRuntime`, `RuntimeConfig`, `TargetBridge`, and `Supervisor` are the
starting interfaces for extensions. Use the console scripts for reproducible
runs. Tracking internals and evaluation drivers are developed with the checkout.
The [method guide](method.md) defines frames, units, and transforms.

The tracker owns reference identity and selection revisions. The selector binds
each click to its displayed snapshot. The bridge uses the revision associated
with the pose status before accepting arming evidence.
See [operator selection and arming](platforms.md#operator-selection-and-arming).

## Read the learned pipeline

1. [`cli/stereo.py`](../src/liver_tracking/cli/stereo.py) loads the recording, calibration and [learned profile](../configs/tracking/learned.yaml), then feeds acquisition-stamped pairs into [`RigidRuntime`](../src/liver_tracking/tracking/runtime.py). Read `_build` for still-reference capture and `_track` for image and pose cadence.
2. [`ReferenceSurface`](../src/liver_tracking/reference/surface.py) gives each supported working pixel a metric 3D point. `from_still_pair` builds stereo geometry and `lookup` provides fixed 3D coordinates for reference keypoints.
3. [`ReferenceFlowTracker.process`](../src/liver_tracking/tracking/learned.py) combines learned matches and optical flow under the same reference landmark IDs. It inherits the bounded matcher call from `LearnedReacquireTracker`. [`AlikedLightGlue`](../src/liver_tracking/tracking/lightglue.py) caches reference features and returns the matching reference indices and current pixels.
4. [`AnchoredFeatureTracker`](../src/liver_tracking/tracking/conventional.py) shares flow propagation, `_solve` and `_accept` across the trackers. [`solve_pose`](../src/liver_tracking/tracking/pose.py) estimates the rigid transform from reference XYZ and current image pixels, with spatial balancing, RANSAC and refinement.
5. [`targeting/anatomy.py`](../src/liver_tracking/targeting/anatomy.py) lifts anatomical anchors. The runtime applies accepted poses to those anchors, and [`RigidTrackerNode.publish_output`](../ros2/liver_tracking_rigid/liver_tracking_rigid/rigid_tracker_node.py) publishes stamped results for the [target bridge](../src/liver_tracking/targeting/bridge.py).

## Stream a stereo recording from Python

Use the public runtime directly when you already have calibration and the
left/right image stream. The following uses the conventional defaults.
The console command accepts named algorithm profiles for experiment replay.

```python
from liver_tracking.configuration import load_yaml_mapping
from liver_tracking.geometry.calibration import StereoCalibration
from liver_tracking.recordings.stereo import StereoVideo, load_timestamps
from liver_tracking.tracking.runtime import RigidRuntime

folder = "inputs/stereo"
calib = StereoCalibration.load("inputs/stereo-calibration.yaml")
config = load_yaml_mapping("inputs/stereo-tracking.yaml")
runtime = RigidRuntime(config, calib)
video = StereoVideo(folder, swap_lr=bool(calib.meta.get("swap_lr")))
stamps = load_timestamps(folder)
for index, left, right in video.frames(range(min(len(video), len(stamps)))):
    stamp = float(stamps[index])
    runtime.add_right(right, stamp)
    for output in runtime.process_left(left, stamp, index):
        if output.kind == "pose" and output.valid:
            print(output.reference_id, output.targets)
```

Input timestamps are in seconds. Target coordinates in `output.targets` are
in metres in the rectified left optical frame. See [evaluation input
requirements](evaluation.md#stereo-and-rgb-d-replay) for recording layout.

## Configuration and verification

- `configs/tracking/` contains algorithm profiles, including separate AMBF
  profiles. The replay flag for these files remains `--rigid-config`.
- `configs/sensors/` contains sensor and recording stream templates. Supply
  acquisition calibration and recording locations separately.
- `configs/control/` contains controller parameters.
- `configs/integration/` contains target routing and robot registration inputs.
- `tests/perception/` covers reference geometry, tracking, and target contracts.
  `tests/control/` covers the supervisor and recovery. `tests/platforms/`
  uses synthetic or mocked adapters. `tests/integration/` covers the offline
  entry points and perception-to-controller wiring.
- [Evaluation](evaluation.md) separates perception and controller drivers.
  [Installation](installation.md#test-groups) lists the core, scene-backed
  controller, and ROS test commands.
