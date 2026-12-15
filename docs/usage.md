# Usage

Run the commands from the repository root. Python 3.10 was used for the reported experiments. The core package uses NumPy, SciPy, OpenCV 4.11–4.x, and PyYAML.

## CPU check

```sh
python -m pip install .
liver-demo --out-dir outputs/demo
```

Open `outputs/demo/tracking.png` and `events.jsonl` to inspect the generated scene, missing estimates and recovery on the same reference. The demo also runs from outside the checkout. It uses the conventional tracker and needs no input recordings, weights, or ROS.

![Generated stereo sequence with a missing-observation interval and same-reference recovery](../assets/demo/tracking-recovery.gif)

## Learned environment

Install CUDA-enabled PyTorch for your driver, then install the project and LightGlue in the same Python environment. The reference benchmark used Python 3.10.12, PyTorch 2.5.1+cu121, NumPy 1.21.5, OpenCV 4.11.0, and an RTX 6000 Ada with driver 550.120.

```sh
python -m pip install .
python -m pip install 'lightglue @ git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
mkdir -p "$TORCH_HOME/hub/checkpoints"
```

Download the files to `$TORCH_HOME/hub/checkpoints/` under the exact names below. The LightGlue download must be saved with its longer cache filename.

| File | SHA-256 |
| --- | --- |
| [`aliked-n16.pth`](https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth) | `5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2` |
| [`aliked_lightglue_v0-1_arxiv.pth`](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth) | `d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503` |

Use `sha256sum` to check the downloads. The learned profiles use these files from the cache. A fresh CUDA comparison against the reference replay is pending.

## Calibrated stereo sample

The 303 MB `liver-phantom-stereo-280.zip` is prepared for separate distribution as a GitHub release attachment. Once it is available, download it and the accompanying `sample.sha256` from the release. Run `sha256sum -c sample.sha256` in the download directory, then extract the ZIP into the checkout so `sample/` sits alongside `src/`.

```sh
unzip liver-phantom-stereo-280.zip
(cd sample && sha256sum -c SHA256SUMS)
liver-track stereo --recording sample/stereo \
  --calibration examples/phantom-stereo/calibration.yaml \
  --tracking-config examples/phantom-stereo/tracking.yaml \
  --rigid-config configs/tracking/learned.yaml \
  --start 20 --stop 280 --out-dir outputs/phantom-learned
```

The sample preserves the original decoded pixels for the first 280 stereo pairs at 1920 × 1080. `kinematics.csv` preserves the capture intervals with time shifted to zero. The [checkerboard calibration](../examples/phantom-stereo/calibration.yaml) uses metre extrinsics and `swap_lr: true` to correct the recorded stream assignment. The [tracking configuration](../examples/phantom-stereo/tracking.yaml) supplies the disparity range, mask and rectified target pixels. Frames 20–44 initialize the reference in the saved run. It accepted all 118 pose attempts through frame 279. Independent physical positioning accuracy was unmeasured.

`reference-1.npz` contains the reference image, mask and metric XYZ grid. `events.jsonl` records acquisition stamps, transforms, target coordinates and invalid attempts. `summary.json` identifies the calibration, reference frames and counters. Fix capture, scale or settings errors before comparing a new run. If reference capture fails, inspect the event reason and check stillness, mask coverage and the target pixels.

### Render the sample

```sh
python -m pip install '.[evaluation]'
python -m evaluation.perception.render_stereo \
  --run sample/expected/learned --recording sample/stereo \
  --calibration examples/phantom-stereo/calibration.yaml \
  --out-dir outputs/phantom-visuals
```

This runs on CPU using the learned outputs included in the sample. Set `--run outputs/phantom-learned` to render fresh estimates. It writes `tracking.png`, `trajectories.png` and `targets.csv` and leaves gaps for unavailable poses. Output positions use the rectified left optical frame.

## Other stereo and RGB-D recordings

Stereo expects `stereo_left.mp4`, `stereo_right.mp4` and a `kinematics.csv` with acquisition `timestamp_ms`. Start with the [endoscope template](../configs/sensors/endoscope.example.yaml). Set the frame range to begin in a still window and preserve the calibrated camera assignment.

```sh
liver-track stereo --recording inputs/stereo --calibration inputs/stereo-calibration.yaml \
  --tracking-config inputs/stereo-tracking.yaml --rigid-config configs/tracking/conventional.yaml \
  --start 20 --stop 280 --out-dir outputs/stereo

liver-rgbd evaluate --recording inputs/rgbd --streams inputs/rgbd-streams.yaml \
  --tracking-config inputs/rgbd-tracking.yaml --rigid-config configs/tracking/conventional.yaml \
  --start 10 --out-dir outputs/rgbd
```

For learned replay use `configs/tracking/learned.yaml` and the CUDA environment above. RGB-D expects timestamp-named images in `rgb/` and `depth/`. The [stream template](../configs/sensors/rgbd-streams.example.yaml) describes intrinsics, aligned status, depth scale and depth-to-color transform. The reference NPZ carries the color image, metric XYZ, optical frame, stamp and calibration ID. `reference_capture.json`, `poses.csv` and `summary.json` report capture and replay results.

### RealSense disk capture

The optional recorder uses `pyrealsense2` and an OpenCV GUI. In an environment with the camera SDK and a D415, run `python -m liver_tracking.platforms.realsense.record`. Space saves a synchronized set, R toggles continuous recording, and Q exits. The recorder writes raw RGB, depth, left/right infrared and native depth scale under `outputs/realsense_dataset/`. Describe alignment and calibrate or supply actual intrinsics and extrinsics before evaluating the recording. This utility does not run the tracker.

## ROS 2

Use a ROS Humble-compatible Python stack. Both ROS packages build independently of the optional learned dependencies when the core package is available on `PYTHONPATH`.

```sh
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
colcon build --base-paths ros2
source install/setup.bash
ros2 launch liver_tracking_rigid rigid_replay.launch.py --show-args
```

For isolated playback set a dedicated `ROS_DOMAIN_ID` and `ROS_LOCALHOST_ONLY=1`. The tracking YAML identifies the recording and its camera calibration. For learned pose updates, pass the learned profile and the ROS-compatible CUDA interpreter.

```sh
ros2 launch liver_tracking_rigid rigid_replay.launch.py \
  tracking_config:=inputs/stereo-tracking.yaml \
  rigid_config:=configs/tracking/learned.yaml learned:=true \
  learned_python:=/path/to/learned/bin/python torch_home:=/path/to/torch-cache
```

With the conventional profile, `learned:=true` enables learned reacquisition. The ROS packages convert ROS images directly. If a driver or companion node imports `cv_bridge`, check its NumPy ABI. The tested Humble environment used NumPy 1.21.5 and OpenCV 4.11.0.

For live RGB-D, start the camera with depth aligned to color. Use the [RGB-D tracking template](../configs/sensors/realsense-rgbd.example.yaml) with `reference_source: geometry`. Configure `rgbd_capture` with color and aligned depth image and CameraInfo topics to create or verify the monocular calibration and capture an organized reference. The [capture node](../ros2/liver_tracking_rigid/liver_tracking_rigid/rgbd_capture.py) lists its parameters and a command example. Pass that tracking YAML, `left_topic` for color and `reference_geometry` for the NPZ to `live.launch.py`.

### Target selection and arming

Run `ros2 run liver_tracking_rigid target_selector` to pick points and `ros2 run liver_tracking_rigid rigid_health` to monitor the tracker. Use the same build for the tracker, selector and bridge. With `require_selection:=true`, all configured targets must be selected on the current reference before arming, and replay auto-arm is unavailable. The bridge starts disarmed and publishes `liver_target/v1` observations on `/liver_tracking/target` and `/liver_tracking/target_2` in `left_optical` metres.

The reference image and mask share a snapshot stamp. In `~/select_target` (`PointStamped`), x/y hold working-image pixels, z holds the snapshot generation, the frame ID names the target, and the header stamp orders requests. The tracker rejects stale or unversioned clicks. Wait for selection acknowledgment before calling the arming service directly. Arming requires a valid pose for the same reference and selection revision.

Tracking loss clears pending arming evidence and yields invalid observations on an armed stream. Such a stream can resume with fresh evidence for the same revision. Explicit disarm, recapture and reselection require a new arm. These services arm target publication. Physical motion requires separate authorization.

## Calibration and platform interfaces

For KUKA, `liver-fit-handeye --help` fits eye-to-hand calibration from paired stationary flange and board poses. `liver-fit-camera-base --help` checks the camera-to-base touch fit. The ROS marker nodes and `liver_tracking.platforms.kuka.handeye_record` record inputs.

For an eye-on-base result from easy_handeye2, check frame names and units against measured TF, then fill [registration inputs](../configs/integration/registration-inputs.example.json). Supply base-from-world, world-from-calibration-camera and calibration-camera-from-color-optical in that order. The target frame must match the optical frame or be a verified coordinate alias. Use measured workspace bounds in metres and reviewed diagnostic policy values in the settings JSON.

```sh
liver-compose-registration inputs/registration.json \
  --settings inputs/diagnostic-settings.json --out-dir outputs/registration
liver-kuka-diagnostic --help
```

Use the `settings` object in the [diagnostic template](../src/liver_tracking/platforms/kuka/diagnostic.example.json) as the starting point. Independently validate the composed registration on held-out measurements. Run one generated diagnostic config at a time or use distinct ROS node names and output topics. The KUKA diagnostic reads TF and anatomical targets and reports position, offset and residual. The MED14 preview separately consumes measured feedback and retains invalid displacement output. The live lab feedback publisher and verified cell settings are external.

AMBF needs the external scene, surgical robotics challenge client and kinematics, and ROS. See `python -m liver_tracking.platforms.ambf.ambf_follow --help` for the simulator-only interface. Supply an explicit config and, in ground-truth mode, the matching mesh. `world_from_left_optical` uses raw optical axes. Use the rectified transform for rectified stereo geometry. The adapter was tested with mocked interfaces. The evaluation guide covers scoring from recorded simulator images.

## Source and checks

Follow [the stereo CLI](../src/liver_tracking/cli/stereo.py) into [the shared runtime](../src/liver_tracking/tracking/runtime.py) and [reference surface](../src/liver_tracking/reference/surface.py). [`ReferenceFlowTracker`](../src/liver_tracking/tracking/learned.py) combines [ALIKED and LightGlue](../src/liver_tracking/tracking/lightglue.py) matches with optical flow. It inherits the matcher deadline from `LearnedReacquireTracker`. [`AnchoredFeatureTracker`](../src/liver_tracking/tracking/conventional.py) shares flow and acceptance logic, and [`solve_pose`](../src/liver_tracking/tracking/pose.py) estimates the reference-to-current transform. The [ROS packages](../ros2/) wrap the runtime and publish stamped targets.

```sh
python -m pip install '.[dev]'
ruff check src evaluation ros2 tests
python -m build --wheel
python -m pytest -q
```

The first published commit passed the [CPU workflow](https://github.com/NickDiSanto/tissue-motion-compensation/actions/runs/49312570290) on GitHub. The workflow checks imports, builds a wheel, runs core tests and exercises the installed CPU demo. ROS and CUDA have separate environments. Run `/usr/bin/python3 -m pytest ros2/tests` with the Humble overlay sourced. The scene-backed controller suite uses `LIVER_CONTROLLER_INPUTS` as described in [the evaluation guide](evaluation.md#controller).
