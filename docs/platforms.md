# Platform integration

The Python perception and control package can run offline independently. The ROS packages under `ros2/` use the core installed in their interpreter or made available through `PYTHONPATH`. Use a ROS Humble system Python environment with a compatible NumPy/OpenCV stack. The included nodes convert image messages directly. If a driver or companion node imports cv_bridge, verify its NumPy ABI in the ROS interpreter.

## ROS perception and replay

From the repository root in a compatible shell:

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
colcon build --base-paths ros2
source install/setup.bash
ros2 launch liver_tracking_rigid rigid_replay.launch.py --show-args
ros2 launch liver_tracking_rigid rigid_replay.launch.py tracking_config:=/path/to/recording.yaml
```

For offline verification set a dedicated `ROS_DOMAIN_ID` and `ROS_LOCALHOST_ONLY=1` before starting the processes. The tracking config names the recording and the actual calibration. See `configs/sensors/` for sensor templates. The core rigid profiles are in `configs/tracking/`. For learned tracking on every pose, pass all four options:

```bash
ros2 launch liver_tracking_rigid rigid_replay.launch.py tracking_config:=inputs/stereo-tracking.yaml \
  rigid_config:=configs/tracking/learned.yaml learned:=true \
  learned_python:=/path/to/learned/bin/python torch_home:=/path/to/torch-cache
```

With the conventional profile, `learned:=true` enables learned reacquisition. The AMBF learned profile adjusts detector threshold and CLAHE behavior for the rendered surface.

`live.launch.py` takes the same tracking config and explicit image topics. For RGB-D use the colour image topic, an organized reference file, and the matching camera YAML. The `rgbd_capture` node reads colour and aligned depth CameraInfo and creates or checks that calibration and reference. Run `ros2 run liver_tracking_rigid target_selector` for interactive target selection and `ros2 run liver_tracking_rigid rigid_health` for the health report. With `require_selection:=true` the bridge refuses to arm until the configured targets are selected on the current reference. The bridge starts disarmed. It publishes anatomical observations on `/liver_tracking/target` and `/liver_tracking/target_2`, in `left_optical` metres. Disarm and reference changes invalidate the old targets.

## AMBF

The optional runner and preflight are under `liver_tracking.platforms.ambf`. AMBF, the surgical robotics challenge client and kinematics, an external scene, and a ROS environment are separate dependencies. Inspect arguments with `python -m liver_tracking.platforms.ambf.ambf_follow --help` in that environment. The runner takes an explicit `--config` and an external `--mesh` for ground-truth source mode. Calibration inputs for `world_from_left_optical` use the raw optical axes. The separate rectified transform is for rectified stereo geometry. Execution is separately gated by the original simulator-only checks. This candidate has exercised the adapter and runner with mocked interfaces. Live simulator execution remains unverified. Perception accuracy on saved AMBF images is a separate result.

## Calibration and KUKA observation

- `liver-fit-handeye --help` fits the eye-to-hand transform from stationary paired flange and board poses. `liver-fit-camera-base --help` validates the camera-to-base touch-fit workflow. The ROS marker nodes and `liver_tracking.platforms.kuka.handeye_record` provide the original observation interfaces.
- For a verified eye-on-base easy_handeye2 result, check recorded frame names and units, supply the calibrated parent-from-child transform, and supply the measured TF links between robot base, calibration world, camera body and colour optical frame. Fill `configs/integration/registration-inputs.example.json` with those verified values. Set `target_frame` to the actual incoming label. If it differs from the calibrated optical frame, verify that it is an alias for the same coordinates. Run `liver-compose-registration inputs/registration.json --settings inputs/diagnostic-settings.json --out-dir outputs/registration` to produce the checked transform report and two diagnostic configs. For the settings JSON, copy the `settings` object from the packaged diagnostic template and fill its policy fields with reviewed values. The registration input supplies the workspace bounds in metres. Run one diagnostic config at a time or use ROS remapping to distinguish the nodes and outputs. It composes base-from-world, world-from-calibration-camera, and calibration-camera-from-colour-optical in that order. Independently validate camera-to-base geometry on held-out measurements.
- `liver-kuka-diagnostic --help` describes the read-only TF and anatomical target diagnostic. It reports the measured position, preserved offset and residual without proposal fields. The MED14 preview adapter reads the existing feedback schema and retains invalid displacement output. A lab feedback publisher and genuine calibration and workspace values are external requirements.

The platform package provides read-only KUKA diagnostics and calibration workflows.

## Verification scope

Both packages built on Humble and an isolated recorded stereo replay exercised pose publication, reference/health status, the overlay, two target streams, and invalidity on disarm. Image and CameraInfo transport were also checked with generated inputs. For recorded-session timing and target validity, use the exported log workflow in [evaluation](evaluation.md#ros-timing-and-validity). The exact live RGB-D profile and original logs remain pending. The RGB-D workflow and camera template were verified on recorded inputs.

The physical demonstration used operator-triggered KUKA end-effector repositioning after phantom displacement. Exact binary, source, calibration, and command provenance remain unresolved.

### Operator selection and arming

Start the tracker, selector, and bridge from the same build. The reference
image and support mask carry a shared opaque snapshot stamp for the UI.
`~/select_target` remains a `PointStamped`. Its `x` and `y` fields are reference
pixels, `z` carries the snapshot generation, `header.frame_id` names the target,
and `header.stamp` orders requests. An unversioned or obsolete click is refused.
Pose, displacement, and target acquisition stamps, coordinate frames, and
`liver_target/v1` remain unchanged.

The tracker stamps the current reference and selection revision into pose
status. With the rigid tracker, the bridge waits for a valid paired pose for
that revision. Reselection and recapture invalidate the previous arm. The
selector waits for pending requests before offering arming. A client calling
the ROS services directly must wait for the tracker acknowledgement of its
selection before requesting arm. With `require_selection:=true`, all configured
anatomical targets must be selected on the same reference, and replay auto-arm
is unavailable.

An invalid pose clears the bridge's cached arming evidence. An already armed
stream publishes invalid observations during loss and can resume on fresh,
compatible tracking evidence. Explicit disarm, recapture, or reselection
requires another explicit arm. These are publication rules. Motion control
and physical execution retain separate authorization checks.

This contract was exercised with synthetic inputs and ROS message handlers.
Physical deployment still needs hardware and end-to-end timing validation.
