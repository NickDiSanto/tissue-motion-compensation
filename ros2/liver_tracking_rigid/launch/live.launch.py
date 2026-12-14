"""Live demonstration stack on real camera topics (run from the repository root): rigid tracker + target bridge.

  ros2 launch liver_tracking_rigid live.launch.py tracking_config:=configs/tracking/<setup>.yaml \
      left_topic:=<left> right_topic:=<right> [reliability:=best_effort] \
      [rigid_config:=configs/tracking/learned.yaml learned:=true] [bridge:=false]
      [bridge_config:=configs/integration/target_bridge.yaml]   (ONE instrument: tool_1 only; selector targets:=tool_1)
      [reference_geometry:=<file.npz>]   (single camera: tracking config with reference_source: geometry and a monocular
                                          calibration; the reference comes from that file, right_topic is unused)
      [require_selection:=true]   (arming refused until each target was selected on the current reference; the
                                   overlay then draws only the selected targets, not the config's default pixels)

Defaults: the conventional tracker (configs/tracking/conventional.yaml, system Python), the two-instrument bridge
config (tool_1 -> /liver_tracking/target, tool_2 -> /liver_tracking/target_2; anchors = the tracker's
targets of those names at arming), the overlay on (for the target selector). Nothing is armed: the
operator selects targets and arms deliberately (ros2 run liver_tracking_rigid target_selector, or the
services). No robot commands are sent by anything here. learned:=true runs the tracker with the learned
environment's Python, as in rigid_replay.launch.py. Logs go to out_dir (tracker) and out_dir/bridge.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def generate_launch_description():
    args = [DeclareLaunchArgument(n, default_value=d) for n, d in (
        ("tracking_config", ""), ("rigid_config", "configs/tracking/conventional.yaml"),
        ("left_topic", "/stereo/left/image_raw"), ("right_topic", "/stereo/right/image_raw"), ("reliability", "reliable"),
        ("bridge", "true"), ("bridge_config", "configs/integration/target_bridge_two_tools.yaml"),
        ("out_dir", "outputs/live/run"), ("repo_root", os.getcwd()), ("publish_overlay", "true"), ("opencv_threads", "4"),
        ("use_sim_time", "false"), ("allow_provisional_calibration", "false"), ("require_selection", "false"),
        ("learned", "false"), ("reference_geometry", ""), ("learned_python", "python3"),
        ("torch_home", "~/.cache/torch"))]

    def tracker(context):
        if not LC("tracking_config").perform(context):
            raise RuntimeError("tracking_config:=configs/tracking/<setup>.yaml is required (it names THIS camera setup's calibration)")
        learned = LC("learned").perform(context).lower() in ("true", "1")
        prefix = None
        if learned:
            prefix = (f"env TORCH_HOME={os.path.expanduser(LC('torch_home').perform(context))} "
                      f"{os.path.expanduser(LC('learned_python').perform(context))}")
        sim = LC("use_sim_time").perform(context).lower() in ("true", "1")
        return [Node(package="liver_tracking_rigid", executable="rigid_tracker", name="liver_rigid_research", output="screen",
                     prefix=prefix,
                     parameters=[{"repo_root": LC("repo_root"), "tracking_config": LC("tracking_config"),
                                  "rigid_config": LC("rigid_config"), "left_topic": LC("left_topic"), "right_topic": LC("right_topic"),
                                  "reference_geometry": LC("reference_geometry"),
                                  "reliability": LC("reliability"), "out_dir": LC("out_dir"), "publish_overlay": LC("publish_overlay"),
                                  "opencv_threads": LC("opencv_threads"), "allow_provisional_calibration": LC("allow_provisional_calibration"),
                                  "learned_reacquisition": "true" if learned else "", "use_sim_time": sim,
                                  # with require_selection the overlay also shows only the operator's selections
                                  "overlay_selected_only": LC("require_selection")}]),
                Node(package="liver_tracking_ros", executable="target_bridge", name="liver_target_bridge", output="screen",
                     condition=IfCondition(LC("bridge")),
                     parameters=[{"repo_root": LC("repo_root"), "estimator": "rigid", "tracking_config": LC("tracking_config"),
                                  "config": LC("bridge_config"), "allow_provisional_calibration": LC("allow_provisional_calibration"),
                                  "require_selection": LC("require_selection"),
                                  "out_dir": os.path.join(LC("out_dir").perform(context), "bridge"), "use_sim_time": sim}])]
    return LaunchDescription(args + [OpaqueFunction(function=tracker)])
