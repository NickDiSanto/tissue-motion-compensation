"""Replay a recorded stereo session through the rigid tracker.

Supply tracking_config with the recording and calibration, and choose start_frame
at the start of a still interval. The default profile is conventional. The
primary learned profile requires learned:=true and
rigid_config:=configs/tracking/learned.yaml. See docs/platforms.md for the learned
interpreter and weights. The optional fault injector can interrupt recorded input.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def generate_launch_description():
    args = [DeclareLaunchArgument(n, default_value=d) for n, d in (
        ("tracking_config", ""), ("rigid_config", "configs/tracking/conventional.yaml"),
        ("rate", "1.0"), ("start_frame", "20"), ("stop_frame", "-1"), ("pose_rate_hz", "0"), ("out_dir", "outputs/rigid_ros/run"),
        ("repo_root", os.getcwd()), ("allow_provisional_calibration", "false"), ("publish_overlay", "false"),
        ("opencv_threads", "4"), ("queue_size", "6"), ("faults", "false"),
        ("fault_gap_start_s", "-1.0"), ("fault_gap_s", "0.0"), ("fault_drop_right_prob", "0.0"), ("fault_drop_left_prob", "0.0"),
        ("fault_duplicate_every", "0"), ("fault_swap_every", "0"), ("fault_stop_after_s", "-1.0"),
        ("learned", "false"), ("learned_python", "python3"),
        ("torch_home", "~/.cache/torch"), ("learned_preload", ""))]
    raw = {"left_topic": "/stereo/left/image_raw", "right_topic": "/stereo/right/image_raw"}
    faulty = {"left_topic": "/liver_rigid_research/in/left", "right_topic": "/liver_rigid_research/in/right"}
    def tracker(context):
        topics = faulty if LC("faults").perform(context).lower() == "true" else raw
        learned = LC("learned").perform(context).lower() in ("true", "1")
        prefix = None
        if learned:
            home = os.path.expanduser(LC("torch_home").perform(context))
            pre = LC("learned_preload").perform(context)
            prefix = (f"env {'LD_PRELOAD=' + pre + ' ' if pre else ''}TORCH_HOME={home} "
                      f"{os.path.expanduser(LC('learned_python').perform(context))}")
        return [Node(package="liver_tracking_rigid", executable="rigid_tracker", name="liver_rigid_research", output="screen",
                     prefix=prefix,
                     parameters=[{"repo_root": LC("repo_root"), "tracking_config": LC("tracking_config"), **topics,
                                  "rigid_config": LC("rigid_config"), "pose_rate_hz": LC("pose_rate_hz"), "out_dir": LC("out_dir"),
                                  "allow_provisional_calibration": LC("allow_provisional_calibration"),
                                  "publish_overlay": LC("publish_overlay"), "opencv_threads": LC("opencv_threads"),
                                  "queue_size": LC("queue_size"), "learned_reacquisition": "true" if learned else ""}])]
    replay = Node(package="liver_tracking_ros", executable="stereo_replay", name="stereo_replay", output="screen",
                  parameters=[{"repo_root": LC("repo_root"), "config": LC("tracking_config"), **raw, "rate": LC("rate"),
                               "start_frame": LC("start_frame"), "stop_frame": LC("stop_frame"), "reliability": "reliable"}])
    injector = Node(package="liver_tracking_rigid", executable="fault_injector", name="rigid_fault_injector", output="screen",
                    condition=IfCondition(LC("faults")),
                    parameters=[{"gap_start_s": LC("fault_gap_start_s"), "gap_s": LC("fault_gap_s"),
                                 "drop_right_prob": LC("fault_drop_right_prob"), "drop_left_prob": LC("fault_drop_left_prob"),
                                 "duplicate_every": LC("fault_duplicate_every"), "swap_every": LC("fault_swap_every"),
                                 "stop_after_s": LC("fault_stop_after_s")}])
    return LaunchDescription(args + [
        replay, injector, OpaqueFunction(function=tracker),
        # stop everything a few seconds after the replay has ended
        RegisterEventHandler(OnProcessExit(target_action=replay, on_exit=[EmitEvent(event=Shutdown(reason="replay finished"))])),
    ])
