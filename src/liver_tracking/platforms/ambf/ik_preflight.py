#!/usr/bin/env python3
"""Read-only AMBF PSM IK diagnostic. No target input, publishers or motion calls."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from liver_tracking.platforms.ambf.ambf_adapter import AmbfRobot, joint_vector, source_stamp


def inspect_pose(robot, now, max_age=0.1):
    """Audit the current measured pose using the same solver as ambf_follow."""
    pose, stamp = robot.measured()
    joints = joint_vector(robot.psm.measured_jp(), 'measured joint positions')
    joint_stamp = source_stamp(robot.psm.base)
    t = float(now())
    if not all(np.isfinite(x) for x in (t, stamp, joint_stamp)) or not all(
        0 <= t-s <= max_age for s in (stamp, joint_stamp)
    ):
        raise ValueError('AMBF feedback is stale or clocks disagree; cannot audit IK')
    lower, upper = robot.joint_limits()
    fk = robot.forward_joints(joints)
    result = dict(simulation_only=True, motion_commands_sent=0,
                  pose_stamp_s=stamp, joint_stamp_s=joint_stamp,
                  measured_pose_base=pose.tolist(), measured_joints=joints.tolist(),
                  lower_limits=lower.tolist(), upper_limits=upper.tolist(),
                  measured_joint_limit_violations=(np.flatnonzero((joints<lower)|(joints>upper))+1).tolist(),
                  measured_fk_position_error_mm=float(1000*np.linalg.norm(fk[:3,3]-pose[:3,3])),
                  measured_fk_rotation_max_error=float(np.max(np.abs(fk[:3,:3]-pose[:3,:3]))),
                  src_solver_type=type(robot.psm._kd).__name__,
                  units_per_m=robot.units_per_m, checks=[])
    robot.start_orientation = pose[:3,:3].copy()
    # These are mathematical probes only; no results are sent to the robot.
    probes = [('current_pose', np.zeros(3))]
    for i, axis in enumerate('xyz'):
        for sign in (-1,1):
            delta = np.zeros(3); delta[i] = sign*0.00003
            probes.append((f'{axis}_{sign:+d}_30um', delta))
    for label, delta in probes:
        position = pose[:3,3] + delta
        item = dict(probe=label, position_base_m=position.tolist())
        try:
            q = robot.candidate_joints(position)
            item.update(passed=True, candidate_joints=q.tolist())
        except Exception as exc:
            item.update(passed=False, reason=str(exc))
        result['checks'].append(item)
    result['all_probes_passed'] = all(x['passed'] for x in result['checks'])
    result['measured_fk_consistent'] = (result['measured_fk_position_error_mm'] <= 1.0
                                       and np.allclose(fk[:3,:3], pose[:3,:3], atol=0.02))
    result['preflight_passed'] = bool(result['all_probes_passed'] and result['measured_fk_consistent']
                                     and not result['measured_joint_limit_violations'])
    return result


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.utilities import remove_ros_args
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['psm1','psm2'], default='psm1')
    parser.add_argument('--out', type=Path, default=Path('ik_preflight.json'))
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    rclpy.init()
    node = Node('liver_ik_preflight_'+args.arm)
    try:
        robot = AmbfRobot(args.arm, None)
        now = lambda: node.get_clock().now().nanoseconds * 1e-9
        deadline = time.monotonic()+8
        while True:
            try:
                report = inspect_pose(robot, now)
                break
            except (ValueError, RuntimeError, AttributeError, TypeError, IndexError) as exc:
                if time.monotonic() >= deadline:
                    report = dict(simulation_only=True, motion_commands_sent=0, error=str(exc), all_probes_passed=False, preflight_passed=False)
                    break
                rclpy.spin_once(node, timeout_sec=0.05)
        report['arm'] = args.arm
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x') as f:
            json.dump(report,f,indent=2,allow_nan=False)
        print(json.dumps(report,indent=2,allow_nan=False))
        return 0 if report['preflight_passed'] else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
