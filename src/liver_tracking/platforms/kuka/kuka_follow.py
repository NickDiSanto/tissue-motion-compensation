#!/usr/bin/env python3
"""Read-only KUKA ROS 2 preview (Blaine Swieder).
Read-only integration / diagnostic preview. No physical actuation or IK.

Place beside ambf_follow.py in Dec 7 Update/controller, with the Med14 patch.
Generate a configuration template: python kuka_follow.py --write-template kuka_lab.json
Have the integration owner fill ALL null fields with reviewed lab values.
Run in the sourced ROS 2 environment: python kuka_follow.py --config kuka_lab.json
Only one producer may own /liver_control/displacement; stop the AMBF producer.

Input: std_msgs/msg/String JSON from Nick (liver_target/v1), and a configurable
ROS 2 String topic from Lowell containing a normalized measured-state snapshot
(kuka_med_state/v1). See state contract below. Both acquisition clocks must be
reviewed and shared with the node's ROS clock. No fabricated status or feedback.

Output: /liver_control/displacement retains liver_displacement/v1, with the
configured KUKA base frame, invalid/zero until independent IK is available.
/liver_control/kuka_preview is a DIFFERENT, diagnostic-only schema carrying the
bounded measured-relative candidate when controller and cell checks permit.
Never connect the preview to a motion consumer. Full joint-space safety gate
and physical execution are not implemented here; no motion is authorized.
"""
import argparse
import json
import math
import time
import uuid
from dataclasses import fields
from pathlib import Path

import numpy as np

from liver_tracking.control.core import Decision, Settings, Supervisor, Target, rigid, transform
from liver_tracking.control.displacement import displacement_message, TOPIC
from liver_tracking.control.preview_init import initialize_target
from liver_tracking.control.live_settle_preview import LiveSettlePreview
from liver_tracking.platforms.kuka.kuka_adapter import KukaProfile
from liver_tracking.control.kuka_cell import CellConfiguration, CellObservation, KukaCellMonitor
from liver_tracking.platforms.kuka.kuka_med_adapter import MODEL, CONTROLLER, Med14Profile, Med14PreviewAdapter

PREVIEW_TOPIC = '/liver_control/kuka_preview'
EYE = np.eye(4)

# Required state JSON: schema='kuka_med_state/v1', model, controller,
# tool_or_mount_id, clock_id, acquired_s (source acquisition, seconds),
# base_frame, position_units='m', joint_units='rad', joint_names=['A1',...,'A7'],
# joint_position_rad (seven values), flange_in_base_m (4x4, not TCP),
# cell (object with every CellObservation dataclass field, including the same
# acquired_s and independently measured interlock/stopping evidence).
# A bare PoseStamped or JointState does NOT satisfy the existing safety adapter.
# The driver owner must map the actual installed driver into this contract.


def template():
    settings = {f.name: None for f in fields(Settings)}
    return dict(feedback_topic=None, target_topic='/liver_tracking/target',
                camera_frame=None, base_frame=None, clock_id=None,
                interface=None, tool_id=None, safety_config_id=None,
                limits_source=None, calibration_reference=None,
                calibration_confirmed=False, camera_to_base_m=None,
                flange_from_tool_m=None, joint_lower_rad=None, joint_upper_rad=None,
                max_state_age_s=None, registration_margin_m=None,
                control_hz=None, max_initial_offset_m=None,
                max_allowed_tracking_error_m=None, policy='original',
                settings=settings)


def positive(v, name):
    if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
        raise ValueError('reviewed positive value required: ' + name)
    return float(v)


def required_text(c, key):
    v = c.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError('required lab setting: ' + key)
    return v


def parse_state(data):
    s = json.loads(data)
    if not isinstance(s, dict) or s.get('schema') != 'kuka_med_state/v1':
        raise ValueError('expected kuka_med_state/v1 measured feedback')
    s['cell'] = CellObservation(**s['cell'])
    return s


class PreviewPipeline:
    """Pure controller pipeline; ROS transport lives only in main()."""
    def __init__(self, c):
        self.c = c
        for k in ('feedback_topic', 'target_topic', 'camera_frame', 'base_frame',
                  'clock_id', 'interface', 'tool_id', 'safety_config_id',
                  'limits_source', 'calibration_reference'):
            required_text(c, k)
        if c['feedback_topic'] == c['target_topic'] or any(c[k] in (TOPIC, PREVIEW_TOPIC) for k in ('feedback_topic','target_topic')):
            raise ValueError('input and output topics must be distinct')
        if c.get('calibration_confirmed') is not True:
            raise ValueError('reviewed camera/base and flange/tool calibration required')
        self.base_from_camera = rigid(c['camera_to_base_m']).copy()
        flange_from_tool = rigid(c['flange_from_tool_m']).copy()
        self.hz = positive(c['control_hz'], 'control_hz')
        if not 20 < self.hz <= 200:
            raise ValueError('control_hz must be in (20, 200] for existing dt bound')
        self.max_offset = positive(c['max_initial_offset_m'], 'max_initial_offset_m')
        self.max_error = positive(c['max_allowed_tracking_error_m'], 'max_allowed_tracking_error_m')
        if c['policy'] not in ('original', 'settle'):
            raise ValueError('policy must be original or settle')
        if set(c['settings']) != {f.name for f in fields(Settings)} or any(v is None for v in c['settings'].values()):
            raise ValueError('explicit reviewed controller settings required, including absolute workspace')
        self.settings = Settings(**c['settings'])
        self.settings.check()
        age = positive(c['max_state_age_s'], 'max_state_age_s')
        margin = positive(c['registration_margin_m'], 'registration_margin_m')
        # The KUKA base is the reference world for this runner, by definition.
        profile = KukaProfile('tool_arm', MODEL, CONTROLLER, c['interface'], c['tool_id'],
                              c['clock_id'], age, EYE, flange_from_tool)
        med = Med14Profile(profile, c['base_frame'], c['joint_lower_rad'],
                           c['joint_upper_rad'], c['limits_source'])
        cell = CellConfiguration(MODEL, CONTROLLER, c['safety_config_id'], c['tool_id'],
                                 c['clock_id'], age, margin)
        self.feedback = None
        self.target = None
        self.now = 0.0
        self.target_count = 0
        self.target_error = None
        self.state_error = None
        self.last_tick = None
        self.sup = None
        self.recovery = None
        self.run_id = uuid.uuid4().hex
        self.seq = 0
        self.adapter = Med14PreviewAdapter(med, KukaCellMonitor(cell),
                                           lambda: self.feedback, lambda: self.now)

    def receive_state(self, data):
        try:
            self.feedback = parse_state(data)
        except Exception as e:
            self.feedback = None
            self.state_error = 'malformed feedback: ' + str(e)
            # Do not silently clear a received malformed safety snapshot.
            self.adapter.fault = self.adapter.fault or self.state_error

    def receive_target(self, data):
        self.target_count += 1
        try:
            t = Target.from_json(data)
            if t.source != 'vision' or t.frame != self.c['camera_frame']:
                raise ValueError('unexpected target frame or source')
            self.target = t
        except Exception as e:
            self.target = None
            self.target_error = str(e)

    def interrupt(self, why):
        if self.sup is None:
            return Decision('HOLD', why)
        return self.recovery.interrupt(why) if self.recovery else self.sup.invalidate(why)

    def tick(self, now, dt):
        self.now = now
        tool = None
        stamp = float('nan')
        target_count, self.target_count = self.target_count, 0
        error, self.target_error = self.target_error, None
        preview = None
        try:
            if self.last_tick is not None and now <= self.last_tick:
                raise ValueError('ROS clock stopped or reversed')
            self.last_tick = now
            if not math.isfinite(now) or now <= 0 or not math.isfinite(dt) or not 0 < dt <= .05:
                d = self.interrupt('invalid control clock/timestep')
            elif self.adapter.fault:
                raise ValueError(self.adapter.fault)
            elif self.feedback is None:
                d = self.interrupt('waiting for measured KUKA feedback')
            else:
                measured, stamp = self.adapter.measured()
                tool = measured[:3, 3]
                if error:
                    d = self.interrupt('malformed target: ' + error)
                elif self.sup is None:
                    try:
                        p, offset = initialize_target(self.target, tool, stamp, now,
                                                      self.base_from_camera, EYE,
                                                      self.settings, self.max_offset)
                    except ValueError as e:
                        d = self.interrupt(str(e))
                    else:
                        self.sup = Supervisor(self.settings, offset)
                        if not self.sup.inside(tool) or not self.sup.inside(p):
                            d = self.sup.fail('initial pose/target outside reviewed workspace')
                        else:
                            self.sup.identity = self.target.target_id
                            self.sup.last_seq = self.target.seq
                            self.sup.last_stamp = self.target.stamp
                            self.sup.last_position = p.copy()
                            self.sup.last_packet = self.target
                            self.sup.window.append(p.copy())
                            if self.c['policy'] == 'settle':
                                self.recovery = LiveSettlePreview(self.sup, self.target, p)
                            d = Decision('REACQUIRE', 'initial measured offset preserved')
                elif self.recovery:
                    d = self.recovery.step(self.target, tool, stamp, now, dt,
                                           self.base_from_camera, EYE, target_count, self.max_error)
                else:
                    d = self.sup.step(self.target, tool, stamp, now, dt, self.base_from_camera, EYE)
                    if d.desired is not None and np.linalg.norm(d.desired-tool) > self.max_error:
                        d = self.sup.fail('following discrepancy exceeds configured bound')
                if d.state == 'FOLLOW' and d.command is not None:
                    # Existing adapter rechecks the measured evidence, then emits
                    # log-only pose data. Never impersonate a successful IK check.
                    self.adapter.propose(d.command, measured[:3,:3])
                    # Same measured-relative clipping as displacement.py, for
                    # a distinct diagnostic schema, never a valid v1 action.
                    delta = np.asarray(d.command) - tool
                    n = float(np.linalg.norm(delta))
                    s = self.settings
                    expiry = min(now + .05, stamp + s.max_pose_age,
                                 stamp + self.adapter.profile.max_state_age_s,
                                 self.target.stamp + s.max_age)
                    if (expiry > now and n <= s.max_lead + 1e-12
                            and self.sup.inside(tool) and self.sup.inside(d.command)):
                        delta *= min(1., min(s.max_step, s.max_speed*dt)/n) if n else 0.
                        preview = dict(reference_position_m=tool.tolist(),
                                       displacement_m=delta.tolist(),
                                       proposed_position_m=(tool+delta).tolist(),
                                       expires_at_s=float(expiry), pose_stamp_s=float(stamp))
                    else:
                        d = self.interrupt('diagnostic displacement evidence invalid')
        except Exception as e:
            self.adapter.fault = self.adapter.fault or str(e)
            d = self.sup.fail(self.adapter.fault) if self.sup else Decision('FAULT', self.adapter.fault)
            preview = None
        # The existing v1 contract requires successful candidate IK. No KUKA IK
        # provider exists in this preview, so the command topic is deliberately invalid.
        msg = displacement_message(d, tool, stamp, now, dt, self.settings,
                                   'kuka', self.run_id, self.seq, self.target,
                                   'KUKA_IK_NOT_VERIFIED')
        msg['frame_id'] = self.c['base_frame']
        msg['preview_only'] = True
        msg['valid_for_execution'] = False
        msg['full_joint_safety_verified'] = False
        diagnostic = dict(schema='kuka_displacement_preview/v1', frame_id=self.c['base_frame'],
                          units='m', run_id=self.run_id, seq=self.seq, stamp_s=float(now),
                          state=d.state, reason=d.reason, preview_available=preview is not None,
                          motion_authorized=False, valid_for_execution=False,
                          ik_validated=False, full_joint_safety_verified=False,
                          reference_position_m=None, displacement_m=[0.,0.,0.],
                          proposed_position_m=None, expires_at_s=None, pose_stamp_s=None)
        if preview:
            diagnostic.update(preview)
        self.seq += 1
        return msg, diagnostic


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--config', type=Path)
    g.add_argument('--write-template', type=Path)
    args = ap.parse_args()
    if args.write_template:
        with args.write_template.open('x') as f:
            json.dump(template(), f, indent=2)
        print('Template written. Fill with reviewed lab data before running.')
        return
    pipe = PreviewPipeline(json.loads(args.config.read_text()))
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String

    rclpy.init()
    node = Node('kuka_follow_preview')
    # Best-effort input accepts both best-effort and reliable publishers.
    input_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                           durability=DurabilityPolicy.VOLATILE)
    node.create_subscription(String, pipe.c['feedback_topic'],
                             lambda m: pipe.receive_state(m.data), input_qos)
    node.create_subscription(String, pipe.c['target_topic'],
                             lambda m: pipe.receive_target(m.data), input_qos)
    pub = node.create_publisher(String, TOPIC, 1)
    diag = node.create_publisher(String, PREVIEW_TOPIC, 1)
    last = time.monotonic()

    def tick():
        nonlocal last
        current = time.monotonic()
        dt, last = current-last, current
        now = node.get_clock().now().nanoseconds * 1e-9
        msg, preview = pipe.tick(now, dt)
        pub.publish(String(data=json.dumps(msg, allow_nan=False)))
        diag.publish(String(data=json.dumps(preview, allow_nan=False)))

    node.create_timer(1./pipe.hz, tick)
    node.get_logger().info('Read-only KUKA preview; displacement v1 remains invalid. No actuation.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
