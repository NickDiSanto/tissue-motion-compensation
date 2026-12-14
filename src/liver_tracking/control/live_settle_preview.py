"""Opt-in settle policy for read-only AMBF preview, not an execution gate.

Normalize vision packets into the measured arm base before calling the existing
replay policy. Raw identity/frame/source/sequence integrity is checked first.
No robot API, command transport or movement authorization lives here.
"""
from dataclasses import replace
import numpy as np
from liver_tracking.control.core import rigid, transform, xyz
from liver_tracking.control.offline_settle import SettleReview


class LiveSettlePreview:
    def __init__(self, sup, initial, initial_base, dwell_s=1.0, min_samples=8):
        self.sup = sup
        self.raw = initial
        self.initial_frame = initial.frame
        self.initial_source = initial.source
        self.base_frame = 'settle_preview_base'
        self.canonical = replace(initial, position=xyz(initial_base).copy(), frame=self.base_frame)
        sup.last_packet = self.canonical
        self.policy = SettleReview(sup, self.canonical, dwell_s, min_samples)
        self.eye = np.eye(4)

    def interrupt(self, reason):
        self.policy.chain_ok = False
        self.policy.review.chain_ok = False
        self.policy.samples.clear()
        self.policy._settle_reset()
        return self.sup.invalidate(reason)

    def step(self, raw, tool, pose_stamp, now, dt, world_from_input, base_from_world, packet_count, max_error):
        sup, s = self.sup, self.sup.s
        if sup.fault:
            return sup.fail(sup.fault)
        try:
            tool = xyz(tool)
            rigid(base_from_world)
        except (TypeError, ValueError):
            return sup.fail('invalid robot pose or base transform')
        if not np.isfinite(now) or not np.isfinite(dt) or not 0 < dt <= 0.05:
            return self.interrupt('invalid control timestep')
        if not np.isfinite(pose_stamp) or not -s.future_tolerance <= now-pose_stamp <= s.max_pose_age:
            return self.interrupt('stale tool measurement')
        if not sup.inside(tool):
            return sup.fail('tool outside configured workspace')
        if raw is None:
            return self.interrupt('no target')
        if raw.target_id != sup.identity or raw.frame != self.initial_frame or raw.source != self.initial_source:
            return sup.fail('target identity or frame/source changed; restart/reselect required')
        old = self.raw
        if raw.seq < old.seq or raw.stamp < old.stamp:
            return self.interrupt('out-of-order target')
        if raw.seq == old.seq:
            if (raw.stamp != old.stamp or raw.valid != old.valid or raw.confidence != old.confidence
                    or not np.array_equal(raw.position, old.position)):
                return sup.fail('sequence reused with modified data')
        elif raw.stamp <= old.stamp:
            return self.interrupt('repeated acquisition timestamp')
        # Missing callbacks or source sequence gaps cannot be continuity evidence.
        if raw.seq > old.seq + 1:
            packet_count = max(2, packet_count)
        fresh = (raw.valid and np.isfinite(raw.confidence) and s.min_confidence <= raw.confidence <= 1
                 and np.isfinite(raw.stamp) and -s.future_tolerance <= now-raw.stamp <= s.max_age)
        if not fresh:
            self.raw = raw
            return self.interrupt('invalid/low confidence or stale/future target')
        try:
            pos = transform(base_from_world, transform(world_from_input, raw.position))
        except (ValueError, TypeError):
            return sup.fail('invalid/missing target transform')
        if raw.seq != old.seq:
            self.canonical = replace(raw, position=pos.copy(), frame=self.base_frame)
        elif self.canonical.seq != raw.seq:
            self.canonical = replace(raw, position=pos.copy(), frame=self.base_frame)
        elif not np.allclose(pos, self.canonical.position, atol=1e-7, rtol=0):
            return self.interrupt('base transform changed for repeated observation')
        self.raw = raw
        if packet_count > 1:
            self.policy.chain_ok = False
            self.policy.review.chain_ok = False
            self.policy.samples.clear()
            self.policy._settle_reset()
        return self.policy.step(self.canonical, tool, pose_stamp, now, dt, self.eye, max_error, packet_count)
