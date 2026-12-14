"""Experimental recovery policy for offline ideal-servo replay only.

Not imported by the live controller. No ROS, hardware, or movement authorization.
A continuity witness is independent of workspace acceptance. It cannot clear a
latched fault or change the configured jump, workspace, or following-error limits.
"""
import numpy as np


class RecoveryReview:
    def __init__(self, supervisor, initial):
        self.sup = supervisor
        self.observed = initial
        self.chain_ok = True
        self.workspace_hold = False
        self.anchor_reviews = 0
        self.lag_hold_ticks = 0

    def step(self, target, measured, stamp, now, dt, identity, max_error,
             packet_count=0):
        sup, s = self.sup, self.sup.s
        # Replay uses identity frames and synthetic feedback only. Refuse other
        # transforms; this is not a robot adapter.
        if not np.array_equal(identity, np.eye(4)):
            raise ValueError('Recovery review requires offline identity transform')
        if sup.fault:
            return sup.step(target, measured, stamp, now, dt, identity, identity)
        old = self.observed
        fresh = (target is not None and target.valid and
                 np.isfinite(target.confidence) and s.min_confidence <= target.confidence <= 1 and
                 np.isfinite(target.stamp) and -s.future_tolerance <= now-target.stamp <= s.max_age and
                 target.target_id == sup.identity and target.frame == old.frame and
                 target.source == old.source)
        if packet_count > 1 or not fresh:
            self.chain_ok = False
        new = fresh and target.seq > old.seq and target.stamp > old.stamp
        adjacent = None
        if new:
            gap = target.stamp-old.stamp
            adjacent = float(np.linalg.norm(target.position-old.position))
            if gap > s.max_age:
                self.chain_ok = False
            if adjacent > s.jump_limit:
                self.chain_ok = False
                # Preserve true adjacent jump latches, even while in workspace HOLD.
                if gap <= s.max_age:
                    return sup.fail('target discontinuity')
            self.observed = target
        elif fresh and (target.seq != old.seq or target.stamp != old.stamp or
                        not np.array_equal(target.position, old.position)):
            self.chain_ok = False
        # Re-reference ONLY the discontinuity comparison for a witnessed chain
        # during workspace HOLD. Offset, identity, bounds, and sequence stay fixed.
        # Do not resume on this tick: ordinary distinct-sample reacquisition is
        # still enforced. Unwitnessed gaps retain the original latch behavior.
        previous = None
        if (new and self.chain_ok and self.workspace_hold and sup.state == 'HOLD'
                and sup.last_position is not None and target.seq > sup.last_seq
                and target.stamp > sup.last_stamp and adjacent <= s.jump_limit
                and sup.inside(target.position) and sup.inside(target.position+sup.offset)
                and np.linalg.norm(target.position-sup.last_position)>s.jump_limit):
            previous = sup.last_position.copy()
            sup.last_position = old.position.copy()
            sup.window.clear()
            self.anchor_reviews += 1
        seq_before = sup.last_seq
        d = sup.step(target, measured, stamp, now, dt, identity, identity)
        if previous is not None and sup.last_seq == seq_before:
            sup.last_position = previous
        if sup.last_seq != seq_before:
            self.chain_ok = True  # new accepted anchor; no earlier evidence needed
            self.workspace_hold = False
        if d.reason == 'target outside configured workspace':
            self.workspace_hold = True
        elif d.state != 'HOLD' or d.reason != 'target outside configured workspace':
            self.workspace_hold = False
        # Alternative *offline* treatment of lag: block every proposal while
        # outside the existing following-error bound. No catch-up command, no
        # change to offset, and no clearing of any actual fault. Normal core
        # reacquisition starts again once observations are in bounds.
        if d.desired is not None and np.linalg.norm(d.desired-measured)>max_error:
            self.lag_hold_ticks += 1
            d = sup.invalidate('following discrepancy: review HOLD')
        return d
