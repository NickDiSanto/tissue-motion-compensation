"""Counterfactual replay of suspect-observation quarantine, never live control.

Only synthetic identity-frame replay. A discontinuous observation is withheld
from the core; no latched fault is cleared. Resume eligibility requires a return
near the last accepted position, a distinct stable sample window, and the original
workspace/following-error checks. No re-anchoring to a displaced cluster, timeout
reset, hardware transport, or motion authorization is provided.
"""
from collections import deque
import numpy as np
from liver_tracking.control.offline_recovery import RecoveryReview


class QuarantineReview:
    def __init__(self, supervisor, initial):
        self.sup = supervisor
        self.review = RecoveryReview(supervisor, initial)
        self.anchor_reviews_saved = 0
        self.lag_ticks_saved = 0
        self.chain_ok = True
        self.active = False
        self.anchor = None
        self.samples = deque(maxlen=supervisor.s.reacquire_samples)
        self.last_candidate = None
        self.entries = self.ticks = self.recoveries = 0

    @property
    def anchor_reviews(self):
        return self.anchor_reviews_saved + self.review.anchor_reviews

    @property
    def lag_hold_ticks(self):
        return self.lag_ticks_saved + self.review.lag_hold_ticks

    def step(self, target, measured, stamp, now, dt, identity, max_error, packet_count=0):
        sup, s = self.sup, self.sup.s
        if not np.array_equal(identity, np.eye(4)):
            raise ValueError('Quarantine review requires offline identity transform')
        if sup.fault:
            return sup.step(target, measured, stamp, now, dt, identity, identity)
        old = self.review.observed
        if target is not None and (target.target_id != sup.identity or target.frame != old.frame or target.source != old.source):
            return sup.fail('target identity or frame/source changed; restart/reselect required')
        if target is not None and sup.last_packet is not None and target.seq == sup.last_seq and target.valid:
            if target.stamp != sup.last_stamp or not np.array_equal(target.position, sup.last_packet.position):
                return sup.fail('sequence reused with modified data')
        if target is not None and self.last_candidate is not None and target.seq == self.last_candidate.seq and target.valid:
            if target.stamp != self.last_candidate.stamp or not np.array_equal(target.position, self.last_candidate.position):
                return sup.fail('quarantine sequence reused with modified data')
        fresh = (target is not None and target.valid and np.isfinite(target.confidence)
                 and s.min_confidence <= target.confidence <= 1 and np.isfinite(target.stamp)
                 and -s.future_tolerance <= now-target.stamp <= s.max_age)
        if not self.chain_ok:
            self.review.chain_ok = False
        new = fresh and target.seq > old.seq and target.stamp > old.stamp
        if new and not self.active:
            adjacent = np.linalg.norm(target.position-old.position)
            gap = target.stamp-old.stamp
            in_workspace = sup.inside(target.position) and sup.inside(target.position+sup.offset)
            accepted_jump = np.linalg.norm(target.position-sup.last_position) > s.jump_limit
            witnessed = (self.review.chain_ok and packet_count <= 1 and self.review.workspace_hold
                         and sup.state == 'HOLD' and gap <= s.max_age and adjacent <= s.jump_limit)
            # Treat suspect input as unavailable in this offline comparison. A
            # witnessed workspace excursion still uses the V9 policy unchanged.
            if adjacent > s.jump_limit or (in_workspace and accepted_jump and not witnessed):
                self.active = True
                self.anchor = sup.last_position.copy()
                self.entries += 1
                self.samples.clear()
                self.last_candidate = None
        if not self.active:
            return self.review.step(target, measured, stamp, now, dt, identity, max_error, packet_count)
        self.ticks += 1
        eligible = (fresh and target.seq > sup.last_seq and target.stamp > sup.last_stamp
                    and packet_count <= 1 and sup.inside(target.position)
                    and sup.inside(target.position+sup.offset)
                    and np.linalg.norm(target.position-self.anchor) <= s.jump_limit
                    and np.linalg.norm(target.position+sup.offset-measured) <= max_error)
        if not eligible:
            self.samples.clear()
        elif self.last_candidate is None or target.seq > self.last_candidate.seq:
            if self.last_candidate is not None and (target.stamp <= self.last_candidate.stamp or target.stamp-self.last_candidate.stamp > s.max_age):
                self.samples.clear()
            self.samples.append(target.position.copy())
            self.last_candidate = target
        elif target.seq < self.last_candidate.seq:
            self.samples.clear()
        if (eligible and len(self.samples) == s.reacquire_samples
                and max(np.linalg.norm(p-self.samples[-1]) for p in self.samples) <= s.stability_radius):
            # Clear only this input quarantine, never Supervisor.fault. The
            # original core still requires its own new-sample acquisition.
            self.active = False
            self.recoveries += 1
            self.anchor_reviews_saved += self.review.anchor_reviews
            self.lag_ticks_saved += self.review.lag_hold_ticks
            self.review = RecoveryReview(sup, target)
            self.chain_ok = True
            self.samples.clear()
            self.last_candidate = None
            return self.review.step(target, measured, stamp, now, dt, identity, max_error, packet_count)
        return sup.invalidate('untrusted discontinuity: offline quarantine; no motion')
