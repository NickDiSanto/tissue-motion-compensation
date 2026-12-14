"""Settle-then-re-anchor policy for offline replay and read-only preview.

The policy is independent of ROS, hardware and motion authorization. The original
return-only quarantine releases when observations return near the last trusted
position. Fast recordings showed ~1–2 Hz oscillation (150–400 mm/s apparent
speed) followed by a new rest position 12–23 mm away, where that policy stays held.

This policy adds one more release path while quarantined: the target must come
to rest. A run of fresh, valid, distinct, sequence-intact samples must stay
within the existing stability radius for at least ``dwell_s`` and
``min_samples``, lie inside the existing workspace, and lie inside the existing
following-error bound from the measured tool. Only then is the rest position
accepted as the new discontinuity reference. The core's ordinary distinct-sample
reacquisition still has to pass before any FOLLOW command, and all core limits
(speed, step, lead, workspace, age, confidence) are unchanged.

Not covered: a tracker that locks stably onto the WRONG feature is
indistinguishable from real motion here. Integrity faults (identity, frame,
sequence reuse) still latch, and no latched fault is cleared.
"""
import numpy as np

from liver_tracking.control.offline_quarantine import QuarantineReview
from liver_tracking.control.offline_recovery import RecoveryReview


class SettleReview(QuarantineReview):
    def __init__(self, supervisor, initial, dwell_s=1.0, min_samples=8):
        super().__init__(supervisor, initial)
        if not (np.isfinite(dwell_s) and dwell_s > 0) or type(min_samples) is not int or min_samples < supervisor.s.reacquire_samples:
            raise ValueError("Invalid settle parameters")
        self.dwell_s = float(dwell_s)
        self.min_samples = min_samples
        self.settle = []  # list of accepted Target candidates in the current run
        self.reanchors = 0
        self.reanchor_events = []

    def _settle_reset(self):
        self.settle = []

    def _settle_update(self, target, measured, now, max_error, packet_count):
        sup, s = self.sup, self.sup.s
        fresh = (target is not None and target.valid and np.isfinite(target.confidence)
                 and s.min_confidence <= target.confidence <= 1 and np.isfinite(target.stamp)
                 and -s.future_tolerance <= now - target.stamp <= s.max_age
                 and target.target_id == sup.identity)
        if not fresh or packet_count > 1:
            # Any gap in evidence restarts the dwell; a stale repeat (no new
            # packet this tick) is neutral.
            if not (target is not None and packet_count == 0 and self.settle
                    and target.seq == self.settle[-1].seq):
                self._settle_reset()
            return False
        last = self.settle[-1] if self.settle else None
        if last is not None:
            if target.seq == last.seq:
                return False
            if target.seq < last.seq or target.stamp <= last.stamp or target.stamp - last.stamp > s.max_age:
                self._settle_reset()
                last = None
        p = target.position
        ok = (sup.inside(p) and sup.inside(p + sup.offset)
              and np.linalg.norm(p + sup.offset - measured) <= max_error)
        if not ok:
            self._settle_reset()
            return False
        self.settle.append(target)
        # Keep the trailing run whose samples are all mutually within radius
        # of the newest one; drop older members that moved.
        while self.settle and np.linalg.norm(self.settle[0].position - p) > s.stability_radius:
            self.settle.pop(0)
        if any(np.linalg.norm(x.position - p) > s.stability_radius for x in self.settle):
            self.settle = [target]
        span = self.settle[-1].stamp - self.settle[0].stamp
        return len(self.settle) >= self.min_samples and span >= self.dwell_s

    def step(self, target, measured, stamp, now, dt, identity, max_error, packet_count=0):
        sup = self.sup
        if sup.fault or not self.active:
            self._settle_reset()
            d = super().step(target, measured, stamp, now, dt, identity, max_error, packet_count)
            if self.active:
                self._settle_reset()
            return d
        settled = self._settle_update(target, measured, now, max_error, packet_count)
        if settled and target.seq > sup.last_seq and target.stamp > sup.last_stamp:
            # Re-reference ONLY the discontinuity check to the settled position.
            # Offset, identity, bounds and limits are unchanged; the core must
            # still collect its own distinct stable samples before FOLLOW.
            old = sup.last_position.copy()
            sup.last_position = target.position.copy()
            sup.window.clear()
            self.reanchors += 1
            self.reanchor_events.append(dict(elapsed_stamp_s=float(target.stamp),
                                             position_m=target.position.tolist(),
                                             shift_mm=float(np.linalg.norm(target.position - old) * 1000),
                                             dwell_samples=len(self.settle)))
            self.active = False
            self.recoveries += 1
            self.anchor_reviews_saved += self.review.anchor_reviews
            self.lag_ticks_saved += self.review.lag_hold_ticks
            self.review = RecoveryReview(sup, target)
            self.chain_ok = True
            self.samples.clear()
            self.last_candidate = None
            self._settle_reset()
            return self.review.step(target, measured, stamp, now, dt, identity, max_error, packet_count)
        return super().step(target, measured, stamp, now, dt, identity, max_error, packet_count)
