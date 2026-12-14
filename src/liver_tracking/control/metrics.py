"""Summarize distinct accepted sensor acquisitions at the controller."""

import numpy as np


class RunMetrics:
    def __init__(self):
        self.last_sequence = -1
        self.ages_ms = []
        self.hold_started = None
        self.hold_durations = []
        self.follow_seen = False

    def record(self, accepted_packet, decision, now, elapsed):
        # last_packet advances only when the supervisor accepts a new acquisition.
        if accepted_packet is not None and accepted_packet.seq > self.last_sequence:
            self.ages_ms.append(1000 * (now - accepted_packet.stamp))
            self.last_sequence = accepted_packet.seq
        if decision.state == "FOLLOW":
            if self.hold_started is not None:
                self.hold_durations.append(elapsed - self.hold_started)
                self.hold_started = None
            self.follow_seen = True
        elif self.follow_seen and self.hold_started is None:
            self.hold_started = elapsed

    def summary(self, elapsed):
        return {
            "observed_duration_s": elapsed,
            "distinct_valid_targets": len(self.ages_ms),
            "valid_target_updates_per_s": len(self.ages_ms) / elapsed
            if elapsed > 0
            else None,
            "acquisition_to_first_accept_p95_ms": (
                float(np.percentile(self.ages_ms, 95)) if self.ages_ms else None
            ),
            "completed_hold_to_follow_s": self.hold_durations,
            "hold_still_active_at_end": self.hold_started is not None,
        }
