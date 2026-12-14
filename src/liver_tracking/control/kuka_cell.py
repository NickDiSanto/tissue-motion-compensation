"""Read-only shared-cell proposal check. No robot or safety I/O is provided."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from liver_tracking.control.robot_safety import Verdict


@dataclass(frozen=True)
class CellConfiguration:
    model: str
    controller: str
    safety_config_id: str
    tool_id: str
    clock_id: str
    max_age_s: float
    registration_margin_m: float


@dataclass(frozen=True)
class CellObservation:
    model: str
    controller: str
    safety_config_id: str
    tool_id: str
    clock_id: str
    acquired_s: float
    guard_closed: bool
    estop_clear: bool
    safety_link_ok: bool
    protective_stop_clear: bool
    space_monitor_ok: bool
    speed_monitor_ok: bool
    # All three bounds include every relevant link and tool. The two travel
    # bounds include reaction and braking from this common source snapshot.
    separation_lower_m: float
    kuka_stopping_travel_upper_m: float
    psm_stopping_travel_upper_m: float


def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


class KukaCellMonitor:
    """Latch a rejected shared-cell proposal for the duration of this run."""

    def __init__(self, configuration):
        self.configuration = configuration
        self.fault = None
        self.last_stamp = None
        self.last_observation = None
        self.last_now = None

    def deny(self, reason):
        self.fault = self.fault or reason
        return Verdict(False, self.fault)

    def evaluate(self, observation, now_s):
        if self.fault:
            return Verdict(False, self.fault)
        cfg = self.configuration
        if not isinstance(cfg, CellConfiguration):
            return self.deny("KUKA_CELL_CONFIGURATION_UNKNOWN")
        identity = ("model", "controller", "safety_config_id", "tool_id", "clock_id")
        if any(
            not isinstance(getattr(cfg, key), str) or not getattr(cfg, key).strip()
            for key in identity
        ):
            return self.deny("KUKA_CELL_CONFIGURATION_UNKNOWN")
        if (
            not finite_number(cfg.max_age_s)
            or cfg.max_age_s <= 0
            or not finite_number(cfg.registration_margin_m)
            or cfg.registration_margin_m <= 0
        ):
            return self.deny("KUKA_CELL_CONFIGURATION_INVALID")
        if not isinstance(observation, CellObservation):
            return self.deny("KUKA_STATUS_MISSING")
        if any(getattr(observation, key) != getattr(cfg, key) for key in identity):
            return self.deny("KUKA_CELL_CONFIGURATION_MISMATCH")
        stamp = observation.acquired_s
        if (
            not finite_number(now_s)
            or not finite_number(stamp)
            or not 0 <= now_s - stamp <= cfg.max_age_s
            or (self.last_now is not None and now_s < self.last_now)
            or (self.last_stamp is not None and stamp < self.last_stamp)
        ):
            return self.deny("KUKA_STATUS_TIME_INVALID")
        if self.last_stamp == stamp and observation != self.last_observation:
            return self.deny("KUKA_STATUS_CHANGED_AT_SAME_STAMP")
        for field, reason in (
            ("estop_clear", "KUKA_ESTOP_OR_UNKNOWN"),
            ("guard_closed", "KUKA_GUARD_OR_UNKNOWN"),
            ("safety_link_ok", "KUKA_SAFETY_LINK_OR_UNKNOWN"),
            ("protective_stop_clear", "KUKA_PROTECTIVE_STOP_OR_UNKNOWN"),
            ("space_monitor_ok", "KUKA_SPACE_MONITOR_OR_UNKNOWN"),
            ("speed_monitor_ok", "KUKA_SPEED_MONITOR_OR_UNKNOWN"),
        ):
            if getattr(observation, field) is not True:
                return self.deny(reason)
        travel = (
            observation.kuka_stopping_travel_upper_m,
            observation.psm_stopping_travel_upper_m,
        )
        separation = observation.separation_lower_m
        if not finite_number(separation) or any(
            not finite_number(v) or v < 0 for v in travel
        ):
            return self.deny("CELL_STOPPING_EVIDENCE_UNKNOWN")
        if separation <= sum(travel) + cfg.registration_margin_m:
            return self.deny("CELL_SEPARATION_INSUFFICIENT")
        self.last_stamp, self.last_observation, self.last_now = (
            stamp,
            observation,
            now_s,
        )
        return Verdict(True, "OFFLINE_CELL_CHECK_PASSED")
