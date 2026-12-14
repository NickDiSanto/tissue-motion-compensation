"""Two-arm coordination rules. Platform-independent; no robot I/O.

Each arm keeps its own Supervisor, target stream, offset and limits. This module
only decides whether a proposed per-arm decision may stand, and it can only
withhold motion (substitute a HOLD); it never creates or enlarges a command.

Rules, applied every control tick to both arms together:
  1. Fault coupling: if either arm is latched in FAULT, the other arm HOLDs for
     the rest of the run (latched here too; clears only on restart).
  2. Separation: the two commanded (or, if not moving, measured) tool points,
     expressed in ONE common frame, must stay at least ``min_separation_m``
     apart. If a proposal would violate this, every arm that proposed motion
     HOLDs on that tick.
  3. Optional lockstep: if ``require_both_following`` is set, neither arm moves
     unless both are in FOLLOW on that tick.

Point separation between tool tips is a placeholder. It does not cover shafts,
links, the RCM, or the KUKA, and the default value is not a validated
clearance; the group must replace it with registered link geometry.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DualArmCoordinator:
    min_separation_m: float = 0.010
    require_both_following: bool = False
    latched_reason: str = None
    separation_holds: int = 0
    coupled_holds: int = 0
    lockstep_holds: int = 0
    min_separation_seen_m: float = float("inf")
    log: list = field(default_factory=list)

    def __post_init__(self):
        if not (np.isfinite(self.min_separation_m) and self.min_separation_m > 0):
            raise ValueError("min_separation_m must be positive and finite")

    @staticmethod
    def _point(step):
        d = step["decision"]
        return np.asarray(d.command if d.command is not None else step["tool"], float)

    def arbitrate(self, a, b):
        """a, b: per-arm tick dicts with decision, tool, hold. Returns overrides.

        A tick dict may be None (arm not initialized yet); that arm cannot move
        and the other arm is held, since no common state is available.
        """
        out = [None, None]
        steps = [a, b]
        # Not yet initialized arm: hold the other; nothing to compare against.
        if a is None or b is None:
            for i, s in enumerate(steps):
                if s is not None and s["decision"].command is not None:
                    out[i] = s["hold"]("partner arm not initialized: coordinated hold")
                    self.coupled_holds += 1
            return out
        states = [s["decision"].state for s in steps]
        if self.latched_reason is None and "FAULT" in states:
            arm = states.index("FAULT")
            self.latched_reason = f"partner arm {('A', 'B')[arm]} FAULT: coordinated hold"
            self.log.append(dict(now=a["now"], event=self.latched_reason))
        if self.latched_reason is not None:
            for i, s in enumerate(steps):
                if s["decision"].state != "FAULT":
                    out[i] = s["hold"](self.latched_reason)
                    self.coupled_holds += 1
            return out
        moving = [s["decision"].command is not None for s in steps]
        if self.require_both_following and any(moving) and not all(st == "FOLLOW" for st in states):
            for i, s in enumerate(steps):
                if moving[i]:
                    out[i] = s["hold"]("lockstep: partner arm not following")
                    self.lockstep_holds += 1
            return out
        pa, pb = self._point(a), self._point(b)
        sep = float(np.linalg.norm(pa - pb))
        self.min_separation_seen_m = min(self.min_separation_seen_m, sep)
        if sep < self.min_separation_m and any(moving):
            for i, s in enumerate(steps):
                if moving[i]:
                    out[i] = s["hold"]("tool separation below configured minimum: coordinated hold")
                    self.separation_holds += 1
            self.log.append(dict(now=a["now"], event="separation", separation_mm=sep * 1000))
        return out
