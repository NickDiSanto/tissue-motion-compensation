"""Identity shared by the tracker, selector, and bridge on the private ROS status channel."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SelectionRevision:
    """An atomic view of one reference generation and its selected target names.

    The generation is an opaque microsecond token, kept below 2**53 so
    PointStamped can carry it exactly. It is unrelated to image acquisition time.
    """

    generation: int
    reference_id: str | None = None
    revision: int = 0
    names: frozenset[str] = frozenset()

    @property
    def order(self) -> tuple[int, int]:
        return self.generation, self.revision

    def values(self) -> dict[str, str]:
        return {
            "selection_generation": str(self.generation),
            "selection_revision": str(self.revision),
            "selection_reference_id": self.reference_id or "",
            "selection_names": ",".join(sorted(self.names)),
        }

    @classmethod
    def from_values(cls, values: dict) -> SelectionRevision | None:
        try:
            gen = int(values["selection_generation"])
            rev = int(values["selection_revision"])
            ref = values["selection_reference_id"] or None
            names = frozenset(filter(None, values["selection_names"].split(",")))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if not 0 < gen < 2**53 or rev < 0 or (ref is None and (rev or names)):
            return None
        return cls(gen, ref, rev, names)


def validate_click(current: SelectionRevision, generation: float, request_ns: int,
                   last_request_ns: int, pixel: tuple[float, float]) -> None:
    """Check that a queued click still belongs to the worker's current reference."""
    if current.reference_id is None or generation != current.generation:
        raise ValueError("selection belongs to an obsolete or unavailable reference")
    if request_ns <= last_request_ns:
        raise ValueError("selection request arrived out of order")
    if not all(math.isfinite(value) for value in pixel):
        raise ValueError("selection needs finite reference pixel coordinates")
