"""Serialize tracking events for offline JSONL recordings."""

import math


def event_record(frame, event) -> dict:
    # Nonfinite diagnostic scalars are unavailable. Invalid poses and targets come directly from the runtime.
    diagnostics = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in event.values.items()
    }
    return {
        "frame": frame,
        "stamp_s": event.stamp,
        "kind": event.kind,
        "state": event.state,
        "reference_id": event.reference_id,
        "valid": event.valid,
        "reason": event.message,
        "T_current_from_reference": None if event.T is None else event.T.tolist(),
        "targets_m": {
            name: {key: position.tolist() for key, position in target.items()}
            for name, target in event.targets.items()
        },
        "diagnostics": diagnostics,
    }
