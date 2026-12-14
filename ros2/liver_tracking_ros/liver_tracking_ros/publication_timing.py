"""Optional publisher-side measurement from the image header to the publish call."""

import csv
from pathlib import Path

import numpy as np


class PublicationLog:
    fields = (
        "seq",
        "target_id",
        "frame_id",
        "valid",
        "confidence",
        "clock_id",
        "acquired_ns",
        "before_publish_ns",
        "after_publish_ns",
    )

    def __init__(self, path, clock_id):
        if not isinstance(clock_id, str) or not clock_id.strip():
            raise ValueError(
                "Identify the verified common acquisition and publisher clock."
            )
        self.clock_id = clock_id
        # The tracker owns this stream for the run and closes it during shutdown.
        self.stream = Path(path).open("x", newline="", encoding="utf-8")  # noqa: SIM115
        self.writer = csv.DictWriter(self.stream, fieldnames=self.fields)
        self.writer.writeheader()

    def append(self, packet, before_ns, after_ns):
        stamp = packet["stamp"]
        self.writer.writerow(
            {
                "seq": packet["seq"],
                "target_id": packet["target_id"],
                "frame_id": packet["frame_id"],
                "valid": int(packet["valid"]),
                "confidence": packet["confidence"],
                "clock_id": self.clock_id,
                "acquired_ns": stamp["sec"] * 1_000_000_000 + stamp["nanosec"],
                "before_publish_ns": before_ns,
                "after_publish_ns": after_ns,
            }
        )
        self.stream.flush()

    def close(self):
        self.stream.close()


def summarize_publication(path, minimum_confidence):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No publication observations.")
    identity = {(r["clock_id"], r["target_id"], r["frame_id"]) for r in rows}
    if len(identity) != 1 or not all(next(iter(identity))):
        raise ValueError(
            "Expected one identified clock, target and frame in the timing run."
        )
    last_seq, last_after, last_acquisition = -1, -1, -1
    begin, end, valid_in_window, valid_before, valid_after = None, None, 0, [], []
    for r in rows:
        seq = int(r["seq"])
        acquired, before, after = [
            int(r[k]) for k in ("acquired_ns", "before_publish_ns", "after_publish_ns")
        ]
        confidence = float(r["confidence"])
        if (
            not 0 < acquired <= before <= after
            or before < last_after
            or (last_seq >= 0 and seq != last_seq + 1)
            or seq < 0
            or r["valid"] not in ("0", "1")
            or not 0 <= confidence <= 1
        ):
            raise ValueError(
                "Inconsistent clock, sequence or validity in the timing log."
            )
        if acquired <= last_acquisition:
            raise ValueError("Repeated or unordered acquisition in the timing log.")
        if r["valid"] == "1" and confidence >= minimum_confidence:
            valid_before.append((before - acquired) / 1e6)
            valid_after.append((after - acquired) / 1e6)
            valid_in_window += int(begin is not None)
        if begin is None:
            begin = before
        end, last_seq, last_after, last_acquisition = before, seq, after, acquired
    return {
        "publications": len(rows),
        "valid_publications": len(valid_before),
        "clock_id": next(iter(identity))[0],
        "valid_publications_per_s": valid_in_window * 1e9 / (end - begin)
        if end > begin
        else None,
        "valid_capture_to_publish_entry_p95_ms": float(np.percentile(valid_before, 95))
        if valid_before
        else None,
        "valid_capture_to_publish_return_p95_ms": float(np.percentile(valid_after, 95))
        if valid_after
        else None,
        "valid_fraction_returned_under_100ms": float(
            np.mean(np.array(valid_after) < 100)
        )
        if valid_after
        else None,
    }
