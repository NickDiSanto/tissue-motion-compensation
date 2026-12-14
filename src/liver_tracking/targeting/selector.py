"""Interactive anatomical target selection: the display and input logic of the ``target_selector``
ROS2 node (liver_tracking_rigid), kept free of ROS so that it can be tested.

The operator sees the rigid tracker's REFERENCE image (left panel) next to its live overlay (right
panel), presses 1 or 2 to choose which instrument's target the next click defines (tool_1 = PSM1,
tool_2 = PSM2), and clicks an anatomical location on the reference image. A one-instrument session
uses ``targets=("tool_1",)``: then only key 1 exists and nothing asks for a second target. The
target names must be the bridge's (its status lists them; a mismatch is shown and blocks the
"arm" advice). Labels (PSM1 / PSM2) are display text only; they do not change any behaviour. The click becomes a
``~/select_target`` request; the tracker lifts it to the reference surface (or refuses it) and from
then on publishes that target. Markers on the reference panel show only selections the tracker
CONFIRMED for the current reference. Nothing here moves a robot: the selector at most asks the
target bridge to arm or disarm, which starts or stops target MESSAGES to the controllers; robot motion
needs a separate authorization in each controller.

What is shown, and why:
- a state bar: REFERENCE (none / initializing n/25 / ready / cleared), TRACKING (valid / lost / stale /
  no data: from the tracker's heartbeat and pose age, and how long ago it was received), PSM1 / PSM2
  (not selected / requested / confirmed with its reference depth / refused with the reason), and target
  PUBLICATION (armed / disarmed / bridge not seen);
- the live panel is greyed out with a warning whenever tracking is not valid or the overlay image is old,
  so a marker there can never pass for a current one;
- on the reference panel, pixels WITHOUT reference depth are darkened and the region with depth is
  outlined: a click is accepted only there. Depth does not prove tissue (the colour mask also covers some
  background), so the operator checks that each confirmed marker is on the liver;
- a "next step" line, and a reminder that arming publishes target positions only.

These are anatomical targets (points on the liver) in the camera frame. Where an instrument tip is,
and how the controller moves it toward its target, is outside perception.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_TARGETS = ("tool_1", "tool_2")                 # the two-instrument session (bridge: target_bridge_two_tools.yaml)
ARM_LABEL = {"tool_1": "PSM1", "tool_2": "PSM2"}       # default display labels (cosmetic)
COLOURS = {"tool_1": (255, 255, 0), "tool_2": (255, 0, 255)}   # BGR, as the tracker's overlay
OTHER = (0, 230, 255)
GOOD, WARN, BAD, GREY = (70, 200, 70), (0, 190, 255), (60, 60, 230), (140, 140, 140)
# letter shortcuts are case-insensitive (a and A both arm): stored lower-case, looked up with ch.lower() in ``key``
ACTIONS = {"c": "capture_reference", "r": "reset", "a": "arm_bridge", "d": "disarm_bridge", "q": "quit", "\x1b": "quit"}
HELP_ACTIONS = "c: capture reference | r: reset | A: ARM publication | D: disarm | q: quit (letters in either case)"
AUTH = "Arming publishes target POSITIONS only; robot motion needs a separate authorization in each controller."
STALE_STATUS_S, STALE_VIEW_S, LOST_POSE_AGE_S = 2.0, 1.0, 0.5


@dataclass
class SelectorModel:
    scale: float = 1.0                                  # display pixels per reference-image pixel
    targets: tuple = DEFAULT_TARGETS                    # this session's target names, key k selects targets[k-1]
    labels: dict = field(default_factory=dict)          # name -> display label (default ARM_LABEL, else the name)
    active: str = ""
    reference_id: str | None = None
    reference_size: tuple[int, int] | None = None       # (w, h) of the reference image
    support: np.ndarray | None = None                   # bool: reference surface depth exists (same size)
    confirmed: dict = field(default_factory=dict)       # name -> (u, v) reference pixel, current reference only
    depth_mm: dict = field(default_factory=dict)        # name -> reference depth of the confirmed point
    pending: dict = field(default_factory=dict)         # name -> (u, v) requested, not yet answered
    refused: dict = field(default_factory=dict)         # name -> reason of the newest refusal
    tracker: dict = field(default_factory=dict)         # newest rigid heartbeat / pose values
    bridge: dict = field(default_factory=dict)          # newest bridge status values
    message: str = ""                                   # newest event or service answer
    progress: str = ""                                  # reference collection progress
    reference_cleared: bool = False                     # a reset / capture made the old reference invalid
    t_tracker: float | None = None                      # receipt time (monotonic s) of the newest tracker status
    t_bridge: float | None = None
    t_overlay: float | None = None

    def __post_init__(self):
        self.targets = tuple(str(t) for t in self.targets)
        if not 1 <= len(self.targets) <= 9 or len(set(self.targets)) != len(self.targets):
            raise ValueError("targets: 1 to 9 unique names")
        self.labels = {n: str(self.labels.get(n) or ARM_LABEL.get(n, n)) for n in self.targets}
        self.active = self.active if self.active in self.targets else self.targets[0]

    def label(self, name: str) -> str:
        return self.labels.get(name) or ARM_LABEL.get(name, name)

    def help_line(self) -> str:
        keys = "1" if len(self.targets) == 1 else f"1-{len(self.targets)}"
        return f"{keys}: choose the {'/'.join(self.label(n) for n in self.targets)} target, click the REFERENCE image | {HELP_ACTIONS}"

    @property
    def target_keys(self) -> dict:
        return {str(k + 1): n for k, n in enumerate(self.targets)}

    def bridge_mismatch(self) -> str:
        """'' or why the bridge's configured targets differ from this selector's (then arming would
        publish targets the operator did not select here, or miss one)."""
        names = self.bridge.get("targets")
        if not names:                                     # older bridge / not seen yet: nothing to compare
            return ""
        bridge = tuple(n for n in str(names).split(",") if n)
        if set(bridge) == set(self.targets):
            return ""
        return f"bridge targets {','.join(bridge)} differ from this selector's {','.join(self.targets)} (restart one with matching targets)"

    # ------------------------------------------------------------ inputs
    def key(self, ch: str) -> str | None:
        """A key press -> an action name (or None). 1 / 2 only change the active target. Letters are
        case-insensitive (Caps Lock or a missed Shift must not silently ignore a command)."""
        keys = self.target_keys
        if ch in keys:
            self.active = keys[ch]
            self.message = f"next click defines {self.active} ({self.label(self.active)})"
            return None
        if ch.isdigit() and ch != "0":
            self.message = f"this session has {len(self.targets)} target(s): keys 1-{len(self.targets)}"
            return None
        return ACTIONS.get(ch.lower() if ch.isalpha() else ch)

    def click(self, x: float, y: float) -> tuple[str, float, float] | None:
        """A click at display coordinates -> (target name, u, v) in reference-image pixels, or None
        when it is outside the reference panel or there is no reference yet."""
        if self.reference_size is None:
            self.message = "no reference image yet: capture one (c) with the liver still"
            return None
        u, v = x / self.scale, y / self.scale
        w, h = self.reference_size
        if not (0 <= u < w and 0 <= v < h):
            return None
        if self.support is not None and not self.support[int(v), int(u)]:
            self.message = f"({u:.0f}, {v:.0f}) has no reference depth (darkened area); the tracker will refuse it unless a depth pixel is within 6 px"
        else:
            self.message = f"requested {self.active} at reference pixel ({u:.0f}, {v:.0f}); waiting for the tracker"
        self.pending[self.active] = (u, v)
        return self.active, u, v

    def new_reference(self, reference_id: str | None, size_wh: tuple[int, int]) -> None:
        if reference_id != self.reference_id:
            self.confirmed, self.depth_mm, self.pending, self.refused, self.support = {}, {}, {}, {}, None
        self.reference_id, self.reference_size = reference_id, size_wh
        self.reference_cleared, self.progress = False, ""

    def set_support(self, mask: np.ndarray) -> None:
        self.support = mask.astype(bool)

    def tracker_status(self, values: dict, now: float | None = None) -> None:
        """Rigid tracker status record (any event; ``message`` = the status message, ``level`` = its
        diagnostic level). A new reference clears the markers through ``new_reference``."""
        self.t_tracker = now if now is not None else self.t_tracker
        ev = values.get("event", "")
        ref = values.get("reference_id")
        if ev == "target_selected" and ref == self.reference_id:
            name = values["target"]
            self.confirmed[name] = (float(values["pixel_u"]), float(values["pixel_v"]))
            self.depth_mm[name] = 1000 * float(values.get("reference_z_m", "nan"))
            self.pending.pop(name, None)
            self.refused.pop(name, None)
            self.message = f"tracker CONFIRMED {name} ({self.label(name)}) on reference {ref}: check it is on the liver"
        elif ev == "target_selection_refused":
            name = values.get("target", "?")
            self.pending.pop(name, None)
            self.refused[name] = values.get("message", "refused")
            self.message = values.get("message", f"tracker refused {name}")
        elif ev in ("reset", "capture_requested"):
            self.confirmed, self.depth_mm, self.pending, self.refused = {}, {}, {}, {}
            self.reference_size, self.support, self.reference_cleared = None, None, True
            self.progress = "" if ev == "reset" else "waiting for still images"
            self.message = ("reference RESET: bridge disarmed; capture a new reference (c)" if ev == "reset" else
                            "collecting a new reference: hold the liver still")
        elif ev == "collecting_reference":
            self.progress = values.get("message", "")
        elif ev == "reference_restarted":
            self.progress = "restarted: " + values.get("message", "")[:60]
        if ev in ("heartbeat", "pose"):
            self.tracker.update(values)
        if ev == "heartbeat" and ref is not None and ref == self.reference_id:
            for key, val in values.items():               # selections of this reference (e.g. after a selector restart)
                if key.startswith("selected_") and key[9:] not in self.confirmed:
                    u, v, z = (float(x) for x in val.split())
                    self.confirmed[key[9:]], self.depth_mm[key[9:]] = (u, v), 1000 * z

    def bridge_status(self, values: dict, now: float | None = None) -> None:
        self.bridge = dict(values)
        self.t_bridge = now if now is not None else self.t_bridge

    def overlay_received(self, now: float) -> None:
        self.t_overlay = now

    # ------------------------------------------------------------ derived states
    def reference_state(self, now: float | None = None) -> tuple[str, tuple]:
        if self.reference_size is not None and self.reference_id is not None:
            return f"REFERENCE {self.reference_id}: READY", GOOD
        st = self.tracker.get("tracker_state", self.tracker.get("state", ""))
        if now is not None and not self.tracking_state(now)[0].startswith(("TRACKING: VALID", "TRACKING: NOT YET", "TRACKING: LOST")):
            return "REFERENCE: WAITING FOR IMAGES", WARN
        if self.progress or st == "collecting_reference":
            return f"REFERENCE: INITIALIZING {self.progress[:24]} (hold still)", WARN
        return ("REFERENCE: CLEARED (capture: c)" if self.reference_cleared else "REFERENCE: NONE (capture: c)"), BAD

    def tracking_state(self, now: float) -> tuple[str, tuple, bool]:
        """(label, colour, valid). Valid only with a fresh heartbeat / pose, state tracking and a young pose."""
        if self.t_tracker is None:
            return "TRACKING: NO DATA (tracker not seen)", BAD, False
        if now - self.t_tracker > STALE_STATUS_S or self.tracker.get("state") == "stale" or self.tracker.get("level") == "STALE":
            return "TRACKING: STALE (no current images)", BAD, False
        st = self.tracker.get("tracker_state", self.tracker.get("state", ""))
        try:
            age = float(self.tracker.get("pose_age_s", "nan"))
        except ValueError:
            age = float("nan")
        if st == "tracking" and np.isfinite(age) and age <= LOST_POSE_AGE_S:
            return "TRACKING: VALID", GOOD, True
        if st in ("collecting_reference", "waiting"):
            return "TRACKING: NOT YET (no reference)", WARN, False
        return f"TRACKING: LOST ({'pose age %.1f s' % age if np.isfinite(age) else 'no valid pose'})", BAD, False

    def target_state(self, name: str) -> tuple[str, tuple]:
        lab = self.label(name)
        if name in self.confirmed:
            z = self.depth_mm.get(name, float("nan"))
            return f"{lab}: CONFIRMED" + (f" (depth {z:.0f} mm)" if np.isfinite(z) else ""), COLOURS[name]
        if name in self.pending:
            return f"{lab}: requested...", WARN
        if name in self.refused:
            return f"{lab}: REFUSED", BAD
        return f"{lab}: not selected", GREY

    def publication_state(self, now: float) -> tuple[str, tuple]:
        if self.t_bridge is None or now - self.t_bridge > 3 * STALE_STATUS_S:
            return "PUBLICATION: bridge not seen", GREY
        if self.bridge.get("state") == "armed":
            return "PUBLICATION: ARMED (targets sent)", WARN
        return "PUBLICATION: DISARMED", GREY

    def next_step(self, now: float) -> str:
        ref, _ = self.reference_state(now)
        _, _, valid = self.tracking_state(now)
        if "WAITING FOR IMAGES" in ref:
            return "No camera images reach the tracker: check the camera topics (section 3 of the checklist)."
        armed = self.bridge.get("state") == "armed"
        one = len(self.targets) == 1
        complete = all(n in self.confirmed for n in self.targets)
        if "READY" not in ref:
            return ("Reference was cleared: the bridge disarmed and the selections are gone. " if self.reference_cleared else "") + \
                "Hold the liver STILL" + (" until the reference is ready." if "INITIALIZING" in ref else ", then press c.")
        if not complete:
            missing = [self.label(n) for n in self.targets if n not in self.confirmed]
            keys = "press 1" if one else f"press 1-{len(self.targets)}"
            return f"Select {' and '.join(missing)}: {keys}, click the anatomy on the REFERENCE image."
        mismatch = self.bridge_mismatch()
        if mismatch and not armed:
            return f"Do not arm: {mismatch}."
        if not valid and armed:
            return "Tracking is not valid: NO targets are being sent (controllers hold). Wait, bring the liver back, or disarm (D) and recapture."
        if not valid:
            return "Tracking is not valid: do not arm. Bring the liver back near its reference pose, or recapture (c)."
        if not armed:
            return ("Check the marker follows" if one else "Check all markers follow") + \
                " the anatomy in the live panel, then press A to arm publication."
        return ("Publishing the target." if one else f"Publishing {len(self.targets)} targets.") + \
            " D disarms. After a recapture or reset: reselect, re-arm, restart the controller" + ("." if one else "s.")

    # ------------------------------------------------------------ drawing
    def compose(self, reference: np.ndarray | None, overlay: np.ndarray | None, now: float = 0.0) -> np.ndarray:
        """Side-by-side display: reference (depth region, confirmed markers) | live overlay, state bar, status lines."""
        w, h = self.reference_size or (960, 540)
        if reference is not None:
            left = reference.copy()
            if self.support is not None and self.support.shape == left.shape[:2]:
                left[~self.support] = (left[~self.support] * 0.35).astype(np.uint8)
                cnts, _ = cv2.findContours(self.support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(left, cnts, -1, (200, 200, 200), 1, cv2.LINE_AA)
        else:
            left = _blank(w, h, "no reference yet (c: capture, liver still)")
        for name, (u, v) in self.confirmed.items():
            col = COLOURS.get(name, OTHER)
            cv2.drawMarker(left, (int(round(u)), int(round(v))), col, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            cv2.circle(left, (int(round(u)), int(round(v))), 10, col, 2, cv2.LINE_AA)
            cv2.putText(left, f"{name} ({self.label(name)})", (int(u) + 12, int(v) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        for name, (u, v) in self.pending.items():
            cv2.circle(left, (int(round(u)), int(round(v))), 8, WARN, 1, cv2.LINE_AA)
        trk, trk_col, valid = self.tracking_state(now)
        view_old = self.t_overlay is None or now - self.t_overlay > STALE_VIEW_S
        if overlay is not None:
            right = cv2.resize(overlay, (w, h))
            if not valid or view_old:
                right = (cv2.cvtColor(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.5).astype(np.uint8)
                why = "VIEW IS OLD" if view_old else trk
                cv2.putText(right, why + ": markers here are NOT current", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BAD, 2, cv2.LINE_AA)
        else:
            right = _blank(w, h, "no live overlay (start the tracker with publish_overlay:=true)")
        canvas = np.hstack([left, right])
        if self.scale != 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        boxes = [self.reference_state(now), (trk, trk_col), *(self.target_state(n) for n in self.targets),
                 self.publication_state(now)]
        bar = np.full((34, canvas.shape[1], 3), 24, np.uint8)
        bw = canvas.shape[1] // len(boxes)
        for k, (s, col) in enumerate(boxes):
            cv2.rectangle(bar, (k * bw + 3, 3), ((k + 1) * bw - 3, 31), col, 2)
            cv2.putText(bar, s[:int(bw / 7.5)], (k * bw + 9, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        refused = "; ".join(f"{self.label(n)} refused: {r}" for n, r in self.refused.items())
        lines = [(f"NEXT: {self.next_step(now)}", (255, 255, 255)),
                 (self.message, (235, 235, 235)), (refused, BAD) if refused else ("", (0, 0, 0)),
                 (f"next click: {self.active} ({self.label(self.active)}) | reference: grey outline = depth available (a valid "
                  f"depth does not prove tissue: check each marker is on the liver) | bridge ids {self.bridge.get('target_ids', '') or '-'}", (200, 200, 200)),
                 (AUTH, WARN), (self.help_line(), (200, 200, 200))]
        info = np.full((22 * len(lines) + 8, canvas.shape[1], 3), 32, np.uint8)
        for k, (s, col) in enumerate(lines):
            cv2.putText(info, s[:230], (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        return np.vstack([bar, canvas, info])


def _blank(w: int, h: int, text: str) -> np.ndarray:
    img = np.full((h, w, 3), 48, np.uint8)
    cv2.putText(img, text, (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    return img
