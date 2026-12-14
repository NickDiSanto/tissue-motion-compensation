"""KUKA integration utilities (hardware-independent; no robot commands, no ROS imports at module level).

- ``state_adapter``: driver joint states + flange transform + supplied cell evidence -> ``kuka_med_state/v1``.
- ``camera_base_fit``: camera -> KUKA base rigid fit from touched checkerboard corners (``camera_to_base_m``).
- ``live_diagnostic``: READ-ONLY live check of targets + measured flange pose through the unchanged controller core;
  publishes a diagnostic schema with no command fields and evaluates no interlocks.
- ``step_cycle``: OFFLINE PROTOTYPE of a step-and-settle proposal / feasibility / authorization handshake around
  the controller team's own pipeline. Not wired to any ROS topic; proposed for team review.
"""
