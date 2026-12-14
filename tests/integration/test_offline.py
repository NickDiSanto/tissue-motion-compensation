"""Check the offline entry point's dependency boundary and output semantics."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np

from liver_tracking.recordings.events import event_record
from liver_tracking.tracking.runtime import RigidOutput


def test_installed_entry_points_load_without_robotics_or_learned_dependencies():
    scripts = ("liver_tracking.cli.stereo:main", "liver_tracking.cli.rgbd:cli_main")
    subprocess.run(
        [sys.executable, "-c", """
import importlib
import importlib.abc
import sys

class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"rclpy", "cv_bridge", "ambf_client", "torch", "lightglue"}:
            raise AssertionError(f"offline entry point imported optional dependency {fullname}")

sys.meta_path.insert(0, RejectOptionalImports())
for entry in sys.argv[1:]:
    module, name = entry.split(":")
    assert callable(getattr(importlib.import_module(module), name))
""", *scripts],
        cwd=Path(__file__).resolve().parents[2] / "src",
        check=True,
    )


def test_event_records_keep_invalid_poses_empty_and_expose_metric_targets():
    invalid = RigidOutput("pose", 0.6, "lost", 1, message="no_solution", values={"sigma": float("inf")})
    absent = event_record(9, invalid)
    assert absent["stamp_s"] == 0.6 and absent["reference_id"] == 1 and absent["frame"] == 9
    assert not absent["valid"] and absent["T_current_from_reference"] is None
    assert absent["targets_m"] == {} and absent["diagnostics"]["sigma"] is None

    anchor = np.array([0.012, 0.004, 0.23])
    present = event_record(10, replace(
        invalid, state="tracking", valid=True, T=np.eye(4),
        targets={"tool_1": {"reference": anchor, "now": anchor, "displacement": np.zeros(3)}},
    ))
    assert present["valid"] and present["T_current_from_reference"] == np.eye(4).tolist()
    assert present["targets_m"]["tool_1"]["now"] == anchor.tolist()
