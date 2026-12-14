import csv
import os

import pytest
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.controller.experiment import simulate
from evaluation.controller.run_experiments import check_trial
from evaluation.controller.summarize_live import summarize

if "LIVER_CONTROLLER_INPUTS" not in os.environ:
    pytest.skip("requires the original controller scene and motion inputs", allow_module_level=True)

ROOT = Path(os.environ["LIVER_CONTROLLER_INPUTS"])


class ExperimentTests(unittest.TestCase):
    def test_shared_simulation_preserves_prior_demo_results(self):
        for profile, expected in [
            # Pinned after the setpoint rate-limit fix (Nov 27, 2026). Before the fix
            # these were 1.0619803418548028 and 8.184903246705495 mm; see
            # evidence/before_speed_fix/.
            ("motions_slow.csv", 0.6492357941592084),
            ("motions.csv", 6.206322290906524),
        ]:
            with self.subTest(profile=profile):
                rows, summary = simulate(ROOT, ROOT / profile)
                self.assertAlmostEqual(summary["controlled_rmse_mm"], expected)
                check_trial(rows, summary)
                self.assertTrue(summary["completed_hold_to_follow_s"])

    def test_overrides_change_only_named_settings_and_reject_unknown_keys(self):
        _, base = simulate(ROOT, ROOT / "motions.csv")
        _, same = simulate(ROOT, ROOT / "motions.csv", overrides={"max_speed": 0.003})
        self.assertEqual(base["controlled_rmse_mm"], same["controlled_rmse_mm"])
        _, faster = simulate(
            ROOT, ROOT / "motions.csv", overrides={"max_speed": 0.006, "max_step": 6e-5}
        )
        self.assertLess(faster["controlled_rmse_mm"], base["controlled_rmse_mm"])
        with self.assertRaises(ValueError):
            simulate(ROOT, ROOT / "motions.csv", overrides={"not_a_setting": 1})

    def test_all_late_packets_are_reported_even_without_acceptance(self):
        rows, summary = simulate(
            ROOT, ROOT / "motions_slow.csv", delay=0.9, condition="clean"
        )
        check_trial(rows, summary)
        self.assertGreater(summary["delivered_targets"], 0)
        self.assertEqual(summary["distinct_valid_targets"], 0)
        self.assertAlmostEqual(summary["acquisition_to_arrival_p95_ms"], 900)
        self.assertIsNone(summary["acquisition_to_first_accept_p95_ms"])
        positions = np.array(
            [[row[f"tool_{axis}_m"] for axis in "xyz"] for row in rows]
        )
        np.testing.assert_allclose(
            positions, np.broadcast_to(positions[0], positions.shape)
        )

    def test_injected_wrong_identity_and_workspace_stop_commands(self):
        for condition, state in [("identity", "FAULT"), ("workspace", "HOLD")]:
            rows, summary = simulate(
                ROOT, ROOT / "motions_slow.csv", condition=condition
            )
            check_trial(rows, summary)
            self.assertEqual(summary["final_state"], state)
            self.assertTrue(
                all(row["command_step_m"] == 0 for row in rows if row["time_s"] >= 8.4)
            )

    def test_local_motion_changes_truth_without_moving_the_rigid_observation(self):
        rows, _ = simulate(ROOT, ROOT / "motions_slow.csv", condition="local_motion")
        row = rows[1000]
        self.assertAlmostEqual(row["target_z_m"] - row["rigid_target_z_m"], 0.002)


class LiveAnalysisTests(unittest.TestCase):
    def fixture(self, folder, execute=False):
        (folder / "run_metadata.json").write_text(
            json.dumps(dict(source="vision", commands_enabled=execute))
        )
        rows = [
            dict(
                elapsed_s=0,
                source="vision",
                commands_enabled=str(execute),
                seq=0,
                ros_time_s=10.3,
                source_stamp_s=10.0,
                known_anchor_error_mm=3.0,
                fixed_baseline_known_anchor_error_mm=4.0,
                state="REACQUIRE",
            ),
            dict(
                elapsed_s=0.1,
                source="vision",
                commands_enabled=str(execute),
                seq=1,
                ros_time_s=10.4,
                source_stamp_s=10.1,
                known_anchor_error_mm="",
                fixed_baseline_known_anchor_error_mm=100.0,
                state="HOLD",
            ),
            dict(
                elapsed_s=0.2,
                source="vision",
                commands_enabled=str(execute),
                seq=2,
                ros_time_s=10.5,
                source_stamp_s=10.2,
                known_anchor_error_mm=4.0,
                fixed_baseline_known_anchor_error_mm=3.0,
                state="FOLLOW",
            ),
        ]
        with (folder / "control_log.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_live_errors_use_matching_samples_and_preserve_preview_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.fixture(folder)
            _, _, report = summarize(folder)
            self.assertEqual(report["paired_samples"], 2)
            self.assertAlmostEqual(report["known_anchor_rmse_mm"], np.sqrt(12.5))
            self.assertAlmostEqual(
                report["stationary_rmse_same_samples_mm"], np.sqrt(12.5)
            )
            self.assertFalse(report["commands_enabled"])
            self.assertIn("preview", report["interpretation"])
            self.assertAlmostEqual(report["first_observed_source_age_p95_ms"], 300)

    def test_mixed_command_flags_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.fixture(folder)
            (folder / "run_metadata.json").write_text(
                json.dumps(dict(source="vision", commands_enabled=True))
            )
            with self.assertRaises(ValueError):
                summarize(folder)
