import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from liver_tracking.control.core import (
    CV_FROM_AMBF,
    Settings,
    Supervisor,
    Target,
    frame_matrix,
    transform,
)
from liver_tracking.control.geometry import camera_world, load_obj, ray_mesh_hit
from liver_tracking.control.motion import load_moves

ROOT = Path(__file__).resolve().parents[2]


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings()
        self.c = Supervisor(self.s, [0, 0, 0.005])
        self.tool = np.array([0.0, 0.0, 0.105])
        self.now = 10.0

    def packet(self, seq=0, stamp=None, p=None, **kwargs):
        return Target(
            np.array([0.001, 0, 0.1]) if p is None else np.array(p),
            self.now if stamp is None else stamp,
            "world",
            "p",
            seq,
            **kwargs,
        )

    def step(self, target, now=None, dt=0.01, pose_stamp=None, m=None):
        now = self.now if now is None else now
        return self.c.step(
            target,
            self.tool,
            now if pose_stamp is None else pose_stamp,
            now,
            dt,
            np.eye(4) if m is None else m,
            np.eye(4),
        )

    def acquire(self):
        d = None
        for seq in range(3):
            d = self.step(
                self.packet(seq, stamp=self.now + seq * 0.01), now=self.now + seq * 0.01
            )
        return d

    def test_three_distinct_observations(self):
        self.assertEqual(self.acquire().state, "FOLLOW")

    def test_duplicate_samples_do_not_reacquire(self):
        for i in range(100):
            d = self.step(self.packet())
        self.assertEqual(d.state, "REACQUIRE")

    def test_bounded_step(self):
        d = self.acquire()
        self.assertLessEqual(
            np.linalg.norm(d.command - self.tool), self.s.max_step + 1e-12
        )

    def _lagging_run(self, ticks, hold_at=None, tau=0.025, dt=0.01):
        """Track a far target with a first-order lagging tool, as in the experiments."""
        c = Supervisor(Settings(mode="continuous"), [0, 0, 0])
        tool = np.zeros(3)
        cmds, tools, states = [], [], []
        alpha = 1.0 - np.exp(-dt / tau)
        for k in range(ticks):
            now = 10.0 + k * dt
            seq = k // 3
            if hold_at is not None and k == hold_at:
                d = c.invalidate("test hold")
            else:
                target = Target(np.array([0.05, 0, 0]), 10.0 + seq * 0.03, "world", "p", seq)
                d = c.step(target, tool, now, now, dt, np.eye(4), np.eye(4))
            states.append(d.state)
            if d.command is not None:
                cmds.append((k, d.command.copy(), tool.copy()))
                tool = tool + alpha * (d.command - tool)
            tools.append(tool.copy())
        return c, cmds, tools, states

    def test_lagging_tool_reaches_configured_speed(self):
        # Before the setpoint fix, a 25 ms lag held the tool near 1 mm/s.
        _, cmds, tools, _ = self._lagging_run(300)
        speed = np.linalg.norm(tools[-1] - tools[-101]) / 1.0
        self.assertGreater(speed, 0.95 * Settings().max_speed)
        self.assertLessEqual(speed, Settings().max_speed + 1e-9)

    def _check_invariants(self, cmds):
        """Strict guarantees: lead <= max_lead; step <= max_step within a FOLLOW run."""
        s = Settings()
        tol = 1e-12
        prev_k = None
        prev_cmd = None
        for k, cmd, tool in cmds:
            self.assertLessEqual(np.linalg.norm(cmd - tool), s.max_lead + tol)
            if prev_k is not None and k == prev_k + 1:
                self.assertLessEqual(np.linalg.norm(cmd - prev_cmd), s.max_step + tol)
            else:
                self.assertLessEqual(np.linalg.norm(cmd - tool), s.max_step + tol)
            prev_k, prev_cmd = k, cmd

    def test_setpoint_lead_and_increment_bounded(self):
        _, cmds, _, _ = self._lagging_run(300)
        self._check_invariants(cmds)

    def test_stuck_tool_saturates_at_exact_lead_limit(self):
        # Worst case from review: the tool never moves, so the setpoint pins at
        # the lead boundary. Before tightening, commands reached 0.23 mm.
        c = Supervisor(Settings(mode="continuous"), [0, 0, 0])
        tool = np.zeros(3)
        cmds = []
        for k in range(400):
            seq = k // 3
            d = c.step(Target(np.array([0.05, 0, 0]), 10.0 + seq * 0.03, "world", "p", seq),
                       tool, 10.0 + k * 0.01, 10.0 + k * 0.01, 0.01, np.eye(4), np.eye(4))
            if d.command is not None:
                cmds.append((k, d.command.copy(), tool.copy()))
        self._check_invariants(cmds)
        lead = max(np.linalg.norm(cmd - tl) for _, cmd, tl in cmds)
        self.assertAlmostEqual(lead, Settings().max_lead, places=12)

    def test_randomized_tool_and_target_motion_keep_guarantees(self):
        rng = np.random.default_rng(1234)
        c = Supervisor(Settings(mode="continuous", jump_limit=1.0), [0, 0, 0])
        tool = np.zeros(3)
        cmds, follows = [], 0
        target = np.array([0.01, 0.0, 0.0])
        for k in range(5000):
            seq = k // 2
            if k % 2 == 0:
                target = target + rng.normal(0, 0.0015, 3)
            now = 10.0 + k * 0.01
            d = c.step(Target(target.copy(), 10.0 + seq * 0.02, "world", "p", seq),
                       tool, now, now, 0.01, np.eye(4), np.eye(4))
            if d.command is not None:
                follows += 1
                cmds.append((k, d.command.copy(), tool.copy()))
                alpha = rng.uniform(0.0, 1.0)  # anything from stuck to perfect tracking
                tool = tool + alpha * (d.command - tool) + rng.normal(0, 2e-5, 3)
        self.assertGreater(follows, 1000)
        self._check_invariants(cmds)

    def test_tool_diverging_from_setpoint_holds(self):
        c, cmds, tools, _ = self._lagging_run(60)
        self.assertIsNotNone(c.setpoint)
        pushed = c.setpoint + np.array([0.0, 0.001, 0.0])  # 1 mm away from setpoint
        d = c.step(Target(np.array([0.05, 0, 0]), 10.0 + 20 * 0.03, "world", "p", 20),
                   pushed, 10.6, 10.6, 0.01, np.eye(4), np.eye(4))
        self.assertEqual(d.state, "HOLD")
        self.assertIsNone(d.command)
        self.assertIsNone(c.setpoint)

    def test_step_larger_than_lead_is_rejected(self):
        with self.assertRaises(ValueError):
            Settings(max_step=0.001, max_lead=0.0002).check()

    def test_setpoint_restarts_at_measured_tool_after_hold(self):
        s = Settings()
        c, cmds, _, states = self._lagging_run(200, hold_at=120)
        self.assertEqual(states[120], "HOLD")
        after = [(k, cmd, tool) for k, cmd, tool in cmds if k > 120]
        self.assertTrue(after)
        k, cmd, tool = after[0]
        self.assertLessEqual(np.linalg.norm(cmd - tool), s.max_step + 1e-12)

    def test_invalidate_and_fault_clear_setpoint(self):
        c, _, _, _ = self._lagging_run(50)
        self.assertIsNotNone(c.setpoint)
        c.invalidate("x")
        self.assertIsNone(c.setpoint)
        c2, _, _, _ = self._lagging_run(50)
        c2.fail("x")
        self.assertIsNone(c2.setpoint)

    def test_stale_target(self):
        self.assertEqual(self.step(self.packet(stamp=8.0)).state, "HOLD")

    def test_future_target(self):
        self.assertEqual(self.step(self.packet(stamp=11.0)).state, "HOLD")

    def test_stale_pose(self):
        self.assertEqual(self.step(self.packet(), pose_stamp=8.0).state, "HOLD")

    def test_confidence(self):
        self.assertIsNone(self.step(self.packet(confidence=0.1)).command)

    def test_invalid_target(self):
        self.assertEqual(self.step(self.packet(valid=False)).state, "HOLD")

    def test_workspace(self):
        self.assertIsNone(self.step(self.packet(p=[2, 0, 0.1])).command)

    def test_identity_fault_latches(self):
        self.acquire()
        p = self.packet(4)
        p = Target(p.position, p.stamp, p.frame, "other", 4)
        self.assertEqual(self.step(p).state, "FAULT")
        self.assertEqual(self.step(self.packet(5)).state, "FAULT")

    def test_jump_fault(self):
        self.acquire()
        self.assertEqual(
            self.step(self.packet(5, stamp=10.03, p=[0.1, 0, 0.1]), now=10.03).state,
            "FAULT",
        )

    def test_invalid_transform(self):
        m = np.eye(4)
        m[0, 0] = 2
        self.assertEqual(self.step(self.packet(), m=m).state, "FAULT")

    def test_bad_dt(self):
        self.assertIsNone(self.step(self.packet(), dt=0.2).command)

    def test_nan_target(self):
        self.assertIsNone(self.step(self.packet(p=[np.nan, 0, 0.1])).command)

    def test_replayed_modified_packet(self):
        self.acquire()
        self.assertEqual(
            self.step(self.packet(2, stamp=10.02, p=[0.002, 0, 0.1]), now=10.02).state,
            "FAULT",
        )

    def test_out_of_order(self):
        self.acquire()
        self.assertEqual(self.step(self.packet(1)).state, "HOLD")

    def test_recovery_requires_new_samples(self):
        self.acquire()
        self.step(None)
        for i in range(10):
            d = self.step(self.packet(2, stamp=10.02), now=10.02)
        self.assertEqual(d.state, "REACQUIRE")

    def test_group_37hz_age(self):
        for i in range(3):
            stamp = 10 + i / 3.7
            d = self.step(self.packet(i, stamp=stamp), now=stamp + 0.27)
        self.assertEqual(d.state, "FOLLOW")

    def test_unstable_target_holds(self):
        for i in range(3):
            d = self.step(
                self.packet(i, stamp=10 + i * 0.01, p=[i * 0.003, 0, 0.1]),
                now=10 + i * 0.01,
            )
        self.assertEqual(d.state, "HOLD")

    def test_republishing_one_image_with_new_sequences_cannot_reacquire(self):
        for seq in range(5):
            self.assertIsNone(self.step(self.packet(seq)).command)
        self.assertEqual(self.c.last_seq, 0)

    def test_malformed_packets_do_not_replace_latched_fault(self):
        self.c.fail("target identity changed")
        self.assertEqual(self.c.invalidate("bad JSON").state, "FAULT")
        self.assertEqual(self.c.fail("other failure").reason, "target identity changed")

    def test_nonfinite_confidence_holds(self):
        self.assertEqual(self.step(self.packet(confidence=np.nan)).state, "HOLD")

    def test_metrics_count_images_once_and_time_recovery(self):
        from liver_tracking.control.metrics import RunMetrics

        metrics = RunMetrics()
        for i in range(3):
            t = 10 + i * 0.3
            decision = self.step(self.packet(i, stamp=t), now=t + 0.27)
            metrics.record(self.c.last_packet, decision, t + 0.27, t - 10)
            metrics.record(self.c.last_packet, decision, t + 0.28, t - 10 + 0.01)
        metrics.record(self.c.last_packet, self.step(None, now=11), 11, 1.0)
        for i in range(3, 6):
            t = 10.5 + i * 0.3
            decision = self.step(self.packet(i, stamp=t), now=t + 0.27)
            metrics.record(self.c.last_packet, decision, t + 0.27, t - 10)
        report = metrics.summary(3)
        self.assertEqual(report["distinct_valid_targets"], 6)
        self.assertAlmostEqual(report["valid_target_updates_per_s"], 2)
        self.assertAlmostEqual(report["acquisition_to_first_accept_p95_ms"], 270)
        np.testing.assert_allclose(report["completed_hold_to_follow_s"], [1.0])

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            Supervisor(Settings(max_age=0), [0, 0, 0])


class ProtocolGeometryTests(unittest.TestCase):
    def test_packet_round_trip(self):
        t = Target(
            [0.1, 0.2, 0.3], 1795000000.25, "left_optical", "point", 4, source="vision"
        )
        p = Target.from_json(t.to_json())
        np.testing.assert_allclose(p.position, t.position)
        self.assertEqual(p.stamp, t.stamp)

    def test_wrong_units(self):
        d = json.loads(Target([0, 0, 0], 1.0, "world", "point", 0).to_json())
        d["units"] = "mm"
        with self.assertRaises(ValueError):
            Target.from_json(d)

    def test_zero_stamp(self):
        with self.assertRaises(ValueError):
            Target.from_json(Target([0, 0, 0], 0.0, "world", "point", 0).to_json())

    def test_transform_nonidentity(self):
        t = np.eye(4)
        t[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        t[:3, 3] = [0.1, 0.2, 0.3]
        np.testing.assert_allclose(transform(t, [1, 2, 3]), [-1.9, 1.2, 3.3])

    def test_camera_units_and_axes(self):
        w = np.eye(4)
        w[:3, 3] = [1, 2, 3]
        local = np.eye(4)
        local[0, 3] = 10
        t = camera_world(w, local, 10, "parent")
        np.testing.assert_allclose(t[:3, 3], [2, 2, 3])
        np.testing.assert_allclose(
            t @ CV_FROM_AMBF,
            w @ np.diag([1.0, 1, 1, 1])
            + np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
        )

    def test_ray_hit(self):
        v = np.array([[-1, -1, 1], [1, -1, 1], [0, 1, 1.0]])
        p, index = ray_mesh_hit(
            np.zeros(3), np.array([0.0, 0, 1]), v, np.array([[0, 1, 2]])
        )
        np.testing.assert_allclose(p, [0, 0, 1])

    def test_ray_miss(self):
        v = np.array([[-1, -1, 1], [1, -1, 1], [0, 1, 1.0]])
        self.assertIsNone(
            ray_mesh_hit(np.zeros(3), np.array([0.0, 0, -1]), v, np.array([[0, 1, 2]]))
        )

    def test_kdl_conversion(self):
        class Rotation:
            def __getitem__(self, ij):
                return float(ij[0] == ij[1])

        class Frame:
            M = Rotation()
            p = [0.1, 0.2, 0.3]

        np.testing.assert_allclose(frame_matrix(Frame())[:3, 3], [0.1, 0.2, 0.3])

    def test_csv_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("dx,dy\n0,0\n")
            with self.assertRaises(ValueError):
                load_moves(p)

    def test_csv_invalid_duration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("dx,dy,dz,dt,T\n0,0,0,0,0\n")
            with self.assertRaises(ValueError):
                load_moves(p)

    def test_csv_velocity_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("dx,dy,dz,dt,T\n1,0,0,1,0\n")
            with self.assertRaises(ValueError):
                load_moves(p)

    def test_existing_group_motion_csv(self):
        self.assertEqual(len(load_moves(ROOT / "evaluation/controller/motions.csv")), 4)


if __name__ == "__main__":
    unittest.main()
