"""Exercise the real entry point with in-memory substitutes for ROS and SRC."""

import contextlib
import csv
import io
import os

import pytest
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from liver_tracking.platforms.ambf import ambf_follow as runner
from liver_tracking.control.core import Target
from liver_tracking.control.geometry import load_obj

NS = types.SimpleNamespace
if "LIVER_CONTROLLER_INPUTS" not in os.environ:
    pytest.skip("requires the original controller scene and motion inputs", allow_module_level=True)

ROOT = Path(os.environ["LIVER_CONTROLLER_INPUTS"])
MESH = ROOT / "Liver/high_res/Liver_scaled_from_mesh_0000.obj"
anchor = load_obj(MESH)[0][0]


def trial(mode, execute, event=None, arm="psm1", policy="original", sim_execute=False):
    elapsed = 0.0

    def now():
        return 10.0 + elapsed

    def stamp():
        n = round(now() * 1e9)
        return NS(sec=n // 10**9, nanosec=n % 10**9)

    def sleep(duration):
        nonlocal elapsed
        elapsed += max(duration, 0)

    clock = NS(monotonic=lambda: elapsed, sleep=sleep)
    robots = []

    class Robot:
        def __init__(self, *args, **kwargs):
            self.units_per_m = 1.0
            self.p = anchor + [0.0, 0.0, 0.005]
            self.liver = NS(_object=NS(get_msg_time_stamp=stamp)) if args[1] is not None else None
            self.moves = []
            self.holds = []
            self.psm = NS(servo_jp=lambda q: self.holds.append((elapsed, q)))
            robots.append(self)

        def base_world(self):
            return np.eye(4)

        def liver_world(self):
            assert self.liver is not None, "vision must not read liver pose"
            m = np.eye(4)
            m[0, 3] = elapsed * 0.0007
            return m

        def measured(self):
            m = np.eye(4)
            m[:3, 3] = self.p
            return m, now()

        def candidate_joints(self, position):
            if event == "ik" and elapsed > 1:
                raise ValueError("unreachable mock")
            return np.zeros(6)

        def send_position(self, position):
            self.p = position.copy()
            self.moves.append((elapsed, position))

        def sim_send_position(self, position, now, settings):
            self.send_position(position)

        def sim_hold(self, now, settings):
            self.holds.append((elapsed, self.p.copy()))

        def fresh_hold_joints(self, *args):
            return [0.0] * 6

    published = []
    actions = []
    topics = []
    subscriptions = []
    nodes = []

    class Node:
        def __init__(self, name):
            nodes.append(name)
            self.callback_ref = None
            self.seq = -1

        def create_publisher(self, typ, topic, depth):
            topics.append(topic)
            return NS(publish=lambda msg: published.append(json.loads(msg.data)) if topic.endswith("/preview") else actions.append(json.loads(msg.data)) if topic.endswith("/displacement") else None)

        def create_subscription(self, typ, topic, cb, depth):
            subscriptions.append(topic)
            self.callback_ref = cb

        def get_clock(self):
            def read():
                seq = int((elapsed + 1e-9) * 3.7)
                if self.callback_ref and seq > self.seq:
                    self.seq = seq
                    target = Target(
                        anchor + np.array([elapsed * 0.0007 + (0.02 if event == "jump" and elapsed > 2.5 else 0), 0, 0]),
                        now() - 0.025,
                        "world",
                        "changed" if event == "identity" and elapsed > 2.5 else "nick_selected_point",
                        seq,
                        valid=not 1.05 <= elapsed < 1.75,
                        source="vision",
                    )
                    self.callback_ref(NS(data=target.to_json()))
                return NS(nanoseconds=round(now() * 1e9))

            return NS(now=read)

        def destroy_node(self):
            pass

    class Executor:
        def add_node(self, n):
            pass

        def spin(self):
            pass

        def shutdown(self):
            pass

    modules = {
        "rclpy": NS(ok=lambda: True, executors=NS(SingleThreadedExecutor=Executor)),
        "rclpy.node": NS(Node=Node),
        "rclpy.utilities": NS(remove_ros_args=lambda args: args),
        "std_msgs": types.ModuleType("std_msgs"),
        "std_msgs.msg": NS(String=NS),
    }
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        cfg = json.loads((ROOT / "config/controller.json").read_text())
        cfg["calibration_confirmed"] = True
        if sim_execute:
            cfg["world_from_left_optical"] = np.eye(4).tolist()
            cfg["simulation_execution"] = {k: True for k in ("isolated_ambf_confirmed", "single_command_owner_confirmed", "independent_watchdog_confirmed", "workspace_reviewed")}
            cfg["simulation_execution"]["max_joint_step_native"] = [.001] * 6  # mock-only units
        config = dest / "config.json"
        config.write_text(json.dumps(cfg))
        args = [
            "ambf_follow.py",
            "--source",
            mode,
            "--seconds",
            "6.6" if policy == "settle" else "3.6",
            "--out",
            str(dest / "run"),
            "--config",
            str(config),
        ]
        if arm == "psm2":
            args.extend(["--arm", "psm2"])
        if policy != "original":
            args.extend(["--policy", policy])
        if sim_execute:
            args.append("--execute-sim")
        if mode == "liver":
            args.extend(["--vertex-index", "0", "--mesh", str(MESH)])
        if execute:
            args.append("--execute")
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", args),
            patch.object(runner, "AmbfRobot", Robot),
            patch.object(runner, "time", clock),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runner.main()
        with (dest / "run/control_log.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        s = json.loads((dest / "run/summary.json").read_text())
        assert len(rows) > 345
        assert s["paired_known_anchor_samples"] > 300 if mode == "liver" else s["paired_known_anchor_samples"] == 0
        initial = json.loads((dest / "run/target_anchor.json").read_text())
        if mode == "vision":
            assert initial["target_id"] == "nick_selected_point"
            assert "mesh_sha256" not in initial
            np.testing.assert_allclose(initial["offset_base_m"], [0,0,0.005], atol=0.0001)
            assert any(r["state"] == "HOLD" for r in rows)
            assert any(r["state"] == "FOLLOW" and float(r["elapsed_s"]) > 2.4 for r in rows)
        assert any(r["safety_verdict"] == "MODEL_PROFILE_MISSING" for r in rows)
        if event == "identity" or (event == "jump" and policy == "original"):
            faults = [i for i,r in enumerate(rows) if r["state"] == "FAULT"]
            assert faults and all(r["state"] == "FAULT" for r in rows[faults[0]:])
        else:
            assert all(r["state"] != "FAULT" for r in rows)
        if event == "ik":
            assert any(r["ik_verdict"].startswith("IK_REJECTED") for r in rows)
        assert all(r["kuka_cell_verdict"] == "KUKA_CELL_CONFIGURATION_UNKNOWN" for r in rows)
        assert all(r["motion_authorized"] == "False" for r in rows)
        assert any(r["command_x_m"] for r in rows if r["state"] == "FOLLOW")
        assert all(not r["command_x_m"] for r in rows if r["state"] != "FOLLOW")
        assert all(p["preview_only"] and not p["motion_authorized"] and not p["commands_enabled"] for p in published)
        assert any(p["position_m"] is not None for p in published)
        for r in rows:
            if r["command_x_m"]:
                cmd = np.array([float(r[f"command_{axis}_m"]) for axis in "xyz"])
                tool = np.array([float(r[f"tool_{axis}_m"]) for axis in "xyz"])
                assert np.linalg.norm(cmd-tool) <= 0.0002 + 1e-12
        prefix = "/liver_control" if arm == "psm1" else "/liver_control/psm2"
        expected_topics = {prefix + suffix for suffix in ("/preview", "/status", "/displacement")}
        if sim_execute:
            expected_topics.add(prefix + "/sim_execution")
        assert set(topics) == expected_topics
        assert nodes == ["liver_control_supervisor" if arm == "psm1" else "liver_control_supervisor_psm2"]
        if mode == "vision":
            assert subscriptions == ["/liver_tracking/target" if arm == "psm1" else "/liver_tracking/target_2"]
        assert all(p["frame_id"] == arm + "_base" for p in actions)
        assert len(actions) == len(rows)
        assert any(p['valid'] for p in actions)
        assert len({p['run_id'] for p in actions}) == 1
        for i, (p, r) in enumerate(zip(actions, rows)):
            assert p['seq'] == i and p['simulation_only'] and not p['motion_authorized']
            delta = np.array(p['displacement_m'])
            assert np.linalg.norm(delta) <= .00003 + 1e-12
            if p['valid']:
                assert r['state'] == 'FOLLOW' and r['ik_verdict'] == 'IK_CHECK_PASSED'
                assert p['expires_at_s'] > p['stamp_s']
                np.testing.assert_allclose(p['reference_position_m'], [float(r[f'tool_{axis}_m']) for axis in 'xyz'])
                np.testing.assert_allclose(np.array(p['reference_position_m']) + delta, p['proposed_position_m'])
            else:
                assert not np.any(delta)
            if r['state'] != 'FOLLOW' or r['ik_verdict'].startswith('IK_REJECTED'):
                assert not p['valid']
        if sim_execute:
            assert robots[0].moves and robots[0].holds
            assert s["sim_commands_sent"] == len(robots[0].moves)
            assert all(r["state"] == "FOLLOW" and r["action_valid"] == "True" for r in rows if r["sim_execution_status"] == "SIM_SENT")
            assert all(r["commands_enabled"] == "True" for r in rows)
        else:
            assert not (robots[0].moves or robots[0].holds)
            assert all(r["commands_enabled"] == "False" for r in rows)
        if policy == "settle" and event == "jump":
            assert s["settle_reanchors"] >= 1
            assert any(r["state"] == "FOLLOW" and float(r["elapsed_s"]) > 5.5 for r in rows)
        return {
            "source": mode,
            "execute": execute,
            "cycles": len(rows),
            "valid_targets": s["distinct_valid_targets"],
            "follow_commands": len(robots[0].moves),
            "hold_commands": len(robots[0].holds),
        }


class RunnerTests(unittest.TestCase):
    def test_second_arm_preview_routing(self):
        trial("vision", False, arm="psm2")

    def test_preview_and_execution_with_mocked_sources(self):
        for mode in ("liver", "vision"):
            for execute in (False, True):
                with self.subTest(mode=mode, execute=execute):
                    if execute:
                        with self.assertRaisesRegex(SystemExit, "preview-only"):
                            trial(mode, execute)
                    else:
                        result = trial(mode, execute)
                        self.assertEqual(result["follow_commands"], 0)
                        self.assertEqual(result["hold_commands"], 0)

    def test_opt_in_settle_preview_recovers(self):
        trial("vision", False, "jump", policy="settle")

    def test_sim_execution_mocked_closed_loop(self):
        trial("vision", False, sim_execute=True)

    def test_sim_execution_settle_mocked_closed_loop(self):
        trial("vision", False, "jump", policy="settle", sim_execute=True)

    def test_vision_identity_fault(self):
        trial("vision", False, "identity")

    def test_vision_jump_fault(self):
        trial("vision", False, "jump")

    def test_ik_rejection_visible_but_never_authorized(self):
        trial("vision", False, "ik")
