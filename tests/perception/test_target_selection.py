"""Interactive anatomical target selection: RigidRuntime.select_target (a reference pixel lifted to the
reference surface, moved by every pose) and the selector's display / input logic (targeting/selector.py)."""

import json

import numpy as np
import pytest

import tests.perception.test_rigid_runtime as trt
from liver_tracking.targeting.selector import SelectorModel
from liver_tracking.targeting.revisions import SelectionRevision
from liver_tracking.targeting.bridge import Observation, TargetBridge, TargetSpec

F, Z = trt.F, trt.Z


def _true_point(u, v):
    """The plane z = Z seen at reference pixel (u, v) (the synthetic scene is exact)."""
    return np.array([(u - trt.W / 2) * Z / F, (v - trt.H / 2) * Z / F, Z])


@pytest.fixture()
def rt():
    r = trt._runtime(reference_frames=5)
    img, stamp = trt._scene(), 0.0
    for _ in range(5):
        stamp += 0.05
        trt._feed(r, img, np.eye(4), stamp)
    assert r.reference_id == 1
    r._stamp, r._img = stamp, img
    return r


def test_two_selected_targets_have_metric_reference_points_and_follow_translation_and_rotation(rt):
    picks = {"tool_1": (250.0, 200.0), "tool_2": (420.0, 300.0)}
    for name, px in picks.items():
        info = rt.select_target(name, px)
        assert info["reference_id"] == 1 and info["snap_px"] < 1.5
        assert np.linalg.norm(rt.targets[name] - _true_point(*px)) < 0.001          # metres, within 1 mm
    assert {"tool_1", "tool_2"} <= set(rt.targets)
    stamp = rt._stamp
    for T in (trt._pose(t_mm=(4, -3, 2)), trt._pose(rot_deg=(0, 0, 8), t_mm=(2, 1, 0))):
        for _ in range(3):                                       # a few images so the pose settles on this motion
            stamp += 0.1
            out = [o for o in trt._feed(rt, rt._img, T, stamp) if o.kind == "pose"]
        o = out[-1]
        assert o.valid and {"tool_1", "tool_2"} <= set(o.targets)
        for name, px in picks.items():
            truth = T[:3, :3] @ _true_point(*px) + T[:3, 3]
            assert np.linalg.norm(o.targets[name]["now"] - truth) < 0.0015
        # under rotation the two targets move differently: the bridge must not use the translation alone
        d1, d2 = (o.targets[n]["displacement"] for n in picks)
        if abs(np.degrees(np.arccos((np.trace(T[:3, :3]) - 1) / 2))) > 1:
            assert np.linalg.norm(d1 - d2) > 0.002


def test_selection_is_refused_off_the_liver_without_a_reference_and_cleared_by_a_new_reference(rt):
    with pytest.raises(ValueError, match="no liver surface"):
        rt.select_target("tool_1", (5.0, 5.0))                 # background corner: never an invented depth
    with pytest.raises(ValueError, match="outside"):
        rt.select_target("tool_1", (5000.0, 5.0))
    with pytest.raises(ValueError, match="names"):
        rt.select_target("tool 1/x", (250.0, 200.0))
    rt.select_target("tool_1", (250.0, 200.0))
    rt.capture_reference()
    with pytest.raises(ValueError, match="no reference"):
        rt.select_target("tool_2", (250.0, 200.0))
    stamp = rt._stamp
    for _ in range(5):
        stamp += 0.05
        trt._feed(rt, rt._img, np.eye(4), stamp)
    assert rt.reference_id == 2 and "tool_1" not in rt.targets     # selections are not carried to a new reference
    assert rt.reference_image() is not None and rt.reference_image().shape == (trt.H, trt.W, 3)


def test_selected_targets_reach_the_bridge_as_two_targets_with_distinct_topics_and_ids(rt):
    """The bridge's anchor_from_target takes the tracker's published target_<name>_* at arming."""
    rt.select_target("tool_1", (250.0, 200.0))
    rt.select_target("tool_2", (420.0, 300.0))
    T = trt._pose(t_mm=(3, 0, 0))
    o = [o for o in trt._feed(rt, rt._img, T, rt._stamp + 0.1) if o.kind == "pose"][-1]
    values = {"event": "pose", "valid": "True", "reference_id": "1", **SelectionRevision(1, "1").values()}
    for n, t in o.targets.items():
        values.update({f"target_{n}_{a}_m": str(c) for a, c in zip("xyz", t["now"])})
    br = TargetBridge("rigid", np.eye(3), [TargetSpec("tool_1", "/liver_tracking/target", anchor_from_target="tool_1"),
                                           TargetSpec("tool_2", "/liver_tracking/target_2", anchor_from_target="tool_2")],
                      output_frame="stereo_rect_left_optical")
    stamp_ns = int(1e9)
    br.update(Observation(stamp_ns, "1", True, o.T[:3, :3], o.T[:3, 3], values=values), 1.0)
    ok, why, msgs = br.arm(1.01)
    assert ok, why
    by_topic = {m.topic: json.loads(m.data) for m in msgs}
    assert set(by_topic) == {"/liver_tracking/target", "/liver_tracking/target_2"}
    assert by_topic["/liver_tracking/target"]["target_id"] == "tool_1/ref1/arm1"
    assert by_topic["/liver_tracking/target_2"]["target_id"] == "tool_2/ref1/arm1"
    np.testing.assert_allclose(by_topic["/liver_tracking/target_2"]["position"], o.targets["tool_2"]["now"], atol=1e-9)
    out = br.perception_event({"event": "capture_requested", "reference_id": None, **SelectionRevision(2).values()})        # recapture disarms BOTH
    assert br.state == "disarmed" and sorted(json.loads(m.data)["valid"] for m in out) == [False, False]


def test_selector_maps_keys_and_clicks_and_draws_only_confirmed_targets():
    m = SelectorModel(scale=0.5)
    assert m.click(10, 10) is None                                # no reference yet
    m.new_reference("1", (960, 540))
    assert m.key("2") is None and m.active == "tool_2"
    assert m.click(100, 50) == ("tool_2", 200.0, 100.0)            # display -> reference pixels
    assert m.click(600, 50) is None                               # the live panel is not clickable
    assert m.key("A") == "arm_bridge" and m.key("D") == "disarm_bridge" and m.key("c") == "capture_reference"
    assert m.key("x") is None
    assert not m.confirmed                                        # a request is not a selection
    m.tracker_status({"event": "target_selected", "target": "tool_2", "reference_id": "1", "pixel_u": "200", "pixel_v": "100"})
    m.tracker_status({"event": "target_selected", "target": "tool_1", "reference_id": "0", "pixel_u": "1", "pixel_v": "1"})
    assert m.confirmed == {"tool_2": (200.0, 100.0)}             # another reference's confirmation is ignored
    img = m.compose(np.zeros((540, 960, 3), np.uint8), None)
    assert img.shape[1] == 960 and img.shape[0] > 270             # two panels at half scale + status lines
    m.tracker_status({"event": "reset"})
    assert m.confirmed == {} and m.reference_size is None
    m.new_reference("2", (960, 540))
    assert m.confirmed == {}


def test_selector_states_never_imply_current_tracking_or_motion_authorization():
    import numpy as np
    m = SelectorModel()
    assert m.tracking_state(0.0)[0].startswith("TRACKING: NO DATA") and "NONE" in m.reference_state()[0]
    m.tracker_status({"event": "collecting_reference", "message": "7/25 still pairs"}, now=1.0)
    assert "INITIALIZING 7/25" in m.reference_state()[0] and "STILL" in m.next_step(1.0)
    m.new_reference("1", (960, 540))
    m.set_support(np.pad(np.ones((300, 500), bool), ((100, 140), (200, 260))))
    m.tracker_status({"event": "heartbeat", "state": "tracking", "tracker_state": "tracking", "pose_age_s": "0.08"}, now=2.0)
    assert m.tracking_state(2.5)[2] and not m.tracking_state(5.0)[2]               # status not received for > 2 s: STALE
    assert "STALE" in m.tracking_state(5.0)[0]
    m.tracker_status({"event": "heartbeat", "state": "lost", "tracker_state": "lost", "pose_age_s": "1.7"}, now=6.0)
    assert m.tracking_state(6.1)[0].startswith("TRACKING: LOST") and "do not arm" in m.next_step(6.1).lower() or \
        "Select" in m.next_step(6.1)
    assert m.click(10, 10) == ("tool_1", 10.0, 10.0) and "no reference depth" in m.message      # outside the depth region
    m.tracker_status({"event": "target_selection_refused", "target": "tool_1", "message": "no liver surface within 6 px"}, now=6.2)
    assert m.target_state("tool_1")[0] == "PSM1: REFUSED" and "tool_1" not in m.pending
    for n, (u, v) in (("tool_1", (300, 200)), ("tool_2", (600, 300))):
        m.tracker_status({"event": "target_selected", "target": n, "reference_id": "1", "pixel_u": str(u), "pixel_v": str(v),
                          "reference_z_m": "0.213"}, now=6.3)
    assert m.target_state("tool_2")[0] == "PSM2: CONFIRMED (depth 213 mm)"
    assert "do not arm" in m.next_step(6.4).lower()                             # both selected but tracking lost
    m.tracker_status({"event": "heartbeat", "state": "tracking", "tracker_state": "tracking", "pose_age_s": "0.1"}, now=7.0)
    assert "press A" in m.next_step(7.1)
    m.bridge_status({"state": "armed", "target_ids": "tool_1/ref1/arm1,tool_2/ref1/arm1"}, now=7.2)
    assert m.publication_state(7.3)[0].startswith("PUBLICATION: ARMED") and "restart the controllers" in m.next_step(7.3)
    img = m.compose(np.zeros((540, 960, 3), np.uint8), np.full((540, 960, 3), 200, np.uint8), now=7.3)
    assert img.shape[1] == 1920                                                     # the overlay is old (never received): greyed
    m.tracker_status({"event": "capture_requested"}, now=8.0)
    assert "INITIALIZING" in m.reference_state()[0] and m.confirmed == {} and "cleared" in m.next_step(8.0).lower()


def test_selector_restored_after_a_restart_from_the_trackers_heartbeat(rt):
    rt.select_target("tool_1", (250.0, 200.0))
    assert rt.selections["tool_1"][:2] == (250.0, 200.0)
    m = SelectorModel()
    m.new_reference("1", (640, 480))
    m.tracker_status({"event": "heartbeat", "reference_id": "1", "selected_tool_1": "250.0 200.0 0.15000"}, now=1.0)
    m.tracker_status({"event": "heartbeat", "reference_id": "0", "selected_tool_2": "1 1 0.2"}, now=1.0)
    assert m.confirmed == {"tool_1": (250.0, 200.0)} and m.target_state("tool_1")[0] == "PSM1: CONFIRMED (depth 150 mm)"
    rt.capture_reference()
    assert rt.selections == {}


def test_one_instrument_session_has_one_key_one_target_and_never_asks_for_a_second(rt):
    """Single-arm demonstration: selector targets=("tool_1",), the one-target bridge config. Nothing asks
    for (or publishes) a dummy second target; the ids, validity and disarm-on-recapture are unchanged."""
    m = SelectorModel(targets=("tool_1",), labels={"tool_1": "KUKA"})
    assert m.active == "tool_1" and m.key("2") is None and m.active == "tool_1" and "1 target" in m.message
    m.new_reference("1", (640, 480))
    m.tracker_status({"event": "heartbeat", "state": "tracking", "tracker_state": "tracking", "pose_age_s": "0.1",
                      "reference_id": "1"}, now=1.0)
    assert "Select KUKA:" in m.next_step(1.1) and "and" not in m.next_step(1.1).split(":")[0]
    m.tracker_status({"event": "target_selected", "target": "tool_1", "reference_id": "1", "pixel_u": "250", "pixel_v": "200",
                      "reference_z_m": "0.15"}, now=1.2)
    m.bridge_status({"state": "disarmed", "targets": "tool_1"}, now=1.2)
    assert "press A" in m.next_step(1.3) and "marker follows" in m.next_step(1.3)
    assert len(m.compose(np.zeros((480, 640, 3), np.uint8), None, now=1.3).shape) == 3
    assert m.help_line().startswith("1: choose the KUKA target")
    m.bridge_status({"state": "disarmed", "targets": "tool_1,tool_2"}, now=1.4)        # two-target bridge: mismatch
    assert m.next_step(1.5).startswith("Do not arm") and "tool_1,tool_2" in m.next_step(1.5)
    two = SelectorModel()                                                              # the default is unchanged
    assert two.targets == ("tool_1", "tool_2") and two.key("2") is None and two.active == "tool_2"
    with pytest.raises(ValueError):
        SelectorModel(targets=("tool_1", "tool_1"))

    rt.select_target("tool_1", (250.0, 200.0))
    o = [o for o in trt._feed(rt, rt._img, trt._pose(t_mm=(2, 0, 0)), rt._stamp + 0.1) if o.kind == "pose"][-1]
    values = {"event": "pose", "valid": "True", "reference_id": "1", **SelectionRevision(1, "1").values()}
    for n, t in o.targets.items():
        values.update({f"target_{n}_{a}_m": str(c) for a, c in zip("xyz", t["now"])})
    br = TargetBridge("rigid", np.eye(3), [TargetSpec("tool_1", "/liver_tracking/target", anchor_from_target="tool_1")],
                      output_frame="stereo_rect_left_optical", require_selection=True)
    assert br.status(0.0)["targets"] == "tool_1"
    br.update(Observation(int(1e9), "1", True, o.T[:3, :3], o.T[:3, 3], values=values), 1.0)
    ok, why, _ = br.arm(1.01)
    assert not ok and "not selected" in why                                            # no selection reported yet
    selected = SelectionRevision(1, "1", 1, frozenset({"tool_1"})).values()
    br.perception_event({"event": "heartbeat", "reference_id": "1", **selected})
    assert not br.arm(1.02)[0]
    br.update(Observation(1_025_000_000, "1", True, o.T[:3, :3], o.T[:3, 3], values={**values, **selected}), 1.025)
    ok, why, msgs = br.arm(1.03)
    assert ok, why
    assert [json.loads(x.data)["target_id"] for x in msgs] == ["tool_1/ref1/arm1"]     # exactly one message per update
    np.testing.assert_allclose(json.loads(msgs[0].data)["position"], o.targets["tool_1"]["now"], atol=1e-9)
    out = br.perception_event({"event": "capture_requested", "reference_id": None, **SelectionRevision(2).values()})
    assert br.state == "disarmed" and [json.loads(x.data)["valid"] for x in out] == [False]
    assert br.status(2.0)["selected"] == ""                                            # selections of the old reference gone


def test_require_selection_refuses_an_unselected_configured_target_in_a_two_target_session():
    """Two targets, only tool_1 selected: the configured default pixel of tool_2 must not be armed."""
    specs = [TargetSpec("tool_1", "/a", anchor_from_target="tool_1"), TargetSpec("tool_2", "/b", anchor_from_target="tool_2")]
    values = {"event": "pose", "valid": "True", "reference_id": "3",
              **{f"target_{n}_{a}_m": "0.1" for n in ("tool_1", "tool_2") for a in "xyz"}}
    one = SelectionRevision(3, "3", 1, frozenset({"tool_1"}))
    both = SelectionRevision(3, "3", 2, frozenset({"tool_1", "tool_2"}))
    for require, expect in ((False, True), (True, False)):
        br = TargetBridge("rigid", np.eye(3), specs, require_selection=require)
        br.update(Observation(int(1e9), "3", True, values={**values, **one.values()}), 1.0)
        ok, why, _ = br.arm(1.01)
        assert ok is expect, why
    br.perception_event({"event": "target_selected", "reference_id": "3", **both.values()})
    assert not br.arm(1.02)[0]
    br.perception_event({"event": "heartbeat", "reference_id": "2", **SelectionRevision(2, "2").values()})
    br.update(Observation(int(1.02e9), "3", True, values={**values, **both.values()}), 1.025)
    assert br.arm(1.03)[0]
    with pytest.raises(ValueError):
        TargetBridge("icp", np.eye(3), specs, require_selection=True)


def test_selector_letter_shortcuts_are_case_insensitive():
    """Both cases of every letter shortcut give the same action (a / A arm, d / D disarm, ...); digits and Esc are
    unchanged, unknown letters stay unknown in both cases, and a letter never changes the active target."""
    m = SelectorModel(scale=0.5)
    expected = {"a": "arm_bridge", "d": "disarm_bridge", "c": "capture_reference", "r": "reset", "q": "quit"}
    for ch, action in expected.items():
        assert m.key(ch) == action and m.key(ch.upper()) == action
    assert m.key("\x1b") == "quit"
    assert m.key("x") is None and m.key("X") is None
    assert m.key("2") is None and m.active == "tool_2"
    assert m.key("A") == "arm_bridge" and m.active == "tool_2"
    one = SelectorModel(targets=("tool_1",))
    assert one.key("a") == one.key("A") == "arm_bridge" and one.key("d") == one.key("D") == "disarm_bridge"


@pytest.fixture()
def configured_surface():
    """A supported rectangle with a depth-free margin on a 30 × 24 working image."""
    from liver_tracking.geometry.camera import Camera
    from liver_tracking.reference.surface import ReferenceSurface

    v, u = np.mgrid[:24, :30]
    xyz = np.stack((u / 1000, v / 1000, np.full(u.shape, 0.2)), axis=-1)
    xyz[(u < 10) | (u >= 24) | (v < 7) | (v >= 21)] = np.nan
    camera = Camera(np.eye(3), 0.5, (30, 24))
    return ReferenceSurface(xyz, camera)


def test_configured_pixels_use_full_resolution_centres_and_working_pixel_snap_limit(configured_surface):
    from liver_tracking.targeting.anatomy import pixel_targets

    targets = pixel_targets({"interior": (32.5, 20.5), "boundary": (8.5, 20.5)}, configured_surface, (60, 48))
    np.testing.assert_array_equal(targets["interior"], configured_surface.X[10, 16])
    np.testing.assert_array_equal(targets["boundary"], configured_surface.X[10, 10])
    with pytest.raises(ValueError, match="within 6 working px"):
        pixel_targets({"too_far": (8.4, 20.5)}, configured_surface, (60, 48))


@pytest.mark.parametrize(("pixel", "error"), [
    ((float("nan"), 20), "finite"),
    ((15, float("inf")), "finite"),
    ((-0.01, 20), "outside"),
    ((60, 20), "outside"),
    ((15, 48), "outside"),
    ((0, 0), "within 6 working px"),
])
def test_configured_pixels_reject_invalid_coordinates(configured_surface, pixel, error):
    from liver_tracking.targeting.anatomy import pixel_targets

    with pytest.raises(ValueError, match=f"configured target 'tip'.*{error}"):
        pixel_targets({"tip": pixel}, configured_surface, (60, 48))


def test_configured_full_resolution_edge_pixel_can_reach_the_first_working_pixel(configured_surface):
    from liver_tracking.targeting.anatomy import pixel_targets

    configured_surface.X[0, 0] = [0.001, 0.002, 0.2]
    targets = pixel_targets({"edge": (0, 0)}, configured_surface, (60, 48))
    np.testing.assert_array_equal(targets["edge"], configured_surface.X[0, 0])


def test_invalid_configured_target_refuses_the_entire_stereo_reference():
    runtime = trt._runtime(reference_frames=1, target_source="config")
    runtime.cfg = {**runtime.cfg, "targets": {"pixels": {"valid": (250, 200), "bad": (-1, 200)}}}
    scene = trt._scene()
    output = trt._feed(runtime, scene, np.eye(4), 1.0)
    failure, = [o for o in output if o.values.get("event") == "reference_failed"]
    assert "configured target 'bad'" in failure.message
    assert runtime.state == "waiting" and runtime.reference_id is None and not runtime.targets
    assert trt._feed(runtime, scene, np.eye(4), 1.1) == []
