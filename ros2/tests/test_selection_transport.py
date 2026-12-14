"""Exercise actual node handlers with messages and mocked publishers, without DDS or devices."""

from types import SimpleNamespace
from threading import Condition, Lock
from unittest.mock import Mock

import numpy as np
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped

from liver_tracking.targeting.revisions import SelectionRevision
from liver_tracking.targeting.selector import SelectorModel
from liver_tracking_rigid.rigid_tracker_node import RigidTrackerNode
from liver_tracking_rigid.target_selector import TargetSelector
from liver_tracking_ros.ros_util import bgr_to_image


def diagnostic(revision):
    values = {"event": "reference_ready", "reference_id": revision.reference_id or "", **revision.values()}
    return DiagnosticArray(status=[DiagnosticStatus(values=[KeyValue(key=k, value=v) for k, v in values.items()])])


def image(generation):
    return bgr_to_image(np.zeros((32, 32, 3), dtype=np.uint8), Time(nanosec=generation * 1000), "camera")


def test_click_queued_on_old_image_is_rejected_after_new_reference():
    node = SimpleNamespace(cv=Condition(), selections=[], selection_requests={},
                           selection=SelectionRevision(20, "1"), publish_status=Mock(),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time)),
                           rt=SimpleNamespace(select_target=Mock()))
    msg = PointStamped()
    msg.header.frame_id, msg.header.stamp.sec = "tool_1", 1
    msg.point.x, msg.point.y, msg.point.z = 10.0, 10.0, 20.0
    RigidTrackerNode.on_select(node, msg)
    node.selection = SelectionRevision(22, "2")
    RigidTrackerNode.apply_selection(node, *node.selections.pop())
    node.rt.select_target.assert_not_called()
    assert node.publish_status.call_args.args[-1]["event"] == "target_selection_refused"


def test_display_rejects_obsolete_and_out_of_order_reference_images():
    node = SimpleNamespace(lock=Lock(), model=SelectorModel(scale=1.0), reference=None, overlay=None,
                           selection_revision=None, reference_snapshot=None, support_snapshot=None,
                           displayed_generation=None, pending_requests={}, pending_reference_generation=None,
                           last_request_ns=0, pub_select=Mock())
    node._sync_reference = lambda: TargetSelector._sync_reference(node)
    r1, r2 = SelectionRevision(20, "1"), SelectionRevision(22, "2")
    TargetSelector.on_reference(node, image(20))  # image arrives before its status
    assert node.reference is None
    TargetSelector.on_tracker(node, diagnostic(r1))
    TargetSelector.frame(node)
    TargetSelector.click(node, 10, 10)
    assert node.pub_select.publish.call_args.args[0].point.z == 20.0
    TargetSelector.on_tracker(node, diagnostic(r2))
    TargetSelector.on_reference(node, image(20))  # delayed latched message
    TargetSelector.click(node, 10, 10)
    assert node.pub_select.publish.call_count == 1
    TargetSelector.on_reference(node, image(22))
    TargetSelector.click(node, 10, 10)  # new image hasn't been displayed yet
    assert node.pub_select.publish.call_count == 1
    TargetSelector.frame(node)
    TargetSelector.click(node, 10, 10)
    assert node.pub_select.publish.call_args.args[0].point.z == 22.0
    assert node.pub_select.publish.call_count == 2
