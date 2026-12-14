import json
import sys
import types
import unittest
from unittest.mock import patch


class PublisherTests(unittest.TestCase):
    def test_preserves_sensor_stamp_and_refuses_string_validity(self):
        from unittest.mock import Mock

        from liver_tracking_ros.target_publisher import PerceptionTargetPublisher

        message = types.SimpleNamespace
        node = Mock()
        modules = {
            "std_msgs": types.ModuleType("std_msgs"),
            "std_msgs.msg": types.SimpleNamespace(String=message),
        }
        with patch.dict(sys.modules, modules):
            publisher = PerceptionTargetPublisher(node)
        stamp = message(sec=1800000000, nanosec=123456789)
        with self.assertRaises(ValueError):
            publisher.publish(None, stamp, "world", "point", "False", 0.5)
        publisher.publish([0.1, 0, 0], stamp, "world", "point", True, 0.9)
        packet = json.loads(
            node.create_publisher.return_value.publish.call_args.args[0].data
        )
        self.assertEqual(packet["stamp"], vars(stamp))
        self.assertEqual(packet["seq"], 0)


