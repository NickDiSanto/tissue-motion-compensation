"""The transport layer retains image acquisition stamps and colour-grid geometry."""

from builtin_interfaces.msg import Time
import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo, Image

from liver_tracking.reference.rgbd import calibration_from_camera_info, check_depth_on_colour_grid
from liver_tracking_rigid.rgbd_capture import depth_array, info_dict
from liver_tracking_ros.ros_util import bgr_to_image, image_to_bgr, stamp_key


def test_bgr_transport_preserves_native_camera_stamp_and_pixel_order():
    data = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    msg = bgr_to_image(data, Time(sec=2, nanosec=30), "left_optical")
    assert msg.header.frame_id == "left_optical"
    assert stamp_key(msg.header.stamp) == 2_000_000_030
    np.testing.assert_array_equal(image_to_bgr(msg), data)


def test_colour_and_depth_camera_info_share_the_same_pixel_grid():
    msg = CameraInfo(width=640, height=480, distortion_model="plumb_bob",
                     k=[600., 0., 320., 0., 600., 240., 0., 0., 1.], d=[0.] * 5)
    msg.header.frame_id = "colour_optical"
    record = info_dict(msg)
    calibration = calibration_from_camera_info(record, source="synthetic CameraInfo")
    check_depth_on_colour_grid(calibration, record)
    depth = Image(width=2, height=2, encoding="16UC1", step=4)
    expected = np.array([[0, 420], [421, 422]], dtype=np.uint16)
    depth.data = expected.tobytes()
    np.testing.assert_array_equal(depth_array(depth), expected)


def test_bgr_transport_accepts_row_padding_and_rejects_short_payload():
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    msg = bgr_to_image(pixels, Time(), "left_optical")
    msg.step = 8
    padded = np.zeros((2, msg.step), dtype=np.uint8)
    padded[:, :6] = pixels.reshape(2, 6)
    msg.data = padded.tobytes()
    np.testing.assert_array_equal(image_to_bgr(msg), pixels)
    msg.data = padded.tobytes()[:-1]
    with pytest.raises(ValueError, match="payload length"):
        image_to_bgr(msg)
