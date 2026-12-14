import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

import cv2
import numpy as np


def ros_image_to_cv2(msg):
    """Convert ROS Image to OpenCV without cv_bridge."""

    encoding = msg.encoding.lower()

    if encoding in ('rgb8', 'bgr8'):
        channels = 3
    elif encoding in ('rgba8', 'bgra8'):
        channels = 4
    elif encoding in ('mono8', '8uc1'):
        channels = 1
    else:
        raise ValueError(f'Unsupported encoding: {encoding}')

    # Respect row stride, including possible padding
    image = np.frombuffer(msg.data, dtype=np.uint8)
    image = image.reshape(msg.height, msg.step)
    image = image[:, :msg.width * channels]

    if channels == 1:
        image = image.reshape(msg.height, msg.width)
    else:
        image = image.reshape(
            msg.height, msg.width, channels
        )

    if encoding == 'rgb8':
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    elif encoding == 'rgba8':
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)

    elif encoding == 'bgra8':
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    elif channels == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return image.copy()


def rotation_matrix_to_quaternion(R):
    """Convert rotation matrix to quaternion [x, y, z, w]."""

    trace = np.trace(R)

    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0

        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s

    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:

        s = np.sqrt(
            1.0 + R[0, 0] - R[1, 1] - R[2, 2]
        ) * 2.0

        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s

    elif R[1, 1] > R[2, 2]:

        s = np.sqrt(
            1.0 + R[1, 1] - R[0, 0] - R[2, 2]
        ) * 2.0

        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s

    else:

        s = np.sqrt(
            1.0 + R[2, 2] - R[0, 0] - R[1, 1]
        ) * 2.0

        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw])

    return q / np.linalg.norm(q)


class CharucoTracker(Node):
    def __init__(self):
        super().__init__('aruco_tracker')
        self.tf_broadcaster = TransformBroadcaster(self)
        self.declare_parameter('marker_id', 4)
        self.declare_parameter('marker_length', 0.016)
        self.marker_id = self.get_parameter('marker_id').value
        s = self.get_parameter('marker_length').value / 2.0
        self.object_points = np.array([[-s,s,0],[s,s,0],[s,-s,0],[-s,-s,0]], dtype=np.float64)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.camera_matrix = None
        self.dist_coeffs = None
        self.info_sub = self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.camera_info_callback, qos_profile_sensor_data)
        self.image_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, qos_profile_sensor_data)
        self.get_logger().info(f'Tracking fixed ArUco ID {self.marker_id}')

    def camera_info_callback(self, msg):
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3,3)
        self.dist_coeffs = np.asarray(msg.d, dtype=np.float64)
        self.info_frame = msg.header.frame_id
        self.info_size = (msg.width, msg.height)

    def image_callback(self, msg):
        if self.camera_matrix is None or self.camera_matrix[0,0] <= 0:
            return
        if msg.header.frame_id != self.info_frame or (msg.width,msg.height) != self.info_size:
            return
        image = ros_image_to_cv2(msg)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        status = f'Waiting for marker {self.marker_id}'
        color = (0,0,255)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            matches = np.flatnonzero(ids.ravel() == self.marker_id)
            if len(matches) == 1:
                pts = corners[matches[0]].reshape(4,2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(self.object_points, pts, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok and np.isfinite(tvec).all() and tvec[2,0] > 0:
                    projected, _ = cv2.projectPoints(self.object_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
                    error = np.sqrt(np.mean(np.sum((pts-projected.reshape(4,2))**2, axis=1)))
                    status = f'ID {self.marker_id} | Z={tvec[2,0]:.3f} m | RMS={error:.2f} px'
                    if error < 1.0:
                        self.publish_transform(msg, rvec, tvec)
                        cv2.drawFrameAxes(image, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.012)
                        color = (0,255,0)
                    else:
                        status += ' | TF rejected'
        cv2.putText(image, status, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imshow('ArUco Tracking', image)
        cv2.waitKey(1)

    def publish_transform(self, msg, rvec, tvec):

        R, _ = cv2.Rodrigues(rvec)

        quaternion = rotation_matrix_to_quaternion(R)

        translation = tvec.flatten()

        transform = TransformStamped()

        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = msg.header.frame_id
        transform.child_frame_id = f'aruco_marker_{self.marker_id}'

        transform.transform.translation.x = float(
            translation[0]
        )

        transform.transform.translation.y = float(
            translation[1]
        )

        transform.transform.translation.z = float(
            translation[2]
        )

        transform.transform.rotation.x = float(
            quaternion[0]
        )

        transform.transform.rotation.y = float(
            quaternion[1]
        )

        transform.transform.rotation.z = float(
            quaternion[2]
        )

        transform.transform.rotation.w = float(
            quaternion[3]
        )

        self.tf_broadcaster.sendTransform(transform)


def main():

    rclpy.init()
    node = CharucoTracker()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()