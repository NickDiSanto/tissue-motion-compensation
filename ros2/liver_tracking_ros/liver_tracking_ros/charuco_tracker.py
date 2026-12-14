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
        super().__init__('charuco_tracker')

        self.tf_broadcaster = TransformBroadcaster(self)

        # Your physical ChArUco board
        self.squares_x = 4
        self.squares_y = 12
        self.square_length = 0.020
        self.marker_length = 0.016

        self.aruco = cv2.aruco

        self.dictionary = self.aruco.getPredefinedDictionary(
            self.aruco.DICT_4X4_50
        )

        # Support older and newer OpenCV versions
        if hasattr(self.aruco, 'CharucoBoard_create'):

            self.board = self.aruco.CharucoBoard_create(
                self.squares_x,
                self.squares_y,
                self.square_length,
                self.marker_length,
                self.dictionary
            )

        else:

            self.board = self.aruco.CharucoBoard(
                (self.squares_x, self.squares_y),
                self.square_length,
                self.marker_length,
                self.dictionary
            )

            if hasattr(self.board, 'setLegacyPattern'):
                self.board.setLegacyPattern(True)

        # Initialize the modern ChArUco detector before subscribing.
        self.charuco_detector = self.aruco.CharucoDetector(self.board)

        self.camera_matrix = None
        self.dist_coeffs = None

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.camera_info_callback,
            qos_profile_sensor_data
        )

        self.image_sub = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'ChArUco tracker started without cv_bridge or SciPy'
        )

    def camera_info_callback(self, msg):

        self.camera_matrix = np.array(
            msg.k, dtype=np.float64
        ).reshape(3, 3)

        self.dist_coeffs = np.array(
            msg.d, dtype=np.float64
        )

    def image_callback(self, msg):

        if self.camera_matrix is None:
            return

        try:
            image = ros_image_to_cv2(msg)

        except ValueError as e:
            self.get_logger().error(str(e))
            return

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        # Modern OpenCV ChArUco detection API
        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            self.charuco_detector.detectBoard(gray)
        )

        # Draw individual ArUco markers
        if marker_ids is not None and len(marker_ids) > 0:

            cv2.aruco.drawDetectedMarkers(
                image,
                marker_corners,
                marker_ids
            )

        # Check detected ChArUco corners
        if charuco_ids is not None and len(charuco_ids) >= 6:

            cv2.aruco.drawDetectedCornersCharuco(
                image,
                charuco_corners,
                charuco_ids
            )

            # Obtain corresponding 3D board points
            # and 2D image points
            object_points, image_points = (
                self.board.matchImagePoints(
                    charuco_corners,
                    charuco_ids
                )
            )

            # Estimate board pose using PnP
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success and tvec[2, 0] > 0:

                # Refine estimated pose
                rvec, tvec = cv2.solvePnPRefineLM(
                    object_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    rvec,
                    tvec
                )

                # Calculate reprojection error
                projected_points, _ = cv2.projectPoints(
                    object_points,
                    rvec,
                    tvec,
                    self.camera_matrix,
                    self.dist_coeffs
                )

                residuals = (
                    image_points.reshape(-1, 2)
                    - projected_points.reshape(-1, 2)
                )

                reprojection_error = np.sqrt(
                    np.mean(
                        np.sum(residuals ** 2, axis=1)
                    )
                )

                # Draw coordinate axes
                cv2.drawFrameAxes(
                    image,
                    self.camera_matrix,
                    self.dist_coeffs,
                    rvec,
                    tvec,
                    0.04
                )

                x, y, z = tvec.flatten()

                # Display board position
                cv2.putText(
                    image,
                    f'X: {x:.3f} Y: {y:.3f} Z: {z:.3f} m',
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # Display number of detected corners
                cv2.putText(
                    image,
                    f'Corners: {len(charuco_ids)}/33',
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # Display reprojection error
                cv2.putText(
                    image,
                    f'Reprojection error: {reprojection_error:.3f} px',
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # Publish only sufficiently accurate poses
                if reprojection_error < 1.0:

                    self.publish_transform(
                        msg,
                        rvec,
                        tvec
                    )

                else:

                    cv2.putText(
                        image,
                        'High reprojection error - TF rejected',
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

        else:

            cv2.putText(
                image,
                'ChArUco board not detected',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow('ChArUco Tracking', image)
        cv2.waitKey(1)

    def publish_transform(self, msg, rvec, tvec):

        R, _ = cv2.Rodrigues(rvec)

        quaternion = rotation_matrix_to_quaternion(R)

        translation = tvec.flatten()

        transform = TransformStamped()

        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = msg.header.frame_id
        transform.child_frame_id = 'charuco_board'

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