from setuptools import setup

package_name = "liver_tracking_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS2 nodes for stereo liver tracking (perception, replay, interface checks, controller target bridge)",
    license="Undeclared",
    entry_points={
        "console_scripts": [
            "stereo_replay = liver_tracking_ros.stereo_replay:main",
            "stereo_timing_audit = liver_tracking_ros.stereo_timing_audit:main",
            "target_bridge = liver_tracking_ros.target_bridge:main",
            "target_recorder = liver_tracking_ros.target_recorder:main",
            "aruco_tracker = liver_tracking_ros.aruco_tracker:main",
            "charuco_tracker = liver_tracking_ros.charuco_tracker:main",
        ],
    },
)
