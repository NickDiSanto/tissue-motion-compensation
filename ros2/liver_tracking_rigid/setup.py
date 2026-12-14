from setuptools import setup

package_name = "liver_tracking_rigid"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/rigid_replay.launch.py", "launch/live.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Anchored rigid feature tracker (experimental candidate): ROS2 node and replay tools",
    license="Undeclared",
    entry_points={
        "console_scripts": [
            "rigid_tracker = liver_tracking_rigid.rigid_tracker_node:main",
            "fault_injector = liver_tracking_rigid.fault_injector:main",
            "rigid_health = liver_tracking_rigid.rigid_health:main",
            "target_selector = liver_tracking_rigid.target_selector:main",
            "rgbd_capture = liver_tracking_rigid.rgbd_capture:main",
        ],
    },
)
