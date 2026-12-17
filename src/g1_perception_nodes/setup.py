"""Setup configuration for the g1_perception_nodes ROS 2 package."""

import os
from glob import glob

from setuptools import find_packages, setup

package_name = "g1_perception_nodes"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.[pxy][yma]*")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Developer",
    maintainer_email="cjw81@kent.ac.uk",
    description="Portable ROS 2 Humble 2D Item perception package for the Unitree G1",
    license="GPL-3.0-only",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "yolo_detector_node = g1_perception_nodes.yolo_detector_node:main",
            "extract_training_frames = g1_perception_nodes.extract_training_frames:main",
            "prepare_yolo_dataset = g1_perception_nodes.prepare_yolo_dataset:main",
        ],
    },
)
