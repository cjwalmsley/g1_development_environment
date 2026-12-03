"""Setup configuration for the g1_scene_capture ROS 2 package."""

import os
from glob import glob

from setuptools import find_packages, setup

package_name = "g1_scene_capture"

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
    description=(
        "ROS 2 workstation bag capture, TF-resolved bundle extraction, "
        "and G1 asset export"
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "extract_capture = g1_scene_capture.extract_capture:main",
            "export_g1_assets = g1_scene_capture.export_g1_assets:main",
            "planning_scene_loader = g1_scene_capture.planning_scene_loader:main",
        ],
    },
)
