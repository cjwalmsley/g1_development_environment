"""Setup configuration for the g1_moveit_config ROS 2 package."""

from glob import glob
import os

from setuptools import find_packages, setup

package_name = "g1_moveit_config"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", ".setup_assistant"]),
        (
            os.path.join("share", package_name, "config"),
            [f for f in glob(os.path.join("config", "*")) if os.path.isfile(f)],
        ),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.[pxy][yma]*")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Developer",
    maintainer_email="cjw81@kent.ac.uk",
    description="Minimal MoveIt 2 configuration for the Unitree G1 upper body",
    license="Apache-2.0",
    tests_require=["pytest"],
)
