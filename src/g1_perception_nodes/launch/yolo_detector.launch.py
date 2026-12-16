"""Launch file for the portable ROS 2 YOLO26 Item perception node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from g1_perception_nodes.config import PARAMETER_SPECS


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description for yolo_detector_node."""
    launch_args = [
        DeclareLaunchArgument(
            spec.name,
            default_value=spec.launch_default,
            description=spec.description,
        )
        for spec in PARAMETER_SPECS
    ]

    detector_node = Node(
        package="g1_perception_nodes",
        executable="yolo_detector_node",
        name="yolo_detector_node",
        output="screen",
        parameters=[
            {
                spec.name: ParameterValue(
                    LaunchConfiguration(spec.name), value_type=spec.value_type
                )
                for spec in PARAMETER_SPECS
            }
        ],
    )

    return LaunchDescription([*launch_args, detector_node])
