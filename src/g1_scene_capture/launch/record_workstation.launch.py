"""Launch file for timed ROS 2 bag capture of the G1 conveyor workstation."""

from datetime import datetime
import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    OpaqueFunction,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from g1_scene_capture.bundle_contract import (
    CAPTURE_TOPICS,
    DEFAULT_LIDAR_FRAME,
    resolve_bag_output_path,
)


def _prepare_bag_parent_dir(context, timestamp):
    """Validate capture mode and create the parent directory for the bag output."""
    resolved = resolve_bag_output_path(
        output_root=LaunchConfiguration("output_root").perform(context),
        scene_name=LaunchConfiguration("scene_name").perform(context),
        mode=LaunchConfiguration("mode").perform(context),
        item_name=LaunchConfiguration("item_name").perform(context),
        bag_path=LaunchConfiguration("bag_path").perform(context),
        timestamp=timestamp,
    )
    parent = os.path.dirname(os.path.abspath(resolved))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return []


def generate_launch_description():
    """Generate the timed workstation bag recording launch description."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    scene_name_arg = DeclareLaunchArgument(
        "scene_name",
        default_value="workstation",
        description="Logical scene name used to organize captured bags",
    )
    mode_arg = DeclareLaunchArgument(
        "mode",
        default_value="static",
        description="Capture mode: 'static' (empty conveyor) or 'item' (item on belt)",
    )
    item_name_arg = DeclareLaunchArgument(
        "item_name",
        default_value="item",
        description="Item name label when mode is 'item'",
    )
    duration_sec_arg = DeclareLaunchArgument(
        "duration_sec",
        default_value="10.0",
        description="Duration in seconds before shutting down bag recording",
    )
    output_root_arg = DeclareLaunchArgument(
        "output_root",
        default_value="/workspace/captures",
        description="Root directory for scene bag outputs when bag_path is empty",
    )
    bag_path_arg = DeclareLaunchArgument(
        "bag_path",
        default_value="",
        description="Optional explicit output path for the recorded ROS 2 bag",
    )
    lidar_frame_id_arg = DeclareLaunchArgument(
        "lidar_frame_id",
        default_value=DEFAULT_LIDAR_FRAME,
        description="LiDAR frame ID override; publishes static TF if not mid360_link",
    )

    bag_output_expr = PythonExpression(
        [
            "'",
            LaunchConfiguration("bag_path"),
            "' if '",
            LaunchConfiguration("bag_path"),
            "' else ('",
            LaunchConfiguration("output_root"),
            "' + '/' + '",
            LaunchConfiguration("scene_name"),
            "' + '/bags/' + ('static_",
            timestamp,
            "' if '",
            LaunchConfiguration("mode"),
            "' == 'static' else 'item_' + '",
            LaunchConfiguration("item_name"),
            "' + '_",
            timestamp,
            "'))",
        ]
    )

    lidar_override_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="lidar_frame_override_tf",
        arguments=[
            "--x",
            "0",
            "--y",
            "0",
            "--z",
            "0",
            "--qx",
            "0",
            "--qy",
            "0",
            "--qz",
            "0",
            "--qw",
            "1",
            "--frame-id",
            DEFAULT_LIDAR_FRAME,
            "--child-frame-id",
            LaunchConfiguration("lidar_frame_id"),
        ],
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    LaunchConfiguration("lidar_frame_id"),
                    f"' != '{DEFAULT_LIDAR_FRAME}'",
                ]
            )
        ),
    )

    record_process = ExecuteProcess(
        cmd=["ros2", "bag", "record", "-o", bag_output_expr, *CAPTURE_TOPICS],
        output="screen",
    )

    shutdown_timer = TimerAction(
        period=LaunchConfiguration("duration_sec"),
        actions=[EmitEvent(event=Shutdown(reason="Capture duration elapsed"))],
    )

    return LaunchDescription(
        [
            scene_name_arg,
            mode_arg,
            item_name_arg,
            duration_sec_arg,
            output_root_arg,
            bag_path_arg,
            lidar_frame_id_arg,
            OpaqueFunction(
                function=lambda ctx: _prepare_bag_parent_dir(ctx, timestamp)
            ),
            lidar_override_tf,
            record_process,
            shutdown_timer,
        ]
    )
