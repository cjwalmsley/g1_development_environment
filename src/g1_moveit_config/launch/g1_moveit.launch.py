"""Launch file for Unitree G1 upper-body MoveIt 2 planning and visualisation."""

import os

from ament_index_python.packages import get_package_share_directory
from g1_moveit_config.dds_env import check_cyclonedds_online
from g1_moveit_config.scene_initial_positions import SceneInitialPositionsSubstitution
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    LogInfo,
    SetEnvironmentVariable,
    UnsetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.substitutions import (
    Command,
    EqualsSubstitution,
    LaunchConfiguration,
    NotEqualsSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    """Generate the G1 MoveIt 2 launch description."""
    pkg_share = get_package_share_directory("g1_moveit_config")

    moveit_config = (
        MoveItConfigsBuilder("g1", package_name="g1_moveit_config")
        .robot_description(file_path="config/g1.urdf.xacro")
        .robot_description_semantic(file_path="config/g1.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .to_moveit_configs()
    )

    use_rviz_arg = DeclareLaunchArgument(
        "use_rviz",
        default_value="true",
        description="Launch RViz2 with the MoveIt MotionPlanning display",
    )
    use_fake_controllers_arg = DeclareLaunchArgument(
        "use_fake_controllers",
        default_value="true",
        description="Launch ros2_control mock controllers for offline simulation",
    )
    allow_trajectory_execution_arg = DeclareLaunchArgument(
        "allow_trajectory_execution",
        default_value="true",
        description="Allow MoveIt move_group to execute planned trajectories",
    )
    scene_arg = DeclareLaunchArgument(
        "scene",
        default_value="",
        description="Optional captured scene name to load via planning_scene_loader",
    )
    scenes_root_arg = DeclareLaunchArgument(
        "scenes_root",
        default_value="/workspace/captures",
        description="Root directory containing captured scene MoveIt export bundles",
    )
    rviz_config_arg = DeclareLaunchArgument(
        "rviz_config",
        default_value=os.path.join(pkg_share, "config", "moveit.rviz"),
        description="Path to the RViz2 MoveIt configuration file",
    )

    use_rviz = LaunchConfiguration("use_rviz")
    use_fake_controllers = LaunchConfiguration("use_fake_controllers")
    allow_trajectory_execution = LaunchConfiguration("allow_trajectory_execution")
    scene = LaunchConfiguration("scene")
    scenes_root = LaunchConfiguration("scenes_root")
    rviz_config = LaunchConfiguration("rviz_config")

    initial_positions_sub = SceneInitialPositionsSubstitution(
        scene,
        scenes_root,
        os.path.join(pkg_share, "config", "initial_positions.yaml"),
    )
    robot_description_param = {
        "robot_description": ParameterValue(
            Command(
                [
                    "xacro ",
                    os.path.join(pkg_share, "config", "g1.urdf.xacro"),
                    " initial_positions_file:=",
                    initial_positions_sub,
                ]
            ),
            value_type=str,
        )
    }
    moveit_params = dict(moveit_config.to_dict())
    moveit_params.pop("robot_description", None)

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[robot_description_param],
    )

    fallback_world_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_to_pelvis_tf",
        output="log",
        condition=IfCondition(EqualsSubstitution(scene, "")),
        arguments=[
            "--x",
            "0.0",
            "--y",
            "0.0",
            "--z",
            "0.793",
            "--qx",
            "0.0",
            "--qy",
            "0.0",
            "--qz",
            "0.0",
            "--qw",
            "1.0",
            "--frame-id",
            "world",
            "--child-frame-id",
            "pelvis",
        ],
    )

    planning_scene_loader_node = Node(
        package="g1_scene_capture",
        executable="planning_scene_loader",
        name="planning_scene_loader",
        output="screen",
        condition=IfCondition(NotEqualsSubstitution(scene, "")),
        parameters=[
            {
                "scene": scene,
                "scenes_root": scenes_root,
            }
        ],
    )

    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        output="screen",
        condition=IfCondition(use_fake_controllers),
        parameters=[
            os.path.join(pkg_share, "config", "ros2_controllers.yaml"),
        ],
        remappings=[("~/robot_description", "/robot_description")],
    )

    controller_spawner_node = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "waist_controller",
            "left_arm_controller",
            "right_arm_controller",
            "left_hand_controller",
            "right_hand_controller",
        ],
        output="screen",
        condition=IfCondition(use_fake_controllers),
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            robot_description_param,
            moveit_params,
            {
                "publish_robot_description_semantic": True,
                "allow_trajectory_execution": allow_trajectory_execution,
                "publish_planning_scene": True,
                "publish_geometry_updates": True,
                "publish_state_updates": True,
                "publish_transforms_updates": True,
                "monitor_dynamics": False,
            },
        ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        condition=IfCondition(use_rviz),
        arguments=["-d", rviz_config],
        parameters=[
            robot_description_param,
            moveit_config.robot_description_semantic,
            moveit_config.planning_pipelines,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
        ],
    )

    dds_env_actions = []
    dds_online, dds_reason = check_cyclonedds_online()
    if not dds_online:
        dds_env_actions.append(
            LogInfo(msg=f"[g1-dds] {dds_reason}; falling back to localhost-only DDS")
        )
        dds_env_actions.append(UnsetEnvironmentVariable("CYCLONEDDS_URI"))
        dds_env_actions.append(SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"))

    return LaunchDescription(
        [
            *dds_env_actions,
            use_rviz_arg,
            use_fake_controllers_arg,
            allow_trajectory_execution_arg,
            scene_arg,
            scenes_root_arg,
            rviz_config_arg,
            robot_state_publisher_node,
            fallback_world_tf_node,
            planning_scene_loader_node,
            ros2_control_node,
            controller_spawner_node,
            move_group_node,
            rviz_node,
        ]
    )
