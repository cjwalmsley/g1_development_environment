"""Launch file for the portable ROS 2 YOLO26 Item perception node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description for yolo_detector_node."""
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Path to the YOLO26 model (.engine, .pt, or .onnx) inside models/",
    )
    device_arg = DeclareLaunchArgument(
        "device",
        default_value="auto",
        description="Compute device ('auto', '0', 'cpu', etc.)",
    )
    conf_threshold_arg = DeclareLaunchArgument(
        "conf_threshold",
        default_value="0.50",
        description="Minimum confidence score threshold for published Detections",
    )
    iou_threshold_arg = DeclareLaunchArgument(
        "iou_threshold",
        default_value="0.45",
        description="IoU threshold passed to the detector backend",
    )
    imgsz_arg = DeclareLaunchArgument(
        "imgsz",
        default_value="640",
        description="Square inference image size in pixels",
    )
    max_fps_arg = DeclareLaunchArgument(
        "max_fps",
        default_value="0.0",
        description="Optional maximum inference rate in Hz (0.0 means uncapped)",
    )
    publish_annotated_arg = DeclareLaunchArgument(
        "publish_annotated_image",
        default_value="true",
        description="Whether to publish /perception/annotated_image for RViz2",
    )
    item_class_names_arg = DeclareLaunchArgument(
        "item_class_names",
        default_value="",
        description="Optional JSON dict or CSV override for Item Class names",
    )

    detector_node = Node(
        package="g1_perception_nodes",
        executable="yolo_detector_node",
        name="yolo_detector_node",
        output="screen",
        parameters=[
            {
                "model_path": ParameterValue(
                    LaunchConfiguration("model_path"), value_type=str
                ),
                "device": ParameterValue(
                    LaunchConfiguration("device"), value_type=str
                ),
                "conf_threshold": ParameterValue(
                    LaunchConfiguration("conf_threshold"), value_type=float
                ),
                "iou_threshold": ParameterValue(
                    LaunchConfiguration("iou_threshold"), value_type=float
                ),
                "imgsz": ParameterValue(
                    LaunchConfiguration("imgsz"), value_type=int
                ),
                "max_fps": ParameterValue(
                    LaunchConfiguration("max_fps"), value_type=float
                ),
                "publish_annotated_image": ParameterValue(
                    LaunchConfiguration("publish_annotated_image"), value_type=bool
                ),
                "item_class_names": ParameterValue(
                    LaunchConfiguration("item_class_names"), value_type=str
                ),
            }
        ],
    )

    return LaunchDescription(
        [
            model_path_arg,
            device_arg,
            conf_threshold_arg,
            iou_threshold_arg,
            imgsz_arg,
            max_fps_arg,
            publish_annotated_arg,
            item_class_names_arg,
            detector_node,
        ]
    )
