"""Command-line entry points for g1_scene_reconstructor."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from g1_scene_reconstructor.mujoco_export import D435_CAMERA_NAME, export_mujoco_scene
from g1_scene_reconstructor.mujoco_runner import run_mujoco_scene
from g1_scene_reconstructor.pipeline import reconstruct_scene
from g1_scene_reconstructor.preview import preview_scene
from g1_scene_reconstructor.types import (
    ConveyorFitConfig,
    FusionConfig,
    ObstacleMeshConfig,
    ReconstructionConfig,
    RoiBounds,
    SelfFilterConfig,
)


def _build_reconstruct_parser() -> argparse.ArgumentParser:
    default_belt = ConveyorFitConfig()
    default_sf = SelfFilterConfig()
    default_obs = ObstacleMeshConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct a ROS-free raw_capture bundle into a grounded world cloud, "
            "fitted conveyor belt box, and scene_meta.yaml manifest."
        )
    )
    parser.add_argument(
        "--capture",
        required=True,
        help="Path to extracted raw_capture directory",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination scene output directory",
    )
    parser.add_argument(
        "--scene-name",
        default=None,
        help="Optional scene name override for scene_meta.yaml",
    )
    parser.add_argument(
        "--urdf",
        default=None,
        help="Optional path to G1 URDF file for FK self-filtering",
    )
    parser.add_argument(
        "--roi",
        nargs=6,
        type=float,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN", "Z_MAX"),
        default=None,
        help="Front workspace ROI bounds in world frame (meters)",
    )
    parser.add_argument(
        "--belt-thickness",
        type=float,
        default=default_belt.belt_thickness_m,
        help=(
            "Fitted conveyor belt box thickness in meters "
            f"(default: {default_belt.belt_thickness_m})"
        ),
    )
    parser.add_argument(
        "--belt-speed",
        type=float,
        default=default_belt.default_belt_speed_mps,
        help=(
            "Default belt speed in m/s written to scene_meta.yaml "
            f"(default: {default_belt.default_belt_speed_mps})"
        ),
    )
    parser.add_argument(
        "--self-filter-padding",
        type=float,
        default=default_sf.padding_m,
        help=(
            "Conservative padding around G1 links in meters "
            f"(default: {default_sf.padding_m})"
        ),
    )
    parser.add_argument(
        "--no-icp",
        action="store_true",
        help="Disable bounded point-to-plane ICP (D435i -> Mid-360)",
    )
    parser.add_argument(
        "--obstacle-max-range",
        type=float,
        default=default_obs.max_range_m,
        help=(
            "Max XY distance in meters from pelvis for static obstacle meshing; "
            "<= 0 disables range cropping "
            f"(default: {default_obs.max_range_m})"
        ),
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Open interactive Open3D alignment preview after reconstruction",
    )
    return parser


def _build_preview_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Display Open3D alignment preview for a reconstructed scene."
    )
    parser.add_argument(
        "scene_pos",
        nargs="?",
        default=None,
        help="Reconstructed scene directory containing scene_meta.yaml",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Reconstructed scene directory containing scene_meta.yaml",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Build preview geometries without opening an interactive GUI window",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="Hide workspace ROI bounding box overlay",
    )
    parser.add_argument(
        "--no-skeleton",
        action="store_true",
        help="Hide G1 standing skeleton overlay",
    )
    parser.add_argument(
        "--no-obstacle-mesh",
        action="store_true",
        help="Hide reconstructed static obstacle visual mesh",
    )
    return parser


def reconstruct_scene_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the host scene reconstruction CLI."""
    args = _build_reconstruct_parser().parse_args(argv)

    roi = (
        RoiBounds(
            x_min=args.roi[0],
            x_max=args.roi[1],
            y_min=args.roi[2],
            y_max=args.roi[3],
            z_min=args.roi[4],
            z_max=args.roi[5],
        )
        if args.roi is not None
        else RoiBounds()
    )

    obstacle_max_range = (
        float(args.obstacle_max_range)
        if args.obstacle_max_range is not None and float(args.obstacle_max_range) > 0.0
        else None
    )

    config = ReconstructionConfig(
        workspace_roi=roi,
        self_filter=SelfFilterConfig(
            padding_m=float(args.self_filter_padding),
            urdf_path=Path(args.urdf) if args.urdf else None,
        ),
        fusion=FusionConfig(enable_icp=not args.no_icp),
        conveyor=ConveyorFitConfig(
            belt_thickness_m=float(args.belt_thickness),
            default_belt_speed_mps=float(args.belt_speed),
        ),
        obstacles=ObstacleMeshConfig(max_range_m=obstacle_max_range),
    )

    result = reconstruct_scene(
        capture_dir=args.capture,
        output_dir=args.output,
        config=config,
        scene_name=args.scene_name,
    )
    belt = result.scene_meta.conveyor_belt
    obs_tris = result.obstacle_meshes.visual_triangle_count
    obs_hulls = result.obstacle_meshes.collision_hull_count
    print(
        f"Reconstructed scene '{result.scene_meta.scene_name}' -> "
        f"{result.scene_meta_path}\n"
        f"  pelvis_height_m: {result.floor_model.pelvis_height_m:.4f}\n"
        f"  belt_center_world: {belt.T_world_belt[:3, 3].round(4).tolist()}\n"
        f"  belt_size_xyz: {[round(v, 4) for v in belt.size_xyz]}\n"
        f"  removed_self_returns: lidar={result.fused_cloud.removed_lidar_self_count}, "
        f"rgbd={result.fused_cloud.removed_rgbd_self_count}\n"
        f"  static_obstacles: visual_triangles={obs_tris}, collision_hulls={obs_hulls}"
    )

    if args.preview:
        preview_scene(result.scene_dir, headless=False)
    return 0


def preview_scene_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the Open3D scene alignment preview CLI."""
    parser = _build_preview_parser()
    args = parser.parse_args(argv)
    scene_dir = args.scene or args.scene_pos
    if not scene_dir:
        parser.error(
            "Provide a reconstructed scene directory via positional arg or --scene"
        )

    geoms = preview_scene(
        scene_dir,
        headless=bool(args.headless),
        show_roi=not args.no_roi,
        show_skeleton=not args.no_skeleton,
        show_obstacle_mesh=not args.no_obstacle_mesh,
    )
    print(
        f"Loaded preview for '{scene_dir}': "
        f"{len(geoms.fused_cloud.points)} points, {len(geoms.as_list())} geometries"
    )
    return 0


def _build_export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a reconstructed scene (and any scene_meta.yaml edits) "
            "to MuJoCo simulation XML."
        )
    )
    parser.add_argument(
        "scene_pos",
        nargs="?",
        default=None,
        help="Reconstructed scene directory containing scene_meta.yaml",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Reconstructed scene directory containing scene_meta.yaml",
    )
    parser.add_argument(
        "--format",
        choices=("mujoco",),
        default="mujoco",
        help="Target simulation export format (default: mujoco)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output directory override (default: <scene>/mujoco)",
    )
    parser.add_argument(
        "--g1-mjcf",
        default=None,
        help="Optional path to source Unitree G1 MJCF XML",
    )
    parser.add_argument(
        "--urdf",
        default=None,
        help="Optional path to G1 URDF XML for d435_link camera extrinsics",
    )
    return parser


def export_scene_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the simulation scene export CLI."""
    parser = _build_export_parser()
    args = parser.parse_args(argv)
    scene_dir = args.scene or args.scene_pos
    if not scene_dir:
        parser.error(
            "Provide a reconstructed scene directory via positional arg or --scene"
        )

    result = export_mujoco_scene(
        scene_dir,
        output_dir=args.output,
        g1_mjcf_path=args.g1_mjcf,
        urdf_path=args.urdf,
    )
    print(
        f"Exported MuJoCo scene -> {result.scene_xml_path}\n"
        f"  robot_xml: {result.robot_xml_path}\n"
        f"  actuated_joints: {len(result.actuated_joint_names)}, "
        f"fixed_leg_joints: {len(result.fixed_leg_joint_names)}\n"
        f"  collision_hulls: {result.collision_hull_count}, "
        f"visual_obstacles: {result.has_visual_obstacles}\n"
        f"  camera: {result.camera_name} {result.camera_resolution[0]}x"
        f"{result.camera_resolution[1]} (fovy={result.camera_fovy_deg:.2f} deg)"
    )
    return 0


def _build_run_mujoco_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an exported MuJoCo conveyor workstation scene in interactive "
            "or headless mode with simulated D435i RGB-D rendering."
        )
    )
    parser.add_argument(
        "scene_pos",
        nargs="?",
        default=None,
        help="Path to scene directory or mujoco/scene.xml",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Path to scene directory or mujoco/scene.xml",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Step simulation without opening an interactive viewer window",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Simulation duration in seconds (default: 1.0s headless, unlimited viewer)"
        ),
    )
    parser.add_argument(
        "--belt-speed",
        type=float,
        default=None,
        help="Optional override for conveyor belt speed in m/s",
    )
    parser.add_argument(
        "--camera",
        default=D435_CAMERA_NAME,
        help=f"Camera name for RGB-D rendering (default: {D435_CAMERA_NAME})",
    )
    parser.add_argument(
        "--save-rgbd",
        default=None,
        help="Optional directory to save rgb.png and depth_m.npy",
    )
    return parser


def run_mujoco_scene_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the MuJoCo workstation simulation launcher CLI."""
    parser = _build_run_mujoco_parser()
    args = parser.parse_args(argv)
    scene_path = args.scene or args.scene_pos
    if not scene_path:
        parser.error(
            "Provide a scene directory or scene.xml via positional arg or --scene"
        )

    frame = run_mujoco_scene(
        scene_path,
        headless=bool(args.headless),
        duration_s=args.duration,
        belt_speed_mps=args.belt_speed,
        render_output_dir=args.save_rgbd,
        camera_name=args.camera,
    )
    if frame is not None:
        print(
            f"Ran MuJoCo scene '{scene_path}' to t={frame.sim_time_s:.3f}s; "
            f"rendered {frame.camera_name} RGB {frame.rgb.shape} & "
            f"depth {frame.depth_m.shape} "
            f"(min={float(frame.depth_m.min()):.3f}m, "
            f"max={float(frame.depth_m.max()):.3f}m)"
        )
    else:
        print(f"Interactive MuJoCo viewer closed for '{scene_path}'")
    return 0
