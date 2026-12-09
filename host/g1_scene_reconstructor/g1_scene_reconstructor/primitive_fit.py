"""Analytic cylinder and oriented box primitive fitting for segmented items."""

from dataclasses import dataclass
import math
from typing import List, Tuple

import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
import trimesh

from g1_scene_reconstructor.geometry import (
    minimum_area_rect_2d,
    summarize_xy_columns,
)
from g1_scene_reconstructor.obstacle_mesh import (
    build_convex_hull_trimesh,
    normalize_point_colors,
    o3d_mesh_to_trimesh,
)
from g1_scene_reconstructor.types import PrimitiveFitConfig, PrimitiveFitSummary


@dataclass
class FittedItemPrimitive:
    """Analytic primitive visual mesh, minimal convex hull, and belt-top frame pose."""

    visual_mesh: o3d.geometry.TriangleMesh
    collision_hulls: List[trimesh.Trimesh]
    local_origin_belt_top: np.ndarray
    size_xyz: Tuple[float, float, float]
    yaw_rad_belt_top: float
    summary: PrimitiveFitSummary


def _trimesh_to_colored_o3d_mesh(
    tm: trimesh.Trimesh, mean_rgb: np.ndarray
) -> o3d.geometry.TriangleMesh:
    """Convert a watertight Trimesh to an Open3D mesh with uniform RGB color."""
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int32)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    colors = np.tile(mean_rgb[None, :], (len(verts), 1))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))
    mesh.compute_vertex_normals()

    tm_check = o3d_mesh_to_trimesh(mesh)
    if not tm_check.is_watertight or abs(float(tm_check.volume)) <= 0.0:
        raise ValueError("Primitive visual mesh is not watertight")
    return mesh


def _build_validated_primitive_hull(
    mesh: trimesh.Trimesh, shape: str
) -> trimesh.Trimesh:
    """Build and validate a single watertight convex hull for a fitted primitive."""
    hull = build_convex_hull_trimesh(np.asarray(mesh.vertices, dtype=np.float64))
    if hull is None or not hull.is_watertight or not hull.is_convex:
        raise ValueError(f"Failed to build convex collision hull for {shape}")
    return hull


def _fit_circle_to_hull(points_xy: np.ndarray) -> Tuple[float, float, float]:
    """Fit a robust 2D circle (cx, cy, radius) to the convex hull perimeter."""
    try:
        hull = ConvexHull(points_xy)
    except QhullError as exc:
        raise ValueError(
            "Cannot fit cylinder to collinear/degenerate XY points"
        ) from exc

    hull_pts = np.asarray(points_xy[hull.vertices], dtype=np.float64)
    xy_min = np.min(hull_pts, axis=0)
    xy_max = np.max(hull_pts, axis=0)
    spans = xy_max - xy_min
    min_span = float(np.min(spans))
    max_span = float(np.max(spans))
    if min_span <= 1e-4 or max_span <= 1e-4:
        raise ValueError("Cylinder XY footprint spans are degenerate")

    aabb_center = 0.5 * (xy_min + xy_max)
    r0 = max(1e-4, 0.25 * (float(spans[0]) + float(spans[1])))

    def _residuals(params: np.ndarray) -> np.ndarray:
        cx, cy, r = float(params[0]), float(params[1]), float(params[2])
        return np.asarray(
            np.hypot(hull_pts[:, 0] - cx, hull_pts[:, 1] - cy) - r, dtype=np.float64
        )

    f_scale = max(0.002, 0.05 * r0)
    margin = 2.0 * max_span
    lower = np.array(
        [aabb_center[0] - margin, aabb_center[1] - margin, 1e-4], dtype=np.float64
    )
    upper = np.array(
        [aabb_center[0] + margin, aabb_center[1] + margin, 2.0 * max_span],
        dtype=np.float64,
    )
    res = least_squares(
        _residuals,
        x0=np.array([aabb_center[0], aabb_center[1], r0], dtype=np.float64),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=f_scale,
    )
    cx, cy, radius = float(res.x[0]), float(res.x[1]), float(res.x[2])

    center_drift = float(
        np.hypot(cx - float(aabb_center[0]), cy - float(aabb_center[1]))
    )
    if (
        not math.isfinite(radius)
        or radius < 0.25 * min_span
        or radius > 1.25 * max_span
        or center_drift > 0.5 * max_span
    ):
        return float(aabb_center[0]), float(aabb_center[1]), float(r0)
    return cx, cy, radius


def fit_item_primitive(
    leveled_pts: np.ndarray,
    colors: np.ndarray,
    config: PrimitiveFitConfig,
) -> FittedItemPrimitive:
    """Fit an analytic vertical cylinder or oriented box to leveled item points."""
    config.validate()
    if config.shape == "freeform":
        raise ValueError(
            "fit_item_primitive requires shape 'cylinder' or 'box', "
            f"got {config.shape!r}"
        )

    pts = np.asarray(leveled_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 4:
        raise ValueError(
            f"Need at least 4 (N, 3) points for primitive fitting, got {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("Primitive fitting points must be finite")

    cols = normalize_point_colors(colors, len(pts))
    col_max_z, col_mean_rgb = summarize_xy_columns(pts, cols)
    assert col_mean_rgb is not None
    height_m = float(np.percentile(col_max_z, float(config.height_percentile)))
    if not math.isfinite(height_m) or height_m <= 1e-4:
        raise ValueError(f"Estimated primitive height is degenerate: {height_m:.6f} m")

    mean_rgb = np.clip(np.mean(col_mean_rgb, axis=0), 0.0, 1.0)

    if config.shape == "cylinder":
        cx, cy, radius_m = _fit_circle_to_hull(pts[:, :2])
        vis_tm = trimesh.creation.cylinder(
            radius=radius_m,
            height=height_m,
            sections=int(config.cylinder_sections),
        )
        visual_mesh = _trimesh_to_colored_o3d_mesh(vis_tm, mean_rgb)
        col_tm = trimesh.creation.cylinder(
            radius=radius_m,
            height=height_m,
            sections=min(int(config.cylinder_sections), 24),
        )
        hull = _build_validated_primitive_hull(col_tm, "cylinder")
        size_xyz = (2.0 * radius_m, 2.0 * radius_m, height_m)
        return FittedItemPrimitive(
            visual_mesh=visual_mesh,
            collision_hulls=[hull],
            local_origin_belt_top=np.array([cx, cy, 0.5 * height_m], dtype=np.float64),
            size_xyz=size_xyz,
            yaw_rad_belt_top=0.0,
            summary=PrimitiveFitSummary(
                shape="cylinder",
                radius_m=float(radius_m),
                height_m=float(height_m),
                yaw_deg=0.0,
            ),
        )

    # Analytic oriented box fit via rotating calipers on 2D XY convex hull.
    try:
        center_xy, length_x, width_y, major_xy = minimum_area_rect_2d(pts[:, :2])
    except QhullError as exc:
        raise ValueError("Cannot fit box to collinear/degenerate XY points") from exc

    if length_x <= 1e-4 or width_y <= 1e-4:
        raise ValueError(
            f"Box XY extents are degenerate: length={length_x:.6f}, width={width_y:.6f}"
        )

    yaw_rad = math.atan2(float(major_xy[1]), float(major_xy[0]))
    box_tm = trimesh.creation.box(extents=(length_x, width_y, height_m))
    visual_mesh = _trimesh_to_colored_o3d_mesh(box_tm, mean_rgb)
    hull = _build_validated_primitive_hull(box_tm, "box")

    return FittedItemPrimitive(
        visual_mesh=visual_mesh,
        collision_hulls=[hull],
        local_origin_belt_top=np.array(
            [float(center_xy[0]), float(center_xy[1]), 0.5 * height_m],
            dtype=np.float64,
        ),
        size_xyz=(float(length_x), float(width_y), float(height_m)),
        yaw_rad_belt_top=float(yaw_rad),
        summary=PrimitiveFitSummary(
            shape="box",
            radius_m=None,
            height_m=float(height_m),
            yaw_deg=math.degrees(yaw_rad),
        ),
    )
