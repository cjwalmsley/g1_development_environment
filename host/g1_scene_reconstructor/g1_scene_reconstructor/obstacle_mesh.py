"""Static obstacle primitive subtraction, surface meshing, and CoACD."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import coacd
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree
import trimesh

from g1_scene_reconstructor.io import (
    OBSTACLE_COLLISION_REL_DIR,
    OBSTACLE_VISUAL_REL_PATH,
    cleanup_obstacle_mesh_outputs,
    save_obstacle_collision_hulls,
    save_visual_obj,
)
from g1_scene_reconstructor.types import (
    CoacdConfig,
    ConveyorBeltBox,
    ObstacleCloud,
    ObstacleMeshConfig,
    StaticObstacleMeshResult,
)


@dataclass
class ObstacleSurfaceMeshes:
    """In-memory reconstructed visual and per-cluster watertight surface meshes."""

    visual_mesh: Optional[o3d.geometry.TriangleMesh]
    cluster_meshes: List[o3d.geometry.TriangleMesh]
    raw_triangle_count: int

    @classmethod
    def empty(cls) -> "ObstacleSurfaceMeshes":
        """Construct an empty ObstacleSurfaceMeshes result."""
        return cls(visual_mesh=None, cluster_meshes=[], raw_triangle_count=0)


_VOXEL_FACE_DEFS: Tuple[
    Tuple[Tuple[int, int, int], Tuple[Tuple[int, int, int], ...]], ...
] = (
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
)


def normalize_point_colors(colors: Optional[np.ndarray], count: int) -> np.ndarray:
    """Return clipped (count, 3) float64 RGB colors with neutral gray fallback."""
    if colors is not None and len(colors) == count:
        return np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    return np.full((count, 3), 0.65, dtype=np.float64)


def o3d_mesh_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D TriangleMesh into a Trimesh for geometry checks."""
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.triangles, dtype=np.int64),
        process=True,
    )


def _cleanup_triangle_mesh(mesh: o3d.geometry.TriangleMesh) -> None:
    """Remove degenerate/duplicate triangles and unreferenced vertices in place."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()


def subtract_fitted_primitives(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    conveyor_belt: ConveyorBeltBox,
    *,
    floor_z: float = 0.0,
    config: Optional[ObstacleMeshConfig] = None,
) -> ObstacleCloud:
    """Remove fitted floor, conveyor belt box, and far out-of-range points."""
    cfg = config or ObstacleMeshConfig()
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) == 0:
        return ObstacleCloud.empty()

    cols = normalize_point_colors(colors, len(pts))

    floor_mask = pts[:, 2] <= float(floor_z) + float(cfg.floor_margin_m)
    belt_mask = conveyor_belt.contains_points(
        pts,
        xy_margin_m=float(cfg.belt_xy_margin_m),
        z_bottom_margin_m=float(cfg.belt_z_bottom_margin_m),
        z_top_margin_m=float(cfg.belt_z_top_margin_m),
    )

    if cfg.max_range_m is not None and float(cfg.max_range_m) > 0.0:
        range_xy = np.hypot(pts[:, 0], pts[:, 1])
        out_of_range_mask = range_xy > float(cfg.max_range_m)
    else:
        out_of_range_mask = np.zeros((len(pts),), dtype=bool)

    keep_mask = (~floor_mask) & (~belt_mask) & (~out_of_range_mask)

    removed_floor = int(np.sum(floor_mask))
    removed_belt = int(np.sum(belt_mask & (~floor_mask)))
    removed_range = int(np.sum(out_of_range_mask & (~floor_mask) & (~belt_mask)))

    return ObstacleCloud(
        points_world=np.asarray(pts[keep_mask], dtype=np.float32),
        colors=np.asarray(cols[keep_mask], dtype=np.float64),
        removed_floor_count=removed_floor,
        removed_belt_count=removed_belt,
        removed_out_of_range_count=removed_range,
    )


def build_voxel_surface_mesh_from_occupied(
    occupied_ijk: np.ndarray,
    color_map: Dict[Tuple[int, int, int], np.ndarray],
    fallback_color: np.ndarray,
    voxel_size: float,
) -> o3d.geometry.TriangleMesh:
    """Build a colored outer-boundary triangle mesh from occupied integer voxels."""
    occupied_set = {(int(row[0]), int(row[1]), int(row[2])) for row in occupied_ijk}

    verts_dict: Dict[Tuple[int, int, int], int] = {}
    verts_list: List[Tuple[int, int, int]] = []
    vert_color_sum: List[np.ndarray] = []
    vert_color_cnt: List[int] = []
    faces: List[List[int]] = []

    for ix, iy, iz in occupied_set:
        vox_col = color_map.get((ix, iy, iz), fallback_color)
        for (dx, dy, dz), corners in _VOXEL_FACE_DEFS:
            if (ix + dx, iy + dy, iz + dz) in occupied_set:
                continue
            quad_indices: List[int] = []
            for cx, cy, cz in corners:
                key = (ix + cx, iy + cy, iz + cz)
                vi = verts_dict.get(key)
                if vi is None:
                    vi = len(verts_list)
                    verts_dict[key] = vi
                    verts_list.append(key)
                    vert_color_sum.append(vox_col.copy())
                    vert_color_cnt.append(1)
                else:
                    vert_color_sum[vi] += vox_col
                    vert_color_cnt[vi] += 1
                quad_indices.append(vi)
            faces.append([quad_indices[0], quad_indices[1], quad_indices[2]])
            faces.append([quad_indices[0], quad_indices[2], quad_indices[3]])

    mesh = o3d.geometry.TriangleMesh()
    if not faces:
        return mesh

    v_arr = np.asarray(verts_list, dtype=np.float64) * float(voxel_size)
    c_arr = np.clip(
        np.asarray(vert_color_sum, dtype=np.float64)
        / np.asarray(vert_color_cnt, dtype=np.float64)[:, None],
        0.0,
        1.0,
    )
    mesh.vertices = o3d.utility.Vector3dVector(v_arr)
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(c_arr)
    mesh.compute_vertex_normals()
    return mesh


def voxelize_colored_points(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float,
    *,
    clamp_min_z_zero: bool = False,
) -> Tuple[np.ndarray, Dict[Tuple[int, int, int], np.ndarray], np.ndarray]:
    """Quantize points to integer voxels and compute per-voxel mean RGB colors."""
    ijk = np.floor(np.asarray(points, dtype=np.float64) / float(voxel_size)).astype(
        np.int64
    )
    if clamp_min_z_zero:
        ijk[:, 2] = np.maximum(ijk[:, 2], 0)
    unique_ijk, inv = np.unique(ijk, axis=0, return_inverse=True)

    voxel_colors = np.zeros((len(unique_ijk), 3), dtype=np.float64)
    np.add.at(voxel_colors, inv, np.asarray(colors, dtype=np.float64))
    counts = np.bincount(inv)
    voxel_colors /= counts[:, None]

    color_map: Dict[Tuple[int, int, int], np.ndarray] = {
        (int(row[0]), int(row[1]), int(row[2])): voxel_colors[idx]
        for idx, row in enumerate(unique_ijk)
    }
    fallback_color = np.mean(voxel_colors, axis=0)
    return unique_ijk, color_map, fallback_color


def build_filled_voxel_grid(
    occupied_ijk: np.ndarray,
    *,
    fill_interior_holes: bool = True,
    max_fill_grid_cells: int = 4_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a dense 3D boolean voxel grid and optionally fill interior voids."""
    mins = occupied_ijk.min(axis=0)
    maxs = occupied_ijk.max(axis=0)
    shape = (
        int(maxs[0] - mins[0] + 1),
        int(maxs[1] - mins[1] + 1),
        int(maxs[2] - mins[2] + 1),
    )
    grid = np.zeros(shape, dtype=bool)
    rel = occupied_ijk - mins
    grid[rel[:, 0], rel[:, 1], rel[:, 2]] = True

    grid_cells = shape[0] * shape[1] * shape[2]
    if (
        fill_interior_holes
        and grid_cells <= int(max_fill_grid_cells)
        and min(shape) >= 3
    ):
        grid = ndimage.binary_fill_holes(grid)
    return grid, mins


def _build_cluster_voxel_surface_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    cfg: ObstacleMeshConfig,
) -> o3d.geometry.TriangleMesh:
    """Build a watertight colored voxel surface mesh for one DBSCAN cluster."""
    voxel_size = float(cfg.voxel_size_m)
    unique_ijk, color_map, fallback_color = voxelize_colored_points(
        points, colors, voxel_size
    )
    grid, mins = build_filled_voxel_grid(
        unique_ijk,
        fill_interior_holes=cfg.fill_interior_holes,
        max_fill_grid_cells=cfg.max_fill_grid_cells,
    )
    occupied_ijk = np.argwhere(grid) + mins
    return build_voxel_surface_mesh_from_occupied(
        occupied_ijk, color_map, fallback_color, voxel_size
    )


def finalize_visual_mesh(
    mesh: o3d.geometry.TriangleMesh,
    fallback_points: np.ndarray,
    fallback_colors: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Clean visual triangle mesh and ensure valid vertex colors and normals."""
    _cleanup_triangle_mesh(mesh)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) > 0:
        if not mesh.has_vertex_colors() or len(mesh.vertex_colors) != len(verts):
            tree = cKDTree(np.asarray(fallback_points, dtype=np.float64))
            _, idx = tree.query(verts)
            cols = np.clip(fallback_colors[idx], 0.0, 1.0)
        else:
            cols = np.clip(np.asarray(mesh.vertex_colors, dtype=np.float64), 0.0, 1.0)
        mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
        mesh.compute_vertex_normals()
    return mesh


def decimate_visual_mesh(
    mesh: o3d.geometry.TriangleMesh,
    fallback_points: np.ndarray,
    fallback_colors: np.ndarray,
    *,
    target_triangles: int,
    decimation_ratio: float,
    min_triangles: int,
    require_watertight: bool = False,
) -> o3d.geometry.TriangleMesh:
    """Optionally decimate a visual mesh, preserving vertex colors and topology."""
    raw_tris = int(len(mesh.triangles))
    decimated_target = min(
        int(target_triangles),
        max(int(min_triangles), int(round(raw_tris * float(decimation_ratio)))),
    )
    if 4 <= decimated_target < raw_tris:
        decimated = mesh.simplify_quadric_decimation(
            target_number_of_triangles=decimated_target
        )
        decimated = finalize_visual_mesh(decimated, fallback_points, fallback_colors)
        if len(decimated.triangles) >= 4:
            if not require_watertight:
                return decimated
            tm_dec = o3d_mesh_to_trimesh(decimated)
            if tm_dec.is_watertight and abs(float(tm_dec.volume)) > 0.0:
                return decimated
    return finalize_visual_mesh(mesh, fallback_points, fallback_colors)


def reconstruct_obstacle_surface_meshes(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    config: Optional[ObstacleMeshConfig] = None,
) -> ObstacleSurfaceMeshes:
    """Cluster obstacle points, build watertight meshes, and decimate visual mesh."""
    cfg = config or ObstacleMeshConfig()
    pts = np.asarray(points_world, dtype=np.float64)
    min_required = max(1, int(cfg.dbscan_min_points), int(cfg.min_cluster_points))
    if len(pts) < min_required:
        return ObstacleSurfaceMeshes.empty()

    cols = normalize_point_colors(colors, len(pts))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if int(cfg.sor_nb_neighbors) > 0 and len(pts) > int(cfg.sor_nb_neighbors):
        pcd, inlier_indices = pcd.remove_statistical_outlier(
            nb_neighbors=int(cfg.sor_nb_neighbors),
            std_ratio=float(cfg.sor_std_ratio),
        )
        idx_arr = np.asarray(inlier_indices, dtype=np.int64)
        pts = pts[idx_arr]
        cols = cols[idx_arr]
        if len(pts) < min_required:
            return ObstacleSurfaceMeshes.empty()

    labels = np.asarray(
        pcd.cluster_dbscan(
            eps=float(cfg.dbscan_eps_m),
            min_points=int(cfg.dbscan_min_points),
            print_progress=False,
        ),
        dtype=np.int64,
    )
    unique_labels = [int(lbl) for lbl in np.unique(labels) if lbl >= 0]
    if not unique_labels:
        return ObstacleSurfaceMeshes.empty()

    voxel_size = float(cfg.voxel_size_m)
    min_cluster_pts = int(cfg.min_cluster_points)
    min_cluster_vox = int(cfg.min_cluster_voxels)

    # Deterministic ordering: largest cluster first, then rounded centroid.
    cluster_entries: List[Tuple[int, Tuple[float, float, float], np.ndarray]] = []
    for lbl in unique_labels:
        mask = labels == lbl
        point_count = int(np.sum(mask))
        if point_count < min_cluster_pts:
            continue
        if min_cluster_vox > 0:
            occupied_voxels = len(
                np.unique(np.floor(pts[mask] / voxel_size).astype(np.int64), axis=0)
            )
            if occupied_voxels < min_cluster_vox:
                continue
        centroid = np.mean(pts[mask], axis=0)
        cluster_entries.append(
            (
                point_count,
                (
                    round(float(centroid[0]), 4),
                    round(float(centroid[1]), 4),
                    round(float(centroid[2]), 4),
                ),
                mask,
            )
        )
    if not cluster_entries:
        return ObstacleSurfaceMeshes.empty()
    cluster_entries.sort(key=lambda item: (-item[0], item[1]))

    cluster_meshes: List[o3d.geometry.TriangleMesh] = []
    combined_visual = o3d.geometry.TriangleMesh()
    for _, _, mask in cluster_entries:
        cm = _build_cluster_voxel_surface_mesh(pts[mask], cols[mask], cfg)
        if len(cm.triangles) > 0:
            cluster_meshes.append(cm)
            combined_visual += cm

    raw_tris = int(len(combined_visual.triangles))
    if raw_tris == 0 or not cluster_meshes:
        return ObstacleSurfaceMeshes.empty()

    if raw_tris > int(cfg.visual_min_triangles):
        visual_mesh = decimate_visual_mesh(
            combined_visual,
            pts,
            cols,
            target_triangles=cfg.visual_target_triangles,
            decimation_ratio=cfg.visual_decimation_ratio,
            min_triangles=cfg.visual_min_triangles,
        )
    else:
        visual_mesh = finalize_visual_mesh(combined_visual, pts, cols)

    return ObstacleSurfaceMeshes(
        visual_mesh=visual_mesh,
        cluster_meshes=cluster_meshes,
        raw_triangle_count=raw_tris,
    )


def build_convex_hull_trimesh(vertices: np.ndarray) -> Optional[trimesh.Trimesh]:
    """Build an outward-oriented convex Trimesh via SciPy ConvexHull, or None."""
    pts = np.asarray(vertices, dtype=np.float64)
    if len(pts) < 4:
        return None
    try:
        hull = ConvexHull(pts)
    except (QhullError, ValueError):
        return None

    vid = np.sort(hull.vertices)
    remap = np.zeros(len(hull.points), dtype=np.int64)
    remap[vid] = np.arange(len(vid), dtype=np.int64)
    hull_verts = np.asarray(hull.points[vid], dtype=np.float64)
    hull_faces = np.asarray(remap[hull.simplices], dtype=np.int64)

    v0 = hull_verts[hull_faces[:, 0]]
    v1 = hull_verts[hull_faces[:, 1]]
    v2 = hull_verts[hull_faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    valid = np.linalg.norm(cross, axis=1) > 1e-12
    hull_faces = hull_faces[valid]
    cross = cross[valid]
    normals = np.asarray(hull.equations[valid, :3], dtype=np.float64)

    if len(hull_verts) < 4 or len(hull_faces) < 4:
        return None

    backwards = np.einsum("ij,ij->i", cross, normals) < 0.0
    hull_faces[backwards] = hull_faces[backwards][:, [0, 2, 1]]
    return trimesh.Trimesh(vertices=hull_verts, faces=hull_faces, process=True)


def decompose_mesh_coacd(
    mesh: o3d.geometry.TriangleMesh,
    config: Optional[ObstacleMeshConfig] = None,
    *,
    coacd_config: Optional[CoacdConfig] = None,
) -> List[trimesh.Trimesh]:
    """Decompose a watertight surface mesh into convex collision hulls via CoACD."""
    if len(mesh.vertices) < 4 or len(mesh.triangles) < 4:
        return []

    if coacd_config is not None:
        ccfg = coacd_config
    else:
        cfg = config or ObstacleMeshConfig()
        ccfg = CoacdConfig(
            input_max_triangles=cfg.coacd_input_max_triangles,
            threshold=cfg.coacd_threshold,
            max_convex_hull=cfg.coacd_max_convex_hull_per_cluster,
            preprocess_resolution=cfg.coacd_preprocess_resolution,
            max_ch_vertex=cfg.coacd_max_ch_vertex,
            seed=cfg.coacd_seed,
            min_hull_volume_m3=cfg.min_hull_volume_m3,
        )

    work_mesh = mesh
    max_tris = int(ccfg.input_max_triangles)
    if max_tris > 0 and len(mesh.triangles) > max_tris:
        work_mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=max_tris
        )
        _cleanup_triangle_mesh(work_mesh)
        if len(work_mesh.vertices) < 4 or len(work_mesh.triangles) < 4:
            work_mesh = mesh

    verts = np.asarray(work_mesh.vertices, dtype=np.float64)
    tris = np.asarray(work_mesh.triangles, dtype=np.int32)

    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(verts, tris),
        threshold=float(ccfg.threshold),
        max_convex_hull=int(ccfg.max_convex_hull),
        preprocess_resolution=int(ccfg.preprocess_resolution),
        max_ch_vertex=int(ccfg.max_ch_vertex),
        seed=int(ccfg.seed),
    )

    hulls: List[trimesh.Trimesh] = []
    for part_verts, part_faces in parts:
        pv = np.asarray(part_verts, dtype=np.float64)
        pf = np.asarray(part_faces, dtype=np.int64)
        if len(pv) < 4 or len(pf) < 4 or not np.all(np.isfinite(pv)):
            continue
        tm = trimesh.Trimesh(vertices=pv, faces=pf, process=True)
        if not tm.is_convex or not tm.is_watertight:
            repaired = build_convex_hull_trimesh(
                np.asarray(tm.vertices, dtype=np.float64)
            )
            if repaired is None:
                continue
            tm = repaired
        if len(tm.vertices) < 4 or len(tm.faces) < 4:
            continue
        if float(tm.volume) < 0.0:
            tm.invert()
        if (
            tm.is_convex
            and tm.is_watertight
            and float(tm.volume) > float(ccfg.min_hull_volume_m3)
        ):
            hulls.append(tm)
    return hulls


def reconstruct_static_obstacles(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    conveyor_belt: ConveyorBeltBox,
    output_dir: Path | str,
    *,
    floor_z: float = 0.0,
    config: Optional[ObstacleMeshConfig] = None,
) -> StaticObstacleMeshResult:
    """Subtract primitives, mesh remaining obstacles, and export CoACD hulls."""
    cfg = config or ObstacleMeshConfig()
    out_dir = Path(output_dir)
    visual_path = out_dir / OBSTACLE_VISUAL_REL_PATH
    collision_dir = out_dir / OBSTACLE_COLLISION_REL_DIR
    cleanup_obstacle_mesh_outputs(out_dir)

    obstacle_cloud = subtract_fitted_primitives(
        points_world,
        colors,
        conveyor_belt,
        floor_z=floor_z,
        config=cfg,
    )
    surface_meshes = reconstruct_obstacle_surface_meshes(
        obstacle_cloud.points_world,
        obstacle_cloud.colors,
        config=cfg,
    )
    if surface_meshes.visual_mesh is None or not surface_meshes.cluster_meshes:
        return StaticObstacleMeshResult.empty(obstacle_cloud)

    saved_visual_path = save_visual_obj(surface_meshes.visual_mesh, visual_path)

    all_hulls: List[trimesh.Trimesh] = []
    for cluster_mesh in surface_meshes.cluster_meshes:
        all_hulls.extend(decompose_mesh_coacd(cluster_mesh, config=cfg))

    collision_obj_paths, collision_stl_paths = save_obstacle_collision_hulls(
        all_hulls, collision_dir
    )

    return StaticObstacleMeshResult(
        obstacle_cloud=obstacle_cloud,
        visual_mesh_path=saved_visual_path,
        collision_obj_paths=collision_obj_paths,
        collision_stl_paths=collision_stl_paths,
        cluster_count=len(surface_meshes.cluster_meshes),
        raw_visual_triangle_count=surface_meshes.raw_triangle_count,
        visual_triangle_count=int(len(surface_meshes.visual_mesh.triangles)),
        collision_hull_count=len(all_hulls),
    )
