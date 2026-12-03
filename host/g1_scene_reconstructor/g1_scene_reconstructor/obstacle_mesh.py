"""Static obstacle primitive subtraction, surface meshing, and CoACD."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import coacd
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh

from g1_scene_reconstructor.types import (
    ConveyorBeltBox,
    ObstacleCloud,
    ObstacleMeshConfig,
    StaticObstacleMeshResult,
)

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
        return ObstacleCloud(
            points_world=np.empty((0, 3), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.float64),
            removed_floor_count=0,
            removed_belt_count=0,
            removed_out_of_range_count=0,
        )

    if colors is not None and len(colors) == len(pts):
        cols = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    else:
        cols = np.full((len(pts), 3), 0.65, dtype=np.float64)

    floor_mask = pts[:, 2] <= float(floor_z) + float(cfg.floor_margin_m)

    t_wb = np.asarray(conveyor_belt.T_world_belt, dtype=np.float64)
    local_pts = (pts - t_wb[:3, 3]) @ t_wb[:3, :3]
    sx, sy, sz = conveyor_belt.size_xyz
    belt_mask = (
        (np.abs(local_pts[:, 0]) <= 0.5 * float(sx) + float(cfg.belt_xy_margin_m))
        & (np.abs(local_pts[:, 1]) <= 0.5 * float(sy) + float(cfg.belt_xy_margin_m))
        & (local_pts[:, 2] >= -0.5 * float(sz) - float(cfg.belt_z_bottom_margin_m))
        & (local_pts[:, 2] <= 0.5 * float(sz) + float(cfg.belt_z_top_margin_m))
    )

    if cfg.max_range_m is not None:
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


def _build_cluster_voxel_surface_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    cfg: ObstacleMeshConfig,
) -> o3d.geometry.TriangleMesh:
    """Build a watertight colored voxel surface mesh for one DBSCAN cluster."""
    voxel_size = float(cfg.voxel_size_m)
    ijk = np.floor(np.asarray(points, dtype=np.float64) / voxel_size).astype(np.int64)
    unique_ijk, inv = np.unique(ijk, axis=0, return_inverse=True)

    voxel_colors = np.zeros((len(unique_ijk), 3), dtype=np.float64)
    np.add.at(voxel_colors, inv, np.asarray(colors, dtype=np.float64))
    counts = np.bincount(inv)
    voxel_colors /= counts[:, None]

    color_map: Dict[Tuple[int, int, int], np.ndarray] = {
        (int(row[0]), int(row[1]), int(row[2])): voxel_colors[idx]
        for idx, row in enumerate(unique_ijk)
    }

    mins = unique_ijk.min(axis=0)
    maxs = unique_ijk.max(axis=0)
    shape = (
        int(maxs[0] - mins[0] + 1),
        int(maxs[1] - mins[1] + 1),
        int(maxs[2] - mins[2] + 1),
    )
    grid_cells = shape[0] * shape[1] * shape[2]

    if (
        cfg.fill_interior_holes
        and grid_cells <= int(cfg.max_fill_grid_cells)
        and min(shape) >= 3
    ):
        grid = np.zeros(shape, dtype=bool)
        rel = unique_ijk - mins
        grid[rel[:, 0], rel[:, 1], rel[:, 2]] = True
        filled = ndimage.binary_fill_holes(grid)
        occupied_ijk = np.argwhere(filled) + mins
    else:
        occupied_ijk = unique_ijk

    occupied_set = {(int(row[0]), int(row[1]), int(row[2])) for row in occupied_ijk}
    fallback_color = np.mean(voxel_colors, axis=0)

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

    v_arr = np.asarray(verts_list, dtype=np.float64) * voxel_size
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


def _clean_decimated_mesh(
    mesh: o3d.geometry.TriangleMesh,
    fallback_points: np.ndarray,
    fallback_colors: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Clean decimated triangle mesh and ensure valid vertex colors and normals."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()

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


def reconstruct_obstacle_surface_meshes(
    points_world: np.ndarray,
    colors: Optional[np.ndarray],
    config: Optional[ObstacleMeshConfig] = None,
) -> Tuple[Optional[o3d.geometry.TriangleMesh], List[o3d.geometry.TriangleMesh], int]:
    """Cluster obstacle points, build watertight meshes, and decimate visual mesh."""
    cfg = config or ObstacleMeshConfig()
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) < int(cfg.dbscan_min_points):
        return None, [], 0

    if colors is not None and len(colors) == len(pts):
        cols = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    else:
        cols = np.full((len(pts), 3), 0.65, dtype=np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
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
        return None, [], 0

    # Deterministic ordering: largest cluster first, then rounded centroid.
    cluster_entries: List[Tuple[int, Tuple[float, float, float], np.ndarray]] = []
    for lbl in unique_labels:
        mask = labels == lbl
        centroid = np.mean(pts[mask], axis=0)
        cluster_entries.append(
            (
                int(np.sum(mask)),
                (
                    round(float(centroid[0]), 4),
                    round(float(centroid[1]), 4),
                    round(float(centroid[2]), 4),
                ),
                mask,
            )
        )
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
        return None, [], 0

    if raw_tris > int(cfg.visual_min_triangles):
        target_tris = min(
            int(cfg.visual_target_triangles),
            max(
                int(cfg.visual_min_triangles),
                int(round(raw_tris * float(cfg.visual_decimation_ratio))),
            ),
        )
        if target_tris < raw_tris:
            decimated = combined_visual.simplify_quadric_decimation(
                target_number_of_triangles=target_tris
            )
            decimated = _clean_decimated_mesh(decimated, pts, cols)
            if len(decimated.triangles) > 0:
                return decimated, cluster_meshes, raw_tris

    combined_visual = _clean_decimated_mesh(combined_visual, pts, cols)
    return combined_visual, cluster_meshes, raw_tris


def decompose_mesh_coacd(
    mesh: o3d.geometry.TriangleMesh,
    config: Optional[ObstacleMeshConfig] = None,
) -> List[trimesh.Trimesh]:
    """Decompose a watertight surface mesh into convex collision hulls via CoACD."""
    cfg = config or ObstacleMeshConfig()
    if len(mesh.vertices) < 4 or len(mesh.triangles) < 4:
        return []

    work_mesh = mesh
    max_tris = int(cfg.coacd_input_max_triangles)
    if max_tris > 0 and len(mesh.triangles) > max_tris:
        work_mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=max_tris
        )
        work_mesh.remove_degenerate_triangles()
        work_mesh.remove_duplicated_triangles()
        work_mesh.remove_duplicated_vertices()
        work_mesh.remove_unreferenced_vertices()
        if len(work_mesh.vertices) < 4 or len(work_mesh.triangles) < 4:
            work_mesh = mesh

    verts = np.asarray(work_mesh.vertices, dtype=np.float64)
    tris = np.asarray(work_mesh.triangles, dtype=np.int32)

    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(verts, tris),
        threshold=float(cfg.coacd_threshold),
        max_convex_hull=int(cfg.coacd_max_convex_hull_per_cluster),
        preprocess_resolution=int(cfg.coacd_preprocess_resolution),
        max_ch_vertex=int(cfg.coacd_max_ch_vertex),
        seed=int(cfg.coacd_seed),
    )

    hulls: List[trimesh.Trimesh] = []
    for part_verts, part_faces in parts:
        pv = np.asarray(part_verts, dtype=np.float64)
        pf = np.asarray(part_faces, dtype=np.int64)
        if len(pv) < 4 or len(pf) < 4 or not np.all(np.isfinite(pv)):
            continue
        tm = trimesh.Trimesh(vertices=pv, faces=pf, process=True)
        if not tm.is_convex or not tm.is_watertight:
            tm = tm.convex_hull
        if float(tm.volume) < 0.0:
            tm.invert()
        if (
            len(tm.vertices) >= 4
            and len(tm.faces) >= 4
            and tm.is_convex
            and tm.is_watertight
            and float(tm.volume) > float(cfg.min_hull_volume_m3)
        ):
            hulls.append(tm)
    return hulls


def _cleanup_existing_obstacle_outputs(visual_path: Path, collision_dir: Path) -> None:
    """Remove stale obstacle visual and collision files before writing new ones."""
    if visual_path.is_file():
        visual_path.unlink()
    if collision_dir.is_dir():
        for stale in collision_dir.glob("static_obstacle_hull_*"):
            if stale.is_file():
                stale.unlink()


def _write_visual_obj(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    """Write colored visual OBJ without triggering Open3D triangle-normal warnings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    export_mesh = o3d.geometry.TriangleMesh(mesh)
    export_mesh.triangle_normals = o3d.utility.Vector3dVector([])
    if len(export_mesh.vertices) > 0 and not export_mesh.has_vertex_normals():
        export_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(
        path,
        export_mesh,
        write_ascii=True,
        write_vertex_normals=True,
        write_vertex_colors=True,
        write_triangle_uvs=False,
    )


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
    visual_path = out_dir / "meshes" / "static_obstacles_visual.obj"
    collision_dir = out_dir / "meshes" / "collision"
    _cleanup_existing_obstacle_outputs(visual_path, collision_dir)

    obstacle_cloud = subtract_fitted_primitives(
        points_world,
        colors,
        conveyor_belt,
        floor_z=floor_z,
        config=cfg,
    )
    visual_mesh, cluster_meshes, raw_tris = reconstruct_obstacle_surface_meshes(
        obstacle_cloud.points_world,
        obstacle_cloud.colors,
        config=cfg,
    )
    if visual_mesh is None or not cluster_meshes:
        return StaticObstacleMeshResult(
            obstacle_cloud=obstacle_cloud,
            visual_mesh_path=None,
            collision_obj_paths=[],
            collision_stl_paths=[],
            cluster_count=0,
            raw_visual_triangle_count=0,
            visual_triangle_count=0,
            collision_hull_count=0,
        )

    _write_visual_obj(visual_mesh, visual_path)

    all_hulls: List[trimesh.Trimesh] = []
    for cluster_mesh in cluster_meshes:
        all_hulls.extend(decompose_mesh_coacd(cluster_mesh, config=cfg))

    collision_obj_paths: List[Path] = []
    collision_stl_paths: List[Path] = []
    if all_hulls:
        collision_dir.mkdir(parents=True, exist_ok=True)
        for idx, hull in enumerate(all_hulls):
            stem = f"static_obstacle_hull_{idx:03d}"
            obj_path = collision_dir / f"{stem}.obj"
            stl_path = collision_dir / f"{stem}.stl"
            hull.export(str(obj_path))
            hull.export(str(stl_path))
            collision_obj_paths.append(obj_path)
            collision_stl_paths.append(stl_path)

    return StaticObstacleMeshResult(
        obstacle_cloud=obstacle_cloud,
        visual_mesh_path=visual_path,
        collision_obj_paths=collision_obj_paths,
        collision_stl_paths=collision_stl_paths,
        cluster_count=len(cluster_meshes),
        raw_visual_triangle_count=raw_tris,
        visual_triangle_count=int(len(visual_mesh.triangles)),
        collision_hull_count=len(all_hulls),
    )
