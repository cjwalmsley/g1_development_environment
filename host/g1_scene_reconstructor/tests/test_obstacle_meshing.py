"""End-to-end host tests for static obstacle meshing and CoACD decomposition."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Optional

import coacd
import mujoco
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from tests.fixtures import (
    SyntheticBeltSpec,
    build_volumetric_conveyor_obstacles,
    create_synthetic_raw_capture,
)


@dataclass
class _SyntheticObstacleScene:
    """Shared synthetic point cloud, colors, and belt fixture for obstacle tests."""

    all_pts: np.ndarray
    all_cols: np.ndarray
    floor_pts: np.ndarray
    belt_pts: np.ndarray
    vol: Dict[str, np.ndarray]
    belt_box: object
    far_pts: np.ndarray


def _build_synthetic_obstacle_scene(
    *,
    floor_z: float = 0.0,
    belt_grid_nx: int = 40,
    belt_grid_ny: int = 20,
    far_pts: Optional[np.ndarray] = None,
) -> _SyntheticObstacleScene:
    """Build synthetic obstacle scene with floor, belt, and volumetric parts."""
    belt_spec = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.20,
        width=0.45,
        top_z=0.82,
        rotation=Rotation.from_euler("z", math.radians(78.0)).as_matrix(),
    )

    fx, fy = np.meshgrid(np.linspace(-0.8, 1.8, 25), np.linspace(-1.0, 1.0, 20))
    floor_pts = np.column_stack(
        [fx.ravel(), fy.ravel(), np.full(fx.size, floor_z)]
    ).astype(np.float32)
    floor_cols = np.tile(np.array([0.5, 0.5, 0.5]), (len(floor_pts), 1))

    bx, by = np.meshgrid(
        np.linspace(-belt_spec.length / 2.0, belt_spec.length / 2.0, belt_grid_nx),
        np.linspace(-belt_spec.width / 2.0, belt_spec.width / 2.0, belt_grid_ny),
    )
    belt_pts = (
        np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
        @ belt_spec.rotation.T
        + belt_spec.center_world
    ).astype(np.float32)
    belt_cols = np.tile(np.array([0.1, 0.5, 0.9]), (len(belt_pts), 1))

    vol = build_volumetric_conveyor_obstacles(belt_spec)
    vol_colors = {
        "rails": np.array([0.25, 0.25, 0.30]),
        "legs": np.array([0.45, 0.45, 0.45]),
        "posts": np.array([0.45, 0.45, 0.45]),
        "crossbar": np.array([0.85, 0.15, 0.15]),
        "cabinet": np.array([0.20, 0.75, 0.30]),
    }

    pt_parts = [floor_pts, belt_pts] + [vol[k] for k in vol_colors]
    col_parts = [floor_cols, belt_cols] + [
        np.tile(rgb, (len(vol[k]), 1)) for k, rgb in vol_colors.items()
    ]

    extra_far = far_pts if far_pts is not None else np.empty((0, 3), dtype=np.float32)
    if len(extra_far) > 0:
        pt_parts.append(extra_far)
        col_parts.append(np.tile(np.array([0.4, 0.5, 0.6]), (len(extra_far), 1)))

    return _SyntheticObstacleScene(
        all_pts=np.vstack(pt_parts),
        all_cols=np.vstack(col_parts),
        floor_pts=floor_pts,
        belt_pts=belt_pts,
        vol=vol,
        belt_box=belt_spec.to_conveyor_belt_box(inlier_count=len(belt_pts)),
        far_pts=extra_far,
    )


def _assert_no_hull_swallows_belt(
    stl_paths: list[Path],
    belt_box,
) -> list[np.ndarray]:
    """Assert every STL hull is convex, watertight, and disjoint from belt surface."""
    sx, sy, sz = belt_box.size_xyz
    bx_p = np.linspace(-0.5 * sx + 0.03, 0.5 * sx - 0.03, 15)
    by_p = np.linspace(-0.5 * sy + 0.03, 0.5 * sy - 0.03, 9)
    bxx_p, byy_p = np.meshgrid(bx_p, by_p)
    probes_local = np.column_stack(
        [bxx_p.ravel(), byy_p.ravel(), np.full(bxx_p.size, 0.5 * sz)]
    )
    belt_probes = (
        probes_local @ belt_box.T_world_belt[:3, :3].T + belt_box.T_world_belt[:3, 3]
    )

    hull_equations = []
    for stl_path in stl_paths:
        tm = trimesh.load(str(stl_path), force="mesh")
        assert tm.is_convex
        assert tm.is_watertight
        assert tm.volume > 1e-7
        ch = ConvexHull(tm.vertices)
        inside = np.all(
            belt_probes @ ch.equations[:, :3].T + ch.equations[:, 3] <= 1e-6,
            axis=1,
        )
        assert int(np.sum(inside)) == 0
        hull_equations.append(ch.equations)
    return hull_equations


def test_subtract_fitted_primitives_separates_floor_and_belt_from_obstacles():
    """Primitive subtraction removes floor and belt while keeping frame & cabinet."""
    from g1_scene_reconstructor.obstacle_mesh import subtract_fitted_primitives
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    far_pts = np.array([[6.0, 0.0, 0.9], [0.0, -5.5, 1.0]], dtype=np.float32)
    scene = _build_synthetic_obstacle_scene(
        floor_z=0.002,
        belt_grid_nx=30,
        belt_grid_ny=16,
        far_pts=far_pts,
    )

    obs = subtract_fitted_primitives(
        scene.all_pts,
        scene.all_cols,
        scene.belt_box,
        floor_z=0.0,
        config=ObstacleMeshConfig(),
    )

    assert obs.removed_floor_count == len(scene.floor_pts)
    assert obs.removed_belt_count == len(scene.belt_pts)
    assert obs.removed_out_of_range_count == len(far_pts)
    assert len(obs.points_world) == sum(len(pts) for pts in scene.vol.values())
    assert len(obs.colors) == len(obs.points_world)

    tree = cKDTree(obs.points_world)
    for pts in scene.vol.values():
        dists, _ = tree.query(pts)
        assert np.all(dists < 1e-5)

    # No floor or belt points remain.
    floor_dists, _ = tree.query(scene.floor_pts)
    assert np.all(floor_dists > 0.02)
    belt_dists, _ = tree.query(scene.belt_pts)
    assert np.all(belt_dists > 0.02)


def test_subtract_fitted_primitives_strips_sensor_noise_slivers_near_floor_and_belt():
    """Wider primitive margins strip floor-rim, belt-top, and belt-edge noise slivers."""
    from g1_scene_reconstructor.obstacle_mesh import subtract_fitted_primitives
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    scene = _build_synthetic_obstacle_scene(floor_z=0.0)
    belt_box = scene.belt_box
    r_wb = belt_box.T_world_belt[:3, :3]
    belt_center_world = belt_box.T_world_belt[:3, 3]
    sx, sy, sz = belt_box.size_xyz

    floor_slivers = np.array(
        [[0.40, -0.35, 0.035], [1.10, 0.45, 0.035]], dtype=np.float32
    )
    belt_top_local = np.array(
        [[0.0, 0.0, 0.5 * sz + 0.025], [0.25, -0.10, 0.5 * sz + 0.025]],
        dtype=np.float64,
    )
    belt_edge_local = np.array(
        [
            [0.5 * sx + 0.012, 0.0, 0.0],
            [-0.5 * sx - 0.012, 0.0, 0.0],
            [0.0, 0.5 * sy + 0.012, 0.0],
            [0.0, -0.5 * sy - 0.012, 0.0],
        ],
        dtype=np.float64,
    )
    belt_slivers = (
        np.vstack([belt_top_local, belt_edge_local]) @ r_wb.T + belt_center_world
    ).astype(np.float32)

    pts = np.vstack([scene.all_pts, floor_slivers, belt_slivers])
    cols = np.vstack(
        [
            scene.all_cols,
            np.tile(
                np.array([0.5, 0.5, 0.5]),
                (len(floor_slivers) + len(belt_slivers), 1),
            ),
        ]
    )

    obs = subtract_fitted_primitives(
        pts, cols, belt_box, floor_z=0.0, config=ObstacleMeshConfig()
    )

    assert len(obs.points_world) == sum(len(v) for v in scene.vol.values())
    tree = cKDTree(obs.points_world)
    for member_pts in scene.vol.values():
        dists, _ = tree.query(member_pts)
        assert np.all(dists < 1e-5)
    for noise_pts in (floor_slivers, belt_slivers):
        dists, _ = tree.query(noise_pts)
        assert np.all(dists > 0.005)


def test_obstacle_max_range_zero_disables_cutoff(tmp_path: Path):
    """Setting max_range_m <= 0 or None retains far obstacles both in API and CLI."""
    from g1_scene_reconstructor.cli import reconstruct_scene_main
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.obstacle_mesh import subtract_fitted_primitives
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    far_pts = np.array([[6.0, 0.0, 0.9], [0.0, -5.5, 1.0]], dtype=np.float32)
    scene = _build_synthetic_obstacle_scene(far_pts=far_pts)

    for disabled_range in (0.0, -1.0, None):
        obs = subtract_fitted_primitives(
            scene.all_pts,
            scene.all_cols,
            scene.belt_box,
            floor_z=0.0,
            config=ObstacleMeshConfig(max_range_m=disabled_range),
        )
        assert obs.removed_out_of_range_count == 0
        tree = cKDTree(obs.points_world)
        far_dists, _ = tree.query(far_pts)
        assert np.all(far_dists < 1e-5)

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_cli_range",
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / "scene_cli_range"
    rc = reconstruct_scene_main(
        [
            "--capture",
            str(capture_dir),
            "--output",
            str(scene_dir),
            "--no-icp",
            "--obstacle-max-range",
            "0",
        ]
    )
    assert rc == 0
    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    assert int(meta.diagnostics["removed_out_of_range_point_count"]) == 0


def test_reconstruct_obstacle_surface_meshes_returns_typed_dataclass():
    """reconstruct_obstacle_surface_meshes returns ObstacleSurfaceMeshes (and empty)."""
    from g1_scene_reconstructor.obstacle_mesh import (
        ObstacleSurfaceMeshes,
        reconstruct_obstacle_surface_meshes,
        subtract_fitted_primitives,
    )

    empty = reconstruct_obstacle_surface_meshes(
        np.empty((0, 3), dtype=np.float32), None
    )
    assert isinstance(empty, ObstacleSurfaceMeshes)
    assert empty.visual_mesh is None
    assert empty.cluster_meshes == []
    assert empty.raw_triangle_count == 0

    scene = _build_synthetic_obstacle_scene()
    obs = subtract_fitted_primitives(scene.all_pts, scene.all_cols, scene.belt_box)
    meshes = reconstruct_obstacle_surface_meshes(obs.points_world, obs.colors)
    assert isinstance(meshes, ObstacleSurfaceMeshes)
    assert meshes.visual_mesh is not None
    assert len(meshes.cluster_meshes) >= 2
    assert meshes.raw_triangle_count > 0


def test_reconstruct_obstacle_surface_meshes_drops_floating_noise_shards_and_outliers():
    """SOR + min cluster point/voxel thresholds drop outliers and micro-shards."""
    from g1_scene_reconstructor.obstacle_mesh import (
        reconstruct_obstacle_surface_meshes,
        subtract_fitted_primitives,
    )
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    scene = _build_synthetic_obstacle_scene()
    obs = subtract_fitted_primitives(scene.all_pts, scene.all_cols, scene.belt_box)

    rng = np.random.default_rng(123)
    scattered_outliers = np.array(
        [
            [0.35 + 0.08 * i, -0.45 + 0.07 * (i % 4), 1.35 + 0.05 * (i % 3)]
            for i in range(12)
        ],
        dtype=np.float32,
    )
    floating_shard = (
        np.array([0.25, -0.25, 1.35], dtype=np.float32)
        + rng.uniform(-0.02, 0.02, size=(35, 3)).astype(np.float32)
    )
    micro_blob = (
        np.array([0.95, 0.35, 1.25], dtype=np.float32)
        + rng.uniform(-0.01, 0.01, size=(90, 3)).astype(np.float32)
    )
    injected_noise = np.vstack([scattered_outliers, floating_shard, micro_blob])
    injected_cols = np.tile(np.array([0.9, 0.9, 0.1]), (len(injected_noise), 1))

    noisy_pts = np.vstack([obs.points_world, injected_noise])
    noisy_cols = np.vstack([obs.colors, injected_cols])

    meshes = reconstruct_obstacle_surface_meshes(
        noisy_pts, noisy_cols, config=ObstacleMeshConfig()
    )
    assert meshes.visual_mesh is not None
    assert len(meshes.cluster_meshes) == 2

    vis_verts = np.asarray(meshes.visual_mesh.vertices, dtype=np.float64)
    dists, _ = cKDTree(vis_verts).query(injected_noise.astype(np.float64))
    assert float(dists.min()) > 0.15


def test_reconstruct_obstacle_surface_meshes_preserves_detail_above_legacy_4000_cap():
    """Large scenes preserve up to 20k visual triangles instead of crushing at 4k."""
    from g1_scene_reconstructor.obstacle_mesh import reconstruct_obstacle_surface_meshes
    from g1_scene_reconstructor.types import ObstacleMeshConfig
    from tests.fixtures import _sample_box_surface

    boxes = [
        _sample_box_surface((1.2, -0.8, 0.6), (0.6, 0.6, 1.0), step=0.02),
        _sample_box_surface((1.2, 0.8, 0.6), (0.6, 0.6, 1.0), step=0.02),
        _sample_box_surface((-1.2, 0.0, 0.6), (0.6, 0.6, 1.0), step=0.02),
    ]
    pts = np.vstack(boxes).astype(np.float32)

    meshes = reconstruct_obstacle_surface_meshes(pts, None, config=ObstacleMeshConfig())
    assert meshes.visual_mesh is not None
    assert meshes.raw_triangle_count > 12_000
    tri_count = len(meshes.visual_mesh.triangles)
    assert 6_000 < tri_count < meshes.raw_triangle_count
    assert tri_count <= 20_000


def test_reconstruct_static_obstacles_emits_colored_visual_and_coacd_hulls(
    tmp_path: Path,
):
    """Static obstacle meshing produces decimated colored OBJ and OBJ/STL hulls."""
    from g1_scene_reconstructor.obstacle_mesh import reconstruct_static_obstacles
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    scene = _build_synthetic_obstacle_scene()
    out_dir = tmp_path / "scene_obs"
    result = reconstruct_static_obstacles(
        scene.all_pts,
        scene.all_cols,
        scene.belt_box,
        out_dir,
        floor_z=0.0,
        config=ObstacleMeshConfig(),
    )

    assert result.visual_mesh_path is not None and result.visual_mesh_path.is_file()
    assert result.visual_mesh_path.suffix == ".obj"
    assert result.cluster_count >= 2
    assert 0 < result.visual_triangle_count < result.raw_visual_triangle_count
    assert result.collision_hull_count == len(result.collision_obj_paths)
    assert result.collision_hull_count == len(result.collision_stl_paths)
    assert result.collision_hull_count >= 2

    visual_mesh = o3d.io.read_triangle_mesh(str(result.visual_mesh_path))
    assert len(visual_mesh.triangles) == result.visual_triangle_count
    assert visual_mesh.has_vertex_colors()
    vis_verts = np.asarray(visual_mesh.vertices, dtype=np.float64)
    vis_cols = np.asarray(visual_mesh.vertex_colors, dtype=np.float64)
    assert np.all(np.isfinite(vis_verts))

    # Crossbar red vertex colors should be preserved in the exported visual OBJ.
    crossbar_dists, crossbar_idx = cKDTree(vis_verts).query(scene.vol["crossbar"])
    assert float(np.median(crossbar_dists)) < 0.04
    assert float(np.max(crossbar_dists)) < 0.08
    mean_crossbar_col = np.mean(vis_cols[crossbar_idx], axis=0)
    assert mean_crossbar_col[0] > 0.65 and mean_crossbar_col[1] < 0.35

    # Visual mesh vertices must not intrude into the fitted belt interior.
    in_belt_interior = scene.belt_box.contains_points(
        vis_verts, xy_margin_m=-0.02, z_bottom_margin_m=0.0, z_top_margin_m=0.01
    )
    assert int(np.sum(in_belt_interior)) == 0

    # Check every CoACD collision hull in both OBJ and STL formats.
    for obj_path, stl_path in zip(
        result.collision_obj_paths, result.collision_stl_paths
    ):
        assert obj_path.is_file() and obj_path.suffix == ".obj"
        assert stl_path.is_file() and stl_path.suffix == ".stl"
        tm_obj = trimesh.load(str(obj_path), force="mesh")
        assert tm_obj.is_convex
        assert tm_obj.is_watertight
        assert tm_obj.volume > 1e-7

    hull_equations = _assert_no_hull_swallows_belt(
        result.collision_stl_paths, scene.belt_box
    )

    # Every ground-truth obstacle member should be covered by the convex hulls.
    for pts_raw in scene.vol.values():
        pts_key = pts_raw.astype(np.float64)
        min_outer_dist = np.full(len(pts_key), np.inf)
        for eq in hull_equations:
            halfspace_dist = np.max(pts_key @ eq[:, :3].T + eq[:, 3], axis=1)
            min_outer_dist = np.minimum(min_outer_dist, np.maximum(halfspace_dist, 0.0))
        assert float(np.max(min_outer_dist)) < 0.03

    # Both visual OBJ and collision STLs/OBJs load cleanly in MuJoCo.
    mesh_assets = [f'<mesh name="vis" file="{result.visual_mesh_path}"/>'] + [
        f'<mesh name="col_{idx}" file="{stl}"/>'
        for idx, stl in enumerate(result.collision_stl_paths)
    ]
    mesh_geoms = ['<geom type="mesh" mesh="vis" contype="0" conaffinity="0"/>'] + [
        f'<geom type="mesh" mesh="col_{idx}"/>'
        for idx in range(len(result.collision_stl_paths))
    ]
    mj_xml = (
        '<mujoco model="obs_check"><asset>'
        + "".join(mesh_assets)
        + "</asset><worldbody>"
        + "".join(mesh_geoms)
        + "</worldbody></mujoco>"
    )
    mj_model = mujoco.MjModel.from_xml_string(mj_xml)
    assert mj_model.nmesh == 1 + len(result.collision_stl_paths)


def test_decompose_mesh_coacd_skips_degenerate_coplanar_part(monkeypatch):
    """Degenerate coplanar parts skip cleanly while open 3D parts repair to hulls."""
    from g1_scene_reconstructor.obstacle_mesh import decompose_mesh_coacd

    box_o3d = o3d.geometry.TriangleMesh.create_box(width=0.2, height=0.2, depth=0.2)
    box_tm = trimesh.creation.box(extents=(0.2, 0.2, 0.2))

    # Planar quad (4 coplanar vertices at z=0, 4 faces) -> not watertight, QhullError.
    planar_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.2, 0.0],
            [0.0, 0.2, 0.0],
        ],
        dtype=np.float64,
    )
    planar_faces = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], dtype=np.int64
    )
    open_box_faces = np.asarray(box_tm.faces[:-1], dtype=np.int64)

    monkeypatch.setattr(
        coacd,
        "run_coacd",
        lambda *args, **kwargs: [
            (planar_verts, planar_faces),
            (np.asarray(box_tm.vertices), open_box_faces),
            (np.asarray(box_tm.vertices), np.asarray(box_tm.faces)),
        ],
    )

    hulls = decompose_mesh_coacd(box_o3d)
    assert len(hulls) == 2
    for hull in hulls:
        assert hull.is_convex
        assert hull.is_watertight
        assert np.isclose(float(hull.volume), 0.2**3, rtol=1e-4)


def test_reconstruct_static_obstacles_empty_and_cleans_stale_files(tmp_path: Path):
    """Empty obstacle cloud returns clean empty result and purges stale meshes."""
    from g1_scene_reconstructor.obstacle_mesh import reconstruct_static_obstacles

    belt_box = SyntheticBeltSpec(
        center_world=np.array([0.65, 0.05, 0.82], dtype=np.float64),
        length=1.2,
        width=0.45,
        top_z=0.82,
        rotation=np.eye(3, dtype=np.float64),
    ).to_conveyor_belt_box()

    out_dir = tmp_path / "scene_empty"
    stale_vis = out_dir / "meshes" / "static_obstacles_visual.obj"
    stale_col = out_dir / "meshes" / "collision" / "static_obstacle_hull_000.stl"
    stale_vis.parent.mkdir(parents=True, exist_ok=True)
    stale_col.parent.mkdir(parents=True, exist_ok=True)
    stale_vis.write_text("stale\n", encoding="utf-8")
    stale_col.write_text("stale\n", encoding="utf-8")

    # Floor-only points -> zero obstacles after subtraction.
    floor_only = np.array([[0.2, 0.0, 0.0], [0.8, 0.2, 0.01]], dtype=np.float32)
    res = reconstruct_static_obstacles(floor_only, None, belt_box, out_dir, floor_z=0.0)

    assert res.visual_mesh_path is None
    assert res.collision_obj_paths == []
    assert res.collision_stl_paths == []
    assert res.collision_hull_count == 0
    assert res.visual_triangle_count == 0
    assert not stale_vis.exists()
    assert not stale_col.exists()


def test_reconstruct_scene_disabled_obstacles_purges_stale_meshes(tmp_path: Path):
    """Re-running reconstruct_scene with obstacles.enabled=False purges stale files."""
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.pipeline import reconstruct_scene
    from g1_scene_reconstructor.types import ObstacleMeshConfig, ReconstructionConfig

    capture_dir, _ = create_synthetic_raw_capture(
        tmp_path / "raw_toggle",
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / "scene_toggle"

    res_on = reconstruct_scene(capture_dir, scene_dir, ReconstructionConfig())
    assert res_on.obstacle_meshes.visual_mesh_path is not None
    vis_path = res_on.obstacle_meshes.visual_mesh_path
    col_paths = list(
        res_on.obstacle_meshes.collision_obj_paths
        + res_on.obstacle_meshes.collision_stl_paths
    )
    assert vis_path.is_file()
    assert len(col_paths) >= 2 and all(p.is_file() for p in col_paths)

    res_off = reconstruct_scene(
        capture_dir,
        scene_dir,
        ReconstructionConfig(obstacles=ObstacleMeshConfig(enabled=False)),
    )
    assert res_off.obstacle_meshes.visual_mesh_path is None
    assert res_off.obstacle_meshes.collision_hull_count == 0
    assert not vis_path.exists()
    assert all(not p.exists() for p in col_paths)

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    assert meta.artifacts["static_obstacles_visual_mesh"] is None
    assert meta.artifacts["static_obstacles_collision_meshes_obj"] == []
    assert meta.artifacts["static_obstacles_collision_meshes_stl"] == []


def test_reconstruct_scene_and_preview_include_static_obstacle_meshes(tmp_path: Path):
    """End-to-end reconstruct-scene records obstacle meshes and preview loads them."""
    from g1_scene_reconstructor.cli import (
        preview_scene_main,
        reconstruct_scene_main,
    )
    from g1_scene_reconstructor.io import load_scene_meta
    from g1_scene_reconstructor.preview import build_preview_geometries

    capture_dir, gt = create_synthetic_raw_capture(
        tmp_path / "raw_volumetric",
        belt_center_xy=(0.65, 0.05),
        belt_top_z=0.82,
        belt_length=1.20,
        belt_width=0.45,
        belt_yaw_deg=78.0,
        include_self_returns=True,
        include_obstacles=True,
        volumetric_obstacles=True,
    )
    scene_dir = tmp_path / "scene_volumetric"

    rc = reconstruct_scene_main(
        [
            "--capture",
            str(capture_dir),
            "--output",
            str(scene_dir),
            "--scene-name",
            "volumetric_cell",
            "--no-icp",
        ]
    )
    assert rc == 0

    meta = load_scene_meta(scene_dir / "scene_meta.yaml")
    vis_rel = meta.artifacts.get("static_obstacles_visual_mesh")
    col_obj_rels = meta.artifacts.get("static_obstacles_collision_meshes_obj")
    col_stl_rels = meta.artifacts.get("static_obstacles_collision_meshes_stl")

    assert isinstance(vis_rel, str) and (scene_dir / vis_rel).is_file()
    assert isinstance(col_obj_rels, list) and len(col_obj_rels) >= 2
    assert isinstance(col_stl_rels, list) and len(col_stl_rels) == len(col_obj_rels)
    for rel in col_obj_rels + col_stl_rels:
        assert isinstance(rel, str) and (scene_dir / rel).is_file()

    assert int(meta.diagnostics["obstacle_visual_triangle_count"]) > 0
    assert int(meta.diagnostics["obstacle_collision_hull_count"]) == len(col_stl_rels)

    # Verify visual mesh covers crossbar & rails without swallowing the belt surface.
    vis_mesh = o3d.io.read_triangle_mesh(str(scene_dir / vis_rel))
    assert len(vis_mesh.triangles) > 0
    assert vis_mesh.has_vertex_colors()
    vis_verts = np.asarray(vis_mesh.vertices, dtype=np.float64)

    assert gt.crossbar_points_world is not None
    assert gt.side_rail_points_world is not None
    crossbar_dists, _ = cKDTree(vis_verts).query(gt.crossbar_points_world)
    assert float(np.median(crossbar_dists)) < 0.05
    rail_dists, _ = cKDTree(vis_verts).query(gt.side_rail_points_world)
    assert float(np.median(rail_dists)) < 0.05

    # Belt surface probes must not be swallowed by any exported CoACD collision hull.
    _assert_no_hull_swallows_belt(
        [scene_dir / stl_rel for stl_rel in col_stl_rels], meta.conveyor_belt
    )

    # preview-scene loads the reconstructed obstacle mesh alongside floor and belt box.
    geoms = build_preview_geometries(scene_dir)
    assert geoms.obstacle_mesh is not None
    assert len(geoms.obstacle_mesh.triangles) == len(vis_mesh.triangles)
    assert geoms.obstacle_mesh in geoms.as_list()

    geoms_no_obs = build_preview_geometries(scene_dir, show_obstacle_mesh=False)
    assert geoms_no_obs.obstacle_mesh is None

    assert preview_scene_main(["--scene", str(scene_dir), "--headless"]) == 0
    assert (
        preview_scene_main(
            ["--scene", str(scene_dir), "--headless", "--no-obstacle-mesh"]
        )
        == 0
    )
