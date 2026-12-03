"""End-to-end host tests for static obstacle meshing and CoACD decomposition."""

import math
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from tests.fixtures import build_volumetric_conveyor_obstacles


def _make_belt_box(
    belt_center: np.ndarray,
    belt_length: float,
    belt_width: float,
    belt_top_z: float,
    r_belt: np.ndarray,
    inlier_count: int = 100,
):
    from g1_scene_reconstructor.types import ConveyorBeltBox

    t_world_belt = np.eye(4, dtype=np.float64)
    t_world_belt[:3, :3] = r_belt
    t_world_belt[:3, 3] = np.array(
        [belt_center[0], belt_center[1], belt_top_z - 0.025], dtype=np.float64
    )
    return ConveyorBeltBox(
        T_world_belt=t_world_belt,
        size_xyz=(belt_length, belt_width, 0.05),
        top_z_world=belt_top_z,
        belt_travel_axis=[float(r_belt[0, 0]), float(r_belt[1, 0]), 0.0],
        belt_speed_mps=0.10,
        inlier_count=inlier_count,
    )


def test_subtract_fitted_primitives_separates_floor_and_belt_from_obstacles():
    """Primitive subtraction removes floor and belt while keeping frame & cabinet."""
    from g1_scene_reconstructor.obstacle_mesh import subtract_fitted_primitives
    from g1_scene_reconstructor.types import ConveyorBeltBox, ObstacleMeshConfig

    belt_center = np.array([0.65, 0.05, 0.82], dtype=np.float64)
    belt_length, belt_width, belt_top_z = 1.20, 0.45, 0.82
    r_belt = Rotation.from_euler("z", math.radians(78.0)).as_matrix()

    fx, fy = np.meshgrid(np.linspace(-0.8, 1.8, 25), np.linspace(-1.0, 1.0, 20))
    floor_pts = np.column_stack(
        [fx.ravel(), fy.ravel(), np.full(fx.size, 0.002)]
    ).astype(np.float32)

    bx, by = np.meshgrid(
        np.linspace(-belt_length / 2.0, belt_length / 2.0, 30),
        np.linspace(-belt_width / 2.0, belt_width / 2.0, 16),
    )
    belt_local = np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)])
    belt_pts = (belt_local @ r_belt.T + belt_center).astype(np.float32)

    vol = build_volumetric_conveyor_obstacles(
        belt_center_world=belt_center,
        belt_length=belt_length,
        belt_width=belt_width,
        belt_top_z=belt_top_z,
        r_belt=r_belt,
    )
    far_pts = np.array([[6.0, 0.0, 0.9], [0.0, -5.5, 1.0]], dtype=np.float32)

    all_pts = np.vstack(
        [
            floor_pts,
            belt_pts,
            vol["rails"],
            vol["legs"],
            vol["posts"],
            vol["crossbar"],
            vol["cabinet"],
            far_pts,
        ]
    )
    all_cols = np.tile(np.array([0.4, 0.5, 0.6], dtype=np.float64), (len(all_pts), 1))

    t_world_belt = np.eye(4, dtype=np.float64)
    t_world_belt[:3, :3] = r_belt
    t_world_belt[:3, 3] = np.array([belt_center[0], belt_center[1], belt_top_z - 0.025])
    belt_box = ConveyorBeltBox(
        T_world_belt=t_world_belt,
        size_xyz=(belt_length, belt_width, 0.05),
        top_z_world=belt_top_z,
        belt_travel_axis=[float(r_belt[0, 0]), float(r_belt[1, 0]), 0.0],
        belt_speed_mps=0.10,
        inlier_count=len(belt_pts),
    )

    obs = subtract_fitted_primitives(
        all_pts, all_cols, belt_box, floor_z=0.0, config=ObstacleMeshConfig()
    )

    assert obs.removed_floor_count == len(floor_pts)
    assert obs.removed_belt_count == len(belt_pts)
    assert obs.removed_out_of_range_count == len(far_pts)
    assert len(obs.points_world) == (
        len(vol["rails"])
        + len(vol["legs"])
        + len(vol["posts"])
        + len(vol["crossbar"])
        + len(vol["cabinet"])
    )
    assert len(obs.colors) == len(obs.points_world)

    tree = cKDTree(obs.points_world)
    for key in ("rails", "legs", "posts", "crossbar", "cabinet"):
        dists, _ = tree.query(vol[key])
        assert np.all(dists < 1e-5)

    # No floor or belt points remain.
    floor_dists, _ = tree.query(floor_pts)
    assert np.all(floor_dists > 0.02)
    belt_dists, _ = tree.query(belt_pts)
    assert np.all(belt_dists > 0.02)


def test_reconstruct_static_obstacles_emits_colored_visual_and_coacd_hulls(
    tmp_path: Path,
):
    """Static obstacle meshing produces decimated colored OBJ and OBJ/STL hulls."""
    from g1_scene_reconstructor.obstacle_mesh import reconstruct_static_obstacles
    from g1_scene_reconstructor.types import ObstacleMeshConfig

    belt_center = np.array([0.65, 0.05, 0.82], dtype=np.float64)
    belt_length, belt_width, belt_top_z = 1.20, 0.45, 0.82
    r_belt = Rotation.from_euler("z", math.radians(78.0)).as_matrix()

    fx, fy = np.meshgrid(np.linspace(-0.8, 1.8, 25), np.linspace(-1.0, 1.0, 20))
    floor_pts = np.column_stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)]).astype(
        np.float32
    )
    floor_cols = np.tile(np.array([0.5, 0.5, 0.5]), (len(floor_pts), 1))

    bx, by = np.meshgrid(
        np.linspace(-belt_length / 2.0, belt_length / 2.0, 40),
        np.linspace(-belt_width / 2.0, belt_width / 2.0, 20),
    )
    belt_pts = (
        np.column_stack([bx.ravel(), by.ravel(), np.zeros(bx.size)]) @ r_belt.T
        + belt_center
    ).astype(np.float32)
    belt_cols = np.tile(np.array([0.1, 0.5, 0.9]), (len(belt_pts), 1))

    vol = build_volumetric_conveyor_obstacles(
        belt_center_world=belt_center,
        belt_length=belt_length,
        belt_width=belt_width,
        belt_top_z=belt_top_z,
        r_belt=r_belt,
    )
    rail_cols = np.tile(np.array([0.25, 0.25, 0.30]), (len(vol["rails"]), 1))
    leg_cols = np.tile(np.array([0.45, 0.45, 0.45]), (len(vol["legs"]), 1))
    post_cols = np.tile(np.array([0.45, 0.45, 0.45]), (len(vol["posts"]), 1))
    crossbar_cols = np.tile(np.array([0.85, 0.15, 0.15]), (len(vol["crossbar"]), 1))
    cabinet_cols = np.tile(np.array([0.20, 0.75, 0.30]), (len(vol["cabinet"]), 1))

    all_pts = np.vstack(
        [
            floor_pts,
            belt_pts,
            vol["rails"],
            vol["legs"],
            vol["posts"],
            vol["crossbar"],
            vol["cabinet"],
        ]
    )
    all_cols = np.vstack(
        [
            floor_cols,
            belt_cols,
            rail_cols,
            leg_cols,
            post_cols,
            crossbar_cols,
            cabinet_cols,
        ]
    )
    belt_box = _make_belt_box(
        belt_center, belt_length, belt_width, belt_top_z, r_belt, len(belt_pts)
    )

    out_dir = tmp_path / "scene_obs"
    result = reconstruct_static_obstacles(
        all_pts,
        all_cols,
        belt_box,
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
    crossbar_dists, crossbar_idx = cKDTree(vis_verts).query(vol["crossbar"])
    assert float(np.median(crossbar_dists)) < 0.04
    assert float(np.max(crossbar_dists)) < 0.08
    mean_crossbar_col = np.mean(vis_cols[crossbar_idx], axis=0)
    assert mean_crossbar_col[0] > 0.65 and mean_crossbar_col[1] < 0.35

    # Visual mesh vertices must not intrude into the fitted belt interior.
    v_local = (vis_verts - belt_box.T_world_belt[:3, 3]) @ belt_box.T_world_belt[:3, :3]
    in_belt_interior = (
        (np.abs(v_local[:, 0]) < 0.5 * belt_length - 0.02)
        & (np.abs(v_local[:, 1]) < 0.5 * belt_width - 0.02)
        & (v_local[:, 2] >= -0.025)
        & (v_local[:, 2] <= 0.035)
    )
    assert int(np.sum(in_belt_interior)) == 0

    # Check every CoACD collision hull in both OBJ and STL formats.
    bx_p = np.linspace(-belt_length / 2.0 + 0.03, belt_length / 2.0 - 0.03, 15)
    by_p = np.linspace(-belt_width / 2.0 + 0.03, belt_width / 2.0 - 0.03, 9)
    bxx_p, byy_p = np.meshgrid(bx_p, by_p)
    belt_probes = (
        np.column_stack([bxx_p.ravel(), byy_p.ravel(), np.zeros(bxx_p.size)]) @ r_belt.T
        + belt_center
    )

    hull_equations = []
    for obj_path, stl_path in zip(
        result.collision_obj_paths, result.collision_stl_paths
    ):
        assert obj_path.is_file() and obj_path.suffix == ".obj"
        assert stl_path.is_file() and stl_path.suffix == ".stl"
        tm_obj = trimesh.load(str(obj_path), force="mesh")
        tm_stl = trimesh.load(str(stl_path), force="mesh")
        for tm in (tm_obj, tm_stl):
            assert tm.is_convex
            assert tm.is_watertight
            assert tm.volume > 1e-7
        ch = ConvexHull(tm_stl.vertices)
        inside = np.all(
            belt_probes @ ch.equations[:, :3].T + ch.equations[:, 3] <= 1e-6,
            axis=1,
        )
        assert int(np.sum(inside)) == 0
        hull_equations.append(ch.equations)

    # Every ground-truth obstacle member should be covered by the convex hulls.
    for key in ("rails", "legs", "posts", "crossbar", "cabinet"):
        pts_key = vol[key].astype(np.float64)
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


def test_reconstruct_static_obstacles_empty_and_cleans_stale_files(tmp_path: Path):
    """Empty obstacle cloud returns clean empty result and purges stale meshes."""
    from g1_scene_reconstructor.obstacle_mesh import reconstruct_static_obstacles

    belt_center = np.array([0.65, 0.05, 0.82], dtype=np.float64)
    r_belt = np.eye(3, dtype=np.float64)
    belt_box = _make_belt_box(belt_center, 1.2, 0.45, 0.82, r_belt)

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


def test_reconstruct_scene_and_preview_include_static_obstacle_meshes(tmp_path: Path):
    """End-to-end reconstruct-scene records obstacle meshes and preview loads them."""
    from tests.fixtures import create_synthetic_raw_capture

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
    belt = meta.conveyor_belt
    sx, sy, _ = belt.size_xyz
    bx_p = np.linspace(-0.5 * sx + 0.03, 0.5 * sx - 0.03, 15)
    by_p = np.linspace(-0.5 * sy + 0.03, 0.5 * sy - 0.03, 9)
    bxx_p, byy_p = np.meshgrid(bx_p, by_p)
    probes_local = np.column_stack(
        [bxx_p.ravel(), byy_p.ravel(), np.full(bxx_p.size, 0.5 * belt.size_xyz[2])]
    )
    belt_probes = probes_local @ belt.T_world_belt[:3, :3].T + belt.T_world_belt[:3, 3]

    for stl_rel in col_stl_rels:
        tm = trimesh.load(str(scene_dir / stl_rel), force="mesh")
        assert tm.is_convex
        assert tm.is_watertight
        assert tm.volume > 1e-7
        ch = ConvexHull(tm.vertices)
        inside = np.all(
            belt_probes @ ch.equations[:, :3].T + ch.equations[:, 3] <= 1e-6,
            axis=1,
        )
        assert int(np.sum(inside)) == 0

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
