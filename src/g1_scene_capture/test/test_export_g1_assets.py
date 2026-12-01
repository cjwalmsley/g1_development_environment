"""Integration tests for exporting G1 URDF, MJCF, and link meshes."""

import pytest

try:
    from ament_index_python.packages import get_package_share_directory

    try:
        get_package_share_directory("g1_description")
        _HAS_G1_DESCRIPTION = True
    except Exception:
        _HAS_G1_DESCRIPTION = False
except ImportError:
    _HAS_G1_DESCRIPTION = False

_skip_reason = (
    "g1_description package not installed — "
    "asset export tests require the Unitree underlay (run inside container)"
)


@pytest.mark.skipif(not _HAS_G1_DESCRIPTION, reason=_skip_reason)
class TestExportG1Assets:
    """Validate G1 URDF, MJCF, and mesh export to a host-accessible directory."""

    def test_export_g1_assets_copies_models_rewrites_urdf_and_is_idempotent(self, tmp_path):
        from g1_scene_capture.export_g1_assets import main as export_main

        out_dir = tmp_path / "g1_description"

        rc1 = export_main(["--output-dir", str(out_dir)])
        assert rc1 == 0

        urdf_path = out_dir / "g1_29dof_with_hand_rev_1_0.urdf"
        mjcf_path = out_dir / "g1_29dof_with_hand_rev_1_0.xml"
        meshes_dir = out_dir / "meshes"

        assert urdf_path.is_file()
        assert mjcf_path.is_file()
        assert meshes_dir.is_dir()

        urdf_text = urdf_path.read_text(encoding="utf-8")
        assert "package://g1_description/meshes/" not in urdf_text
        assert 'filename="meshes/' in urdf_text

        mjcf_text = mjcf_path.read_text(encoding="utf-8")
        assert "<mujoco" in mjcf_text
        assert 'meshdir="meshes"' in mjcf_text

        stl_files = list(meshes_dir.glob("*.STL")) + list(meshes_dir.glob("*.stl"))
        assert len(stl_files) > 0, "Expected exported mesh STL files"

        # Verify idempotency on repeat run
        rc2 = export_main(["--output-dir", str(out_dir)])
        assert rc2 == 0
        assert urdf_path.is_file()
        assert mjcf_path.is_file()
