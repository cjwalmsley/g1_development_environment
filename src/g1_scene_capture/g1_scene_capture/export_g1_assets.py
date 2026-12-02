"""Export G1 URDF, MJCF, and link meshes from g1_description to a host directory."""

import argparse
from pathlib import Path
import shutil
from typing import Optional, Sequence

URDF_FILENAME = "g1_29dof_with_hand_rev_1_0.urdf"
MJCF_FILENAME = "g1_29dof_with_hand_rev_1_0.xml"
MESHES_DIRNAME = "meshes"
DEFAULT_EXPORT_DIR = "/workspace/assets/g1_description"


def _resolve_g1_description_dir(source_dir: Optional[str]) -> Path:
    if source_dir is not None:
        return Path(source_dir)
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("g1_description"))


def export_g1_assets(
    output_dir: str = DEFAULT_EXPORT_DIR,
    source_dir: Optional[str] = None,
) -> Path:
    """Copy G1 URDF, MJCF, and meshes to output_dir with host-relative mesh paths."""
    src_root = _resolve_g1_description_dir(source_dir)
    src_urdf = src_root / URDF_FILENAME
    src_mjcf = src_root / MJCF_FILENAME
    src_meshes = src_root / MESHES_DIRNAME

    if not src_urdf.is_file():
        raise FileNotFoundError(f"Missing G1 URDF in {src_root}: {URDF_FILENAME}")
    if not src_mjcf.is_file():
        raise FileNotFoundError(f"Missing G1 MJCF in {src_root}: {MJCF_FILENAME}")
    if not src_meshes.is_dir() or not any(src_meshes.iterdir()):
        raise FileNotFoundError(f"Missing or empty meshes directory: {src_meshes}")

    dst_root = Path(output_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    urdf_text = src_urdf.read_text(encoding="utf-8")
    host_urdf_text = urdf_text.replace(
        "package://g1_description/meshes/", "meshes/"
    )
    (dst_root / URDF_FILENAME).write_text(host_urdf_text, encoding="utf-8")

    shutil.copy2(src_mjcf, dst_root / MJCF_FILENAME)
    shutil.copytree(src_meshes, dst_root / MESHES_DIRNAME, dirs_exist_ok=True)

    return dst_root


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export G1 URDF, MJCF, and link meshes for host-side simulation."
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_EXPORT_DIR,
        help=f"Destination directory (default: {DEFAULT_EXPORT_DIR})",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Optional override for g1_description share directory",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for export_g1_assets."""
    args = _build_parser().parse_args(argv)
    dst = export_g1_assets(output_dir=args.output_dir, source_dir=args.source_dir)
    print(f"Exported G1 assets to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
