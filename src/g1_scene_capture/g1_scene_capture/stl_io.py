"""Binary and ASCII STL mesh loader returning deduplicated vertices and faces."""

from pathlib import Path
import struct
from typing import List, Tuple

import numpy as np


def _deduplicate_stl_triangles(
    raw_verts: np.ndarray, tri_count: int, format_label: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate finiteness and deduplicate STL triangle vertices."""
    if not np.all(np.isfinite(raw_verts)):
        raise ValueError(f"{format_label} STL contains non-finite vertex coordinates")
    vertices, inverse = np.unique(raw_verts, axis=0, return_inverse=True)
    faces = inverse.reshape(tri_count, 3).astype(np.uint32)
    return vertices, faces


def _load_binary_stl(data: bytes, tri_count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Decode binary STL bytes into deduplicated (V, 3) vertices and (F, 3) faces."""
    tri_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attr", "<u2"),
        ]
    )
    records = np.frombuffer(data, dtype=tri_dtype, offset=84, count=tri_count)
    raw_verts = records["vertices"].reshape(-1, 3).astype(np.float64)
    return _deduplicate_stl_triangles(raw_verts, tri_count, "Binary")


def _load_ascii_stl(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ASCII STL text into deduplicated (V, 3) vertices and (F, 3) faces."""
    verts_list: List[List[float]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.lower().startswith("vertex "):
            parts = stripped.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed ASCII STL vertex line: '{raw_line}'")
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])

    if not verts_list or len(verts_list) % 3 != 0:
        raise ValueError(
            f"ASCII STL has invalid vertex count ({len(verts_list)}; "
            "expected multiple of 3)"
        )

    raw_verts = np.asarray(verts_list, dtype=np.float64)
    return _deduplicate_stl_triangles(raw_verts, len(raw_verts) // 3, "ASCII")


def load_stl_mesh(stl_path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a binary or ASCII STL file into deduplicated vertices and triangle indices."""
    path = Path(stl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing STL mesh file: {path}")

    data = path.read_bytes()
    if len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        if tri_count > 0 and len(data) == 84 + 50 * tri_count:
            return _load_binary_stl(data, tri_count)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unrecognized binary STL layout in {path}") from exc
    return _load_ascii_stl(text)
