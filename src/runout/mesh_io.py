"""Zero-dependency FP64 STL/OBJ mesh I/O and exact 3D boolean clash STL export."""
from __future__ import annotations

import math
import re
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .mesh_utils import (
    _aabb_gap_f64,
    _lazy_manifold3d,
    _weld_points_tol_f32_exact,
    _weld_points_tol_fp64,
)

if TYPE_CHECKING:
    from .part import GpuBvhPart

__all__ = [
    "SUPPORTED_MESH_SUFFIXES",
    "load_stl",
    "load_obj",
    "write_binary_stl",
    "load_part_from_file",
    "overlap_mesh_fp64",
    "export_overlap_stl",
]

SUPPORTED_MESH_SUFFIXES: tuple[str, ...] = (".step", ".stp", ".stl", ".obj")

_BINARY_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("verts", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)
_SOLID_HEADER_RE = re.compile(r"^solid(?:\b|$)", re.IGNORECASE)


def _read_raw_bytes(source: str | Path | bytes | bytearray | memoryview) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (bytearray, memoryview)):
        return bytes(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {path}")
    return path.read_bytes()


def _clean_welded_mesh_fp64(
    verts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop degenerate triangles and compact unused vertices in O(V + T) time."""
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    non_rep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    if bool(non_rep.all()):
        tris_nr = tris
    else:
        if not np.any(non_rep):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        tris_nr = np.ascontiguousarray(tris[non_rep], dtype=np.int32)

    v0 = verts[tris_nr[:, 0]]
    e1 = verts[tris_nr[:, 1]] - v0
    e2 = verts[tris_nr[:, 2]] - v0
    cx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    cy = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    cz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    area2_sq = cx * cx + cy * cy + cz * cz
    valid_area = area2_sq > 1.0e-48
    if bool(valid_area.all()):
        tris_out = np.ascontiguousarray(tris_nr, dtype=np.int32)
    else:
        tris_out = np.ascontiguousarray(tris_nr[valid_area], dtype=np.int32)
        if tris_out.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    # O(V + T) vertex compaction (skip allocation when all vertices are referenced)
    n_v = int(verts.shape[0])
    used_m = np.zeros(n_v, dtype=bool)
    used_m[tris_out.ravel()] = True
    if bool(used_m.all()):
        return np.ascontiguousarray(verts, dtype=np.float64), tris_out
    used_v = np.flatnonzero(used_m)
    remap = np.empty(n_v, dtype=np.int32)
    remap[used_v] = np.arange(used_v.size, dtype=np.int32)
    return (
        np.ascontiguousarray(verts[used_v], dtype=np.float64),
        np.ascontiguousarray(remap[tris_out], dtype=np.int32),
    )


def _weld_and_clean_mesh_fp64(
    raw_verts: np.ndarray,
    raw_tris: np.ndarray,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices in FP64, drop degenerate triangles, and compact unused vertices."""
    if not (math.isfinite(weld_tol_mm) and weld_tol_mm >= 0.0):
        raise ValueError(f"weld_tol_mm must be finite and >= 0, got {weld_tol_mm!r}")

    verts = np.asarray(raw_verts, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(raw_tris, dtype=np.int32).reshape(-1, 3)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    if not np.all(np.isfinite(verts)):
        raise ValueError("Mesh contains non-finite vertex coordinates")

    if weld_tol_mm > 0.0:
        verts, inv_i32 = _weld_points_tol_fp64(verts, float(weld_tol_mm))
        tris = np.ascontiguousarray(inv_i32[tris], dtype=np.int32)
    else:
        verts = np.ascontiguousarray(verts, dtype=np.float64)
        tris = np.ascontiguousarray(tris, dtype=np.int32)

    return _clean_welded_mesh_fp64(verts, tris)


def _parse_ascii_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    text = data.decode("utf-8", errors="replace")

    if text.startswith("\ufeff"):
        text = text[1:]
    stripped = text.lstrip(" \t\r\n")
    if not _SOLID_HEADER_RE.match(stripped):
        raise ValueError(
            "Invalid STL data: byte length does not match binary STL and header does not start with 'solid'"
        )

    coords: list[float] = []
    tris_list: list[tuple[int, int, int]] = []
    in_solid = False
    saw_endsolid = False
    in_facet = False
    in_loop = False
    saw_loop = False
    loop_start = 0

    for raw_line in text.splitlines():
        parts = raw_line.split()
        if not parts:
            continue
        kw = parts[0].lower()
        if kw == "solid":
            if in_solid:
                raise ValueError("Malformed ASCII STL: nested 'solid' before 'endsolid'")
            in_solid = True
        elif kw == "endsolid":
            if in_loop:
                raise ValueError("Truncated ASCII STL: 'endsolid' encountered inside unclosed 'outer loop'")
            if in_facet:
                raise ValueError("Truncated ASCII STL: 'endsolid' encountered inside unclosed 'facet'")
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'endsolid' without matching 'solid'")
            in_solid = False
            saw_endsolid = True
        elif kw == "facet":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'facet' outside 'solid'...'endsolid' block")
            if in_facet:
                raise ValueError("Malformed ASCII STL: nested 'facet' before 'endfacet'")
            if in_loop:
                raise ValueError("Malformed ASCII STL: 'facet' inside unclosed 'outer loop'")
            in_facet = True
        elif kw == "endfacet":
            if in_loop:
                raise ValueError("Truncated ASCII STL: 'endfacet' encountered inside unclosed 'outer loop'")
            if not in_facet:
                raise ValueError("Malformed ASCII STL: 'endfacet' without matching 'facet'")
            in_facet = False
        elif kw == "vertex":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'vertex' outside 'solid'...'endsolid' block")
            if len(parts) < 4:
                raise ValueError(f"Malformed ASCII STL vertex line: {raw_line!r}")
            try:
                coords.append(float(parts[1]))
                coords.append(float(parts[2]))
                coords.append(float(parts[3]))
            except ValueError as exc:
                raise ValueError(f"Malformed ASCII STL vertex coordinates: {raw_line!r}") from exc
        elif kw == "outer" and len(parts) >= 2 and parts[1].lower() == "loop":
            if not in_solid:
                raise ValueError("Malformed ASCII STL: 'outer loop' outside 'solid'...'endsolid' block")
            if in_loop:
                raise ValueError("Malformed ASCII STL: nested 'outer loop' before 'endloop'")
            in_loop = True
            saw_loop = True
            loop_start = len(coords) // 3
        elif kw == "endloop":
            if not in_loop:
                raise ValueError("Malformed ASCII STL: 'endloop' without matching 'outer loop'")
            loop_end = len(coords) // 3
            n_loop = loop_end - loop_start
            if n_loop == 3:
                tris_list.append((loop_start, loop_start + 1, loop_start + 2))
            elif n_loop > 3:
                for k in range(1, n_loop - 1):
                    tris_list.append((loop_start, loop_start + k, loop_start + k + 1))
            elif n_loop != 0:
                raise ValueError(f"Malformed ASCII STL loop with {n_loop} vertices")
            in_loop = False

    if in_loop:
        raise ValueError("Truncated ASCII STL: unclosed 'outer loop'")
    if in_facet:
        raise ValueError("Truncated ASCII STL: unclosed 'facet' (missing 'endfacet')")
    if in_solid or not saw_endsolid:
        raise ValueError("Truncated ASCII STL: missing 'endsolid' terminator")

    if not coords:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    verts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    if saw_loop:
        tris = (
            np.asarray(tris_list, dtype=np.int32).reshape(-1, 3)
            if tris_list
            else np.zeros((0, 3), dtype=np.int32)
        )
    else:
        n_v = verts.shape[0]
        if n_v % 3 != 0:
            raise ValueError(f"Malformed ASCII STL: vertex count {n_v} is not a multiple of 3")
        tris = np.arange(n_v, dtype=np.int32).reshape(-1, 3)
    return verts, tris


def _parse_binary_stl(
    data: bytes, n_tris: int, *, weld_tol_mm: float = 1.0e-7
) -> tuple[np.ndarray, np.ndarray]:
    if not (math.isfinite(weld_tol_mm) and weld_tol_mm >= 0.0):
        raise ValueError(f"weld_tol_mm must be finite and >= 0, got {weld_tol_mm!r}")
    if n_tris == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    records = np.frombuffer(data, dtype=_BINARY_STL_DTYPE, count=n_tris, offset=84)
    raw_f32 = np.ascontiguousarray(records["verts"], dtype=np.float32).reshape(-1, 3)
    if weld_tol_mm > 0.0:
        verts, inv_i32 = _weld_points_tol_f32_exact(raw_f32, float(weld_tol_mm), inplace_zero_norm=True)
        tris = np.ascontiguousarray(inv_i32.reshape(n_tris, 3), dtype=np.int32)
    else:
        if not np.all(np.isfinite(raw_f32)):
            raise ValueError("Mesh contains non-finite vertex coordinates")
        verts = np.ascontiguousarray(raw_f32, dtype=np.float64)
        tris = np.arange(3 * n_tris, dtype=np.int32).reshape(n_tris, 3)
    return _clean_welded_mesh_fp64(verts, tris)


def load_stl(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a binary or ASCII STL file or buffer into a welded FP64 mesh ``(verts_mm, tris)``.

    Binary STL detection checks ``len(data) >= 84 + 50 * n_tris`` so binary files whose
    80-byte header begins with ``solid`` or that carry trailing padding bytes are parsed
    accurately while truncated binary files are still rejected.
    """
    data = _read_raw_bytes(source)
    n_bytes = len(data)
    if n_bytes == 0:
        raise ValueError("STL input is empty")

    # Binary STL exact length check takes precedence over 'solid' header prefix.
    if n_bytes >= 84:
        n_tris = int(struct.unpack_from("<I", data, 80)[0])
        expected_bytes = 84 + 50 * n_tris
        if expected_bytes == n_bytes:
            return _parse_binary_stl(data, n_tris, weld_tol_mm=weld_tol_mm)
        if n_bytes > expected_bytes:
            # Accept binary STL with trailing padding bytes; only prefer ASCII if there
            # are no NUL bytes and the buffer parses cleanly as a complete ASCII STL.
            if b"\x00" not in data:
                try:
                    raw_verts, raw_tris = _parse_ascii_stl(data)
                    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)
                except ValueError:
                    pass
            return _parse_binary_stl(data, n_tris, weld_tol_mm=weld_tol_mm)
        if b"\x00" in data:
            raise ValueError(
                f"Truncated or malformed binary STL: got {n_bytes} bytes, "
                f"header specifies {n_tris} triangles ({expected_bytes} bytes expected)"
            )
    elif b"\x00" in data:
        raise ValueError(f"Truncated binary STL: got only {n_bytes} bytes (minimum 84)")

    raw_verts, raw_tris = _parse_ascii_stl(data)
    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)


def _triangulate_polygon_3d(
    face_idx: list[int],
    verts_list: list[tuple[float, float, float]],
) -> list[tuple[int, int, int]]:
    """Triangulate an arbitrary (possibly concave) 3D polygon face via 2D ear-clipping."""
    ring: list[int] = []
    for idx in face_idx:
        if not ring or ring[-1] != idx:
            ring.append(idx)
    while len(ring) > 1 and ring[-1] == ring[0]:
        ring.pop()

    n = len(ring)
    if n < 3:
        return []
    if n == 3:
        return [(ring[0], ring[1], ring[2])]

    pts = np.array([verts_list[i] for i in ring], dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]

    nxt = np.roll(pts, -1, axis=0)
    normal = np.sum(np.cross(pts - nxt, pts + nxt), axis=0)
    n_norm = float(np.linalg.norm(normal))
    if not (math.isfinite(n_norm) and n_norm > 1.0e-30):
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]
    n_hat = normal / n_norm

    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(n_hat[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u_axis = np.cross(ref, n_hat)
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm <= 1.0e-30:
        return [(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)]
    u_axis /= u_norm
    v_axis = np.cross(n_hat, u_axis)

    pts_c = pts - pts.mean(axis=0)
    xy = np.column_stack([pts_c @ u_axis, pts_c @ v_axis])
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)))
    if area2 < 0.0:
        xy[:, 1] = -xy[:, 1]

    span = xy.max(axis=0) - xy.min(axis=0)
    scale2 = max(1.0e-24, float(span[0] * span[0] + span[1] * span[1]))
    eps = 1.0e-12 * scale2

    def _cross2(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _pt_in_tri(
        px: float,
        py: float,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        cx: float,
        cy: float,
    ) -> bool:
        if (
            ((px - ax) * (px - ax) + (py - ay) * (py - ay)) <= eps
            or ((px - bx) * (px - bx) + (py - by) * (py - by)) <= eps
            or ((px - cx) * (px - cx) + (py - cy) * (py - cy)) <= eps
        ):
            return False
        return (
            _cross2(ax, ay, bx, by, px, py) >= -eps
            and _cross2(bx, by, cx, cy, px, py) >= -eps
            and _cross2(cx, cy, ax, ay, px, py) >= -eps
        )

    out: list[tuple[int, int, int]] = []
    rem = list(range(n))
    while len(rem) > 3:
        m = len(rem)
        clipped = False
        for strict in (True, False):
            min_cross = eps if strict else -eps
            for k in range(m):
                i_prev = rem[(k - 1) % m]
                i_curr = rem[k]
                i_next = rem[(k + 1) % m]
                ax, ay = float(xy[i_prev, 0]), float(xy[i_prev, 1])
                bx, by = float(xy[i_curr, 0]), float(xy[i_curr, 1])
                cx, cy = float(xy[i_next, 0]), float(xy[i_next, 1])
                if _cross2(ax, ay, bx, by, cx, cy) <= min_cross:
                    continue
                blocked = False
                for j in range(m):
                    if j == k or j == (k - 1) % m or j == (k + 1) % m:
                        continue
                    ij = rem[j]
                    if _pt_in_tri(float(xy[ij, 0]), float(xy[ij, 1]), ax, ay, bx, by, cx, cy):
                        blocked = True
                        break
                if not blocked:
                    out.append((ring[i_prev], ring[i_curr], ring[i_next]))
                    rem.pop(k)
                    clipped = True
                    break
            if clipped:
                break
        if not clipped:
            i0 = ring[rem[0]]
            for k in range(1, len(rem) - 1):
                out.append((i0, ring[rem[k]], ring[rem[k + 1]]))
            return out

    if len(rem) == 3:
        out.append((ring[rem[0]], ring[rem[1]], ring[rem[2]]))
    return out


def load_obj(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a Wavefront OBJ file or buffer into a clean FP64 triangle mesh ``(verts_mm, tris)``.

    Supports ``v`` (including optional homogeneous ``w`` weight), ``v/vt``, ``v//vn``, ``v/vt/vn``
    face references, negative 1-based indices, line continuations, vertex welding (``weld_tol_mm``),
    and triangles, quads, and arbitrary (including concave) n-gons via 2D ear-clipping.
    """
    data = _read_raw_bytes(source)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid OBJ data: expected UTF-8 text") from exc

    verts_list: list[tuple[float, float, float]] = []
    tris_list: list[tuple[int, int, int]] = []

    def _parse_obj_line(line: str) -> None:
        parts = line.split()
        if not parts:
            return
        kw = parts[0]
        if kw == "v":
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex line: {line!r}")
            try:
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                if len(parts) == 5:
                    w = float(parts[4])
                    if not (math.isfinite(w) and w != 0.0):
                        raise ValueError(f"Malformed OBJ homogeneous weight w={parts[4]!r} in line: {line!r}")
                    x /= w
                    y /= w
                    z /= w
            except ValueError as exc:
                raise ValueError(f"Malformed OBJ vertex coordinates: {line!r}") from exc
            verts_list.append((x, y, z))
        elif kw == "f":
            if len(parts) < 4:
                return
            n_cur = len(verts_list)
            face_idx: list[int] = []
            for tok in parts[1:]:
                idx_str = tok.split("/", 1)[0]
                if not idx_str:
                    raise ValueError(f"Malformed OBJ face token {tok!r} in line: {line!r}")
                try:
                    raw_i = int(idx_str)
                except ValueError as exc:
                    raise ValueError(f"Malformed OBJ face index {tok!r} in line: {line!r}") from exc
                if raw_i > 0:
                    idx = raw_i - 1
                elif raw_i < 0:
                    idx = n_cur + raw_i
                else:
                    raise ValueError(f"Invalid 0-based OBJ face index in line: {line!r}")
                if idx < 0 or idx >= n_cur:
                    raise ValueError(
                        f"OBJ face vertex index {raw_i} out of range for {n_cur} parsed vertices"
                    )
                face_idx.append(idx)
            if len(face_idx) == 3:
                tris_list.append((face_idx[0], face_idx[1], face_idx[2]))
            else:
                tris_list.extend(_triangulate_polygon_3d(face_idx, verts_list))

    pending = ""
    for raw_line in text.splitlines():
        if raw_line.startswith("\ufeff"):
            raw_line = raw_line[1:]
        if "#" in raw_line:
            raw_line = raw_line.split("#", 1)[0]
        stripped = raw_line.rstrip()
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        if pending:
            line = pending + stripped
            pending = ""
        else:
            line = stripped
        _parse_obj_line(line)

    if pending.strip():
        _parse_obj_line(pending)

    if not verts_list or not tris_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    raw_verts = np.asarray(verts_list, dtype=np.float64).reshape(-1, 3)
    raw_tris = np.asarray(tris_list, dtype=np.int32).reshape(-1, 3)
    return _weld_and_clean_mesh_fp64(raw_verts, raw_tris, weld_tol_mm=weld_tol_mm)


def write_binary_stl(
    path: str | Path,
    verts_mm: np.ndarray,
    tris: np.ndarray,
    *,
    header: str = "runout binary STL",
) -> Path:
    """Write a triangle mesh ``(verts_mm, tris)`` to a little-endian binary STL file."""
    verts = np.asarray(verts_mm, dtype=np.float64).reshape(-1, 3)
    tri_idx = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    n_tris = int(tri_idx.shape[0])

    if n_tris > 0:
        if verts.shape[0] == 0:
            raise ValueError("Cannot write binary STL with triangles but zero vertices")
        if int(tri_idx.min()) < 0 or int(tri_idx.max()) >= int(verts.shape[0]):
            raise ValueError("Triangle vertex indices out of bounds for verts_mm")
        if not np.all(np.isfinite(verts)):
            raise ValueError("Cannot write binary STL with non-finite vertex coordinates")

    hdr_bytes = str(header).encode("ascii", errors="replace")[:80].ljust(80, b"\x00")
    records = np.empty(n_tris, dtype=_BINARY_STL_DTYPE)
    if n_tris > 0:
        tv = verts[tri_idx]  # (T, 3, 3) float64
        cross = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        lens = np.linalg.norm(cross, axis=1)
        normals = np.zeros((n_tris, 3), dtype=np.float64)
        valid = lens > 1.0e-30
        normals[valid] = cross[valid] / lens[valid, None]
        records["normal"] = normals.astype("<f4", copy=False)
        records["verts"] = tv.astype("<f4", copy=False)
        records["attr"] = 0

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(hdr_bytes)
        fh.write(struct.pack("<I", n_tris))
        if n_tris > 0:
            fh.write(records.tobytes())
    return out_path


def load_part_from_file(
    path: str | Path,
    *,
    name: str | None = None,
    transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
    density_g_mm3: float = 2.70e-3,
    device: str | None = None,
) -> GpuBvhPart:
    """Load a :class:`GpuBvhPart` from a ``.step``/``.stp``, ``.stl``, or ``.obj`` file."""
    from .part import GpuBvhPart

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CAD/mesh file not found: {file_path}")

    part_name = file_path.stem if name is None else str(name)
    suffix = file_path.suffix.lower()

    if suffix in (".step", ".stp"):
        return GpuBvhPart.from_step(
            part_name,
            file_path,
            transform_4x4=transform_4x4,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
            density_g_mm3=density_g_mm3,
            device=device,
        )
    if suffix == ".stl":
        verts, tris = load_stl(file_path)
        return GpuBvhPart.from_mesh(
            part_name,
            verts,
            tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            device=device,
            metadata={"source_path": str(file_path), "source_format": "stl"},
        )
    if suffix == ".obj":
        verts, tris = load_obj(file_path)
        return GpuBvhPart.from_mesh(
            part_name,
            verts,
            tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            device=device,
            metadata={"source_path": str(file_path), "source_format": "obj"},
        )
    raise ValueError(
        f"Unsupported CAD/mesh file extension {file_path.suffix!r} for {file_path}; "
        f"supported extensions: {', '.join(SUPPORTED_MESH_SUFFIXES)}"
    )


def _make_manifold_fp64(
    m3d: object,
    part: GpuBvhPart,
    verts_shifted_f64: np.ndarray,
) -> object:
    """Build an outward-oriented FP64 ``manifold3d.Manifold`` and verify ``Error.NoError``."""
    tris = np.asarray(part.tris, dtype=np.int32)
    if part.watertight and part.signed_volume_mm3 < 0.0:
        tris = tris[:, [0, 2, 1]]

    use_m64 = hasattr(m3d, "Mesh64")

    def _build(tri_arr: np.ndarray) -> object:
        if use_m64:
            mesh = m3d.Mesh64(  # type: ignore[attr-defined]
                vert_properties=np.ascontiguousarray(verts_shifted_f64, dtype=np.float64),
                tri_verts=np.ascontiguousarray(tri_arr, dtype=np.uint64),
            )
        else:
            mesh = m3d.Mesh(  # type: ignore[attr-defined]
                vert_properties=np.ascontiguousarray(verts_shifted_f64, dtype=np.float32),
                tri_verts=np.ascontiguousarray(tri_arr, dtype=np.uint32),
            )
        mesh.merge()
        return m3d.Manifold(mesh)  # type: ignore[attr-defined]

    no_err = m3d.Error.NoError  # type: ignore[attr-defined]
    man = _build(tris)
    if man.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part.name!r} (manifold3d status: {man.status()})"  # type: ignore[attr-defined]
        )
    vol = float(man.volume())  # type: ignore[attr-defined]
    if math.isfinite(vol) and vol < 0.0:
        man = _build(tris[:, [0, 2, 1]])
        if man.status() != no_err:  # type: ignore[attr-defined]
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part.name!r} (manifold3d status: {man.status()})"  # type: ignore[attr-defined]
            )
    return man


def overlap_mesh_fp64(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the exact 3D boolean intersection mesh in FP64 world coordinates.

    Translates both solids relative to their shared midpoint before invoking ``manifold3d``
    (using ``Mesh64`` FP64 vertices when available and outward-orienting negative-volume
    closed solids) to preserve sub-micron intersection fidelity at large world offsets, then
    shifts the resulting clash mesh back into FP64 world space.

    Raises ``ValueError`` if either input mesh is non-manifold/open or if the boolean
    intersection reports a ``manifold3d`` error status.

    Returns ``(verts_mm_f64, tris_i32, volume_mm3)``.
    """
    empty_v = np.zeros((0, 3), dtype=np.float64)
    empty_t = np.zeros((0, 3), dtype=np.int32)

    off = np.asarray(offset_a_mm, dtype=np.float64).reshape(3)
    lo_a = part_a.aabb_min_mm + off
    hi_a = part_a.aabb_max_mm + off
    if _aabb_gap_f64(lo_a, hi_a, part_b.aabb_min_mm, part_b.aabb_max_mm) > 1.0e-7:
        return empty_v, empty_t, 0.0

    # Center both solids at their shared midpoint in FP64 before manifold3d boolean op.
    m3d = _lazy_manifold3d()
    no_err = m3d.Error.NoError
    common = 0.5 * ((part_a.origin_mm + off) + part_b.origin_mm)
    ma = part_a._manifold_centered
    mb = part_b._manifold_centered

    if ma is not None and mb is not None:
        if ma.status() != no_err:
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part_a.name!r} (manifold3d status: {ma.status()})"
            )
        if mb.status() != no_err:
            raise ValueError(
                f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
                f"{part_b.name!r} (manifold3d status: {mb.status()})"
            )
        shift_a = (part_a.origin_mm + off) - common
        shift_b = part_b.origin_mm - common
        if float(ma.volume()) < 0.0:
            ma_w = _make_manifold_fp64(m3d, part_a, part_a.verts_mm + (off - common))
        else:
            ma_w = ma.translate([float(shift_a[0]), float(shift_a[1]), float(shift_a[2])])
        if float(mb.volume()) < 0.0:
            mb_w = _make_manifold_fp64(m3d, part_b, part_b.verts_mm - common)
        else:
            mb_w = mb.translate([float(shift_b[0]), float(shift_b[1]), float(shift_b[2])])
    else:
        ma_w = _make_manifold_fp64(m3d, part_a, part_a.verts_mm + (off - common))
        mb_w = _make_manifold_fp64(m3d, part_b, part_b.verts_mm - common)

    if ma_w.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part_a.name!r} (manifold3d status: {ma_w.status()})"  # type: ignore[attr-defined]
        )
    if mb_w.status() != no_err:  # type: ignore[attr-defined]
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for non-manifold/open mesh "
            f"{part_b.name!r} (manifold3d status: {mb_w.status()})"  # type: ignore[attr-defined]
        )

    inter = ma_w ^ mb_w  # type: ignore[operator]
    if inter.status() != no_err:
        raise ValueError(
            f"Cannot compute exact boolean clash mesh for ({part_a.name!r}, {part_b.name!r}) "
            f"(manifold3d status: {inter.status()})"
        )
    if inter.is_empty():
        return empty_v, empty_t, 0.0

    vol = float(inter.volume())
    vol = max(0.0, vol) if math.isfinite(vol) else 0.0
    md = inter.to_mesh64() if hasattr(inter, "to_mesh64") else inter.to_mesh()
    raw_v = np.asarray(md.vert_properties[:, :3], dtype=np.float64).reshape(-1, 3)
    raw_t = np.asarray(md.tri_verts, dtype=np.int32).reshape(-1, 3)
    if raw_v.shape[0] == 0 or raw_t.shape[0] == 0:
        return empty_v, empty_t, 0.0

    verts_world = np.ascontiguousarray(raw_v + common[None, :], dtype=np.float64)
    tris_out = np.ascontiguousarray(raw_t, dtype=np.int32)
    return verts_world, tris_out, vol


def export_overlap_stl(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    out_path: str | Path,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> float:
    """Export the 3D boolean clash solid of ``(part_a + offset_a_mm) & part_b`` to a binary STL.

    Writes ``out_path`` only when the intersection contains at least one triangle, and returns
    the exact clash volume in mm^3.
    """
    verts, tris, vol = overlap_mesh_fp64(part_a, part_b, offset_a_mm=offset_a_mm)
    if tris.shape[0] > 0:
        write_binary_stl(
            out_path,
            verts,
            tris,
            header=f"runout clash {part_a.name} vs {part_b.name}",
        )
    return vol
