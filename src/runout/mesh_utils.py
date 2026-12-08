"""Strict FP64 mesh geometry, subdivision, crease normals, and lazy I/O helpers."""
from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .types import DEFAULT_CREASE_ANGLE_DEG

_RIGID_ORTHO_RTOL: float = 1.0e-5
_PROJ_ROW_ATOL: float = 1.0e-12


def _as_transform_4x4(
    transform_4x4: np.ndarray | Sequence[Sequence[float]] | None,
    *,
    max_coord_mm: float | None = None,
) -> np.ndarray:
    if transform_4x4 is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(transform_4x4, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"transform_4x4 must be finite (4, 4), got shape {arr.shape}")
    proj_max = float(np.max(np.abs(arr[3, :3])))
    w_err = abs(float(arr[3, 3]) - 1.0)
    if proj_max > _PROJ_ROW_ATOL or w_err > _PROJ_ROW_ATOL:
        raise ValueError(
            f"Affine transform_4x4 bottom row must be [0, 0, 0, 1], got {arr[3, :].tolist()}"
        )
    if max_coord_mm is not None and math.isfinite(max_coord_mm) and max_coord_mm > 0.0:
        if float(np.sum(np.abs(arr[3, :3]))) * float(max_coord_mm) > _PROJ_ROW_ATOL:
            raise ValueError(
                f"Affine transform_4x4 has non-negligible projective row {arr[3, :].tolist()} "
                f"at coordinate scale {max_coord_mm:.3e} mm"
            )
    out = np.array(arr, dtype=np.float64, copy=True, order="C")
    out[3, :] = (0.0, 0.0, 0.0, 1.0)
    return out


def _project_so3_fp64(R: np.ndarray) -> np.ndarray:
    """Polar / SVD projection of a near-orthogonal 3x3 matrix onto exact FP64 SO(3)."""
    u, _, vt = np.linalg.svd(R)
    r_proj = u @ vt
    if float(np.linalg.det(r_proj)) < 0.0:
        u[:, 2] = -u[:, 2]
        r_proj = u @ vt
    return np.ascontiguousarray(r_proj, dtype=np.float64)


def _is_rigid_transform_4x4(T: np.ndarray, *, rtol: float = _RIGID_ORTHO_RTOL) -> bool:
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    if float(np.max(np.abs(T[3, :3]))) > _PROJ_ROW_ATOL or abs(float(T[3, 3]) - 1.0) > _PROJ_ROW_ATOL:
        return False
    R = T[:3, :3]
    err = float(np.max(np.abs(R.T @ R - np.eye(3, dtype=np.float64))))
    if not (math.isfinite(err) and err <= rtol):
        return False
    det = float(np.linalg.det(R))
    return bool(math.isfinite(det) and det > 0.0)


def _as_rigid_transform_4x4(
    transform_4x4: np.ndarray | Sequence[Sequence[float]] | None,
    *,
    rtol: float = _RIGID_ORTHO_RTOL,
    max_coord_mm: float | None = None,
) -> np.ndarray:
    """Validate and return an exact FP64 proper right-handed SE(3) rigid transform (4, 4)."""
    arr = _as_transform_4x4(transform_4x4, max_coord_mm=max_coord_mm)
    R = arr[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3, dtype=np.float64))))
    if not (math.isfinite(ortho_err) and ortho_err <= rtol):
        raise ValueError(
            f"Rigid transform_4x4 must have an orthonormal 3x3 rotation "
            f"(max |R^T R - I|={ortho_err:.3e} > {rtol:.1e})"
        )
    det = float(np.linalg.det(R))
    if not (math.isfinite(det) and det > 0.0):
        raise ValueError(
            f"Rigid transform_4x4 must be proper right-handed (det(R) > 0), got det(R)={det:.6g}"
        )
    proj_tol = (
        1.0e-11 / max(1.0, float(max_coord_mm))
        if (max_coord_mm is not None and math.isfinite(max_coord_mm) and max_coord_mm > 0.0)
        else 0.0
    )
    if ortho_err > proj_tol:
        arr[:3, :3] = _project_so3_fp64(R)
    return arr


_HASH_C1_U64 = np.uint64(0x9E3779B185EBCA87)
_HASH_C2_U64 = np.uint64(0xC2B2AE3D27D4EB4F)
_HASH_C3_U64 = np.uint64(0x94D049BB133111EB)
_PACK44_MASK = np.uint64(0xFFFFFFFFFFF00000)
_PACK20_MASK = np.uint64(0x00000000000FFFFF)
_PACK20_STEP = np.uint64(0x0000000000100000)


def _exact_dedup_f64(v_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collision-checked in-place uint64 SIMD sort exact deduplication for contiguous FP64 (N, 3)."""
    n_v = int(v_norm.shape[0])
    if n_v <= 1:
        idx = np.arange(n_v, dtype=np.int32)
        return idx, idx.copy()
    u64 = v_norm.view(np.uint64)
    h = (
        (u64[:, 0] * _HASH_C1_U64)
        ^ (u64[:, 1] * _HASH_C2_U64)
        ^ (u64[:, 2] * _HASH_C3_U64)
    )
    if n_v <= 1_048_576:
        packed = (h & _PACK44_MASK) | np.arange(n_v, dtype=np.uint64)
        packed.sort(kind="quicksort")
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        np.greater_equal(packed[1:] ^ packed[:-1], _PACK20_STEP, out=diff[1:])
        order = (packed & _PACK20_MASK).astype(np.int32)
    else:
        order = np.argsort(h, kind="quicksort")
        hs = h[order]
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        np.not_equal(hs[1:], hs[:-1], out=diff[1:])
    first_exact = order[diff]
    exact_groups = np.cumsum(diff, dtype=np.int32) - np.int32(1)
    inv_exact = np.empty(n_v, dtype=np.int32)
    inv_exact[order] = exact_groups
    if not np.array_equal(u64[first_exact][inv_exact], u64):
        v_keys = v_norm.view(np.dtype((np.void, 24))).ravel()
        order = np.argsort(v_keys, kind="quicksort")
        ks = v_keys[order]
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        diff[1:] = ks[1:] != ks[:-1]
        first_exact = order[diff]
        exact_groups = np.cumsum(diff, dtype=np.int32) - np.int32(1)
        inv_exact = np.empty(n_v, dtype=np.int32)
        inv_exact[order] = exact_groups
    return first_exact, inv_exact


def _exact_dedup_f32(v_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collision-checked in-place uint64 SIMD sort exact deduplication for contiguous float32 (N, 3)."""
    n_v = int(v_norm.shape[0])
    if n_v <= 1:
        idx = np.arange(n_v, dtype=np.int32)
        return idx, idx.copy()
    u32 = v_norm.view(np.uint32)
    h = (
        (u32[:, 0].astype(np.uint64) * _HASH_C1_U64)
        ^ (u32[:, 1].astype(np.uint64) * _HASH_C2_U64)
        ^ (u32[:, 2].astype(np.uint64) * _HASH_C3_U64)
    )
    if n_v <= 1_048_576:
        packed = (h & _PACK44_MASK) | np.arange(n_v, dtype=np.uint64)
        packed.sort(kind="quicksort")
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        np.greater_equal(packed[1:] ^ packed[:-1], _PACK20_STEP, out=diff[1:])
        order = (packed & _PACK20_MASK).astype(np.int32)
    else:
        order = np.argsort(h, kind="quicksort")
        hs = h[order]
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        np.not_equal(hs[1:], hs[:-1], out=diff[1:])
    first_exact = order[diff]
    exact_groups = np.cumsum(diff, dtype=np.int32) - np.int32(1)
    inv_exact = np.empty(n_v, dtype=np.int32)
    inv_exact[order] = exact_groups
    if not np.array_equal(u32[first_exact][inv_exact], u32):
        v_keys = v_norm.view(np.dtype((np.void, 12))).ravel()
        order = np.argsort(v_keys, kind="quicksort")
        ks = v_keys[order]
        diff = np.empty(n_v, dtype=bool)
        diff[0] = True
        diff[1:] = ks[1:] != ks[:-1]
        first_exact = order[diff]
        exact_groups = np.cumsum(diff, dtype=np.int32) - np.int32(1)
        inv_exact = np.empty(n_v, dtype=np.int32)
        inv_exact[order] = exact_groups
    return first_exact, inv_exact


def _weld_points_tol_fp64(
    verts_in: np.ndarray,
    weld_tol_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld vertices within Euclidean distance ``weld_tol_mm`` without grid-boundary splits.

    Returns ``(welded_verts_f64, inv_map_i32)`` where ``inv_map_i32[i]`` gives the welded
    vertex index for input vertex ``i``.
    """
    verts = np.asarray(verts_in, dtype=np.float64).reshape(-1, 3)
    n_v = int(verts.shape[0])
    if n_v == 0 or weld_tol_mm <= 0.0:
        return np.ascontiguousarray(verts, dtype=np.float64), np.arange(n_v, dtype=np.int32)

    # Normalize -0.0 -> +0.0 before exact deduplication
    v_norm = np.ascontiguousarray(verts + 0.0, dtype=np.float64)
    first_exact, inv_exact = _exact_dedup_f64(v_norm)
    u_verts = np.ascontiguousarray(v_norm[first_exact], dtype=np.float64)
    n_u = int(u_verts.shape[0])
    if n_u <= 1:
        return u_verts, inv_exact

    pairs = cKDTree(u_verts, compact_nodes=False, balanced_tree=False).query_pairs(
        r=float(weld_tol_mm), output_type="ndarray"
    )
    if pairs.shape[0] == 0:
        return u_verts, inv_exact

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_u, n_u)).tocsr()
    _, labels = connected_components(adj, directed=False)
    labels_i32 = np.asarray(labels, dtype=np.int32)
    _, first_u = np.unique(labels_i32, return_index=True)
    welded = np.ascontiguousarray(u_verts[first_u], dtype=np.float64)
    return welded, np.ascontiguousarray(labels_i32[inv_exact], dtype=np.int32)


def _weld_points_tol_f32_exact(
    verts_f32_in: np.ndarray,
    weld_tol_mm: float,
    *,
    inplace_zero_norm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Lossless IEEE-754 float32 -> FP64 vertex welding for binary STL streams.

    Deduplicates exact float32 triples via collision-checked uint64 hash sort before
    upcasting to FP64, then skips ``cKDTree`` for every vertex whose 3 float32 coordinates
    all have ``ulp_below(|c|) > weld_tol_mm`` (mathematically guaranteed to have no
    distinct float32 neighbor within ``weld_tol_mm``).
    """
    v_f32 = np.ascontiguousarray(verts_f32_in, dtype=np.float32).reshape(-1, 3)
    n_v = int(v_f32.shape[0])
    if n_v == 0 or weld_tol_mm <= 0.0:
        return np.ascontiguousarray(v_f32, dtype=np.float64), np.arange(n_v, dtype=np.int32)

    # IEEE-754: -0.0f + +0.0f == +0.0f without altering any finite non-zero float32.
    if inplace_zero_norm:
        v_f32 += np.float32(0.0)
        v_norm = v_f32
    else:
        v_norm = np.ascontiguousarray(v_f32 + np.float32(0.0), dtype=np.float32)
    first_exact, inv_exact = _exact_dedup_f32(v_norm)
    u_f32 = v_norm[first_exact]
    if not np.all(np.isfinite(u_f32)):
        raise ValueError("Mesh contains non-finite vertex coordinates")
    u_verts = np.ascontiguousarray(u_f32, dtype=np.float64)
    n_u = int(u_verts.shape[0])
    if n_u <= 1:
        return u_verts, inv_exact

    # Exact IEEE-754 float32 ULP lower-bound pre-filter:
    # Any vertex with |x|, |y|, |z| >= coord_thr has nearest distinct float32 >= ulp_below(coord_thr) > weld_tol_mm.
    tol = float(weld_tol_mm)
    e_thr = math.floor(math.log2(tol)) + 25
    coord_thr = math.ldexp(1.0, e_thr) if e_thr < 126 else float("inf")
    while coord_thr < 1.0e37:
        c32 = np.float32(coord_thr)
        if float(c32) - float(np.nextafter(c32, np.float32(0.0))) > tol:
            break
        coord_thr *= 2.0

    if coord_thr < 1.0e37:
        near_mask = np.any(np.abs(u_f32) < np.float32(coord_thr), axis=1)
        if not bool(near_mask.any()):
            return u_verts, inv_exact
        near_idx = np.flatnonzero(near_mask)
        if near_idx.size <= 1:
            return u_verts, inv_exact
        # Single GIL-releasing C++ cKDTree query over only the near-axis subset
        pairs_sub = cKDTree(
            u_verts[near_idx], compact_nodes=False, balanced_tree=False
        ).query_pairs(r=tol, output_type="ndarray")
        if pairs_sub.shape[0] == 0:
            return u_verts, inv_exact
        pairs = near_idx[pairs_sub]
    else:
        pairs = cKDTree(u_verts, compact_nodes=False, balanced_tree=False).query_pairs(
            r=tol, output_type="ndarray"
        )

    if pairs.shape[0] == 0:
        return u_verts, inv_exact

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_u, n_u)).tocsr()
    _, labels = connected_components(adj, directed=False)
    labels_i32 = np.asarray(labels, dtype=np.int32)
    _, first_u = np.unique(labels_i32, return_index=True)
    welded = np.ascontiguousarray(u_verts[first_u], dtype=np.float64)
    return welded, np.ascontiguousarray(labels_i32[inv_exact], dtype=np.int32)


def _apply_transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts64 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if np.array_equal(T, np.eye(4, dtype=np.float64)):
        return np.ascontiguousarray(pts64, dtype=np.float64)
    return np.ascontiguousarray(pts64 @ T[:3, :3].T + T[:3, 3], dtype=np.float64)


def _unit_vec3(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError("Direction vector must contain 3 finite numbers")
    norm = float(np.linalg.norm(arr))
    if not (math.isfinite(norm) and norm > 0.0):
        raise ValueError("Direction vector must be non-zero")
    return np.ascontiguousarray(arr / norm, dtype=np.float64)


def _orthonormal_basis_from_z(z_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = _unit_vec3(z_unit)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(z[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(ref, z)
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    y = y / float(np.linalg.norm(y))
    return x, y, z


def _aabb_gap_f64(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> float:
    diff = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    return float(np.linalg.norm(diff))


def _aabb_gap_batch_f64(
    lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray
) -> np.ndarray:
    diff = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    return np.sqrt(np.einsum("...i,...i->...", diff, diff))


def _mesh_metrics_fp64(
    verts_mm: np.ndarray, tris: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray, bool]:
    """Return `(signed_volume_mm3, surface_area_mm2, tri_normals, tri_areas, watertight)`."""
    if tris.shape[0] == 0 or verts_mm.shape[0] == 0:
        return (
            0.0,
            0.0,
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            False,
        )
    v0 = verts_mm[tris[:, 0]]
    v1 = verts_mm[tris[:, 1]]
    v2 = verts_mm[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    cx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    cy = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    cz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    dbl_area = np.sqrt(cx * cx + cy * cy + cz * cz)
    tri_areas = 0.5 * dbl_area
    inv_dbl = np.where(dbl_area > 1.0e-30, 1.0 / np.where(dbl_area > 1.0e-30, dbl_area, 1.0), 0.0)
    tri_normals = np.empty((tris.shape[0], 3), dtype=np.float64)
    tri_normals[:, 0] = cx * inv_dbl
    tri_normals[:, 1] = cy * inv_dbl
    tri_normals[:, 2] = cz * inv_dbl
    # Exact vector-algebra identity: (v0 - c) . ((v1 - c) x (v2 - c)) == (v0 - c) . (e1 x e2)
    c = verts_mm.mean(axis=0)
    signed_vol = float(
        (
            np.dot(v0[:, 0] - c[0], cx)
            + np.dot(v0[:, 1] - c[1], cy)
            + np.dot(v0[:, 2] - c[2], cz)
        )
        / 6.0
    )
    surf_area = float(np.sum(tri_areas))

    # Watertight check via bit-0-packed in-place uint64 sort:
    # closed orientable manifold iff every undirected edge (lo, hi) appears exactly twice
    # with opposite half-edge directions -> sorted pairs are (2*E, 2*E + 1) with distinct E.
    if tris.shape[0] < 4 or (tris.shape[0] & 1) != 0:
        watertight = False
    else:
        n_t = int(tris.shape[0])
        eu = np.empty(3 * n_t, dtype=np.uint64)
        ev = np.empty(3 * n_t, dtype=np.uint64)
        t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
        eu[:n_t] = t0
        eu[n_t : 2 * n_t] = t1
        eu[2 * n_t :] = t2
        ev[:n_t] = t1
        ev[n_t : 2 * n_t] = t2
        ev[2 * n_t :] = t0
        fwd = eu < ev
        lo = np.where(fwd, eu, ev)
        hi = np.where(fwd, ev, eu)
        keys = (lo << np.uint64(33)) | (hi << np.uint64(1)) | fwd.astype(np.uint64)
        keys.sort(kind="quicksort")
        even = keys[0::2]
        odd = keys[1::2]
        watertight = bool(
            keys.size > 0
            and np.all((even & np.uint64(1)) == np.uint64(0))
            and np.all(odd == (even + np.uint64(1)))
            and (even.size <= 1 or np.all(even[1:] != even[:-1]))
        )
    return signed_vol, surf_area, tri_normals, tri_areas, watertight


def mesh_edge_diagnostics(n_verts: int, tris: np.ndarray) -> dict[str, int]:
    """Return exact undirected edge manifold/winding diagnostics for triangle mesh ``tris``.

    Returns a dict with integer counts:
    - ``open_edges``: undirected edges incident to exactly 1 triangle (boundary / holes).
    - ``nonmanifold_edges``: undirected edges incident to 3+ triangles (e.g., 4-way edges
      from unfused overlapping solids).
    - ``flipped_edges``: undirected edges incident to exactly 2 triangles sharing the same
      half-edge orientation (inconsistent triangle winding).
    """
    t = np.asarray(tris)
    n_t = int(t.shape[0]) if t.ndim == 2 else 0
    if int(n_verts) <= 0 or n_t == 0:
        return {"open_edges": 0, "nonmanifold_edges": 0, "flipped_edges": 0}

    eu = np.empty(3 * n_t, dtype=np.uint64)
    ev = np.empty(3 * n_t, dtype=np.uint64)
    t0, t1, t2 = t[:, 0], t[:, 1], t[:, 2]
    eu[:n_t] = t0
    eu[n_t : 2 * n_t] = t1
    eu[2 * n_t :] = t2
    ev[:n_t] = t1
    ev[n_t : 2 * n_t] = t2
    ev[2 * n_t :] = t0
    fwd = eu < ev
    lo = np.where(fwd, eu, ev)
    hi = np.where(fwd, ev, eu)
    # Bit 0 stores half-edge direction (lo -> hi iff 1); bits 1..63 store undirected edge (lo, hi).
    keys = (lo << np.uint64(33)) | (hi << np.uint64(1)) | fwd.astype(np.uint64)
    del eu, ev, fwd, lo, hi
    keys.sort(kind="quicksort")

    undir = keys >> np.uint64(1)
    diff = np.empty(undir.size, dtype=bool)
    diff[0] = True
    diff[1:] = undir[1:] != undir[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = undir.size
    counts = ends - starts

    open_edges = int(np.count_nonzero(counts == 1))
    nonmanifold_edges = int(np.count_nonzero(counts > 2))
    s2 = starts[counts == 2]
    flipped_edges = int(np.count_nonzero(keys[s2] == keys[s2 + 1])) if s2.size > 0 else 0
    return {
        "open_edges": open_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "flipped_edges": flipped_edges,
    }


_SHELL_PARITY_DIRS = (
    np.array([0.97864193, 0.11318034, 0.17182818], dtype=np.float64),
    np.array([-0.41318034, 0.70824829, -0.57182818], dtype=np.float64),
    np.array([0.23171941, -0.61942817, 0.74986213], dtype=np.float64),
)


def _point_in_closed_shell_parity_fp64(
    pt: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    scale: float = 1.0,
) -> bool:
    """Orientation-independent 3-ray majority-vote Jordan-Brouwer point-in-shell test."""
    s = pt[None, :] - v0
    sc = max(float(scale), 1.0e-30)
    det_tol = 1.0e-24 * sc * sc
    t_tol = 1.0e-12 * sc
    votes = 0
    for d in _SHELL_PARITY_DIRS:
        h = np.cross(d[None, :], e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > det_tol
        if not np.any(ok):
            continue
        inv_det = 1.0 / np.where(ok, det, 1.0)
        u = inv_det * np.einsum("ij,ij->i", s, h)
        m_u = ok & (u >= 0.0) & (u <= 1.0)
        if not np.any(m_u):
            continue
        q = np.cross(s[m_u], e1[m_u])
        inv_d = inv_det[m_u]
        v = inv_d * (q @ d)
        t = inv_d * np.einsum("ij,ij->i", e2[m_u], q)
        cnt = int(np.count_nonzero((v >= 0.0) & ((u[m_u] + v) <= 1.0) & (t > t_tol)))
        votes += cnt & 1
        if votes >= 2:
            return True
    return votes >= 2


def _classify_watertight_shells_fp64(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    tri_cc: np.ndarray,
    n_cc: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Classify closed shells by containment nesting depth (even=solid body, odd=cavity).

    Returns ``(n_solid_bodies, cc_vols, depths, rep_tris)`` where ``rep_tris[c]`` is the
    best-conditioned non-degenerate triangle index in shell ``c`` (or first triangle if degenerate).
    """
    n_cc_i = int(n_cc)
    cc_vols = np.zeros(n_cc_i, dtype=np.float64)
    lo = np.full((n_cc_i, 3), np.inf, dtype=np.float64)
    hi = np.full((n_cc_i, 3), -np.inf, dtype=np.float64)
    rep_pts = np.zeros((n_cc_i, 3), dtype=np.float64)
    rep_tris = np.full(n_cc_i, -1, dtype=np.int32)
    shell_tris_list: list[np.ndarray] = []

    for cid in range(n_cc_i):
        t_idx = np.flatnonzero(tri_cc == cid)
        if t_idx.size == 0:
            shell_tris_list.append(np.zeros((0, 3), dtype=np.int32))
            continue
        ts = tris[t_idx]
        shell_tris_list.append(ts)
        v0 = verts_mm[ts[:, 0]]
        v1 = verts_mm[ts[:, 1]]
        v2 = verts_mm[ts[:, 2]]
        pts_c = verts_mm[np.unique(ts.ravel())]
        lo[cid] = pts_c.min(axis=0)
        hi[cid] = pts_c.max(axis=0)
        c_mid = 0.5 * (lo[cid] + hi[cid])
        w0 = v0 - c_mid
        w1 = v1 - c_mid
        w2 = v2 - c_mid
        cc_vols[cid] = float(np.sum(np.einsum("ij,ij->i", w0, np.cross(w1, w2))) / 6.0)
        cr = np.cross(v1 - v0, v2 - v0)
        area2 = np.einsum("ij,ij->i", cr, cr)
        pick_loc = int(np.argmax(area2))
        rep_tris[cid] = np.int32(t_idx[pick_loc])
        rep_pts[cid] = (v0[pick_loc] + v1[pick_loc] + v2[pick_loc]) * (1.0 / 3.0)

    depths = np.zeros(n_cc_i, dtype=np.int32)
    abs_vols = np.abs(cc_vols)
    shell_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for a in range(n_cc_i):
        if rep_tris[a] < 0:
            continue
        pa = rep_pts[a]
        for b in range(n_cc_i):
            if a == b or rep_tris[b] < 0:
                continue
            if abs_vols[a] >= abs_vols[b]:
                continue
            ext_b = max(float(np.max(hi[b] - lo[b])), 1.0e-30)
            aabb_tol = 1.0e-7 * ext_b
            if np.any(lo[a] < lo[b] - aabb_tol) or np.any(hi[a] > hi[b] + aabb_tol):
                continue
            geom_b = shell_cache.get(b)
            if geom_b is None:
                tb = shell_tris_list[b]
                vb0 = verts_mm[tb[:, 0]]
                geom_b = (vb0, verts_mm[tb[:, 1]] - vb0, verts_mm[tb[:, 2]] - vb0, ext_b)
                shell_cache[b] = geom_b
            if _point_in_closed_shell_parity_fp64(
                pa, geom_b[0], geom_b[1], geom_b[2], scale=geom_b[3]
            ):
                depths[a] += 1

    valid_shells = rep_tris >= 0
    n_solids = int(np.count_nonzero(valid_shells & ((depths & 1) == 0)))
    if n_solids == 0 and np.any(valid_shells):
        n_solids = int(np.count_nonzero(valid_shells))
    return n_solids, cc_vols, depths, rep_tris


def _analyze_components_graph(
    n_verts: int,
    tris: np.ndarray,
    verts_mm: np.ndarray | None = None,
    *,
    watertight: bool = False,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute connected components and (for watertight multi-shell meshes) exact containment.

    Returns ``(n_solid_bodies, rep_verts, neg_cavity_rep_tris, tri_cc, cc_vols, depths)``.
    """
    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f64 = np.zeros(0, dtype=np.float64)
    if n_verts == 0 or tris.shape[0] == 0:
        return 0, empty_i32, empty_i32, empty_i32, empty_f64, empty_i32
    used = np.zeros(n_verts, dtype=bool)
    used[tris.ravel()] = True
    n_u = int(np.count_nonzero(used))
    if n_u == n_verts:
        used_idx = None
        rt = tris
    else:
        used_idx = np.flatnonzero(used)
        remap = np.full(n_verts, -1, dtype=np.int32)
        remap[used_idx] = np.arange(n_u, dtype=np.int32)
        rt = remap[tris]
    rows = np.concatenate([rt[:, 0], rt[:, 1], rt[:, 2]])
    cols = np.concatenate([rt[:, 1], rt[:, 2], rt[:, 0]])
    adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_u, n_u)).tocsr()
    n_cc, labels = connected_components(adj, directed=False)
    _, first_u = np.unique(labels, return_index=True)
    rep_verts = first_u.astype(np.int32) if used_idx is None else used_idx[first_u].astype(np.int32)
    tri_cc = np.asarray(labels[rt[:, 0]], dtype=np.int32)
    if watertight and verts_mm is not None and n_cc > 1:
        n_solids, cc_vols, depths, rep_tris = _classify_watertight_shells_fp64(
            verts_mm, tris, tri_cc, int(n_cc)
        )
        cav_mask = (rep_tris >= 0) & ((depths & 1) == 1)
        neg_rep = rep_tris[cav_mask].astype(np.int32, copy=True) if np.any(cav_mask) else empty_i32
        return int(n_solids), rep_verts, neg_rep, tri_cc, cc_vols, depths
    if watertight and verts_mm is not None and n_cc == 1:
        return 1, rep_verts, empty_i32, tri_cc, empty_f64, np.zeros(1, dtype=np.int32)
    return int(n_cc), rep_verts, empty_i32, tri_cc, empty_f64, np.zeros(int(n_cc), dtype=np.int32)


def _count_components_graph(
    n_verts: int,
    tris: np.ndarray,
    verts_mm: np.ndarray | None = None,
    *,
    watertight: bool = False,
) -> tuple[int, np.ndarray]:
    n_solids, rep_verts, _, _, _, _ = _analyze_components_graph(
        n_verts, tris, verts_mm, watertight=watertight
    )
    return int(n_solids), rep_verts


def _subdivide_large_triangles_fp64(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    max_edge_mm: float,
    *,
    max_total_tris: int = 80_000,
    max_rounds: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Longest-edge midpoint bisection of oversized planar triangles for tight BVH bounds.

    Preserves exact surface geometry to machine precision (midpoints lie identically on
    the original triangle plane and edges) while keeping triangle circumradii bounded.
    """
    if tris.shape[0] == 0 or max_edge_mm <= 0.0 or tris.shape[0] >= max_total_tris:
        return verts_mm, tris

    v_cur = np.ascontiguousarray(verts_mm, dtype=np.float64)
    t_cur = np.ascontiguousarray(tris, dtype=np.int32)
    thr_sq = max_edge_mm * max_edge_mm

    for _ in range(max_rounds):
        if t_cur.shape[0] >= max_total_tris:
            break
        v0 = v_cur[t_cur[:, 0]]
        v1 = v_cur[t_cur[:, 1]]
        v2 = v_cur[t_cur[:, 2]]
        d01 = v1 - v0
        e01 = d01[:, 0] * d01[:, 0] + d01[:, 1] * d01[:, 1] + d01[:, 2] * d01[:, 2]
        d12 = v2 - v1
        e12 = d12[:, 0] * d12[:, 0] + d12[:, 1] * d12[:, 1] + d12[:, 2] * d12[:, 2]
        d20 = v0 - v2
        e20 = d20[:, 0] * d20[:, 0] + d20[:, 1] * d20[:, 1] + d20[:, 2] * d20[:, 2]
        big = (e01 > thr_sq) | (e12 > thr_sq) | (e20 > thr_sq)
        n_big = int(np.count_nonzero(big))
        if n_big == 0 or (t_cur.shape[0] + n_big) > max_total_tris:
            break

        keep_tris = t_cur[~big]
        split_tris = t_cur[big]
        b01 = e01[big]
        b12 = e12[big]
        b20 = e20[big]
        # Argmax over 3 edges strictly on the subset to be split (matching np.argmax tie-breaking)
        l_idx = np.where((b01 >= b12) & (b01 >= b20), 0, np.where(b12 >= b20, 1, 2))
        ar = np.arange(n_big)
        i0 = split_tris[ar, l_idx]
        i1 = split_tris[ar, (l_idx + 1) % 3]
        i2 = split_tris[ar, (l_idx + 2) % 3]

        elo = np.minimum(i0, i1).astype(np.int64)
        ehi = np.maximum(i0, i1).astype(np.int64)
        ekeys = (elo << 32) | ehi
        _, first_idx, inv = np.unique(ekeys, return_index=True, return_inverse=True)
        mids = 0.5 * (v_cur[i0[first_idx]] + v_cur[i1[first_idx]])
        im = v_cur.shape[0] + inv.astype(np.int32)
        v_cur = np.ascontiguousarray(np.vstack([v_cur, mids]), dtype=np.float64)
        new_t1 = np.column_stack([i0, im, i2]).astype(np.int32)
        new_t2 = np.column_stack([im, i1, i2]).astype(np.int32)
        t_cur = np.ascontiguousarray(np.vstack([keep_tris, new_t1, new_t2]), dtype=np.int32)

    return v_cur, t_cur


def _compute_crease_and_smooth_normals(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    tri_normals: np.ndarray,
    crease_angle_deg: float = DEFAULT_CREASE_ANGLE_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(crease_edges [T, 3] bool, corner_smooth_normals [T, 3, 3] float64)`.

    `crease_edges[t, e]` corresponds to edge `e` of triangle `t`:
      - e=0: (v0, v1) opposite corner v2
      - e=1: (v1, v2) opposite corner v0
      - e=2: (v2, v0) opposite corner v1
    Smooth vertex normals are averaged strictly within smooth connected regions
    (dihedral angle <= `crease_angle_deg`), preserving razor-sharp face normals
    across corners and fillets.
    """
    n_t = int(tris.shape[0])
    if n_t == 0:
        return np.zeros((0, 3), dtype=bool), np.zeros((0, 3, 3), dtype=np.float64)

    cos_thr = math.cos(math.radians(crease_angle_deg))

    # Build 3*T half-edges: (u, v, tri_id, edge_slot)
    u = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]]).astype(np.int64)
    v = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]]).astype(np.int64)
    t_id = np.tile(np.arange(n_t, dtype=np.int32), 3)
    e_slot = np.repeat(np.arange(3, dtype=np.int32), n_t)

    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = (lo << 32) | hi
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    st = t_id[order]
    se = e_slot[order]

    crease_edges = np.ones((n_t, 3), dtype=bool)
    # Pairs of adjacent identical keys in sorted list
    if sk.size >= 2:
        # Identify runs of exactly 2 (manifold shared edges)
        diff_prev = np.empty(sk.size, dtype=bool)
        diff_prev[0] = True
        diff_prev[1:] = sk[1:] != sk[:-1]
        run_starts = np.flatnonzero(diff_prev)
        run_ends = np.empty_like(run_starts)
        run_ends[:-1] = run_starts[1:]
        run_ends[-1] = sk.size
        run_lens = run_ends - run_starts

        pair_starts = run_starts[run_lens == 2]
        if pair_starts.size > 0:
            t1 = st[pair_starts]
            e1 = se[pair_starts]
            t2 = st[pair_starts + 1]
            e2 = se[pair_starts + 1]
            dots = np.einsum("ij,ij->i", tri_normals[t1], tri_normals[t2])
            smooth = dots >= cos_thr
            if np.any(smooth):
                st1, se1 = t1[smooth], e1[smooth]
                st2, se2 = t2[smooth], e2[smooth]
                crease_edges[st1, se1] = False
                crease_edges[st2, se2] = False
                # Smooth triangle connected components
                rows = np.concatenate([st1, st2])
                cols = np.concatenate([st2, st1])
                adj = coo_matrix(
                    (np.ones(rows.size, dtype=np.int8), (rows, cols)),
                    shape=(n_t, n_t),
                ).tocsr()
                _, tri_group = connected_components(adj, directed=False)
            else:
                tri_group = np.arange(n_t, dtype=np.int32)
        else:
            tri_group = np.arange(n_t, dtype=np.int32)
    else:
        tri_group = np.arange(n_t, dtype=np.int32)

    # Area-weighted (cross-product) smooth normals per (vertex_id, smooth_group)
    v0 = verts_mm[tris[:, 0]]
    v1 = verts_mm[tris[:, 1]]
    v2 = verts_mm[tris[:, 2]]
    raw_cross = np.cross(v1 - v0, v2 - v0)  # norm = 2 * area

    vg_v = tris.ravel().astype(np.int64)
    vg_g = np.repeat(tri_group.astype(np.int64), 3)
    vg_keys = (vg_g << 32) | vg_v
    _, inv = np.unique(vg_keys, return_inverse=True)
    n_unique = int(inv.max()) + 1 if inv.size > 0 else 0
    accum = np.empty((n_unique, 3), dtype=np.float64)
    rc_rep = np.repeat(raw_cross, 3, axis=0)
    accum[:, 0] = np.bincount(inv, weights=rc_rep[:, 0], minlength=n_unique)
    accum[:, 1] = np.bincount(inv, weights=rc_rep[:, 1], minlength=n_unique)
    accum[:, 2] = np.bincount(inv, weights=rc_rep[:, 2], minlength=n_unique)
    norms = np.linalg.norm(accum, axis=1)
    valid_n = norms > 1.0e-30
    accum[valid_n] /= norms[valid_n, None]
    corner_smooth = accum[inv].reshape(n_t, 3, 3)

    # Guard against inverted/degenerate corner normals relative to flat normal
    align = np.einsum("tki,ti->tk", corner_smooth, tri_normals)
    bad = align < 0.5
    if np.any(bad):
        corner_smooth = np.where(bad[:, :, None], tri_normals[:, None, :], corner_smooth)

    return crease_edges, np.ascontiguousarray(corner_smooth, dtype=np.float64)


def _lazy_extract_step(
    step_source: str | Path | bytes | bytearray | memoryview,
    *,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Lazily invoke `step_io.extract_step_surface_mesh` for paths or bytes."""
    from .step_io import extract_step_surface_mesh

    if isinstance(step_source, (bytes, bytearray, memoryview)):
        with tempfile.TemporaryDirectory(prefix="runout_step_") as tmpdir:
            tmp_path = Path(tmpdir) / "part.step"
            tmp_path.write_bytes(bytes(step_source))
            return extract_step_surface_mesh(
                tmp_path,
                linear_deflection_mm=linear_deflection_mm,
                angular_deflection_rad=angular_deflection_rad,
            )
    return extract_step_surface_mesh(
        Path(step_source),
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
    )


def _lazy_manifold3d() -> Any:
    try:
        import manifold3d
    except ImportError as exc:
        raise ImportError(
            'Exact 3D boolean overlap volume requires optional dependency "manifold3d". '
            'Install it with: pip install "runout[boolean]"'
        ) from exc

    return manifold3d


def _manifold3d_available() -> bool:
    """Return True iff the optional ``manifold3d`` boolean backend can be imported."""
    try:
        _lazy_manifold3d()
        return True
    except ImportError:
        return False


def _build_centered_manifold(
    verts_mm: np.ndarray, tris: np.ndarray, origin_mm: np.ndarray
) -> tuple[Any | None, int | None]:
    """Build a centered FP64 `manifold3d.Manifold` and return `(manifold, n_components)`."""
    try:
        m3d = _lazy_manifold3d()
    except Exception:
        return None, None
    if verts_mm.shape[0] == 0 or tris.shape[0] == 0:
        return None, 0
    if hasattr(m3d, "Mesh64"):
        vp = np.ascontiguousarray(verts_mm - origin_mm, dtype=np.float64)
        tv = np.ascontiguousarray(tris, dtype=np.uint64)
        mesh = m3d.Mesh64(vert_properties=vp, tri_verts=tv)
    else:
        vp = np.ascontiguousarray(verts_mm - origin_mm, dtype=np.float32)
        tv = np.ascontiguousarray(tris, dtype=np.uint32)
        mesh = m3d.Mesh(vert_properties=vp, tri_verts=tv)
    mf = m3d.Manifold(mesh)
    if mf.status() != m3d.Error.NoError:
        mesh.merge()
        mf = m3d.Manifold(mesh)
    if mf.status() != m3d.Error.NoError or mf.is_empty():
        return None, None
    return mf, int(len(mf.decompose()))

