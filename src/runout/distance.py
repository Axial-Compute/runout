"""Exact FP64 pairwise distance, penetration depth, and selective boolean overlap volume."""
from __future__ import annotations

import math
import os
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .cpu_bvh import (
    _cpu_dual_bvh_distance,
    _cpu_find_overlapping_tri_pairs,
    _cpu_point_in_mesh_parity,
    _cpu_point_in_mesh_winding_number,
    _cpu_points_to_mesh_dist,
    _cross3_np,
    _dot3_np,
    _open_seam_alternating_cross_np,
    _pt_tri_dist_sq_np,
    _tri_tri_strict_cross_np,
)
from .gpu_mesh_prep import gpu_batch_compute_slab_vmax_f32
from .kernels import _get_warp_kernels
from .mesh_utils import (
    _PROJ_ROW_ATOL,
    _RIGID_ORTHO_RTOL,
    _aabb_gap_f64,
    _as_rigid_transform_4x4,
    _lazy_manifold3d,
    _project_so3_fp64,
)
from .part import GpuBvhPart, _coerce_part
from .runtime import _cpu_worker_count, _ensure_warp_module_loaded, _get_cpu_pool, warp_available
from .types import PairDistanceResult

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

_EYE3_F64 = np.eye(3, dtype=np.float64)
_EYE3_F64.setflags(write=False)
_EYE4_F64 = np.eye(4, dtype=np.float64)
_EYE4_F64.setflags(write=False)
_ROW3_F64 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_ROW3_F64.setflags(write=False)
_TRI_FINE_LEAF = 4


def _validate_max_dist_mm(max_dist_mm: float | None) -> float | None:
    if max_dist_mm is None:
        return None
    val = float(max_dist_mm)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"max_dist_mm must be finite and >= 0, got {max_dist_mm!r}")
    return val


def _as_offset3_f64(
    offset: Sequence[float] | np.ndarray, *, name: str = "offset_a_mm"
) -> np.ndarray:
    arr = np.asarray(offset, dtype=np.float64)
    if arr.size != 3 or arr.ndim > 2 or (arr.ndim == 2 and 1 not in arr.shape):
        raise ValueError(f"{name} must have 3 elements, got shape {arr.shape}")
    out = np.ascontiguousarray(arr.reshape(3), dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite values, got {offset!r}")
    return out


def _part_pen_mode(part: GpuBvhPart, wt: bool) -> int:
    """Return 3 for open/non-watertight surface (GWN |w|>0.5), 1 for outward solid, 2 for inverted solid."""
    if not wt:
        return 3
    return 2 if float(part.signed_volume_mm3) < 0.0 else 1


def _part_outward_sign(part: GpuBvhPart, wt: bool) -> float:
    return -1.0 if (wt and float(part.signed_volume_mm3) < 0.0) else 1.0


def _part_outward_sign_gpu(part: GpuBvhPart, wt: bool) -> float:
    """Outward normal sign for GPU crossing probes (`0.0` for open sheets so coplanar solid checks skip)."""
    if not wt:
        return 0.0
    return -1.0 if float(part.signed_volume_mm3) < 0.0 else 1.0


def _part_max_coord_mm(part: GpuBvhPart) -> float:
    """Exact max absolute vertex coordinate of `part` in O(1) from its FP64 AABB."""
    return max(
        float(np.max(np.abs(part.aabb_min_mm))),
        float(np.max(np.abs(part.aabb_max_mm))),
    )


def _as_rigid_transforms_batch(
    transforms: np.ndarray | Sequence[np.ndarray | Sequence[Sequence[float]]],
    *,
    expected_n: int | None = None,
    max_coord_mm: float | None = None,
    copy: bool = True,
) -> np.ndarray:
    """Validate a batch of proper rigid (N, 4, 4) transforms (also broadcasts single (4, 4) if expected_n given)."""
    arr = np.asarray(transforms, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (4, 4) and expected_n is not None:
        single = _as_rigid_transform_4x4(arr, max_coord_mm=max_coord_mm)
        return np.broadcast_to(single[None, :, :], (int(expected_n), 4, 4)).copy()
    if arr.ndim == 1 and arr.size == 0:
        return np.zeros((0, 4, 4), dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"transforms must have shape (N, 4, 4), got {arr.shape}")
    if expected_n is not None and arr.shape[0] != expected_n:
        raise ValueError(f"Expected {expected_n} transforms, got {arr.shape[0]}")
    if arr.shape[0] == 0:
        return np.zeros((0, 4, 4), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("transforms contain non-finite values")
    if (
        float(np.max(np.abs(arr[:, 3, :3]))) > _PROJ_ROW_ATOL
        or float(np.max(np.abs(arr[:, 3, 3] - 1.0))) > _PROJ_ROW_ATOL
    ):
        raise ValueError("Rigid transform bottom row must be [0, 0, 0, 1]")
    if max_coord_mm is not None and math.isfinite(max_coord_mm) and max_coord_mm > 0.0:
        proj_scale = float(np.max(np.sum(np.abs(arr[:, 3, :3]), axis=1))) * float(max_coord_mm)
        if proj_scale > _PROJ_ROW_ATOL:
            raise ValueError(
                f"Rigid transforms have non-negligible projective row at coordinate scale {max_coord_mm:.3e} mm"
            )
    rots = arr[:, :3, :3]
    gram = np.matmul(rots.transpose(0, 2, 1), rots)
    per_err = np.max(np.abs(gram - _EYE3_F64), axis=(1, 2))
    ortho_err = float(np.max(per_err))
    if ortho_err > _RIGID_ORTHO_RTOL:
        raise ValueError(f"Rigid transforms must be orthonormal (max |R^T R - I|={ortho_err:.3e})")
    dets = (
        rots[:, 0, 0] * (rots[:, 1, 1] * rots[:, 2, 2] - rots[:, 1, 2] * rots[:, 2, 1])
        - rots[:, 0, 1] * (rots[:, 1, 0] * rots[:, 2, 2] - rots[:, 1, 2] * rots[:, 2, 0])
        + rots[:, 0, 2] * (rots[:, 1, 0] * rots[:, 2, 1] - rots[:, 1, 1] * rots[:, 2, 0])
    )
    if np.any(dets <= 0.0):
        raise ValueError(f"Rigid transforms must be proper (det(R) > 0), min det={float(np.min(dets)):.6g}")
    out = np.array(arr, dtype=np.float64, copy=True, order="C") if (copy or not arr.flags.c_contiguous) else arr
    out[:, 3, :] = _ROW3_F64
    proj_tol = (
        1.0e-11 / max(1.0, float(max_coord_mm))
        if (max_coord_mm is not None and math.isfinite(max_coord_mm) and max_coord_mm > 0.0)
        else 0.0
    )
    need_proj = np.flatnonzero(per_err > proj_tol)
    if need_proj.size > 0:
        err_sub = per_err[need_proj]
        fast_m = err_sub < 1.0e-6
        if np.any(fast_m):
            fi = need_proj[fast_m]
            rf = out[fi, :3, :3]
            out[fi, :3, :3] = 0.5 * np.matmul(rf, 3.0 * _EYE3_F64 - gram[fi])
        if not np.all(fast_m):
            si = need_proj[~fast_m]
            u, _, vt = np.linalg.svd(out[si, :3, :3])
            r_proj = np.matmul(u, vt)
            neg_det = np.linalg.det(r_proj) < 0.0
            if np.any(neg_det):
                u[neg_det, :, 2] = -u[neg_det, :, 2]
                r_proj = np.matmul(u, vt)
            out[si, :3, :3] = r_proj
    return out


def _relative_rigid_rt(
    transform_a: np.ndarray | Sequence[Sequence[float]] | None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None,
    offset_a: np.ndarray,
    *,
    max_coord_a_mm: float | None = None,
    max_coord_b_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R_ab, t_ab)` mapping `part_a` points into `part_b`'s stored local frame."""
    Ta = _as_rigid_transform_4x4(transform_a, max_coord_mm=max_coord_a_mm)
    Tb = _as_rigid_transform_4x4(transform_b, max_coord_mm=max_coord_b_mm)
    Ra = Ta[:3, :3]
    ta = Ta[:3, 3] + offset_a
    Rb = Tb[:3, :3]
    tb = Tb[:3, 3]
    if transform_b is None:
        return np.ascontiguousarray(Ra, dtype=np.float64), np.ascontiguousarray(ta, dtype=np.float64)
    RbT = Rb.T
    if np.array_equal(Ra, Rb):
        R_ab = _EYE3_F64.copy()
    else:
        R_ab = np.ascontiguousarray(RbT @ Ra, dtype=np.float64)
        rel_scale_candidates = [
            float(c) for c in (max_coord_a_mm, max_coord_b_mm) if c is not None and math.isfinite(c) and c > 0.0
        ]
        rel_proj_tol = (1.0e-11 / max(1.0, max(rel_scale_candidates))) if rel_scale_candidates else 0.0
        if float(np.max(np.abs(R_ab.T @ R_ab - _EYE3_F64))) > rel_proj_tol:
            R_ab = _project_so3_fp64(R_ab)
    t_ab = np.ascontiguousarray(RbT @ (ta - tb), dtype=np.float64)
    return R_ab, t_ab


def _get_part_surf_extrema_mm(part: GpuBvhPart) -> np.ndarray:
    """Return up to 6 actual vertices on `∂part` achieving min/max x, y, z (cached)."""
    cached = getattr(part, "_surf_extrema_mm_cache", None)
    if cached is not None:
        return cached
    v = part.verts_mm
    if v.shape[0] == 0 or part.tris.shape[0] == 0:
        ext = np.zeros((0, 3), dtype=np.float64)
    else:
        # Every vertex in a GpuBvhPart is referenced on ∂part (unreferenced vertices are
        # compacted away on construction), so argmin/argmax directly on verts_mm avoids
        # allocating a (T, 3) fancy-indexed gather array and covers all 3 triangle corners.
        lo_i = np.argmin(v, axis=0)
        hi_i = np.argmax(v, axis=0)
        picks = sorted(
            {int(lo_i[0]), int(lo_i[1]), int(lo_i[2]), int(hi_i[0]), int(hi_i[1]), int(hi_i[2])}
        )
        ext = np.ascontiguousarray(v[picks], dtype=np.float64)
    part._surf_extrema_mm_cache = ext
    return ext


def _wave_b_can_contain_dir_rigid(
    src: GpuBvhPart,
    dst: GpuBvhPart,
    wave_b_arr: np.ndarray,
    R_arr: np.ndarray,
    t_arr: np.ndarray,
) -> list[int]:
    """Exact Jordan-Brouwer filter for Wave-B (`dist(∂src,∂dst)>1e-4`, both watertight).

    Returns the subset of poses in `wave_b_arr` where `src` can possibly have a connected
    component strictly inside `dst`. Guarantees zero false negatives.
    """
    if wave_b_arr.size == 0:
        return []
    dst_lo = dst.aabb_min_mm + 1.0e-7
    dst_hi = dst.aabb_max_mm - 1.0e-7
    if np.any(dst_lo >= dst_hi):
        return []
    n_comp_s = int(src.n_components)
    n_comp_d = int(dst.n_components)
    if n_comp_s == 1:
        # Volume monotonicity holds whenever both closed solids are single-component positive volumes
        if (
            n_comp_d == 1
            and src.signed_volume_mm3 > 0.0
            and dst.signed_volume_mm3 > 0.0
            and src.signed_volume_mm3 > dst.signed_volume_mm3 * (1.0 + 1.0e-6)
        ):
            return []
        # Rotation-invariant span bound: a single component strictly inside dst's AABB cannot exceed dst's diagonal
        if float(np.max(src.aabb_max_mm - src.aabb_min_mm)) > float(dst.diag_mm) + 1.0e-6:
            return []
        ext = _get_part_surf_extrema_mm(src)
        if ext.shape[0] == 0:
            return []
        R_sub = R_arr[wave_b_arr]
        t_sub = t_arr[wave_b_arr]
        # (nb, 3, k) = R_sub @ ext.T + t_sub[:, :, None] (avoids np.einsum parse overhead)
        pts = np.matmul(R_sub, ext.T) + t_sub[:, :, None]
        ok = np.all((pts > dst_lo[None, :, None]) & (pts < dst_hi[None, :, None]), axis=(1, 2))
        if not np.any(ok):
            return []
        return wave_b_arr[ok].tolist()
    rep = src._rep_verts_mm
    if rep.shape[0] == 0:
        return []
    R_sub = R_arr[wave_b_arr]
    t_sub = t_arr[wave_b_arr]
    pts = np.matmul(R_sub, rep.T) + t_sub[:, :, None]
    any_in = np.any(np.all((pts > dst_lo[None, :, None]) & (pts < dst_hi[None, :, None]), axis=1), axis=1)
    if not np.any(any_in):
        return []
    return wave_b_arr[any_in].tolist()


def _wave_b_can_contain_dir_trans(
    src: GpuBvhPart,
    dst: GpuBvhPart,
    delta: np.ndarray,
) -> bool:
    """Exact Jordan-Brouwer filter for pure-translation Wave-B (`dist(∂src,∂dst)>1e-4`)."""
    dst_lo = dst.aabb_min_mm + 1.0e-7
    dst_hi = dst.aabb_max_mm - 1.0e-7
    if np.any(dst_lo >= dst_hi):
        return False
    n_comp_s = int(src.n_components)
    n_comp_d = int(dst.n_components)
    if n_comp_s == 1:
        if (
            n_comp_d == 1
            and src.signed_volume_mm3 > 0.0
            and dst.signed_volume_mm3 > 0.0
            and src.signed_volume_mm3 > dst.signed_volume_mm3 * (1.0 + 1.0e-6)
        ):
            return False
        # Every vertex of a GpuBvhPart is referenced on ∂src, so for pure translation
        # ∂src + delta ⊂ (dst_lo, dst_hi) ⟺ [aabb_min + delta, aabb_max + delta] ⊂ (dst_lo, dst_hi).
        return bool(
            np.all((src.aabb_min_mm + delta > dst_lo) & (src.aabb_max_mm + delta < dst_hi))
        )
    rep = src._rep_verts_mm
    if rep.shape[0] == 0:
        return False
    pts = rep + delta[None, :]
    return bool(np.any(np.all((pts > dst_lo[None, :]) & (pts < dst_hi[None, :]), axis=1)))


def _transformed_aabb_rt(
    lo: np.ndarray, hi: np.ndarray, R: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(1) Arvo AABB of rigid-transformed box `[lo, hi]`."""
    c = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    c_new = R @ c + t
    h_new = np.abs(R) @ h
    return c_new - h_new, c_new + h_new


def _skewed_shortest_axis_ray_f32(part: GpuBvhPart) -> Any:
    """Return unit `wp.vec3f` skewed along `part`'s shortest AABB axis for minimal ray traversal."""
    ext = part.aabb_max_mm - part.aabb_min_mm
    axis = int(np.argmin(ext))
    # Irrational components avoid axis-aligned / 45-deg plane grazing while minimizing slab travel
    a, b, c = 0.97864193, 0.11318034, 0.17182818
    n = math.sqrt(a * a + b * b + c * c)
    a, b, c = a / n, b / n, c / n
    if axis == 0:
        return wp.vec3f(wp.float32(a), wp.float32(b), wp.float32(c))
    if axis == 1:
        return wp.vec3f(wp.float32(c), wp.float32(a), wp.float32(b))
    return wp.vec3f(wp.float32(b), wp.float32(c), wp.float32(a))



def _skewed_secondary_ray_f32(part: GpuBvhPart) -> Any:
    """Return an independent opposite-sign skewed unit `wp.vec3f` to reject Ray-1 grazing/edge hits."""
    ext = part.aabb_max_mm - part.aabb_min_mm
    axis = int(np.argmin(ext))
    a, b, c = -0.70824829, -0.41318034, 0.57182818
    n = math.sqrt(a * a + b * b + c * c)
    a, b, c = a / n, b / n, c / n
    if axis == 0:
        return wp.vec3f(wp.float32(a), wp.float32(b), wp.float32(c))
    if axis == 1:
        return wp.vec3f(wp.float32(c), wp.float32(a), wp.float32(b))
    return wp.vec3f(wp.float32(b), wp.float32(c), wp.float32(a))


_SKEWED_TRIADS_F32: tuple[tuple[Any, Any, Any], ...] | None = None


def _skewed_orthonormal_triad_f32(part: GpuBvhPart) -> tuple[Any, Any, Any]:
    """Return an irrational skewed orthonormal triad `(d1, d2, d3)` with `d1` along shortest AABB axis."""
    global _SKEWED_TRIADS_F32
    if _SKEWED_TRIADS_F32 is None:
        triads: list[tuple[Any, Any, Any]] = []
        base1 = np.array([0.97864193, 0.11318034, 0.17182818], dtype=np.float64)
        base2 = np.array([-0.41318034, 0.70824829, -0.57182818], dtype=np.float64)
        for ax in (0, 1, 2):
            if ax == 1:
                raw1, raw2 = base1[[2, 0, 1]], base2[[2, 0, 1]]
            elif ax == 2:
                raw1, raw2 = base1[[1, 2, 0]], base2[[1, 2, 0]]
            else:
                raw1, raw2 = base1, base2
            d1 = raw1 / float(np.linalg.norm(raw1))
            d2 = raw2 - float(np.dot(raw2, d1)) * d1
            d2 = d2 / float(np.linalg.norm(d2))
            d3 = np.cross(d1, d2)
            d3 = d3 / float(np.linalg.norm(d3))
            triads.append((
                wp.vec3f(wp.float32(d1[0]), wp.float32(d1[1]), wp.float32(d1[2])),
                wp.vec3f(wp.float32(d2[0]), wp.float32(d2[1]), wp.float32(d2[2])),
                wp.vec3f(wp.float32(d3[0]), wp.float32(d3[1]), wp.float32(d3[2])),
            ))
        _SKEWED_TRIADS_F32 = tuple(triads)
    ext = part.aabb_max_mm - part.aabb_min_mm
    axis = 0 if (ext[0] <= ext[1] and ext[0] <= ext[2]) else (1 if ext[1] <= ext[2] else 2)
    return _SKEWED_TRIADS_F32[axis]

def _build_oriented_manifold_for_boolean(
    m3d: Any,
    verts_centered_f64: np.ndarray,
    part: GpuBvhPart,
) -> Any:
    tris = part.tris
    if part.watertight and float(part.signed_volume_mm3) < 0.0:
        tris = tris[:, [0, 2, 1]]
    if hasattr(m3d, "Mesh64"):
        mesh = m3d.Mesh64(
            vert_properties=np.ascontiguousarray(verts_centered_f64, dtype=np.float64),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint64),
        )
    else:
        mesh = m3d.Mesh(
            vert_properties=np.ascontiguousarray(verts_centered_f64, dtype=np.float32),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
        )
    mf = m3d.Manifold(mesh)
    if mf.status() != m3d.Error.NoError:
        mesh.merge()
        mf = m3d.Manifold(mesh)
    return mf


def _build_boolean_manifold_pair(
    m3d: Any,
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    R_ab: np.ndarray,
    t_ab: np.ndarray,
    is_pure_trans: bool,
    common: np.ndarray,
    orig_a_in_b: np.ndarray,
) -> tuple[Any, Any]:
    """Build or reuse centered manifold operands: zero .translate() copy on 1st use, 4x cached reuse on 2nd+."""
    def _get_cached_if_reused(p: GpuBvhPart) -> Any:
        mf_c = p._manifold_centered
        if mf_c is not None:
            return mf_c
        if not (p.watertight and float(p.signed_volume_mm3) >= 0.0):
            return None
        with p._cache_lock:
            mf_c = p._manifold_centered
            if mf_c is not None:
                return mf_c
            uses = int(getattr(p, "_manifold_use_count", 0))
            if uses == 0:
                p._manifold_use_count = 1
                return None
            mf_tmp = _build_oriented_manifold_for_boolean(m3d, p.verts_mm - p.origin_mm, p)
            if mf_tmp.status() == m3d.Error.NoError:
                p._manifold_centered = mf_tmp
                return mf_tmp
            return None

    ma = _get_cached_if_reused(part_a)
    mb = _get_cached_if_reused(part_b)

    if ma is not None and (is_pure_trans or hasattr(ma, "transform")) and ma.status() == m3d.Error.NoError:
        shift_a = orig_a_in_b - common
        if is_pure_trans:
            ma_w = ma.translate([float(shift_a[0]), float(shift_a[1]), float(shift_a[2])])
        else:
            mat34 = np.empty((3, 4), dtype=np.float64)
            mat34[:, :3] = R_ab
            mat34[:, 3] = shift_a
            ma_w = ma.transform(mat34)
    else:
        va_64 = (part_a.verts_mm + t_ab) if is_pure_trans else (part_a.verts_mm @ R_ab.T + t_ab[None, :])
        ma_w = _build_oriented_manifold_for_boolean(m3d, va_64 - common, part_a)

    if mb is not None and mb.status() == m3d.Error.NoError:
        shift_b = part_b.origin_mm - common
        mb_w = mb.translate([float(shift_b[0]), float(shift_b[1]), float(shift_b[2])])
    else:
        mb_w = _build_oriented_manifold_for_boolean(m3d, part_b.verts_mm - common, part_b)

    return ma_w, mb_w


def overlap_volume_mm3(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    transform_a: np.ndarray | Sequence[Sequence[float]] | None = None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> float:
    """Compute exact FP64 boolean intersection volume (mm^3) between transformed `part_a` and `part_b`.

    Returns `math.nan` if either operand fails manifold construction or the boolean kernel reports an error.
    """
    off = _as_offset3_f64(offset_a_mm, name="offset_a_mm")
    R_ab, t_ab = _relative_rigid_rt(
        transform_a,
        transform_b,
        off,
        max_coord_a_mm=_part_max_coord_mm(part_a),
        max_coord_b_mm=_part_max_coord_mm(part_b),
    )
    if part_a.n_tris == 0 or part_b.n_tris == 0:
        return 0.0
    is_pure_trans = np.array_equal(R_ab, _EYE3_F64)
    if is_pure_trans:
        lo_a = part_a.aabb_min_mm + t_ab
        hi_a = part_a.aabb_max_mm + t_ab
    else:
        lo_a, hi_a = _transformed_aabb_rt(part_a.aabb_min_mm, part_a.aabb_max_mm, R_ab, t_ab)
    if _aabb_gap_f64(lo_a, hi_a, part_b.aabb_min_mm, part_b.aabb_max_mm) > 1.0e-7:
        return 0.0

    m3d = _lazy_manifold3d()
    orig_a_in_b = (part_a.origin_mm + t_ab) if is_pure_trans else (R_ab @ part_a.origin_mm + t_ab)
    common = 0.5 * (orig_a_in_b + part_b.origin_mm)
    ma_w, mb_w = _build_boolean_manifold_pair(
        m3d, part_a, part_b, R_ab, t_ab, is_pure_trans, common, orig_a_in_b
    )

    if (
        ma_w.status() != m3d.Error.NoError
        or mb_w.status() != m3d.Error.NoError
        or ma_w.is_empty()
        or mb_w.is_empty()
    ):
        return float("nan")
    inter = ma_w ^ mb_w
    if inter.status() != m3d.Error.NoError:
        return float("nan")
    inter_empty = bool(inter.is_empty())
    vol = 0.0 if inter_empty else float(inter.volume())
    if not math.isfinite(vol):
        return float("nan")

    ov_ext = np.minimum(hi_a, part_b.aabb_max_mm) - np.maximum(lo_a, part_b.aabb_min_mm)
    min_ov_ext = float(np.min(ov_ext))
    if min_ov_ext <= 0.0:
        if vol > 0.0:
            return vol
        return float("nan") if vol < -1.0e-9 else 0.0

    tol_w = max(
        float(ma_w.get_tolerance()) if hasattr(ma_w, "get_tolerance") else 0.0,
        float(mb_w.get_tolerance()) if hasattr(mb_w, "get_tolerance") else 0.0,
    )
    sorted_ov = np.sort(ov_ext)
    cross_area_est = float(sorted_ov[1] * sorted_ov[2])
    tol_vol_w = tol_w * cross_area_est
    if vol > 0.0 and vol > 16.0 * tol_vol_w:
        return vol

    if (not inter_empty) or (vol < -1.0e-12) or (tol_vol_w >= 1.0e-9):
        # Anisotropic principal-axis normalization into [-0.5, 0.5]^3 restores full FP64
        # conditioning for thin overlaps on large-extent / high-aspect-ratio solids.
        va_64 = (part_a.verts_mm + t_ab) if is_pure_trans else (part_a.verts_mm @ R_ab.T + t_ab[None, :])
        vb_64 = part_b.verts_mm
        c_pair = 0.5 * (
            np.minimum(lo_a, part_b.aabb_min_mm) + np.maximum(hi_a, part_b.aabb_max_mm)
        )
        va_c = va_64 - c_pair[None, :]
        vb_c = vb_64 - c_pair[None, :]
        n_tot = max(int(va_c.shape[0] + vb_c.shape[0]), 1)
        cov = (va_c.T @ va_c + vb_c.T @ vb_c) / float(n_tot)
        _, q_mat = np.linalg.eigh(cov)
        if float(np.linalg.det(q_mat)) < 0.0:
            q_mat[:, 0] = -q_mat[:, 0]
        va_q = va_c @ q_mat
        vb_q = vb_c @ q_mat
        lo_q = np.minimum(va_q.min(axis=0), vb_q.min(axis=0))
        hi_q = np.maximum(va_q.max(axis=0), vb_q.max(axis=0))
        span_q = np.maximum(hi_q - lo_q, 1.0e-12)
        mid_q = 0.5 * (lo_q + hi_q)
        va_n = np.ascontiguousarray((va_q - mid_q[None, :]) / span_q[None, :], dtype=np.float64)
        vb_n = np.ascontiguousarray((vb_q - mid_q[None, :]) / span_q[None, :], dtype=np.float64)
        ma_n = _build_oriented_manifold_for_boolean(m3d, va_n, part_a)
        mb_n = _build_oriented_manifold_for_boolean(m3d, vb_n, part_b)
        if (
            ma_n.status() != m3d.Error.NoError
            or mb_n.status() != m3d.Error.NoError
            or ma_n.is_empty()
            or mb_n.is_empty()
        ):
            return float("nan")
        inter_n = ma_n ^ mb_n
        if inter_n.status() != m3d.Error.NoError:
            return float("nan")
        vol_scale = float(span_q[0] * span_q[1] * span_q[2])
        inter_n_empty = bool(inter_n.is_empty())
        tol_n = max(
            float(ma_n.get_tolerance()) if hasattr(ma_n, "get_tolerance") else 0.0,
            float(mb_n.get_tolerance()) if hasattr(mb_n, "get_tolerance") else 0.0,
        )
        ov_n = np.minimum(va_n.max(axis=0), vb_n.max(axis=0)) - np.maximum(
            va_n.min(axis=0), vb_n.min(axis=0)
        )
        min_ax_n = int(np.argmin(ov_n))
        min_ov_n = float(ov_n[min_ax_n])
        min_ov_phys = min_ov_n * float(span_q[min_ax_n])
        coord_noise_floor = 32.0 * 2.220446049250313e-16 * max(float(np.max(span_q)), 1.0)
        sorted_ov_n = np.sort(np.maximum(ov_n, 0.0))
        hidden_vol = tol_n * float(sorted_ov_n[1] * sorted_ov_n[2]) * vol_scale
        if not inter_n_empty:
            vol_n = float(inter_n.volume()) * vol_scale
            if not math.isfinite(vol_n) or vol_n < -1.0e-9:
                return float("nan")
            if vol_n > 0.0:
                if vol > 0.0 and hidden_vol >= tol_vol_w:
                    return vol
                return vol_n
        if min_ov_phys > coord_noise_floor and hidden_vol >= 1.0e-6:
            if (not inter_n_empty) or (min_ov_n <= 4.0 * tol_n):
                return float("nan")
        if vol > 0.0 and (hidden_vol >= tol_vol_w or vol > tol_vol_w):
            return vol
    return vol if vol > 0.0 else 0.0

# ---------------------------------------------------------------------------
# Exact FP64 Pairwise & Multi-Pose GPU BVH Distance & Penetration Queries
# ---------------------------------------------------------------------------


class _PoseBatchGpuState:
    """Per-device persistent GPU buffers for zero-refit single-pose and batched multi-pose queries."""

    def __init__(self, device: str) -> None:
        self.device: str = device
        self.lock: threading.RLock = threading.RLock()
        self.cap: int = 0
        self.pose_xform_f64: Any = None
        self.pose_xform_f32: Any = None
        self.pose_meta_f32: Any = None
        self.h_xform_f64: Any = None
        self.h_xform_f32: Any = None
        self.h_meta_f32: Any = None
        self.h_pose_ids: Any = None
        self.h_bounds_f64: Any = None
        self.h_active_i32: Any = None
        self.h_max_pen_f64: Any = None
        self.h_scalar_i32: Any = None
        self.h_xform_f64_np: Any = None
        self.h_xform_f32_np: Any = None
        self.h_meta_f32_np: Any = None
        self.h_pose_ids_np: Any = None
        self.h_bounds_f64_np: Any = None
        self.h_active_i32_np: Any = None
        self.h_max_pen_f64_np: Any = None
        self.h_scalar_i32_np: Any = None
        self.is_cuda: bool = device.startswith("cuda")
        self.bounds_flat: Any = None
        self.active_cnt: Any = None
        self.max_pen: Any = None
        self.has_cross: Any = None
        self.pose_ids: Any = None
        self.tri_lb: Any = None
        self.tri_lb_cap: int = 0
        self.dummy_tri_lb: Any = None
        self.pair_cnt: Any = None
        self.pair_queue: Any = None
        self.cand_t_ub: Any = None
        self.pair_cap: int = 0
        self.fb_cnt: Any = None
        self.fb_queue: Any = None
        self.fb_dist: Any = None
        self.fb_rad: Any = None
        self.fb_cap: int = 0
        self.cluster_cnt: Any = None
        self.cluster_queue: Any = None
        self.cluster_cap: int = 0
        self.cand_fine_cnt: Any = None
        self.cand_fine_queue: Any = None
        self.cand_fine_cap: int = 0
        self.raw_pair_cnt: Any = None
        self.raw_pair_queue: Any = None
        self.raw_pair_cap: int = 0
        self.cluster_sort_keys: Any = None
        self.cluster_sort_vals: Any = None
        self.cluster_sort_cap: int = 0

    def ensure_capacity(self, n_poses: int) -> None:
        if n_poses > self.cap:
            cap = max(16, 1 << (max(1, n_poses) - 1).bit_length())
            is_cuda = self.device.startswith("cuda")
            self.pose_xform_f64 = wp.empty(8 * cap, dtype=wp.vec3d, device=self.device)
            self.pose_xform_f32 = wp.empty(8 * cap, dtype=wp.vec3f, device=self.device)
            self.pose_meta_f32 = wp.empty(4 * cap, dtype=wp.float32, device=self.device)
            self.h_xform_f64 = wp.empty(8 * cap, dtype=wp.vec3d, device="cpu", pinned=is_cuda)
            self.h_xform_f32 = wp.empty(8 * cap, dtype=wp.vec3f, device="cpu", pinned=is_cuda)
            self.h_meta_f32 = wp.empty(4 * cap, dtype=wp.float32, device="cpu", pinned=is_cuda)
            self.h_pose_ids = wp.empty(2 * cap, dtype=wp.int32, device="cpu", pinned=is_cuda)
            self.h_bounds_f64 = wp.empty(3 * cap, dtype=wp.float64, device="cpu", pinned=is_cuda)
            self.h_active_i32 = wp.empty(cap, dtype=wp.int32, device="cpu", pinned=is_cuda)
            self.h_max_pen_f64 = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=is_cuda)
            if self.h_scalar_i32 is None:
                self.h_scalar_i32 = wp.empty(1, dtype=wp.int32, device="cpu", pinned=is_cuda)
                self.h_scalar_i32_np = self.h_scalar_i32.numpy()
            self.h_xform_f64_np = self.h_xform_f64.numpy().reshape(cap, 8, 3)
            self.h_xform_f32_np = self.h_xform_f32.numpy().reshape(cap, 8, 3)
            self.h_meta_f32_np = self.h_meta_f32.numpy().reshape(cap, 4)
            self.h_pose_ids_np = self.h_pose_ids.numpy()
            self.h_bounds_f64_np = self.h_bounds_f64.numpy().reshape(cap, 3)
            self.h_active_i32_np = self.h_active_i32.numpy()
            self.h_max_pen_f64_np = self.h_max_pen_f64.numpy()
            self.bounds_flat = wp.empty(3 * cap, dtype=wp.float64, device=self.device)
            self.active_cnt = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.max_pen = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.has_cross = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.pose_ids = wp.empty(2 * cap, dtype=wp.int32, device=self.device)
            if self.dummy_tri_lb is None:
                self.dummy_tri_lb = wp.zeros(1, dtype=wp.float64, device=self.device)
            if self.pair_cnt is None:
                self.pair_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            if self.fb_cnt is None:
                self.fb_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            if self.cluster_cnt is None:
                self.cluster_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            if self.cand_fine_cnt is None:
                self.cand_fine_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            if self.raw_pair_cnt is None:
                self.raw_pair_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.cap = cap

    def read_i32(self, dev_arr: Any) -> int:
        if self.is_cuda:
            wp.copy(self.h_scalar_i32, dev_arr, count=1)
            wp.synchronize_device(self.device)
            return int(self.h_scalar_i32_np[0])
        return int(dev_arr.numpy()[0])

    def ensure_tri_lb(self, total_tris: int) -> Any:
        if self.tri_lb is None or total_tris > self.tri_lb_cap:
            cap = max(256, 1 << (max(1, total_tris) - 1).bit_length())
            self.tri_lb = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.tri_lb_cap = cap
        return self.tri_lb

    def ensure_pair_queue(self, min_cap: int = 524_288) -> Any:
        if self.pair_queue is None or min_cap > self.pair_cap:
            cap = max(65_536, 1 << (max(1, min_cap) - 1).bit_length())
            self.pair_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.cand_t_ub = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.pair_cap = cap
        return self.pair_queue

    def ensure_raw_pair_queue(self, min_cap: int = 1_048_576) -> Any:
        if self.raw_pair_queue is None or min_cap > self.raw_pair_cap:
            cap = max(65_536, 1 << (max(1, min_cap) - 1).bit_length())
            self.raw_pair_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.raw_pair_cap = cap
        return self.raw_pair_queue

    def ensure_fb_queue(self, min_cap: int = 4096) -> None:
        if self.fb_queue is None or min_cap > self.fb_cap:
            cap = max(4096, 1 << (max(1, min_cap) - 1).bit_length())
            self.fb_queue = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.fb_dist = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.fb_rad = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.fb_cap = cap

    def ensure_cluster_queue(self, min_cap: int = 65_536) -> Any:
        if self.cluster_queue is None or min_cap > self.cluster_cap:
            cap = max(65_536, 1 << (max(1, min_cap) - 1).bit_length())
            self.cluster_queue = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.cluster_cap = cap
        return self.cluster_queue

    def ensure_cand_fine_queue(self, min_cap: int = 262_144) -> Any:
        if self.cand_fine_queue is None or min_cap > self.cand_fine_cap:
            cap = max(65_536, 1 << (max(1, min_cap) - 1).bit_length())
            self.cand_fine_queue = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.cand_fine_cap = cap
        return self.cand_fine_queue

    def ensure_cluster_sort_scratch(self, n_items: int) -> tuple[Any, Any]:
        need = max(256, 2 * int(n_items))
        if self.cluster_sort_keys is None or need > self.cluster_sort_cap:
            cap = 1 << (need - 1).bit_length()
            self.cluster_sort_keys = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.cluster_sort_vals = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.cluster_sort_cap = cap
        return self.cluster_sort_keys, self.cluster_sort_vals

    def get_arange_i32(self, n_items: int) -> Any:
        arr = getattr(self, "_arange_i32", None)
        if arr is None or int(arr.shape[0]) < n_items:
            cap = max(512, 1 << (max(1, n_items) - 1).bit_length())
            arr = wp.array(np.arange(cap, dtype=np.int32), dtype=wp.int32, device=self.device)
            self._arange_i32 = arr
        return arr


_POSE_BATCH_STATES: dict[str, _PoseBatchGpuState] = {}
_STATE_MAP_LOCK = threading.Lock()
_CPU_POSE_STATE_LOCAL = threading.local()
_CPU_UPGRADE_LOCK = threading.Lock()


def _get_pose_batch_state(device: str) -> _PoseBatchGpuState:
    if not str(device).startswith("cuda"):
        st = getattr(_CPU_POSE_STATE_LOCAL, "state", None)
        if st is None or st.device != device:
            st = _PoseBatchGpuState(device)
            _CPU_POSE_STATE_LOCAL.state = st
        return st
    with _STATE_MAP_LOCK:
        st = _POSE_BATCH_STATES.get(device)
        if st is None:
            st = _PoseBatchGpuState(device)
            _POSE_BATCH_STATES[device] = st
        return st


def _k4_tri_cache_key(part: GpuBvhPart) -> tuple[Any, ...]:
    return (
        int(getattr(part, "_geom_version", 0)),
        float(part.origin_mm[0]),
        float(part.origin_mm[1]),
        float(part.origin_mm[2]),
        int(part.n_bvh_tris),
        str(part.device),
    )


def _k4_pen_cache_key(part: GpuBvhPart, n_pts: int) -> tuple[Any, ...]:
    return (
        int(getattr(part, "_geom_version", 0)),
        float(part.origin_mm[0]),
        float(part.origin_mm[1]),
        float(part.origin_mm[2]),
        int(n_pts),
        str(part.device),
    )


def _has_warm_tri_clusters(part: GpuBvhPart) -> bool:
    cached = getattr(part, "_k4_tri_clusters_cache", None)
    return cached is not None and cached.get("key") == _k4_tri_cache_key(part)


def _has_warm_pen_clusters(part: GpuBvhPart, n_pts: int) -> bool:
    cached = getattr(part, "_k4_pen_clusters_cache", None)
    return cached is not None and cached.get("key") == _k4_pen_cache_key(part, n_pts)


def _get_part_tri_frames_f32(part: GpuBvhPart) -> tuple[Any, Any, Any]:
    """Lazily compute & cache FP64-derived unit normals, edge normals, & centered plane vec4f in FP32."""
    key = _k4_tri_cache_key(part)
    cached = getattr(part, "_k4_tri_frames_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2], cached[3]
    with part._cache_lock:
        cached = getattr(part, "_k4_tri_frames_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        n_t = int(part.n_bvh_tris)
        dev = part.device
        tri_n = wp.empty(n_t, dtype=wp.vec3f, device=dev)
        tri_m = wp.empty(3 * n_t, dtype=wp.vec3f, device=dev)
        tri_pl = wp.empty(n_t, dtype=wp.vec4f, device=dev)
        orig_wp = wp.vec3d(float(part.origin_mm[0]), float(part.origin_mm[1]), float(part.origin_mm[2]))
        k = _get_warp_kernels()
        _ensure_warp_module_loaded(k["build_tri_frames_f32"], dev)
        wp.launch(
            k["build_tri_frames_f32"],
            dim=n_t,
            inputs=[part._wp_verts_f64, part._wp_tris_i32, orig_wp, tri_n, tri_m, tri_pl],
            device=dev,
        )
        setattr(part, "_k4_tri_frames_cache", (key, tri_n, tri_m, tri_pl))
        return tri_n, tri_m, tri_pl


def _get_part_pen_pts_f32(part: GpuBvhPart) -> Any:
    """Lazily center `part._wp_pen_pts_f64` (verts + tri centroids) into FP32 on GPU for tight UB seeding."""
    wp_pen = part._wp_pen_pts_f64
    n_pts = int(wp_pen.shape[0]) if wp_pen is not None else int(part._pen_pts_mm.shape[0])
    key = _k4_pen_cache_key(part, n_pts)
    cached = getattr(part, "_k4_pen_pts_f32_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with part._cache_lock:
        cached = getattr(part, "_k4_pen_pts_f32_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        dev = part.device
        out_f32 = wp.empty(n_pts, dtype=wp.vec3f, device=dev)
        if n_pts > 0:
            orig_wp = wp.vec3d(float(part.origin_mm[0]), float(part.origin_mm[1]), float(part.origin_mm[2]))
            k = _get_warp_kernels()
            _ensure_warp_module_loaded(k["center_pts_f64_to_f32"], dev)
            wp.launch(
                k["center_pts_f64_to_f32"],
                dim=n_pts,
                inputs=[part._wp_pen_pts_f64, orig_wp, out_f32],
                device=dev,
            )
        setattr(part, "_k4_pen_pts_f32_cache", (key, out_f32))
        return out_f32


def _morton3d_u32(pts: np.ndarray) -> np.ndarray:
    """Compute 30-bit 3D Morton (Z-order) codes for `(N, 3)` points."""
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1.0e-12)
    q = np.clip(((pts - lo[None, :]) / span[None, :]) * 1023.0, 0.0, 1023.0).astype(np.uint32)

    def _split3(v: np.ndarray) -> np.ndarray:
        x = v & np.uint32(0x3FF)
        x = (x | (x << np.uint32(16))) & np.uint32(0x030000FF)
        x = (x | (x << np.uint32(8))) & np.uint32(0x0300F00F)
        x = (x | (x << np.uint32(4))) & np.uint32(0x030C30C3)
        x = (x | (x << np.uint32(2))) & np.uint32(0x09249249)
        return x

    return _split3(q[:, 0]) | (_split3(q[:, 1]) << np.uint32(1)) | (_split3(q[:, 2]) << np.uint32(2))


def _split_spatial_midpoint(cent_arr: np.ndarray, idx: np.ndarray, max_leaf: int) -> list[np.ndarray]:
    """Top-down longest-axis spatial-midpoint BVH partition down to leaves of size <= `max_leaf`."""
    leaves: list[np.ndarray] = []
    stack: list[np.ndarray] = [idx]
    while stack:
        cur = stack.pop()
        if cur.size <= max_leaf:
            leaves.append(cur)
            continue
        c_sub = cent_arr[cur]
        c_min = c_sub.min(axis=0)
        c_max = c_sub.max(axis=0)
        span = c_max - c_min
        axis = int(np.argmax(span))
        if span[axis] <= 1.0e-12:
            mid = cur.size // 2
            stack.append(cur[mid:])
            stack.append(cur[:mid])
        else:
            mid_val = 0.5 * (c_min[axis] + c_max[axis])
            left_m = c_sub[:, axis] <= mid_val
            if left_m.all() or (~left_m).all():
                med = cur.size // 2
                part = np.argpartition(c_sub[:, axis], med)
                stack.append(cur[part[med:]])
                stack.append(cur[part[:med]])
            else:
                stack.append(cur[~left_m])
                stack.append(cur[left_m])
    return leaves


def _hilbert3d_np_i32(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Vectorized NumPy 10-bit 3D Skilling Hilbert keys in [0, 2^30 - 1] (CPU fallback)."""
    span = np.maximum(hi - lo, 1.0e-12)
    q = np.clip(((pts - lo[None, :]) / span[None, :]) * 1023.0, 0.0, 1023.0).astype(np.int32)
    a = q[:, 0].copy()
    b = q[:, 1].copy()
    c = q[:, 2].copy()
    bit = 512
    while bit > 1:
        pm = bit - 1
        a ^= np.where((a & bit) != 0, pm, 0)
        mb = (b & bit) != 0
        tb = (a ^ b) & pm
        a = np.where(mb, a ^ pm, a ^ tb)
        b = np.where(mb, b, b ^ tb)
        mc = (c & bit) != 0
        tc = (a ^ c) & pm
        a = np.where(mc, a ^ pm, a ^ tc)
        c = np.where(mc, c, c ^ tc)
        bit >>= 1
    b ^= a
    c ^= b
    t2 = np.zeros_like(a)
    bit = 512
    while bit > 1:
        t2 ^= np.where((c & bit) != 0, bit - 1, 0)
        bit >>= 1
    a ^= t2
    b ^= t2
    c ^= t2

    def _sp3(v: np.ndarray) -> np.ndarray:
        x = v.astype(np.uint32) & np.uint32(0x3FF)
        x = (x | (x << np.uint32(16))) & np.uint32(0x030000FF)
        x = (x | (x << np.uint32(8))) & np.uint32(0x0300F00F)
        x = (x | (x << np.uint32(4))) & np.uint32(0x030C30C3)
        x = (x | (x << np.uint32(2))) & np.uint32(0x09249249)
        return x

    return ((_sp3(a) << np.uint32(2)) | (_sp3(b) << np.uint32(1)) | _sp3(c)).astype(np.int32)


def _get_part_tri_clusters_f32(part: GpuBvhPart) -> dict[str, Any]:
    """Lazily build & cache a 2-level (<=128 coarse -> <=4 fine) 3D Hilbert cluster hierarchy on GPU."""
    key = _k4_tri_cache_key(part)
    cached = getattr(part, "_k4_tri_clusters_cache", None)
    if cached is not None and cached["key"] == key:
        return cached
    dev = part.device
    if str(dev).startswith("cuda"):
        st = _get_pose_batch_state(dev)
        with st.lock, part._cache_lock:
            return _build_part_tri_clusters_f32_locked(part, key, st)
    with part._cache_lock:
        return _build_part_tri_clusters_f32_locked(part, key, None)


def _build_part_tri_clusters_f32_locked(
    part: GpuBvhPart, key: tuple[Any, ...], st: _PoseBatchGpuState | None
) -> dict[str, Any]:
    cached = getattr(part, "_k4_tri_clusters_cache", None)
    if cached is not None and cached["key"] == key:
        return cached

    n_t = int(part.n_bvh_tris)
    dev = part.device
    pad_half = float(1.0e-5 * max(1.0, float(part.diag_mm)))
    fine_leaf = int(_TRI_FINE_LEAF)
    coarse_group = 32  # 32 * 4 = 128 tris per coarse cluster
    n_fine = max(1, (n_t + fine_leaf - 1) // fine_leaf)
    n_coarse = max(1, (n_fine + coarse_group - 1) // coarse_group)

    lo_rel = part.aabb_min_mm - part.origin_mm
    hi_rel = part.aabb_max_mm - part.origin_mm
    span = np.maximum(hi_rel - lo_rel, 1.0e-12)
    inv_span = 1023.0 / span

    if str(dev).startswith("cuda") and n_t > 0:
        k = _get_warp_kernels()
        _ensure_warp_module_loaded(k["tri_hilbert_keys"], dev)
        assert st is not None
        if n_t <= 512:
            # <=4 coarse clusters: skip CUB radix sort overhead (~0.4 ms/part) on small hardware parts!
            vals = st.get_arange_i32(n_t)
        else:
            keys, vals = st.ensure_cluster_sort_scratch(n_t)
            lo_wp = wp.vec3f(float(lo_rel[0]), float(lo_rel[1]), float(lo_rel[2]))
            inv_wp = wp.vec3f(float(inv_span[0]), float(inv_span[1]), float(inv_span[2]))
            wp.launch(
                k["tri_hilbert_keys"],
                dim=n_t,
                inputs=[part._wp_points_f32, part._wp_tris_i32, lo_wp, inv_wp, keys, vals],
                device=dev,
            )
            wp.utils.radix_sort_pairs(keys, vals, n_t, begin_bit=0, end_bit=30)

        sorted_tris_wp = wp.empty(n_t, dtype=wp.vec3i, device=dev)
        sorted_tri_n_wp = wp.empty(n_t, dtype=wp.vec3f, device=dev)
        sorted_tri_m_wp = wp.empty(3 * n_t, dtype=wp.vec3f, device=dev)
        wp.launch(
            k["permute_tris_and_frames_f32"],
            dim=n_t,
            inputs=[
                part._wp_verts_f64,
                part._wp_tris_i32,
                vals,
                sorted_tris_wp,
                sorted_tri_n_wp,
                sorted_tri_m_wp,
            ],
            device=dev,
        )

        fine_center_wp = wp.empty(n_fine, dtype=wp.vec3f, device=dev)
        fine_half_wp = wp.empty(n_fine, dtype=wp.vec3f, device=dev)
        leaf_start_wp = wp.empty(n_fine, dtype=wp.int32, device=dev)
        leaf_count_wp = wp.empty(n_fine, dtype=wp.int32, device=dev)
        wp.launch(
            k["build_tri_fine_clusters"],
            dim=n_fine,
            inputs=[
                part._wp_points_f32,
                sorted_tris_wp,
                wp.int32(n_t),
                wp.int32(fine_leaf),
                wp.float32(pad_half),
                fine_center_wp,
                fine_half_wp,
                leaf_start_wp,
                leaf_count_wp,
            ],
            device=dev,
        )

        coarse_center_wp = wp.empty(n_coarse, dtype=wp.vec3f, device=dev)
        coarse_half_wp = wp.empty(n_coarse, dtype=wp.vec3f, device=dev)
        coarse_fstart_wp = wp.empty(n_coarse, dtype=wp.int32, device=dev)
        coarse_fcount_wp = wp.empty(n_coarse, dtype=wp.int32, device=dev)
        wp.launch(
            k["build_coarse_from_fine_clusters"],
            dim=n_coarse,
            inputs=[
                fine_center_wp,
                fine_half_wp,
                wp.int32(n_fine),
                wp.int32(coarse_group),
                wp.float32(pad_half),
                coarse_center_wp,
                coarse_half_wp,
                coarse_fstart_wp,
                coarse_fcount_wp,
            ],
            device=dev,
        )
        info = {
            "key": key,
            "sorted_tris": sorted_tris_wp,
            "sorted_tri_n": sorted_tri_n_wp,
            "sorted_tri_m": sorted_tri_m_wp,
            "coarse_center": coarse_center_wp,
            "coarse_half": coarse_half_wp,
            "coarse_fstart": coarse_fstart_wp,
            "coarse_fcount": coarse_fcount_wp,
            "n_coarse": n_coarse,
            "fine_center": fine_center_wp,
            "fine_half": fine_half_wp,
            "leaf_start": leaf_start_wp,
            "leaf_count": leaf_count_wp,
            "n_fine": n_fine,
        }
        setattr(part, "_k4_tri_clusters_cache", info)
        return info

    # Vectorized NumPy Hilbert fallback (non-CUDA Warp device)
    pts_f32 = np.asarray(part._wp_points_f32.numpy(), dtype=np.float32)
    tris_np = np.asarray(part._bvh_tris, dtype=np.int32)
    tri_pts = pts_f32[tris_np].astype(np.float64)
    tri_lo = tri_pts.min(axis=1)
    tri_hi = tri_pts.max(axis=1)
    tri_cent = 0.5 * (tri_lo + tri_hi)
    hkeys = _hilbert3d_np_i32(tri_cent, lo_rel, hi_rel)
    order = np.argsort(hkeys, kind="mergesort").astype(np.int32)

    s_lo = tri_lo[order]
    s_hi = tri_hi[order]

    leaf_start = np.arange(0, n_t, fine_leaf, dtype=np.int32)
    leaf_count = np.minimum(fine_leaf, n_t - leaf_start).astype(np.int32)
    fine_lo = np.minimum.reduceat(s_lo, leaf_start, axis=0)
    fine_hi = np.maximum.reduceat(s_hi, leaf_start, axis=0)
    n_fine = int(leaf_start.size)

    coarse_fstart = np.arange(0, n_fine, coarse_group, dtype=np.int32)
    coarse_fcount = np.minimum(coarse_group, n_fine - coarse_fstart).astype(np.int32)
    coarse_lo = np.minimum.reduceat(fine_lo, coarse_fstart, axis=0)
    coarse_hi = np.maximum.reduceat(fine_hi, coarse_fstart, axis=0)
    n_coarse = int(coarse_fstart.size)

    c_mid = 0.5 * (coarse_lo + coarse_hi)
    c_center_np = np.ascontiguousarray(c_mid, dtype=np.float32)
    c_half_np = np.ascontiguousarray(
        0.5 * (coarse_hi - coarse_lo) + np.abs(c_center_np.astype(np.float64) - c_mid) + pad_half,
        dtype=np.float32,
    )
    f_mid = 0.5 * (fine_lo + fine_hi)
    f_center_np = np.ascontiguousarray(f_mid, dtype=np.float32)
    f_half_np = np.ascontiguousarray(
        0.5 * (fine_hi - fine_lo) + np.abs(f_center_np.astype(np.float64) - f_mid) + pad_half,
        dtype=np.float32,
    )

    order_wp = wp.array(order, dtype=wp.int32, device=dev)
    sorted_tris_wp = wp.empty(n_t, dtype=wp.vec3i, device=dev)
    sorted_tri_n_wp = wp.empty(n_t, dtype=wp.vec3f, device=dev)
    sorted_tri_m_wp = wp.empty(3 * n_t, dtype=wp.vec3f, device=dev)
    k = _get_warp_kernels()
    _ensure_warp_module_loaded(k["permute_tris_and_frames_f32"], dev)
    wp.launch(
        k["permute_tris_and_frames_f32"],
        dim=n_t,
        inputs=[part._wp_verts_f64, part._wp_tris_i32, order_wp, sorted_tris_wp, sorted_tri_n_wp, sorted_tri_m_wp],
        device=dev,
    )
    info = {
        "key": key,
        "sorted_tris": sorted_tris_wp,
        "sorted_tri_n": sorted_tri_n_wp,
        "sorted_tri_m": sorted_tri_m_wp,
        "coarse_center": wp.array(c_center_np, dtype=wp.vec3f, device=dev),
        "coarse_half": wp.array(c_half_np, dtype=wp.vec3f, device=dev),
        "coarse_fstart": wp.array(coarse_fstart, dtype=wp.int32, device=dev),
        "coarse_fcount": wp.array(coarse_fcount, dtype=wp.int32, device=dev),
        "n_coarse": n_coarse,
        "fine_center": wp.array(f_center_np, dtype=wp.vec3f, device=dev),
        "fine_half": wp.array(f_half_np, dtype=wp.vec3f, device=dev),
        "leaf_start": wp.array(leaf_start, dtype=wp.int32, device=dev),
        "leaf_count": wp.array(leaf_count, dtype=wp.int32, device=dev),
        "n_fine": n_fine,
    }
    setattr(part, "_k4_tri_clusters_cache", info)
    return info


def _get_open_boundary_buckets_f32(part: GpuBvhPart) -> tuple[Any, Any, Any, int]:
    """Lazily compute & cache up to 16 tight spatial AABB buckets of algebraic boundary edges ∂S on GPU.

    Each bucket stores conservative FP32 bounds [lo_k, hi_k] (centered at part.origin_mm) and
    upper-bounded weighted boundary length L_k = sum_{e in B_k} |m_e| * ||e||, where m_e is the
    net signed multiplicity of each oriented mesh edge.  Used by the exact Biot-Savart harmonic
    winding-number variation bound |w(q) - w(c)| <= sum_k L_k * r / (4*pi * D_k * (D_k - r)).
    """
    dev = str(part.device)
    key = (int(getattr(part, "_geom_version", 0)), dev, int(part.n_tris))
    cached = getattr(part, "_open_bdry_buckets_cache", None)
    if cached is not None and cached["key"] == key:
        return cached["lo"], cached["hi"], cached["len"], int(cached["n"])

    with part._cache_lock:
        cached = getattr(part, "_open_bdry_buckets_cache", None)
        if cached is not None and cached["key"] == key:
            return cached["lo"], cached["hi"], cached["len"], int(cached["n"])

        tris = np.asarray(part.tris, dtype=np.int64)
        n_v = int(part.verts_mm.shape[0])
        if tris.size == 0 or n_v <= 0:
            dummy_v = wp.zeros(1, dtype=wp.vec3f, device=dev)
            dummy_f = wp.zeros(1, dtype=wp.float32, device=dev)
            part._open_bdry_buckets_cache = {"key": key, "lo": dummy_v, "hi": dummy_v, "len": dummy_f, "n": 0}
            return dummy_v, dummy_v, dummy_f, 0

        a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
        b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
        u = np.minimum(a, b)
        v = np.maximum(a, b)
        sgn = np.where(a < b, 1, -1).astype(np.int32)
        ekey = u * np.int64(n_v) + v
        order = np.argsort(ekey, kind="quicksort")
        ekey_s = ekey[order]
        starts = np.empty(1 + int(np.count_nonzero(ekey_s[1:] != ekey_s[:-1])), dtype=np.int64)
        starts[0] = 0
        if starts.size > 1:
            starts[1:] = np.flatnonzero(ekey_s[1:] != ekey_s[:-1]) + 1
        net_mult = np.add.reduceat(sgn[order], starts)
        nz = np.flatnonzero(net_mult != 0)

        if nz.size == 0:
            dummy_v = wp.zeros(1, dtype=wp.vec3f, device=dev)
            dummy_f = wp.zeros(1, dtype=wp.float32, device=dev)
            part._open_bdry_buckets_cache = {"key": key, "lo": dummy_v, "hi": dummy_v, "len": dummy_f, "n": 0}
            return dummy_v, dummy_v, dummy_f, 0

        first_idx = order[starts[nz]]
        u_b = u[first_idx]
        v_b = v[first_idx]
        mult_abs = np.abs(net_mult[nz]).astype(np.float64)

        pts_c = np.asarray(part.verts_mm, dtype=np.float64) - np.asarray(part.origin_mm, dtype=np.float64)[None, :]
        p0 = pts_c[u_b]
        p1 = pts_c[v_b]
        elen = np.linalg.norm(p1 - p0, axis=1) * mult_abs
        mids = 0.5 * (p0 + p1)

        # Depth-4 longest-axis median split -> up to 16 tight spatial buckets
        groups: list[np.ndarray] = [np.arange(nz.size, dtype=np.int64)]
        for _ in range(4):
            nxt: list[np.ndarray] = []
            for g in groups:
                if g.size <= 8:
                    nxt.append(g)
                    continue
                mg = mids[g]
                span = mg.max(axis=0) - mg.min(axis=0)
                ax = int(np.argmax(span))
                if float(span[ax]) <= 1.0e-12:
                    nxt.append(g)
                    continue
                half = g.size // 2
                part_idx = np.argpartition(mg[:, ax], half)
                nxt.append(g[part_idx[:half]])
                nxt.append(g[part_idx[half:]])
            groups = nxt

        eps_pad = max(1.0e-5, 2.0 * float(part.bvh_eps_mm) + 1.0e-6 * float(part.diag_mm))
        n_b = len(groups)
        lo_arr = np.empty((n_b, 3), dtype=np.float32)
        hi_arr = np.empty((n_b, 3), dtype=np.float32)
        len_arr = np.empty((n_b,), dtype=np.float32)
        for i, g in enumerate(groups):
            lo_g = np.minimum(p0[g].min(axis=0), p1[g].min(axis=0)) - eps_pad
            hi_g = np.maximum(p0[g].max(axis=0), p1[g].max(axis=0)) + eps_pad
            lo_arr[i] = lo_g.astype(np.float32)
            hi_arr[i] = hi_g.astype(np.float32)
            len_arr[i] = np.float32(float(elen[g].sum()) * 1.0002)

        lo_wp = wp.array(lo_arr, dtype=wp.vec3f, device=dev)
        hi_wp = wp.array(hi_arr, dtype=wp.vec3f, device=dev)
        len_wp = wp.array(len_arr, dtype=wp.float32, device=dev)
        part._open_bdry_buckets_cache = {"key": key, "lo": lo_wp, "hi": hi_wp, "len": len_wp, "n": n_b}
        return lo_wp, hi_wp, len_wp, n_b


def _get_open_wn_grid_f32(
    part: GpuBvhPart,
    mesh_cubql: Any,
    mesh_wn: Any,
    bdry_lo: Any,
    bdry_hi: Any,
    bdry_len: Any,
    n_bdry: int,
    dst_lof: Any,
    max_r: float,
    k: dict[str, Any],
) -> tuple[Any, int, Any, float]:
    """Lazily build & cache a 48^3 Biot-Savart exact conservative winding-number voxel oracle on GPU."""
    dev = str(part.device)
    res = 48
    key = (int(getattr(part, "_geom_version", 0)), dev, int(part.n_tris), res)
    cached = getattr(part, "_open_wn_grid_cache", None)
    if cached is not None and cached["key"] == key:
        return cached["grid"], int(cached["res"]), cached["inv_dx"], float(cached["pad_s"])

    with part._cache_lock:
        cached = getattr(part, "_open_wn_grid_cache", None)
        if cached is not None and cached["key"] == key:
            return cached["grid"], int(cached["res"]), cached["inv_dx"], float(cached["pad_s"])

        lo_rel = np.asarray(part.aabb_min_mm, dtype=np.float64) - np.asarray(part.origin_mm, dtype=np.float64)
        hi_rel = np.asarray(part.aabb_max_mm, dtype=np.float64) - np.asarray(part.origin_mm, dtype=np.float64)
        span = np.maximum(hi_rel - lo_rel, 1.0e-5)
        dx_np = span / float(res)
        dx_wp = wp.vec3f(float(dx_np[0]), float(dx_np[1]), float(dx_np[2]))
        inv_dx_wp = wp.vec3f(float(1.0 / dx_np[0]), float(1.0 / dx_np[1]), float(1.0 / dx_np[2]))
        pad_s = max(2.0 * float(part.bvh_eps_mm) + 1.0e-3, 1.0e-4 * float(part.diag_mm))
        grid_wp = wp.empty(res * res * res, dtype=wp.float32, device=dev)
        wp.launch(
            k["build_open_wn_grid"],
            dim=res * res * res,
            inputs=[
                mesh_cubql.id,
                mesh_wn.id,
                part._wp_points_f32,
                part._wp_tris_i32,
                bdry_lo,
                bdry_hi,
                bdry_len,
                wp.int32(n_bdry),
                dst_lof,
                dx_wp,
                wp.int32(res),
                wp.float32(pad_s),
                wp.float32(max_r),
                grid_wp,
            ],
            device=dev,
        )
        part._open_wn_grid_cache = {
            "key": key,
            "grid": grid_wp,
            "res": res,
            "inv_dx": inv_dx_wp,
            "pad_s": pad_s,
        }
        return grid_wp, res, inv_dx_wp, pad_s


def _get_pen_sdf_grid_f32(
    part: GpuBvhPart,
    mesh_cubql: Any,
    tri_n_f32: Any,
    k: dict[str, Any],
    *,
    res_f: int = 64,
) -> tuple[Any, int, Any, Any, Any]:
    """Lazily build & cache a 2-level (res_f/4 -> res_f) exact SDF voxel oracle for watertight penetration."""
    dev = str(part.device)
    res_f = 128 if int(res_f) >= 128 else 64
    res_c = res_f // 4
    base_key = (int(getattr(part, "_geom_version", 0)), dev, int(part.n_bvh_tris), id(mesh_cubql))
    cached = getattr(part, "_pen_sdf_cache", None)
    if cached is not None and cached.get("base_key") == base_key and int(cached["res"]) >= res_f:
        return cached["grid"], int(cached["res"]), cached["lo"], cached["h"], cached["inv_h"]

    with part._cache_lock:
        cached = getattr(part, "_pen_sdf_cache", None)
        if cached is not None and cached.get("base_key") == base_key and int(cached["res"]) >= res_f:
            return cached["grid"], int(cached["res"]), cached["lo"], cached["h"], cached["inv_h"]

        lo_rel = np.asarray(part.aabb_min_mm, dtype=np.float64) - np.asarray(part.origin_mm, dtype=np.float64)
        hi_rel = np.asarray(part.aabb_max_mm, dtype=np.float64) - np.asarray(part.origin_mm, dtype=np.float64)
        span_raw = np.maximum(hi_rel - lo_rel, 1.0e-3)
        pad_vec = np.maximum(0.03 * span_raw, max(4.0 * float(part.bvh_eps_mm), 0.05))
        lo_pad = lo_rel - pad_vec
        hi_pad = hi_rel + pad_vec
        span = hi_pad - lo_pad
        h_f = span / float(res_f)
        h_c = span / float(res_c)
        h_diag_f = float(np.linalg.norm(h_f))
        max_r = float(np.linalg.norm(span)) * 1.5 + 4.0
        safe_eps = max(2.0e-4, 8.0 * float(part.bvh_eps_mm))

        lo_wp = wp.vec3f(float(lo_pad[0]), float(lo_pad[1]), float(lo_pad[2]))
        hf_wp = wp.vec3f(float(h_f[0]), float(h_f[1]), float(h_f[2]))
        hc_wp = wp.vec3f(float(h_c[0]), float(h_c[1]), float(h_c[2]))
        inv_hf_wp = wp.vec3f(float(1.0 / h_f[0]), float(1.0 / h_f[1]), float(1.0 / h_f[2]))

        coarse_wp = wp.empty(res_c * res_c * res_c, dtype=wp.float32, device=dev)
        fine_wp = wp.empty(res_f * res_f * res_f, dtype=wp.float32, device=dev)
        wp.launch(
            k["build_pen_sdf_coarse_f32"],
            dim=res_c * res_c * res_c,
            inputs=[
                mesh_cubql.id,
                part._wp_points_f32,
                part._wp_tris_i32,
                tri_n_f32,
                wp.int32(res_c),
                lo_wp,
                hc_wp,
                wp.float32(max_r),
                wp.float32(safe_eps),
                coarse_wp,
            ],
            device=dev,
        )
        wp.launch(
            k["build_pen_sdf_fine_f32"],
            dim=res_f * res_f * res_f,
            inputs=[
                mesh_cubql.id,
                part._wp_points_f32,
                part._wp_tris_i32,
                tri_n_f32,
                coarse_wp,
                wp.int32(res_c),
                wp.int32(res_f),
                lo_wp,
                hf_wp,
                hc_wp,
                wp.float32(h_diag_f),
                wp.float32(max_r),
                wp.float32(safe_eps),
                fine_wp,
            ],
            device=dev,
        )
        part._pen_sdf_cache = {
            "base_key": base_key,
            "grid": fine_wp,
            "res": res_f,
            "lo": lo_wp,
            "h": hf_wp,
            "inv_h": inv_hf_wp,
        }
        return fine_wp, res_f, lo_wp, hf_wp, inv_hf_wp


def _get_part_pen_clusters_f32(part: GpuBvhPart) -> dict[str, Any]:
    """Lazily build & cache a 2-level (<=512 coarse -> <=32 fine) 3D Hilbert penetration point hierarchy on GPU."""
    wp_pen = part._wp_pen_pts_f64
    n_pts = int(wp_pen.shape[0]) if wp_pen is not None else int(part._pen_pts_mm.shape[0])
    key = _k4_pen_cache_key(part, n_pts)
    cached = getattr(part, "_k4_pen_clusters_cache", None)
    if cached is not None and cached["key"] == key:
        return cached
    dev = part.device
    if str(dev).startswith("cuda"):
        st = _get_pose_batch_state(dev)
        with st.lock, part._cache_lock:
            return _build_part_pen_clusters_f32_locked(part, n_pts, key, st)
    with part._cache_lock:
        return _build_part_pen_clusters_f32_locked(part, n_pts, key, None)


def _build_part_pen_clusters_f32_locked(
    part: GpuBvhPart, n_pts: int, key: tuple[Any, ...], st: _PoseBatchGpuState | None
) -> dict[str, Any]:
    cached = getattr(part, "_k4_pen_clusters_cache", None)
    if cached is not None and cached["key"] == key:
        return cached

    dev = part.device
    pad_half = float(1.0e-5 * max(1.0, float(part.diag_mm)))
    fine_leaf = 32
    coarse_group = 16  # 16 * 32 = 512 pts per coarse cluster
    n_fine = max(1, (n_pts + fine_leaf - 1) // fine_leaf)
    n_coarse = max(1, (n_fine + coarse_group - 1) // coarse_group)

    lo_rel = part.aabb_min_mm - part.origin_mm
    hi_rel = part.aabb_max_mm - part.origin_mm
    span = np.maximum(hi_rel - lo_rel, 1.0e-12)
    inv_span = 1023.0 / span

    if str(dev).startswith("cuda") and n_pts > 0:
        k = _get_warp_kernels()
        _ensure_warp_module_loaded(k["pen_hilbert_keys"], dev)
        assert st is not None
        keys, vals = st.ensure_cluster_sort_scratch(n_pts)
        orig_wp = wp.vec3d(float(part.origin_mm[0]), float(part.origin_mm[1]), float(part.origin_mm[2]))
        lo_wp = wp.vec3f(float(lo_rel[0]), float(lo_rel[1]), float(lo_rel[2]))
        inv_wp = wp.vec3f(float(inv_span[0]), float(inv_span[1]), float(inv_span[2]))
        wp.launch(
            k["pen_hilbert_keys"],
            dim=n_pts,
            inputs=[part._wp_pen_pts_f64, orig_wp, lo_wp, inv_wp, keys, vals],
            device=dev,
        )
        wp.utils.radix_sort_pairs(keys, vals, n_pts, begin_bit=0, end_bit=30)

        sorted_pts_f64_wp = wp.empty(n_pts, dtype=wp.vec3d, device=dev)
        sorted_pts_f32_wp = wp.empty(n_pts, dtype=wp.vec3f, device=dev)
        wp.launch(
            k["permute_pen_pts"],
            dim=n_pts,
            inputs=[part._wp_pen_pts_f64, vals, orig_wp, sorted_pts_f64_wp, sorted_pts_f32_wp],
            device=dev,
        )

        fine_center_wp = wp.empty(n_fine, dtype=wp.vec3f, device=dev)
        fine_half_wp = wp.empty(n_fine, dtype=wp.vec3f, device=dev)
        leaf_start_wp = wp.empty(n_fine, dtype=wp.int32, device=dev)
        leaf_count_wp = wp.empty(n_fine, dtype=wp.int32, device=dev)
        wp.launch(
            k["build_pen_fine_clusters"],
            dim=n_fine,
            inputs=[
                sorted_pts_f32_wp,
                wp.int32(n_pts),
                wp.int32(fine_leaf),
                wp.float32(pad_half),
                fine_center_wp,
                fine_half_wp,
                leaf_start_wp,
                leaf_count_wp,
            ],
            device=dev,
        )

        coarse_center_wp = wp.empty(n_coarse, dtype=wp.vec3f, device=dev)
        coarse_half_wp = wp.empty(n_coarse, dtype=wp.vec3f, device=dev)
        coarse_fstart_wp = wp.empty(n_coarse, dtype=wp.int32, device=dev)
        coarse_fcount_wp = wp.empty(n_coarse, dtype=wp.int32, device=dev)
        wp.launch(
            k["build_coarse_from_fine_clusters"],
            dim=n_coarse,
            inputs=[
                fine_center_wp,
                fine_half_wp,
                wp.int32(n_fine),
                wp.int32(coarse_group),
                wp.float32(pad_half),
                coarse_center_wp,
                coarse_half_wp,
                coarse_fstart_wp,
                coarse_fcount_wp,
            ],
            device=dev,
        )
        info = {
            "key": key,
            "sorted_pts_f64": sorted_pts_f64_wp,
            "sorted_pts_f32": sorted_pts_f32_wp,
            "coarse_center": coarse_center_wp,
            "coarse_half": coarse_half_wp,
            "coarse_fstart": coarse_fstart_wp,
            "coarse_fcount": coarse_fcount_wp,
            "n_coarse": n_coarse,
            "fine_center": fine_center_wp,
            "fine_half": fine_half_wp,
            "leaf_start": leaf_start_wp,
            "leaf_count": leaf_count_wp,
            "n_fine": n_fine,
        }
        setattr(part, "_k4_pen_clusters_cache", info)
        return info

    # Vectorized NumPy Hilbert fallback (non-CUDA Warp device)
    pts_f64 = np.asarray(part._wp_pen_pts_f64.numpy(), dtype=np.float64)
    pts_rel = pts_f64 - part.origin_mm[None, :]
    pts_f32 = np.ascontiguousarray(pts_rel, dtype=np.float32)
    pts_f32_64 = pts_f32.astype(np.float64)
    hkeys = _hilbert3d_np_i32(pts_f32_64, lo_rel, hi_rel)
    order = np.argsort(hkeys, kind="mergesort").astype(np.int32)

    sorted_pts_f64 = np.ascontiguousarray(pts_f64[order], dtype=np.float64)
    sorted_pts_f32 = np.ascontiguousarray(pts_f32[order], dtype=np.float32)
    s_pts = pts_f32_64[order]

    leaf_start = np.arange(0, n_pts, fine_leaf, dtype=np.int32)
    leaf_count = np.minimum(fine_leaf, n_pts - leaf_start).astype(np.int32)
    fine_lo = np.minimum.reduceat(s_pts, leaf_start, axis=0)
    fine_hi = np.maximum.reduceat(s_pts, leaf_start, axis=0)
    n_fine = int(leaf_start.size)

    coarse_fstart = np.arange(0, n_fine, coarse_group, dtype=np.int32)
    coarse_fcount = np.minimum(coarse_group, n_fine - coarse_fstart).astype(np.int32)
    coarse_lo = np.minimum.reduceat(fine_lo, coarse_fstart, axis=0)
    coarse_hi = np.maximum.reduceat(fine_hi, coarse_fstart, axis=0)
    n_coarse = int(coarse_fstart.size)

    c_mid = 0.5 * (coarse_lo + coarse_hi)
    c_center_np = np.ascontiguousarray(c_mid, dtype=np.float32)
    c_half_np = np.ascontiguousarray(
        0.5 * (coarse_hi - coarse_lo) + np.abs(c_center_np.astype(np.float64) - c_mid) + pad_half,
        dtype=np.float32,
    )
    f_mid = 0.5 * (fine_lo + fine_hi)
    f_center_np = np.ascontiguousarray(f_mid, dtype=np.float32)
    f_half_np = np.ascontiguousarray(
        0.5 * (fine_hi - fine_lo) + np.abs(f_center_np.astype(np.float64) - f_mid) + pad_half,
        dtype=np.float32,
    )

    info = {
        "key": key,
        "sorted_pts_f64": wp.array(sorted_pts_f64, dtype=wp.vec3d, device=dev),
        "sorted_pts_f32": wp.array(sorted_pts_f32, dtype=wp.vec3f, device=dev),
        "coarse_center": wp.array(c_center_np, dtype=wp.vec3f, device=dev),
        "coarse_half": wp.array(c_half_np, dtype=wp.vec3f, device=dev),
        "coarse_fstart": wp.array(coarse_fstart, dtype=wp.int32, device=dev),
        "coarse_fcount": wp.array(coarse_fcount, dtype=wp.int32, device=dev),
        "n_coarse": n_coarse,
        "fine_center": wp.array(f_center_np, dtype=wp.vec3f, device=dev),
        "fine_half": wp.array(f_half_np, dtype=wp.vec3f, device=dev),
        "leaf_start": wp.array(leaf_start, dtype=wp.int32, device=dev),
        "leaf_count": wp.array(leaf_count, dtype=wp.int32, device=dev),
        "n_fine": n_fine,
    }
    setattr(part, "_k4_pen_clusters_cache", info)
    return info

def _sync_if_profiling(device: str, stage_timings: dict[str, float] | None) -> float:
    if stage_timings is None:
        return 0.0
    if wp is not None and str(device).startswith("cuda"):
        wp.synchronize()
    return time.perf_counter()


def _add_stage_ms(
    stage_timings: dict[str, float] | None, key: str, t_start: float, device: str
) -> float:
    if stage_timings is None:
        return 0.0
    if wp is not None and str(device).startswith("cuda"):
        wp.synchronize()
    t_now = time.perf_counter()
    stage_timings[key] = stage_timings.get(key, 0.0) + (t_now - t_start) * 1.0e3
    return t_now


def _run_poses_gpu_chunk(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    R_q_chunk: np.ndarray,
    t_q_chunk: np.ndarray,
    aabb_gaps: np.ndarray,
    has_interior_overlaps: np.ndarray,
    *,
    R_inv_chunk: np.ndarray | None = None,
    t_inv_chunk: np.ndarray | None = None,
    lo_q_in_b: np.ndarray | None = None,
    hi_q_in_b: np.ndarray | None = None,
    check_penetration: bool,
    max_dist_mm: float | None,
    exact: bool,
    lb_shortcut_ratio: float = 0.0,
    stage_timings: dict[str, float] | None = None,
    precomputed_exact_d: np.ndarray | None = None,
    precomputed_active: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute zero-refit batched GPU narrowphase + penetration + crossing for a chunk of `P` poses.

    Returns `(exact_d, max_pen, min_lb, min_ub, active_tris, has_cross)` arrays of length `P`.
    """
    dev = qa.device
    k = _get_warp_kernels()
    _ensure_warp_module_loaded(next(iter(k.values())), dev)
    st = _get_pose_batch_state(dev)
    with st.lock:
        return _run_poses_gpu_chunk_locked(
            qa,
            qb,
            R_q_chunk,
            t_q_chunk,
            aabb_gaps,
            has_interior_overlaps,
            st=st,
            k=k,
            R_inv_chunk=R_inv_chunk,
            t_inv_chunk=t_inv_chunk,
            lo_q_in_b=lo_q_in_b,
            hi_q_in_b=hi_q_in_b,
            check_penetration=check_penetration,
            max_dist_mm=max_dist_mm,
            exact=exact,
            lb_shortcut_ratio=lb_shortcut_ratio,
            stage_timings=stage_timings,
            precomputed_exact_d=precomputed_exact_d,
            precomputed_active=precomputed_active,
        )


def _run_poses_gpu_chunk_locked(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    R_q_chunk: np.ndarray,
    t_q_chunk: np.ndarray,
    aabb_gaps: np.ndarray,
    has_interior_overlaps: np.ndarray,
    *,
    st: _PoseBatchGpuState,
    k: dict[str, Any],
    R_inv_chunk: np.ndarray | None = None,
    t_inv_chunk: np.ndarray | None = None,
    lo_q_in_b: np.ndarray | None = None,
    hi_q_in_b: np.ndarray | None = None,
    check_penetration: bool,
    max_dist_mm: float | None,
    exact: bool,
    lb_shortcut_ratio: float = 0.0,
    stage_timings: dict[str, float] | None = None,
    precomputed_exact_d: np.ndarray | None = None,
    precomputed_active: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_p = int(R_q_chunk.shape[0])
    dev = qa.device
    wt_a = bool(qa.watertight) if check_penetration else True
    wt_b = bool(qb.watertight) if check_penetration else True
    # Only qb's BVH is heavily traversed across all poses (coarse/fine clusters + tri_bvh_aabb_plane_emit).
    # Reuse qa's cuBQL if already built, never pay a cold cuBQL build for qa alone.
    use_cubql_a = dev.startswith("cuda") and (qa._wp_mesh_cubql is not None)
    use_cubql_b = dev.startswith("cuda") and (
        qb._wp_mesh_cubql is not None or (n_p >= 2048 and qb.n_bvh_tris >= 16384)
    )
    mesh_a_q = qa._ensure_bvh_cubql_mesh() if use_cubql_a else qa._wp_mesh
    mesh_b_q = qb._ensure_bvh_cubql_mesh() if use_cubql_b else qb._wp_mesh
    st.ensure_capacity(n_p)

    t_prof = _sync_if_profiling(dev, stage_timings)

    # Vectorized inverse transforms (qb -> qa) and centered FP32 relative transforms
    if R_inv_chunk is not None and t_inv_chunk is not None:
        R_inv = R_inv_chunk
        t_inv = t_inv_chunk
    else:
        R_inv = np.ascontiguousarray(np.transpose(R_q_chunk, (0, 2, 1)), dtype=np.float64)
        t_inv = -np.matmul(R_inv, t_q_chunk[:, :, None])[:, :, 0]
    orig_a = qa.origin_mm
    orig_b = qb.origin_mm
    t_rel_ab = (R_q_chunk @ orig_a) + t_q_chunk - orig_b[None, :]
    t_rel_ba = (R_inv @ orig_b) + t_inv - orig_a[None, :]

    xform_f64_host = st.h_xform_f64_np[:n_p]
    xform_f64_host[:, 0:3, :] = R_q_chunk
    xform_f64_host[:, 3, :] = t_q_chunk
    xform_f64_host[:, 4:7, :] = R_inv
    xform_f64_host[:, 7, :] = t_inv

    xform_f32_host = st.h_xform_f32_np[:n_p]
    xform_f32_host[:, 0:3, :] = R_q_chunk
    xform_f32_host[:, 3, :] = t_rel_ab
    xform_f32_host[:, 4:7, :] = R_inv
    xform_f32_host[:, 7, :] = t_rel_ba

    # Per-pose conservative search radii & FP32 screen margins
    if lo_q_in_b is not None and hi_q_in_b is not None:
        span_lo = np.minimum(lo_q_in_b, qb.aabb_min_mm[None, :])
        span_hi = np.maximum(hi_q_in_b, qb.aabb_max_mm[None, :])
    else:
        c_a = 0.5 * (qa.aabb_min_mm + qa.aabb_max_mm)
        h_a = 0.5 * (qa.aabb_max_mm - qa.aabb_min_mm)
        c_a_in_b = (R_q_chunk @ c_a) + t_q_chunk
        h_a_in_b = np.abs(R_q_chunk) @ h_a
        span_lo = np.minimum(c_a_in_b - h_a_in_b, qb.aabb_min_mm[None, :])
        span_hi = np.maximum(c_a_in_b + h_a_in_b, qb.aabb_max_mm[None, :])
    scene_diag = np.linalg.norm(span_hi - span_lo, axis=1) + 1.0
    rel_norm = np.linalg.norm(t_rel_ab, axis=1)
    scene_scale = np.maximum(max(qa.diag_mm, qb.diag_mm), rel_norm)

    eff_max_dist = (
        (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
        if max_dist_mm is not None
        else None
    )
    if eff_max_dist is not None:
        max_q_arr = np.minimum(eff_max_dist + qa.diag_mm + 1.0, scene_diag + 1.0)
    else:
        max_q_arr = scene_diag + 1.0
    safe_eps_b = 4.0 * qb.bvh_eps_mm + 1.0e-4
    q_eps_arr = 2.0 * (qa.bvh_eps_mm + qb.bvh_eps_mm) + 2.0e-6 * scene_scale + 1.0e-4
    f32_margin_arr = np.maximum(
        2.5e-4,
        2.0 * (qa.bvh_eps_mm + qb.bvh_eps_mm) + 4.0e-6 * scene_scale,
    )

    meta_f32_host = st.h_meta_f32_np[:n_p]
    meta_f32_host[:, 0] = max_q_arr
    meta_f32_host[:, 1] = q_eps_arr
    meta_f32_host[:, 2] = f32_margin_arr
    meta_f32_host[:, 3] = np.float32(safe_eps_b)

    wp.copy(st.pose_xform_f64, st.h_xform_f64, count=8 * n_p)
    wp.copy(st.pose_xform_f32, st.h_xform_f32, count=8 * n_p)
    wp.copy(st.pose_meta_f32, st.h_meta_f32, count=4 * n_p)

    init_ub = eff_max_dist if eff_max_dist is not None else 1.0e30
    wp.launch(
        k["init_pose_buffers"],
        dim=n_p,
        inputs=[
            st.bounds_flat,
            st.active_cnt,
            st.max_pen,
            st.has_cross,
            wp.float64(1.0e30),
            wp.float64(init_ub),
        ],
        device=dev,
    )
    t_prof = _add_stage_ms(stage_timings, "prep_init_ms", t_prof, dev)

    n_ta = qa.n_bvh_tris
    b_lof_np = qb.aabb_min_mm - orig_b
    b_hif_np = qb.aabb_max_mm - orig_b
    a_lof_np = qa.aabb_min_mm - orig_a
    a_hif_np = qa.aabb_max_mm - orig_a
    b_lof_wp = wp.vec3f(float(b_lof_np[0]), float(b_lof_np[1]), float(b_lof_np[2]))
    b_hif_wp = wp.vec3f(float(b_hif_np[0]), float(b_hif_np[1]), float(b_hif_np[2]))
    a_lof_wp = wp.vec3f(float(a_lof_np[0]), float(a_lof_np[1]), float(a_lof_np[2]))
    a_hif_wp = wp.vec3f(float(a_hif_np[0]), float(a_hif_np[1]), float(a_hif_np[2]))
    orig_a_wp = wp.vec3d(float(orig_a[0]), float(orig_a[1]), float(orig_a[2]))
    orig_b_wp = wp.vec3d(float(orig_b[0]), float(orig_b[1]), float(orig_b[2]))
    a_lo_wp = wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2]))
    a_hi_wp = wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2]))
    b_lo_wp = wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2]))
    b_hi_wp = wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2]))

    # Stage 1 & 2: UB seed + vertex UB refinement.
    # When exact=True with clustered cull AND a tight max_dist_mm (<=0.15 mm), init_ub is ALREADY
    # tight enough to prune 95%+ of clusters directly in Stage 3 (zero wasted seed/vert_ub launches!).
    use_tri_clusters = (n_p >= 4) or _has_warm_tri_clusters(qa)
    skip_pre_ub = bool(
        precomputed_exact_d is not None
        or (exact and use_tri_clusters and eff_max_dist is not None and eff_max_dist <= 0.15)
    )
    if not skip_pre_ub:
        wp_pen_a = qa._wp_pen_pts_f64
        wp_pen_b = qb._wp_pen_pts_f64
        n_pen_a = int(wp_pen_a.shape[0]) if wp_pen_a is not None else int(qa._pen_pts_mm.shape[0])
        n_pen_b = int(wp_pen_b.shape[0]) if wp_pen_b is not None else int(qb._pen_pts_mm.shape[0])
        pen_pts_a_f32 = _get_part_pen_pts_f32(qa)
        pen_pts_b_f32 = _get_part_pen_pts_f32(qb)
        n_seed_a = min(n_pen_a, 64)
        if n_seed_a > 0:
            seed_cap_r = max(1.0, 0.02 * min(float(qa.diag_mm), float(qb.diag_mm)))
            wp.launch(
                k["vert_ub_poses_rigid"],
                dim=n_p * n_seed_a,
                inputs=[
                    pen_pts_a_f32,
                    wp_pen_a,
                    wp.int32(n_pen_a),
                    wp.int32(n_seed_a),
                    mesh_b_q.id,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    b_lof_wp,
                    b_hif_wp,
                    st.pose_xform_f32,
                    st.pose_xform_f64,
                    st.pose_meta_f32,
                    wp.int32(0),
                    wp.float32(seed_cap_r),
                    wp.float64(0.0),
                    st.bounds_flat,
                ],
                device=dev,
            )
            wp.launch(
                k["vert_ub_poses_rigid"],
                dim=n_p * n_seed_a,
                inputs=[
                    pen_pts_a_f32,
                    wp_pen_a,
                    wp.int32(n_pen_a),
                    wp.int32(n_seed_a),
                    mesh_b_q.id,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    b_lof_wp,
                    b_hif_wp,
                    st.pose_xform_f32,
                    st.pose_xform_f64,
                    st.pose_meta_f32,
                    wp.int32(0),
                    wp.float32(1.0e30),
                    wp.float64(seed_cap_r),
                    st.bounds_flat,
                ],
                device=dev,
            )
        t_prof = _add_stage_ms(stage_timings, "seed_ms", t_prof, dev)

        ub_cap = 4096 if dev.startswith("cuda") else 512
        n_samp_a = min(n_pen_a, ub_cap)
        if n_samp_a > n_seed_a:
            wp.launch(
                k["vert_ub_poses_rigid"],
                dim=n_p * n_samp_a,
                inputs=[
                    pen_pts_a_f32,
                    wp_pen_a,
                    wp.int32(n_pen_a),
                    wp.int32(n_samp_a),
                    mesh_b_q.id,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    b_lof_wp,
                    b_hif_wp,
                    st.pose_xform_f32,
                    st.pose_xform_f64,
                    st.pose_meta_f32,
                    wp.int32(0),
                    wp.float32(1.0e30),
                    wp.float64(0.0),
                    st.bounds_flat,
                ],
                device=dev,
            )
        n_samp_b = min(n_pen_b, ub_cap)
        if n_samp_b > 0:
            wp.launch(
                k["vert_ub_poses_rigid"],
                dim=n_p * n_samp_b,
                inputs=[
                    pen_pts_b_f32,
                    wp_pen_b,
                    wp.int32(n_pen_b),
                    wp.int32(n_samp_b),
                    mesh_a_q.id,
                    qa._wp_verts_f64,
                    qa._wp_tris_i32,
                    a_lof_wp,
                    a_hif_wp,
                    st.pose_xform_f32,
                    st.pose_xform_f64,
                    st.pose_meta_f32,
                    wp.int32(4),
                    wp.float32(1.0e30),
                    wp.float64(0.0),
                    st.bounds_flat,
                ],
                device=dev,
            )
        t_prof = _add_stage_ms(stage_timings, "vert_ub_ms", t_prof, dev)

    min_lb_arr = np.empty(n_p, dtype=np.float64)
    min_ub_arr = np.empty(n_p, dtype=np.float64)
    exact_d_arr = np.empty(n_p, dtype=np.float64)
    active_arr = np.zeros(n_p, dtype=np.int32)
    max_pen_arr = np.zeros(n_p, dtype=np.float64)
    has_cross_arr = np.zeros(n_p, dtype=bool)
    spec_wb_done = False
    spec_wb_checked: set[int] = set()
    spec_rep_pen_host: np.ndarray | None = None

    if precomputed_exact_d is not None:
        exact_d_arr[:] = np.asarray(precomputed_exact_d, dtype=np.float64)
        min_lb_arr[:] = exact_d_arr
        if eff_max_dist is not None:
            min_ub_arr[:] = np.where(exact_d_arr >= eff_max_dist - 1.0e-12, np.inf, exact_d_arr)
        else:
            min_ub_arr[:] = exact_d_arr
        if precomputed_active is not None:
            active_arr[:] = np.asarray(precomputed_active, dtype=np.int32)
    elif exact:
        tri_n_b, tri_m_b, tri_pl_b = _get_part_tri_frames_f32(qb)
        n_pairs = 0
        used_fallback = False
        already_refined = False
        all_pruned_tight = False
        if use_tri_clusters:
            # Stage 3 (exact=True, batched): 2-level spatial-midpoint BVH cull -> Plane-B-first BVH walk -> dense SAT filter -> FP64 refine
            ca = _get_part_tri_clusters_f32(qa)
            tris_a_refine = ca["sorted_tris"]
            sorted_tri_n_a = ca["sorted_tri_n"]
            sorted_tri_m_a = ca["sorted_tri_m"]
            n_coarse_a = int(ca["n_coarse"])
            n_fine_a = int(ca["n_fine"])

            st.ensure_cand_fine_queue(min(n_p * n_fine_a, max(262_144, n_p * min(n_fine_a, 8192))))
            st.cand_fine_cnt.zero_()
            wp.launch(
                k["coarse_cluster_screen_emit"],
                dim=n_p * n_coarse_a,
                inputs=[
                    ca["coarse_center"],
                    ca["coarse_half"],
                    ca["coarse_fstart"],
                    ca["coarse_fcount"],
                    wp.int32(n_coarse_a),
                    mesh_b_q.id,
                    b_lof_wp,
                    b_hif_wp,
                    st.pose_xform_f32,
                    st.pose_meta_f32,
                    st.bounds_flat,
                    wp.int32(st.cand_fine_cap),
                    st.cand_fine_cnt,
                    st.cand_fine_queue,
                ],
                device=dev,
            )
            # Speculative Coalesced Wave-B on CUDA tight clash sweeps: run rep_pen on the same stream
            # alongside coarse_cluster_screen_emit and coalesce max_pen DtoH with cand_fine_cnt (0 extra syncs!).
            spec_did_gpu_wb = False
            if st.is_cuda and skip_pre_ub and check_penetration and wt_a and wt_b and np.any(has_interior_overlaps):
                spec_ov_np = np.flatnonzero(has_interior_overlaps).astype(np.int32)
                spec_pm_b = _part_pen_mode(qb, wt_b)
                spec_pm_a = _part_pen_mode(qa, wt_a)
                spec_ab = (
                    _wave_b_can_contain_dir_rigid(qa, qb, spec_ov_np, R_q_chunk, t_q_chunk)
                    if spec_pm_b != 0
                    else []
                )
                spec_ba = (
                    _wave_b_can_contain_dir_rigid(qb, qa, spec_ov_np, R_inv, t_inv)
                    if spec_pm_a != 0
                    else []
                )
                spec_wb_done = True
                if spec_ab or spec_ba:
                    spec_wb_checked = set(spec_ab) | set(spec_ba)
                    s_max_r_b = float(qb.diag_mm + 2.0)
                    s_max_r_a = float(qa.diag_mm + 2.0)
                    s_stol_b = max(2.0 * qb.bvh_eps_mm, 1.0e-5)
                    s_stol_a = max(2.0 * qa.bvh_eps_mm, 1.0e-5)
                    s_rd_b1, s_rd_b2, s_rd_b3 = _skewed_orthonormal_triad_f32(qb)
                    s_rd_a1, s_rd_a2, s_rd_a3 = _skewed_orthonormal_triad_f32(qa)
                    s_rn_b = float(4.0 * qb.bvh_eps_mm + 1.0e-4)
                    s_rn_a = float(4.0 * qa.bvh_eps_mm + 1.0e-4)
                    s_fr_b = wp.int32(1 if (wt_b and qb.signed_volume_mm3 > 0.0) else 0)
                    s_fr_a = wp.int32(1 if (wt_a and qa.signed_volume_mm3 > 0.0) else 0)
                    s_nrep_a = int(qa._rep_verts_mm.shape[0]) if spec_ab else 0
                    s_nrep_b = int(qb._rep_verts_mm.shape[0]) if spec_ba else 0
                    if s_nrep_a > 0 and spec_pm_b != 0:
                        nb_ab_s = len(spec_ab)
                        st.h_pose_ids_np[:nb_ab_s] = spec_ab
                        wp.copy(st.pose_ids, st.h_pose_ids, count=nb_ab_s)
                        if int(s_fr_b) != 0:
                            wp.launch(
                                k["rep_penetration_fast"],
                                dim=nb_ab_s * s_nrep_a,
                                inputs=[
                                    qa._wp_rep_verts_f64,
                                    orig_a_wp,
                                    wp.int32(s_nrep_a),
                                    st.pose_ids,
                                    qb._wp_mesh.id,
                                    tri_n_b,
                                    qb._wp_verts_f64,
                                    qb._wp_tris_i32,
                                    orig_b_wp,
                                    b_lo_wp,
                                    b_hi_wp,
                                    b_lof_wp,
                                    b_hif_wp,
                                    s_rd_b1,
                                    s_rd_b2,
                                    s_rd_b3,
                                    wp.float32(s_rn_b),
                                    wp.float64(s_stol_b),
                                    wp.float32(s_max_r_b),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(0),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                        else:
                            wp.launch(
                                k["penetration_poses_rigid"],
                                dim=nb_ab_s * s_nrep_a,
                                inputs=[
                                    qa._wp_rep_verts_f64,
                                    orig_a_wp,
                                    wp.int32(s_nrep_a),
                                    st.pose_ids,
                                    qb._wp_mesh.id,
                                    qb._wp_points_f32,
                                    qb._wp_verts_f64,
                                    qb._wp_tris_i32,
                                    orig_b_wp,
                                    b_lo_wp,
                                    b_hi_wp,
                                    b_lof_wp,
                                    b_hif_wp,
                                    s_rd_b1,
                                    wp.float32(s_rn_b),
                                    s_fr_b,
                                    wp.int32(spec_pm_b),
                                    wp.float64(s_stol_b),
                                    wp.float32(s_max_r_b),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(0),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                        spec_did_gpu_wb = True
                    if s_nrep_b > 0 and spec_pm_a != 0:
                        nb_ba_s = len(spec_ba)
                        st.h_pose_ids_np[n_p : n_p + nb_ba_s] = spec_ba
                        wp.copy(st.pose_ids, st.h_pose_ids, dest_offset=n_p, src_offset=n_p, count=nb_ba_s)
                        tri_n_a_s, _, _ = _get_part_tri_frames_f32(qa)
                        if int(s_fr_a) != 0:
                            wp.launch(
                                k["rep_penetration_fast"],
                                dim=nb_ba_s * s_nrep_b,
                                inputs=[
                                    qb._wp_rep_verts_f64,
                                    orig_b_wp,
                                    wp.int32(s_nrep_b),
                                    st.pose_ids[n_p:],
                                    qa._wp_mesh.id,
                                    tri_n_a_s,
                                    qa._wp_verts_f64,
                                    qa._wp_tris_i32,
                                    orig_a_wp,
                                    a_lo_wp,
                                    a_hi_wp,
                                    a_lof_wp,
                                    a_hif_wp,
                                    s_rd_a1,
                                    s_rd_a2,
                                    s_rd_a3,
                                    wp.float32(s_rn_a),
                                    wp.float64(s_stol_a),
                                    wp.float32(s_max_r_a),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(4),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                        else:
                            wp.launch(
                                k["penetration_poses_rigid"],
                                dim=nb_ba_s * s_nrep_b,
                                inputs=[
                                    qb._wp_rep_verts_f64,
                                    orig_b_wp,
                                    wp.int32(s_nrep_b),
                                    st.pose_ids[n_p:],
                                    qa._wp_mesh.id,
                                    qa._wp_points_f32,
                                    qa._wp_verts_f64,
                                    qa._wp_tris_i32,
                                    orig_a_wp,
                                    a_lo_wp,
                                    a_hi_wp,
                                    a_lof_wp,
                                    a_hif_wp,
                                    s_rd_a1,
                                    wp.float32(s_rn_a),
                                    s_fr_a,
                                    wp.int32(spec_pm_a),
                                    wp.float64(s_stol_a),
                                    wp.float32(s_max_r_a),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(4),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                        spec_did_gpu_wb = True
            if spec_did_gpu_wb:
                wp.copy(st.h_scalar_i32, st.cand_fine_cnt, count=1)
                wp.copy(st.h_max_pen_f64, st.max_pen, count=n_p)
                wp.synchronize_device(dev)
                n_cand_fine = int(st.h_scalar_i32_np[0])
                spec_rep_pen_host = st.h_max_pen_f64_np[:n_p]
            else:
                n_cand_fine = st.read_i32(st.cand_fine_cnt)
            if n_cand_fine > st.cand_fine_cap:
                st.ensure_cand_fine_queue(n_cand_fine)
                st.cand_fine_cnt.zero_()
                wp.launch(
                    k["coarse_cluster_screen_emit"],
                    dim=n_p * n_coarse_a,
                    inputs=[
                        ca["coarse_center"],
                        ca["coarse_half"],
                        ca["coarse_fstart"],
                        ca["coarse_fcount"],
                        wp.int32(n_coarse_a),
                        mesh_b_q.id,
                        b_lof_wp,
                        b_hif_wp,
                        st.pose_xform_f32,
                        st.pose_meta_f32,
                        st.bounds_flat,
                        wp.int32(st.cand_fine_cap),
                        st.cand_fine_cnt,
                        st.cand_fine_queue,
                    ],
                    device=dev,
                )
                n_cand_fine = min(st.read_i32(st.cand_fine_cnt), st.cand_fine_cap)
            n_act_fine = 0
            if n_cand_fine > 0:
                st.ensure_cluster_queue(n_cand_fine)
                st.cluster_cnt.zero_()
                wp.launch(
                    k["fine_cluster_screen_emit"],
                    dim=n_cand_fine,
                    inputs=[
                        st.cand_fine_queue,
                        ca["fine_center"],
                        ca["fine_half"],
                        mesh_b_q.id,
                        b_lof_wp,
                        b_hif_wp,
                        st.pose_xform_f32,
                        st.pose_meta_f32,
                        st.bounds_flat,
                        wp.int32(st.cluster_cap),
                        st.cluster_cnt,
                        st.cluster_queue,
                    ],
                    device=dev,
                )
                n_act_fine = min(st.read_i32(st.cluster_cnt), st.cluster_cap)
            t_prof = _add_stage_ms(stage_timings, "cluster_cull_ms", t_prof, dev)
            if stage_timings is not None:
                stage_timings["n_active_fine"] = stage_timings.get("n_active_fine", 0.0) + float(n_act_fine)

            if skip_pre_ub and n_act_fine == 0:
                all_pruned_tight = True
            elif skip_pre_ub and n_act_fine > 4096:
                # Dense near-contact patch: run fast 64-sample seed to tighten ub below eff_max_dist
                wp_pen_a_s = qa._wp_pen_pts_f64
                n_pen_a_s = int(wp_pen_a_s.shape[0]) if wp_pen_a_s is not None else 0
                n_seed_s = min(n_pen_a_s, 64)
                if n_seed_s > 0:
                    wp.launch(
                        k["vert_ub_poses_rigid"],
                        dim=n_p * n_seed_s,
                        inputs=[
                            _get_part_pen_pts_f32(qa),
                            wp_pen_a_s,
                            wp.int32(n_pen_a_s),
                            wp.int32(n_seed_s),
                            mesh_b_q.id,
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            b_lof_wp,
                            b_hif_wp,
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(0),
                            wp.float32(eff_max_dist + 0.01),
                            wp.float64(0.0),
                            st.bounds_flat,
                        ],
                        device=dev,
                    )

            n_raw_pairs = 0
            if n_act_fine > 0:
                st.ensure_raw_pair_queue(max(524_288, min(8_000_000, n_p * 4096)))
                st.raw_pair_cnt.zero_()
                wp.launch(
                    k["tri_bvh_aabb_plane_emit"],
                    dim=n_act_fine * _TRI_FINE_LEAF,
                    inputs=[
                        st.cluster_queue,
                        ca["leaf_start"],
                        ca["leaf_count"],
                        qa._wp_points_f32,
                        tris_a_refine,
                        sorted_tri_n_a,
                        mesh_b_q.id,
                        qb._wp_points_f32,
                        qb._wp_tris_i32,
                        tri_pl_b,
                        b_lof_wp,
                        b_hif_wp,
                        st.pose_xform_f32,
                        st.pose_meta_f32,
                        st.bounds_flat,
                        st.active_cnt,
                        wp.int32(st.raw_pair_cap),
                        st.raw_pair_cnt,
                        st.raw_pair_queue,
                    ],
                    device=dev,
                )
                n_raw_pairs = st.read_i32(st.raw_pair_cnt)
                if n_raw_pairs > st.raw_pair_cap:
                    if n_raw_pairs <= 33_554_432:
                        st.ensure_raw_pair_queue(n_raw_pairs)
                        st.raw_pair_cnt.zero_()
                        st.active_cnt[:n_p].zero_()
                        wp.launch(
                            k["tri_bvh_aabb_plane_emit"],
                            dim=n_act_fine * _TRI_FINE_LEAF,
                            inputs=[
                                st.cluster_queue,
                                ca["leaf_start"],
                                ca["leaf_count"],
                                qa._wp_points_f32,
                                tris_a_refine,
                                sorted_tri_n_a,
                                mesh_b_q.id,
                                qb._wp_points_f32,
                                qb._wp_tris_i32,
                                tri_pl_b,
                                b_lof_wp,
                                b_hif_wp,
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                st.bounds_flat,
                                st.active_cnt,
                                wp.int32(st.raw_pair_cap),
                                st.raw_pair_cnt,
                                st.raw_pair_queue,
                            ],
                            device=dev,
                        )
                        n_raw_pairs = min(st.read_i32(st.raw_pair_cnt), st.raw_pair_cap)
                    else:
                        # Process st.cluster_queue[:n_act_fine] in sub-chunks so we stay in the
                        # fast decoupled FP32-emit -> SAT -> FP64-refine pipeline (tightening
                        # bounds_flat between chunks) instead of dropping to the monolithic kernel.
                        target_chunk_raw = 12_000_000
                        st.ensure_raw_pair_queue(16_777_216)
                        st.active_cnt[:n_p].zero_()
                        n_chunks = max(2, (n_raw_pairs + target_chunk_raw - 1) // target_chunk_raw)
                        chunk_step = max(1, (n_act_fine + n_chunks - 1) // n_chunks)
                        pending: list[tuple[int, int]] = []
                        for c0 in range(0, n_act_fine, chunk_step):
                            pending.append((c0, min(n_act_fine, c0 + chunk_step)))
                        pending.reverse()
                        tot_raw_em = 0
                        tot_sat_em = 0
                        need_mono_fb = False
                        while pending:
                            c0, c1 = pending.pop()
                            nc = c1 - c0
                            st.raw_pair_cnt.zero_()
                            wp.launch(
                                k["tri_bvh_aabb_plane_emit"],
                                dim=nc * _TRI_FINE_LEAF,
                                inputs=[
                                    st.cluster_queue[c0:c1],
                                    ca["leaf_start"],
                                    ca["leaf_count"],
                                    qa._wp_points_f32,
                                    tris_a_refine,
                                    sorted_tri_n_a,
                                    mesh_b_q.id,
                                    qb._wp_points_f32,
                                    qb._wp_tris_i32,
                                    tri_pl_b,
                                    b_lof_wp,
                                    b_hif_wp,
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    st.bounds_flat,
                                    st.active_cnt,
                                    wp.int32(st.raw_pair_cap),
                                    st.raw_pair_cnt,
                                    st.raw_pair_queue,
                                ],
                                device=dev,
                            )
                            n_raw_c = st.read_i32(st.raw_pair_cnt)
                            if n_raw_c > st.raw_pair_cap:
                                if nc > 1:
                                    mid = (c0 + c1) // 2
                                    pending.append((mid, c1))
                                    pending.append((c0, mid))
                                    continue
                                if n_raw_c <= 33_554_432:
                                    st.ensure_raw_pair_queue(n_raw_c)
                                    pending.append((c0, c1))
                                    continue
                                need_mono_fb = True
                                break
                            tot_raw_em += n_raw_c
                            if n_raw_c > 0:
                                st.ensure_pair_queue(n_raw_c)
                                st.pair_cnt.zero_()
                                wp.launch(
                                    k["tri_pair_fp32_sat_filter"],
                                    dim=n_raw_c,
                                    inputs=[
                                        st.raw_pair_queue,
                                        qa._wp_points_f32,
                                        tris_a_refine,
                                        sorted_tri_n_a,
                                        sorted_tri_m_a,
                                        qb._wp_points_f32,
                                        qb._wp_tris_i32,
                                        tri_n_b,
                                        tri_m_b,
                                        st.pose_xform_f32,
                                        st.pose_meta_f32,
                                        st.bounds_flat,
                                        wp.int32(st.pair_cap),
                                        st.pair_cnt,
                                        st.pair_queue,
                                    ],
                                    device=dev,
                                )
                                n_sat_c = min(st.read_i32(st.pair_cnt), st.pair_cap)
                                tot_sat_em += n_sat_c
                                if n_sat_c > 0:
                                    wp.launch(
                                        k["tri_tri_fp64_pair_refine"],
                                        dim=n_sat_c,
                                        inputs=[
                                            qa._wp_verts_f64,
                                            tris_a_refine,
                                            qb._wp_verts_f64,
                                            qb._wp_tris_i32,
                                            st.pose_xform_f64,
                                            st.pair_queue,
                                            st.bounds_flat,
                                        ],
                                        device=dev,
                                    )
                        if need_mono_fb:
                            st.active_cnt[:n_p].zero_()
                            wp.launch(
                                k["tri_tri_exact_poses_rigid"],
                                dim=n_p * n_ta,
                                inputs=[
                                    qa._wp_points_f32,
                                    qa._wp_verts_f64,
                                    qa._wp_tris_i32,
                                    wp.int32(n_ta),
                                    wp.int32(0),
                                    st.dummy_tri_lb,
                                    mesh_b_q.id,
                                    qb._wp_points_f32,
                                    qb._wp_verts_f64,
                                    qb._wp_tris_i32,
                                    b_lof_wp,
                                    b_hif_wp,
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    st.bounds_flat,
                                    st.active_cnt,
                                ],
                                device=dev,
                            )
                            n_raw_pairs = 0
                            used_fallback = True
                        else:
                            n_raw_pairs = tot_raw_em
                            n_pairs = tot_sat_em
                            already_refined = True
            t_prof = _add_stage_ms(stage_timings, "fp32_emit_ms", t_prof, dev)
            if stage_timings is not None:
                stage_timings["n_raw_pairs"] = stage_timings.get("n_raw_pairs", 0.0) + float(n_raw_pairs)

            if n_raw_pairs > 0 and not used_fallback and not already_refined:
                st.ensure_pair_queue(n_raw_pairs)
                st.pair_cnt.zero_()
                wp.launch(
                    k["tri_pair_fp32_sat_filter"],
                    dim=n_raw_pairs,
                    inputs=[
                        st.raw_pair_queue,
                        qa._wp_points_f32,
                        tris_a_refine,
                        sorted_tri_n_a,
                        sorted_tri_m_a,
                        qb._wp_points_f32,
                        qb._wp_tris_i32,
                        tri_n_b,
                        tri_m_b,
                        st.pose_xform_f32,
                        st.pose_meta_f32,
                        st.bounds_flat,
                        wp.int32(st.pair_cap),
                        st.pair_cnt,
                        st.pair_queue,
                    ],
                    device=dev,
                )
                n_pairs = min(st.read_i32(st.pair_cnt), st.pair_cap)
            t_prof = _add_stage_ms(stage_timings, "sat_filter_ms", t_prof, dev)
        else:
            # Cold single/small-batch fast path: bypass CPU cluster build via direct GPU FP32 screen/emit!
            tris_a_refine = qa._wp_tris_i32
            tri_n_a, tri_m_a, _ = _get_part_tri_frames_f32(qa)
            st.ensure_pair_queue(max(262_144, min(8_000_000, n_p * 16_384)))
            st.pair_cnt.zero_()
            wp.launch(
                k["tri_tri_fp32_screen_emit"],
                dim=n_p * n_ta,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    tri_n_a,
                    tri_m_a,
                    wp.int32(n_ta),
                    wp.int32(0),
                    st.dummy_tri_lb,
                    mesh_b_q.id,
                    qb._wp_points_f32,
                    qb._wp_tris_i32,
                    tri_n_b,
                    tri_m_b,
                    b_lof_wp,
                    b_hif_wp,
                    st.pose_xform_f32,
                    st.pose_meta_f32,
                    st.bounds_flat,
                    st.active_cnt,
                    wp.int32(st.pair_cap),
                    st.pair_cnt,
                    st.pair_queue,
                ],
                device=dev,
            )
            n_pairs = int(st.pair_cnt.numpy()[0])
            if n_pairs > st.pair_cap:
                if n_pairs <= 16_777_216:
                    st.ensure_pair_queue(n_pairs)
                    st.pair_cnt.zero_()
                    st.active_cnt[:n_p].zero_()
                    wp.launch(
                        k["tri_tri_fp32_screen_emit"],
                        dim=n_p * n_ta,
                        inputs=[
                            qa._wp_points_f32,
                            qa._wp_tris_i32,
                            tri_n_a,
                            tri_m_a,
                            wp.int32(n_ta),
                            wp.int32(0),
                            st.dummy_tri_lb,
                            mesh_b_q.id,
                            qb._wp_points_f32,
                            qb._wp_tris_i32,
                            tri_n_b,
                            tri_m_b,
                            b_lof_wp,
                            b_hif_wp,
                            st.pose_xform_f32,
                            st.pose_meta_f32,
                            st.bounds_flat,
                            st.active_cnt,
                            wp.int32(st.pair_cap),
                            st.pair_cnt,
                            st.pair_queue,
                        ],
                        device=dev,
                    )
                    n_pairs = min(st.read_i32(st.pair_cnt), st.pair_cap)
                else:
                    st.active_cnt[:n_p].zero_()
                    wp.launch(
                        k["tri_tri_exact_poses_rigid"],
                        dim=n_p * n_ta,
                        inputs=[
                            qa._wp_points_f32,
                            qa._wp_verts_f64,
                            qa._wp_tris_i32,
                            wp.int32(n_ta),
                            wp.int32(0),
                            st.dummy_tri_lb,
                            mesh_b_q.id,
                            qb._wp_points_f32,
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            b_lof_wp,
                            b_hif_wp,
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            st.bounds_flat,
                            st.active_cnt,
                        ],
                        device=dev,
                    )
                    n_pairs = 0
                    used_fallback = True
            t_prof = _add_stage_ms(stage_timings, "fp32_emit_ms", t_prof, dev)

        if stage_timings is not None:
            stage_timings["n_emitted_pairs"] = stage_timings.get("n_emitted_pairs", 0.0) + float(n_pairs)

        if n_pairs > 0 and not used_fallback and not already_refined:
            wp.launch(
                k["tri_tri_fp64_pair_refine"],
                dim=n_pairs,
                inputs=[
                    qa._wp_verts_f64,
                    tris_a_refine,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    st.pose_xform_f64,
                    st.pair_queue,
                    st.bounds_flat,
                ],
                device=dev,
            )
        t_prof = _add_stage_ms(stage_timings, "fp64_refine_ms", t_prof, dev)

        if all_pruned_tight:
            # Every pose was pruned strictly beyond eff_max_dist with zero GPU updates -> 0 DtoH syncs!
            assert eff_max_dist is not None
            ex_v = np.maximum(aabb_gaps, eff_max_dist)
            exact_d_arr[:] = ex_v
            min_lb_arr[:] = ex_v
            min_ub_arr[:] = np.inf
            active_arr[:] = 0
        else:
            need_act = (not use_tri_clusters) or n_act_fine > 0
            if st.is_cuda:
                wp.copy(st.h_bounds_f64, st.bounds_flat, count=3 * n_p)
                if need_act:
                    wp.copy(st.h_active_i32, st.active_cnt, count=n_p)
                wp.synchronize_device(dev)
                b_host = st.h_bounds_f64_np[:n_p]
                if need_act:
                    active_arr[:] = st.h_active_i32_np[:n_p]
                else:
                    active_arr[:] = 0
            else:
                b_host = np.asarray(st.bounds_flat[: 3 * n_p].numpy(), dtype=np.float64).reshape(n_p, 3)
                if need_act:
                    active_arr[:] = np.asarray(st.active_cnt[:n_p].numpy(), dtype=np.int32)
                else:
                    active_arr[:] = 0
            min_ub_v = b_host[:, 1]
            ex_v = b_host[:, 2]
            ub_valid = min_ub_v < 1.0e29
            ex_v = np.where(ex_v >= 1.0e29, np.where(ub_valid, min_ub_v, aabb_gaps), ex_v)
            ex_v = np.where(ub_valid, np.minimum(ex_v, min_ub_v), ex_v)
            ex_v = np.maximum(aabb_gaps, ex_v)
            exact_d_arr[:] = ex_v
            min_lb_arr[:] = ex_v
            min_ub_arr[:] = np.where(ub_valid, np.maximum(min_ub_v, ex_v), ex_v)
            if eff_max_dist is not None:
                min_ub_arr[:] = np.where(ex_v >= (eff_max_dist - 1.0e-12), np.inf, min_ub_arr)
    else:
        # exact=False sphere-tracing shortcut path with dynamic cur_ub Pass 1a lower bound
        tri_lb = st.ensure_tri_lb(n_p * n_ta)
        wp.launch(
            k["tri_bounds_poses_rigid"],
            dim=n_p * n_ta,
            inputs=[
                qa._wp_verts_f64,
                qa._wp_tris_i32,
                wp.int32(n_ta),
                mesh_b_q.id,
                qb._wp_verts_f64,
                qb._wp_tris_i32,
                orig_b_wp,
                b_lo_wp,
                b_hi_wp,
                wp.float64(safe_eps_b),
                st.pose_xform_f64,
                st.pose_meta_f32,
                tri_lb,
                st.bounds_flat,
            ],
            device=dev,
        )
        t_prof = _add_stage_ms(stage_timings, "tri_bounds_ms", t_prof, dev)
        b_host = np.asarray(st.bounds_flat[: 3 * n_p].numpy(), dtype=np.float64).reshape(n_p, 3)
        need_p2 = False
        p2_mask = np.zeros(n_p, dtype=bool)
        if lb_shortcut_ratio > 0.0:
            b_adj = b_host.copy()
            for p in range(n_p):
                ub_p1 = float(b_host[p, 1])
                raw_lb = float(b_host[p, 0])
                if ub_p1 <= 0.0:
                    lb_p1 = 0.0
                else:
                    if ub_p1 < 1.0e29:
                        raw_lb = min(raw_lb, ub_p1)
                    if raw_lb >= 1.0e29:
                        raw_lb = 0.0
                    lb_p1 = max(float(aabb_gaps[p]), raw_lb)
                if ub_p1 > 0.0 and lb_p1 > 0.0 and (lb_p1 >= 2.0 or lb_p1 >= max(0.5, lb_shortcut_ratio * ub_p1)):
                    exact_d_arr[p] = lb_p1
                    min_lb_arr[p] = lb_p1
                    min_ub_arr[p] = (
                        float("inf")
                        if (eff_max_dist is not None and ub_p1 >= eff_max_dist - 1.0e-12)
                        else ub_p1
                    )
                else:
                    need_p2 = True
                    p2_mask[p] = True
                    cull_p2 = min(ub_p1, max(2.5, lb_p1 + 1.0))
                    b_adj[p, 0] = lb_p1
                    b_adj[p, 1] = cull_p2
                    b_adj[p, 2] = cull_p2
            if need_p2:
                # Zero out non-p2 poses' ub so Pass 2 returns immediately on already-shortcut poses
                for p in range(n_p):
                    if not p2_mask[p]:
                        b_adj[p, 1] = 0.0
                        b_adj[p, 2] = 0.0
                wp.copy(
                    st.bounds_flat[: 3 * n_p],
                    wp.array(b_adj.reshape(3 * n_p), dtype=wp.float64, device="cpu"),
                )
                wp.launch(
                    k["tri_tri_exact_poses_rigid"],
                    dim=n_p * n_ta,
                    inputs=[
                        qa._wp_points_f32,
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        wp.int32(n_ta),
                        wp.int32(1),
                        tri_lb,
                        mesh_b_q.id,
                        qb._wp_points_f32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        b_lof_wp,
                        b_hif_wp,
                        st.pose_xform_f32,
                        st.pose_xform_f64,
                        st.pose_meta_f32,
                        st.bounds_flat,
                        st.active_cnt,
                    ],
                    device=dev,
                )
                t_prof = _add_stage_ms(stage_timings, "exact_bvh_ms", t_prof, dev)
                b_host2 = np.asarray(st.bounds_flat[: 3 * n_p].numpy(), dtype=np.float64).reshape(n_p, 3)
                for p in range(n_p):
                    if p2_mask[p]:
                        min_lb = max(float(aabb_gaps[p]), float(b_host2[p, 0]))
                        min_ub = float(b_host2[p, 1])
                        ex_d = float(b_host2[p, 2])
                        if ex_d >= 1.0e29:
                            ex_d = min_ub if min_ub < 1.0e29 else min_lb
                        if min_ub < 1.0e29:
                            ex_d = min(ex_d, min_ub)
                        ex_d = max(float(aabb_gaps[p]), ex_d)
                        exact_d_arr[p] = ex_d
                        min_lb_arr[p] = min(min_lb, ex_d)
                        ub_out_p = max(min_ub, ex_d) if min_ub < 1.0e29 else ex_d
                        if eff_max_dist is not None and ex_d >= eff_max_dist - 1.0e-12:
                            ub_out_p = float("inf")
                        min_ub_arr[p] = ub_out_p
        else:
            for p in range(n_p):
                ub_p1 = float(b_host[p, 1])
                raw_lb = float(b_host[p, 0])
                if ub_p1 <= 0.0:
                    lb_p1 = 0.0
                else:
                    if ub_p1 < 1.0e29:
                        raw_lb = min(raw_lb, ub_p1)
                    if raw_lb >= 1.0e29:
                        raw_lb = 0.0
                    lb_p1 = max(float(aabb_gaps[p]), raw_lb)
                exact_d_arr[p] = lb_p1
                min_lb_arr[p] = lb_p1
                min_ub_arr[p] = (
                    float("inf")
                    if (eff_max_dist is not None and ub_p1 >= eff_max_dist - 1.0e-12)
                    else ub_p1
                )

    # Stage 4: Wave B (nested rep check) + Wave C (full inside depth with 1-ray fast reject)
    if check_penetration and np.any(has_interior_overlaps):
        if wt_a and wt_b:
            wb_mask = has_interior_overlaps & (exact_d_arr > 1.0e-4)
            wc_mask = has_interior_overlaps & ~wb_mask
            wave_b_np = np.flatnonzero(wb_mask).astype(np.int32)
            wave_c = np.flatnonzero(wc_mask).tolist()
        else:
            wave_b_np = np.empty(0, dtype=np.int32)
            wave_c = np.flatnonzero(has_interior_overlaps).tolist()

        pen_mode_b = _part_pen_mode(qb, wt_b)
        pen_mode_a = _part_pen_mode(qa, wt_a)
        if spec_wb_done:
            wb_ab = []
            wb_ba = []
            if spec_rep_pen_host is not None and wave_b_np.size > 0:
                for p in wave_b_np.tolist():
                    if p in spec_wb_checked and float(spec_rep_pen_host[p]) > 0.0:
                        wave_c.append(p)
        else:
            wb_ab = (
                _wave_b_can_contain_dir_rigid(qa, qb, wave_b_np, R_q_chunk, t_q_chunk)
                if (wave_b_np.size > 0 and pen_mode_b != 0)
                else []
            )
            wb_ba = (
                _wave_b_can_contain_dir_rigid(qb, qa, wave_b_np, R_inv, t_inv)
                if (wave_b_np.size > 0 and pen_mode_a != 0)
                else []
            )

        if wb_ab or wb_ba or wave_c:
            max_pen_r_b = float(qb.diag_mm + 2.0)
            max_pen_r_a = float(qa.diag_mm + 2.0)
            surf_tol_b = max(2.0 * qb.bvh_eps_mm, 1.0e-5)
            surf_tol_a = max(2.0 * qa.bvh_eps_mm, 1.0e-5)
            ray_dir_b, ray_dir_b2, ray_dir_b3 = _skewed_orthonormal_triad_f32(qb)
            ray_dir_a, ray_dir_a2, ray_dir_a3 = _skewed_orthonormal_triad_f32(qa)
            ray_near_b = float(4.0 * qb.bvh_eps_mm + 1.0e-4)
            ray_near_a = float(4.0 * qa.bvh_eps_mm + 1.0e-4)
            fast_ray_b = wp.int32(1 if (wt_b and qb.signed_volume_mm3 > 0.0) else 0)
            fast_ray_a = wp.int32(1 if (wt_a and qa.signed_volume_mm3 > 0.0) else 0)

        if wb_ab or wb_ba:
            n_rep_a = int(qa._rep_verts_mm.shape[0]) if wb_ab else 0
            n_rep_b = int(qb._rep_verts_mm.shape[0]) if wb_ba else 0
            if n_rep_a > 0 and pen_mode_b != 0:
                nb_ab = len(wb_ab)
                st.h_pose_ids_np[:nb_ab] = wb_ab
                wp.copy(st.pose_ids, st.h_pose_ids, count=nb_ab)
                tri_n_b_rep, _, _ = _get_part_tri_frames_f32(qb)
                if int(fast_ray_b) != 0:
                    wp.launch(
                        k["rep_penetration_fast"],
                        dim=nb_ab * n_rep_a,
                        inputs=[
                            qa._wp_rep_verts_f64,
                            orig_a_wp,
                            wp.int32(n_rep_a),
                            st.pose_ids,
                            qb._wp_mesh.id,
                            tri_n_b_rep,
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            orig_b_wp,
                            b_lo_wp,
                            b_hi_wp,
                            b_lof_wp,
                            b_hif_wp,
                            ray_dir_b,
                            ray_dir_b2,
                            ray_dir_b3,
                            wp.float32(ray_near_b),
                            wp.float64(surf_tol_b),
                            wp.float32(max_pen_r_b),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(0),
                            st.max_pen,
                        ],
                        device=dev,
                    )
                else:
                    wp.launch(
                        k["penetration_poses_rigid"],
                        dim=nb_ab * n_rep_a,
                        inputs=[
                            qa._wp_rep_verts_f64,
                            orig_a_wp,
                            wp.int32(n_rep_a),
                            st.pose_ids,
                            qb._wp_mesh.id,
                            qb._wp_points_f32,
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            orig_b_wp,
                            b_lo_wp,
                            b_hi_wp,
                            b_lof_wp,
                            b_hif_wp,
                            ray_dir_b,
                            wp.float32(ray_near_b),
                            fast_ray_b,
                            wp.int32(pen_mode_b),
                            wp.float64(surf_tol_b),
                            wp.float32(max_pen_r_b),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(0),
                            st.max_pen,
                        ],
                        device=dev,
                    )
            if n_rep_b > 0 and pen_mode_a != 0:
                nb_ba = len(wb_ba)
                st.h_pose_ids_np[n_p : n_p + nb_ba] = wb_ba
                wp.copy(st.pose_ids, st.h_pose_ids, dest_offset=n_p, src_offset=n_p, count=nb_ba)
                tri_n_a_rep, _, _ = _get_part_tri_frames_f32(qa)
                if int(fast_ray_a) != 0:
                    wp.launch(
                        k["rep_penetration_fast"],
                        dim=nb_ba * n_rep_b,
                        inputs=[
                            qb._wp_rep_verts_f64,
                            orig_b_wp,
                            wp.int32(n_rep_b),
                            st.pose_ids[n_p:],
                            qa._wp_mesh.id,
                            tri_n_a_rep,
                            qa._wp_verts_f64,
                            qa._wp_tris_i32,
                            orig_a_wp,
                            a_lo_wp,
                            a_hi_wp,
                            a_lof_wp,
                            a_hif_wp,
                            ray_dir_a,
                            ray_dir_a2,
                            ray_dir_a3,
                            wp.float32(ray_near_a),
                            wp.float64(surf_tol_a),
                            wp.float32(max_pen_r_a),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(4),
                            st.max_pen,
                        ],
                        device=dev,
                    )
                else:
                    wp.launch(
                        k["penetration_poses_rigid"],
                        dim=nb_ba * n_rep_b,
                        inputs=[
                            qb._wp_rep_verts_f64,
                            orig_b_wp,
                            wp.int32(n_rep_b),
                            st.pose_ids[n_p:],
                            qa._wp_mesh.id,
                            qa._wp_points_f32,
                            qa._wp_verts_f64,
                            qa._wp_tris_i32,
                            orig_a_wp,
                            a_lo_wp,
                            a_hi_wp,
                            a_lof_wp,
                            a_hif_wp,
                            ray_dir_a,
                            wp.float32(ray_near_a),
                            fast_ray_a,
                            wp.int32(pen_mode_a),
                            wp.float64(surf_tol_a),
                            wp.float32(max_pen_r_a),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(4),
                            st.max_pen,
                        ],
                        device=dev,
                    )
            t_prof = _add_stage_ms(stage_timings, "rep_pen_ms", t_prof, dev)
            if st.is_cuda:
                wp.copy(st.h_max_pen_f64, st.max_pen, count=n_p)
                wp.synchronize_device(dev)
                rep_pen_host = st.h_max_pen_f64_np[:n_p]
            else:
                rep_pen_host = np.asarray(st.max_pen[:n_p].numpy(), dtype=np.float64)
            wb_checked = set(wb_ab) | set(wb_ba)
            for p in wb_checked:
                if float(rep_pen_host[p]) > 0.0:
                    wave_c.append(p)
        elif wave_b_np.size > 0:
            t_prof = _add_stage_ms(stage_timings, "rep_pen_ms", t_prof, dev)

        wave_d: list[int] = []
        if wave_c:
            nc = len(wave_c)
            wp.copy(
                st.pose_ids[:nc],
                wp.array(np.asarray(wave_c, dtype=np.int32), dtype=wp.int32, device="cpu"),
            )
            wp_pen_a_c = qa._wp_pen_pts_f64
            wp_pen_b_c = qb._wp_pen_pts_f64
            n_pen_a = int(wp_pen_a_c.shape[0]) if wp_pen_a_c is not None else int(qa._pen_pts_mm.shape[0])
            n_pen_b = int(wp_pen_b_c.shape[0]) if wp_pen_b_c is not None else int(qb._pen_pts_mm.shape[0])
            def _run_pen_dir(
                src_part: GpuBvhPart,
                orig_src: Any,
                n_pts: int,
                dst_part: GpuBvhPart,
                orig_dst: Any,
                dst_lo: Any,
                dst_hi: Any,
                dst_lof: Any,
                dst_hif: Any,
                rdir1: Any,
                rdir2: Any,
                rdir3: Any,
                rnear: float,
                fast_flag: Any,
                dst_pen_mode: int,
                stol: float,
                max_r: float,
                xoff: int,
            ) -> None:
                nonlocal t_prof
                if n_pts <= 0 or dst_pen_mode == 0:
                    return
                if dst_pen_mode == 3 and not bool(getattr(dst_part._wp_mesh, "support_winding_number", False)):
                    if dev.startswith("cuda"):
                        dst_part._upgrade_bvh_winding_number()
                    else:
                        with _CPU_UPGRADE_LOCK:
                            dst_part._upgrade_bvh_winding_number()
                if int(fast_flag) == 0:
                    use_open_cluster_fast = (
                        dst_pen_mode == 3
                        and dev.startswith("cuda")
                        and nc * n_pts >= 4096
                    )
                    if use_open_cluster_fast:
                        pc_o = _get_part_pen_clusters_f32(src_part)
                        n_coarse_o = int(pc_o["n_coarse"])
                        n_fine_o = int(pc_o["n_fine"])
                        mesh_dst_o_cubql = dst_part._ensure_bvh_cubql_mesh()
                        mesh_dst_o_wn = dst_part._wp_mesh
                        bdry_lo_wp, bdry_hi_wp, bdry_len_wp, n_bdry_o = _get_open_boundary_buckets_f32(dst_part)

                        # Build/reuse 48^3 Biot-Savart harmonic voxel oracle for massive open-shell sweeps (>=5M pt-poses)
                        if nc * n_pts >= 5_000_000 or getattr(dst_part, "_open_wn_grid_cache", None) is not None:
                            wn_grid_wp, wn_res_o, wn_inv_dx_wp, wn_pad_o = _get_open_wn_grid_f32(
                                dst_part,
                                mesh_dst_o_cubql,
                                mesh_dst_o_wn,
                                bdry_lo_wp,
                                bdry_hi_wp,
                                bdry_len_wp,
                                n_bdry_o,
                                dst_lof,
                                max_r,
                                k,
                            )
                            n_bdry_coarse_o = -1
                        else:
                            wn_grid_wp = bdry_len_wp
                            wn_res_o = 0
                            wn_inv_dx_wp = wp.vec3f(1.0, 1.0, 1.0)
                            wn_pad_o = 0.0
                            n_bdry_coarse_o = n_bdry_o
                        n_bdry_fine_o = -1

                        # Stage O-0: Seed out_max_pen from 1 real point per coarse cluster so shallow clusters & points die!
                        if n_coarse_o > 0:
                            wp.launch(
                                k["pen_open_coarse_seed_f64"],
                                dim=nc * n_coarse_o,
                                inputs=[
                                    pc_o["coarse_fstart"],
                                    pc_o["leaf_start"],
                                    wp.int32(n_coarse_o),
                                    pc_o["sorted_pts_f32"],
                                    pc_o["sorted_pts_f64"],
                                    st.pose_ids,
                                    mesh_dst_o_cubql.id,
                                    mesh_dst_o_wn.id,
                                    dst_part._wp_verts_f64,
                                    dst_part._wp_tris_i32,
                                    orig_dst,
                                    dst_lo,
                                    dst_hi,
                                    dst_lof,
                                    dst_hif,
                                    wp.float64(stol),
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                ],
                                device=dev,
                            )

                        # Stage O-1: Coarse cluster AABB + sphere-triangle-inequality + Biot-Savart harmonic winding cull
                        st.ensure_cand_fine_queue(min(nc * n_fine_o, max(262_144, nc * min(n_fine_o, 8192))))
                        st.cand_fine_cnt.zero_()
                        wp.launch(
                            k["pen_open_coarse_aabb_emit"],
                            dim=nc * n_coarse_o,
                            inputs=[
                                pc_o["coarse_center"],
                                pc_o["coarse_half"],
                                pc_o["coarse_fstart"],
                                pc_o["coarse_fcount"],
                                wp.int32(n_coarse_o),
                                st.pose_ids,
                                mesh_dst_o_cubql.id,
                                mesh_dst_o_wn.id,
                                dst_part._wp_points_f32,
                                dst_part._wp_tris_i32,
                                bdry_lo_wp,
                                bdry_hi_wp,
                                bdry_len_wp,
                                wp.int32(n_bdry_coarse_o),
                                dst_lof,
                                dst_hif,
                                wp.float32(max_r),
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                wp.float64(stol),
                                wp.float32(dst_part.bvh_eps_mm),
                                wp.int32(st.cand_fine_cap),
                                st.cand_fine_cnt,
                                st.cand_fine_queue,
                            ],
                            device=dev,
                        )
                        n_cand_open_fine = int(st.cand_fine_cnt.numpy()[0])
                        if n_cand_open_fine > st.cand_fine_cap:
                            st.ensure_cand_fine_queue(n_cand_open_fine)
                            st.cand_fine_cnt.zero_()
                            wp.launch(
                                k["pen_open_coarse_aabb_emit"],
                                dim=nc * n_coarse_o,
                                inputs=[
                                    pc_o["coarse_center"],
                                    pc_o["coarse_half"],
                                    pc_o["coarse_fstart"],
                                    pc_o["coarse_fcount"],
                                    wp.int32(n_coarse_o),
                                    st.pose_ids,
                                    mesh_dst_o_cubql.id,
                                    mesh_dst_o_wn.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_tris_i32,
                                    bdry_lo_wp,
                                    bdry_hi_wp,
                                    bdry_len_wp,
                                    wp.int32(n_bdry_coarse_o),
                                    dst_lof,
                                    dst_hif,
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                    wp.float64(stol),
                                    wp.float32(dst_part.bvh_eps_mm),
                                    wp.int32(st.cand_fine_cap),
                                    st.cand_fine_cnt,
                                    st.cand_fine_queue,
                                ],
                                device=dev,
                            )
                            n_cand_open_fine = min(int(st.cand_fine_cnt.numpy()[0]), st.cand_fine_cap)

                        # Stage O-2: Fine <=32-pt cluster AABB + sphere-triangle-inequality + Biot-Savart harmonic cull
                        n_act_open = 0
                        if n_cand_open_fine > 0:
                            st.ensure_cluster_queue(n_cand_open_fine)
                            st.cluster_cnt.zero_()
                            wp.launch(
                                k["pen_open_fine_screen_emit"],
                                dim=n_cand_open_fine,
                                inputs=[
                                    st.cand_fine_queue,
                                    pc_o["fine_center"],
                                    pc_o["fine_half"],
                                    mesh_dst_o_cubql.id,
                                    mesh_dst_o_wn.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_tris_i32,
                                    bdry_lo_wp,
                                    bdry_hi_wp,
                                    bdry_len_wp,
                                    wp.int32(n_bdry_fine_o),
                                    dst_lof,
                                    dst_hif,
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                    wp.float64(stol),
                                    wp.float32(dst_part.bvh_eps_mm),
                                    wp.int32(st.cluster_cap),
                                    st.cluster_cnt,
                                    st.cluster_queue,
                                ],
                                device=dev,
                            )
                            n_act_open = min(int(st.cluster_cnt.numpy()[0]), st.cluster_cap)

                        # Stage O-3: Point-level L2 Biot-Savart voxel oracle + cuBQL r_pt_kill + slim FP32 winding screen
                        n_open_cands = 0
                        if n_act_open > 0:
                            st.ensure_pair_queue(max(262_144, min(4_000_000, nc * 8192)))
                            st.pair_cnt.zero_()
                            wp.launch(
                                k["pen_open_winding_screen_emit"],
                                dim=n_act_open * 32,
                                inputs=[
                                    st.cluster_queue,
                                    pc_o["leaf_start"],
                                    pc_o["leaf_count"],
                                    pc_o["sorted_pts_f32"],
                                    mesh_dst_o_cubql.id,
                                    mesh_dst_o_wn.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_tris_i32,
                                    wn_grid_wp,
                                    wp.int32(wn_res_o),
                                    wn_inv_dx_wp,
                                    wp.float32(wn_pad_o),
                                    dst_lof,
                                    dst_hif,
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                    wp.float64(stol),
                                    wp.float32(dst_part.bvh_eps_mm),
                                    wp.int32(st.pair_cap),
                                    st.pair_cnt,
                                    st.pair_queue,
                                ],
                                device=dev,
                            )
                            n_open_cands = int(st.pair_cnt.numpy()[0])
                            if n_open_cands > st.pair_cap:
                                if n_open_cands <= 16_777_216:
                                    st.ensure_pair_queue(n_open_cands)
                                    st.pair_cnt.zero_()
                                    wp.launch(
                                        k["pen_open_winding_screen_emit"],
                                        dim=n_act_open * 32,
                                        inputs=[
                                            st.cluster_queue,
                                            pc_o["leaf_start"],
                                            pc_o["leaf_count"],
                                            pc_o["sorted_pts_f32"],
                                            mesh_dst_o_cubql.id,
                                            mesh_dst_o_wn.id,
                                            dst_part._wp_points_f32,
                                            dst_part._wp_tris_i32,
                                            wn_grid_wp,
                                            wp.int32(wn_res_o),
                                            wn_inv_dx_wp,
                                            wp.float32(wn_pad_o),
                                            dst_lof,
                                            dst_hif,
                                            wp.float32(max_r),
                                            st.pose_xform_f32,
                                            st.pose_meta_f32,
                                            wp.int32(xoff),
                                            st.max_pen,
                                            wp.float64(stol),
                                            wp.float32(dst_part.bvh_eps_mm),
                                            wp.int32(st.pair_cap),
                                            st.pair_cnt,
                                            st.pair_queue,
                                        ],
                                        device=dev,
                                    )
                                    n_open_cands = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                                else:
                                    use_open_cluster_fast = False
                        if use_open_cluster_fast:
                            if n_open_cands > 0:
                                wp.launch(
                                    k["pen_open_confirm_f64"],
                                    dim=n_open_cands,
                                    inputs=[
                                        pc_o["sorted_pts_f64"],
                                        st.pair_queue,
                                        mesh_dst_o_cubql.id,
                                        mesh_dst_o_wn.id,
                                        dst_part._wp_verts_f64,
                                        dst_part._wp_tris_i32,
                                        orig_dst,
                                        dst_lo,
                                        dst_hi,
                                        wp.float64(stol),
                                        wp.float32(max_r),
                                        st.pose_xform_f64,
                                        wp.int32(xoff),
                                        st.max_pen,
                                    ],
                                    device=dev,
                                )
                            t_prof = _add_stage_ms(stage_timings, "full_pen_ms", t_prof, dev)
                            return

                    wp.launch(
                        k["penetration_poses_rigid"],
                        dim=nc * n_pts,
                        inputs=[
                            src_part._wp_pen_pts_f64,
                            orig_src,
                            wp.int32(n_pts),
                            st.pose_ids,
                            dst_part._wp_mesh.id,
                            dst_part._wp_points_f32,
                            dst_part._wp_verts_f64,
                            dst_part._wp_tris_i32,
                            orig_dst,
                            dst_lo,
                            dst_hi,
                            dst_lof,
                            dst_hif,
                            rdir1,
                            wp.float32(rnear),
                            fast_flag,
                            wp.int32(dst_pen_mode),
                            wp.float64(stol),
                            wp.float32(max_r),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(xoff),
                            st.max_pen,
                        ],
                        device=dev,
                    )
                    t_prof = _add_stage_ms(stage_timings, "full_pen_ms", t_prof, dev)
                    return

                mesh_dst_q = (
                    dst_part._ensure_bvh_cubql_mesh()
                    if (dev.startswith("cuda") and (n_p >= 8 or dst_part._wp_mesh_cubql is not None))
                    else dst_part._wp_mesh
                )
                tri_n_dst, _, _ = _get_part_tri_frames_f32(dst_part)
                use_pen_clusters = (n_p >= 4) or _has_warm_pen_clusters(src_part, n_pts)
                n_cands = 0
                if use_pen_clusters:
                    pc = _get_part_pen_clusters_f32(src_part)
                    n_coarse_p = int(pc["n_coarse"])
                    n_fine_p = int(pc["n_fine"])
                    pts_confirm_f64 = pc["sorted_pts_f64"]
                    pts_sorted_f32 = pc["sorted_pts_f32"]
                    bvh_eps_sum = float(src_part.bvh_eps_mm + dst_part.bvh_eps_mm)

                    # Lazily build/reuse 2-level exact SDF voxel oracle for high-volume penetration sweeps
                    # (>=4M pt-poses -> 64^3, >=25M pt-poses -> 128^3; zero cold overhead on small sweeps)
                    pt_poses_dir = nc * n_pts
                    if (
                        dev.startswith("cuda")
                        and dst_part.watertight
                        and float(dst_part.signed_volume_mm3) > 0.0
                        and (pt_poses_dir >= 4_000_000 or getattr(dst_part, "_pen_sdf_cache", None) is not None)
                    ):
                        sdf_res_req = 128 if pt_poses_dir >= 25_000_000 else 64
                        sdf_val_wp, sdf_n_i, sdf_lo_wp, sdf_h_wp, sdf_inv_h_wp = _get_pen_sdf_grid_f32(
                            dst_part, mesh_dst_q, tri_n_dst, k, res_f=sdf_res_req
                        )
                    else:
                        sdf_val_wp = st.pose_meta_f32
                        sdf_n_i = 0
                        sdf_lo_wp = wp.vec3f(0.0, 0.0, 0.0)
                        sdf_h_wp = wp.vec3f(1.0, 1.0, 1.0)
                        sdf_inv_h_wp = wp.vec3f(1.0, 1.0, 1.0)

                    # Stage C-0: Seed out_max_pen from 1 real point per coarse cluster so shallow clusters die!
                    if n_coarse_p > 0:
                        wp.launch(
                            k["pen_coarse_seed_f64"],
                            dim=nc * n_coarse_p,
                            inputs=[
                                pc["coarse_fstart"],
                                pc["leaf_start"],
                                wp.int32(n_coarse_p),
                                pts_sorted_f32,
                                pts_confirm_f64,
                                st.pose_ids,
                                mesh_dst_q.id,
                                tri_n_dst,
                                dst_part._wp_verts_f64,
                                dst_part._wp_tris_i32,
                                orig_dst,
                                dst_lof,
                                dst_hif,
                                rdir1,
                                rdir2,
                                rdir3,
                                wp.float32(rnear),
                                wp.float64(bvh_eps_sum),
                                wp.float64(stol),
                                wp.float32(max_r),
                                st.pose_xform_f32,
                                st.pose_xform_f64,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                sdf_val_wp,
                                wp.int32(sdf_n_i),
                                sdf_lo_wp,
                                sdf_h_wp,
                                sdf_inv_h_wp,
                            ],
                            device=dev,
                        )

                    st.ensure_cand_fine_queue(min(nc * n_fine_p, max(262_144, nc * min(n_fine_p, 8192))))
                    st.cand_fine_cnt.zero_()
                    wp.launch(
                        k["pen_coarse_cluster_screen_emit"],
                        dim=nc * n_coarse_p,
                        inputs=[
                            pc["coarse_center"],
                            pc["coarse_half"],
                            pc["coarse_fstart"],
                            pc["coarse_fcount"],
                            wp.int32(n_coarse_p),
                            st.pose_ids,
                            mesh_dst_q.id,
                            tri_n_dst,
                            dst_lof,
                            dst_hif,
                            rdir1,
                            wp.float32(rnear),
                            wp.float32(max_r),
                            st.pose_xform_f32,
                            st.pose_meta_f32,
                            wp.int32(xoff),
                            st.max_pen,
                            wp.float64(stol),
                            wp.float32(dst_part.bvh_eps_mm),
                            wp.int32(st.cand_fine_cap),
                            st.cand_fine_cnt,
                            st.cand_fine_queue,
                            sdf_val_wp,
                            wp.int32(sdf_n_i),
                            sdf_lo_wp,
                            sdf_h_wp,
                            sdf_inv_h_wp,
                        ],
                        device=dev,
                    )
                    n_cand_pen_fine = int(st.cand_fine_cnt.numpy()[0])
                    if n_cand_pen_fine > st.cand_fine_cap:
                        st.ensure_cand_fine_queue(n_cand_pen_fine)
                        st.cand_fine_cnt.zero_()
                        wp.launch(
                            k["pen_coarse_cluster_screen_emit"],
                            dim=nc * n_coarse_p,
                            inputs=[
                                pc["coarse_center"],
                                pc["coarse_half"],
                                pc["coarse_fstart"],
                                pc["coarse_fcount"],
                                wp.int32(n_coarse_p),
                                st.pose_ids,
                                mesh_dst_q.id,
                                tri_n_dst,
                                dst_lof,
                                dst_hif,
                                rdir1,
                                wp.float32(rnear),
                                wp.float32(max_r),
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                wp.float64(stol),
                                wp.float32(dst_part.bvh_eps_mm),
                                wp.int32(st.cand_fine_cap),
                                st.cand_fine_cnt,
                                st.cand_fine_queue,
                                sdf_val_wp,
                                wp.int32(sdf_n_i),
                                sdf_lo_wp,
                                sdf_h_wp,
                                sdf_inv_h_wp,
                            ],
                            device=dev,
                        )
                        n_cand_pen_fine = min(int(st.cand_fine_cnt.numpy()[0]), st.cand_fine_cap)
                    n_act_pen_fine = 0
                    if n_cand_pen_fine > 0:
                        st.ensure_cluster_queue(n_cand_pen_fine)
                        st.cluster_cnt.zero_()
                        wp.launch(
                            k["pen_fine_cluster_screen_emit"],
                            dim=n_cand_pen_fine,
                            inputs=[
                                st.cand_fine_queue,
                                pc["fine_center"],
                                pc["fine_half"],
                                mesh_dst_q.id,
                                tri_n_dst,
                                dst_lof,
                                dst_hif,
                                rdir1,
                                wp.float32(rnear),
                                wp.float32(max_r),
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                wp.float64(stol),
                                wp.float32(dst_part.bvh_eps_mm),
                                wp.int32(st.cluster_cap),
                                st.cluster_cnt,
                                st.cluster_queue,
                                sdf_val_wp,
                                wp.int32(sdf_n_i),
                                sdf_lo_wp,
                                sdf_h_wp,
                                sdf_inv_h_wp,
                            ],
                            device=dev,
                        )
                        n_act_pen_fine = min(int(st.cluster_cnt.numpy()[0]), st.cluster_cap)

                    used_split_sdf = False
                    if n_act_pen_fine > 0 and sdf_n_i > 0 and (n_act_pen_fine * 32) >= 262_144:
                        # 2-pass split screen: Pass 1 (ZERO BVH, ~28 regs) compacts narrowband/inside -> Pass 2 (full warps)
                        st.ensure_fb_queue(min(n_act_pen_fine * 32, max(262_144, min(4_000_000, nc * 8192))))
                        st.fb_cnt.zero_()
                        wp.launch(
                            k["penetration_sdf_filter_split"],
                            dim=n_act_pen_fine * 32,
                            inputs=[
                                st.cluster_queue,
                                pc["leaf_start"],
                                pc["leaf_count"],
                                pts_sorted_f32,
                                dst_lof,
                                dst_hif,
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                wp.float64(stol),
                                wp.float64(bvh_eps_sum),
                                sdf_val_wp,
                                wp.int32(sdf_n_i),
                                sdf_lo_wp,
                                sdf_h_wp,
                                sdf_inv_h_wp,
                                wp.int32(st.fb_cap),
                                st.fb_cnt,
                                st.fb_queue,
                                st.fb_rad,
                            ],
                            device=dev,
                        )
                        n_shell = int(st.fb_cnt.numpy()[0])
                        if n_shell > st.fb_cap and n_shell <= 16_777_216:
                            st.ensure_fb_queue(n_shell)
                            st.fb_cnt.zero_()
                            wp.launch(
                                k["penetration_sdf_filter_split"],
                                dim=n_act_pen_fine * 32,
                                inputs=[
                                    st.cluster_queue,
                                    pc["leaf_start"],
                                    pc["leaf_count"],
                                    pts_sorted_f32,
                                    dst_lof,
                                    dst_hif,
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                    wp.float64(stol),
                                    wp.float64(bvh_eps_sum),
                                    sdf_val_wp,
                                    wp.int32(sdf_n_i),
                                    sdf_lo_wp,
                                    sdf_h_wp,
                                    sdf_inv_h_wp,
                                    wp.int32(st.fb_cap),
                                    st.fb_cnt,
                                    st.fb_queue,
                                    st.fb_rad,
                                ],
                                device=dev,
                            )
                            n_shell = min(int(st.fb_cnt.numpy()[0]), st.fb_cap)
                        if n_shell <= 16_777_216:
                            used_split_sdf = True
                            if n_shell > 0:
                                st.ensure_pair_queue(min(n_shell, max(262_144, min(4_000_000, nc * 4096))))
                                st.pair_cnt.zero_()
                                wp.launch(
                                    k["penetration_shell_resolve_emit"],
                                    dim=n_shell,
                                    inputs=[
                                        st.fb_queue,
                                        st.fb_rad,
                                        pts_sorted_f32,
                                        mesh_dst_q.id,
                                        tri_n_dst,
                                        rdir1,
                                        rdir2,
                                        wp.float32(rnear),
                                        wp.float32(max_r),
                                        st.pose_xform_f32,
                                        st.pose_meta_f32,
                                        wp.int32(xoff),
                                        st.max_pen,
                                        wp.float64(stol),
                                        wp.float64(bvh_eps_sum),
                                        wp.int32(st.pair_cap),
                                        st.pair_cnt,
                                        st.pair_queue,
                                        st.cand_t_ub,
                                    ],
                                    device=dev,
                                )
                                n_cands = int(st.pair_cnt.numpy()[0])
                                if n_cands > st.pair_cap:
                                    if n_cands <= 16_777_216:
                                        st.ensure_pair_queue(n_cands)
                                        st.pair_cnt.zero_()
                                        wp.launch(
                                            k["penetration_shell_resolve_emit"],
                                            dim=n_shell,
                                            inputs=[
                                                st.fb_queue,
                                                st.fb_rad,
                                                pts_sorted_f32,
                                                mesh_dst_q.id,
                                                tri_n_dst,
                                                rdir1,
                                                rdir2,
                                                wp.float32(rnear),
                                                wp.float32(max_r),
                                                st.pose_xform_f32,
                                                st.pose_meta_f32,
                                                wp.int32(xoff),
                                                st.max_pen,
                                                wp.float64(stol),
                                                wp.float64(bvh_eps_sum),
                                                wp.int32(st.pair_cap),
                                                st.pair_cnt,
                                                st.pair_queue,
                                                st.cand_t_ub,
                                            ],
                                            device=dev,
                                        )
                                        n_cands = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                                    else:
                                        used_split_sdf = False

                    if n_act_pen_fine > 0 and not used_split_sdf:
                        st.ensure_pair_queue(max(262_144, min(4_000_000, nc * 8192)))
                        st.pair_cnt.zero_()
                        wp.launch(
                            k["penetration_ray_cluster_screen_emit"],
                            dim=n_act_pen_fine * 32,
                            inputs=[
                                st.cluster_queue,
                                pc["leaf_start"],
                                pc["leaf_count"],
                                pts_sorted_f32,
                                mesh_dst_q.id,
                                tri_n_dst,
                                dst_lof,
                                dst_hif,
                                rdir1,
                                rdir2,
                                wp.float32(rnear),
                                wp.float32(max_r),
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.int32(xoff),
                                st.max_pen,
                                wp.float64(stol),
                                wp.float64(bvh_eps_sum),
                                wp.int32(st.pair_cap),
                                st.pair_cnt,
                                st.pair_queue,
                                st.cand_t_ub,
                                sdf_val_wp,
                                wp.int32(sdf_n_i),
                                sdf_lo_wp,
                                sdf_h_wp,
                                sdf_inv_h_wp,
                            ],
                            device=dev,
                        )
                        n_cands = int(st.pair_cnt.numpy()[0])
                    t_prof = _add_stage_ms(stage_timings, "pen_ray_emit_ms", t_prof, dev)
                    if stage_timings is not None:
                        stage_timings["n_pen_cands"] = stage_timings.get("n_pen_cands", 0.0) + float(n_cands)
                    if (not used_split_sdf) and n_cands > st.pair_cap:
                        if n_cands <= 16_777_216:
                            st.ensure_pair_queue(n_cands)
                            st.pair_cnt.zero_()
                            wp.launch(
                                k["penetration_ray_cluster_screen_emit"],
                                dim=n_act_pen_fine * 32,
                                inputs=[
                                    st.cluster_queue,
                                    pc["leaf_start"],
                                    pc["leaf_count"],
                                    pts_sorted_f32,
                                    mesh_dst_q.id,
                                    tri_n_dst,
                                    dst_lof,
                                    dst_hif,
                                    rdir1,
                                    rdir2,
                                    wp.float32(rnear),
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                    wp.float64(stol),
                                    wp.float64(bvh_eps_sum),
                                    wp.int32(st.pair_cap),
                                    st.pair_cnt,
                                    st.pair_queue,
                                    st.cand_t_ub,
                                    sdf_val_wp,
                                    wp.int32(sdf_n_i),
                                    sdf_lo_wp,
                                    sdf_h_wp,
                                    sdf_inv_h_wp,
                                ],
                                device=dev,
                            )
                            n_cands = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                        else:
                            wp.launch(
                                k["penetration_poses_rigid"],
                                dim=nc * n_pts,
                                inputs=[
                                    src_part._wp_pen_pts_f64,
                                    orig_src,
                                    wp.int32(n_pts),
                                    st.pose_ids,
                                    dst_part._wp_mesh.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_verts_f64,
                                    dst_part._wp_tris_i32,
                                    orig_dst,
                                    dst_lo,
                                    dst_hi,
                                    dst_lof,
                                    dst_hif,
                                    rdir1,
                                    wp.float32(rnear),
                                    fast_flag,
                                    wp.int32(dst_pen_mode),
                                    wp.float64(stol),
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                            t_prof = _add_stage_ms(stage_timings, "pen_confirm_ms", t_prof, dev)
                            return
                else:
                    # Cold single/small-batch fast path: bypass CPU pen cluster build via direct 2-ray screen/emit!
                    pts_confirm_f64 = src_part._wp_pen_pts_f64
                    st.ensure_pair_queue(max(262_144, min(4_000_000, nc * 8192)))
                    st.pair_cnt.zero_()
                    wp.launch(
                        k["penetration_ray_screen_emit"],
                        dim=nc * n_pts,
                        inputs=[
                            pts_confirm_f64,
                            orig_src,
                            wp.int32(n_pts),
                            st.pose_ids,
                            mesh_dst_q.id,
                            dst_part._wp_points_f32,
                            dst_part._wp_tris_i32,
                            orig_dst,
                            dst_lo,
                            dst_hi,
                            dst_lof,
                            dst_hif,
                            rdir1,
                            rdir2,
                            wp.float32(rnear),
                            wp.float32(max_r),
                            st.pose_xform_f32,
                            st.pose_xform_f64,
                            st.pose_meta_f32,
                            wp.int32(xoff),
                            wp.int32(st.pair_cap),
                            st.pair_cnt,
                            st.pair_queue,
                            st.cand_t_ub,
                        ],
                        device=dev,
                    )
                    n_cands = int(st.pair_cnt.numpy()[0])
                    t_prof = _add_stage_ms(stage_timings, "pen_ray_emit_ms", t_prof, dev)
                    if stage_timings is not None:
                        stage_timings["n_pen_cands"] = stage_timings.get("n_pen_cands", 0.0) + float(n_cands)
                    if n_cands > st.pair_cap:
                        if n_cands <= 16_777_216:
                            st.ensure_pair_queue(n_cands)
                            st.pair_cnt.zero_()
                            wp.launch(
                                k["penetration_ray_screen_emit"],
                                dim=nc * n_pts,
                                inputs=[
                                    pts_confirm_f64,
                                    orig_src,
                                    wp.int32(n_pts),
                                    st.pose_ids,
                                    mesh_dst_q.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_tris_i32,
                                    orig_dst,
                                    dst_lo,
                                    dst_hi,
                                    dst_lof,
                                    dst_hif,
                                    rdir1,
                                    rdir2,
                                    wp.float32(rnear),
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    wp.int32(st.pair_cap),
                                    st.pair_cnt,
                                    st.pair_queue,
                                    st.cand_t_ub,
                                ],
                                device=dev,
                            )
                            n_cands = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                        else:
                            wp.launch(
                                k["penetration_poses_rigid"],
                                dim=nc * n_pts,
                                inputs=[
                                    pts_confirm_f64,
                                    orig_src,
                                    wp.int32(n_pts),
                                    st.pose_ids,
                                    dst_part._wp_mesh.id,
                                    dst_part._wp_points_f32,
                                    dst_part._wp_verts_f64,
                                    dst_part._wp_tris_i32,
                                    orig_dst,
                                    dst_lo,
                                    dst_hi,
                                    dst_lof,
                                    dst_hif,
                                    rdir1,
                                    wp.float32(rnear),
                                    fast_flag,
                                    wp.int32(dst_pen_mode),
                                    wp.float64(stol),
                                    wp.float32(max_r),
                                    st.pose_xform_f32,
                                    st.pose_xform_f64,
                                    st.pose_meta_f32,
                                    wp.int32(xoff),
                                    st.max_pen,
                                ],
                                device=dev,
                            )
                            t_prof = _add_stage_ms(stage_timings, "pen_confirm_ms", t_prof, dev)
                            return

                if n_cands > 0:
                    st.ensure_fb_queue(n_cands)
                    st.fb_cnt.zero_()
                    wp.launch(
                        k["penetration_confirm_f64"],
                        dim=n_cands,
                        inputs=[
                            pts_confirm_f64,
                            st.pair_queue,
                            st.cand_t_ub,
                            mesh_dst_q.id,
                            tri_n_dst,
                            dst_part._wp_verts_f64,
                            dst_part._wp_tris_i32,
                            orig_dst,
                            rdir1,
                            rdir2,
                            rdir3,
                            wp.float32(rnear),
                            wp.float64(src_part.bvh_eps_mm + dst_part.bvh_eps_mm),
                            wp.float64(stol),
                            wp.float32(max_r),
                            st.pose_xform_f64,
                            wp.int32(xoff),
                            st.max_pen,
                            wp.int32(st.fb_cap),
                            st.fb_cnt,
                            st.fb_queue,
                            st.fb_dist,
                            st.fb_rad,
                        ],
                        device=dev,
                    )
                    n_fb = int(st.fb_cnt.numpy()[0])
                    if stage_timings is not None:
                        stage_timings["n_pen_fb"] = stage_timings.get("n_pen_fb", 0.0) + float(n_fb)
                    if n_fb > 0:
                        if dev.startswith("cuda"):
                            dst_part._upgrade_bvh_winding_number()
                        else:
                            with _CPU_UPGRADE_LOCK:
                                dst_part._upgrade_bvh_winding_number()
                        wp.launch(
                            k["penetration_winding_fallback_f64"],
                            dim=min(n_fb, st.fb_cap),
                            inputs=[
                                pts_confirm_f64,
                                st.fb_queue,
                                st.fb_dist,
                                st.fb_rad,
                                dst_part._wp_mesh.id,
                                orig_dst,
                                st.pose_xform_f64,
                                wp.int32(xoff),
                                st.max_pen,
                            ],
                            device=dev,
                        )
                t_prof = _add_stage_ms(stage_timings, "pen_confirm_ms", t_prof, dev)

            _run_pen_dir(
                qa, orig_a_wp, n_pen_a, qb, orig_b_wp, b_lo_wp, b_hi_wp,
                b_lof_wp, b_hif_wp, ray_dir_b, ray_dir_b2, ray_dir_b3, ray_near_b, fast_ray_b,
                pen_mode_b, surf_tol_b, max_pen_r_b, 0,
            )
            _run_pen_dir(
                qb, orig_b_wp, n_pen_b, qa, orig_a_wp, a_lo_wp, a_hi_wp,
                a_lof_wp, a_hif_wp, ray_dir_a, ray_dir_a2, ray_dir_a3, ray_near_a, fast_ray_a,
                pen_mode_a, surf_tol_a, max_pen_r_a, 4,
            )
            pen_host = np.asarray(st.max_pen[:n_p].numpy(), dtype=np.float64)
            eps_noise = max(qa.bvh_eps_mm, qb.bvh_eps_mm) * 2.0
            for p in wave_c:
                mp = float(pen_host[p])
                if mp <= eps_noise and exact_d_arr[p] > 1.0e-5:
                    mp = 0.0
                max_pen_arr[p] = mp
                if exact_d_arr[p] <= 1.0e-5 and mp == 0.0:
                    wave_d.append(p)

        # Stage 4b: GPU-native FP64 shallow-penetration refinement for watertight CUDA zero-dist poses
        scale_ab = max(1.0, float(qa.diag_mm), float(qb.diag_mm))
        shallow_box_eps = 1.0e-13 * scale_ab
        shallow_surf_tol = max(1.0e-10, 1.0e-12 * scale_ab)
        if wave_d and dev.startswith("cuda") and wt_a and wt_b:
            shallow_poses = [p for p in wave_d if exact_d_arr[p] <= 1.0e-9]
            if shallow_poses:
                n_pa_s = int(qa._wp_pen_pts_f64.shape[0])
                n_pb_s = int(qb._wp_pen_pts_f64.shape[0])
                safe_eps_a_s = 4.0 * qa.bvh_eps_mm + 1.0e-4
                for p in shallow_poses:
                    R_p = R_q_chunk[p]
                    t_p = t_q_chunk[p]
                    Ri_p = R_inv[p]
                    ti_p = t_inv[p]
                    if n_pa_s > 0:
                        wp.launch(
                            k["shallow_pen_pts_f64"],
                            dim=n_pa_s,
                            inputs=[
                                qa._wp_pen_pts_f64,
                                wp.vec3d(float(R_p[0, 0]), float(R_p[0, 1]), float(R_p[0, 2])),
                                wp.vec3d(float(R_p[1, 0]), float(R_p[1, 1]), float(R_p[1, 2])),
                                wp.vec3d(float(R_p[2, 0]), float(R_p[2, 1]), float(R_p[2, 2])),
                                wp.vec3d(float(t_p[0]), float(t_p[1]), float(t_p[2])),
                                qb._wp_mesh.id,
                                qb._wp_verts_f64,
                                qb._wp_tris_i32,
                                orig_b_wp,
                                b_lo_wp,
                                b_hi_wp,
                                wp.float64(shallow_box_eps),
                                wp.float64(shallow_surf_tol),
                                wp.float64(safe_eps_b),
                                wp.float32(max_pen_r_b),
                                st.max_pen,
                                wp.int32(p),
                            ],
                            device=dev,
                        )
                    if n_pb_s > 0:
                        wp.launch(
                            k["shallow_pen_pts_f64"],
                            dim=n_pb_s,
                            inputs=[
                                qb._wp_pen_pts_f64,
                                wp.vec3d(float(Ri_p[0, 0]), float(Ri_p[0, 1]), float(Ri_p[0, 2])),
                                wp.vec3d(float(Ri_p[1, 0]), float(Ri_p[1, 1]), float(Ri_p[1, 2])),
                                wp.vec3d(float(Ri_p[2, 0]), float(Ri_p[2, 1]), float(Ri_p[2, 2])),
                                wp.vec3d(float(ti_p[0]), float(ti_p[1]), float(ti_p[2])),
                                qa._wp_mesh.id,
                                qa._wp_verts_f64,
                                qa._wp_tris_i32,
                                orig_a_wp,
                                a_lo_wp,
                                a_hi_wp,
                                wp.float64(shallow_box_eps),
                                wp.float64(shallow_surf_tol),
                                wp.float64(safe_eps_a_s),
                                wp.float32(max_pen_r_a),
                                st.max_pen,
                                wp.int32(p),
                            ],
                            device=dev,
                        )
                sh_host = np.asarray(st.max_pen[:n_p].numpy(), dtype=np.float64)
                solved_sh: set[int] = set()
                for p in shallow_poses:
                    mp_s = float(sh_host[p])
                    if mp_s > 0.0:
                        max_pen_arr[p] = mp_s
                        solved_sh.add(p)
                if solved_sh:
                    wave_d = [p for p in wave_d if p not in solved_sh]

        # Stage 5: Wave D strict interior crossing (only when exact_d <= 1e-5 and max_pen == 0)
        if wave_d:
            nd = len(wave_d)
            cross_plane_tol = wp.float64(shallow_surf_tol if (dev.startswith("cuda") and wt_a and wt_b) else 1.0e-5)
            wp.copy(
                st.pose_ids[:nd],
                wp.array(np.asarray(wave_d, dtype=np.int32), dtype=wp.int32, device="cpu"),
            )
            if use_tri_clusters:
                ca = _get_part_tri_clusters_f32(qa)
                tri_n_b_cross, _, _ = _get_part_tri_frames_f32(qb)
                n_coarse_a = int(ca["n_coarse"])
                n_fine_a = int(ca["n_fine"])
                st.ensure_cand_fine_queue(nd * n_fine_a)
                st.cand_fine_cnt.zero_()
                wp.launch(
                    k["cross_coarse_screen_emit"],
                    dim=nd * n_coarse_a,
                    inputs=[
                        ca["coarse_center"],
                        ca["coarse_half"],
                        ca["coarse_fstart"],
                        ca["coarse_fcount"],
                        wp.int32(n_coarse_a),
                        st.pose_ids,
                        mesh_b_q.id,
                        b_lof_wp,
                        b_hif_wp,
                        st.pose_xform_f32,
                        st.pose_meta_f32,
                        wp.float32(safe_eps_b),
                        wp.int32(st.cand_fine_cap),
                        st.cand_fine_cnt,
                        st.cand_fine_queue,
                    ],
                    device=dev,
                )
                n_cand_cross = min(int(st.cand_fine_cnt.numpy()[0]), st.cand_fine_cap)
                n_act_cross = 0
                if n_cand_cross > 0:
                    st.ensure_cluster_queue(n_cand_cross)
                    st.cluster_cnt.zero_()
                    wp.launch(
                        k["cross_fine_screen_emit"],
                        dim=n_cand_cross,
                        inputs=[
                            st.cand_fine_queue,
                            ca["fine_center"],
                            ca["fine_half"],
                            mesh_b_q.id,
                            b_lof_wp,
                            b_hif_wp,
                            st.pose_xform_f32,
                            st.pose_meta_f32,
                            wp.float32(safe_eps_b),
                            wp.int32(st.cluster_cap),
                            st.cluster_cnt,
                            st.cluster_queue,
                        ],
                        device=dev,
                    )
                    n_act_cross = min(int(st.cluster_cnt.numpy()[0]), st.cluster_cap)
                if n_act_cross > 0:
                    st.ensure_pair_queue(max(262_144, nd * 16_384))
                    st.pair_cnt.zero_()
                    wp.launch(
                        k["cross_pair_emit"],
                        dim=n_act_cross * _TRI_FINE_LEAF,
                        inputs=[
                            st.cluster_queue,
                            ca["leaf_start"],
                            ca["leaf_count"],
                            qa._wp_points_f32,
                            ca["sorted_tris"],
                            ca["sorted_tri_n"],
                            mesh_b_q.id,
                            qb._wp_points_f32,
                            qb._wp_tris_i32,
                            tri_n_b_cross,
                            b_lof_wp,
                            b_hif_wp,
                            st.pose_xform_f32,
                            st.pose_meta_f32,
                            wp.float32(safe_eps_b),
                            st.has_cross,
                            wp.int32(st.pair_cap),
                            st.pair_cnt,
                            st.pair_queue,
                        ],
                        device=dev,
                    )
                    n_cross_pairs = int(st.pair_cnt.numpy()[0])
                    if n_cross_pairs > st.pair_cap and n_cross_pairs <= 16_777_216:
                        st.ensure_pair_queue(n_cross_pairs)
                        st.pair_cnt.zero_()
                        wp.launch(
                            k["cross_pair_emit"],
                            dim=n_act_cross * _TRI_FINE_LEAF,
                            inputs=[
                                st.cluster_queue,
                                ca["leaf_start"],
                                ca["leaf_count"],
                                qa._wp_points_f32,
                                ca["sorted_tris"],
                                ca["sorted_tri_n"],
                                mesh_b_q.id,
                                qb._wp_points_f32,
                                qb._wp_tris_i32,
                                tri_n_b_cross,
                                b_lof_wp,
                                b_hif_wp,
                                st.pose_xform_f32,
                                st.pose_meta_f32,
                                wp.float32(safe_eps_b),
                                st.has_cross,
                                wp.int32(st.pair_cap),
                                st.pair_cnt,
                                st.pair_queue,
                            ],
                            device=dev,
                        )
                        n_cross_pairs = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                    if n_cross_pairs > 0 and n_cross_pairs <= st.pair_cap:
                        sign_a_wp = wp.float64(_part_outward_sign_gpu(qa, wt_a))
                        sign_b_wp = wp.float64(_part_outward_sign_gpu(qb, wt_b))
                        dst_wt_b_wp = wp.int32(1 if wt_b else 0)
                        wp.launch(
                            k["strict_interior_crossing_pairs"],
                            dim=n_cross_pairs,
                            inputs=[
                                st.pair_queue,
                                qa._wp_verts_f64,
                                ca["sorted_tris"],
                                mesh_b_q.id,
                                qb._wp_verts_f64,
                                qb._wp_tris_i32,
                                orig_b_wp,
                                b_lo_wp,
                                b_hi_wp,
                                wp.float64(safe_eps_b),
                                cross_plane_tol,
                                wp.float32(max(qa.diag_mm, qb.diag_mm) + 2.0),
                                sign_a_wp,
                                sign_b_wp,
                                dst_wt_b_wp,
                                st.pose_xform_f64,
                                st.has_cross,
                            ],
                            device=dev,
                        )
                    elif n_cross_pairs > st.pair_cap:
                        sign_a_wp = wp.float64(_part_outward_sign_gpu(qa, wt_a))
                        sign_b_wp = wp.float64(_part_outward_sign_gpu(qb, wt_b))
                        dst_wt_b_wp = wp.int32(1 if wt_b else 0)
                        wp.launch(
                            k["strict_interior_crossing_clusters"],
                            dim=n_act_cross * _TRI_FINE_LEAF,
                            inputs=[
                                st.cluster_queue,
                                ca["leaf_start"],
                                ca["leaf_count"],
                                qa._wp_verts_f64,
                                ca["sorted_tris"],
                                mesh_b_q.id,
                                qb._wp_verts_f64,
                                qb._wp_tris_i32,
                                orig_b_wp,
                                b_lo_wp,
                                b_hi_wp,
                                wp.float64(safe_eps_b),
                                cross_plane_tol,
                                wp.float32(max(qa.diag_mm, qb.diag_mm) + 2.0),
                                sign_a_wp,
                                sign_b_wp,
                                dst_wt_b_wp,
                                st.pose_xform_f64,
                                st.has_cross,
                            ],
                            device=dev,
                        )
            else:
                sign_a_wp = wp.float64(_part_outward_sign_gpu(qa, wt_a))
                sign_b_wp = wp.float64(_part_outward_sign_gpu(qb, wt_b))
                dst_wt_b_wp = wp.int32(1 if wt_b else 0)
                wp.launch(
                    k["strict_interior_crossing_poses_rigid"],
                    dim=nd * n_ta,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        wp.int32(n_ta),
                        st.pose_ids,
                        mesh_b_q.id,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        orig_b_wp,
                        b_lo_wp,
                        b_hi_wp,
                        wp.float64(safe_eps_b),
                        cross_plane_tol,
                        wp.float32(max(qa.diag_mm, qb.diag_mm) + 2.0),
                        sign_a_wp,
                        sign_b_wp,
                        dst_wt_b_wp,
                        st.pose_xform_f64,
                        wp.int32(0),
                        st.has_cross,
                    ],
                    device=dev,
                )
            need_rev_cross = (wt_a and not wt_b) or (not wt_a and not wt_b) or (
                dev.startswith("cuda") and wt_a and wt_b and any(exact_d_arr[p] <= 1.0e-9 for p in wave_d)
            )
            if need_rev_cross:
                # Preserve symmetry when a watertight solid pierces an open sheet along
                # shared triangle/subdivision edges, when two open sheets cross along a seam,
                # or for watertight zero-distance boundary-edge witnesses on CUDA.
                n_tb_rev = int(qb.n_bvh_tris)
                safe_eps_a = max(4.0 * qa.bvh_eps_mm, 1.0e-4)
                sign_a_wp = wp.float64(_part_outward_sign_gpu(qa, wt_a))
                sign_b_wp = wp.float64(_part_outward_sign_gpu(qb, wt_b))
                a_lo_rev_wp = wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2]))
                a_hi_rev_wp = wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2]))
                wp.launch(
                    k["strict_interior_crossing_poses_rigid"],
                    dim=nd * n_tb_rev,
                    inputs=[
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        wp.int32(n_tb_rev),
                        st.pose_ids,
                        mesh_a_q.id,
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        orig_a_wp,
                        a_lo_rev_wp,
                        a_hi_rev_wp,
                        wp.float64(safe_eps_a),
                        cross_plane_tol,
                        wp.float32(max(qa.diag_mm, qb.diag_mm) + 2.0),
                        sign_b_wp,
                        sign_a_wp,
                        wp.int32(1 if wt_a else 0),
                        st.pose_xform_f64,
                        wp.int32(4),
                        st.has_cross,
                    ],
                    device=dev,
                )
            t_prof = _add_stage_ms(stage_timings, "cross_ms", t_prof, dev)
            cross_host = np.asarray(st.has_cross[:n_p].numpy(), dtype=np.int32)
            for p in wave_d:
                has_cross_arr[p] = int(cross_host[p]) > 0

    return exact_d_arr, max_pen_arr, min_lb_arr, min_ub_arr, active_arr, has_cross_arr

def _pair_distance_gpu_impl(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a: np.ndarray,
    transform_a: np.ndarray | Sequence[Sequence[float]] | None = None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None = None,
    check_penetration: bool,
    max_dist_mm: float | None,
    exact: bool,
    lb_shortcut_ratio: float = 0.0,
    stage_timings: dict[str, float] | None = None,
) -> PairDistanceResult:
    t0 = time.perf_counter()
    max_dist_mm = _validate_max_dist_mm(max_dist_mm)
    R_ab, t_ab = _relative_rigid_rt(
        transform_a,
        transform_b,
        offset_a,
        max_coord_a_mm=_part_max_coord_mm(part_a),
        max_coord_b_mm=_part_max_coord_mm(part_b),
    )
    R_ba = np.ascontiguousarray(R_ab.T, dtype=np.float64)
    t_ba = np.ascontiguousarray(-(R_ba @ t_ab), dtype=np.float64)

    lo_a_b, hi_a_b = _transformed_aabb_rt(part_a.aabb_min_mm, part_a.aabb_max_mm, R_ab, t_ab)
    lo_b_a, hi_b_a = _transformed_aabb_rt(part_b.aabb_min_mm, part_b.aabb_max_mm, R_ba, t_ba)
    gap_in_b = _aabb_gap_f64(lo_a_b, hi_a_b, part_b.aabb_min_mm, part_b.aabb_max_mm)
    gap_in_a = _aabb_gap_f64(lo_b_a, hi_b_a, part_a.aabb_min_mm, part_a.aabb_max_mm)
    aabb_gap = max(gap_in_b, gap_in_a)

    min_ov_b = float(np.min(np.minimum(hi_a_b, part_b.aabb_max_mm) - np.maximum(lo_a_b, part_b.aabb_min_mm)))
    min_ov_a = float(np.min(np.minimum(hi_b_a, part_a.aabb_max_mm) - np.maximum(lo_b_a, part_a.aabb_min_mm)))
    both_wt = (bool(part_a.watertight) and bool(part_b.watertight)) if check_penetration else True
    pos_aabb_ov = (min_ov_b > 0.0) and (min_ov_a > 0.0)
    if both_wt:
        has_interior_aabb_overlap = pos_aabb_ov
    else:
        has_interior_aabb_overlap = (min_ov_b >= -1.0e-7) and (min_ov_a >= -1.0e-7)

    if max_dist_mm is not None and aabb_gap > max(0.0, float(max_dist_mm)) + 1.0e-12:
        return PairDistanceResult(
            min_distance_mm=aabb_gap,
            max_penetration_mm=0.0,
            signed_clearance_mm=aabb_gap,
            lower_bound_mm=aabb_gap,
            upper_bound_mm=float(
                np.linalg.norm(
                    np.maximum(np.abs(hi_a_b - part_b.aabb_min_mm), np.abs(part_b.aabb_max_mm - lo_a_b))
                )
            ),
            n_bvh_active_tris=0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            has_strict_crossing=False,
        )

    if part_a.n_bvh_tris <= part_b.n_bvh_tris:
        qa, qb, R_q, t_q = part_a, part_b, R_ab, t_ab
    else:
        qa, qb, R_q, t_q = part_b, part_a, R_ba, t_ba

    use_gpu = (
        qa.device != "numpy"
        and qb.device != "numpy"
        and qa.device == qb.device
        and warp_available()
        and wp is not None
    )

    if not use_gpu:
        ta_raw, bvh_a_raw = qa._get_cpu_bvh()
        tb, bvh_b = qb._get_cpu_bvh()
        cpu_md = (
            (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
            if max_dist_mm is not None
            else None
        )
        rot_arg = None if np.array_equal(R_q, _EYE3_F64) else R_q
        d_min, active = _cpu_dual_bvh_distance(
            ta_raw, bvh_a_raw, tb, bvh_b, offset_a=t_q, rot_a=rot_arg, max_dist=cpu_md
        )
        d_min = max(aabb_gap, d_min)
        max_pen = 0.0
        has_strict_cross = False
        if check_penetration and has_interior_aabb_overlap:
            max_pen = _cpu_penetration_depth(qa, qb, t_q, rot=rot_arg, min_dist_hint=d_min)
            if d_min <= 1.0e-5 and max_pen == 0.0:
                has_strict_cross = _cpu_strict_interior_crossing(qa, qb, t_q, rot=rot_arg)
            if max_pen <= max(qa.bvh_eps_mm, qb.bvh_eps_mm) * 2.0 and d_min > 1.0e-5:
                max_pen = 0.0
            if d_min <= 1.0e-9 and max_pen == 0.0:
                sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(qa, qb, t_q, rot=rot_arg)
                if sh_pen > 0.0:
                    max_pen = sh_pen
                if sh_cross:
                    has_strict_cross = True
            if has_strict_cross and max_pen == 0.0:
                max_pen = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q, rot=rot_arg)
        signed = -max_pen if max_pen > 0.0 else d_min
        ub_cpu = float("inf") if (cpu_md is not None and d_min >= cpu_md - 1.0e-12) else d_min
        return PairDistanceResult(
            min_distance_mm=d_min,
            max_penetration_mm=max_pen,
            signed_clearance_mm=signed,
            lower_bound_mm=d_min,
            upper_bound_mm=ub_cpu,
            n_bvh_active_tris=active,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            has_strict_crossing=has_strict_cross,
        )

    ex_d, mp, lb, ub, act, cross = _run_poses_gpu_chunk(
        qa,
        qb,
        R_q[None, :, :],
        t_q[None, :],
        np.array([aabb_gap], dtype=np.float64),
        np.array([has_interior_aabb_overlap], dtype=bool),
        check_penetration=check_penetration,
        max_dist_mm=max_dist_mm,
        exact=exact,
        lb_shortcut_ratio=lb_shortcut_ratio,
        stage_timings=stage_timings,
    )
    d_val = float(ex_d[0])
    mp_val = float(mp[0])
    hc_val = bool(cross[0])
    if (
        check_penetration
        and has_interior_aabb_overlap
        and d_val <= 1.0e-9
        and mp_val == 0.0
        and not (qa.device.startswith("cuda") and bool(qa.watertight) and bool(qb.watertight))
    ):
        rot_arg_s = None if np.array_equal(R_q, _EYE3_F64) else R_q
        sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(qa, qb, t_q, rot=rot_arg_s)
        if sh_pen > 0.0:
            mp_val = sh_pen
        if sh_cross:
            hc_val = True
    if check_penetration and hc_val and mp_val == 0.0:
        rot_arg_c = None if np.array_equal(R_q, _EYE3_F64) else R_q
        mp_val = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q, rot=rot_arg_c)
    signed = -mp_val if mp_val > 0.0 else d_val
    return PairDistanceResult(
        min_distance_mm=d_val,
        max_penetration_mm=mp_val,
        signed_clearance_mm=signed,
        lower_bound_mm=float(lb[0]),
        upper_bound_mm=float(ub[0]),
        n_bvh_active_tris=int(act[0]),
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
        has_strict_crossing=hc_val,
    )


def _cpu_penetration_depth(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    delta: np.ndarray,
    *,
    rot: np.ndarray | None = None,
    min_dist_hint: float | None = None,
) -> float:
    """CPU fallback inside-depth check using the exact same Wave-B/Wave-C semantics as GPU."""
    ta, bvh_a = qa._get_cpu_bvh()
    tb, bvh_b = qb._get_cpu_bvh()
    max_pen = 0.0
    box_eps = 1.0e-7
    surf_tol_b = max(4.0 * qb.bvh_eps_mm, 1.0e-5)
    surf_tol_a = max(4.0 * qa.bvh_eps_mm, 1.0e-5)
    is_id = rot is None or np.array_equal(rot, _EYE3_F64)
    if not is_id:
        r_inv = np.ascontiguousarray(rot.T, dtype=np.float64)
        t_inv = -(r_inv @ delta)

    wt_a = bool(qa.watertight)
    wt_b = bool(qb.watertight)

    # Wave B fast-path: disjoint watertight closed surfaces can ONLY penetrate via full
    # component containment (Jordan-Brouwer theorem), so testing 1 rep vertex per shell suffices!
    if min_dist_hint is not None and min_dist_hint > 1.0e-4 and wt_a and wt_b:
        any_contained = False
        ra = qa._rep_verts_mm
        if ra.shape[0] > 0:
            ra_b = (ra + delta[None, :]) if is_id else (ra @ rot.T + delta[None, :])
            in_b = np.all(
                (ra_b > qb.aabb_min_mm + box_eps) & (ra_b < qb.aabb_max_mm - box_eps),
                axis=1,
            )
            if np.any(in_b) and np.any(_cpu_point_in_mesh_parity(ra_b[in_b], tb, bvh_b)):
                any_contained = True
        if not any_contained:
            rb = qb._rep_verts_mm
            if rb.shape[0] > 0:
                rb_a = (rb - delta[None, :]) if is_id else (rb @ r_inv.T + t_inv[None, :])
                in_a = np.all(
                    (rb_a > qa.aabb_min_mm + box_eps) & (rb_a < qa.aabb_max_mm - box_eps),
                    axis=1,
                )
                if np.any(in_a) and np.any(_cpu_point_in_mesh_parity(rb_a[in_a], ta, bvh_a)):
                    any_contained = True
        if not any_contained:
            return 0.0

    # Wave C: A points in B (ray-parity for closed watertight solid, GWN |w|>0.5 for open shell)
    pts_a = (qa._pen_pts_mm + delta[None, :]) if is_id else (qa._pen_pts_mm @ rot.T + delta[None, :])
    in_box_b = np.all(
        (pts_a > qb.aabb_min_mm + box_eps) & (pts_a < qb.aabb_max_mm - box_eps),
        axis=1,
    )
    if np.any(in_box_b):
        pa_c = pts_a[in_box_b]
        ins_b = (
            _cpu_point_in_mesh_parity(pa_c, tb, bvh_b)
            if wt_b
            else _cpu_point_in_mesh_winding_number(pa_c, tb, bvh_b, abs_threshold=0.5)
        )
        if np.any(ins_b):
            d_b = _cpu_points_to_mesh_dist(pa_c[ins_b], tb, bvh_b)
            deep = d_b[d_b > surf_tol_b]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    # B points in A (ray-parity for closed watertight solid, GWN |w|>0.5 for open shell)
    pts_b = (qb._pen_pts_mm - delta[None, :]) if is_id else (qb._pen_pts_mm @ r_inv.T + t_inv[None, :])
    in_box_a = np.all(
        (pts_b > qa.aabb_min_mm + box_eps) & (pts_b < qa.aabb_max_mm - box_eps),
        axis=1,
    )
    if np.any(in_box_a):
        pb_c = pts_b[in_box_a]
        ins_a = (
            _cpu_point_in_mesh_parity(pb_c, ta, bvh_a)
            if wt_a
            else _cpu_point_in_mesh_winding_number(pb_c, ta, bvh_a, abs_threshold=0.5)
        )
        if np.any(ins_a):
            d_a = _cpu_points_to_mesh_dist(pb_c[ins_a], ta, bvh_a)
            deep = d_a[d_a > surf_tol_a]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    return max_pen


def _seg_strictly_pierces_tri_cpu(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    plane_tol: float = 1.0e-5,
) -> tuple[int, np.ndarray | None]:
    """Return `(2, hit)` for strict interior pierce, `(1, hit)` for boundary pierce, `(0, None)` else."""
    e1 = v1 - v0
    e2 = v2 - v0
    n_raw = np.cross(e1, e2)
    n_len2 = float(np.dot(n_raw, n_raw))
    if n_len2 <= 1.0e-30:
        return 0, None
    n_unit = n_raw / math.sqrt(n_len2)
    h0 = float(np.dot(p0 - v0, n_unit))
    h1 = float(np.dot(p1 - v0, n_unit))
    if not ((h0 > plane_tol and h1 < -plane_tol) or (h0 < -plane_tol and h1 > plane_tol)):
        return 0, None
    t = h0 / (h0 - h1)
    hit = p0 + t * (p1 - p0)
    ap = hit - v0
    d00 = float(np.dot(e1, e1))
    d01 = float(np.dot(e1, e2))
    d11 = float(np.dot(e2, e2))
    d20 = float(np.dot(ap, e1))
    d21 = float(np.dot(ap, e2))
    det = d00 * d11 - d01 * d01
    if det <= 1.0e-26 * (d00 * d11 + 1.0e-30):
        return 0, None
    inv_d = 1.0 / det
    u = (d11 * d20 - d01 * d21) * inv_d
    v = (d00 * d21 - d01 * d20) * inv_d
    if u > 1.0e-6 and v > 1.0e-6 and (u + v) < (1.0 - 1.0e-6):
        return 2, hit
    if u >= -1.0e-9 and v >= -1.0e-9 and (u + v) <= (1.0 + 1.0e-9):
        seg = p1 - p0
        d_seg = seg / max(float(np.linalg.norm(seg)), 1.0e-15)
        step = min(1.0e-3, 0.25 * min(abs(h0), abs(h1)))
        if float(np.dot(d_seg, n_unit)) > 0.0:
            d_seg = -d_seg
        return 1, hit + d_seg * step
    return 0, None


def _cpu_strict_interior_crossing(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    delta: np.ndarray,
    *,
    rot: np.ndarray | None = None,
    plane_tol: float = 1.0e-5,
    witness_tol: float = 1.0e-5,
) -> bool:
    """Vectorized CPU parity match for GPU `_strict_interior_crossing_kernel` using dual-BVH overlap."""
    # If exactly one part is watertight, orient it as destination `qb` so boundary-edge
    # probes into the closed solid are symmetric regardless of triangle count ordering.
    if bool(qa.watertight) and not bool(qb.watertight):
        is_id_swap = rot is None or np.array_equal(rot, _EYE3_F64)
        if is_id_swap:
            rot_inv = None
            delta_inv = -delta
        else:
            rot_inv = np.ascontiguousarray(rot.T, dtype=np.float64)
            delta_inv = np.ascontiguousarray(-(rot_inv @ delta), dtype=np.float64)
        qa, qb, delta, rot = qb, qa, delta_inv, rot_inv
    ta_raw, bvh_a = qa._get_cpu_bvh()
    tb, bvh_b = qb._get_cpu_bvh()
    is_id = rot is None or np.array_equal(rot, _EYE3_F64)
    rot_arg = None if is_id else rot
    pad = max(4.0 * qb.bvh_eps_mm, 1.0e-4) + 1.0e-4

    ia_ov, ib_ov = _cpu_find_overlapping_tri_pairs(
        bvh_a, bvh_b, offset_a=delta, rot_a=rot_arg, pad=pad
    )
    if ia_ov.size == 0:
        return False

    u_ia, inv_ia = np.unique(ia_ov, return_inverse=True)
    u_ib, inv_ib = np.unique(ib_ov, return_inverse=True)
    ta_u = (
        (ta_raw[u_ia] + delta[None, None, :])
        if is_id
        else (ta_raw[u_ia] @ rot.T + delta[None, None, :])
    )
    tb_u = tb[u_ib]

    wt_a = bool(qa.watertight)
    wt_b = bool(qb.watertight)
    sign_a = _part_outward_sign(qa, wt_a)
    sign_b = _part_outward_sign(qb, wt_b)

    ea1 = ta_u[:, 1] - ta_u[:, 0]
    ea2 = ta_u[:, 2] - ta_u[:, 0]
    na_raw = _cross3_np(ea1, ea2)
    na_len2 = _dot3_np(na_raw, na_raw)
    na_ok = na_len2 > 1.0e-30
    na_len = np.sqrt(np.where(na_ok, na_len2, 1.0))
    na_unit = np.where(na_ok[:, None], (na_raw / na_len[:, None]) * sign_a, 0.0)
    ca_u = (ta_u[:, 0] + ta_u[:, 1] + ta_u[:, 2]) * (1.0 / 3.0)

    eb1 = tb_u[:, 1] - tb_u[:, 0]
    eb2 = tb_u[:, 2] - tb_u[:, 0]
    nb_raw = _cross3_np(eb1, eb2)
    nb_len2 = _dot3_np(nb_raw, nb_raw)
    nb_ok = nb_len2 > 1.0e-30
    nb_len = np.sqrt(np.where(nb_ok, nb_len2, 1.0))
    nb_unit = np.where(nb_ok[:, None], (nb_raw / nb_len[:, None]) * sign_b, 0.0)

    db00 = _dot3_np(eb1, eb1)
    db01 = _dot3_np(eb1, eb2)
    db11 = _dot3_np(eb2, eb2)
    det_b = db00 * db11 - db01 * db01
    nb_det_ok = nb_ok & (det_b > 1.0e-26 * (db00 * db11 + 1.0e-30))
    inv_db = np.where(nb_det_ok, 1.0 / np.where(nb_det_ok, det_b, 1.0), 0.0)

    da00 = _dot3_np(ea1, ea1)
    da01 = _dot3_np(ea1, ea2)
    da11 = _dot3_np(ea2, ea2)
    det_a = da00 * da11 - da01 * da01
    na_det_ok = na_ok & (det_a > 1.0e-26 * (da00 * da11 + 1.0e-30))
    inv_da = np.where(na_det_ok, 1.0 / np.where(na_det_ok, det_a, 1.0), 0.0)

    probe_chunks: list[np.ndarray] = []
    probe_chunks_a: list[np.ndarray] = []

    a0_p = ta_u[inv_ia, 0]
    a1_p = ta_u[inv_ia, 1]
    a2_p = ta_u[inv_ia, 2]
    b0_p = tb_u[inv_ib, 0]
    b1_p = tb_u[inv_ib, 1]
    b2_p = tb_u[inv_ib, 2]
    nb_p = nb_unit[inv_ib]
    nb_ok_p = nb_det_ok[inv_ib]
    na_p = na_unit[inv_ia]
    na_ok_p = na_det_ok[inv_ia]

    # Pass 0: Exact FP64 Möller transverse interior triangle-triangle crossing
    # (catches open or closed surfaces crossing along shared/diagonal edges!)
    if _tri_tri_strict_cross_np(
        a0_p, a1_p, a2_p, b0_p, b1_p, b2_p, na_p, nb_p, na_ok[inv_ia], nb_ok[inv_ib], plane_tol=plane_tol
    ):
        return True

    def _open_seam_straddles(
        hits_arr: np.ndarray,
        n_src_arr: np.ndarray,
        dst_tris_u: np.ndarray,
        dst_lo_u: np.ndarray,
        dst_hi_u: np.ndarray,
    ) -> bool:
        """Return True iff open destination triangles touching `hit` extend strictly to both sides of `n_src`."""
        for h_pt, n_s in zip(hits_arr, n_src_arr):
            if float(np.dot(n_s, n_s)) <= 1.0e-20:
                continue
            near_m = (
                (dst_lo_u[:, 0] <= h_pt[0] + 1.0e-4)
                & (dst_hi_u[:, 0] >= h_pt[0] - 1.0e-4)
                & (dst_lo_u[:, 1] <= h_pt[1] + 1.0e-4)
                & (dst_hi_u[:, 1] >= h_pt[1] - 1.0e-4)
                & (dst_lo_u[:, 2] <= h_pt[2] + 1.0e-4)
                & (dst_hi_u[:, 2] >= h_pt[2] - 1.0e-4)
            )
            if not np.any(near_m):
                continue
            cand_t = dst_tris_u[near_m]
            d2 = _pt_tri_dist_sq_np(np.broadcast_to(h_pt, (cand_t.shape[0], 3)), cand_t)
            touch = cand_t[d2 <= 1.0e-10]
            if touch.shape[0] == 0:
                continue
            rel_v = touch.reshape(-1, 3) - h_pt[None, :]
            hs = rel_v @ n_s
            if float(np.min(hs)) < -plane_tol and float(np.max(hs)) > plane_tol:
                return True
        return False

    tb_lo_u = np.minimum(np.minimum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2]) if not wt_b else None
    tb_hi_u = np.maximum(np.maximum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2]) if not wt_b else None
    ta_lo_u = np.minimum(np.minimum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2]) if not wt_a else None
    ta_hi_u = np.maximum(np.maximum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2]) if not wt_a else None

    # Pass 1: A's 3 edges straddling B's plane (vectorized; skips 99.9% of flush-contact pairs)
    ha0 = _dot3_np(a0_p - b0_p, nb_p)
    ha1 = _dot3_np(a1_p - b0_p, nb_p)
    ha2 = _dot3_np(a2_p - b0_p, nb_p)
    for p0_a, p1_a, h0_a, h1_a in (
        (a0_p, a1_p, ha0, ha1),
        (a1_p, a2_p, ha1, ha2),
        (a2_p, a0_p, ha2, ha0),
    ):
        straddle = nb_ok_p & (
            ((h0_a > plane_tol) & (h1_a < -plane_tol))
            | ((h0_a < -plane_tol) & (h1_a > plane_tol))
        )
        if not np.any(straddle):
            continue
        idx = np.flatnonzero(straddle)
        ub = inv_ib[idx]
        ua = inv_ia[idx]
        h0s = h0_a[idx]
        h1s = h1_a[idx]
        p0s = p0_a[idx]
        p1s = p1_a[idx]
        t_p = h0s / (h0s - h1s)
        hit = p0s + t_p[:, None] * (p1s - p0s)
        ap = hit - tb_u[ub, 0]
        d20 = _dot3_np(ap, eb1[ub])
        d21 = _dot3_np(ap, eb2[ub])
        u = (db11[ub] * d20 - db01[ub] * d21) * inv_db[ub]
        v = (db00[ub] * d21 - db01[ub] * d20) * inv_db[ub]
        if np.any((u > 1.0e-6) & (v > 1.0e-6) & ((u + v) < (1.0 - 1.0e-6))):
            return True
        bnd = (u >= -1.0e-9) & (v >= -1.0e-9) & ((u + v) <= (1.0 + 1.0e-9))
        if np.any(bnd):
            if wt_b:
                seg = p1s[bnd] - p0s[bnd]
                seg_len = np.maximum(np.linalg.norm(seg, axis=1), 1.0e-15)
                d_edge = seg / seg_len[:, None]
                nb_b = nb_unit[ub[bnd]]
                d_in = np.where((_dot3_np(d_edge, nb_b) > 0.0)[:, None], -d_edge, d_edge)
                step = np.minimum(
                    1.0e-3,
                    0.25 * np.minimum(np.abs(h0s[bnd]), np.abs(h1s[bnd])),
                )
                witness = hit[bnd] + d_in * step[:, None]
                ua_b = ua[bnd]
                to_c = ca_u[ua_b] - witness
                to_c = to_c - d_edge * _dot3_np(to_c, d_edge)[:, None]
                to_c_len = np.linalg.norm(to_c, axis=1)
                c_off = np.where(
                    (to_c_len > 1.0e-12)[:, None],
                    (to_c / np.maximum(to_c_len, 1.0e-12)[:, None])
                    * np.minimum(1.0e-3, 0.25 * to_c_len)[:, None],
                    0.0,
                )
                if wt_a:
                    probe_chunks.append(witness + c_off - na_unit[ua_b] * np.minimum(1.0e-3, step)[:, None])
                else:
                    probe_chunks.append(witness + c_off)
            else:
                assert tb_lo_u is not None and tb_hi_u is not None
                if _open_seam_straddles(hit[bnd], na_unit[ua[bnd]], tb_u, tb_lo_u, tb_hi_u):
                    return True

    # Pass 2: B's 3 edges straddling A's plane
    hb0 = _dot3_np(b0_p - a0_p, na_p)
    hb1 = _dot3_np(b1_p - a0_p, na_p)
    hb2 = _dot3_np(b2_p - a0_p, na_p)
    for p0_b, p1_b, h0_b, h1_b in (
        (b0_p, b1_p, hb0, hb1),
        (b1_p, b2_p, hb1, hb2),
        (b2_p, b0_p, hb2, hb0),
    ):
        straddle = na_ok_p & (
            ((h0_b > plane_tol) & (h1_b < -plane_tol))
            | ((h0_b < -plane_tol) & (h1_b > plane_tol))
        )
        if not np.any(straddle):
            continue
        idx = np.flatnonzero(straddle)
        ua = inv_ia[idx]
        ub = inv_ib[idx]
        h0s = h0_b[idx]
        h1s = h1_b[idx]
        p0s = p0_b[idx]
        p1s = p1_b[idx]
        t_p = h0s / (h0s - h1s)
        hit = p0s + t_p[:, None] * (p1s - p0s)
        ap = hit - ta_u[ua, 0]
        d20 = _dot3_np(ap, ea1[ua])
        d21 = _dot3_np(ap, ea2[ua])
        u = (da11[ua] * d20 - da01[ua] * d21) * inv_da[ua]
        v = (da00[ua] * d21 - da01[ua] * d20) * inv_da[ua]
        if np.any((u > 1.0e-6) & (v > 1.0e-6) & ((u + v) < (1.0 - 1.0e-6))):
            return True
        bnd = (u >= -1.0e-9) & (v >= -1.0e-9) & ((u + v) <= (1.0 + 1.0e-9))
        if np.any(bnd):
            if wt_a:
                seg = p1s[bnd] - p0s[bnd]
                seg_len = np.maximum(np.linalg.norm(seg, axis=1), 1.0e-15)
                d_edge = seg / seg_len[:, None]
                na_a = na_unit[ua[bnd]]
                d_in = np.where((_dot3_np(d_edge, na_a) > 0.0)[:, None], -d_edge, d_edge)
                step = np.minimum(
                    1.0e-3,
                    0.25 * np.minimum(np.abs(h0s[bnd]), np.abs(h1s[bnd])),
                )
                witness = hit[bnd] + d_in * step[:, None]
                ub_b = ub[bnd]
                cb_u_b = (tb_u[ub_b, 0] + tb_u[ub_b, 1] + tb_u[ub_b, 2]) * (1.0 / 3.0)
                to_c = cb_u_b - witness
                to_c = to_c - d_edge * _dot3_np(to_c, d_edge)[:, None]
                to_c_len = np.linalg.norm(to_c, axis=1)
                c_off = np.where(
                    (to_c_len > 1.0e-12)[:, None],
                    (to_c / np.maximum(to_c_len, 1.0e-12)[:, None])
                    * np.minimum(1.0e-3, 0.25 * to_c_len)[:, None],
                    0.0,
                )
                if wt_b:
                    probe_chunks_a.append(witness + c_off - nb_unit[ub_b] * np.minimum(1.0e-3, step)[:, None])
                else:
                    probe_chunks_a.append(witness + c_off)
            else:
                assert ta_lo_u is not None and ta_hi_u is not None
                if _open_seam_straddles(hit[bnd], nb_unit[ub[bnd]], ta_u, ta_lo_u, ta_hi_u):
                    return True

    # Pass 2b: Open-surface shared-seam crossing via S^1 ray alternation (handles
    # meshes whose triangulation/subdivision places shared seam edges along the crossing line).
    if (not wt_a or not wt_b) and _open_seam_alternating_cross_np(
        ta_u, tb_u, inv_ia, inv_ib, na_unit, nb_unit, na_ok, nb_ok, plane_tol=plane_tol
    ):
        return True

    # Pass 3: Coplanar same-orientation faces (closed solids only; skip open sheets)
    if wt_a and wt_b:
        cop = (
            na_ok[inv_ia]
            & nb_ok[inv_ib]
            & (_dot3_np(na_p, nb_p) > 0.999)
            & (np.abs(_dot3_np(ca_u[inv_ia] - b0_p, nb_p)) < 1.0e-4)
        )
        if np.any(cop):
            u_cop = np.unique(inv_ia[cop])
            probe_chunks.append(ca_u[u_cop] - na_unit[u_cop] * 1.0e-3)

    if wt_b and probe_chunks:
        pts_p = np.ascontiguousarray(np.concatenate(probe_chunks, axis=0), dtype=np.float64)
        ins_mask = _cpu_point_in_mesh_parity(pts_p, tb, bvh_b)
        if np.any(ins_mask):
            d_ins = _cpu_points_to_mesh_dist(pts_p[ins_mask], tb, bvh_b)
            if np.any(d_ins > witness_tol):
                return True
    if wt_a and probe_chunks_a:
        pts_pa = np.ascontiguousarray(np.concatenate(probe_chunks_a, axis=0), dtype=np.float64)
        if is_id:
            pts_pa_a = pts_pa - delta[None, :]
        else:
            pts_pa_a = (pts_pa - delta[None, :]) @ rot
        ins_mask_a = _cpu_point_in_mesh_parity(pts_pa_a, ta_raw, bvh_a)
        if np.any(ins_mask_a):
            d_ins_a = _cpu_points_to_mesh_dist(pts_pa_a[ins_mask_a], ta_raw, bvh_a)
            if np.any(d_ins_a > witness_tol):
                return True
    return False


def _cpu_shallow_penetration_refine_fp64(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    delta: np.ndarray,
    *,
    rot: np.ndarray | None = None,
) -> tuple[float, bool]:
    """Exact FP64 shallow-overlap detector for touching parts with overlapping AABBs."""
    wt_a = bool(qa.watertight)
    wt_b = bool(qb.watertight)
    scale = max(1.0, float(qa.diag_mm), float(qb.diag_mm))
    box_eps = 1.0e-13 * scale
    surf_tol = max(1.0e-10, 1.0e-12 * scale)
    ta, bvh_a = qa._get_cpu_bvh()
    tb, bvh_b = qb._get_cpu_bvh()
    is_id = rot is None or np.array_equal(rot, _EYE3_F64)
    if not is_id:
        r_inv = np.ascontiguousarray(rot.T, dtype=np.float64)
        t_inv = -(r_inv @ delta)

    max_pen = 0.0
    pts_a = (qa._pen_pts_mm + delta[None, :]) if is_id else (qa._pen_pts_mm @ rot.T + delta[None, :])
    in_box_b = np.all(
        (pts_a > qb.aabb_min_mm + box_eps) & (pts_a < qb.aabb_max_mm - box_eps),
        axis=1,
    )
    if np.any(in_box_b):
        pa_c = pts_a[in_box_b]
        ins_b = (
            _cpu_point_in_mesh_parity(pa_c, tb, bvh_b)
            if wt_b
            else _cpu_point_in_mesh_winding_number(pa_c, tb, bvh_b, abs_threshold=0.5)
        )
        if np.any(ins_b):
            d_b = _cpu_points_to_mesh_dist(pa_c[ins_b], tb, bvh_b)
            deep = d_b[d_b > surf_tol]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    pts_b = (qb._pen_pts_mm - delta[None, :]) if is_id else (qb._pen_pts_mm @ r_inv.T + t_inv[None, :])
    in_box_a = np.all(
        (pts_b > qa.aabb_min_mm + box_eps) & (pts_b < qa.aabb_max_mm - box_eps),
        axis=1,
    )
    if np.any(in_box_a):
        pb_c = pts_b[in_box_a]
        ins_a = (
            _cpu_point_in_mesh_parity(pb_c, ta, bvh_a)
            if wt_a
            else _cpu_point_in_mesh_winding_number(pb_c, ta, bvh_a, abs_threshold=0.5)
        )
        if np.any(ins_a):
            d_a = _cpu_points_to_mesh_dist(pb_c[ins_a], ta, bvh_a)
            deep = d_a[d_a > surf_tol]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    if max_pen > 0.0:
        return max_pen, False
    has_cross = _cpu_strict_interior_crossing(
        qa, qb, delta, rot=rot, plane_tol=surf_tol, witness_tol=surf_tol
    )
    return 0.0, has_cross


def _cpu_crossing_penetration_depth_fp64(
    qa: GpuBvhPart,
    qb: GpuBvhPart,
    delta: np.ndarray,
    *,
    rot: np.ndarray | None = None,
    min_floor_mm: float = 1.0e-9,
    allow_open_straddle: bool = True,
) -> float:
    """Derive a genuine positive FP64 penetration depth when crossing/overlap is detected with 0 vertex depth."""
    wt_a = bool(qa.watertight)
    wt_b = bool(qb.watertight)
    ta_raw, bvh_a = qa._get_cpu_bvh()
    tb, bvh_b = qb._get_cpu_bvh()
    is_id = rot is None or np.array_equal(rot, _EYE3_F64)
    R_q = _EYE3_F64 if is_id else np.ascontiguousarray(rot, dtype=np.float64)
    rot_arg = None if is_id else R_q
    if not is_id:
        r_inv = np.ascontiguousarray(R_q.T, dtype=np.float64)
        t_inv = -(r_inv @ delta)

    lo_a_b, hi_a_b = _transformed_aabb_rt(qa.aabb_min_mm, qa.aabb_max_mm, R_q, delta)
    ov_lo = np.maximum(lo_a_b, qb.aabb_min_mm)
    ov_hi = np.minimum(hi_a_b, qb.aabb_max_mm)
    ov_span = np.maximum(0.0, ov_hi - ov_lo)
    ov_diag = float(np.linalg.norm(ov_span))
    scale = max(1.0, float(qa.diag_mm), float(qb.diag_mm))
    surf_tol = max(1.0e-10, 1.0e-12 * scale)
    box_eps = 1.0e-12 * scale

    def _in_b(pts_b: np.ndarray) -> np.ndarray:
        in_box = np.all(
            (pts_b > qb.aabb_min_mm + box_eps) & (pts_b < qb.aabb_max_mm - box_eps),
            axis=1,
        )
        out = np.zeros(pts_b.shape[0], dtype=bool)
        if np.any(in_box):
            sub = pts_b[in_box]
            out[in_box] = (
                _cpu_point_in_mesh_parity(sub, tb, bvh_b)
                if wt_b
                else _cpu_point_in_mesh_winding_number(sub, tb, bvh_b, abs_threshold=0.5)
            )
        return out

    def _to_a(pts_b: np.ndarray) -> np.ndarray:
        return (pts_b - delta[None, :]) if is_id else (pts_b @ r_inv.T + t_inv[None, :])

    def _in_a_from_b(pts_b: np.ndarray) -> np.ndarray:
        pts_a = _to_a(pts_b)
        in_box = np.all(
            (pts_a > qa.aabb_min_mm + box_eps) & (pts_a < qa.aabb_max_mm - box_eps),
            axis=1,
        )
        out = np.zeros(pts_a.shape[0], dtype=bool)
        if np.any(in_box):
            sub = pts_a[in_box]
            out[in_box] = (
                _cpu_point_in_mesh_parity(sub, ta_raw, bvh_a)
                if wt_a
                else _cpu_point_in_mesh_winding_number(sub, ta_raw, bvh_a, abs_threshold=0.5)
            )
        return out

    # 1. Candidate points inside the overlapping AABB (3x3x3 interior grid + center)
    cand_both_chunks: list[np.ndarray] = []
    if np.all(ov_hi > ov_lo):
        axes_g = [
            np.array([ov_lo[k] + f * ov_span[k] for f in (0.25, 0.5, 0.75)], dtype=np.float64)
            for k in range(3)
        ]
        gx, gy, gz = np.meshgrid(axes_g[0], axes_g[1], axes_g[2], indexing="ij")
        cand_both_chunks.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))

    # 2. Overlapping triangle pairs: edge-pierce hits, interior segment midpoints, and straddle depth
    pad = max(4.0 * qb.bvh_eps_mm, 1.0e-4) + 1.0e-4
    ia_ov, ib_ov = _cpu_find_overlapping_tri_pairs(
        bvh_a, bvh_b, offset_a=delta, rot_a=rot_arg, pad=pad
    )
    on_a_chunks: list[np.ndarray] = []
    on_b_chunks: list[np.ndarray] = []
    straddle_depth = 0.0

    if ia_ov.size > 0:
        u_ia, inv_ia = np.unique(ia_ov, return_inverse=True)
        u_ib, inv_ib = np.unique(ib_ov, return_inverse=True)
        ta_u = (
            (ta_raw[u_ia] + delta[None, None, :])
            if is_id
            else (ta_raw[u_ia] @ R_q.T + delta[None, None, :])
        )
        tb_u = tb[u_ib]
        sign_a = _part_outward_sign(qa, wt_a)
        sign_b = _part_outward_sign(qb, wt_b)

        ea1 = ta_u[:, 1] - ta_u[:, 0]
        ea2 = ta_u[:, 2] - ta_u[:, 0]
        na_raw = _cross3_np(ea1, ea2)
        na_len2 = _dot3_np(na_raw, na_raw)
        na_ok = na_len2 > 1.0e-30
        na_unit = np.where(na_ok[:, None], (na_raw / np.sqrt(np.where(na_ok, na_len2, 1.0))[:, None]) * sign_a, 0.0)

        eb1 = tb_u[:, 1] - tb_u[:, 0]
        eb2 = tb_u[:, 2] - tb_u[:, 0]
        nb_raw = _cross3_np(eb1, eb2)
        nb_len2 = _dot3_np(nb_raw, nb_raw)
        nb_ok = nb_len2 > 1.0e-30
        nb_unit = np.where(nb_ok[:, None], (nb_raw / np.sqrt(np.where(nb_ok, nb_len2, 1.0))[:, None]) * sign_b, 0.0)

        db00, db01, db11 = _dot3_np(eb1, eb1), _dot3_np(eb1, eb2), _dot3_np(eb2, eb2)
        det_b = db00 * db11 - db01 * db01
        nb_det_ok = nb_ok & (det_b > 1.0e-26 * (db00 * db11 + 1.0e-30))
        inv_db = np.where(nb_det_ok, 1.0 / np.where(nb_det_ok, det_b, 1.0), 0.0)

        da00, da01, da11 = _dot3_np(ea1, ea1), _dot3_np(ea1, ea2), _dot3_np(ea2, ea2)
        det_a = da00 * da11 - da01 * da01
        na_det_ok = na_ok & (det_a > 1.0e-26 * (da00 * da11 + 1.0e-30))
        inv_da = np.where(na_det_ok, 1.0 / np.where(na_det_ok, det_a, 1.0), 0.0)

        a0_p, a1_p, a2_p = ta_u[inv_ia, 0], ta_u[inv_ia, 1], ta_u[inv_ia, 2]
        b0_p, b1_p, b2_p = tb_u[inv_ib, 0], tb_u[inv_ib, 1], tb_u[inv_ib, 2]
        na_p, nb_p = na_unit[inv_ia], nb_unit[inv_ib]
        hit_pts_all: list[np.ndarray] = []
        hit_dirs_all: list[np.ndarray] = []

        # Collect A edges piercing B (grouped by (tri_a_u, edge_slot) for interior segment midpoints)
        edge_hits_a: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
        ha0, ha1, ha2 = _dot3_np(a0_p - b0_p, nb_p), _dot3_np(a1_p - b0_p, nb_p), _dot3_np(a2_p - b0_p, nb_p)
        for e_slot, (p0_a, p1_a, h0_a, h1_a) in enumerate((
            (a0_p, a1_p, ha0, ha1),
            (a1_p, a2_p, ha1, ha2),
            (a2_p, a0_p, ha2, ha0),
        )):
            strad = nb_det_ok[inv_ib] & (((h0_a > surf_tol) & (h1_a < -surf_tol)) | ((h0_a < -surf_tol) & (h1_a > surf_tol)))
            if not np.any(strad):
                continue
            idx = np.flatnonzero(strad)
            ub = inv_ib[idx]
            ua = inv_ia[idx]
            h0s, h1s = h0_a[idx], h1_a[idx]
            t_p = h0s / (h0s - h1s)
            hit = p0_a[idx] + t_p[:, None] * (p1_a[idx] - p0_a[idx])
            ap = hit - tb_u[ub, 0]
            d20, d21 = _dot3_np(ap, eb1[ub]), _dot3_np(ap, eb2[ub])
            u = (db11[ub] * d20 - db01[ub] * d21) * inv_db[ub]
            v = (db00[ub] * d21 - db01[ub] * d20) * inv_db[ub]
            in_t = (u >= -1.0e-7) & (v >= -1.0e-7) & ((u + v) <= 1.0 + 1.0e-7)
            if np.any(in_t):
                h_sel = hit[in_t]
                t_sel = t_p[in_t]
                ua_sel = ua[in_t]
                ub_sel = ub[in_t]
                h0_sel, h1_sel = h0s[in_t], h1s[in_t]
                straddle_depth = max(straddle_depth, float(np.max(np.minimum(np.abs(h0_sel), np.abs(h1_sel)))))
                if len(hit_pts_all) < 16:
                    hit_pts_all.append(h_sel[:64])
                    hit_dirs_all.append(-(na_unit[ua_sel[:64]] + nb_unit[ub_sel[:64]]))
                for k_i in range(min(int(h_sel.shape[0]), 256)):
                    key = (int(ua_sel[k_i]), e_slot)
                    edge_hits_a.setdefault(key, []).append((float(t_sel[k_i]), h_sel[k_i]))

        for hits_e in edge_hits_a.values():
            if len(hits_e) >= 2:
                hits_e.sort(key=lambda x: x[0])
                mids = [
                    0.5 * (hits_e[k][1] + hits_e[k + 1][1])
                    for k in range(len(hits_e) - 1)
                    if (hits_e[k + 1][0] - hits_e[k][0]) > 1.0e-9
                ]
                if mids:
                    on_a_chunks.append(np.asarray(mids, dtype=np.float64))

        # Collect B edges piercing A
        edge_hits_b: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
        hb0, hb1, hb2 = _dot3_np(b0_p - a0_p, na_p), _dot3_np(b1_p - a0_p, na_p), _dot3_np(b2_p - a0_p, na_p)
        for e_slot, (p0_b, p1_b, h0_b, h1_b) in enumerate((
            (b0_p, b1_p, hb0, hb1),
            (b1_p, b2_p, hb1, hb2),
            (b2_p, b0_p, hb2, hb0),
        )):
            strad = na_det_ok[inv_ia] & (((h0_b > surf_tol) & (h1_b < -surf_tol)) | ((h0_b < -surf_tol) & (h1_b > surf_tol)))
            if not np.any(strad):
                continue
            idx = np.flatnonzero(strad)
            ua = inv_ia[idx]
            ub = inv_ib[idx]
            h0s, h1s = h0_b[idx], h1_b[idx]
            t_p = h0s / (h0s - h1s)
            hit = p0_b[idx] + t_p[:, None] * (p1_b[idx] - p0_b[idx])
            ap = hit - ta_u[ua, 0]
            d20, d21 = _dot3_np(ap, ea1[ua]), _dot3_np(ap, ea2[ua])
            u = (da11[ua] * d20 - da01[ua] * d21) * inv_da[ua]
            v = (da00[ua] * d21 - da01[ua] * d20) * inv_da[ua]
            in_t = (u >= -1.0e-7) & (v >= -1.0e-7) & ((u + v) <= 1.0 + 1.0e-7)
            if np.any(in_t):
                h_sel = hit[in_t]
                t_sel = t_p[in_t]
                ua_sel = ua[in_t]
                ub_sel = ub[in_t]
                h0_sel, h1_sel = h0s[in_t], h1s[in_t]
                straddle_depth = max(straddle_depth, float(np.max(np.minimum(np.abs(h0_sel), np.abs(h1_sel)))))
                if len(hit_pts_all) < 32:
                    hit_pts_all.append(h_sel[:64])
                    hit_dirs_all.append(-(na_unit[ua_sel[:64]] + nb_unit[ub_sel[:64]]))
                for k_i in range(min(int(h_sel.shape[0]), 256)):
                    key = (int(ub_sel[k_i]), e_slot)
                    edge_hits_b.setdefault(key, []).append((float(t_sel[k_i]), h_sel[k_i]))

        for hits_e in edge_hits_b.values():
            if len(hits_e) >= 2:
                hits_e.sort(key=lambda x: x[0])
                mids = [
                    0.5 * (hits_e[k][1] + hits_e[k + 1][1])
                    for k in range(len(hits_e) - 1)
                    if (hits_e[k + 1][0] - hits_e[k][0]) > 1.0e-9
                ]
                if mids:
                    on_b_chunks.append(np.asarray(mids, dtype=np.float64))

        if hit_pts_all:
            hp_cat = np.concatenate(hit_pts_all, axis=0)
            hd_cat = np.concatenate(hit_dirs_all, axis=0)
            cand_both_chunks.append(np.mean(hp_cat, axis=0, keepdims=True))
            hd_norm = np.linalg.norm(hd_cat, axis=1)
            ok_d = hd_norm > 1.0e-6
            if np.any(ok_d) and ov_diag > 0.0:
                hp_u = hp_cat[ok_d][:64]
                hd_u = hd_cat[ok_d][:64] / hd_norm[ok_d][:64, None]
                for frac in (1.0e-4, 1.0e-3, 1.0e-2, 0.1):
                    cand_both_chunks.append(hp_u + hd_u * (frac * ov_diag))

    max_pen = 0.0
    if cand_both_chunks:
        c_all = np.ascontiguousarray(np.concatenate(cand_both_chunks, axis=0), dtype=np.float64)
        m_b = _in_b(c_all)
        if np.any(m_b):
            c_in_b = c_all[m_b]
            m_a = _in_a_from_b(c_in_b)
            if np.any(m_a):
                p_both = c_in_b[m_a]
                d_b = _cpu_points_to_mesh_dist(p_both, tb, bvh_b)
                d_a = _cpu_points_to_mesh_dist(_to_a(p_both), ta_raw, bvh_a)
                d_best = np.maximum(d_a, d_b)
                deep = d_best[d_best > surf_tol]
                if deep.size > 0:
                    max_pen = max(max_pen, float(np.max(deep)))

    if on_a_chunks:
        pa_m = np.ascontiguousarray(np.concatenate(on_a_chunks, axis=0), dtype=np.float64)
        m_in_b = _in_b(pa_m)
        if np.any(m_in_b):
            d_b = _cpu_points_to_mesh_dist(pa_m[m_in_b], tb, bvh_b)
            deep = d_b[d_b > surf_tol]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    if on_b_chunks:
        pb_m = np.ascontiguousarray(np.concatenate(on_b_chunks, axis=0), dtype=np.float64)
        m_in_a = _in_a_from_b(pb_m)
        if np.any(m_in_a):
            d_a = _cpu_points_to_mesh_dist(_to_a(pb_m[m_in_a]), ta_raw, bvh_a)
            deep = d_a[d_a > surf_tol]
            if deep.size > 0:
                max_pen = max(max_pen, float(np.max(deep)))

    if max_pen > 0.0:
        return max_pen
    if allow_open_straddle and straddle_depth > surf_tol:
        return straddle_depth
    return max(float(min_floor_mm), 1.0e-9) if min_floor_mm > 0.0 else 0.0


def _part_curved_tri_mask(part: GpuBvhPart) -> np.ndarray:
    """Return cached `bool[n_tris]` mask marking triangles incident to a smooth curved dihedral edge."""
    key = (int(getattr(part, "_geom_version", 0)), int(part.n_tris))
    cached = getattr(part, "_curved_tri_mask_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with part._cache_lock:
        cached = getattr(part, "_curved_tri_mask_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        n_t = int(part.n_tris)
        mask = np.zeros(n_t, dtype=bool)
        if n_t >= 2:
            tris = part.tris
            verts = part.verts_mm
            v0 = verts[tris[:, 0]]
            v1 = verts[tris[:, 1]]
            v2 = verts[tris[:, 2]]
            n_raw = _cross3_np(v1 - v0, v2 - v0)
            n_len = np.sqrt(_dot3_np(n_raw, n_raw))
            n_ok = n_len > 1.0e-15
            n_unit = np.where(n_ok[:, None], n_raw / np.where(n_ok, n_len, 1.0)[:, None], 0.0)

            e0 = tris[:, [0, 1]]
            e1 = tris[:, [1, 2]]
            e2 = tris[:, [2, 0]]
            edges = np.vstack([e0, e1, e2])
            t_ids = np.tile(np.arange(n_t, dtype=np.int32), 3)
            u_min = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
            u_max = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
            n_v = max(1, int(verts.shape[0]))
            keys = u_min * n_v + u_max
            order = np.argsort(keys, kind="mergesort")
            sk = keys[order]
            st = t_ids[order]
            same = sk[:-1] == sk[1:]
            if np.any(same):
                t1 = st[:-1][same]
                t2 = st[1:][same]
                valid_pair = n_ok[t1] & n_ok[t2] & (t1 != t2)
                if np.any(valid_pair):
                    t1v = t1[valid_pair]
                    t2v = t2[valid_pair]
                    cos_a = _dot3_np(n_unit[t1v], n_unit[t2v])
                    # Smooth curvature: strictly non-coplanar (> ~0.25 deg) and not a sharp CAD crease (<= 60 deg)
                    curved_e = (cos_a >= 0.5) & (cos_a < 0.99999)
                    if np.any(curved_e):
                        mask[t1v[curved_e]] = True
                        mask[t2v[curved_e]] = True
        setattr(part, "_curved_tri_mask_cache", (key, mask))
        return mask


def _overlap_volume_and_area_mm(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    transform_a: np.ndarray | Sequence[Sequence[float]] | None = None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> tuple[float, float]:
    """Return exact `(volume_mm3, surface_area_mm2)` of `part_a & part_b` via `manifold3d`, or `(nan, nan)`."""
    off = _as_offset3_f64(offset_a_mm, name="offset_a_mm")
    R_ab, t_ab = _relative_rigid_rt(
        transform_a,
        transform_b,
        off,
        max_coord_a_mm=_part_max_coord_mm(part_a),
        max_coord_b_mm=_part_max_coord_mm(part_b),
    )
    if part_a.n_tris == 0 or part_b.n_tris == 0:
        return 0.0, 0.0
    is_pure_trans = np.array_equal(R_ab, _EYE3_F64)
    m3d = _lazy_manifold3d()
    orig_a_in_b = (part_a.origin_mm + t_ab) if is_pure_trans else (R_ab @ part_a.origin_mm + t_ab)
    common = 0.5 * (orig_a_in_b + part_b.origin_mm)
    ma_w, mb_w = _build_boolean_manifold_pair(
        m3d, part_a, part_b, R_ab, t_ab, is_pure_trans, common, orig_a_in_b
    )

    if (
        ma_w.status() != m3d.Error.NoError
        or mb_w.status() != m3d.Error.NoError
        or ma_w.is_empty()
        or mb_w.is_empty()
    ):
        return float("nan"), float("nan")
    inter = ma_w ^ mb_w
    if inter.status() != m3d.Error.NoError:
        return float("nan"), float("nan")
    if bool(inter.is_empty()):
        return 0.0, 0.0
    vol = float(inter.volume())
    area = float(inter.surface_area())
    if not (math.isfinite(vol) and math.isfinite(area)):
        return float("nan"), float("nan")
    return vol, area


def _is_chord_tangent_exempt(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    max_penetration_mm: float,
    chord_penetration_guard: bool,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    transform_a: np.ndarray | Sequence[Sequence[float]] | None = None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None = None,
    overlap_mm3: float | None = None,
    overlap_tol_mm3: float = 1.0e-3,
    use_boolean_thickness: bool = True,
) -> bool:
    """Return True iff interference is provably a curved-surface STEP chord-sag sliver within chord_tol.

    Rejects:
    - Flat-on-flat planar face interferences (zero smooth curvature in the contact zone).
    - Through-penetrations (e.g. a pin piercing a plate where interior segment depth > chord_tol).
    - Solid overlaps whose effective lens thickness `2 * V / S` exceeds `chord_tol`.
    """
    if not chord_penetration_guard:
        return False
    chord_tol = 0.5 * (float(part_a.chord_deflection_mm) + float(part_b.chord_deflection_mm))
    if chord_tol <= 0.0 or not (0.0 < float(max_penetration_mm) <= chord_tol):
        return False

    off = _as_offset3_f64(offset_a_mm, name="offset_a_mm")
    R_ab, t_ab = _relative_rigid_rt(
        transform_a,
        transform_b,
        off,
        max_coord_a_mm=_part_max_coord_mm(part_a),
        max_coord_b_mm=_part_max_coord_mm(part_b),
    )
    R_ba = np.ascontiguousarray(R_ab.T, dtype=np.float64)
    t_ba = np.ascontiguousarray(-(R_ba @ t_ab), dtype=np.float64)
    lo_a_b, hi_a_b = _transformed_aabb_rt(part_a.aabb_min_mm, part_a.aabb_max_mm, R_ab, t_ab)
    lo_b_a, hi_b_a = _transformed_aabb_rt(part_b.aabb_min_mm, part_b.aabb_max_mm, R_ba, t_ba)
    pad = chord_tol + 1.0e-3
    ov_lo_b = np.maximum(lo_a_b, part_b.aabb_min_mm) - pad
    ov_hi_b = np.minimum(hi_a_b, part_b.aabb_max_mm) + pad
    ov_lo_a = np.maximum(lo_b_a, part_a.aabb_min_mm) - pad
    ov_hi_a = np.minimum(hi_b_a, part_a.aabb_max_mm) + pad

    # 1. Require genuine curved facets in the contact region of at least one part
    has_curved_contact = False
    for p_cur, ov_lo_c, ov_hi_c in ((part_b, ov_lo_b, ov_hi_b), (part_a, ov_lo_a, ov_hi_a)):
        cmask = _part_curved_tri_mask(p_cur)
        if not np.any(cmask):
            continue
        ctris = p_cur.tris[cmask]
        cv = p_cur.verts_mm[ctris]
        t_lo = np.min(cv, axis=1)
        t_hi = np.max(cv, axis=1)
        if np.any(np.all((t_hi >= ov_lo_c[None, :]) & (t_lo <= ov_hi_c[None, :]), axis=1)):
            has_curved_contact = True
            break
    if not has_curved_contact:
        return False

    # 2. Check edge-piercing / interior overlap probes so through-penetrations cannot masquerade as grazing sag
    is_id = np.array_equal(R_ab, _EYE3_F64)
    rot_arg = None if is_id else R_ab
    deep_cross = _cpu_crossing_penetration_depth_fp64(
        part_a,
        part_b,
        t_ab,
        rot=rot_arg,
        min_floor_mm=0.0,
        allow_open_straddle=not (bool(part_a.watertight) and bool(part_b.watertight)),
    )
    if deep_cross > chord_tol + 1.0e-6:
        return False

    # 3. Verify exact boolean overlap mean thickness 2 * V / S <= chord_tol when manifold3d is available
    if (
        use_boolean_thickness
        and bool(part_a.watertight)
        and bool(part_b.watertight)
        and (overlap_mm3 is None or overlap_mm3 > overlap_tol_mm3)
    ):
        try:
            vol, area = _overlap_volume_and_area_mm(
                part_a,
                part_b,
                offset_a_mm=off,
                transform_a=transform_a,
                transform_b=transform_b,
            )
        except Exception:
            vol, area = float("nan"), float("nan")
        if math.isfinite(vol) and math.isfinite(area) and vol > overlap_tol_mm3:
            eff_thickness = (2.0 * vol) / max(area, 1.0e-30)
            if eff_thickness > chord_tol + 1.0e-6:
                return False

    return True


def pair_distance_gpu(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    offset_a_mm: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    transform_a: np.ndarray | Sequence[Sequence[float]] | None = None,
    transform_b: np.ndarray | Sequence[Sequence[float]] | None = None,
    check_penetration: bool = True,
    max_dist_mm: float | None = None,
    exact: bool = True,
    compute_overlap_volume: bool = False,
    device: str | None = None,
) -> PairDistanceResult:
    """Compute exact FP64 minimum distance & penetration depth between two `GpuBvhPart` solids."""
    if device is not None or not isinstance(part_a, GpuBvhPart):
        part_a = _coerce_part(part_a, default_name="part_a", device=device)
    if device is not None or not isinstance(part_b, GpuBvhPart):
        part_b = _coerce_part(part_b, default_name="part_b", device=device)
    off = _as_offset3_f64(offset_a_mm, name="offset_a_mm")
    res = _pair_distance_gpu_impl(
        part_a,
        part_b,
        offset_a=off,
        transform_a=transform_a,
        transform_b=transform_b,
        check_penetration=check_penetration,
        max_dist_mm=max_dist_mm,
        exact=exact,
        lb_shortcut_ratio=0.0 if exact else 0.5,
    )
    if not compute_overlap_volume:
        return res
    ov = 0.0
    need_bool = res.max_penetration_mm > 0.0 or res.has_strict_crossing
    if not need_bool and res.min_distance_mm <= 1.0e-9 and part_a.watertight and part_b.watertight:
        R_ab, t_ab = _relative_rigid_rt(
            transform_a,
            transform_b,
            off,
            max_coord_a_mm=_part_max_coord_mm(part_a),
            max_coord_b_mm=_part_max_coord_mm(part_b),
        )
        lo_a_b, hi_a_b = _transformed_aabb_rt(part_a.aabb_min_mm, part_a.aabb_max_mm, R_ab, t_ab)
        min_ov_b = float(np.min(np.minimum(hi_a_b, part_b.aabb_max_mm) - np.maximum(lo_a_b, part_b.aabb_min_mm)))
        if min_ov_b > 0.0:
            need_bool = True
    has_cross_out = res.has_strict_crossing
    mp_out = res.max_penetration_mm
    signed_out = res.signed_clearance_mm
    if need_bool:
        ov = overlap_volume_mm3(
            part_a,
            part_b,
            offset_a_mm=off,
            transform_a=transform_a,
            transform_b=transform_b,
        )
        if math.isfinite(ov) and ov > 0.0 and mp_out == 0.0:
            has_cross_out = True
            R_ab_v, t_ab_v = _relative_rigid_rt(
                transform_a,
                transform_b,
                off,
                max_coord_a_mm=_part_max_coord_mm(part_a),
                max_coord_b_mm=_part_max_coord_mm(part_b),
            )
            rot_v = None if np.array_equal(R_ab_v, _EYE3_F64) else R_ab_v
            mp_out = _cpu_crossing_penetration_depth_fp64(part_a, part_b, t_ab_v, rot=rot_v)
            signed_out = -mp_out
    return PairDistanceResult(
        min_distance_mm=res.min_distance_mm,
        max_penetration_mm=mp_out,
        signed_clearance_mm=signed_out,
        lower_bound_mm=res.lower_bound_mm,
        upper_bound_mm=res.upper_bound_mm,
        n_bvh_active_tris=res.n_bvh_active_tris,
        wall_ms=res.wall_ms,
        has_strict_crossing=has_cross_out,
        overlap_mm3=ov,
    )


check_pair_distance = pair_distance_gpu


_ZERO_OFFSET_F64 = np.zeros(3, dtype=np.float64)
_ZERO_OFFSET_F64.setflags(write=False)


def _get_part_vert_max_edge_f32(part: GpuBvhPart) -> Any:
    """Lazily compute & cache per-BVH-vertex max incident edge length (FP32, rounded up)."""
    n_v = int(part._wp_verts_f64.shape[0])
    n_t = int(part.n_bvh_tris)
    key = (int(getattr(part, "_geom_version", 0)), n_v, n_t, str(part.device))
    cached = getattr(part, "_vert_max_edge_f32_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with part._cache_lock:
        cached = getattr(part, "_vert_max_edge_f32_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        dev = part.device
        out_arr = wp.zeros(max(1, n_v), dtype=wp.float32, device=dev)
        if n_t > 0 and n_v > 0:
            k = _get_warp_kernels()
            _ensure_warp_module_loaded(k["compute_vert_max_edge_f32"], dev)
            wp.launch(
                k["compute_vert_max_edge_f32"],
                dim=n_t,
                inputs=[part._wp_verts_f64, part._wp_tris_i32, out_arr],
                device=dev,
            )
        setattr(part, "_vert_max_edge_f32_cache", (key, out_arr))
        return out_arr


@dataclass(slots=True)
class _BatchPairItem:
    orig_idx: int
    part_a: GpuBvhPart
    part_b: GpuBvhPart
    offset_a: np.ndarray
    qa: GpuBvhPart
    qb: GpuBvhPart
    delta: np.ndarray
    aabb_gap: float
    has_interior_aabb_overlap: bool
    pos_aabb_ov: bool
    scene_diag_f32: float
    safe_eps_b: float
    max_pen_r: float
    surf_tol_a: float
    surf_tol_b: float


class _BatchGpuState:
    """Per-device reusable buffers and concurrent CUDA stream pool for batched pair queries."""

    def __init__(self, device: str) -> None:
        self.device: str = device
        self.lock: threading.RLock = threading.RLock()
        self.is_cuda: bool = str(device).startswith("cuda")
        self.capacity: int = 0
        self.bounds_flat: Any = None
        self.active_cnt: Any = None
        self.act_b_cnt: Any = None
        self.max_pen: Any = None
        self.has_cross: Any = None
        self.streams: list[Any] = []
        self.done_events: list[Any] = []
        self.init_event: Any = None
        # Reusable packed geometry & Pythagorean scratch buffers (with persistent part slab cache)
        self.pack_v_cap: int = 0
        self.pack_verts_f64: Any = None
        self.pack_pts_f32: Any = None
        self.pack_vmax_f32: Any = None
        self.pack_t_cap: int = 0
        self.pack_tris_i32: Any = None
        self.slab_v_used: int = 0
        self.slab_t_used: int = 0
        self.slab_map: dict[int, tuple[Any, int, int, int, int, int, int, int]] = {}
        self.vlb_a_cap: int = 0
        self.vert_lb_a: Any = None
        self.vlb_b_cap: int = 0
        self.vert_lb_b: Any = None
        self.tflag_a_cap: int = 0
        self.tri_flag_a: Any = None
        self.tflag_b_cap: int = 0
        self.tri_flag_b: Any = None
        self.comp_a_cap: int = 0
        self.comp_a_tri: Any = None
        self.comp_a_sph: Any = None
        self.comp_b_cap: int = 0
        self.comp_b_tri: Any = None
        self.comp_b_sph: Any = None
        self.comp_cursor_a: Any = None
        self.comp_cursor_b: Any = None
        self.h_bounds: Any = None
        self.h_act_a: Any = None
        self.h_act_b: Any = None
        self.h_max_pen: Any = None
        self.h_has_cross: Any = None
        self.h_bounds_np: Any = None
        self.h_act_a_np: Any = None
        self.h_act_b_np: Any = None
        self.h_max_pen_np: Any = None
        self.h_has_cross_np: Any = None
        self.h_scalar_i32: Any = None
        self.h_scalar_i32_np: Any = None
        self.batch_pair_cnt: Any = None
        self.batch_pair_queue: Any = None
        self.batch_pair_cap: int = 0

    def ensure_capacity(self, n_pairs: int, n_streams: int) -> None:
        if n_pairs > self.capacity:
            cap = max(64, 1 << (n_pairs - 1).bit_length())
            self.bounds_flat = wp.empty(3 * cap, dtype=wp.float64, device=self.device)
            self.active_cnt = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.act_b_cnt = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.max_pen = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.has_cross = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.comp_cursor_a = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.comp_cursor_b = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.h_bounds = wp.empty(3 * cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_act_a = wp.empty(cap, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_act_b = wp.empty(cap, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_max_pen = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_has_cross = wp.empty(cap, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_bounds_np = self.h_bounds.numpy().reshape(cap, 3)
            self.h_act_a_np = self.h_act_a.numpy()
            self.h_act_b_np = self.h_act_b.numpy()
            self.h_max_pen_np = self.h_max_pen.numpy()
            self.h_has_cross_np = self.h_has_cross.numpy()
            self.capacity = cap
        if self.batch_pair_cnt is None:
            self.batch_pair_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
        if self.h_scalar_i32 is None:
            self.h_scalar_i32 = wp.empty(1, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_scalar_i32_np = self.h_scalar_i32.numpy()
        if self.is_cuda and n_streams > 1:
            if self.init_event is None:
                self.init_event = wp.Event(self.device)
            while len(self.streams) < n_streams:
                self.streams.append(wp.Stream(self.device))
                self.done_events.append(wp.Event(self.device))

    def ensure_batch_pair_queue(self, min_cap: int = 524_288) -> Any:
        if self.batch_pair_queue is None or min_cap > self.batch_pair_cap:
            cap = max(524_288, 1 << (max(1, min_cap) - 1).bit_length())
            self.batch_pair_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.batch_pair_cap = cap
        return self.batch_pair_queue

    def read_i32(self, dev_arr: Any) -> int:
        if self.is_cuda:
            wp.copy(self.h_scalar_i32, dev_arr, count=1)
            wp.synchronize_device(self.device)
            return int(self.h_scalar_i32_np[0])
        return int(dev_arr.numpy()[0])

    def ensure_pack_geom(self, n_verts: int, n_tris: int, *, preserve_slab: bool = False) -> None:
        if n_verts > self.pack_v_cap:
            cap = max(1024, 1 << (max(1, n_verts) - 1).bit_length())
            new_v64 = wp.empty(cap, dtype=wp.vec3d, device=self.device)
            new_p32 = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            new_vm = wp.empty(cap, dtype=wp.float32, device=self.device)
            if preserve_slab and self.slab_v_used > 0 and self.pack_verts_f64 is not None:
                n_cp = self.slab_v_used
                wp.copy(new_v64, self.pack_verts_f64, dest_offset=0, src_offset=0, count=n_cp)
                wp.copy(new_p32, self.pack_pts_f32, dest_offset=0, src_offset=0, count=n_cp)
                wp.copy(new_vm, self.pack_vmax_f32, dest_offset=0, src_offset=0, count=n_cp)
            elif not preserve_slab:
                self.slab_map.clear()
                self.slab_v_used = 0
                self.slab_t_used = 0
            self.pack_verts_f64 = new_v64
            self.pack_pts_f32 = new_p32
            self.pack_vmax_f32 = new_vm
            self.pack_v_cap = cap
        if n_tris > self.pack_t_cap:
            cap = max(1024, 1 << (max(1, n_tris) - 1).bit_length())
            new_t32 = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            if preserve_slab and self.slab_t_used > 0 and self.pack_tris_i32 is not None:
                wp.copy(new_t32, self.pack_tris_i32, dest_offset=0, src_offset=0, count=self.slab_t_used)
            elif not preserve_slab:
                self.slab_map.clear()
                self.slab_v_used = 0
                self.slab_t_used = 0
            self.pack_tris_i32 = new_t32
            self.pack_t_cap = cap

    def ensure_vert_lb(self, w_va: int, w_vb: int) -> None:
        if w_va > self.vlb_a_cap:
            cap = max(1024, 1 << (max(1, w_va) - 1).bit_length())
            self.vert_lb_a = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.vlb_a_cap = cap
        if w_vb > self.vlb_b_cap:
            cap = max(1024, 1 << (max(1, w_vb) - 1).bit_length())
            self.vert_lb_b = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.vlb_b_cap = cap

    def ensure_tri_flags(self, w_ta: int, w_tb: int) -> None:
        if w_ta > self.tflag_a_cap:
            cap = max(1024, 1 << (max(1, w_ta) - 1).bit_length())
            self.tri_flag_a = wp.empty(cap, dtype=wp.uint8, device=self.device)
            self.tflag_a_cap = cap
        if w_tb > self.tflag_b_cap:
            cap = max(1024, 1 << (max(1, w_tb) - 1).bit_length())
            self.tri_flag_b = wp.empty(cap, dtype=wp.uint8, device=self.device)
            self.tflag_b_cap = cap

    def ensure_comp_a(self, n_a: int) -> None:
        if n_a > self.comp_a_cap:
            cap = max(1024, 1 << (max(1, n_a) - 1).bit_length())
            self.comp_a_tri = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.comp_a_sph = wp.empty(cap, dtype=wp.vec4f, device=self.device)
            self.comp_a_cap = cap

    def ensure_comp_b(self, n_b: int) -> None:
        if n_b > self.comp_b_cap:
            cap = max(1024, 1 << (max(1, n_b) - 1).bit_length())
            self.comp_b_tri = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.comp_b_sph = wp.empty(cap, dtype=wp.vec4f, device=self.device)
            self.comp_b_cap = cap


_BATCH_GPU_STATES: dict[str, _BatchGpuState] = {}
_CPU_BATCH_STATE_LOCAL = threading.local()


def _get_batch_gpu_state(device: str) -> _BatchGpuState:
    if not str(device).startswith("cuda"):
        state = getattr(_CPU_BATCH_STATE_LOCAL, "state", None)
        if state is None or state.device != device:
            state = _BatchGpuState(device)
            _CPU_BATCH_STATE_LOCAL.state = state
        return state
    with _STATE_MAP_LOCK:
        state = _BATCH_GPU_STATES.get(device)
        if state is None:
            state = _BatchGpuState(device)
            _BATCH_GPU_STATES[device] = state
        return state


def _resolve_batch_stream_count(device: str, n_pairs: int, n_streams: int | None) -> int:
    if n_pairs <= 1 or not str(device).startswith("cuda"):
        return 1
    if n_streams is None:
        env_s = os.environ.get("RUNOUT_BATCH_STREAMS")
        req = int(env_s) if (env_s is not None and env_s.strip()) else 8
    else:
        req = int(n_streams)
    req = max(1, min(16, req))
    return min(req, n_pairs)


def _join_worker_streams(main_stream: Any, state: _BatchGpuState, n_active: int) -> None:
    for s in range(n_active):
        state.streams[s].record_event(state.done_events[s])
        main_stream.wait_event(state.done_events[s])


def _run_batch_device_group(
    dev: str,
    items: list[_BatchPairItem],
    results: list[PairDistanceResult | None],
    *,
    check_penetration: bool,
    max_dist_mm: float | None,
    exact: bool,
    compute_overlap_volume: bool,
    n_streams: int | None,
    has_offsets: bool = True,
) -> None:
    if not items:
        return
    k = _get_warp_kernels()
    _ensure_warp_module_loaded(next(iter(k.values())), dev)
    state = _get_batch_gpu_state(dev)
    with state.lock:
        _run_batch_device_group_locked(
            dev,
            items,
            results,
            state=state,
            k=k,
            check_penetration=check_penetration,
            max_dist_mm=max_dist_mm,
            exact=exact,
            compute_overlap_volume=compute_overlap_volume,
            n_streams=n_streams,
            has_offsets=has_offsets,
        )


def _run_batch_device_group_locked(
    dev: str,
    items: list[_BatchPairItem],
    results: list[PairDistanceResult | None],
    *,
    state: _BatchGpuState,
    k: dict[str, Any],
    check_penetration: bool,
    max_dist_mm: float | None,
    exact: bool,
    compute_overlap_volume: bool,
    n_streams: int | None,
    has_offsets: bool = True,
) -> None:
    t_group = time.perf_counter()
    m_total = len(items)
    if m_total == 0:
        return
    eff_max_dist = (
        (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
        if max_dist_mm is not None
        else None
    )
    init_ub = eff_max_dist if eff_max_dist is not None else 1.0e30

    # 1. Deduplicate and pack all unique active parts on GPU once for this batch
    part_to_u: dict[int, int] = {}
    u_parts: list[GpuBvhPart] = []
    item_pa_u = np.empty(m_total, dtype=np.int32)
    item_pb_u = np.empty(m_total, dtype=np.int32)
    for idx, it in enumerate(items):
        qa, qb = it.qa, it.qb
        ua = part_to_u.get(id(qa))
        if ua is None:
            ua = len(u_parts)
            part_to_u[id(qa)] = ua
            u_parts.append(qa)
        ub = part_to_u.get(id(qb))
        if ub is None:
            ub = len(u_parts)
            part_to_u[id(qb)] = ub
            u_parts.append(qb)
        item_pa_u[idx] = ua
        item_pb_u[idx] = ub

    n_u = len(u_parts)
    u_v_off = np.empty(n_u, dtype=np.int32)
    u_v_cnt = np.empty(n_u, dtype=np.int32)
    u_t_off = np.empty(n_u, dtype=np.int32)
    u_t_cnt = np.empty(n_u, dtype=np.int32)
    u_mesh_ids = np.empty(n_u, dtype=np.uint64)
    u_orig = np.empty((n_u, 3), dtype=np.float64)
    u_lo = np.empty((n_u, 3), dtype=np.float64)
    u_hi = np.empty((n_u, 3), dtype=np.float64)
    u_safe_eps = np.empty(n_u, dtype=np.float64)
    u_surf_tol = np.empty(n_u, dtype=np.float64)

    # Check persistent GPU geometry slab cache so repeated calls on the same assembly do 0 wp.copy!
    miss_u: list[tuple[int, GpuBvhPart, int, int]] = []
    add_v = 0
    add_t = 0
    slab_map = state.slab_map
    for u, part in enumerate(u_parts):
        nv = int(part._wp_verts_f64.shape[0])
        nt = int(part.n_bvh_tris)
        u_v_cnt[u] = nv
        u_t_cnt[u] = nt
        u_mesh_ids[u] = np.uint64(int(part._wp_mesh.id))
        u_orig[u] = part.origin_mm
        u_lo[u] = part.aabb_min_mm
        u_hi[u] = part.aabb_max_mm
        u_safe_eps[u] = 4.0 * part.bvh_eps_mm + 1.0e-4
        u_surf_tol[u] = max(2.0 * part.bvh_eps_mm, 1.0e-5)
        ent = slab_map.get(id(part))
        gver = int(getattr(part, "_geom_version", 0))
        if (
            ent is not None
            and ent[0]() is part
            and ent[2] == nv
            and ent[4] == nt
            and ent[5] == id(part._wp_verts_f64)
            and ent[6] == id(part._wp_tris_i32)
            and ent[7] == gver
        ):
            u_v_off[u] = ent[1]
            u_t_off[u] = ent[3]
        else:
            miss_u.append((u, part, nv, nt))
            add_v += nv
            add_t += nt

    if miss_u:
        # Reset slab cleanly if accumulating past 16M verts / 32M tris (keeps VRAM bounded)
        if state.slab_v_used + add_v > 16_000_000 or state.slab_t_used + add_t > 32_000_000:
            slab_map.clear()
            state.slab_v_used = 0
            state.slab_t_used = 0
            miss_u = [(u, part, int(u_v_cnt[u]), int(u_t_cnt[u])) for u, part in enumerate(u_parts)]
            add_v = int(np.sum(u_v_cnt))
            add_t = int(np.sum(u_t_cnt))
            state.ensure_pack_geom(add_v, add_t, preserve_slab=False)
        else:
            state.ensure_pack_geom(
                state.slab_v_used + add_v, state.slab_t_used + add_t, preserve_slab=True
            )
        v_slab_start = state.slab_v_used
        miss_vo_l: list[int] = []
        miss_to_l: list[int] = []
        miss_nt_l: list[int] = []
        for u, part, nv, nt in miss_u:
            vo = state.slab_v_used
            to = state.slab_t_used
            u_v_off[u] = vo
            u_t_off[u] = to
            state.slab_v_used += nv
            state.slab_t_used += nt
            if nv > 0:
                wp.copy(state.pack_verts_f64, part._wp_verts_f64, dest_offset=vo, src_offset=0, count=nv)
                wp.copy(state.pack_pts_f32, part._wp_points_f32, dest_offset=vo, src_offset=0, count=nv)
            if nt > 0:
                wp.copy(state.pack_tris_i32, part._wp_tris_i32, dest_offset=to, src_offset=0, count=nt)
                miss_vo_l.append(vo)
                miss_to_l.append(to)
                miss_nt_l.append(nt)
            slab_map[id(part)] = (
                weakref.ref(part),
                vo,
                nv,
                to,
                nt,
                id(part._wp_verts_f64),
                id(part._wp_tris_i32),
                int(getattr(part, "_geom_version", 0)),
            )
        if state.slab_v_used > v_slab_start:
            gpu_batch_compute_slab_vmax_f32(
                np.asarray(miss_vo_l, dtype=np.int32),
                np.asarray(miss_to_l, dtype=np.int32),
                np.asarray(miss_nt_l, dtype=np.int32),
                v_slab_start,
                state.slab_v_used - v_slab_start,
                state.pack_verts_f64,
                state.pack_tris_i32,
                state.pack_vmax_f32,
                dev,
            )

    part_mesh_id_wp = wp.array(u_mesh_ids, dtype=wp.uint64, device=dev)
    part_v_off_wp = wp.array(u_v_off, dtype=wp.int32, device=dev)
    part_v_cnt_wp = wp.array(u_v_cnt, dtype=wp.int32, device=dev)
    part_t_off_wp = wp.array(u_t_off, dtype=wp.int32, device=dev)
    part_orig_wp = wp.array(u_orig, dtype=wp.vec3d, device=dev)
    part_lo_wp = wp.array(u_lo, dtype=wp.vec3d, device=dev)
    part_hi_wp = wp.array(u_hi, dtype=wp.vec3d, device=dev)
    part_safe_eps_wp = wp.array(u_safe_eps, dtype=wp.float64, device=dev)
    part_surf_tol_wp = wp.array(u_surf_tol, dtype=wp.float64, device=dev)

    def _refresh_mesh_ids() -> None:
        nonlocal part_mesh_id_wp
        mesh_changed = False
        for u_idx, part_u in enumerate(u_parts):
            mid_now = np.uint64(int(part_u._wp_mesh.id))
            if mid_now != u_mesh_ids[u_idx]:
                u_mesh_ids[u_idx] = mid_now
                mesh_changed = True
        if mesh_changed:
            part_mesh_id_wp = wp.array(u_mesh_ids, dtype=wp.uint64, device=dev)

    # 2. Partition items into VRAM-bounded chunks (larger budget on CUDA keeps assemblies in 1 mega-batch!)
    chunk_v_lim = 64_000_000 if dev.startswith("cuda") else 16_000_000
    chunk_t_lim = 128_000_000 if dev.startswith("cuda") else 32_000_000
    chunks: list[tuple[int, int]] = []
    c_start = 0
    while c_start < m_total:
        c_end = c_start
        sum_v = 0
        sum_t = 0
        while c_end < m_total:
            ua = int(item_pa_u[c_end])
            ub = int(item_pb_u[c_end])
            dv = int(u_v_cnt[ua]) + int(u_v_cnt[ub])
            dt = int(u_t_cnt[ua]) + int(u_t_cnt[ub])
            if c_end > c_start and (sum_v + dv > chunk_v_lim or sum_t + dt > chunk_t_lim):
                break
            sum_v += dv
            sum_t += dt
            c_end += 1
        chunks.append((c_start, c_end))
        c_start = c_end

    # 3. Execute each mega-batched chunk
    for c_idx, (c0, c1) in enumerate(chunks):
        if c_idx > 0:
            _refresh_mesh_ids()
        c_items = items[c0:c1]
        m_pairs = c1 - c0
        num_active_streams = _resolve_batch_stream_count(dev, m_pairs, n_streams)
        use_multi_stream = num_active_streams > 1
        state.ensure_capacity(m_pairs, num_active_streams)
        main_stream = wp.get_stream(dev) if use_multi_stream else None

        c_pa = np.ascontiguousarray(item_pa_u[c0:c1], dtype=np.int32)
        c_pb = np.ascontiguousarray(item_pb_u[c0:c1], dtype=np.int32)
        if has_offsets:
            c_delta = np.empty((m_pairs, 3), dtype=np.float64)
            for s_i, it in enumerate(c_items):
                c_delta[s_i] = it.delta
        else:
            c_delta = np.zeros((m_pairs, 3), dtype=np.float64)
        c_sdiag = np.fromiter(
            (it.scene_diag_f32 for it in c_items), dtype=np.float32, count=m_pairs
        )

        c_nva = u_v_cnt[c_pa].astype(np.int64)
        c_nvb = u_v_cnt[c_pb].astype(np.int64)
        c_nta = u_t_cnt[c_pa].astype(np.int64)
        c_ntb = u_t_cnt[c_pb].astype(np.int64)

        va_off = np.empty(m_pairs, dtype=np.int32)
        vb_off = np.empty(m_pairs, dtype=np.int32)
        ta_off = np.empty(m_pairs, dtype=np.int32)
        tb_off = np.empty(m_pairs, dtype=np.int32)
        if m_pairs > 0:
            va_off[0] = 0
            vb_off[0] = 0
            ta_off[0] = 0
            tb_off[0] = 0
            if m_pairs > 1:
                np.cumsum(c_nva[:-1], out=va_off[1:])
                np.cumsum(c_nvb[:-1], out=vb_off[1:])
                np.cumsum(c_nta[:-1], out=ta_off[1:])
                np.cumsum(c_ntb[:-1], out=tb_off[1:])
        w_va = int(va_off[-1] + c_nva[-1])
        w_vb = int(vb_off[-1] + c_nvb[-1])
        w_ta = int(ta_off[-1] + c_nta[-1])
        w_tb = int(tb_off[-1] + c_ntb[-1])

        state.ensure_vert_lb(w_va, w_vb)
        state.ensure_tri_flags(w_ta, w_tb)

        pair_pa_wp = wp.array(c_pa, dtype=wp.int32, device=dev)
        pair_pb_wp = wp.array(c_pb, dtype=wp.int32, device=dev)
        pair_delta_wp = wp.array(c_delta, dtype=wp.vec3d, device=dev)
        pair_sdiag_wp = wp.array(c_sdiag, dtype=wp.float32, device=dev)
        pair_va_off_wp = wp.array(va_off, dtype=wp.int32, device=dev)
        pair_vb_off_wp = wp.array(vb_off, dtype=wp.int32, device=dev)
        pair_ta_off_wp = wp.array(ta_off, dtype=wp.int32, device=dev)
        pair_tb_off_wp = wp.array(tb_off, dtype=wp.int32, device=dev)

        # Init per-pair buffers
        wp.launch(
            k["init_batch_pair_buffers"],
            dim=m_pairs,
            inputs=[
                state.bounds_flat,
                state.active_cnt,
                state.max_pen,
                state.has_cross,
                wp.float64(1.0e30),
                wp.float64(init_ub),
            ],
            device=dev,
        )
        state.act_b_cnt[:m_pairs].zero_()

        # Step 1: 64-sample stratified exact UB seed (32 A->B + 32 B->A per pair)
        wp.launch(
            k["batch_seed_ub"],
            dim=m_pairs * 64,
            inputs=[
                wp.int32(m_pairs),
                pair_pa_wp,
                pair_pb_wp,
                pair_delta_wp,
                pair_sdiag_wp,
                part_mesh_id_wp,
                part_v_off_wp,
                part_v_cnt_wp,
                part_t_off_wp,
                part_orig_wp,
                state.pack_verts_f64,
                state.pack_tris_i32,
                state.bounds_flat,
            ],
            device=dev,
        )

        # Step 2: Mega-batched exact FP64 vertex UB + conservative FP32 vertex LB (both directions)
        if w_va > 0:
            wp.launch(
                k["batch_vert_ub_lb"],
                dim=w_va,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(0),
                    pair_va_off_wp,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    pair_sdiag_wp,
                    part_mesh_id_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_orig_wp,
                    part_lo_wp,
                    part_hi_wp,
                    part_safe_eps_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.pack_vmax_f32,
                    state.bounds_flat,
                    state.vert_lb_a,
                ],
                device=dev,
            )
        if w_vb > 0:
            wp.launch(
                k["batch_vert_ub_lb"],
                dim=w_vb,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(1),
                    pair_vb_off_wp,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    pair_sdiag_wp,
                    part_mesh_id_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_orig_wp,
                    part_lo_wp,
                    part_hi_wp,
                    part_safe_eps_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.pack_vmax_f32,
                    state.bounds_flat,
                    state.vert_lb_b,
                ],
                device=dev,
            )

        # Step 3: Universal Pythagorean triangle lower-bound screen (A and B)
        if w_ta > 0:
            wp.launch(
                k["batch_pyth_tri_flag"],
                dim=w_ta,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(0),
                    wp.int32(1),
                    pair_ta_off_wp,
                    pair_va_off_wp,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_lo_wp,
                    part_hi_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.vert_lb_a,
                    state.bounds_flat,
                    state.tri_flag_a,
                    state.active_cnt,
                ],
                device=dev,
            )
        if exact and w_tb > 0:
            wp.launch(
                k["batch_pyth_tri_flag"],
                dim=w_tb,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(1),
                    wp.int32(0),
                    pair_tb_off_wp,
                    pair_vb_off_wp,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_lo_wp,
                    part_hi_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.vert_lb_b,
                    state.bounds_flat,
                    state.tri_flag_b,
                    state.act_b_cnt,
                ],
                device=dev,
            )

        if not exact:
            bounds_host = np.asarray(state.bounds_flat.numpy(), dtype=np.float64)[
                : 3 * m_pairs
            ].reshape(m_pairs, 3)
            group_ms = (time.perf_counter() - t_group) * 1.0e3
            per_pair_ms = group_ms / float(m_total)
            for slot, it in enumerate(c_items):
                min_ub_p1 = float(bounds_host[slot, 1])
                raw_lb = float(bounds_host[slot, 0])
                if min_ub_p1 <= 0.0:
                    min_lb_p1 = 0.0
                else:
                    if min_ub_p1 < 1.0e29:
                        raw_lb = min(raw_lb, min_ub_p1)
                    if raw_lb >= 1.0e29:
                        raw_lb = 0.0
                    min_lb_p1 = max(it.aabb_gap, raw_lb)
                if (
                    min_ub_p1 > 0.0
                    and min_lb_p1 > 0.0
                    and not (check_penetration and it.has_interior_aabb_overlap)
                    and (min_lb_p1 >= 2.0 or min_lb_p1 >= max(0.5, 0.5 * min_ub_p1))
                ):
                    results[it.orig_idx] = PairDistanceResult(
                        min_distance_mm=min_lb_p1,
                        max_penetration_mm=0.0,
                        signed_clearance_mm=min_lb_p1,
                        lower_bound_mm=min_lb_p1,
                        upper_bound_mm=min_ub_p1,
                        n_bvh_active_tris=0,
                        wall_ms=per_pair_ms,
                        has_strict_crossing=False,
                        overlap_mm3=0.0 if compute_overlap_volume else None,
                    )
                else:
                    results[it.orig_idx] = pair_distance_gpu(
                        it.part_a,
                        it.part_b,
                        offset_a_mm=it.offset_a,
                        check_penetration=check_penetration,
                        max_dist_mm=max_dist_mm,
                        exact=False,
                        compute_overlap_volume=compute_overlap_volume,
                    )
            continue

        # Read active counts + current UB in ONE coalesced pinned DtoH sync to route Bucket 1 vs Bucket 2
        if state.is_cuda:
            wp.copy(state.h_act_a, state.active_cnt, count=m_pairs)
            wp.copy(state.h_act_b, state.act_b_cnt, count=m_pairs)
            wp.copy(state.h_bounds, state.bounds_flat, count=3 * m_pairs)
            wp.synchronize_device(dev)
            act_a_host = state.h_act_a_np[:m_pairs]
            act_b_host = state.h_act_b_np[:m_pairs]
            bounds_pre = state.h_bounds_np[:m_pairs]
        else:
            act_a_host = np.asarray(state.active_cnt[:m_pairs].numpy(), dtype=np.int32)
            act_b_host = np.asarray(state.act_b_cnt[:m_pairs].numpy(), dtype=np.int32)
            bounds_pre = np.asarray(state.bounds_flat[: 3 * m_pairs].numpy(), dtype=np.float64).reshape(m_pairs, 3)

        comp_a_off = np.full(m_pairs, -1, dtype=np.int32)
        comp_b_off = np.full(m_pairs, -1, dtype=np.int32)
        tot_comp_a = 0
        tot_comp_b = 0

        c_aabb_gaps = np.fromiter((it.aabb_gap for it in c_items), dtype=np.float64, count=m_pairs)
        lb_pre_raw = bounds_pre[:, 0]
        lb_pre = np.maximum(c_aabb_gaps, np.where(lb_pre_raw >= 1.0e29, 0.0, lb_pre_raw))
        ub_pre = bounds_pre[:, 1]
        # Exact lower-bound completion: if vertex UB already equals max(aabb_gap, pyth_lb), exact_d is proven!
        active_mask = (act_a_host > 0) & (act_b_host > 0) & (ub_pre > lb_pre + 1.0e-13)
        act_slots = np.flatnonzero(active_mask)

        b1_slot_arr = np.empty(0, dtype=np.int32)
        b1_a_off_arr = np.empty(0, dtype=np.int32)
        b1_b_off_arr = np.empty(0, dtype=np.int32)
        b1_b_cnt_arr = np.empty(0, dtype=np.int32)
        b1_ntiles_arr = np.empty(0, dtype=np.int32)
        b1_work_off_arr = np.empty(0, dtype=np.int32)
        tot_b1_work = 0

        b2_slot_arr = np.empty(0, dtype=np.int32)
        b2_a_off_arr = np.empty(0, dtype=np.int32)
        b2_work_off_arr = np.empty(0, dtype=np.int32)
        tot_b2_work = 0

        if act_slots.size > 0:
            na_s = act_a_host[act_slots].astype(np.int64)
            nb_s = act_b_host[act_slots].astype(np.int64)
            ub_s = ub_pre[act_slots]
            prod_s = na_s * nb_s
            ntiles_s = (nb_s + 127) // 128
            work_b1_s = na_s * ntiles_s
            if state.is_cuda:
                # Prefer O(N log M) BVH (Bucket 2) for medium/large near-contact pairs; use Bucket 1
                # tiled sphere-screen for tiny pairs or moderate-gap concentric shells.
                cand_b1 = (prod_s <= 16_384) | ((ub_s > 1.5) & (prod_s <= 4_000_000))
            else:
                cand_b1 = prod_s <= 16_384
            # Enforce 500M tile cap strictly on Bucket 1
            b1_work_cand = np.where(cand_b1, work_b1_s, 0)
            use_b1_mask = cand_b1 & (np.cumsum(b1_work_cand) <= 500_000_000)

            b1_idx = np.flatnonzero(use_b1_mask)
            b2_idx = np.flatnonzero(~use_b1_mask)

            if b1_idx.size > 0:
                b1_slot_arr = act_slots[b1_idx].astype(np.int32)
                na_b1 = na_s[b1_idx]
                nb_b1 = nb_s[b1_idx]
                nt_b1 = ntiles_s[b1_idx]
                w_b1 = work_b1_s[b1_idx]
                b1_a_off_arr = np.empty(b1_idx.size, dtype=np.int32)
                b1_b_off_arr = np.empty(b1_idx.size, dtype=np.int32)
                b1_work_off_arr = np.empty(b1_idx.size, dtype=np.int32)
                b1_a_off_arr[0] = 0
                b1_b_off_arr[0] = 0
                b1_work_off_arr[0] = 0
                if b1_idx.size > 1:
                    np.cumsum(na_b1[:-1], out=b1_a_off_arr[1:])
                    np.cumsum(nb_b1[:-1], out=b1_b_off_arr[1:])
                    np.cumsum(w_b1[:-1], out=b1_work_off_arr[1:])
                tot_comp_a = int(b1_a_off_arr[-1] + na_b1[-1])
                tot_comp_b = int(b1_b_off_arr[-1] + nb_b1[-1])
                tot_b1_work = int(b1_work_off_arr[-1] + w_b1[-1])
                b1_b_cnt_arr = nb_b1.astype(np.int32)
                b1_ntiles_arr = nt_b1.astype(np.int32)
                comp_a_off[b1_slot_arr] = b1_a_off_arr
                comp_b_off[b1_slot_arr] = b1_b_off_arr

            if b2_idx.size > 0:
                b2_slot_arr = act_slots[b2_idx].astype(np.int32)
                na_b2 = na_s[b2_idx]
                b2_work_off_arr = np.empty(b2_idx.size, dtype=np.int32)
                b2_work_off_arr[0] = 0
                if b2_idx.size > 1:
                    np.cumsum(na_b2[:-1], out=b2_work_off_arr[1:])
                b2_a_off_arr = (b2_work_off_arr + tot_comp_a).astype(np.int32)
                tot_b2_work = int(b2_work_off_arr[-1] + na_b2[-1])
                tot_comp_a += tot_b2_work
                comp_a_off[b2_slot_arr] = b2_a_off_arr

        # Step 4: Compact active triangles & run Bucket 1 (tiled sphere-screen) + Bucket 2 (masked BVH)
        if tot_comp_a > 0:
            state.ensure_comp_a(tot_comp_a)
            state.comp_cursor_a[:m_pairs].zero_()
            comp_a_off_wp = wp.array(comp_a_off, dtype=wp.int32, device=dev)
            wp.launch(
                k["batch_compact_active_tris"],
                dim=w_ta,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(0),
                    pair_ta_off_wp,
                    comp_a_off_wp,
                    state.comp_cursor_a,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_orig_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.tri_flag_a,
                    state.comp_a_tri,
                    state.comp_a_sph,
                ],
                device=dev,
            )
        if tot_comp_b > 0:
            state.ensure_comp_b(tot_comp_b)
            state.comp_cursor_b[:m_pairs].zero_()
            comp_b_off_wp = wp.array(comp_b_off, dtype=wp.int32, device=dev)
            wp.launch(
                k["batch_compact_active_tris"],
                dim=w_tb,
                inputs=[
                    wp.int32(m_pairs),
                    wp.int32(1),
                    pair_tb_off_wp,
                    comp_b_off_wp,
                    state.comp_cursor_b,
                    pair_pa_wp,
                    pair_pb_wp,
                    pair_delta_wp,
                    part_v_off_wp,
                    part_t_off_wp,
                    part_orig_wp,
                    state.pack_verts_f64,
                    state.pack_tris_i32,
                    state.tri_flag_b,
                    state.comp_b_tri,
                    state.comp_b_sph,
                ],
                device=dev,
            )

        if tot_b1_work > 0 or tot_b2_work > 0:
            b1_wo_wp = wp.array(b1_work_off_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b1_sl_wp = wp.array(b1_slot_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b1_ao_wp = wp.array(b1_a_off_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b1_bo_wp = wp.array(b1_b_off_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b1_bc_wp = wp.array(b1_b_cnt_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b1_nt_wp = wp.array(b1_ntiles_arr, dtype=wp.int32, device=dev) if tot_b1_work > 0 else None
            b2_wo_wp = wp.array(b2_work_off_arr, dtype=wp.int32, device=dev) if tot_b2_work > 0 else None
            b2_sl_wp = wp.array(b2_slot_arr, dtype=wp.int32, device=dev) if tot_b2_work > 0 else None
            b2_ao_wp = wp.array(b2_a_off_arr, dtype=wp.int32, device=dev) if tot_b2_work > 0 else None

            def _launch_b1_b2_emit() -> None:
                if tot_b1_work > 0:
                    wp.launch(
                        k["batch_direct_tiled_fp32_emit"],
                        dim=tot_b1_work,
                        inputs=[
                            wp.int32(int(b1_slot_arr.size)),
                            b1_wo_wp,
                            b1_sl_wp,
                            b1_ao_wp,
                            b1_bo_wp,
                            b1_bc_wp,
                            b1_nt_wp,
                            pair_pa_wp,
                            pair_pb_wp,
                            pair_delta_wp,
                            pair_sdiag_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_orig_wp,
                            part_safe_eps_wp,
                            state.pack_verts_f64,
                            state.pack_pts_f32,
                            state.pack_tris_i32,
                            state.comp_a_tri,
                            state.comp_a_sph,
                            state.comp_b_tri,
                            state.comp_b_sph,
                            state.bounds_flat,
                            wp.int32(state.batch_pair_cap),
                            state.batch_pair_cnt,
                            state.batch_pair_queue,
                        ],
                        device=dev,
                    )
                if tot_b2_work > 0:
                    wp.launch(
                        k["batch_bvh_masked_fp32_emit"],
                        dim=tot_b2_work,
                        inputs=[
                            wp.int32(int(b2_slot_arr.size)),
                            b2_wo_wp,
                            b2_sl_wp,
                            b2_ao_wp,
                            pair_tb_off_wp,
                            pair_pa_wp,
                            pair_pb_wp,
                            pair_delta_wp,
                            pair_sdiag_wp,
                            part_mesh_id_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_orig_wp,
                            part_safe_eps_wp,
                            state.pack_verts_f64,
                            state.pack_pts_f32,
                            state.pack_tris_i32,
                            state.comp_a_tri,
                            state.tri_flag_b,
                            state.bounds_flat,
                            wp.int32(state.batch_pair_cap),
                            state.batch_pair_cnt,
                            state.batch_pair_queue,
                        ],
                        device=dev,
                    )

            use_decoupled_cuda = state.is_cuda
            used_inline_fb = False
            if use_decoupled_cuda:
                # 2-Pass Decoupled CUDA Exact Narrowphase:
                # Pass 1: Pure-FP32 zero-spill screen emits surviving (slot, ta, tb) pairs.
                # Pass 2: Massively parallel 1-thread-per-pair FP64 refine saturates all SMs!
                init_q = max(524_288, min(16_777_216, (tot_b1_work + tot_b2_work) * 2))
                state.ensure_batch_pair_queue(init_q)
                state.batch_pair_cnt.zero_()
                _launch_b1_b2_emit()
                n_em = state.read_i32(state.batch_pair_cnt)
                if n_em > state.batch_pair_cap:
                    if n_em <= 33_554_432:
                        state.ensure_batch_pair_queue(n_em)
                        state.batch_pair_cnt.zero_()
                        _launch_b1_b2_emit()
                        n_em = min(state.read_i32(state.batch_pair_cnt), state.batch_pair_cap)
                    else:
                        used_inline_fb = True
                if (not used_inline_fb) and n_em > 0:
                    wp.launch(
                        k["batch_tri_pair_fp64_refine"],
                        dim=n_em,
                        inputs=[
                            state.batch_pair_queue,
                            pair_pa_wp,
                            pair_pb_wp,
                            pair_delta_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            state.pack_verts_f64,
                            state.pack_tris_i32,
                            state.bounds_flat,
                        ],
                        device=dev,
                    )
            if (not use_decoupled_cuda) or used_inline_fb:
                if tot_b1_work > 0:
                    wp.launch(
                        k["batch_direct_tiled_exact"],
                        dim=tot_b1_work,
                        inputs=[
                            wp.int32(int(b1_slot_arr.size)),
                            b1_wo_wp,
                            b1_sl_wp,
                            b1_ao_wp,
                            b1_bo_wp,
                            b1_bc_wp,
                            b1_nt_wp,
                            pair_pa_wp,
                            pair_pb_wp,
                            pair_delta_wp,
                            pair_sdiag_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_orig_wp,
                            part_safe_eps_wp,
                            state.pack_verts_f64,
                            state.pack_pts_f32,
                            state.pack_tris_i32,
                            state.comp_a_tri,
                            state.comp_a_sph,
                            state.comp_b_tri,
                            state.comp_b_sph,
                            state.bounds_flat,
                        ],
                        device=dev,
                    )
                if tot_b2_work > 0:
                    wp.launch(
                        k["batch_bvh_masked_exact"],
                        dim=tot_b2_work,
                        inputs=[
                            wp.int32(int(b2_slot_arr.size)),
                            b2_wo_wp,
                            b2_sl_wp,
                            b2_ao_wp,
                            pair_tb_off_wp,
                            pair_pa_wp,
                            pair_pb_wp,
                            pair_delta_wp,
                            pair_sdiag_wp,
                            part_mesh_id_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_orig_wp,
                            part_safe_eps_wp,
                            state.pack_verts_f64,
                            state.pack_pts_f32,
                            state.pack_tris_i32,
                            state.comp_a_tri,
                            state.tri_flag_b,
                            state.bounds_flat,
                        ],
                        device=dev,
                    )

            if state.is_cuda:
                if (not use_decoupled_cuda) or used_inline_fb or n_em > 0:
                    wp.copy(state.h_bounds, state.bounds_flat, count=3 * m_pairs)
                    wp.synchronize_device(dev)
                    bounds_host = state.h_bounds_np[:m_pairs]
                else:
                    bounds_host = bounds_pre
            else:
                bounds_host = np.asarray(state.bounds_flat[: 3 * m_pairs].numpy(), dtype=np.float64).reshape(m_pairs, 3)
        else:
            bounds_host = bounds_pre

        min_lb_np = np.maximum(c_aabb_gaps, bounds_host[:, 0])
        min_ub_np = bounds_host[:, 1].copy()
        ex_np = bounds_host[:, 2].copy()
        ub_ok = min_ub_np < 1.0e29
        ex_np = np.where(ex_np >= 1.0e29, np.where(ub_ok, min_ub_np, min_lb_np), ex_np)
        ex_np = np.where(ub_ok, np.minimum(ex_np, min_ub_np), ex_np)
        ex_np = np.maximum(c_aabb_gaps, ex_np)

        max_pen_np = np.zeros(m_pairs, dtype=np.float64)
        has_cross_np = np.zeros(m_pairs, dtype=bool)
        c_int_ov = np.fromiter(
            (it.has_interior_aabb_overlap for it in c_items), dtype=bool, count=m_pairs
        )

        wave_b_arr = np.empty(0, dtype=np.int32)
        wave_c_slots: list[int] = []

        if check_penetration and np.any(c_int_ov):
            ov_slots = np.flatnonzero(c_int_ov)
            ov_u = np.unique(np.concatenate((c_pa[ov_slots], c_pb[ov_slots])))
            u_wt = np.zeros(n_u, dtype=bool)
            for u_i in ov_u.tolist():
                u_wt[u_i] = bool(u_parts[u_i].watertight)
            wb_sub = (ex_np[ov_slots] > 1.0e-4) & u_wt[c_pa[ov_slots]] & u_wt[c_pb[ov_slots]]
            wave_b_arr = ov_slots[wb_sub].astype(np.int32, copy=False)
            wave_c_slots = ov_slots[~wb_sub].tolist()

        # Refresh part_mesh_id unconditionally whenever any part lazily upgraded its mesh
        # during watertight checks (covers both Wave B and Wave C before subsequent chunks).
        if check_penetration and (wave_b_arr.size > 0 or wave_c_slots):
            _refresh_mesh_ids()

        # Step 5: Single-launch mega-batched Wave B (representative-vertex containment screen)
        if wave_b_arr.size > 0:
            ua_w = c_pa[wave_b_arr]
            ub_w = c_pb[wave_b_arr]
            wb_u = np.unique(np.concatenate((ua_w, ub_w)))
            u_ncomp = np.ones(n_u, dtype=np.int32)
            u_vol = np.zeros(n_u, dtype=np.float64)
            for u_i in wb_u.tolist():
                p_u = u_parts[u_i]
                u_ncomp[u_i] = int(p_u.n_components)
                u_vol[u_i] = float(p_u.signed_volume_mm3)

            nc_a = u_ncomp[ua_w]
            nc_b = u_ncomp[ub_w]
            vol_a = u_vol[ua_w]
            vol_b = u_vol[ub_w]
            lo_a_w = u_lo[ua_w]
            hi_a_w = u_hi[ua_w]
            lo_b_w = u_lo[ub_w]
            hi_b_w = u_hi[ub_w]
            if has_offsets:
                d_w = c_delta[wave_b_arr]
                a_lo_sh = lo_a_w + d_w
                a_hi_sh = hi_a_w + d_w
                b_lo_sh = lo_b_w - d_w
                b_hi_sh = hi_b_w - d_w
            else:
                a_lo_sh, a_hi_sh = lo_a_w, hi_a_w
                b_lo_sh, b_hi_sh = lo_b_w, hi_b_w

            dst_b_lo = lo_b_w + 1.0e-7
            dst_b_hi = hi_b_w - 1.0e-7
            ok_ab_1 = (
                (nc_a == 1)
                & np.all((dst_b_lo < dst_b_hi) & (a_lo_sh > dst_b_lo) & (a_hi_sh < dst_b_hi), axis=1)
                & ~(
                    (nc_b == 1)
                    & (vol_a > 0.0)
                    & (vol_b > 0.0)
                    & (vol_a > vol_b * (1.0 + 1.0e-6))
                )
            )
            cand_ab_idx = np.flatnonzero(ok_ab_1 | (nc_a != 1))

            dst_a_lo = lo_a_w + 1.0e-7
            dst_a_hi = hi_a_w - 1.0e-7
            ok_ba_1 = (
                (nc_b == 1)
                & np.all((dst_a_lo < dst_a_hi) & (b_lo_sh > dst_a_lo) & (b_hi_sh < dst_a_hi), axis=1)
                & ~(
                    (nc_a == 1)
                    & (vol_b > 0.0)
                    & (vol_a > 0.0)
                    & (vol_b > vol_a * (1.0 + 1.0e-6))
                )
            )
            cand_ba_idx = np.flatnonzero(ok_ba_1 | (nc_b != 1))

            rep_pts_list: list[np.ndarray] = []
            rep_slot_list: list[int] = []
            rep_dst_list: list[int] = []
            rep_maxr_list: list[float] = []
            for k_i in cand_ab_idx.tolist():
                slot = int(wave_b_arr[k_i])
                it = c_items[slot]
                if nc_a[k_i] != 1 and not _wave_b_can_contain_dir_trans(it.qa, it.qb, it.delta):
                    continue
                ra = it.qa._rep_verts_mm
                n_ra = int(ra.shape[0])
                if n_ra > 0:
                    rep_pts_list.append(ra + it.delta[None, :] if has_offsets else ra)
                    rep_slot_list.extend([slot] * n_ra)
                    rep_dst_list.extend([int(ub_w[k_i])] * n_ra)
                    rep_maxr_list.extend([it.max_pen_r] * n_ra)
            for k_i in cand_ba_idx.tolist():
                slot = int(wave_b_arr[k_i])
                it = c_items[slot]
                if nc_b[k_i] != 1 and not _wave_b_can_contain_dir_trans(it.qb, it.qa, -it.delta):
                    continue
                rb = it.qb._rep_verts_mm
                n_rb = int(rb.shape[0])
                if n_rb > 0:
                    rep_pts_list.append(rb - it.delta[None, :] if has_offsets else rb)
                    rep_slot_list.extend([slot] * n_rb)
                    rep_dst_list.extend([int(ua_w[k_i])] * n_rb)
                    rep_maxr_list.extend([it.max_pen_r] * n_rb)

            if rep_pts_list:
                rep_pts_np = np.ascontiguousarray(np.vstack(rep_pts_list), dtype=np.float64)
                n_rep_q = int(rep_pts_np.shape[0])
                u_pen_mode = np.array(
                    [_part_pen_mode(p_u, bool(p_u.watertight)) for p_u in u_parts],
                    dtype=np.int32,
                )
                part_pen_mode_wp = wp.array(u_pen_mode, dtype=wp.int32, device=dev)
                wp.launch(
                    k["batch_rep_pen_screen"],
                    dim=n_rep_q,
                    inputs=[
                        wp.array(rep_pts_np, dtype=wp.vec3d, device=dev),
                        wp.array(np.asarray(rep_slot_list, dtype=np.int32), dtype=wp.int32, device=dev),
                        wp.array(np.asarray(rep_dst_list, dtype=np.int32), dtype=wp.int32, device=dev),
                        wp.array(np.asarray(rep_maxr_list, dtype=np.float32), dtype=wp.float32, device=dev),
                        part_mesh_id_wp,
                        part_v_off_wp,
                        part_t_off_wp,
                        part_orig_wp,
                        part_lo_wp,
                        part_hi_wp,
                        part_surf_tol_wp,
                        part_pen_mode_wp,
                        state.pack_verts_f64,
                        state.pack_tris_i32,
                        state.max_pen,
                    ],
                    device=dev,
                )
                rep_pen_host = np.asarray(state.max_pen[:m_pairs].numpy(), dtype=np.float64)
                hit_wb = wave_b_arr[rep_pen_host[wave_b_arr] > 0.0]
                if hit_wb.size > 0:
                    wave_c_slots.extend(hit_wb.tolist())

        # Wave C: Full FP64 penetration points on clashing/touching/contained pairs
        wave_d_slots: list[int] = []
        if wave_c_slots:
            n_c_streams = min(num_active_streams, len(wave_c_slots)) if use_multi_stream else 1
            use_ms_c = n_c_streams > 1
            if use_ms_c:
                main_stream.record_event(state.init_event)
                for s in range(n_c_streams):
                    state.streams[s].wait_event(state.init_event)
            for w_idx, slot in enumerate(wave_c_slots):
                it = c_items[slot]
                cur_stream = state.streams[w_idx % n_c_streams] if use_ms_c else None
                slot_i32 = wp.int32(slot)
                qa, qb = it.qa, it.qb
                delta_wp = wp.vec3d(float(it.delta[0]), float(it.delta[1]), float(it.delta[2]))
                neg_delta_wp = wp.vec3d(float(-it.delta[0]), float(-it.delta[1]), float(-it.delta[2]))
                orig_a_wp = wp.vec3d(float(qa.origin_mm[0]), float(qa.origin_mm[1]), float(qa.origin_mm[2]))
                orig_b_wp = wp.vec3d(float(qb.origin_mm[0]), float(qb.origin_mm[1]), float(qb.origin_mm[2]))
                a_lo_wp = wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2]))
                a_hi_wp = wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2]))
                b_lo_wp = wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2]))
                b_hi_wp = wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2]))
                wp_pa = qa._wp_pen_pts_f64
                wp_pb = qb._wp_pen_pts_f64
                n_pen_a = int(wp_pa.shape[0]) if wp_pa is not None else int(qa._pen_pts_mm.shape[0])
                n_pen_b = int(wp_pb.shape[0]) if wp_pb is not None else int(qb._pen_pts_mm.shape[0])
                pm_a = _part_pen_mode(qa, bool(qa.watertight))
                pm_b = _part_pen_mode(qb, bool(qb.watertight))
                if pm_b == 3 and not bool(getattr(qb._wp_mesh, "support_winding_number", False)):
                    if dev.startswith("cuda"):
                        qb._upgrade_bvh_winding_number()
                    else:
                        with _CPU_UPGRADE_LOCK:
                            qb._upgrade_bvh_winding_number()
                if pm_a == 3 and not bool(getattr(qa._wp_mesh, "support_winding_number", False)):
                    if dev.startswith("cuda"):
                        qa._upgrade_bvh_winding_number()
                    else:
                        with _CPU_UPGRADE_LOCK:
                            qa._upgrade_bvh_winding_number()
                if n_pen_a > 0 and pm_b != 0:
                    wp.launch(
                        k["penetration_points"],
                        dim=n_pen_a,
                        inputs=[
                            qa._wp_pen_pts_f64,
                            delta_wp,
                            qb._wp_mesh.id,
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            orig_b_wp,
                            b_lo_wp,
                            b_hi_wp,
                            wp.float64(it.surf_tol_b),
                            wp.float32(it.max_pen_r),
                            wp.int32(pm_b),
                            state.max_pen,
                            slot_i32,
                        ],
                        device=dev,
                        stream=cur_stream,
                    )
                if n_pen_b > 0 and pm_a != 0:
                    wp.launch(
                        k["penetration_points"],
                        dim=n_pen_b,
                        inputs=[
                            qb._wp_pen_pts_f64,
                            neg_delta_wp,
                            qa._wp_mesh.id,
                            qa._wp_verts_f64,
                            qa._wp_tris_i32,
                            orig_a_wp,
                            a_lo_wp,
                            a_hi_wp,
                            wp.float64(it.surf_tol_a),
                            wp.float32(it.max_pen_r),
                            wp.int32(pm_a),
                            state.max_pen,
                            slot_i32,
                        ],
                        device=dev,
                        stream=cur_stream,
                    )
            if use_ms_c:
                _join_worker_streams(main_stream, state, n_c_streams)
            pen_host = np.asarray(state.max_pen[:m_pairs].numpy(), dtype=np.float64)
            for slot in wave_c_slots:
                mp = float(pen_host[slot])
                max_pen_np[slot] = mp
                if float(ex_np[slot]) <= 1.0e-5 and mp == 0.0:
                    wave_d_slots.append(slot)

        # Wave C2: GPU-native FP64 shallow-penetration refinement on watertight CUDA zero-dist pairs
        if wave_d_slots and dev.startswith("cuda"):
            shallow_slots = [
                slot
                for slot in wave_d_slots
                if float(ex_np[slot]) <= 1.0e-9
                and bool(c_items[slot].qa.watertight)
                and bool(c_items[slot].qb.watertight)
            ]
            if shallow_slots:
                n_sh_streams = min(num_active_streams, len(shallow_slots)) if use_multi_stream else 1
                use_ms_sh = n_sh_streams > 1
                if use_ms_sh:
                    main_stream.record_event(state.init_event)
                    for s in range(n_sh_streams):
                        state.streams[s].wait_event(state.init_event)
                r0_id = wp.vec3d(1.0, 0.0, 0.0)
                r1_id = wp.vec3d(0.0, 1.0, 0.0)
                r2_id = wp.vec3d(0.0, 0.0, 1.0)
                for w_idx, slot in enumerate(shallow_slots):
                    it = c_items[slot]
                    cur_stream = state.streams[w_idx % n_sh_streams] if use_ms_sh else None
                    qa, qb = it.qa, it.qb
                    scale_sh = max(1.0, float(qa.diag_mm), float(qb.diag_mm))
                    box_eps_sh = wp.float64(1.0e-13 * scale_sh)
                    surf_tol_sh = wp.float64(max(1.0e-10, 1.0e-12 * scale_sh))
                    delta_wp = wp.vec3d(float(it.delta[0]), float(it.delta[1]), float(it.delta[2]))
                    neg_delta_wp = wp.vec3d(float(-it.delta[0]), float(-it.delta[1]), float(-it.delta[2]))
                    orig_b_wp = wp.vec3d(float(qb.origin_mm[0]), float(qb.origin_mm[1]), float(qb.origin_mm[2]))
                    orig_a_wp = wp.vec3d(float(qa.origin_mm[0]), float(qa.origin_mm[1]), float(qa.origin_mm[2]))
                    b_lo_wp = wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2]))
                    b_hi_wp = wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2]))
                    a_lo_wp = wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2]))
                    a_hi_wp = wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2]))
                    n_pa_sh = int(qa._wp_pen_pts_f64.shape[0])
                    n_pb_sh = int(qb._wp_pen_pts_f64.shape[0])
                    if n_pa_sh > 0:
                        wp.launch(
                            k["shallow_pen_pts_f64"],
                            dim=n_pa_sh,
                            inputs=[
                                qa._wp_pen_pts_f64,
                                r0_id,
                                r1_id,
                                r2_id,
                                delta_wp,
                                qb._wp_mesh.id,
                                qb._wp_verts_f64,
                                qb._wp_tris_i32,
                                orig_b_wp,
                                b_lo_wp,
                                b_hi_wp,
                                box_eps_sh,
                                surf_tol_sh,
                                wp.float64(it.safe_eps_b),
                                wp.float32(it.max_pen_r),
                                state.max_pen,
                                wp.int32(slot),
                            ],
                            device=dev,
                            stream=cur_stream,
                        )
                    if n_pb_sh > 0:
                        safe_eps_a_sh = max(4.0 * qa.bvh_eps_mm, 1.0e-4)
                        wp.launch(
                            k["shallow_pen_pts_f64"],
                            dim=n_pb_sh,
                            inputs=[
                                qb._wp_pen_pts_f64,
                                r0_id,
                                r1_id,
                                r2_id,
                                neg_delta_wp,
                                qa._wp_mesh.id,
                                qa._wp_verts_f64,
                                qa._wp_tris_i32,
                                orig_a_wp,
                                a_lo_wp,
                                a_hi_wp,
                                box_eps_sh,
                                surf_tol_sh,
                                wp.float64(safe_eps_a_sh),
                                wp.float32(it.max_pen_r),
                                state.max_pen,
                                wp.int32(slot),
                            ],
                            device=dev,
                            stream=cur_stream,
                        )
                if use_ms_sh:
                    _join_worker_streams(main_stream, state, n_sh_streams)
                sh_host = np.asarray(state.max_pen[:m_pairs].numpy(), dtype=np.float64)
                solved_sh_slots: set[int] = set()
                for slot in shallow_slots:
                    mp_s = float(sh_host[slot])
                    if mp_s > 0.0:
                        max_pen_np[slot] = mp_s
                        solved_sh_slots.add(slot)
                if solved_sh_slots:
                    wave_d_slots = [s for s in wave_d_slots if s not in solved_sh_slots]

        # Wave D: Strict interior crossing check on zero-distance non-penetrating pairs
        if wave_d_slots:
            n_d_streams = min(num_active_streams, len(wave_d_slots)) if use_multi_stream else 1
            use_ms_d = n_d_streams > 1
            if use_ms_d:
                main_stream.record_event(state.init_event)
                for s in range(n_d_streams):
                    state.streams[s].wait_event(state.init_event)
            for w_idx, slot in enumerate(wave_d_slots):
                it = c_items[slot]
                cur_stream = state.streams[w_idx % n_d_streams] if use_ms_d else None
                qa, qb = it.qa, it.qb
                wt_a_d = bool(qa.watertight)
                wt_b_d = bool(qb.watertight)
                d_vec = it.delta
                safe_eps_d = it.safe_eps_b
                if wt_a_d and not wt_b_d:
                    qa, qb = qb, qa
                    wt_a_d, wt_b_d = wt_b_d, wt_a_d
                    d_vec = -d_vec
                    safe_eps_d = max(4.0 * qb.bvh_eps_mm, 1.0e-4)
                scale_d = max(1.0, float(qa.diag_mm), float(qb.diag_mm))
                plane_tol_d = max(1.0e-10, 1.0e-12 * scale_d) if (dev.startswith("cuda") and wt_a_d and wt_b_d) else 1.0e-5
                delta_wp = wp.vec3d(float(d_vec[0]), float(d_vec[1]), float(d_vec[2]))
                orig_b_wp = wp.vec3d(float(qb.origin_mm[0]), float(qb.origin_mm[1]), float(qb.origin_mm[2]))
                b_lo_wp = wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2]))
                b_hi_wp = wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2]))
                sign_a_d = _part_outward_sign_gpu(qa, wt_a_d)
                sign_b_d = _part_outward_sign_gpu(qb, wt_b_d)
                wp.launch(
                    k["strict_interior_crossing"],
                    dim=qa.n_bvh_tris,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        delta_wp,
                        qb._wp_mesh.id,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        orig_b_wp,
                        b_lo_wp,
                        b_hi_wp,
                        wp.float64(safe_eps_d),
                        wp.float64(plane_tol_d),
                        wp.float32(it.max_pen_r),
                        wp.float64(sign_a_d),
                        wp.float64(sign_b_d),
                        wp.int32(1 if wt_b_d else 0),
                        state.has_cross,
                        wp.int32(slot),
                    ],
                    device=dev,
                    stream=cur_stream,
                )
                if (not wt_a_d and not wt_b_d) or (
                    dev.startswith("cuda") and wt_a_d and wt_b_d and float(ex_np[slot]) <= 1.0e-9
                ):
                    # Symmetric reverse pass for open-vs-open seams or watertight CUDA zero-dist boundary witnesses
                    neg_delta_wp = wp.vec3d(float(-d_vec[0]), float(-d_vec[1]), float(-d_vec[2]))
                    orig_a_wp = wp.vec3d(float(qa.origin_mm[0]), float(qa.origin_mm[1]), float(qa.origin_mm[2]))
                    a_lo_wp = wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2]))
                    a_hi_wp = wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2]))
                    safe_eps_a = max(4.0 * qa.bvh_eps_mm, 1.0e-4)
                    wp.launch(
                        k["strict_interior_crossing"],
                        dim=qb.n_bvh_tris,
                        inputs=[
                            qb._wp_verts_f64,
                            qb._wp_tris_i32,
                            neg_delta_wp,
                            qa._wp_mesh.id,
                            qa._wp_verts_f64,
                            qa._wp_tris_i32,
                            orig_a_wp,
                            a_lo_wp,
                            a_hi_wp,
                            wp.float64(safe_eps_a),
                            wp.float64(plane_tol_d),
                            wp.float32(it.max_pen_r),
                            wp.float64(sign_b_d if wt_b_d else 0.0),
                            wp.float64(sign_a_d if wt_a_d else 0.0),
                            wp.int32(1 if wt_a_d else 0),
                            state.has_cross,
                            wp.int32(slot),
                        ],
                        device=dev,
                        stream=cur_stream,
                    )
            if use_ms_d:
                _join_worker_streams(main_stream, state, n_d_streams)
            cross_host = np.asarray(state.has_cross[:m_pairs].numpy(), dtype=np.int32)
            for slot in wave_d_slots:
                has_cross_np[slot] = int(cross_host[slot]) > 0

        group_ms = (time.perf_counter() - t_group) * 1.0e3
        per_pair_ms = group_ms / float(m_total)
        pdr_cls = PairDistanceResult
        ov_vals: list[float | None] = [0.0 if compute_overlap_volume else None] * m_pairs

        if check_penetration and np.any(c_int_ov):
            pen_post_slots = np.flatnonzero(
                c_int_ov & ((max_pen_np > 0.0) | has_cross_np | (ex_np <= 1.0e-9))
            )
            for slot in pen_post_slots.tolist():
                it = c_items[slot]
                exact_d = float(ex_np[slot])
                mp = float(max_pen_np[slot])
                has_cross = bool(has_cross_np[slot])
                if mp <= max(it.qa.bvh_eps_mm, it.qb.bvh_eps_mm) * 2.0 and exact_d > 1.0e-5:
                    mp = 0.0
                if (
                    exact_d <= 1.0e-9
                    and mp == 0.0
                    and not (dev.startswith("cuda") and bool(it.qa.watertight) and bool(it.qb.watertight))
                ):
                    sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                        it.qa, it.qb, it.delta
                    )
                    if sh_pen > 0.0:
                        mp = sh_pen
                    if sh_cross:
                        has_cross = True
                if has_cross and mp == 0.0:
                    mp = _cpu_crossing_penetration_depth_fp64(it.qa, it.qb, it.delta)
                max_pen_np[slot] = mp
                has_cross_np[slot] = has_cross

        if compute_overlap_volume:
            ov_cand_slots = np.flatnonzero((max_pen_np > 0.0) | has_cross_np | (ex_np <= 1.0e-9))
            for sl_i in ov_cand_slots.tolist():
                it_o = c_items[sl_i]
                mp_o = float(max_pen_np[sl_i])
                hc_o = bool(has_cross_np[sl_i])
                if (
                    mp_o > 0.0
                    or hc_o
                    or (
                        it_o.pos_aabb_ov
                        and float(ex_np[sl_i]) <= 1.0e-9
                        and it_o.part_a.watertight
                        and it_o.part_b.watertight
                    )
                ):
                    ov_v = overlap_volume_mm3(it_o.part_a, it_o.part_b, offset_a_mm=it_o.offset_a)
                    ov_vals[sl_i] = ov_v
                    if math.isfinite(ov_v) and ov_v > 0.0 and mp_o == 0.0:
                        has_cross_np[sl_i] = True
                        max_pen_np[sl_i] = _cpu_crossing_penetration_depth_fp64(
                            it_o.qa, it_o.qb, it_o.delta
                        )

        signed_np = np.where(max_pen_np > 0.0, -max_pen_np, ex_np)
        lb_out_np = np.minimum(min_lb_np, ex_np)
        ub_out_np = np.where(min_ub_np < 1.0e29, np.maximum(min_ub_np, ex_np), ex_np)
        if eff_max_dist is not None:
            ub_out_np = np.where(ex_np >= eff_max_dist - 1.0e-12, np.inf, ub_out_np)

        exact_d_l = ex_np.tolist()
        max_pen_l = max_pen_np.tolist()
        signed_l = signed_np.tolist()
        lb_out_l = lb_out_np.tolist()
        ub_out_l = ub_out_np.tolist()
        active_l = act_a_host.tolist()
        has_cross_l = has_cross_np.tolist()
        for slot, it in enumerate(c_items):
            results[it.orig_idx] = pdr_cls(
                exact_d_l[slot],
                max_pen_l[slot],
                signed_l[slot],
                lb_out_l[slot],
                ub_out_l[slot],
                active_l[slot],
                per_pair_ms,
                has_cross_l[slot],
                ov_vals[slot],
            )


def pair_distance_batch_gpu(
    pairs: Sequence[
        tuple[GpuBvhPart, GpuBvhPart]
        | tuple[GpuBvhPart, GpuBvhPart, Sequence[float] | np.ndarray]
    ],
    *,
    check_penetration: bool = True,
    max_dist_mm: float | None = None,
    exact: bool = True,
    compute_overlap_volume: bool = False,
    n_streams: int | None = None,
) -> list[PairDistanceResult]:
    """Batched async multi-pair FP64 GPU distance, penetration & crossing evaluation."""
    max_dist_mm = _validate_max_dist_mm(max_dist_mm)
    n_total = len(pairs)
    if n_total == 0:
        return []

    t_bp0 = time.perf_counter()
    results: list[PairDistanceResult | None] = [None] * n_total
    dev_groups: dict[str, list[_BatchPairItem]] = {}

    # Vectorized broadphase: deduplicate unique parts -> NumPy pairwise AABB gap & cull
    part_to_id: dict[int, int] = {}
    unique_parts: list[GpuBvhPart] = []
    ia_list = [0] * n_total
    ib_list = [0] * n_total
    off_idx_list: list[int] = []
    off_val_list: list[Any] = []
    get_pid = part_to_id.get

    for idx, entry in enumerate(pairs):
        le = len(entry)
        if le == 2:
            pa, pb = entry
        elif le == 3:
            pa, pb, raw_off = entry
            off_idx_list.append(idx)
            off_val_list.append(_as_offset3_f64(raw_off, name=f"pairs[{idx}][2]"))
        else:
            raise ValueError(
                f"Each pair entry must be (part_a, part_b) or (part_a, part_b, offset_a_mm), got len={le}"
            )
        ida = get_pid(id(pa))
        if ida is None:
            ida = len(unique_parts)
            part_to_id[id(pa)] = ida
            unique_parts.append(pa)
        idb = get_pid(id(pb))
        if idb is None:
            idb = len(unique_parts)
            part_to_id[id(pb)] = idb
            unique_parts.append(pb)
        ia_list[idx] = ida
        ib_list[idx] = idb

    wp_ready = (
        any(p.device != "numpy" for p in unique_parts)
        and wp is not None
        and warp_available()
    )

    n_u = len(unique_parts)
    u_lo = np.empty((n_u, 3), dtype=np.float64)
    u_hi = np.empty((n_u, 3), dtype=np.float64)
    for u, part in enumerate(unique_parts):
        u_lo[u] = part.aabb_min_mm
        u_hi[u] = part.aabb_max_mm

    ia = np.asarray(ia_list, dtype=np.int32)
    ib = np.asarray(ib_list, dtype=np.int32)
    lo_a = u_lo[ia]
    hi_a = u_hi[ia]
    lo_b = u_lo[ib]
    hi_b = u_hi[ib]

    off_map: dict[int, np.ndarray] = {}
    if off_idx_list:
        off_arr = np.asarray(off_val_list, dtype=np.float64).reshape(-1, 3)
        off_idx_arr = np.asarray(off_idx_list, dtype=np.int32)
        lo_a = lo_a.copy()
        hi_a = hi_a.copy()
        lo_a[off_idx_arr] += off_arr
        hi_a[off_idx_arr] += off_arr
        for k_o, p_idx in enumerate(off_idx_list):
            off_map[p_idx] = off_arr[k_o]

    dx = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    aabb_gaps = np.sqrt(np.einsum("ij,ij->i", dx, dx))

    pdr_cls = PairDistanceResult
    if max_dist_mm is not None:
        culled_mask = aabb_gaps > (max(0.0, float(max_dist_mm)) + 1.0e-12)
        culled_idx = np.flatnonzero(culled_mask)
        if culled_idx.size > 0:
            span_c = np.maximum(
                np.abs(hi_a[culled_idx] - lo_b[culled_idx]),
                np.abs(hi_b[culled_idx] - lo_a[culled_idx]),
            )
            culled_ubs = np.sqrt(np.einsum("ij,ij->i", span_c, span_c))
            ov_val = 0.0 if compute_overlap_volume else None
            bp_per_ms = ((time.perf_counter() - t_bp0) * 1.0e3) / float(n_total)
            for c_i, gap_v, ub_v in zip(
                culled_idx.tolist(), aabb_gaps[culled_idx].tolist(), culled_ubs.tolist()
            ):
                results[c_i] = pdr_cls(
                    gap_v, 0.0, gap_v, gap_v, ub_v, 0, bp_per_ms, False, ov_val
                )
        active_idx = np.flatnonzero(~culled_mask)
    else:
        active_idx = np.arange(n_total, dtype=np.int32)

    if active_idx.size > 0:
        act_lo_a = lo_a[active_idx]
        act_hi_a = hi_a[active_idx]
        act_lo_b = lo_b[active_idx]
        act_hi_b = hi_b[active_idx]
        min_axis_ov = np.min(
            np.minimum(act_hi_a, act_hi_b) - np.maximum(act_lo_a, act_lo_b), axis=1
        )
        pos_ov_arr = min_axis_ov > 0.0
        touch_ov_arr = min_axis_ov >= -1.0e-7
        span_lo = np.minimum(act_lo_a, act_lo_b)
        span_hi = np.maximum(act_hi_a, act_hi_b)
        span_d = span_hi - span_lo
        scene_diags = np.sqrt(np.einsum("ij,ij->i", span_d, span_d)) + 2.0

        u_nt_l = [p.n_bvh_tris for p in unique_parts]
        u_eps_l = [p.bvh_eps_mm for p in unique_parts]
        u_diag_l = [float(p.diag_mm) for p in unique_parts]
        u_dev_l = [p.device for p in unique_parts]
        u_wt_l: list[bool | None] = [None] * n_u
        aabb_gaps_l = aabb_gaps.tolist()
        pos_ov_l = pos_ov_arr.tolist()
        touch_ov_l = touch_ov_arr.tolist()
        sdiag_l = scene_diags.tolist()

        cpu_items: list[tuple[int, GpuBvhPart, GpuBvhPart, np.ndarray, GpuBvhPart, GpuBvhPart, np.ndarray, float, bool, bool]] = []
        for pos, idx in enumerate(active_idx.tolist()):
            ida_i = ia_list[idx]
            idb_i = ib_list[idx]
            part_a = unique_parts[ida_i]
            part_b = unique_parts[idb_i]
            off = off_map.get(idx, _ZERO_OFFSET_F64)
            if u_nt_l[ida_i] <= u_nt_l[idb_i]:
                qa, qb, delta = part_a, part_b, off
                eps_a, eps_b = u_eps_l[ida_i], u_eps_l[idb_i]
                dev_a, dev_b = u_dev_l[ida_i], u_dev_l[idb_i]
            else:
                qa, qb, delta = part_b, part_a, -off
                eps_a, eps_b = u_eps_l[idb_i], u_eps_l[ida_i]
                dev_a, dev_b = u_dev_l[idb_i], u_dev_l[ida_i]

            pos_ov_p = pos_ov_l[pos]
            if check_penetration and touch_ov_l[pos]:
                wta_p = u_wt_l[ida_i]
                if wta_p is None:
                    wta_p = bool(part_a.watertight)
                    u_wt_l[ida_i] = wta_p
                wtb_p = u_wt_l[idb_i]
                if wtb_p is None:
                    wtb_p = bool(part_b.watertight)
                    u_wt_l[idb_i] = wtb_p
                has_int_ov_p = pos_ov_p if (wta_p and wtb_p) else True
            else:
                has_int_ov_p = pos_ov_p

            use_gpu = (
                dev_a != "numpy"
                and dev_b != "numpy"
                and dev_a == dev_b
                and wp_ready
            )
            if not use_gpu:
                cpu_items.append(
                    (idx, part_a, part_b, off, qa, qb, delta, aabb_gaps_l[idx], has_int_ov_p, pos_ov_p)
                )
                continue

            d_a = u_diag_l[ida_i]
            d_b = u_diag_l[idb_i]
            item = _BatchPairItem(
                orig_idx=idx,
                part_a=part_a,
                part_b=part_b,
                offset_a=off,
                qa=qa,
                qb=qb,
                delta=delta,
                aabb_gap=aabb_gaps_l[idx],
                has_interior_aabb_overlap=has_int_ov_p,
                pos_aabb_ov=pos_ov_p,
                scene_diag_f32=sdiag_l[pos],
                safe_eps_b=4.0 * eps_b + 1.0e-4,
                max_pen_r=(d_a if d_a >= d_b else d_b) + 1.0,
                surf_tol_a=max(2.0 * eps_a, 1.0e-5),
                surf_tol_b=max(2.0 * eps_b, 1.0e-5),
            )
            dev_groups.setdefault(dev_a, []).append(item)

        if cpu_items:
            cpu_md = (
                (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
                if max_dist_mm is not None
                else None
            )
            # Pre-warm CPU BVH + kdtree + watertight + rep_verts on unique parts once (parallel if >= 4)
            cpu_u_map: dict[int, GpuBvhPart] = {}
            for _, _, _, _, qa_c, qb_c, _, _, _, _ in cpu_items:
                cpu_u_map[id(qa_c)] = qa_c
                cpu_u_map[id(qb_c)] = qb_c
            cpu_u_parts = list(cpu_u_map.values())

            def _warm_cpu_part(p_c: GpuBvhPart) -> None:
                _, bvh_c = p_c._get_cpu_bvh()
                bvh_c.get_kdtree()
                if check_penetration:
                    _ = p_c.watertight
                    _ = p_c._rep_verts_mm
                    _ = p_c._pen_pts_mm

            n_w_warm = min(_cpu_worker_count(max_workers=2), len(cpu_u_parts)) if len(cpu_u_parts) >= 4 else 1
            warm_pool = _get_cpu_pool(n_w_warm, max_workers=2) if n_w_warm > 1 else None
            if warm_pool is not None:
                w_buckets: list[list[GpuBvhPart]] = [[] for _ in range(n_w_warm)]
                for wi_p, p_c in enumerate(cpu_u_parts):
                    w_buckets[wi_p % n_w_warm].append(p_c)

                def _warm_cpu_bucket(b_parts: list[GpuBvhPart]) -> None:
                    for p_c in b_parts:
                        _warm_cpu_part(p_c)

                list(warm_pool.map(_warm_cpu_bucket, [b for b in w_buckets if b]))
            else:
                for p_c in cpu_u_parts:
                    _warm_cpu_part(p_c)

            def _eval_cpu_chunk(
                chunk_entries: list[
                    tuple[int, GpuBvhPart, GpuBvhPart, np.ndarray, GpuBvhPart, GpuBvhPart, np.ndarray, float, bool, bool]
                ]
            ) -> list[tuple[int, PairDistanceResult]]:
                out_c: list[tuple[int, PairDistanceResult]] = []
                for entry in chunk_entries:
                    t_c0 = time.perf_counter()
                    orig_i, part_a_c, part_b_c, off_c, qa_c, qb_c, delta_c, gap_c, int_ov_c, pos_ov_c = entry
                    ta_c, bvh_a_c = qa_c._get_cpu_bvh()
                    tb_c, bvh_b_c = qb_c._get_cpu_bvh()
                    d_min, act_c = _cpu_dual_bvh_distance(
                        ta_c, bvh_a_c, tb_c, bvh_b_c, offset_a=delta_c, max_dist=cpu_md
                    )
                    d_min = max(gap_c, d_min)
                    mp_c = 0.0
                    hc_c = False
                    if check_penetration and int_ov_c:
                        mp_c = _cpu_penetration_depth(qa_c, qb_c, delta_c, min_dist_hint=d_min)
                        if d_min <= 1.0e-5 and mp_c == 0.0:
                            hc_c = _cpu_strict_interior_crossing(qa_c, qb_c, delta_c)
                        if mp_c <= max(qa_c.bvh_eps_mm, qb_c.bvh_eps_mm) * 2.0 and d_min > 1.0e-5:
                            mp_c = 0.0
                        if d_min <= 1.0e-9 and mp_c == 0.0:
                            sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                                qa_c, qb_c, delta_c
                            )
                            if sh_pen > 0.0:
                                mp_c = sh_pen
                            if sh_cross:
                                hc_c = True
                        if hc_c and mp_c == 0.0:
                            mp_c = _cpu_crossing_penetration_depth_fp64(qa_c, qb_c, delta_c)
                    signed_c = -mp_c if mp_c > 0.0 else d_min
                    ub_c = float("inf") if (cpu_md is not None and d_min >= cpu_md - 1.0e-12) else d_min
                    need_bool_c = (
                        compute_overlap_volume
                        and (
                            mp_c > 0.0
                            or hc_c
                            or (
                                pos_ov_c
                                and d_min <= 1.0e-9
                                and part_a_c.watertight
                                and part_b_c.watertight
                            )
                        )
                    )
                    out_c.append((
                        orig_i,
                        pdr_cls(
                            d_min,
                            mp_c,
                            signed_c,
                            d_min,
                            ub_c,
                            act_c,
                            (time.perf_counter() - t_c0) * 1.0e3,
                            hc_c,
                            None if need_bool_c else (0.0 if compute_overlap_volume else None),
                        ),
                    ))
                return out_c

            n_w_b = min(_cpu_worker_count(max_workers=2), len(cpu_items) // 2) if len(cpu_items) >= 4 else 1
            pair_pool = _get_cpu_pool(n_w_b, max_workers=2) if n_w_b > 1 else None
            if pair_pool is not None:
                c_buckets: list[list[Any]] = [[] for _ in range(n_w_b)]
                for bi_c, it_c in enumerate(cpu_items):
                    c_buckets[bi_c % n_w_b].append(it_c)
                done_cpu = [r for ch in pair_pool.map(_eval_cpu_chunk, [b for b in c_buckets if b]) for r in ch]
            else:
                done_cpu = _eval_cpu_chunk(cpu_items)

            if compute_overlap_volume:
                entry_by_idx = {e[0]: e for e in cpu_items}
                for orig_i, r_c in done_cpu:
                    if r_c.overlap_mm3 is None:
                        _, part_a_c, part_b_c, off_c, qa_c, qb_c, delta_c, _, _, _ = entry_by_idx[orig_i]
                        ov_c = overlap_volume_mm3(part_a_c, part_b_c, offset_a_mm=off_c)
                        hc_out = r_c.has_strict_crossing
                        mp_out = r_c.max_penetration_mm
                        sg_out = r_c.signed_clearance_mm
                        if math.isfinite(ov_c) and ov_c > 0.0 and mp_out == 0.0:
                            hc_out = True
                            mp_out = _cpu_crossing_penetration_depth_fp64(qa_c, qb_c, delta_c)
                            sg_out = -mp_out
                        r_c = pdr_cls(
                            r_c.min_distance_mm,
                            mp_out,
                            sg_out,
                            r_c.lower_bound_mm,
                            r_c.upper_bound_mm,
                            r_c.n_bvh_active_tris,
                            r_c.wall_ms,
                            hc_out,
                            ov_c,
                        )
                    results[orig_i] = r_c
            else:
                for orig_i, r_c in done_cpu:
                    results[orig_i] = r_c

    for dev, items in dev_groups.items():
        if not dev.startswith("cuda") and len(items) >= 4:
            n_w = min(_cpu_worker_count(), len(items) // 2)
            cpu_b_pool = _get_cpu_pool(n_w) if n_w > 1 else None
        else:
            cpu_b_pool = None
        if cpu_b_pool is not None:
            # Pre-warm shared Warp CPU caches on main thread before parallel chunk dispatch
            _wk_cpu = _get_warp_kernels()
            _ensure_warp_module_loaded(next(iter(_wk_cpu.values())), dev)
            seen_u: set[int] = set()
            for it_w in items:
                for p_w in (it_w.qa, it_w.qb):
                    pid_w = id(p_w)
                    if pid_w not in seen_u:
                        seen_u.add(pid_w)
                        _ = _get_part_vert_max_edge_f32(p_w)
                        if check_penetration:
                            _ = p_w.watertight
                            _ = p_w._rep_verts_mm
                            _ = p_w._wp_pen_pts_f64
            # Round-robin balance pairs across workers so heavy pairs spread evenly
            buckets: list[list[_BatchPairItem]] = [[] for _ in range(n_w)]
            for b_i, it_w in enumerate(items):
                buckets[b_i % n_w].append(it_w)

            def _run_cpu_chunk(sub_items: list[_BatchPairItem]) -> None:
                _run_batch_device_group(
                    dev,
                    sub_items,
                    results,
                    check_penetration=check_penetration,
                    max_dist_mm=max_dist_mm,
                    exact=exact,
                    compute_overlap_volume=False,
                    n_streams=1,
                    has_offsets=bool(off_idx_list),
                )

            list(cpu_b_pool.map(_run_cpu_chunk, [b for b in buckets if b]))
            if compute_overlap_volume:
                for it_w in items:
                    r_w = results[it_w.orig_idx]
                    assert r_w is not None
                    need_bool_w = (
                        r_w.max_penetration_mm > 0.0
                        or r_w.has_strict_crossing
                        or (
                            it_w.pos_aabb_ov
                            and r_w.min_distance_mm <= 1.0e-9
                            and it_w.part_a.watertight
                            and it_w.part_b.watertight
                        )
                    )
                    ov_w = (
                        overlap_volume_mm3(it_w.part_a, it_w.part_b, offset_a_mm=it_w.offset_a)
                        if need_bool_w
                        else 0.0
                    )
                    hc_w = r_w.has_strict_crossing
                    mp_w = r_w.max_penetration_mm
                    sg_w = r_w.signed_clearance_mm
                    if math.isfinite(ov_w) and ov_w > 0.0 and mp_w == 0.0:
                        hc_w = True
                        mp_w = _cpu_crossing_penetration_depth_fp64(it_w.qa, it_w.qb, it_w.delta)
                        sg_w = -mp_w
                    results[it_w.orig_idx] = pdr_cls(
                        r_w.min_distance_mm,
                        mp_w,
                        sg_w,
                        r_w.lower_bound_mm,
                        r_w.upper_bound_mm,
                        r_w.n_bvh_active_tris,
                        r_w.wall_ms,
                        hc_w,
                        ov_w,
                    )
        else:
            _run_batch_device_group(
                dev,
                items,
                results,
                check_penetration=check_penetration,
                max_dist_mm=max_dist_mm,
                exact=exact,
                compute_overlap_volume=compute_overlap_volume,
                n_streams=n_streams,
                has_offsets=bool(off_idx_list),
            )

    return [r for r in results if r is not None]

def pair_distance_poses_gpu(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    transforms_a: np.ndarray | Sequence[np.ndarray | Sequence[Sequence[float]]],
    *,
    transforms_b: np.ndarray | Sequence[np.ndarray | Sequence[Sequence[float]]] | None = None,
    max_dist_mm: float | None = None,
    exact: bool = True,
    check_penetration: bool = True,
    compute_overlap_volume: bool = False,
    n_streams: int | None = None,
    _stage_timings: dict[str, float] | None = None,
    _precomputed_exact_d: np.ndarray | None = None,
    _precomputed_active: np.ndarray | None = None,
) -> list[PairDistanceResult]:
    """Zero-refit batched multi-pose FP64 GPU distance, penetration & crossing sweep."""
    _ = n_streams  # Reserved for compatibility; 2D batched pose kernels saturate all SMs in 1 launch
    t_total0 = time.perf_counter()
    max_dist_mm = _validate_max_dist_mm(max_dist_mm)
    max_coord_a = _part_max_coord_mm(part_a)
    Ta_all = _as_rigid_transforms_batch(transforms_a, max_coord_mm=max_coord_a)
    n_poses = int(Ta_all.shape[0])
    if n_poses == 0:
        return []
    if transforms_b is None:
        Tb_all = None
        R_ab_all = np.ascontiguousarray(Ta_all[:, :3, :3], dtype=np.float64)
        t_ab_all = np.ascontiguousarray(Ta_all[:, :3, 3], dtype=np.float64)
    else:
        max_coord_b = _part_max_coord_mm(part_b)
        Tb_all = _as_rigid_transforms_batch(
            transforms_b, expected_n=n_poses, max_coord_mm=max_coord_b
        )
        RbT = np.transpose(Tb_all[:, :3, :3], (0, 2, 1))
        R_ab_all = np.ascontiguousarray(np.matmul(RbT, Ta_all[:, :3, :3]), dtype=np.float64)
        same_rot = np.all(Ta_all[:, :3, :3] == Tb_all[:, :3, :3], axis=(1, 2))
        if np.any(same_rot):
            R_ab_all[same_rot] = _EYE3_F64
        non_same = np.flatnonzero(~same_rot)
        if non_same.size > 0:
            sub_r = R_ab_all[non_same]
            sub_gram = np.matmul(sub_r.transpose(0, 2, 1), sub_r)
            sub_err = np.max(np.abs(sub_gram - _EYE3_F64), axis=(1, 2))
            rel_scale_ab = max(1.0, float(max_coord_a), float(max_coord_b))
            rel_proj_tol = 1.0e-11 / rel_scale_ab
            need_rel = np.flatnonzero(sub_err > rel_proj_tol)
            if need_rel.size > 0:
                idx_fix = non_same[need_rel]
                u_r, _, vt_r = np.linalg.svd(R_ab_all[idx_fix])
                r_fix = np.matmul(u_r, vt_r)
                neg_d = np.linalg.det(r_fix) < 0.0
                if np.any(neg_d):
                    u_r[neg_d, :, 2] = -u_r[neg_d, :, 2]
                    r_fix = np.matmul(u_r, vt_r)
                R_ab_all[idx_fix] = r_fix
        diff_t = Ta_all[:, :3, 3] - Tb_all[:, :3, 3]
        t_ab_all = np.ascontiguousarray(np.matmul(RbT, diff_t[:, :, None])[:, :, 0], dtype=np.float64)

    R_ba_all = np.ascontiguousarray(np.transpose(R_ab_all, (0, 2, 1)), dtype=np.float64)
    t_ba_all = np.ascontiguousarray(-np.matmul(R_ba_all, t_ab_all[:, :, None])[:, :, 0], dtype=np.float64)

    # Vectorized dual-frame OBB-to-AABB broadphase across all N poses
    c_a = 0.5 * (part_a.aabb_min_mm + part_a.aabb_max_mm)
    h_a = 0.5 * (part_a.aabb_max_mm - part_a.aabb_min_mm)
    c_b = 0.5 * (part_b.aabb_min_mm + part_b.aabb_max_mm)
    h_b = 0.5 * (part_b.aabb_max_mm - part_b.aabb_min_mm)

    c_ab = (R_ab_all @ c_a) + t_ab_all
    h_ab = np.abs(R_ab_all) @ h_a
    lo_a_b = c_ab - h_ab
    hi_a_b = c_ab + h_ab

    c_ba = (R_ba_all @ c_b) + t_ba_all
    h_ba = np.abs(R_ba_all) @ h_b
    lo_b_a = c_ba - h_ba
    hi_b_a = c_ba + h_ba

    sep_b = np.maximum(lo_a_b - part_b.aabb_max_mm[None, :], part_b.aabb_min_mm[None, :] - hi_a_b)
    sep_a = np.maximum(lo_b_a - part_a.aabb_max_mm[None, :], part_a.aabb_min_mm[None, :] - hi_b_a)
    diff_b = np.maximum(0.0, sep_b)
    diff_a = np.maximum(0.0, sep_a)
    gap_b = np.sqrt(np.sum(diff_b * diff_b, axis=1))
    gap_a = np.sqrt(np.sum(diff_a * diff_a, axis=1))
    aabb_gaps = np.maximum(gap_b, gap_a)

    ov_b = -np.max(sep_b, axis=1)
    ov_a = -np.max(sep_a, axis=1)
    both_wt_poses = (bool(part_a.watertight) and bool(part_b.watertight)) if check_penetration else True
    pos_aabb_ov_arr = (ov_b > 0.0) & (ov_a > 0.0)
    if both_wt_poses:
        has_interior_overlaps = pos_aabb_ov_arr
    else:
        has_interior_overlaps = (ov_b >= -1.0e-7) & (ov_a >= -1.0e-7)

    results: list[PairDistanceResult | None] = [None] * n_poses
    all_active = False
    if max_dist_mm is None:
        all_active = True
        idx_arr = np.arange(n_poses, dtype=np.int32)
        n_active = n_poses
    else:
        far_mask = aabb_gaps > (max(0.0, float(max_dist_mm)) + 1.0e-12)
        if not np.any(far_mask):
            all_active = True
            idx_arr = np.arange(n_poses, dtype=np.int32)
            n_active = n_poses
        else:
            far_idx = np.flatnonzero(far_mask)
            ub_far_all = np.linalg.norm(
                np.maximum(
                    np.abs(hi_a_b[far_idx] - part_b.aabb_min_mm[None, :]),
                    np.abs(part_b.aabb_max_mm[None, :] - lo_a_b[far_idx]),
                ),
                axis=1,
            )
            ov_far = 0.0 if compute_overlap_volume else None
            for fi, g_val, ub_val in zip(far_idx.tolist(), aabb_gaps[far_idx].tolist(), ub_far_all.tolist()):
                results[fi] = PairDistanceResult(
                    min_distance_mm=g_val,
                    max_penetration_mm=0.0,
                    signed_clearance_mm=g_val,
                    lower_bound_mm=g_val,
                    upper_bound_mm=ub_val,
                    n_bvh_active_tris=0,
                    wall_ms=0.0,
                    has_strict_crossing=False,
                    overlap_mm3=ov_far,
                )
            idx_arr = np.flatnonzero(~far_mask).astype(np.int32)
            n_active = int(idx_arr.size)
            if n_active == 0:
                return [r for r in results if r is not None]

    if part_a.n_bvh_tris <= part_b.n_bvh_tris:
        qa, qb, R_q_all, t_q_all, R_inv_all, t_inv_all = part_a, part_b, R_ab_all, t_ab_all, R_ba_all, t_ba_all
        lo_q_all, hi_q_all = lo_a_b, hi_a_b
    else:
        qa, qb, R_q_all, t_q_all, R_inv_all, t_inv_all = part_b, part_a, R_ba_all, t_ba_all, R_ab_all, t_ab_all
        lo_q_all, hi_q_all = lo_b_a, hi_b_a

    use_gpu = (
        qa.device != "numpy"
        and qb.device != "numpy"
        and qa.device == qb.device
        and warp_available()
        and wp is not None
    )

    if not use_gpu:
        ta_raw, bvh_a_raw = qa._get_cpu_bvh()
        tb_raw, bvh_b_raw = qb._get_cpu_bvh()
        bvh_a_raw.get_kdtree()
        bvh_b_raw.get_kdtree()
        if check_penetration:
            _ = qa.watertight
            _ = qb.watertight
            _ = qa._rep_verts_mm
            _ = qb._rep_verts_mm
            _ = qa._pen_pts_mm
            _ = qb._pen_pts_mm
        cpu_md = (
            (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
            if max_dist_mm is not None
            else None
        )
        eps_noise = max(qa.bvh_eps_mm, qb.bvh_eps_mm) * 2.0
        pdr_cls = PairDistanceResult
        active_indices = idx_arr.tolist()

        def _eval_pose_chunk_np(pose_indices: list[int]) -> list[tuple[int, PairDistanceResult]]:
            out_chunk: list[tuple[int, PairDistanceResult]] = []
            for p_i in pose_indices:
                t_p0 = time.perf_counter()
                R_p = R_q_all[p_i]
                t_p = t_q_all[p_i]
                rot_arg = None if np.array_equal(R_p, _EYE3_F64) else R_p
                d_min, act_p = _cpu_dual_bvh_distance(
                    ta_raw, bvh_a_raw, tb_raw, bvh_b_raw, offset_a=t_p, rot_a=rot_arg, max_dist=cpu_md
                )
                d_min = max(float(aabb_gaps[p_i]), d_min)
                mp_p = 0.0
                hc_p = False
                if check_penetration and bool(has_interior_overlaps[p_i]):
                    mp_p = _cpu_penetration_depth(qa, qb, t_p, rot=rot_arg, min_dist_hint=d_min)
                    if d_min <= 1.0e-5 and mp_p == 0.0:
                        hc_p = _cpu_strict_interior_crossing(qa, qb, t_p, rot=rot_arg)
                    if mp_p <= eps_noise and d_min > 1.0e-5:
                        mp_p = 0.0
                    if d_min <= 1.0e-9 and mp_p == 0.0:
                        sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                            qa, qb, t_p, rot=rot_arg
                        )
                        if sh_pen > 0.0:
                            mp_p = sh_pen
                        if sh_cross:
                            hc_p = True
                    if hc_p and mp_p == 0.0:
                        mp_p = _cpu_crossing_penetration_depth_fp64(qa, qb, t_p, rot=rot_arg)
                signed_p = -mp_p if mp_p > 0.0 else d_min
                ub_p = float("inf") if (cpu_md is not None and d_min >= cpu_md - 1.0e-12) else d_min
                need_bool_p = compute_overlap_volume and (
                    mp_p > 0.0
                    or hc_p
                    or (both_wt_poses and bool(pos_aabb_ov_arr[p_i]) and d_min <= 1.0e-9)
                )
                out_chunk.append((
                    p_i,
                    pdr_cls(
                        d_min,
                        mp_p,
                        signed_p,
                        d_min,
                        ub_p,
                        act_p,
                        (time.perf_counter() - t_p0) * 1.0e3,
                        hc_p,
                        None if need_bool_p else (0.0 if compute_overlap_volume else None),
                    ),
                ))
            return out_chunk

        n_w_np = min(_cpu_worker_count(), max(1, n_active // 2)) if n_active >= 4 else 1
        pose_pool_np = _get_cpu_pool(n_w_np) if n_w_np > 1 else None
        if pose_pool_np is not None:
            pose_buckets: list[list[int]] = [[] for _ in range(n_w_np)]
            for k_b, p_i in enumerate(active_indices):
                pose_buckets[k_b % n_w_np].append(p_i)
            done_chunks = list(pose_pool_np.map(_eval_pose_chunk_np, [b for b in pose_buckets if b]))
            flat_done = [item for ch in done_chunks for item in ch]
        else:
            flat_done = _eval_pose_chunk_np(active_indices)

        if compute_overlap_volume:
            for p_i, r_p in flat_done:
                if r_p.overlap_mm3 is None:
                    ov_p = overlap_volume_mm3(
                        part_a,
                        part_b,
                        transform_a=Ta_all[p_i],
                        transform_b=None if Tb_all is None else Tb_all[p_i],
                    )
                    hc_p_out = r_p.has_strict_crossing
                    mp_p_out = r_p.max_penetration_mm
                    sg_p_out = r_p.signed_clearance_mm
                    if math.isfinite(ov_p) and ov_p > 0.0 and mp_p_out == 0.0:
                        hc_p_out = True
                        R_p_ov = R_q_all[p_i]
                        rot_p_ov = None if np.array_equal(R_p_ov, _EYE3_F64) else R_p_ov
                        mp_p_out = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q_all[p_i], rot=rot_p_ov)
                        sg_p_out = -mp_p_out
                    r_p = pdr_cls(
                        r_p.min_distance_mm,
                        mp_p_out,
                        sg_p_out,
                        r_p.lower_bound_mm,
                        r_p.upper_bound_mm,
                        r_p.n_bvh_active_tris,
                        r_p.wall_ms,
                        hc_p_out,
                        ov_p,
                    )
                results[p_i] = r_p
        else:
            for p_i, r_p in flat_done:
                results[p_i] = r_p
        return [r for r in results if r is not None]

    # Multi-threaded Warp CPU pose sweep (releases GIL; per-thread _PoseBatchGpuState)
    if (
        not qa.device.startswith("cuda")
        and _stage_timings is None
        and n_active >= 8
    ):
        n_w_cpu = min(_cpu_worker_count(), max(1, n_active // 4))
        cpu_pose_pool = _get_cpu_pool(n_w_cpu) if n_w_cpu > 1 else None
    else:
        cpu_pose_pool = None

    if cpu_pose_pool is not None:
        # Pre-warm all shared read-only part caches once on the main thread
        _wk_pose_cpu = _get_warp_kernels()
        _ensure_warp_module_loaded(next(iter(_wk_pose_cpu.values())), qa.device)
        if check_penetration:
            _ = qa.watertight
            _ = qb.watertight
            _ = qa._rep_verts_mm
            _ = qb._rep_verts_mm
            _ = qa._wp_rep_verts_f64
            _ = qb._wp_rep_verts_f64
        _ = qa._wp_pen_pts_f64
        _ = qb._wp_pen_pts_f64
        _ = _get_part_pen_pts_f32(qa)
        _ = _get_part_pen_pts_f32(qb)
        _ = _get_part_tri_frames_f32(qa)
        _ = _get_part_tri_frames_f32(qb)
        if exact:
            _ = _get_part_tri_clusters_f32(qa)
        if check_penetration and np.any(has_interior_overlaps[idx_arr]):
            _ = _get_part_pen_clusters_f32(qa)
            _ = _get_part_pen_clusters_f32(qb)

        lb_ratio = 0.0 if exact else 0.5
        pdr_cls = PairDistanceResult
        step_p = (n_active + n_w_cpu - 1) // n_w_cpu
        pose_ranges = [
            (s, min(n_active, s + step_p))
            for s in range(0, n_active, step_p)
        ]

        def _run_warp_cpu_pose_slice(ab: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            s0, s1 = ab
            sub_i = idx_arr[s0:s1]
            ex_d, mp, lb, ub, act, cross = _run_poses_gpu_chunk(
                qa,
                qb,
                np.ascontiguousarray(R_q_all[sub_i], dtype=np.float64),
                np.ascontiguousarray(t_q_all[sub_i], dtype=np.float64),
                aabb_gaps[sub_i],
                has_interior_overlaps[sub_i],
                R_inv_chunk=np.ascontiguousarray(R_inv_all[sub_i], dtype=np.float64),
                t_inv_chunk=np.ascontiguousarray(t_inv_all[sub_i], dtype=np.float64),
                check_penetration=check_penetration,
                max_dist_mm=max_dist_mm,
                exact=exact,
                lb_shortcut_ratio=lb_ratio,
                stage_timings=None,
            )
            return sub_i, ex_d, mp, lb, ub, act, cross

        slice_outs = list(cpu_pose_pool.map(_run_warp_cpu_pose_slice, pose_ranges))
        per_ms = ((time.perf_counter() - t_total0) * 1.0e3) / float(max(1, n_active))
        for sub_i, ex_d, mp, lb, ub, act, cross in slice_outs:
            for orig_i, d_v, mp_v, lb_v, ub_v, act_v, hc_v in zip(
                sub_i.tolist(),
                ex_d.tolist(),
                mp.tolist(),
                lb.tolist(),
                ub.tolist(),
                act.tolist(),
                cross.tolist(),
            ):
                if (
                    check_penetration
                    and bool(has_interior_overlaps[orig_i])
                    and d_v <= 1.0e-9
                    and mp_v == 0.0
                ):
                    R_s = R_q_all[orig_i]
                    rot_s = None if np.array_equal(R_s, _EYE3_F64) else R_s
                    sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                        qa, qb, t_q_all[orig_i], rot=rot_s
                    )
                    if sh_pen > 0.0:
                        mp_v = sh_pen
                    if sh_cross:
                        hc_v = True
                if check_penetration and hc_v and mp_v == 0.0:
                    R_c = R_q_all[orig_i]
                    rot_c = None if np.array_equal(R_c, _EYE3_F64) else R_c
                    mp_v = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q_all[orig_i], rot=rot_c)
                sg_v = -mp_v if mp_v > 0.0 else d_v
                if compute_overlap_volume:
                    need_bool_s = (
                        mp_v > 0.0
                        or hc_v
                        or (both_wt_poses and bool(pos_aabb_ov_arr[orig_i]) and d_v <= 1.0e-9)
                    )
                    ov = (
                        overlap_volume_mm3(
                            part_a,
                            part_b,
                            transform_a=Ta_all[orig_i],
                            transform_b=None if Tb_all is None else Tb_all[orig_i],
                        )
                        if need_bool_s
                        else 0.0
                    )
                    if math.isfinite(ov) and ov > 0.0 and mp_v == 0.0:
                        hc_v = True
                        R_c2 = R_q_all[orig_i]
                        rot_c2 = None if np.array_equal(R_c2, _EYE3_F64) else R_c2
                        mp_v = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q_all[orig_i], rot=rot_c2)
                        sg_v = -mp_v
                else:
                    ov = None
                results[orig_i] = pdr_cls(d_v, mp_v, sg_v, lb_v, ub_v, act_v, per_ms, hc_v, ov)
        return results  # type: ignore[return-value]

    # Auto-compute int32-safe & VRAM-bounded chunk size (accounts for fine-leaf cluster launch expansion)
    n_va_cnt = int(qa._wp_verts_f64.shape[0]) if qa._wp_verts_f64 is not None else int(qa._bvh_verts_mm.shape[0])
    n_vb_cnt = int(qb._wp_verts_f64.shape[0]) if qb._wp_verts_f64 is not None else int(qb._bvh_verts_mm.shape[0])
    n_pa_cnt = int(qa._wp_pen_pts_f64.shape[0]) if qa._wp_pen_pts_f64 is not None else int(qa._pen_pts_mm.shape[0])
    n_pb_cnt = int(qb._wp_pen_pts_f64.shape[0]) if qb._wp_pen_pts_f64 is not None else int(qb._pen_pts_mm.shape[0])
    ca_cached = getattr(qa, "_k4_tri_clusters_cache", None)
    pa_cached = getattr(qa, "_k4_pen_clusters_cache", None)
    pb_cached = getattr(qb, "_k4_pen_clusters_cache", None)
    tri_launch_bound = max(
        2 * qa.n_bvh_tris,
        int(ca_cached["n_fine"]) * _TRI_FINE_LEAF if ca_cached is not None else 0,
    )
    pen_launch_bound = max(
        4 * n_pa_cnt,
        4 * n_pb_cnt,
        int(pa_cached["n_fine"]) * 32 if pa_cached is not None else 0,
        int(pb_cached["n_fine"]) * 32 if pb_cached is not None else 0,
    )
    max_items = max(tri_launch_bound, n_va_cnt, n_vb_cnt, pen_launch_bound, 1)
    chunk_cap = max(1, min(1024, 2_000_000_000 // max_items))
    if not exact:
        vram_cap = max(1, (64 * 1024 * 1024) // max(1, 8 * qa.n_bvh_tris))
        chunk_cap = min(chunk_cap, vram_cap)

    lb_ratio = 0.0 if exact else 0.5
    pdr_cls = PairDistanceResult

    for start in range(0, n_active, chunk_cap):
        end = min(start + chunk_cap, n_active)
        if all_active:
            R_c = R_q_all[start:end]
            t_c = t_q_all[start:end]
            Ri_c = R_inv_all[start:end]
            ti_c = t_inv_all[start:end]
            lo_q_c = lo_q_all[start:end]
            hi_q_c = hi_q_all[start:end]
            gaps_c = aabb_gaps[start:end]
            ov_c = has_interior_overlaps[start:end]
            pre_d_c = None if _precomputed_exact_d is None else _precomputed_exact_d[start:end]
            pre_a_c = None if _precomputed_active is None else _precomputed_active[start:end]
        else:
            sub_idx = idx_arr[start:end]
            R_c = np.ascontiguousarray(R_q_all[sub_idx], dtype=np.float64)
            t_c = np.ascontiguousarray(t_q_all[sub_idx], dtype=np.float64)
            Ri_c = np.ascontiguousarray(R_inv_all[sub_idx], dtype=np.float64)
            ti_c = np.ascontiguousarray(t_inv_all[sub_idx], dtype=np.float64)
            lo_q_c = lo_q_all[sub_idx]
            hi_q_c = hi_q_all[sub_idx]
            gaps_c = aabb_gaps[sub_idx]
            ov_c = has_interior_overlaps[sub_idx]
            pre_d_c = None if _precomputed_exact_d is None else _precomputed_exact_d[sub_idx]
            pre_a_c = None if _precomputed_active is None else _precomputed_active[sub_idx]
        ex_d, mp, lb, ub, act, cross = _run_poses_gpu_chunk(
            qa,
            qb,
            R_c,
            t_c,
            gaps_c,
            ov_c,
            R_inv_chunk=Ri_c,
            t_inv_chunk=ti_c,
            lo_q_in_b=lo_q_c,
            hi_q_in_b=hi_q_c,
            check_penetration=check_penetration,
            max_dist_mm=max_dist_mm,
            exact=exact,
            lb_shortcut_ratio=lb_ratio,
            stage_timings=_stage_timings,
            precomputed_exact_d=pre_d_c,
            precomputed_active=pre_a_c,
        )
        per_ms = ((time.perf_counter() - t_total0) * 1.0e3) / float(max(1, n_active))
        iter_idx = range(start, end) if all_active else sub_idx.tolist()
        cuda_both_wt = qa.device.startswith("cuda") and bool(qa.watertight) and bool(qb.watertight)
        # Fast path when no pose requires CPU shallow/crossing/boolean post-processing (99.9% of sweeps!)
        if (
            not compute_overlap_volume
            and not np.any(cross)
            and (
                (not check_penetration)
                or cuda_both_wt
                or not np.any(ov_c & (ex_d <= 1.0e-9) & (mp == 0.0))
            )
        ):
            sg_arr = np.where(mp > 0.0, -mp, ex_d)
            for orig_i, d_v, mp_v, sg_v, lb_v, ub_v, act_v in zip(
                iter_idx,
                ex_d.tolist(),
                mp.tolist(),
                sg_arr.tolist(),
                lb.tolist(),
                ub.tolist(),
                act.tolist(),
            ):
                results[orig_i] = pdr_cls(d_v, mp_v, sg_v, lb_v, ub_v, act_v, per_ms, False, None)
            continue
        for loc_i, orig_i in enumerate(iter_idx):
            d_v = float(ex_d[loc_i])
            mp_v = float(mp[loc_i])
            lb_v = float(lb[loc_i])
            ub_v = float(ub[loc_i])
            act_v = int(act[loc_i])
            hc_v = bool(cross[loc_i])
            if (
                check_penetration
                and bool(has_interior_overlaps[orig_i])
                and d_v <= 1.0e-9
                and mp_v == 0.0
                and not cuda_both_wt
            ):
                R_s = R_q_all[orig_i]
                rot_s = None if np.array_equal(R_s, _EYE3_F64) else R_s
                sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                    qa, qb, t_q_all[orig_i], rot=rot_s
                )
                if sh_pen > 0.0:
                    mp_v = sh_pen
                if sh_cross:
                    hc_v = True
            if check_penetration and hc_v and mp_v == 0.0:
                R_c = R_q_all[orig_i]
                rot_c = None if np.array_equal(R_c, _EYE3_F64) else R_c
                mp_v = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q_all[orig_i], rot=rot_c)
            sg_v = -mp_v if mp_v > 0.0 else d_v
            if compute_overlap_volume:
                need_bool_g = (
                    mp_v > 0.0
                    or hc_v
                    or (both_wt_poses and bool(pos_aabb_ov_arr[orig_i]) and d_v <= 1.0e-9)
                )
                if need_bool_g:
                    ov: float | None = overlap_volume_mm3(
                        part_a,
                        part_b,
                        transform_a=Ta_all[orig_i],
                        transform_b=None if Tb_all is None else Tb_all[orig_i],
                    )
                    if ov is not None and math.isfinite(ov) and ov > 0.0 and mp_v == 0.0:
                        hc_v = True
                        R_c2 = R_q_all[orig_i]
                        rot_c2 = None if np.array_equal(R_c2, _EYE3_F64) else R_c2
                        mp_v = _cpu_crossing_penetration_depth_fp64(qa, qb, t_q_all[orig_i], rot=rot_c2)
                        sg_v = -mp_v
                else:
                    ov = 0.0
            else:
                ov = None
            results[orig_i] = pdr_cls(d_v, mp_v, sg_v, lb_v, ub_v, act_v, per_ms, hc_v, ov)

    return results  # type: ignore[return-value]


class _MegaPoseState:
    """Per-device persistent cluster/plane slabs & pose queues for multi-pair rigid pose sweeps."""

    def __init__(self, device: str) -> None:
        self.device: str = device
        self.is_cuda: bool = str(device).startswith("cuda")
        # Persistent cluster slab (qa parts)
        self.c_cap: int = 0
        self.c_used: int = 0
        self.f_cap: int = 0
        self.f_used: int = 0
        self.st_cap: int = 0
        self.st_used: int = 0
        self.c_map: dict[int, tuple[Any, int, int, int, int, int, int, int, int]] = {}
        self.pack_c_center: Any = None
        self.pack_c_half: Any = None
        self.pack_c_fstart: Any = None
        self.pack_c_fcount: Any = None
        self.pack_f_center: Any = None
        self.pack_f_half: Any = None
        self.pack_l_start: Any = None
        self.pack_l_count: Any = None
        self.pack_s_tris: Any = None
        self.pack_s_tri_n: Any = None
        # Persistent plane slab (qb parts)
        self.pl_cap: int = 0
        self.pl_used: int = 0
        self.pl_map: dict[int, tuple[Any, int, int, int, int]] = {}
        self.pack_tri_pl: Any = None
        # Pose chunk buffers (stride-4 xforms)
        self.p_cap: int = 0
        self.xform_f64: Any = None
        self.xform_f32: Any = None
        self.meta_f32: Any = None
        self.h_xform_f64: Any = None
        self.h_xform_f32: Any = None
        self.h_meta_f32: Any = None
        self.h_xform_f64_np: Any = None
        self.h_xform_f32_np: Any = None
        self.h_meta_f32_np: Any = None
        self.bounds_flat: Any = None
        self.active_cnt: Any = None
        self.max_pen: Any = None
        self.has_cross: Any = None
        self.h_bounds: Any = None
        self.h_max_pen: Any = None
        self.h_bounds_np: Any = None
        self.h_max_pen_np: Any = None
        self.h_scalar_i32: Any = None
        self.h_scalar_i32_np: Any = None
        # Stage queues
        self.cf_cnt: Any = None
        self.cf_queue: Any = None
        self.cf_cap: int = 0
        self.cl_cnt: Any = None
        self.cl_queue: Any = None
        self.cl_cap: int = 0
        self.rp_cnt: Any = None
        self.rp_queue: Any = None
        self.rp_cap: int = 0
        self.p_cnt: Any = None
        self.p_queue: Any = None
        self.p_qcap: int = 0
        # Batched cold cluster sort scratch (2x for CUB double-buffered radix sort)
        self.bsort_cap: int = 0
        self.bsort_keys_u64: Any = None
        self.bsort_vals_i32: Any = None
        # GPU-native rigid transform validation + dual-frame OBB prep buffers
        self.prep_cap: int = 0
        self.h_ta_raw_f64: Any = None
        self.h_ta_raw_np: Any = None
        self.d_ta_raw_f64: Any = None
        self.all_xform_f64: Any = None
        self.all_xform_f32: Any = None
        self.all_meta_f32: Any = None
        self.all_gaps_f64: Any = None
        self.all_far_ub_f64: Any = None
        self.all_flags_u8: Any = None
        self.h_gaps_f64: Any = None
        self.h_gaps_np: Any = None
        self.h_far_ub_f64: Any = None
        self.h_far_ub_np: Any = None
        self.h_flags_u8: Any = None
        self.h_flags_np: Any = None
        self.prep_err_i32: Any = None
        # GPU Wave-B containment filter output queues
        self.wb_cap: int = 0
        self.wb_cnt: Any = None
        self.wb_pts: Any = None
        self.wb_slot: Any = None
        self.wb_dst: Any = None
        self.wb_maxr: Any = None

    def ensure_pose_cap(self, n_g: int) -> None:
        if n_g > self.p_cap:
            cap = max(256, 1 << (max(1, n_g) - 1).bit_length())
            self.xform_f64 = wp.empty(4 * cap, dtype=wp.vec3d, device=self.device)
            self.xform_f32 = wp.empty(4 * cap, dtype=wp.vec3f, device=self.device)
            self.meta_f32 = wp.empty(4 * cap, dtype=wp.float32, device=self.device)
            self.h_xform_f64 = wp.empty(4 * cap, dtype=wp.vec3d, device="cpu", pinned=self.is_cuda)
            self.h_xform_f32 = wp.empty(4 * cap, dtype=wp.vec3f, device="cpu", pinned=self.is_cuda)
            self.h_meta_f32 = wp.empty(4 * cap, dtype=wp.float32, device="cpu", pinned=self.is_cuda)
            self.h_xform_f64_np = self.h_xform_f64.numpy().reshape(cap, 4, 3)
            self.h_xform_f32_np = self.h_xform_f32.numpy().reshape(cap, 4, 3)
            self.h_meta_f32_np = self.h_meta_f32.numpy().reshape(cap, 4)
            self.bounds_flat = wp.empty(3 * cap, dtype=wp.float64, device=self.device)
            self.active_cnt = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.max_pen = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.has_cross = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.h_bounds = wp.empty(3 * cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_max_pen = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_bounds_np = self.h_bounds.numpy().reshape(cap, 3)
            self.h_max_pen_np = self.h_max_pen.numpy()
            self.p_cap = cap
        if self.h_scalar_i32 is None:
            self.h_scalar_i32 = wp.empty(1, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_scalar_i32_np = self.h_scalar_i32.numpy()
            self.cf_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.cl_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.rp_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.p_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)

    def read_i32(self, arr: Any) -> int:
        if self.is_cuda:
            wp.copy(self.h_scalar_i32, arr, count=1)
            wp.synchronize_device(self.device)
            return int(self.h_scalar_i32_np[0])
        return int(arr.numpy()[0])

    def ensure_cf(self, n: int) -> None:
        if self.cf_queue is None or n > self.cf_cap:
            cap = max(524_288, 1 << (max(1, n) - 1).bit_length())
            self.cf_queue = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.cf_cap = cap

    def ensure_cl(self, n: int) -> None:
        if self.cl_queue is None or n > self.cl_cap:
            cap = max(524_288, 1 << (max(1, n) - 1).bit_length())
            self.cl_queue = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.cl_cap = cap

    def ensure_rp(self, n: int) -> None:
        if self.rp_queue is None or n > self.rp_cap:
            cap = max(524_288, 1 << (max(1, n) - 1).bit_length())
            self.rp_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.rp_cap = cap

    def ensure_pq(self, n: int) -> None:
        if self.p_queue is None or n > self.p_qcap:
            cap = max(262_144, 1 << (max(1, n) - 1).bit_length())
            self.p_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.p_qcap = cap

    def ensure_cluster_slab(self, nc: int, nf: int, nst: int, *, preserve: bool) -> None:
        if nc > self.c_cap:
            cap = max(4096, 1 << (max(1, nc) - 1).bit_length())
            n_cc = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            n_ch = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            n_fs = wp.empty(cap, dtype=wp.int32, device=self.device)
            n_fc = wp.empty(cap, dtype=wp.int32, device=self.device)
            if preserve and self.c_used > 0 and self.pack_c_center is not None:
                wp.copy(n_cc, self.pack_c_center, count=self.c_used)
                wp.copy(n_ch, self.pack_c_half, count=self.c_used)
                wp.copy(n_fs, self.pack_c_fstart, count=self.c_used)
                wp.copy(n_fc, self.pack_c_fcount, count=self.c_used)
            self.pack_c_center, self.pack_c_half, self.pack_c_fstart, self.pack_c_fcount = n_cc, n_ch, n_fs, n_fc
            self.c_cap = cap
        if nf > self.f_cap:
            cap = max(32768, 1 << (max(1, nf) - 1).bit_length())
            n_fc2 = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            n_fh = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            n_ls = wp.empty(cap, dtype=wp.int32, device=self.device)
            n_lc = wp.empty(cap, dtype=wp.int32, device=self.device)
            if preserve and self.f_used > 0 and self.pack_f_center is not None:
                wp.copy(n_fc2, self.pack_f_center, count=self.f_used)
                wp.copy(n_fh, self.pack_f_half, count=self.f_used)
                wp.copy(n_ls, self.pack_l_start, count=self.f_used)
                wp.copy(n_lc, self.pack_l_count, count=self.f_used)
            self.pack_f_center, self.pack_f_half, self.pack_l_start, self.pack_l_count = n_fc2, n_fh, n_ls, n_lc
            self.f_cap = cap
        if nst > self.st_cap:
            cap = max(65536, 1 << (max(1, nst) - 1).bit_length())
            n_st = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            n_sn = wp.empty(cap, dtype=wp.vec3f, device=self.device)
            if preserve and self.st_used > 0 and self.pack_s_tris is not None:
                wp.copy(n_st, self.pack_s_tris, count=self.st_used)
                wp.copy(n_sn, self.pack_s_tri_n, count=self.st_used)
            self.pack_s_tris, self.pack_s_tri_n = n_st, n_sn
            self.st_cap = cap

    def ensure_pl_slab(self, npl: int, *, preserve: bool) -> None:
        if npl > self.pl_cap:
            cap = max(65536, 1 << (max(1, npl) - 1).bit_length())
            n_pl = wp.empty(cap, dtype=wp.vec4f, device=self.device)
            if preserve and self.pl_used > 0 and self.pack_tri_pl is not None:
                wp.copy(n_pl, self.pack_tri_pl, count=self.pl_used)
            self.pack_tri_pl = n_pl
            self.pl_cap = cap

    def ensure_batch_sort(self, n: int) -> None:
        if n > self.bsort_cap:
            cap = max(65536, 1 << (max(1, n) - 1).bit_length())
            self.bsort_keys_u64 = wp.empty(2 * cap, dtype=wp.uint64, device=self.device)
            self.bsort_vals_i32 = wp.empty(2 * cap, dtype=wp.int32, device=self.device)
            self.bsort_cap = cap

    def ensure_prep_cap(self, n: int) -> None:
        if n > self.prep_cap:
            cap = max(4096, 1 << (max(1, n) - 1).bit_length())
            self.h_ta_raw_f64 = wp.empty(16 * cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_ta_raw_np = self.h_ta_raw_f64.numpy().reshape(cap, 4, 4)
            self.d_ta_raw_f64 = wp.empty(16 * cap, dtype=wp.float64, device=self.device)
            self.all_xform_f64 = wp.empty(4 * cap, dtype=wp.vec3d, device=self.device)
            self.all_xform_f32 = wp.empty(4 * cap, dtype=wp.vec3f, device=self.device)
            self.all_meta_f32 = wp.empty(4 * cap, dtype=wp.float32, device=self.device)
            self.all_gaps_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.all_far_ub_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.all_flags_u8 = wp.empty(cap, dtype=wp.uint8, device=self.device)
            self.h_gaps_f64 = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_gaps_np = self.h_gaps_f64.numpy()
            self.h_far_ub_f64 = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_far_ub_np = self.h_far_ub_f64.numpy()
            self.h_flags_u8 = wp.empty(cap, dtype=wp.uint8, device="cpu", pinned=self.is_cuda)
            self.h_flags_np = self.h_flags_u8.numpy()
            self.prep_cap = cap
        if self.prep_err_i32 is None:
            self.prep_err_i32 = wp.zeros(1, dtype=wp.int32, device=self.device)
        if self.h_scalar_i32 is None:
            self.h_scalar_i32 = wp.empty(1, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_scalar_i32_np = self.h_scalar_i32.numpy()

    def ensure_wb_cap(self, n: int) -> None:
        if self.wb_cnt is None:
            self.wb_cnt = wp.zeros(1, dtype=wp.int32, device=self.device)
        if n > self.wb_cap:
            cap = max(8192, 1 << (max(1, n) - 1).bit_length())
            self.wb_pts = wp.empty(cap, dtype=wp.vec3d, device=self.device)
            self.wb_slot = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.wb_dst = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.wb_maxr = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.wb_cap = cap


_MEGA_POSE_STATES: dict[str, _MegaPoseState] = {}


def _get_mega_pose_state(device: str) -> _MegaPoseState:
    with _STATE_MAP_LOCK:
        ms = _MEGA_POSE_STATES.get(device)
        if ms is None:
            ms = _MegaPoseState(device)
            _MEGA_POSE_STATES[device] = ms
        return ms


def pair_distance_poses_batch_gpu(
    items: Sequence[
        tuple[GpuBvhPart, GpuBvhPart, np.ndarray]
        | tuple[GpuBvhPart, GpuBvhPart, np.ndarray, np.ndarray | None]
    ],
    *,
    max_dist_mm: float = 0.0,
    exact: bool = True,
    check_penetration: bool = True,
    compute_overlap_volume: bool = False,
    return_arrays: bool = False,
) -> list[Any]:
    """Mega-batched multi-pair SE(3) rigid pose sweep across many `(part_a, part_b, T_a[, T_b])` pairs.

    Packs all active part pairs and their rigid pose sweeps into ONE GPU cluster-screen -> BVH -> FP32 ->
    FP64 -> Wave-B pipeline (6 CUDA syncs total instead of ~5 per pair), and automatically delegates any
    touching, crossing, penetrating, or non-watertight pose to `pair_distance_poses_gpu` for exact Wave C/D.

    When `return_arrays=False` (default), returns `list[list[PairDistanceResult]]` matching
    `pair_distance_poses_gpu`. When `return_arrays=True`, returns one `(min_dist, max_pen, signed_clr,
    has_cross)` tuple of 1D NumPy arrays per item with zero per-pose Python object overhead.
    """
    max_dist_mm = _validate_max_dist_mm(max_dist_mm)
    n_items = len(items)
    if n_items == 0:
        return []

    def _fallback_all() -> list[Any]:
        out_fb: list[Any] = []
        for entry in items:
            pa, pb = entry[0], entry[1]
            ta = entry[2]
            tb = entry[3] if len(entry) >= 4 else None
            rs = pair_distance_poses_gpu(
                pa,
                pb,
                ta,
                transforms_b=tb,
                max_dist_mm=max_dist_mm,
                exact=exact,
                check_penetration=check_penetration,
                compute_overlap_volume=compute_overlap_volume,
            )
            if return_arrays:
                d_a = np.fromiter((r.min_distance_mm for r in rs), dtype=np.float64, count=len(rs))
                mp_a = np.fromiter((r.max_penetration_mm for r in rs), dtype=np.float64, count=len(rs))
                sg_a = np.fromiter((r.signed_clearance_mm for r in rs), dtype=np.float64, count=len(rs))
                hc_a = np.fromiter((r.has_strict_crossing for r in rs), dtype=bool, count=len(rs))
                out_fb.append((d_a, mp_a, sg_a, hc_a))
            else:
                out_fb.append(rs)
        return out_fb

    first_dev = items[0][0].device
    if (
        not exact
        or not str(first_dev).startswith("cuda")
        or not warp_available()
        or wp is None
        or n_items <= 1
    ):
        return _fallback_all()

    # Check all parts live on the same CUDA device and normalize transforms
    part_to_u: dict[int, int] = {}
    u_parts: list[GpuBvhPart] = []
    item_ua = np.empty(n_items, dtype=np.int32)
    item_ub = np.empty(n_items, dtype=np.int32)
    item_n = np.empty(n_items, dtype=np.int32)
    raw_ta_list: list[np.ndarray] = []
    raw_tb_list: list[np.ndarray | None] = []
    all_tb_none = True
    for idx, entry in enumerate(items):
        pa, pb = entry[0], entry[1]
        if pa.device != first_dev or pb.device != first_dev:
            return _fallback_all()
        ta_raw = np.asarray(entry[2], dtype=np.float64)
        tb_raw = None if (len(entry) < 4 or entry[3] is None) else np.asarray(entry[3], dtype=np.float64)
        if ta_raw.ndim != 3 or ta_raw.shape[1:] != (4, 4):
            return _fallback_all()
        if tb_raw is not None:
            all_tb_none = False
            if tb_raw.ndim != 3 or tb_raw.shape != ta_raw.shape:
                return _fallback_all()
        ua = part_to_u.get(id(pa))
        if ua is None:
            ua = len(u_parts)
            part_to_u[id(pa)] = ua
            u_parts.append(pa)
        ub = part_to_u.get(id(pb))
        if ub is None:
            ub = len(u_parts)
            part_to_u[id(pb)] = ub
            u_parts.append(pb)
        item_ua[idx] = ua
        item_ub[idx] = ub
        item_n[idx] = int(ta_raw.shape[0])
        raw_ta_list.append(ta_raw)
        raw_tb_list.append(tb_raw)

    tot_poses = int(np.sum(item_n))
    if tot_poses == 0:
        if return_arrays:
            e_f = np.empty(0, dtype=np.float64)
            e_b = np.empty(0, dtype=bool)
            return [(e_f.copy(), e_f.copy(), e_f.copy(), e_b.copy()) for _ in range(n_items)]
        return [[] for _ in range(n_items)]

    t_total0 = time.perf_counter()
    dev = first_dev
    eff_max_dist: float | None = (
        (float(max_dist_mm) if float(max_dist_mm) > 0.0 else 2.0e-4)
        if max_dist_mm is not None
        else None
    )
    init_ub_f64 = eff_max_dist if eff_max_dist is not None else 1.0e30
    need_pre_ub = bool(eff_max_dist is None or eff_max_dist > 0.15)
    n_u = len(u_parts)
    max_coord_all = max((_part_max_coord_mm(p) for p in u_parts), default=1.0)

    # Global per-part & per-pose metadata arrays (oriented up front so qa has <= tris than qb!)
    u_lo = np.array([p.aabb_min_mm for p in u_parts], dtype=np.float64)
    u_hi = np.array([p.aabb_max_mm for p in u_parts], dtype=np.float64)
    u_orig = np.array([p.origin_mm for p in u_parts], dtype=np.float64)
    u_diag = np.array([float(p.diag_mm) for p in u_parts], dtype=np.float64)
    u_eps = np.array([float(p.bvh_eps_mm) for p in u_parts], dtype=np.float64)
    u_nt = np.array([int(p.n_bvh_tris) for p in u_parts], dtype=np.int32)
    u_wt = np.array([bool(p.watertight) for p in u_parts], dtype=bool) if check_penetration else np.ones(n_u, dtype=bool)
    u_vol = np.array([float(p.signed_volume_mm3) for p in u_parts], dtype=np.float64)
    u_ncomp = np.array([int(p.n_components) for p in u_parts], dtype=np.int32)
    u_max_ext = np.max(u_hi - u_lo, axis=1)

    item_off = np.zeros(n_items + 1, dtype=np.int32)
    np.cumsum(item_n, out=item_off[1:])
    pose_item_idx = np.repeat(np.arange(n_items, dtype=np.int32), item_n)

    swap_item = u_nt[item_ua] > u_nt[item_ub]
    item_qa = np.where(swap_item, item_ub, item_ua)
    item_qb = np.where(swap_item, item_ua, item_ub)
    pose_qa = np.repeat(item_qa, item_n)
    pose_qb = np.repeat(item_qb, item_n)
    pose_sw = np.repeat(swap_item, item_n)
    both_wt_pose = u_wt[pose_qa] & u_wt[pose_qb]

    k_wk = _get_warp_kernels()
    _ensure_warp_module_loaded(k_wk["mega_pose_coarse_emit"], dev)
    bstate = _get_batch_gpu_state(dev)
    mstate = _get_mega_pose_state(dev)

    # Fast GPU-native FP64 rigid validation + swap + dual-frame OBB broadphase + xform/meta pack
    # for large all_tb_none CUDA batches (>= 2048 poses): avoids >140 MB CPU NumPy temp churn!
    gpu_xforms_ready = False
    R_q_all: np.ndarray | None = None
    t_q_all: np.ndarray | None = None
    R_inv_all: np.ndarray | None = None
    t_inv_all: np.ndarray | None = None
    lo_q_b: np.ndarray | None = None
    hi_q_b: np.ndarray | None = None
    out_min_ub = np.full(tot_poses, np.inf, dtype=np.float64)

    if all_tb_none and str(dev).startswith("cuda") and tot_poses >= 2048:
        proj_tol_g = (
            1.0e-11 / max(1.0, float(max_coord_all))
            if (math.isfinite(max_coord_all) and max_coord_all > 0.0)
            else 0.0
        )
        max_dist_lim_g = (max(0.0, float(max_dist_mm)) + 1.0e-12) if max_dist_mm is not None else -1.0
        eff_max_g = float(eff_max_dist) if eff_max_dist is not None else -1.0
        with bstate.lock:
            mstate.ensure_prep_cap(tot_poses)
            h_ta = mstate.h_ta_raw_np[:tot_poses]
            pos_t = 0
            for arr_ta in raw_ta_list:
                n_a_i = int(arr_ta.shape[0])
                if n_a_i > 0:
                    h_ta[pos_t : pos_t + n_a_i] = arr_ta
                    pos_t += n_a_i
            wp.copy(mstate.d_ta_raw_f64, mstate.h_ta_raw_f64, count=16 * tot_poses)
            mstate.prep_err_i32.zero_()
            wp.launch(
                k_wk["mega_pose_validate_broadphase_f64"],
                dim=tot_poses,
                inputs=[
                    mstate.d_ta_raw_f64,
                    wp.array(pose_qa, dtype=wp.int32, device=dev),
                    wp.array(pose_qb, dtype=wp.int32, device=dev),
                    wp.array(pose_sw.astype(np.uint8), dtype=wp.uint8, device=dev),
                    wp.array(u_lo, dtype=wp.vec3d, device=dev),
                    wp.array(u_hi, dtype=wp.vec3d, device=dev),
                    wp.array(u_orig, dtype=wp.vec3d, device=dev),
                    wp.array(u_diag, dtype=wp.float64, device=dev),
                    wp.array(u_eps, dtype=wp.float64, device=dev),
                    wp.array(u_wt.astype(np.uint8), dtype=wp.uint8, device=dev),
                    wp.float64(max_coord_all),
                    wp.float64(proj_tol_g),
                    wp.float64(max_dist_lim_g),
                    wp.float64(eff_max_g),
                    mstate.all_xform_f64,
                    mstate.all_xform_f32,
                    mstate.all_meta_f32,
                    mstate.all_gaps_f64,
                    mstate.all_far_ub_f64,
                    mstate.all_flags_u8,
                    mstate.prep_err_i32,
                ],
                device=dev,
            )
            wp.copy(mstate.h_scalar_i32, mstate.prep_err_i32, count=1)
            wp.copy(mstate.h_gaps_f64, mstate.all_gaps_f64, count=tot_poses)
            wp.copy(mstate.h_flags_u8, mstate.all_flags_u8, count=tot_poses)
            wp.synchronize_device(dev)
            prep_err = int(mstate.h_scalar_i32_np[0])
            if prep_err == 0:
                aabb_gaps = mstate.h_gaps_np[:tot_poses].copy()
                flags_u8 = mstate.h_flags_np[:tot_poses].copy()
                far_mask = (flags_u8 & np.uint8(1)) != 0
                int_ov_pose = (flags_u8 & np.uint8(2)) != 0
                pos_ov_pose = (flags_u8 & np.uint8(4)) != 0
                any_far = bool(np.any(far_mask))
                if any_far:
                    wp.copy(mstate.h_far_ub_f64, mstate.all_far_ub_f64, count=tot_poses)
                    wp.synchronize_device(dev)
                    out_min_ub[far_mask] = mstate.h_far_ub_np[:tot_poses][far_mask]
                gpu_xforms_ready = True

    if not gpu_xforms_ready:
        # Batch-validate rigid transforms on CPU (also handles ValueError & SVD polar fallback)
        if all_tb_none:
            Ta_cat = _as_rigid_transforms_batch(
                np.concatenate(raw_ta_list, axis=0), max_coord_mm=max_coord_all, copy=False
            )
            R_ab_all = np.ascontiguousarray(Ta_cat[:, :3, :3], dtype=np.float64)
            t_ab_all = np.ascontiguousarray(Ta_cat[:, :3, 3], dtype=np.float64)
        else:
            R_ab_parts: list[np.ndarray] = []
            t_ab_parts: list[np.ndarray] = []
            for idx in range(n_items):
                if item_n[idx] == 0:
                    continue
                Ta_i = _as_rigid_transforms_batch(raw_ta_list[idx], max_coord_mm=max_coord_all)
                tb_i = raw_tb_list[idx]
                if tb_i is None:
                    R_ab_parts.append(Ta_i[:, :3, :3])
                    t_ab_parts.append(Ta_i[:, :3, 3])
                else:
                    Tb_i = _as_rigid_transforms_batch(tb_i, expected_n=int(item_n[idx]), max_coord_mm=max_coord_all)
                    RbT = np.transpose(Tb_i[:, :3, :3], (0, 2, 1))
                    R_rel = np.matmul(RbT, Ta_i[:, :3, :3])
                    diff_t = Ta_i[:, :3, 3] - Tb_i[:, :3, 3]
                    t_rel = np.matmul(RbT, diff_t[:, :, None])[:, :, 0]
                    R_ab_parts.append(R_rel)
                    t_ab_parts.append(t_rel)
            R_ab_all = np.ascontiguousarray(np.concatenate(R_ab_parts, axis=0), dtype=np.float64)
            t_ab_all = np.ascontiguousarray(np.concatenate(t_ab_parts, axis=0), dtype=np.float64)

        u_c = 0.5 * (u_lo + u_hi)
        u_h = 0.5 * (u_hi - u_lo)
        if np.any(pose_sw):
            sw_idx = np.flatnonzero(pose_sw)
            R_sw = np.transpose(R_ab_all[sw_idx], (0, 2, 1))
            t_sw = -np.matmul(R_sw, t_ab_all[sw_idx, :, None])[:, :, 0]
            R_ab_all[sw_idx] = R_sw
            t_ab_all[sw_idx] = t_sw
        R_q_all = R_ab_all
        t_q_all = t_ab_all
        R_inv_all = np.transpose(R_q_all, (0, 2, 1))  # zero-copy view!
        t_inv_all = -np.matmul(R_inv_all, t_q_all[:, :, None])[:, :, 0]

        # Vectorized dual-frame OBB broadphase across ALL tot_poses in the oriented (qa -> qb) frame!
        abs_R_q = np.abs(R_q_all)
        c_qb = np.matmul(R_q_all, u_c[pose_qa][:, :, None])[:, :, 0] + t_q_all
        h_qb = np.matmul(abs_R_q, u_h[pose_qa][:, :, None])[:, :, 0]
        lo_q_b = c_qb - h_qb
        hi_q_b = c_qb + h_qb

        c_bq = np.matmul(R_inv_all, u_c[pose_qb][:, :, None])[:, :, 0] + t_inv_all
        h_bq = np.matmul(np.transpose(abs_R_q, (0, 2, 1)), u_h[pose_qb][:, :, None])[:, :, 0]
        lo_b_q = c_bq - h_bq
        hi_b_q = c_bq + h_bq

        sep_b = np.maximum(lo_q_b - u_hi[pose_qb], u_lo[pose_qb] - hi_q_b)
        sep_a = np.maximum(lo_b_q - u_hi[pose_qa], u_lo[pose_qa] - hi_b_q)
        diff_b = np.maximum(0.0, sep_b)
        diff_a = np.maximum(0.0, sep_a)
        aabb_gaps = np.maximum(
            np.sqrt(diff_b[:, 0] * diff_b[:, 0] + diff_b[:, 1] * diff_b[:, 1] + diff_b[:, 2] * diff_b[:, 2]),
            np.sqrt(diff_a[:, 0] * diff_a[:, 0] + diff_a[:, 1] * diff_a[:, 1] + diff_a[:, 2] * diff_a[:, 2]),
        )
        ov_b = -np.max(sep_b, axis=1)
        ov_a = -np.max(sep_a, axis=1)
        pos_ov_pose = (ov_b > 0.0) & (ov_a > 0.0)
        int_ov_pose = np.where(both_wt_pose, pos_ov_pose, (ov_b >= -1.0e-7) & (ov_a >= -1.0e-7))

        if max_dist_mm is None:
            far_mask = np.zeros(tot_poses, dtype=bool)
            any_far = False
        else:
            far_mask = aabb_gaps > (max(0.0, float(max_dist_mm)) + 1.0e-12)
            any_far = bool(np.any(far_mask))
        if any_far:
            fi = np.flatnonzero(far_mask)
            far_d = np.maximum(np.abs(hi_q_b[fi] - u_lo[pose_qb[fi]]), np.abs(u_hi[pose_qb[fi]] - lo_q_b[fi]))
            out_min_ub[fi] = np.sqrt(far_d[:, 0] * far_d[:, 0] + far_d[:, 1] * far_d[:, 1] + far_d[:, 2] * far_d[:, 2])

    # Global output arrays
    out_exact_d = aabb_gaps.copy()
    out_max_pen = np.zeros(tot_poses, dtype=np.float64)
    out_min_lb = aabb_gaps.copy()
    out_active = np.zeros(tot_poses, dtype=np.int32)
    out_cross = np.zeros(tot_poses, dtype=bool)
    out_ov: np.ndarray | None = np.zeros(tot_poses, dtype=np.float64) if compute_overlap_volume else None

    active_mask = ~far_mask
    if (not any_far) or np.any(active_mask):
        # Build compact active-item list: (k_i, qa_u, qb_u, g_idxs_or_None, s0, s1)
        act_items: list[tuple[int, int, int, np.ndarray | None, int, int]] = []
        used_qa: set[int] = set()
        used_qb: set[int] = set()
        fallback_by_item: dict[int, list[int]] = {}
        overflow_items: set[int] = set()
        item_off_l = item_off.tolist()
        item_qa_l = item_qa.tolist()
        item_qb_l = item_qb.tolist()
        u_nt_l = u_nt.tolist()
        if not any_far:
            for k_i in range(n_items):
                s0, s1 = item_off_l[k_i], item_off_l[k_i + 1]
                if s1 <= s0:
                    continue
                qa_u, qb_u = item_qa_l[k_i], item_qb_l[k_i]
                if u_nt_l[qa_u] <= 0 or u_nt_l[qb_u] <= 0:
                    fallback_by_item.setdefault(k_i, []).extend(range(s1 - s0))
                    overflow_items.add(k_i)
                    continue
                act_items.append((k_i, qa_u, qb_u, None, s0, s1))
                used_qa.add(qa_u)
                used_qb.add(qb_u)
        else:
            for k_i in range(n_items):
                s0, s1 = item_off_l[k_i], item_off_l[k_i + 1]
                if s1 <= s0:
                    continue
                sub_m = active_mask[s0:s1]
                if not np.any(sub_m):
                    continue
                qa_u, qb_u = item_qa_l[k_i], item_qb_l[k_i]
                if u_nt_l[qa_u] <= 0 or u_nt_l[qb_u] <= 0:
                    loc_idx = np.flatnonzero(sub_m).astype(np.int32)
                    fallback_by_item.setdefault(k_i, []).extend(loc_idx.tolist())
                    overflow_items.add(k_i)
                    continue
                if bool(np.all(sub_m)):
                    act_items.append((k_i, qa_u, qb_u, None, s0, s1))
                else:
                    loc_idx = np.flatnonzero(sub_m).astype(np.int32)
                    act_items.append((k_i, qa_u, qb_u, loc_idx + s0, s0, s1))
                used_qa.add(qa_u)
                used_qb.add(qb_u)

        # Note: k_wk, bstate, mstate already initialized above; on CUDA we build cold clusters & planes
        # directly into mstate slabs in 6 batched launches (zero per-part radix sorts or wp.copy loops!).
        with bstate.lock:
            # 1. Ensure all active unique parts are in bstate's persistent geometry slab (0 copies if warm!)
            u_v_off = np.zeros(n_u, dtype=np.int32)
            u_v_cnt = np.zeros(n_u, dtype=np.int32)
            u_t_off = np.zeros(n_u, dtype=np.int32)
            u_mesh_ids = np.zeros(n_u, dtype=np.uint64)
            u_lof = np.ascontiguousarray(u_lo - u_orig, dtype=np.float32)
            u_hif = np.ascontiguousarray(u_hi - u_orig, dtype=np.float32)
            u_surf_tol = np.maximum(2.0 * u_eps, 1.0e-5)

            active_u = sorted(used_qa | used_qb)
            miss_g: list[tuple[int, GpuBvhPart, int, int]] = []
            add_v = 0
            add_t = 0
            slab_map = bstate.slab_map
            for u in active_u:
                part = u_parts[u]
                nv = int(part._wp_verts_f64.shape[0])
                nt = int(part.n_bvh_tris)
                u_v_cnt[u] = nv
                u_mesh_ids[u] = np.uint64(int(part._wp_mesh.id))
                ent = slab_map.get(id(part))
                gver = int(getattr(part, "_geom_version", 0))
                if (
                    ent is not None
                    and ent[0]() is part
                    and ent[2] == nv
                    and ent[4] == nt
                    and ent[5] == id(part._wp_verts_f64)
                    and ent[6] == id(part._wp_tris_i32)
                    and ent[7] == gver
                ):
                    u_v_off[u] = ent[1]
                    u_t_off[u] = ent[3]
                else:
                    miss_g.append((u, part, nv, nt))
                    add_v += nv
                    add_t += nt

            if miss_g:
                if bstate.slab_v_used + add_v > 16_000_000 or bstate.slab_t_used + add_t > 32_000_000:
                    slab_map.clear()
                    bstate.slab_v_used = 0
                    bstate.slab_t_used = 0
                    miss_g = [(u, u_parts[u], int(u_parts[u]._wp_verts_f64.shape[0]), int(u_parts[u].n_bvh_tris)) for u in active_u]
                    add_v = sum(x[2] for x in miss_g)
                    add_t = sum(x[3] for x in miss_g)
                    bstate.ensure_pack_geom(add_v, add_t, preserve_slab=False)
                else:
                    bstate.ensure_pack_geom(bstate.slab_v_used + add_v, bstate.slab_t_used + add_t, preserve_slab=True)
                v_slab_start = bstate.slab_v_used
                miss_vo_l: list[int] = []
                miss_to_l: list[int] = []
                miss_nt_l: list[int] = []
                for u, part, nv, nt in miss_g:
                    vo = bstate.slab_v_used
                    to = bstate.slab_t_used
                    u_v_off[u] = vo
                    u_t_off[u] = to
                    bstate.slab_v_used += nv
                    bstate.slab_t_used += nt
                    if nv > 0:
                        wp.copy(bstate.pack_verts_f64, part._wp_verts_f64, dest_offset=vo, src_offset=0, count=nv)
                        wp.copy(bstate.pack_pts_f32, part._wp_points_f32, dest_offset=vo, src_offset=0, count=nv)
                    if nt > 0:
                        wp.copy(bstate.pack_tris_i32, part._wp_tris_i32, dest_offset=to, src_offset=0, count=nt)
                        miss_vo_l.append(vo)
                        miss_to_l.append(to)
                        miss_nt_l.append(nt)
                    slab_map[id(part)] = (
                        weakref.ref(part),
                        vo,
                        nv,
                        to,
                        nt,
                        id(part._wp_verts_f64),
                        id(part._wp_tris_i32),
                        int(getattr(part, "_geom_version", 0)),
                    )
                if bstate.slab_v_used > v_slab_start:
                    gpu_batch_compute_slab_vmax_f32(
                        np.asarray(miss_vo_l, dtype=np.int32),
                        np.asarray(miss_to_l, dtype=np.int32),
                        np.asarray(miss_nt_l, dtype=np.int32),
                        v_slab_start,
                        bstate.slab_v_used - v_slab_start,
                        bstate.pack_verts_f64,
                        bstate.pack_tris_i32,
                        bstate.pack_vmax_f32,
                        dev,
                    )

            # 2. Ensure qa tri_clusters are in mstate's persistent cluster slab (batched 5-launch GPU build!)
            fine_leaf = int(_TRI_FINE_LEAF)
            coarse_group = 32
            u_c_off = np.zeros(n_u, dtype=np.int32)
            u_c_cnt = np.zeros(n_u, dtype=np.int32)
            u_f_off = np.zeros(n_u, dtype=np.int32)
            u_st_off = np.zeros(n_u, dtype=np.int32)
            miss_c: list[tuple[int, GpuBvhPart, int, int, int]] = []
            add_c = 0
            add_f = 0
            add_st = 0
            for qa_u in used_qa:
                part = u_parts[qa_u]
                nst = int(part.n_bvh_tris)
                nf = max(1, (nst + fine_leaf - 1) // fine_leaf)
                nc = max(1, (nf + coarse_group - 1) // coarse_group)
                u_c_cnt[qa_u] = nc
                gver = int(getattr(part, "_geom_version", 0))
                ent = mstate.c_map.get(id(part))
                if (
                    ent is not None
                    and ent[0]() is part
                    and ent[2] == nc
                    and ent[4] == nf
                    and ent[6] == nst
                    and ent[8] == gver
                ):
                    u_c_off[qa_u] = ent[1]
                    u_f_off[qa_u] = ent[3]
                    u_st_off[qa_u] = ent[5]
                else:
                    miss_c.append((qa_u, part, nc, nf, nst))
                    add_c += nc
                    add_f += nf
                    add_st += nst

            if miss_c:
                if mstate.st_used + add_st > 24_000_000:
                    mstate.c_map.clear()
                    mstate.c_used = 0
                    mstate.f_used = 0
                    mstate.st_used = 0
                    miss_c = []
                    add_c = 0
                    add_f = 0
                    add_st = 0
                    for qa_u in used_qa:
                        part = u_parts[qa_u]
                        nst = int(part.n_bvh_tris)
                        nf = max(1, (nst + fine_leaf - 1) // fine_leaf)
                        nc = max(1, (nf + coarse_group - 1) // coarse_group)
                        miss_c.append((qa_u, part, nc, nf, nst))
                        add_c += nc
                        add_f += nf
                        add_st += nst
                    mstate.ensure_cluster_slab(add_c, add_f, add_st, preserve=False)
                else:
                    mstate.ensure_cluster_slab(mstate.c_used + add_c, mstate.f_used + add_f, mstate.st_used + add_st, preserve=True)
                n_mc = len(miss_c)
                c_base = mstate.c_used
                f_base = mstate.f_used
                st_base = mstate.st_used
                mc_st_off = np.empty(n_mc, dtype=np.int32)
                mc_f_off = np.empty(n_mc, dtype=np.int32)
                mc_c_off = np.empty(n_mc, dtype=np.int32)
                mc_v_off = np.empty(n_mc, dtype=np.int32)
                mc_t_off = np.empty(n_mc, dtype=np.int32)
                mc_nt = np.empty(n_mc, dtype=np.int32)
                mc_nf = np.empty(n_mc, dtype=np.int32)
                mc_lo_rel = np.empty((n_mc, 3), dtype=np.float32)
                mc_inv_span = np.empty((n_mc, 3), dtype=np.float32)
                mc_pad_half = np.empty(n_mc, dtype=np.float32)
                rel_st = 0
                rel_f = 0
                rel_c = 0
                for mi, (qa_u, part, nc, nf, nst) in enumerate(miss_c):
                    co, fo, sto = c_base + rel_c, f_base + rel_f, st_base + rel_st
                    u_c_off[qa_u], u_f_off[qa_u], u_st_off[qa_u] = co, fo, sto
                    mc_st_off[mi] = rel_st
                    mc_f_off[mi] = rel_f
                    mc_c_off[mi] = rel_c
                    mc_v_off[mi] = int(u_v_off[qa_u])
                    mc_t_off[mi] = int(u_t_off[qa_u])
                    mc_nt[mi] = nst
                    mc_nf[mi] = nf
                    lo_r = u_lo[qa_u] - u_orig[qa_u]
                    hi_r = u_hi[qa_u] - u_orig[qa_u]
                    sp_r = np.maximum(hi_r - lo_r, 1.0e-12)
                    mc_lo_rel[mi] = lo_r.astype(np.float32)
                    mc_inv_span[mi] = (1023.0 / sp_r).astype(np.float32)
                    mc_pad_half[mi] = float(1.0e-5 * max(1.0, float(u_diag[qa_u])))
                    rel_st += nst
                    rel_f += nf
                    rel_c += nc
                    mstate.c_map[id(part)] = (
                        weakref.ref(part),
                        co,
                        nc,
                        fo,
                        nf,
                        sto,
                        nst,
                        -1,
                        int(getattr(part, "_geom_version", 0)),
                    )
                mstate.c_used += add_c
                mstate.f_used += add_f
                mstate.st_used += add_st

                if add_st > 0:
                    mstate.ensure_batch_sort(add_st)
                    mc_st_off_wp = wp.array(mc_st_off, dtype=wp.int32, device=dev)
                    mc_f_off_wp = wp.array(mc_f_off, dtype=wp.int32, device=dev)
                    mc_c_off_wp = wp.array(mc_c_off, dtype=wp.int32, device=dev)
                    mc_v_off_wp = wp.array(mc_v_off, dtype=wp.int32, device=dev)
                    mc_t_off_wp = wp.array(mc_t_off, dtype=wp.int32, device=dev)
                    mc_nt_wp = wp.array(mc_nt, dtype=wp.int32, device=dev)
                    mc_nf_wp = wp.array(mc_nf, dtype=wp.int32, device=dev)
                    mc_lo_wp = wp.array(mc_lo_rel, dtype=wp.vec3f, device=dev)
                    mc_inv_wp = wp.array(mc_inv_span, dtype=wp.vec3f, device=dev)
                    mc_pad_wp = wp.array(mc_pad_half, dtype=wp.float32, device=dev)

                    wp.launch(
                        k_wk["mega_batch_tri_hilbert_u64"],
                        dim=add_st,
                        inputs=[
                            wp.int32(n_mc),
                            mc_st_off_wp,
                            mc_v_off_wp,
                            mc_t_off_wp,
                            mc_nt_wp,
                            mc_lo_wp,
                            mc_inv_wp,
                            bstate.pack_pts_f32,
                            bstate.pack_tris_i32,
                            mstate.bsort_keys_u64,
                            mstate.bsort_vals_i32,
                        ],
                        device=dev,
                    )
                    end_bit_c = 30 + (0 if n_mc <= 1 else (n_mc - 1).bit_length())
                    wp.utils.radix_sort_pairs(
                        mstate.bsort_keys_u64,
                        mstate.bsort_vals_i32,
                        add_st,
                        begin_bit=0,
                        end_bit=end_bit_c,
                    )
                    wp.launch(
                        k_wk["mega_batch_permute_tris_n_slab"],
                        dim=add_st,
                        inputs=[
                            wp.int32(n_mc),
                            wp.int32(st_base),
                            mc_st_off_wp,
                            mc_v_off_wp,
                            mc_t_off_wp,
                            mstate.bsort_vals_i32,
                            bstate.pack_verts_f64,
                            bstate.pack_tris_i32,
                            mstate.pack_s_tris,
                            mstate.pack_s_tri_n,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        k_wk["mega_batch_build_fine_clusters_slab"],
                        dim=add_f,
                        inputs=[
                            wp.int32(n_mc),
                            wp.int32(st_base),
                            wp.int32(f_base),
                            wp.int32(fine_leaf),
                            mc_f_off_wp,
                            mc_st_off_wp,
                            mc_v_off_wp,
                            mc_nt_wp,
                            mc_pad_wp,
                            bstate.pack_pts_f32,
                            mstate.pack_s_tris,
                            mstate.pack_f_center,
                            mstate.pack_f_half,
                            mstate.pack_l_start,
                            mstate.pack_l_count,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        k_wk["mega_batch_build_coarse_clusters_slab"],
                        dim=add_c,
                        inputs=[
                            wp.int32(n_mc),
                            wp.int32(f_base),
                            wp.int32(c_base),
                            wp.int32(coarse_group),
                            mc_c_off_wp,
                            mc_f_off_wp,
                            mc_nf_wp,
                            mc_pad_wp,
                            mstate.pack_f_center,
                            mstate.pack_f_half,
                            mstate.pack_c_center,
                            mstate.pack_c_half,
                            mstate.pack_c_fstart,
                            mstate.pack_c_fcount,
                        ],
                        device=dev,
                    )

            # 3. Ensure qb tri_pl are in mstate's persistent plane slab (1-launch batched GPU build!)
            u_pl_off = np.zeros(n_u, dtype=np.int32)
            miss_pl: list[tuple[int, GpuBvhPart, int]] = []
            add_pl = 0
            for qb_u in used_qb:
                part = u_parts[qb_u]
                npl = int(part.n_bvh_tris)
                gver = int(getattr(part, "_geom_version", 0))
                ent = mstate.pl_map.get(id(part))
                if ent is not None and ent[0]() is part and ent[2] == npl and ent[4] == gver:
                    u_pl_off[qb_u] = ent[1]
                else:
                    miss_pl.append((qb_u, part, npl))
                    add_pl += npl
            if miss_pl:
                if mstate.pl_used + add_pl > 24_000_000:
                    mstate.pl_map.clear()
                    mstate.pl_used = 0
                    miss_pl = [(u, u_parts[u], int(u_parts[u].n_bvh_tris)) for u in used_qb]
                    add_pl = sum(x[2] for x in miss_pl)
                    mstate.ensure_pl_slab(add_pl, preserve=False)
                else:
                    mstate.ensure_pl_slab(mstate.pl_used + add_pl, preserve=True)
                n_mp = len(miss_pl)
                pl_base = mstate.pl_used
                mp_pl_off = np.empty(n_mp, dtype=np.int32)
                mp_v_off = np.empty(n_mp, dtype=np.int32)
                mp_t_off = np.empty(n_mp, dtype=np.int32)
                mp_orig = np.empty((n_mp, 3), dtype=np.float64)
                rel_pl = 0
                for mi, (qb_u, part, npl) in enumerate(miss_pl):
                    plo = pl_base + rel_pl
                    u_pl_off[qb_u] = plo
                    mp_pl_off[mi] = rel_pl
                    mp_v_off[mi] = int(u_v_off[qb_u])
                    mp_t_off[mi] = int(u_t_off[qb_u])
                    mp_orig[mi] = u_orig[qb_u]
                    rel_pl += npl
                    mstate.pl_map[id(part)] = (
                        weakref.ref(part),
                        plo,
                        npl,
                        -1,
                        int(getattr(part, "_geom_version", 0)),
                    )
                mstate.pl_used += add_pl
                if add_pl > 0:
                    wp.launch(
                        k_wk["mega_batch_build_tri_planes_slab"],
                        dim=add_pl,
                        inputs=[
                            wp.int32(n_mp),
                            wp.int32(pl_base),
                            wp.array(mp_pl_off, dtype=wp.int32, device=dev),
                            wp.array(mp_v_off, dtype=wp.int32, device=dev),
                            wp.array(mp_t_off, dtype=wp.int32, device=dev),
                            wp.array(mp_orig, dtype=wp.vec3d, device=dev),
                            bstate.pack_verts_f64,
                            bstate.pack_tris_i32,
                            mstate.pack_tri_pl,
                        ],
                        device=dev,
                    )

            # Upload small per-part tables once for all chunks
            part_v_off_wp = wp.array(u_v_off, dtype=wp.int32, device=dev)
            part_v_cnt_wp = wp.array(u_v_cnt, dtype=wp.int32, device=dev)
            part_t_off_wp = wp.array(u_t_off, dtype=wp.int32, device=dev)
            part_c_off_wp = wp.array(u_c_off, dtype=wp.int32, device=dev)
            part_c_cnt_wp = wp.array(u_c_cnt, dtype=wp.int32, device=dev)
            part_f_off_wp = wp.array(u_f_off, dtype=wp.int32, device=dev)
            part_st_off_wp = wp.array(u_st_off, dtype=wp.int32, device=dev)
            part_pl_off_wp = wp.array(u_pl_off, dtype=wp.int32, device=dev)
            part_mesh_id_wp = wp.array(u_mesh_ids, dtype=wp.uint64, device=dev)
            part_lof_wp = wp.array(u_lof, dtype=wp.vec3f, device=dev)
            part_hif_wp = wp.array(u_hif, dtype=wp.vec3f, device=dev)
            part_orig_wp = wp.array(u_orig, dtype=wp.vec3d, device=dev)
            part_lo_wp = wp.array(u_lo, dtype=wp.vec3d, device=dev)
            part_hi_wp = wp.array(u_hi, dtype=wp.vec3d, device=dev)
            part_surf_tol_wp = wp.array(u_surf_tol, dtype=wp.float64, device=dev)
            u_pen_mode = (
                np.array([_part_pen_mode(u_parts[u], bool(u_wt[u])) for u in range(n_u)], dtype=np.int32)
                if check_penetration
                else np.zeros(n_u, dtype=np.int32)
            )
            part_pen_mode_wp = wp.array(u_pen_mode, dtype=wp.int32, device=dev)
            has_multicomp_any = bool(np.any(u_ncomp > 1))
            if check_penetration:
                u_ext_cnt = np.zeros(n_u, dtype=np.int32)
                u_surf_ext = np.zeros((n_u * 6, 3), dtype=np.float64)
                u_rep0 = np.zeros((n_u, 3), dtype=np.float64)
                for u in active_u:
                    if int(u_ncomp[u]) == 1:
                        pu_o = u_parts[u]
                        ext_u = _get_part_surf_extrema_mm(pu_o)
                        rep_u = pu_o._rep_verts_mm
                        ec_u = min(6, int(ext_u.shape[0]))
                        if ec_u > 0 and int(rep_u.shape[0]) > 0:
                            u_ext_cnt[u] = ec_u
                            u_surf_ext[u * 6 : u * 6 + ec_u] = ext_u[:ec_u]
                            u_rep0[u] = rep_u[0]
                part_diag_wp = wp.array(u_diag, dtype=wp.float64, device=dev)
                part_vol_wp = wp.array(u_vol, dtype=wp.float64, device=dev)
                part_max_ext_wp = wp.array(u_max_ext, dtype=wp.float64, device=dev)
                part_ncomp_wp = wp.array(u_ncomp, dtype=wp.int32, device=dev)
                part_ext_cnt_wp = wp.array(u_ext_cnt, dtype=wp.int32, device=dev)
                part_surf_ext_wp = wp.array(u_surf_ext, dtype=wp.vec3d, device=dev)
                part_rep0_wp = wp.array(u_rep0, dtype=wp.vec3d, device=dev)

            # 4. Partition act_items into pose chunks <= 65,536 poses AND <= 32,000,000 coarse work items
            chunk_pose_lim = 65_536
            chunk_work_lim = 32_000_000
            item_chunks: list[list[tuple[int, int, int, np.ndarray | None, int, int]]] = []
            cur_ch: list[tuple[int, int, int, np.ndarray | None, int, int]] = []
            cur_p = 0
            cur_w = 0
            for rec_it in act_items:
                k_i, qa_u, qb_u, g_idxs, s0, s1 = rec_it
                n_k = (s1 - s0) if g_idxs is None else int(g_idxs.size)
                nc_k = max(1, int(u_c_cnt[qa_u]))
                max_p_k = max(1, min(chunk_pose_lim, chunk_work_lim // nc_k))
                if n_k > max_p_k:
                    if cur_ch:
                        item_chunks.append(cur_ch)
                        cur_ch = []
                        cur_p = 0
                        cur_w = 0
                    if g_idxs is None:
                        for cs in range(0, n_k, max_p_k):
                            ce = min(n_k, cs + max_p_k)
                            item_chunks.append([(k_i, qa_u, qb_u, None, s0 + cs, s0 + ce)])
                    else:
                        for cs in range(0, n_k, max_p_k):
                            item_chunks.append([(k_i, qa_u, qb_u, g_idxs[cs : cs + max_p_k], s0, s1)])
                else:
                    w_k = n_k * nc_k
                    if cur_ch and (cur_p + n_k > chunk_pose_lim or cur_w + w_k > chunk_work_lim):
                        item_chunks.append(cur_ch)
                        cur_ch = []
                        cur_p = 0
                        cur_w = 0
                    cur_ch.append(rec_it)
                    cur_p += n_k
                    cur_w += w_k
            if cur_ch:
                item_chunks.append(cur_ch)

            # 5. Execute each mega-batched pose chunk!
            for ch_items in item_chunks:
                m_ch = len(ch_items)
                ch_n = np.array([(x[5] - x[4]) if x[3] is None else int(x[3].size) for x in ch_items], dtype=np.int32)
                n_g = int(np.sum(ch_n))
                ch_pa = np.array([x[1] for x in ch_items], dtype=np.int32)
                ch_pb = np.array([x[2] for x in ch_items], dtype=np.int32)
                ch_g_off = np.zeros(m_ch, dtype=np.int32)
                if m_ch > 1:
                    np.cumsum(ch_n[:-1], out=ch_g_off[1:])
                ch_work = ch_n.astype(np.int64) * u_c_cnt[ch_pa].astype(np.int64)
                tot_c_work = int(np.sum(ch_work))
                ch_w_off = np.zeros(m_ch, dtype=np.int32)
                if m_ch > 1:
                    np.cumsum(ch_work[:-1], out=ch_w_off[1:])

                # Zero-copy contiguous slice fast path when all chunk items are contiguous!
                is_contig_ch = all(x[3] is None for x in ch_items) and all(
                    ch_items[i][4] == ch_items[i - 1][5] for i in range(1, m_ch)
                )
                if is_contig_ch:
                    g_sel: slice | np.ndarray = slice(ch_items[0][4], ch_items[-1][5])
                else:
                    g_sel = np.concatenate([
                        np.arange(x[4], x[5], dtype=np.int32) if x[3] is None else x[3]
                        for x in ch_items
                    ])

                g_pa = np.repeat(ch_pa, ch_n)
                g_pb = np.repeat(ch_pb, ch_n)
                mstate.ensure_pose_cap(n_g)

                if gpu_xforms_ready:
                    if is_contig_ch:
                        assert isinstance(g_sel, slice)
                        ch_xform_f64 = mstate.all_xform_f64[4 * g_sel.start : 4 * g_sel.stop]
                        ch_xform_f32 = mstate.all_xform_f32[4 * g_sel.start : 4 * g_sel.stop]
                        ch_meta_f32 = mstate.all_meta_f32[4 * g_sel.start : 4 * g_sel.stop]
                    else:
                        wp.launch(
                            k_wk["mega_pose_gather_chunk"],
                            dim=n_g,
                            inputs=[
                                wp.array(g_sel, dtype=wp.int32, device=dev),
                                mstate.all_xform_f64,
                                mstate.all_xform_f32,
                                mstate.all_meta_f32,
                                mstate.xform_f64,
                                mstate.xform_f32,
                                mstate.meta_f32,
                            ],
                            device=dev,
                        )
                        ch_xform_f64 = mstate.xform_f64
                        ch_xform_f32 = mstate.xform_f32
                        ch_meta_f32 = mstate.meta_f32
                else:
                    assert R_q_all is not None and t_q_all is not None and lo_q_b is not None and hi_q_b is not None
                    R_q = R_q_all[g_sel]
                    t_q = t_q_all[g_sel]
                    lo_q_c = lo_q_b[g_sel]
                    hi_q_c = hi_q_b[g_sel]

                    orig_a_g = u_orig[g_pa]
                    orig_b_g = u_orig[g_pb]
                    t_rel_ab = np.matmul(R_q, orig_a_g[:, :, None])[:, :, 0] + t_q - orig_b_g

                    span_d = np.maximum(hi_q_c, u_hi[g_pb]) - np.minimum(lo_q_c, u_lo[g_pb])
                    scene_diag = np.sqrt(span_d[:, 0] * span_d[:, 0] + span_d[:, 1] * span_d[:, 1] + span_d[:, 2] * span_d[:, 2]) + 1.0
                    rel_norm = np.sqrt(t_rel_ab[:, 0] * t_rel_ab[:, 0] + t_rel_ab[:, 1] * t_rel_ab[:, 1] + t_rel_ab[:, 2] * t_rel_ab[:, 2])
                    scene_scale = np.maximum(np.maximum(u_diag[g_pa], u_diag[g_pb]), rel_norm)
                    if eff_max_dist is not None:
                        max_q_arr = np.minimum(eff_max_dist + u_diag[g_pa] + 1.0, scene_diag + 1.0)
                    else:
                        max_q_arr = scene_diag + 1.0
                    eps_sum = u_eps[g_pa] + u_eps[g_pb]
                    q_eps_arr = 2.0 * eps_sum + 2.0e-6 * scene_scale + 1.0e-4
                    f32_margin_arr = np.maximum(2.5e-4, 2.0 * eps_sum + 4.0e-6 * scene_scale)
                    safe_eps_b_arr = 4.0 * u_eps[g_pb] + 1.0e-4

                    xf64 = mstate.h_xform_f64_np[:n_g]
                    xf64[:, 0:3, :] = R_q
                    xf64[:, 3, :] = t_q
                    xf32 = mstate.h_xform_f32_np[:n_g]
                    xf32[:, 0:3, :] = R_q
                    xf32[:, 3, :] = t_rel_ab
                    mf32 = mstate.h_meta_f32_np[:n_g]
                    mf32[:, 0] = max_q_arr
                    mf32[:, 1] = q_eps_arr
                    mf32[:, 2] = f32_margin_arr
                    mf32[:, 3] = safe_eps_b_arr

                    wp.copy(mstate.xform_f64, mstate.h_xform_f64, count=4 * n_g)
                    wp.copy(mstate.xform_f32, mstate.h_xform_f32, count=4 * n_g)
                    wp.copy(mstate.meta_f32, mstate.h_meta_f32, count=4 * n_g)
                    ch_xform_f64 = mstate.xform_f64
                    ch_xform_f32 = mstate.xform_f32
                    ch_meta_f32 = mstate.meta_f32

                wp.launch(
                    k_wk["init_pose_buffers"],
                    dim=n_g,
                    inputs=[
                        mstate.bounds_flat,
                        mstate.active_cnt,
                        mstate.max_pen,
                        mstate.has_cross,
                        wp.float64(1.0e30),
                        wp.float64(init_ub_f64),
                    ],
                    device=dev,
                )

                ch_w_off_wp = wp.array(ch_w_off, dtype=wp.int32, device=dev)
                ch_g_off_wp = wp.array(ch_g_off, dtype=wp.int32, device=dev)
                ch_pa_wp = wp.array(ch_pa, dtype=wp.int32, device=dev)
                ch_pb_wp = wp.array(ch_pb, dtype=wp.int32, device=dev)
                slot_pa_wp = wp.array(g_pa, dtype=wp.int32, device=dev)
                slot_pb_wp = wp.array(g_pb, dtype=wp.int32, device=dev)

                # Stage 1/2 (wide cutoff or unbounded max_dist_mm): async 3-pass mega-batched vertex UB seed!
                if need_pre_ub:
                    ch_nva = u_v_cnt[ch_pa]
                    ch_s1 = np.minimum(ch_nva, 64).astype(np.int32)
                    ch_s1_w = ch_n.astype(np.int64) * ch_s1.astype(np.int64)
                    tot_s1 = int(np.sum(ch_s1_w))
                    if tot_s1 > 0:
                        ch_s1_off = np.zeros(m_ch, dtype=np.int32)
                        if m_ch > 1:
                            np.cumsum(ch_s1_w[:-1], out=ch_s1_off[1:])
                        ch_s1_off_wp = wp.array(ch_s1_off, dtype=wp.int32, device=dev)
                        ch_s1_ns_wp = wp.array(ch_s1, dtype=wp.int32, device=dev)
                        seed_cap_r = float(max(1.0, 0.02 * float(np.min(np.minimum(u_diag[ch_pa], u_diag[ch_pb])))))
                        wp.launch(
                            k_wk["mega_pose_vert_ub"],
                            dim=tot_s1,
                            inputs=[
                                wp.int32(m_ch),
                                ch_s1_off_wp,
                                ch_g_off_wp,
                                ch_pa_wp,
                                ch_pb_wp,
                                ch_s1_ns_wp,
                                part_v_off_wp,
                                part_v_cnt_wp,
                                part_t_off_wp,
                                part_mesh_id_wp,
                                part_lof_wp,
                                part_hif_wp,
                                bstate.pack_pts_f32,
                                bstate.pack_verts_f64,
                                bstate.pack_tris_i32,
                                ch_xform_f32,
                                ch_xform_f64,
                                ch_meta_f32,
                                wp.float32(seed_cap_r),
                                wp.float64(0.0),
                                mstate.bounds_flat,
                            ],
                            device=dev,
                        )
                        wp.launch(
                            k_wk["mega_pose_vert_ub"],
                            dim=tot_s1,
                            inputs=[
                                wp.int32(m_ch),
                                ch_s1_off_wp,
                                ch_g_off_wp,
                                ch_pa_wp,
                                ch_pb_wp,
                                ch_s1_ns_wp,
                                part_v_off_wp,
                                part_v_cnt_wp,
                                part_t_off_wp,
                                part_mesh_id_wp,
                                part_lof_wp,
                                part_hif_wp,
                                bstate.pack_pts_f32,
                                bstate.pack_verts_f64,
                                bstate.pack_tris_i32,
                                ch_xform_f32,
                                ch_xform_f64,
                                ch_meta_f32,
                                wp.float32(1.0e30),
                                wp.float64(seed_cap_r),
                                mstate.bounds_flat,
                            ],
                            device=dev,
                        )
                    ch_s2 = np.minimum(ch_nva, 1024).astype(np.int32)
                    if bool(np.any(ch_s2 > ch_s1)):
                        ch_s2_w = ch_n.astype(np.int64) * ch_s2.astype(np.int64)
                        tot_s2 = int(np.sum(ch_s2_w))
                        if tot_s2 > 0:
                            ch_s2_off = np.zeros(m_ch, dtype=np.int32)
                            if m_ch > 1:
                                np.cumsum(ch_s2_w[:-1], out=ch_s2_off[1:])
                            wp.launch(
                                k_wk["mega_pose_vert_ub"],
                                dim=tot_s2,
                                inputs=[
                                    wp.int32(m_ch),
                                    wp.array(ch_s2_off, dtype=wp.int32, device=dev),
                                    ch_g_off_wp,
                                    ch_pa_wp,
                                    ch_pb_wp,
                                    wp.array(ch_s2, dtype=wp.int32, device=dev),
                                    part_v_off_wp,
                                    part_v_cnt_wp,
                                    part_t_off_wp,
                                    part_mesh_id_wp,
                                    part_lof_wp,
                                    part_hif_wp,
                                    bstate.pack_pts_f32,
                                    bstate.pack_verts_f64,
                                    bstate.pack_tris_i32,
                                    ch_xform_f32,
                                    ch_xform_f64,
                                    ch_meta_f32,
                                    wp.float32(1.0e30),
                                    wp.float64(0.0),
                                    mstate.bounds_flat,
                                ],
                                device=dev,
                            )

                # Stage 3a-1: Coarse cluster BVH screen
                mstate.ensure_cf(min(max(524_288, tot_c_work * 2), 16_777_216))
                mstate.cf_cnt.zero_()
                wp.launch(
                    k_wk["mega_pose_coarse_emit"],
                    dim=tot_c_work,
                    inputs=[
                        wp.int32(m_ch),
                        ch_w_off_wp,
                        ch_g_off_wp,
                        ch_pa_wp,
                        ch_pb_wp,
                        part_c_off_wp,
                        part_c_cnt_wp,
                        part_f_off_wp,
                        mstate.pack_c_center,
                        mstate.pack_c_half,
                        mstate.pack_c_fstart,
                        mstate.pack_c_fcount,
                        part_mesh_id_wp,
                        part_lof_wp,
                        part_hif_wp,
                        ch_xform_f32,
                        ch_meta_f32,
                        mstate.bounds_flat,
                        wp.int32(mstate.cf_cap),
                        mstate.cf_cnt,
                        mstate.cf_queue,
                    ],
                    device=dev,
                )
                n_cf = mstate.read_i32(mstate.cf_cnt)
                chunk_overflow = False
                if n_cf > mstate.cf_cap:
                    if n_cf <= 33_554_432:
                        mstate.ensure_cf(n_cf)
                        mstate.cf_cnt.zero_()
                        wp.launch(
                            k_wk["mega_pose_coarse_emit"],
                            dim=tot_c_work,
                            inputs=[
                                wp.int32(m_ch),
                                ch_w_off_wp,
                                ch_g_off_wp,
                                ch_pa_wp,
                                ch_pb_wp,
                                part_c_off_wp,
                                part_c_cnt_wp,
                                part_f_off_wp,
                                mstate.pack_c_center,
                                mstate.pack_c_half,
                                mstate.pack_c_fstart,
                                mstate.pack_c_fcount,
                                part_mesh_id_wp,
                                part_lof_wp,
                                part_hif_wp,
                                mstate.xform_f32,
                                mstate.meta_f32,
                                mstate.bounds_flat,
                                wp.int32(mstate.cf_cap),
                                mstate.cf_cnt,
                                mstate.cf_queue,
                            ],
                            device=dev,
                        )
                        n_cf = min(mstate.read_i32(mstate.cf_cnt), mstate.cf_cap)
                    else:
                        chunk_overflow = True

                # Stage 3a-2: Fine cluster BVH screen
                n_act_f = 0
                if (not chunk_overflow) and n_cf > 0:
                    mstate.ensure_cl(n_cf)
                    mstate.cl_cnt.zero_()
                    wp.launch(
                        k_wk["mega_pose_fine_emit"],
                        dim=n_cf,
                        inputs=[
                            mstate.cf_queue,
                            slot_pb_wp,
                            mstate.pack_f_center,
                            mstate.pack_f_half,
                            part_mesh_id_wp,
                            part_lof_wp,
                            part_hif_wp,
                            ch_xform_f32,
                            ch_meta_f32,
                            mstate.bounds_flat,
                            wp.int32(mstate.cl_cap),
                            mstate.cl_cnt,
                            mstate.cl_queue,
                        ],
                        device=dev,
                    )
                    n_act_f = min(mstate.read_i32(mstate.cl_cnt), mstate.cl_cap)

                # Stage 3b: BVH + Plane-B + Plane-A emit
                n_rp = 0
                if (not chunk_overflow) and n_act_f > 0:
                    mstate.ensure_rp(max(524_288, min(16_777_216, n_act_f * 2)))
                    mstate.rp_cnt.zero_()
                    wp.launch(
                        k_wk["mega_pose_bvh_plane_emit"],
                        dim=n_act_f * _TRI_FINE_LEAF,
                        inputs=[
                            mstate.cl_queue,
                            slot_pa_wp,
                            slot_pb_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_st_off_wp,
                            part_pl_off_wp,
                            part_mesh_id_wp,
                            part_lof_wp,
                            part_hif_wp,
                            mstate.pack_l_start,
                            mstate.pack_l_count,
                            bstate.pack_pts_f32,
                            bstate.pack_tris_i32,
                            mstate.pack_s_tris,
                            mstate.pack_s_tri_n,
                            mstate.pack_tri_pl,
                            ch_xform_f32,
                            ch_meta_f32,
                            mstate.bounds_flat,
                            mstate.active_cnt,
                            wp.int32(mstate.rp_cap),
                            mstate.rp_cnt,
                            mstate.rp_queue,
                        ],
                        device=dev,
                    )
                    n_rp = mstate.read_i32(mstate.rp_cnt)
                    if n_rp > mstate.rp_cap:
                        if n_rp <= 33_554_432:
                            mstate.ensure_rp(n_rp)
                            mstate.rp_cnt.zero_()
                            mstate.active_cnt.zero_()
                            wp.launch(
                                k_wk["mega_pose_bvh_plane_emit"],
                                dim=n_act_f * _TRI_FINE_LEAF,
                                inputs=[
                                    mstate.cl_queue,
                                    slot_pa_wp,
                                    slot_pb_wp,
                                    part_v_off_wp,
                                    part_t_off_wp,
                                    part_st_off_wp,
                                    part_pl_off_wp,
                                    part_mesh_id_wp,
                                    part_lof_wp,
                                    part_hif_wp,
                                    mstate.pack_l_start,
                                    mstate.pack_l_count,
                                    bstate.pack_pts_f32,
                                    bstate.pack_tris_i32,
                                    mstate.pack_s_tris,
                                    mstate.pack_s_tri_n,
                                    mstate.pack_tri_pl,
                                    ch_xform_f32,
                                    ch_meta_f32,
                                    mstate.bounds_flat,
                                    mstate.active_cnt,
                                    wp.int32(mstate.rp_cap),
                                    mstate.rp_cnt,
                                    mstate.rp_queue,
                                ],
                                device=dev,
                            )
                            n_rp = min(mstate.read_i32(mstate.rp_cnt), mstate.rp_cap)
                        else:
                            chunk_overflow = True

                # Stage 3c + 3d: Dense FP32 filter -> Exact FP64 pair refine
                n_pairs_ch = 0
                if (not chunk_overflow) and n_rp > 0:
                    mstate.ensure_pq(n_rp)
                    mstate.p_cnt.zero_()
                    wp.launch(
                        k_wk["mega_pose_fp32_filter"],
                        dim=n_rp,
                        inputs=[
                            mstate.rp_queue,
                            slot_pa_wp,
                            slot_pb_wp,
                            part_v_off_wp,
                            part_t_off_wp,
                            part_st_off_wp,
                            bstate.pack_pts_f32,
                            bstate.pack_tris_i32,
                            mstate.pack_s_tris,
                            ch_xform_f32,
                            ch_meta_f32,
                            mstate.bounds_flat,
                            wp.int32(mstate.p_qcap),
                            mstate.p_cnt,
                            mstate.p_queue,
                        ],
                        device=dev,
                    )
                    n_pairs_ch = min(mstate.read_i32(mstate.p_cnt), mstate.p_qcap)
                    if n_pairs_ch > 0:
                        wp.launch(
                            k_wk["mega_pose_fp64_refine"],
                            dim=n_pairs_ch,
                            inputs=[
                                mstate.p_queue,
                                slot_pa_wp,
                                slot_pb_wp,
                                part_v_off_wp,
                                part_t_off_wp,
                                part_st_off_wp,
                                bstate.pack_verts_f64,
                                bstate.pack_tris_i32,
                                mstate.pack_s_tris,
                                ch_xform_f64,
                                mstate.bounds_flat,
                            ],
                            device=dev,
                        )

                if chunk_overflow:
                    for k_i, _, _, g_idxs, s0_r, s1_r in ch_items:
                        s0_i = int(item_off[k_i])
                        overflow_items.add(k_i)
                        if g_idxs is None:
                            fallback_by_item.setdefault(k_i, []).extend(range(s0_r - s0_i, s1_r - s0_i))
                        else:
                            fallback_by_item.setdefault(k_i, []).extend((g_idxs - s0_i).tolist())
                    continue

                # Stage 4a (pipelined BEFORE bounds sync!): GPU Wave-B Jordan-Brouwer + 6-extrema filter
                ch_gaps = aabb_gaps[g_sel]
                ch_int_ov = int_ov_pose[g_sel] if check_penetration else None
                ch_both_wt = both_wt_pose[g_sel] if check_penetration else None
                use_bounds_ch = bool(n_pairs_ch > 0 or need_pre_ub)
                ran_gpu_wb = False
                if check_penetration:
                    assert ch_int_ov is not None and ch_both_wt is not None
                    ch_wb_elig = ch_int_ov & ch_both_wt
                    if bool(np.any(ch_wb_elig)):
                        mstate.ensure_wb_cap(max(8192, n_g // 4))
                        mstate.wb_cnt.zero_()
                        ch_gaps_wp = (
                            mstate.all_gaps_f64[g_sel.start : g_sel.stop]
                            if (gpu_xforms_ready and is_contig_ch and isinstance(g_sel, slice))
                            else wp.array(ch_gaps, dtype=wp.float64, device=dev)
                        )
                        ch_wb_elig_wp = wp.array(ch_wb_elig.astype(np.uint8), dtype=wp.uint8, device=dev)
                        wp.launch(
                            k_wk["mega_pose_wave_b_emit"],
                            dim=n_g,
                            inputs=[
                                wp.int32(n_g),
                                slot_pa_wp,
                                slot_pb_wp,
                                ch_xform_f64,
                                mstate.bounds_flat,
                                ch_gaps_wp,
                                ch_wb_elig_wp,
                                wp.int32(1 if use_bounds_ch else 0),
                                wp.float64(float(eff_max_dist) if eff_max_dist is not None else 0.0),
                                part_lo_wp,
                                part_hi_wp,
                                part_diag_wp,
                                part_vol_wp,
                                part_max_ext_wp,
                                part_ncomp_wp,
                                part_pen_mode_wp,
                                part_ext_cnt_wp,
                                part_surf_ext_wp,
                                part_rep0_wp,
                                wp.int32(mstate.wb_cap),
                                mstate.wb_cnt,
                                mstate.wb_pts,
                                mstate.wb_slot,
                                mstate.wb_dst,
                                mstate.wb_maxr,
                            ],
                            device=dev,
                        )
                        ran_gpu_wb = True

                # Read bounds & Wave-B emit count in ONE combined CUDA sync!
                n_wb_gpu = 0
                if use_bounds_ch or ran_gpu_wb:
                    if use_bounds_ch:
                        wp.copy(mstate.h_bounds, mstate.bounds_flat, count=3 * n_g)
                    if ran_gpu_wb:
                        wp.copy(mstate.h_scalar_i32, mstate.wb_cnt, count=1)
                    wp.synchronize_device(dev)
                    if ran_gpu_wb:
                        n_wb_gpu = int(mstate.h_scalar_i32_np[0])

                if use_bounds_ch:
                    b_ch = mstate.h_bounds_np[:n_g]
                    min_ub_ch = b_ch[:, 1]
                    ex_ch = b_ch[:, 2]
                    ub_ok = min_ub_ch < 1.0e29
                    ex_ch = np.where(ex_ch >= 1.0e29, np.where(ub_ok, min_ub_ch, ch_gaps), ex_ch)
                    ex_ch = np.where(ub_ok, np.minimum(ex_ch, min_ub_ch), ex_ch)
                    ex_ch = np.maximum(ch_gaps, ex_ch)
                    if eff_max_dist is not None:
                        ub_out_ch = np.where(ex_ch >= (eff_max_dist - 1.0e-12), np.inf, np.where(ub_ok, np.maximum(min_ub_ch, ex_ch), ex_ch))
                    else:
                        ub_out_ch = np.where(ub_ok, np.maximum(min_ub_ch, ex_ch), ex_ch)
                else:
                    ex_ch = np.maximum(ch_gaps, float(eff_max_dist))  # type: ignore[arg-type]
                    ub_out_ch = np.full(n_g, np.inf, dtype=np.float64)

                out_exact_d[g_sel] = ex_ch
                out_min_lb[g_sel] = ex_ch
                out_min_ub[g_sel] = ub_out_ch
                if not return_arrays and n_act_f > 0:
                    out_active[g_sel] = mstate.active_cnt.numpy()[:n_g]

                # Stage 4b: Execute batch_rep_pen_screen ONLY if GPU Wave-B emitted candidates (or rare multi-comp!)
                if check_penetration:
                    assert ch_int_ov is not None and ch_both_wt is not None
                    need_fb_mask = ch_int_ov & ((ex_ch <= 1.0e-4) | (~ch_both_wt))
                    if compute_overlap_volume:
                        need_fb_mask = need_fb_mask | (pos_ov_pose[g_sel] & ch_both_wt & (ex_ch <= 1.0e-9))

                    ran_rep_pen = False
                    if ran_gpu_wb and n_wb_gpu > 0:
                        if n_wb_gpu > mstate.wb_cap:
                            mstate.ensure_wb_cap(n_wb_gpu)
                            mstate.wb_cnt.zero_()
                            wp.launch(
                                k_wk["mega_pose_wave_b_emit"],
                                dim=n_g,
                                inputs=[
                                    wp.int32(n_g),
                                    slot_pa_wp,
                                    slot_pb_wp,
                                    ch_xform_f64,
                                    mstate.bounds_flat,
                                    ch_gaps_wp,
                                    ch_wb_elig_wp,
                                    wp.int32(1 if use_bounds_ch else 0),
                                    wp.float64(float(eff_max_dist) if eff_max_dist is not None else 0.0),
                                    part_lo_wp,
                                    part_hi_wp,
                                    part_diag_wp,
                                    part_vol_wp,
                                    part_max_ext_wp,
                                    part_ncomp_wp,
                                    part_pen_mode_wp,
                                    part_ext_cnt_wp,
                                    part_surf_ext_wp,
                                    part_rep0_wp,
                                    wp.int32(mstate.wb_cap),
                                    mstate.wb_cnt,
                                    mstate.wb_pts,
                                    mstate.wb_slot,
                                    mstate.wb_dst,
                                    mstate.wb_maxr,
                                ],
                                device=dev,
                            )
                            n_wb_gpu = min(mstate.read_i32(mstate.wb_cnt), mstate.wb_cap)
                        wp.launch(
                            k_wk["batch_rep_pen_screen"],
                            dim=n_wb_gpu,
                            inputs=[
                                mstate.wb_pts,
                                mstate.wb_slot,
                                mstate.wb_dst,
                                mstate.wb_maxr,
                                part_mesh_id_wp,
                                part_v_off_wp,
                                part_t_off_wp,
                                part_orig_wp,
                                part_lo_wp,
                                part_hi_wp,
                                part_surf_tol_wp,
                                part_pen_mode_wp,
                                bstate.pack_verts_f64,
                                bstate.pack_tris_i32,
                                mstate.max_pen,
                            ],
                            device=dev,
                        )
                        ran_rep_pen = True

                    # Rare multi-component (n_components > 1) Wave-B host supplement
                    if has_multicomp_any:
                        wb_mask_ch = ch_int_ov & ch_both_wt & (ex_ch > 1.0e-4)
                        if bool(np.any(wb_mask_ch)):
                            mc_m = np.flatnonzero((u_ncomp[ch_pa] > 1) | (u_ncomp[ch_pb] > 1))
                            if mc_m.size > 0:
                                if R_q_all is None:
                                    all_xf = mstate.all_xform_f64[: 4 * tot_poses].numpy().reshape(tot_poses, 4, 3)
                                    R_q_all = np.ascontiguousarray(all_xf[:, :3, :])
                                    t_q_all = np.ascontiguousarray(all_xf[:, 3, :])
                                    R_inv_all = np.transpose(R_q_all, (0, 2, 1))
                                    t_inv_all = -np.matmul(R_inv_all, t_q_all[:, :, None])[:, :, 0]
                                assert t_q_all is not None and R_inv_all is not None and t_inv_all is not None
                                R_q_mc = R_q_all[g_sel]
                                t_q_mc = t_q_all[g_sel]
                                R_inv_mc = R_inv_all[g_sel]
                                t_inv_mc = t_inv_all[g_sel]
                                rep_pts_l: list[np.ndarray] = []
                                rep_slot_l: list[np.ndarray] = []
                                rep_dst_l: list[np.ndarray] = []
                                rep_maxr_l: list[np.ndarray] = []
                                for m_i in mc_m.tolist():
                                    g0 = int(ch_g_off[m_i])
                                    nk = int(ch_n[m_i])
                                    sub_wb = np.flatnonzero(wb_mask_ch[g0 : g0 + nk]).astype(np.int32)
                                    if sub_wb.size == 0:
                                        continue
                                    g_wb = sub_wb + g0
                                    qa_u = int(ch_pa[m_i])
                                    qb_u = int(ch_pb[m_i])
                                    pa_o, pb_o = u_parts[qa_u], u_parts[qb_u]
                                    max_r_m = float(max(u_diag[qa_u], u_diag[qb_u]) + 2.0)
                                    if int(u_ncomp[qa_u]) > 1 and int(u_pen_mode[qb_u]) != 0:
                                        hits_ab = _wave_b_can_contain_dir_rigid(pa_o, pb_o, g_wb, R_q_mc, t_q_mc)
                                        if hits_ab:
                                            ra = pa_o._rep_verts_mm
                                            n_ra = int(ra.shape[0])
                                            if n_ra > 0:
                                                h_arr = np.asarray(hits_ab, dtype=np.int32)
                                                pts_t = (np.matmul(R_q_mc[h_arr], ra.T) + t_q_mc[h_arr, :, None]).transpose(0, 2, 1).reshape(-1, 3)
                                                rep_pts_l.append(pts_t)
                                                rep_slot_l.append(np.repeat(h_arr, n_ra))
                                                rep_dst_l.append(np.full(pts_t.shape[0], qb_u, dtype=np.int32))
                                                rep_maxr_l.append(np.full(pts_t.shape[0], max_r_m, dtype=np.float32))
                                    if int(u_ncomp[qb_u]) > 1 and int(u_pen_mode[qa_u]) != 0:
                                        hits_ba = _wave_b_can_contain_dir_rigid(pb_o, pa_o, g_wb, R_inv_mc, t_inv_mc)
                                        if hits_ba:
                                            rb = pb_o._rep_verts_mm
                                            n_rb = int(rb.shape[0])
                                            if n_rb > 0:
                                                h_arr = np.asarray(hits_ba, dtype=np.int32)
                                                pts_t = (np.matmul(R_inv_mc[h_arr], rb.T) + t_inv_mc[h_arr, :, None]).transpose(0, 2, 1).reshape(-1, 3)
                                                rep_pts_l.append(pts_t)
                                                rep_slot_l.append(np.repeat(h_arr, n_rb))
                                                rep_dst_l.append(np.full(pts_t.shape[0], qa_u, dtype=np.int32))
                                                rep_maxr_l.append(np.full(pts_t.shape[0], max_r_m, dtype=np.float32))
                                if rep_pts_l:
                                    rep_pts_np = np.ascontiguousarray(np.vstack(rep_pts_l), dtype=np.float64)
                                    wp.launch(
                                        k_wk["batch_rep_pen_screen"],
                                        dim=int(rep_pts_np.shape[0]),
                                        inputs=[
                                            wp.array(rep_pts_np, dtype=wp.vec3d, device=dev),
                                            wp.array(np.concatenate(rep_slot_l), dtype=wp.int32, device=dev),
                                            wp.array(np.concatenate(rep_dst_l), dtype=wp.int32, device=dev),
                                            wp.array(np.concatenate(rep_maxr_l), dtype=wp.float32, device=dev),
                                            part_mesh_id_wp,
                                            part_v_off_wp,
                                            part_t_off_wp,
                                            part_orig_wp,
                                            part_lo_wp,
                                            part_hi_wp,
                                            part_surf_tol_wp,
                                            part_pen_mode_wp,
                                            bstate.pack_verts_f64,
                                            bstate.pack_tris_i32,
                                            mstate.max_pen,
                                        ],
                                        device=dev,
                                    )
                                    ran_rep_pen = True

                    if ran_rep_pen:
                        wp.copy(mstate.h_max_pen, mstate.max_pen, count=n_g)
                        wp.synchronize_device(dev)
                        need_fb_mask = need_fb_mask | (mstate.h_max_pen_np[:n_g] > 0.0)

                    if np.any(need_fb_mask):
                        fb_g = np.flatnonzero(need_fb_mask)
                        fb_orig = (fb_g + g_sel.start) if isinstance(g_sel, slice) else g_sel[fb_g]
                        for orig_p in fb_orig.tolist():
                            k_i = int(pose_item_idx[orig_p])
                            fallback_by_item.setdefault(k_i, []).append(orig_p - int(item_off[k_i]))

            # Materialize host (R_q_all, t_q_all) BEFORE releasing bstate.lock ONLY if fallbacks exist!
            if fallback_by_item and R_q_all is None:
                all_xf = mstate.all_xform_f64[: 4 * tot_poses].numpy().reshape(tot_poses, 4, 3)
                R_q_all = np.ascontiguousarray(all_xf[:, :3, :])
                t_q_all = np.ascontiguousarray(all_xf[:, 3, :])
                R_inv_all = np.transpose(R_q_all, (0, 2, 1))
                t_inv_all = -np.matmul(R_inv_all, t_q_all[:, :, None])[:, :, 0]

        # 6. Delegate any touching/clashing/non-watertight/overlap-volume poses to exact GPU Wave C/D
        # For non-overflow items without overlap volume, invoke _run_poses_gpu_chunk DIRECTLY with
        # precomputed transforms, broadphase gaps, and exact FP64 distances (zero duplicate host work!).
        for k_i, loc_list in fallback_by_item.items():
            loc_arr = np.asarray(sorted(set(loc_list)), dtype=np.int32)
            pa_f, pb_f = items[k_i][0], items[k_i][1]
            s0_i = int(item_off[k_i])
            g_fb = s0_i + loc_arr
            if (k_i not in overflow_items) and (not compute_overlap_volume):
                qa_f = u_parts[int(item_qa[k_i])]
                qb_f = u_parts[int(item_qb[k_i])]
                n_fb = int(loc_arr.size)
                n_pa_f = int(qa_f._wp_pen_pts_f64.shape[0]) if qa_f._wp_pen_pts_f64 is not None else int(qa_f._pen_pts_mm.shape[0])
                n_pb_f = int(qb_f._wp_pen_pts_f64.shape[0]) if qb_f._wp_pen_pts_f64 is not None else int(qb_f._pen_pts_mm.shape[0])
                max_work_f = max(1, n_pa_f, n_pb_f, qa_f.n_bvh_tris)
                fb_chunk = max(1, min(16_384, min(128_000_000 // max_work_f, 1_500_000_000 // max_work_f)))
                cuda_both_wt_f = dev.startswith("cuda") and bool(qa_f.watertight) and bool(qb_f.watertight)
                for cs_f in range(0, n_fb, fb_chunk):
                    ce_f = min(n_fb, cs_f + fb_chunk)
                    g_sl = g_fb[cs_f:ce_f]
                    ex_d_f, mp_f, lb_f, ub_f, act_f, cross_f = _run_poses_gpu_chunk(
                        qa_f,
                        qb_f,
                        np.ascontiguousarray(R_q_all[g_sl], dtype=np.float64),
                        np.ascontiguousarray(t_q_all[g_sl], dtype=np.float64),
                        aabb_gaps[g_sl],
                        int_ov_pose[g_sl],
                        R_inv_chunk=np.ascontiguousarray(R_inv_all[g_sl], dtype=np.float64),
                        t_inv_chunk=np.ascontiguousarray(t_inv_all[g_sl], dtype=np.float64),
                        check_penetration=check_penetration,
                        max_dist_mm=max_dist_mm,
                        exact=True,
                        lb_shortcut_ratio=0.0,
                        stage_timings=None,
                        precomputed_exact_d=out_exact_d[g_sl],
                        precomputed_active=out_active[g_sl],
                    )
                    if check_penetration:
                        if not cuda_both_wt_f:
                            sh_idx = np.flatnonzero(int_ov_pose[g_sl] & (ex_d_f <= 1.0e-9) & (mp_f == 0.0))
                            for li_s in sh_idx.tolist():
                                gp_s = int(g_sl[li_s])
                                R_s = R_q_all[gp_s]
                                rot_s = None if np.array_equal(R_s, _EYE3_F64) else R_s
                                sh_pen, sh_cross = _cpu_shallow_penetration_refine_fp64(
                                    qa_f, qb_f, t_q_all[gp_s], rot=rot_s
                                )
                                if sh_pen > 0.0:
                                    mp_f[li_s] = sh_pen
                                if sh_cross:
                                    cross_f[li_s] = True
                        cr_idx = np.flatnonzero(cross_f & (mp_f == 0.0))
                        for li_c in cr_idx.tolist():
                            gp_c = int(g_sl[li_c])
                            R_c = R_q_all[gp_c]
                            rot_c = None if np.array_equal(R_c, _EYE3_F64) else R_c
                            mp_f[li_c] = _cpu_crossing_penetration_depth_fp64(qa_f, qb_f, t_q_all[gp_c], rot=rot_c)
                    out_exact_d[g_sl] = ex_d_f
                    out_max_pen[g_sl] = mp_f
                    out_min_lb[g_sl] = lb_f
                    out_min_ub[g_sl] = ub_f
                    out_active[g_sl] = act_f
                    out_cross[g_sl] = cross_f
                continue
            ta_f = raw_ta_list[k_i][loc_arr]
            tb_f = None if raw_tb_list[k_i] is None else raw_tb_list[k_i][loc_arr]
            if k_i in overflow_items:
                pre_d_f = None
                pre_a_f = None
            else:
                pre_d_f = out_exact_d[g_fb]
                pre_a_f = out_active[g_fb]
            rs_f = pair_distance_poses_gpu(
                pa_f,
                pb_f,
                ta_f,
                transforms_b=tb_f,
                max_dist_mm=max_dist_mm,
                exact=True,
                check_penetration=check_penetration,
                compute_overlap_volume=compute_overlap_volume,
                _precomputed_exact_d=pre_d_f,
                _precomputed_active=pre_a_f,
            )
            for loc_p, r_p in zip(loc_arr.tolist(), rs_f):
                gp = s0_i + loc_p
                out_exact_d[gp] = r_p.min_distance_mm
                out_max_pen[gp] = r_p.max_penetration_mm
                out_min_lb[gp] = r_p.lower_bound_mm
                out_min_ub[gp] = r_p.upper_bound_mm
                out_active[gp] = r_p.n_bvh_active_tris
                out_cross[gp] = r_p.has_strict_crossing
                if out_ov is not None and r_p.overlap_mm3 is not None:
                    out_ov[gp] = r_p.overlap_mm3

    out_signed = np.where(out_max_pen > 0.0, -out_max_pen, out_exact_d)
    if return_arrays:
        res_arrs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for k_i in range(n_items):
            s0, s1 = int(item_off[k_i]), int(item_off[k_i + 1])
            res_arrs.append((out_exact_d[s0:s1], out_max_pen[s0:s1], out_signed[s0:s1], out_cross[s0:s1]))
        return res_arrs

    per_ms = ((time.perf_counter() - t_total0) * 1.0e3) / float(max(1, tot_poses))
    pdr_cls = PairDistanceResult
    out_lists: list[list[PairDistanceResult]] = []
    d_l = out_exact_d.tolist()
    mp_l = out_max_pen.tolist()
    sg_l = out_signed.tolist()
    lb_l = out_min_lb.tolist()
    ub_l = out_min_ub.tolist()
    ac_l = out_active.tolist()
    hc_l = out_cross.tolist()
    ov_l = out_ov.tolist() if out_ov is not None else None
    for k_i in range(n_items):
        s0, s1 = int(item_off[k_i]), int(item_off[k_i + 1])
        if ov_l is None:
            out_lists.append([
                pdr_cls(d_l[j], mp_l[j], sg_l[j], lb_l[j], ub_l[j], ac_l[j], per_ms, hc_l[j], None)
                for j in range(s0, s1)
            ])
        else:
            out_lists.append([
                pdr_cls(d_l[j], mp_l[j], sg_l[j], lb_l[j], ub_l[j], ac_l[j], per_ms, hc_l[j], ov_l[j])
                for j in range(s0, s1)
            ])
    return out_lists
