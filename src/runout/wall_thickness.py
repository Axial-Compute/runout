"""High-throughput GPU inward-normal CAD wall-thickness & slenderness scanner.

Key optimizations over naive CPU-sampled raycasting:
- Per-triangle allocations, crease insets, centered FP32 rays, packed contiguous FP32
  smooth/flat normals, compact 32-bit fixed-point area weights, leaf-tuned cuBQL BVH
  (`bvh_leaf_size=2` on >50k-tri meshes, `4` on <=50k-tri meshes), and pre-allocated GPU
  reduction buffers are cached on `GpuBvhPart` (zero per-call CPU sample generation,
  zero H2D ray uploads, zero GPU mallocs).
- Split 64-register pure-FP32 primary raycast kernel (`kernels_wall.py`,
  `enable_backward=False`, `grid_stride=False`) isolates BVH traversal from smooth-normal
  loads and `rq.normal` computation for peak SM occupancy on Blackwell (`sm_120`).
- Fused opposing-wall filter + ultra-short bounded back-ray midpoint sign confirmation
  (with automatic 3-ray majority-vote `wp.mesh_query_ray_count_intersections` tie-breaker
  on apparent-exterior/grazing rays and full parity fallback on inverted-winding meshes)
  eliminates `wp.mesh_query_point_sign_parity`'s discarded closest-point traversal and
  unbounded ray-count traversals.
- Zero-full-D2H GPU reduction (grid-stride RLE 4-banked `int64` fixed-point 2-pass log2/linear
  weighted histogram + range-guarded Pass-2 + parallel 2048-thread collapse / 3-thread
  select / 4-thread FP64 Moller-Trumbore finalizer + pinned 128B DMA) replayed via a
  cached CUDA Graph returns all scalars in a single sub-millisecond sync.
"""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .cpu_bvh import _cpu_point_in_mesh_parity, _cpu_raycast_wall_thickness
from .kernels_wall import (
    AREA_WEIGHT_TOTAL_I64,
    HIST1_BANKS,
    HIST1_BINS,
    HIST1_GROUPS,
    HIST2_BINS,
    HIST2_GROUPS,
    SCALAR_STRIPES,
    WALL_SUMMARY_LEN,
    _get_wall_warp_kernels,
)
from .part import GpuBvhPart, _coerce_part
from .runtime import _cpu_worker_count, _ensure_warp_module_loaded, _get_cpu_pool, warp_available
from .types import (
    DEFAULT_CREASE_ANGLE_DEG,
    DEFAULT_WALL_OPENING_MAX_DEG,
    WallThicknessResult,
    _R2_G1,
    _R2_G2,
)

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

_WALL_PINNED_LOCK = threading.Lock()
_WALL_PINNED_BY_DEV: dict[str, tuple[threading.Lock, Any, np.ndarray]] = {}
_WALL_ALLOC_SCRATCH_LOCK = threading.Lock()
_WALL_ALLOC_SCRATCH_BY_DEV: dict[str, dict[str, Any]] = {}


def _get_wall_alloc_scratch(dev: str) -> dict[str, Any]:
    st = _WALL_ALLOC_SCRATCH_BY_DEV.get(dev)
    if st is not None:
        return st
    with _WALL_ALLOC_SCRATCH_LOCK:
        st = _WALL_ALLOC_SCRATCH_BY_DEV.get(dev)
        if st is None:
            is_cuda = dev.startswith("cuda")
            h_i32 = wp.empty(1, dtype=wp.int32, device="cpu", pinned=is_cuda)
            st = {
                "lock": threading.Lock(),
                "cap": 0,
                "valid_flag": None,
                "valid_prefix": None,
                "extra": None,
                "extra_scan": None,
                "counts": None,
                "sort_keys": None,
                "sort_vals": None,
                "area_stripes": wp.empty(256, dtype=wp.float64, device=dev),
                "h_i32": h_i32,
                "h_i32_np": h_i32.numpy(),
            }
            _WALL_ALLOC_SCRATCH_BY_DEV[dev] = st
        return st


def _compute_tri_allocation_gpu(
    wp_tri_areas_f64: Any,
    n_tris: int,
    surface_area_mm2: float,
    n_samples: int,
    wk: dict[str, Any],
    dev: str,
) -> tuple[int, int, Any, Any]:
    """100% GPU-resident deterministic triangle sample allocation (zero full-array D2H/H2D)."""
    if n_tris <= 0:
        return 0, 0, wp.empty(0, dtype=wp.int32, device=dev), wp.zeros(1, dtype=wp.int32, device=dev)

    st = _get_wall_alloc_scratch(dev)
    with st["lock"]:
        if st["cap"] < n_tris:
            c = max(16_384, int(n_tris * 1.25))
            st["valid_flag"] = wp.empty(c, dtype=wp.int32, device=dev)
            st["valid_prefix"] = wp.empty(c, dtype=wp.int32, device=dev)
            st["extra"] = wp.empty(c, dtype=wp.int32, device=dev)
            st["extra_scan"] = wp.empty(c, dtype=wp.int32, device=dev)
            st["counts"] = wp.empty(c, dtype=wp.int32, device=dev)
            st["sort_keys"] = wp.empty(2 * c, dtype=wp.uint64, device=dev)
            st["sort_vals"] = wp.empty(2 * c, dtype=wp.int32, device=dev)
            st["cap"] = c

        vflag = st["valid_flag"]
        vpref = st["valid_prefix"]
        wp.launch(
            wk["alloc_mark_valid"],
            dim=n_tris,
            inputs=[wp_tri_areas_f64, vflag],
            device=dev,
        )
        wp.utils.array_scan(vflag[:n_tris], vpref[:n_tris], inclusive=True)
        wp.copy(st["h_i32"], vpref[n_tris - 1 : n_tris], count=1)
        wp.synchronize_device(dev)
        n_valid = int(st["h_i32_np"][0])
        if n_valid <= 0:
            return 0, 0, wp.empty(0, dtype=wp.int32, device=dev), wp.zeros(1, dtype=wp.int32, device=dev)

        n_target = max(n_valid, int(n_samples))
        if n_target > 67_108_863:
            raise ValueError(
                f"GPU wall-thickness reduction supports at most 67,108,863 rays (got {n_target}); "
                "reduce n_samples."
            )
        n_extra = n_target - n_valid
        wp_valid_t = wp.empty(n_valid, dtype=wp.int32, device=dev)
        wp_offsets = wp.empty(n_valid + 1, dtype=wp.int32, device=dev)

        if n_valid == n_tris:
            wp.launch(
                wk["alloc_init_identity"],
                dim=n_valid,
                inputs=[wp_valid_t, wp_offsets, wp.int32(n_valid), wp.int32(1 if n_extra == 0 else 0)],
                device=dev,
            )
            if n_extra == 0:
                return n_valid, n_valid, wp_valid_t, wp_offsets
            total_area = float(surface_area_mm2)
        else:
            wp.launch(
                wk["alloc_compact_valid"],
                dim=n_tris,
                inputs=[vflag, vpref, wp_valid_t],
                device=dev,
            )
            if n_extra == 0:
                wp.launch(
                    wk["alloc_fill_unit_offsets"],
                    dim=n_valid,
                    inputs=[wp_offsets, wp.int32(n_valid)],
                    device=dev,
                )
                return n_valid, n_valid, wp_valid_t, wp_offsets
            n_w = min(256, n_valid)
            wp.launch(
                wk["alloc_sum_valid_area"],
                dim=n_w,
                inputs=[wp_tri_areas_f64, wp_valid_t, wp.int32(n_valid), wp.int32(n_w), st["area_stripes"]],
                device=dev,
            )
            total_area = float(np.sum(st["area_stripes"][:n_w].numpy()))

        if total_area <= 0.0:
            wp.launch(
                wk["alloc_fill_unit_offsets"],
                dim=n_valid,
                inputs=[wp_offsets, wp.int32(n_valid)],
                device=dev,
            )
            return n_valid, n_valid, wp_valid_t, wp_offsets

        extra = st["extra"]
        extra_scan = st["extra_scan"]
        skeys = st["sort_keys"]
        svals = st["sort_vals"]
        wp.launch(
            wk["alloc_floor_frac"],
            dim=n_valid,
            inputs=[wp_tri_areas_f64, wp_valid_t, wp.float64(total_area), wp.float64(n_extra), extra, skeys, svals],
            device=dev,
        )
        wp.utils.array_scan(extra[:n_valid], extra_scan[:n_valid], inclusive=True)
        wp.copy(st["h_i32"], extra_scan[n_valid - 1 : n_valid], count=1)
        wp.synchronize_device(dev)
        sum_extra = int(st["h_i32_np"][0])
        rem = int(n_extra - sum_extra)

        add_const = 1
        if rem == n_valid:
            add_const = 2
        elif rem > 0:
            wp.utils.radix_sort_pairs(skeys, svals, n_valid, begin_bit=0, end_bit=54)
            wp.launch(wk["alloc_add_rem"], dim=rem, inputs=[svals, extra], device=dev)

        counts = st["counts"]
        wp.launch(
            wk["alloc_finalize_counts"],
            dim=n_valid,
            inputs=[extra, wp.int32(add_const), counts, wp_offsets],
            device=dev,
        )
        wp.utils.array_scan(counts[:n_valid], wp_offsets[1 : n_valid + 1], inclusive=True)
        if rem < 0:
            wp.copy(st["h_i32"], wp_offsets[n_valid : n_valid + 1], count=1)
            wp.synchronize_device(dev)
            n_rays = int(st["h_i32_np"][0])
        else:
            n_rays = n_target
        return n_valid, n_rays, wp_valid_t, wp_offsets


def _get_wall_pinned_host(dev: str) -> tuple[threading.Lock, Any, np.ndarray] | None:
    """Return a shared per-device `(lock, wp_pinned_summary_f64, np_view)` avoiding per-part `cudaHostAlloc`."""
    if not dev.startswith("cuda") or wp is None:
        return None
    ent = _WALL_PINNED_BY_DEV.get(dev)
    if ent is not None:
        return ent
    with _WALL_PINNED_LOCK:
        ent = _WALL_PINNED_BY_DEV.get(dev)
        if ent is None:
            buf = wp.empty(WALL_SUMMARY_LEN, dtype=wp.float64, device="cpu", pinned=True)
            ent = (threading.Lock(), buf, buf.numpy())
            _WALL_PINNED_BY_DEV[dev] = ent
        return ent


def _compute_tri_allocation(
    areas: np.ndarray,
    n_samples: int,
    *,
    compute_sample_area: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically allocate >=1 sample per valid triangle plus area-proportional extras."""
    valid_t = np.flatnonzero(areas > 1.0e-12).astype(np.int32)
    if valid_t.size == 0:
        z_i = np.zeros(0, dtype=np.int32)
        z_f = np.zeros(0, dtype=np.float64)
        return z_i, z_i, np.zeros(1, dtype=np.int32), z_f

    n_valid = int(valid_t.size)
    a_valid = areas if n_valid == int(areas.size) else areas[valid_t]
    n_target = max(n_valid, int(n_samples))
    n_extra = n_target - n_valid

    if n_extra == 0:
        counts = np.ones(n_valid, dtype=np.int32)
        offsets = np.arange(n_valid + 1, dtype=np.int32)
        sample_area = (
            np.ascontiguousarray(a_valid, dtype=np.float64)
            if compute_sample_area
            else np.empty(0, dtype=np.float64)
        )
        return valid_t, counts, offsets, sample_area

    total_area = float(a_valid.sum())
    exact_extra = n_extra * (a_valid / total_area)
    extra = np.floor(exact_extra).astype(np.int32)
    rem = int(n_extra - int(extra.sum()))
    if rem == n_valid:
        extra += 1
    elif rem > 0:
        # Exact O(N) bit-identical equivalent of `np.argsort(-frac, kind="mergesort")[:rem]`
        frac = exact_extra - extra
        kth = n_valid - rem
        part_idx = np.argpartition(frac, kth)
        thr = float(frac[part_idx[kth]])
        gt = np.flatnonzero(frac > thr)
        extra[gt] += 1
        need_eq = rem - int(gt.size)
        if need_eq > 0:
            eq = np.flatnonzero(frac == thr)[:need_eq]
            extra[eq] += 1
    counts = (1 + extra).astype(np.int32)
    offsets = np.empty(n_valid + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    if compute_sample_area:
        sample_area = np.ascontiguousarray(
            np.repeat(a_valid / counts.astype(np.float64), counts), dtype=np.float64
        )
    else:
        sample_area = np.empty(0, dtype=np.float64)
    return valid_t, counts, offsets, sample_area


def _compute_tri_insets(
    part: GpuBvhPart,
    crease_edges: np.ndarray,
    crease_inset_mm: float,
) -> np.ndarray:
    """Compute per-triangle minimum barycentric inset `(min_u, min_v, min_w)` away from creases."""
    tri_v = part.verts_mm[part.tris]  # [T, 3, 3]
    len_e0 = np.maximum(np.linalg.norm(tri_v[:, 1] - tri_v[:, 0], axis=1), 1.0e-12)
    len_e1 = np.maximum(np.linalg.norm(tri_v[:, 2] - tri_v[:, 1], axis=1), 1.0e-12)
    len_e2 = np.maximum(np.linalg.norm(tri_v[:, 0] - tri_v[:, 2], axis=1), 1.0e-12)
    two_a = 2.0 * part.tri_areas_mm2
    alt_w = two_a / len_e0
    alt_u = two_a / len_e1
    alt_v = two_a / len_e2

    min_w = np.where(crease_edges[:, 0], np.minimum(0.22, crease_inset_mm / np.maximum(alt_w, 1.0e-9)), 1.0e-4)
    min_u = np.where(crease_edges[:, 1], np.minimum(0.22, crease_inset_mm / np.maximum(alt_u, 1.0e-9)), 1.0e-4)
    min_v = np.where(crease_edges[:, 2], np.minimum(0.22, crease_inset_mm / np.maximum(alt_v, 1.0e-9)), 1.0e-4)
    return np.ascontiguousarray(np.stack([min_u, min_v, min_w], axis=1), dtype=np.float64)


def _ensure_gpu_wall_cache(
    part: GpuBvhPart,
    crease_edges: np.ndarray,
    *,
    wp_smooth_0: Any = None,
    wp_smooth_1: Any = None,
    wp_smooth_2: Any = None,
    n_samples: int,
    crease_angle_deg: float,
    crease_inset_mm: float,
    vol_sign: float = 1.0,
) -> dict[str, Any]:
    """Build or retrieve cached GPU ray tables, leaf-tuned cuBQL BVH, normals, and reduction buffers."""
    v_sign = -1.0 if float(vol_sign) < 0.0 else 1.0
    key = (int(n_samples), float(crease_angle_deg), float(crease_inset_mm), float(v_sign))
    s0_use = wp_smooth_0 if wp_smooth_0 is not None else part._wp_smooth_0
    s1_use = wp_smooth_1 if wp_smooth_1 is not None else part._wp_smooth_1
    s2_use = wp_smooth_2 if wp_smooth_2 is not None else part._wp_smooth_2
    with part._cache_lock:
        is_unsubdiv = (
            part.n_bvh_tris == int(part.tris.shape[0])
            and part._wp_points_f32 is not None
            and int(part._wp_points_f32.shape[0]) == int(part.verts_mm.shape[0])
        )
        pts_f32 = part._wp_orig_points_f32 if part._wp_orig_points_f32 is not None else (part._wp_points_f32 if is_unsubdiv else None)
        idx_i32 = part._wp_orig_indices if part._wp_orig_indices is not None else (part._wp_indices if is_unsubdiv else None)
        geom_sig = (
            int(getattr(part, "_geom_version", 0)),
            id(s0_use),
            id(pts_f32),
            id(idx_i32),
            float(part.origin_mm[0]),
            float(part.origin_mm[1]),
            float(part.origin_mm[2]),
            float(v_sign),
        )
        cached = part._wt_cache.get(key)
        if cached is not None and cached.get("geom_sig") == geom_sig:
            return cached

        # Use 100% GPU allocation on large meshes (>=64k tris) to avoid multi-MB D2H/H2D syncs;
        # small meshes (<64k tris) finish faster in CPU argpartition without 2 CUB scan syncs.
        use_gpu_alloc = (
            part.device.startswith("cuda")
            and wp is not None
            and part._wp_tri_areas_f64 is not None
            and int(part.n_tris) >= 65_536
        )
        wp_valid_t_pre: Any = None
        wp_offsets_pre: Any = None
        valid_t: np.ndarray | None = None
        offsets: np.ndarray | None = None
        if use_gpu_alloc:
            dev_pre = part.device
            wk_pre = _get_wall_warp_kernels()
            _ensure_warp_module_loaded(wk_pre["precompute_rays"], dev_pre)
            n_valid_tris, n_rays, wp_valid_t_pre, wp_offsets_pre = _compute_tri_allocation_gpu(
                part._wp_tri_areas_f64,
                int(part.n_tris),
                float(part.surface_area_mm2),
                n_samples,
                wk_pre,
                dev_pre,
            )
        else:
            valid_t, _, offsets, _ = _compute_tri_allocation(
                part.tri_areas_mm2, n_samples, compute_sample_area=False
            )
            n_valid_tris = int(valid_t.size)
            n_rays = int(offsets[-1])
            if part.device != "numpy" and wp is not None and n_rays > 67_108_863:
                raise ValueError(
                    f"GPU wall-thickness reduction supports at most 67,108,863 rays (got {n_rays}); "
                    "reduce n_samples."
                )

        use_gpu_insets = (
            part.device.startswith("cuda")
            and wp is not None
            and n_rays > 0
            and part._wp_orig_verts_f64 is not None
            and part._wp_orig_tris_i32 is not None
        )
        if use_gpu_insets:
            tri_insets = None
        else:
            ce_cpu = (
                crease_edges
                if isinstance(crease_edges, np.ndarray)
                else np.asarray(crease_edges.numpy(), dtype=np.uint8).reshape(int(part.n_tris), 3).view(bool)
            )
            tri_insets = _compute_tri_insets(part, ce_cpu, crease_inset_mm)

        entry: dict[str, Any] = {
            "geom_sig": geom_sig,
            "n_valid_tris": int(n_valid_tris),
            "n_rays": n_rays,
            "tri_insets_cpu": tri_insets,
            "valid_t_cpu": valid_t,
            "offsets_cpu": offsets,
            "lock": threading.Lock(),
        }
        if part.device != "numpy" and wp is not None and n_rays > 0:
            dev = part.device
            wk = _get_wall_warp_kernels()
            _ensure_warp_module_loaded(wk["precompute_rays"], dev)
            n_tris = int(part.n_tris)

            # Share packed FP32 flat & smooth normals and leaf-tuned cuBQL BVH across n_samples
            norm_key = (-1, float(crease_angle_deg), float(v_sign))
            norm_cache = part._wt_cache.get(norm_key)
            if norm_cache is None or norm_cache.get("geom_sig") != geom_sig:
                wp_tri_n_f32 = wp.empty(n_tris, dtype=wp.vec3f, device=dev)
                wp_smooth_f32 = wp.empty((n_tris, 3), dtype=wp.vec3f, device=dev)
                wp.launch(
                    wk["pack_normals_f32"],
                    dim=n_tris,
                    inputs=[
                        part._wp_tri_normals_f64,
                        s0_use,
                        s1_use,
                        s2_use,
                        wp.float64(v_sign),
                        wp_tri_n_f32,
                        wp_smooth_f32,
                    ],
                    device=dev,
                )
                if part._wp_tri_areas_f64 is not None:
                    wp_tri_areas_f64 = part._wp_tri_areas_f64
                else:
                    wp_tri_areas_f64 = wp.array(
                        np.ascontiguousarray(part.tri_areas_mm2, dtype=np.float64),
                        dtype=wp.float64,
                        device=dev,
                    )
                norm_cache = {
                    "geom_sig": geom_sig,
                    "wp_tri_n_f32": wp_tri_n_f32,
                    "wp_smooth_f32": wp_smooth_f32,
                    "wp_smooth_0": s0_use,
                    "wp_smooth_1": s1_use,
                    "wp_smooth_2": s2_use,
                    "wp_tri_areas_f64": wp_tri_areas_f64,
                    "wp_cubql_tuned": None,
                }
                part._wt_cache[norm_key] = norm_cache

            wp_valid_t = wp_valid_t_pre if wp_valid_t_pre is not None else wp.array(valid_t, dtype=wp.int32, device=dev)
            wp_offsets = wp_offsets_pre if wp_offsets_pre is not None else wp.array(offsets, dtype=wp.int32, device=dev)
            if use_gpu_insets:
                wp_tri_insets = wp.empty(n_tris, dtype=wp.vec3d, device=dev)
                if isinstance(crease_edges, np.ndarray):
                    wp_crease_u8 = wp.array(
                        np.ascontiguousarray(crease_edges, dtype=np.uint8),
                        dtype=wp.uint8,
                        device=dev,
                    )
                else:
                    wp_crease_u8 = crease_edges
                wp.launch(
                    wk["compute_tri_insets"],
                    dim=n_tris,
                    inputs=[
                        part._wp_orig_verts_f64,
                        part._wp_orig_tris_i32,
                        norm_cache["wp_tri_areas_f64"],
                        wp_crease_u8,
                        wp.float64(crease_inset_mm),
                        wp_tri_insets,
                    ],
                    device=dev,
                )
            else:
                wp_tri_insets = wp.array(tri_insets, dtype=wp.vec3d, device=dev)

            wp_ray_start_f32 = wp.empty(n_rays, dtype=wp.vec3f, device=dev)
            wp_ray_dir_f32 = wp.empty(n_rays, dtype=wp.vec3f, device=dev)
            wp_ray_st_i32 = wp.empty(n_rays, dtype=wp.int32, device=dev)
            wp_area_w_i64 = wp.empty(n_rays, dtype=wp.int64, device=dev)

            orig_wp = wp.vec3d(
                float(part.origin_mm[0]),
                float(part.origin_mm[1]),
                float(part.origin_mm[2]),
            )
            surf_area_safe = max(float(part.surface_area_mm2), 1.0e-18)
            area_scale = AREA_WEIGHT_TOTAL_I64 / surf_area_safe
            total_surface_weight = area_scale * max(float(part.surface_area_mm2), 1.0e-12)

            wp.launch(
                wk["precompute_rays"],
                dim=n_rays,
                inputs=[
                    part._wp_orig_verts_f64,
                    part._wp_orig_tris_i32,
                    part._wp_tri_normals_f64,
                    norm_cache["wp_tri_areas_f64"],
                    s0_use,
                    s1_use,
                    s2_use,
                    wp_tri_insets,
                    wp_valid_t,
                    wp_offsets,
                    wp.int32(n_valid_tris),
                    orig_wp,
                    wp.float64(area_scale),
                    wp.float64(v_sign),
                    wp_ray_start_f32,
                    wp_ray_dir_f32,
                    wp_ray_st_i32,
                    wp_area_w_i64,
                ],
                device=dev,
            )

            entry["norm_cache"] = norm_cache
            entry["wp_valid_t"] = wp_valid_t
            entry["wp_offsets"] = wp_offsets
            entry["wp_tri_insets"] = wp_tri_insets
            entry["wp_tri_n_f32"] = norm_cache["wp_tri_n_f32"]
            entry["wp_smooth_f32"] = norm_cache["wp_smooth_f32"]
            entry["wp_smooth_0"] = s0_use
            entry["wp_smooth_1"] = s1_use
            entry["wp_smooth_2"] = s2_use
            entry["wp_ray_start_f32"] = wp_ray_start_f32
            entry["wp_ray_dir_f32"] = wp_ray_dir_f32
            entry["wp_ray_st_i32"] = wp_ray_st_i32
            entry["wp_area_w_i64"] = wp_area_w_i64
            entry["total_surface_weight"] = total_surface_weight
            entry["max_extent_mm"] = float(np.max(part.aabb_max_mm - part.aabb_min_mm))
            entry["graphs"] = {}

            # Persistent per-call working & reduction buffers packed into contiguous slabs (3 mallocs vs 16)
            entry["wp_chord_f32"] = wp.empty(n_rays, dtype=wp.float32, device=dev)
            entry["wp_hit_face_i32"] = wp.empty(n_rays, dtype=wp.int32, device=dev)
            entry["wp_hit_uv_f32"] = wp.empty(n_rays, dtype=wp.vec2f, device=dev)
            entry["wp_tiebreak_tids"] = wp.empty(n_rays, dtype=wp.int32, device=dev)

            n_h1b = HIST1_BANKS * HIST1_BINS
            n_h1 = HIST1_BINS
            n_s1 = HIST1_GROUPS
            n_h2 = 3 * HIST2_BINS
            n_s2 = 3 * HIST2_GROUPS
            n_st = 3 * SCALAR_STRIPES
            i64_tot = n_h1b + n_h1 + n_s1 + n_h2 + n_s2 + n_st + 5 + 3
            i64_slab = wp.empty(i64_tot, dtype=wp.int64, device=dev)
            o = 0
            entry["_wp_i64_slab"] = i64_slab
            entry["wp_hist1_banked"] = i64_slab[o : o + n_h1b]; o += n_h1b
            entry["wp_hist1"] = i64_slab[o : o + n_h1]; o += n_h1
            entry["wp_super1"] = i64_slab[o : o + n_s1]; o += n_s1
            entry["wp_hist2"] = i64_slab[o : o + n_h2]; o += n_h2
            entry["wp_super2"] = i64_slab[o : o + n_s2]; o += n_s2
            entry["wp_stats_striped"] = i64_slab[o : o + n_st]; o += n_st
            entry["wp_stats_i64"] = i64_slab[o : o + 5]; o += 5
            entry["wp_q_rem"] = i64_slab[o : o + 3]

            i32_slab = wp.empty(1 + n_h2 + 3, dtype=wp.int32, device=dev)
            entry["_wp_i32_slab"] = i32_slab
            entry["wp_tiebreak_cnt"] = i32_slab[0:1]
            entry["wp_witness2"] = i32_slab[1 : 1 + n_h2]
            entry["wp_q_b1"] = i32_slab[1 + n_h2 : 1 + n_h2 + 3]

            f32_slab = wp.empty(10, dtype=wp.float32, device=dev)
            entry["_wp_f32_slab"] = f32_slab
            entry["wp_min_t_f32"] = f32_slab[0:1]
            entry["wp_q_lo"] = f32_slab[1:4]
            entry["wp_q_hi"] = f32_slab[4:7]
            entry["wp_q_inv_span"] = f32_slab[7:10]

            entry["wp_summary_f64"] = wp.empty(WALL_SUMMARY_LEN, dtype=wp.float64, device=dev)
            pinned_ent = _get_wall_pinned_host(dev)
            if pinned_ent is not None:
                entry["wp_summary_lock"] = pinned_ent[0]
                entry["wp_summary_host"] = pinned_ent[1]
                entry["summary_host_np"] = pinned_ent[2]
            else:
                entry["wp_summary_lock"] = None
                entry["wp_summary_host"] = None
                entry["summary_host_np"] = None

            # Lazy export buffers allocated only if return_samples=True is requested
            entry["wp_sample_pts_f64"] = None
            entry["wp_chords_f64"] = None

        part._wt_cache[key] = entry
        return entry


def _get_tuned_cubql_mesh(part: GpuBvhPart, cache: dict[str, Any]) -> Any:
    """Lazily construct a leaf-size-tuned cuBQL BVH (leaf=2 on >50k tris, leaf=4 on <=50k tris)."""
    with part._cache_lock:
        norm_cache = cache["norm_cache"]
        tuned = norm_cache.get("wp_cubql_tuned")
        if tuned is not None:
            return tuned
        is_unsubdiv = (
            part.n_bvh_tris == int(part.tris.shape[0])
            and part._wp_points_f32 is not None
            and int(part._wp_points_f32.shape[0]) == int(part.verts_mm.shape[0])
        )
        pts_f32 = part._wp_orig_points_f32 if part._wp_orig_points_f32 is not None else (part._wp_points_f32 if is_unsubdiv else None)
        idx_i32 = part._wp_orig_indices if part._wp_orig_indices is not None else (part._wp_indices if is_unsubdiv else None)
        if pts_f32 is None and wp is not None and part.device != "numpy":
            pts_c = np.ascontiguousarray(part.verts_mm - part.origin_mm, dtype=np.float32)
            pts_f32 = wp.array(pts_c, dtype=wp.vec3f, device=part.device)
            part._wp_orig_points_f32 = pts_f32
        if idx_i32 is None and wp is not None and part.device != "numpy":
            idx_f = np.ascontiguousarray(part.tris.ravel(), dtype=np.int32)
            idx_i32 = wp.array(idx_f, dtype=wp.int32, device=part.device)
            part._wp_orig_indices = idx_i32
        if pts_f32 is not None and idx_i32 is not None and wp is not None:
            leaf_sz = 2 if int(part.n_tris) > 50_000 else 4
            try:
                tuned = wp.Mesh(
                    points=pts_f32,
                    indices=idx_i32,
                    support_winding_number=False,
                    bvh_constructor="cubql",
                    bvh_leaf_size=leaf_sz,
                )
                norm_cache["wp_cubql_tuned"] = tuned
                return tuned
            except Exception:
                pass
        tuned = part._ensure_orig_cubql_mesh() or part._wp_orig_mesh
        norm_cache["wp_cubql_tuned"] = tuned
        return tuned


def _generate_stratified_surface_samples(
    part: GpuBvhPart,
    crease_edges: np.ndarray,
    corner_smooth: np.ndarray,
    *,
    n_samples: int,
    crease_inset_mm: float,
    vol_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic CPU surface sampler (used by pure-NumPy CPU fallback & reference checks)."""
    valid_t, counts, offsets, sample_area = _compute_tri_allocation(part.tri_areas_mm2, n_samples)
    n_r = int(offsets[-1])
    if n_r == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    sample_tri = np.repeat(valid_t, counts)
    local_j = np.arange(n_r, dtype=np.int32) - np.repeat(offsets[:-1], counts)
    tri_k = np.repeat(counts, counts)

    u = np.full(n_r, 1.0 / 3.0, dtype=np.float64)
    v = np.full(n_r, 1.0 / 3.0, dtype=np.float64)
    multi = tri_k > 1
    if np.any(multi):
        jm = local_j[multi].astype(np.float64) + 0.5
        phase = ((sample_tri[multi].astype(np.int64) * 31337) % 1009).astype(np.float64) / 1009.0
        r1 = np.mod(phase + jm * _R2_G1, 1.0)
        r2 = np.mod(phase * 0.6180339887 + jm * _R2_G2, 1.0)
        flip = (r1 + r2) > 1.0
        u[multi] = np.where(flip, 1.0 - r1, r1)
        v[multi] = np.where(flip, 1.0 - r2, r2)
    w = np.maximum(0.0, 1.0 - u - v)

    tri_insets = _compute_tri_insets(part, crease_edges, crease_inset_mm)
    mu = tri_insets[sample_tri, 0]
    mv = tri_insets[sample_tri, 1]
    mw = tri_insets[sample_tri, 2]
    rem_b = np.maximum(0.0, 1.0 - mu - mv - mw)
    u = mu + rem_b * u
    v = mv + rem_b * v
    w = mw + rem_b * w

    tri_v = part.verts_mm[part.tris]
    pts = (
        u[:, None] * tri_v[sample_tri, 0]
        + v[:, None] * tri_v[sample_tri, 1]
        + w[:, None] * tri_v[sample_tri, 2]
    )
    n_out = (
        u[:, None] * corner_smooth[sample_tri, 0]
        + v[:, None] * corner_smooth[sample_tri, 1]
        + w[:, None] * corner_smooth[sample_tri, 2]
    )
    n_len = np.linalg.norm(n_out, axis=1)
    n_out = np.where(
        (n_len > 1.0e-12)[:, None],
        n_out / np.maximum(n_len, 1.0e-12)[:, None],
        part.tri_normals[sample_tri],
    )
    v_sign = -1.0 if float(vol_sign) < 0.0 else 1.0
    return (
        np.ascontiguousarray(sample_tri, dtype=np.int32),
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray((-v_sign) * n_out, dtype=np.float64),
        sample_area,
    )


def _weighted_quantile_exact(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact O(N) weighted quickselect (matches full-sort weighted percentile to 0 ULP)."""
    n = values.size
    if n == 0:
        return float("inf")
    tot = float(weights.sum())
    if tot <= 0.0:
        return float(np.percentile(values, q))
    target = (q / 100.0) * tot
    a = values
    w = weights
    while a.size > 128:
        step = max(1, a.size // 256)
        pivot = float(np.median(a[::step]))
        lt = a < pivot
        w_lt = float(w[lt].sum())
        if target <= w_lt:
            a = a[lt]
            w = w[lt]
            continue
        eq = a == pivot
        w_eq = float(w[eq].sum())
        if target <= w_lt + w_eq:
            return pivot
        gt = a > pivot
        target -= w_lt + w_eq
        a = a[gt]
        w = w[gt]

    order = np.argsort(a, kind="mergesort")
    sv = a[order]
    sw = w[order]
    cum = np.cumsum(sw)
    idx = int(np.searchsorted(cum, target, side="left"))
    return float(sv[min(idx, sv.size - 1)])


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    return _weighted_quantile_exact(values, weights, q)


def check_wall_thickness_gpu(
    part: GpuBvhPart | str | Path | bytes | Mapping[str, Any],
    *,
    min_wall_mm: float | None = None,
    n_samples: int = 60_000,
    max_opening_deg: float = DEFAULT_WALL_OPENING_MAX_DEG,
    crease_angle_deg: float = DEFAULT_CREASE_ANGLE_DEG,
    crease_inset_mm: float = 0.05,
    min_chord_mm: float | None = None,
    confirm_midpoints: bool = True,
    use_cubql: bool = True,
    return_samples: bool = False,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
    device: str | None = None,
) -> WallThicknessResult:
    """Dense inward-normal ray-cast wall thickness & slenderness scanner on GPU.

    Inward-normal CAD wall thickness semantics:
    - Deterministic area-weighted stratified interior samples across EVERY triangle,
      inset away from sharp dihedral creases (> `crease_angle_deg`).
    - Split 64-reg pure-FP32 primary raycast on leaf-tuned cuBQL BVH + fused opposing-wall
      filter and bounded back-ray sign / ray-parity midpoint confirmation + GPU-resident
      deterministic weighted histogram & selective exact FP64 Moller-Trumbore refinement
      replayed via CUDA Graph (eliminating false thin-wall readings across concave air
      gaps while avoiding 8 MB D2H copies and CPU sorting).
    - Opposing-wall opening-angle filter (`dot(n_exit, -n_start) >= cos(max_opening_deg)`),
      excluding 90-degree corners, chamfers, and dovetails while keeping tapered walls.
    - Scope note: Matches rolling-sphere thickness on parallel walls and concentric shells
      (<1% divergence up to 10 deg draft); designed for CNC/3D-print thin-wall & clearance
      gating rather than injection-molding T-junction sink-mark hot spots.
    """
    t0 = time.perf_counter()
    if min_wall_mm is not None and (not math.isfinite(min_wall_mm) or min_wall_mm <= 0.0):
        raise ValueError(f"min_wall_mm must be finite and > 0, got {min_wall_mm}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if min_chord_mm is not None and not (math.isfinite(min_chord_mm) and min_chord_mm >= 0.0):
        raise ValueError(f"min_chord_mm must be finite and >= 0, got {min_chord_mm!r}")
    if not (math.isfinite(crease_inset_mm) and crease_inset_mm >= 0.0):
        raise ValueError(f"crease_inset_mm must be finite and >= 0, got {crease_inset_mm!r}")
    if not (math.isfinite(max_opening_deg) and 0.0 < max_opening_deg < 180.0):
        raise ValueError(f"max_opening_deg must be finite and in (0, 180), got {max_opening_deg!r}")
    if not (math.isfinite(crease_angle_deg) and 0.0 <= crease_angle_deg <= 180.0):
        raise ValueError(f"crease_angle_deg must be finite and in [0, 180], got {crease_angle_deg!r}")

    bvh_part = _coerce_part(
        part,
        default_name="part",
        device=device,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
    )
    active_dev = bvh_part.device
    skip_orig_lbvh = bool(use_cubql and active_dev.startswith("cuda") and bvh_part._watertight_cache is not False)
    crease_edges, corner_smooth, wp_s0, wp_s1, wp_s2 = bvh_part._get_wall_crease_bundle(
        crease_angle_deg, need_orig_mesh=not skip_orig_lbvh
    )
    vol_sign = -1.0 if (bvh_part.watertight and float(bvh_part.signed_volume_mm3) < 0.0) else 1.0

    cos_opening = math.cos(math.radians(max_opening_deg))
    max_t = float(bvh_part.diag_mm) + 1.0
    if min_chord_mm is None:
        min_t = 0.0
    else:
        min_t = float(min_chord_mm)

    use_gpu = active_dev != "numpy" and warp_available() and wp is not None
    if use_gpu:
        cache = _ensure_gpu_wall_cache(
            bvh_part,
            crease_edges,
            wp_smooth_0=wp_s0,
            wp_smooth_1=wp_s1,
            wp_smooth_2=wp_s2,
            n_samples=n_samples,
            crease_angle_deg=crease_angle_deg,
            crease_inset_mm=crease_inset_mm,
            vol_sign=vol_sign,
        )
        n_rays = cache["n_rays"]
        if n_rays == 0:
            return WallThicknessResult(
                passed=None if min_wall_mm is None else False,
                thinnest_measured_mm=float("inf"),
                p01_mm=float("inf"),
                p05_mm=float("inf"),
                median_mm=float("inf"),
                worst_point_a=None,
                worst_point_b=None,
                n_rays=0,
                n_valid_hits=0,
                n_violations=0,
                violation_area_frac=0.0,
                slenderness_ratio=None,
                wall_ms=(time.perf_counter() - t0) * 1.0e3,
                min_wall_mm=min_wall_mm,
                max_opening_deg=max_opening_deg,
                device=active_dev,
                sample_points_mm=np.zeros((0, 3), dtype=np.float64) if return_samples else None,
                sample_chords_mm=np.zeros(0, dtype=np.float64) if return_samples else None,
                sample_valid=np.zeros(0, dtype=bool) if return_samples else None,
                sample_origin_tri=np.zeros(0, dtype=np.int32) if return_samples else None,
                sample_hit_tri=np.zeros(0, dtype=np.int32) if return_samples else None,
                worst_origin_tri=None,
                worst_hit_tri=None,
            )

        wk = _get_wall_warp_kernels()
        _ensure_warp_module_loaded(wk["raycast_raw_f32"], active_dev)
        if confirm_midpoints and bvh_part.watertight:
            if use_cubql:
                mesh_obj = _get_tuned_cubql_mesh(bvh_part, cache)
                confirm_mode = 1
            else:
                with bvh_part._cache_lock:
                    bvh_part._upgrade_bvh_winding_number()
                mesh_obj = bvh_part._wp_orig_mesh
                confirm_mode = 3
        elif confirm_midpoints and not bvh_part.watertight:
            mesh_obj = bvh_part._wp_orig_mesh
            confirm_mode = 2
        else:
            mesh_obj = _get_tuned_cubql_mesh(bvh_part, cache) if use_cubql else bvh_part._wp_orig_mesh
            confirm_mode = 0

        with cache["lock"]:
            if return_samples and cache["wp_sample_pts_f64"] is None:
                cache["wp_sample_pts_f64"] = wp.empty(n_rays, dtype=wp.vec3d, device=active_dev)
                cache["wp_chords_f64"] = wp.empty(n_rays, dtype=wp.float64, device=active_dev)

            use_back_ray = False
            if confirm_mode == 1 and bvh_part.signed_volume_mm3 > 0.0:
                norm_cache = cache["norm_cache"]
                br_ok = norm_cache.get("back_ray_ok")
                if br_ok is None:
                    n_pos = int(bvh_part.n_components)
                    n_shells = int(bvh_part._rep_verts_mm.shape[0])
                    if n_pos != 1:
                        br_ok = False
                    elif n_shells <= 1:
                        br_ok = True
                    else:
                        neg_tris = getattr(bvh_part, "_neg_shell_rep_tris_cache", None)
                        if (
                            neg_tris is not None
                            and neg_tris.size > 0
                            and active_dev != "numpy"
                            and bvh_part._wp_orig_verts_f64 is not None
                            and bvh_part._wp_orig_tris_i32 is not None
                        ):
                            wp_neg = wp.array(
                                np.ascontiguousarray(neg_tris, dtype=np.int32),
                                dtype=wp.int32,
                                device=active_dev,
                            )
                            wp_ok = wp.full(1, wp.int32(1), dtype=wp.int32, device=active_dev)
                            orig_d = wp.vec3d(
                                float(bvh_part.origin_mm[0]),
                                float(bvh_part.origin_mm[1]),
                                float(bvh_part.origin_mm[2]),
                            )
                            lo_c = bvh_part.aabb_min_mm - bvh_part.origin_mm
                            hi_c = bvh_part.aabb_max_mm - bvh_part.origin_mm
                            s_eps = max(1.0e-7, min(1.0e-4, 0.25 * min_t)) if min_t > 0.0 else 1.0e-6
                            wp.launch(
                                wk["check_nested_cavities"],
                                dim=int(neg_tris.size),
                                inputs=[
                                    mesh_obj.id,
                                    wp_neg,
                                    bvh_part._wp_orig_verts_f64,
                                    bvh_part._wp_orig_tris_i32,
                                    cache["wp_tri_n_f32"],
                                    orig_d,
                                    wp.vec3f(float(lo_c[0]), float(lo_c[1]), float(lo_c[2])),
                                    wp.vec3f(float(hi_c[0]), float(hi_c[1]), float(hi_c[2])),
                                    wp.float32(s_eps),
                                    wp.float32(s_eps),
                                    wp.float32(max_t),
                                    wp_ok,
                                ],
                                device=active_dev,
                            )
                            br_ok = int(wp_ok.numpy()[0]) != 0
                        else:
                            br_ok = False
                    norm_cache["back_ray_ok"] = bool(br_ok)
                use_back_ray = bool(br_ok)
            back_ray_confirm_thresh = (
                float(min_wall_mm) * 1.05 + 4.0 * float(bvh_part.bvh_eps_mm)
                if (use_back_ray and min_wall_mm is not None)
                else 0.0
            )
            pinned_host = cache["wp_summary_host"]
            pinned_lock = cache.get("wp_summary_lock")

            # Fast-path CUDA Graph lookup before constructing launch closures (exact float keys)
            graph_key = (
                confirm_mode,
                use_back_ray,
                bool(return_samples),
                int(mesh_obj.id),
                None if min_wall_mm is None else float(min_wall_mm),
                float(max_opening_deg),
                float(min_t),
                float(vol_sign),
            )
            graphs = cache["graphs"]
            graph = graphs.get(graph_key)
            if graph is not None:
                if pinned_lock is not None:
                    with pinned_lock:
                        wp.capture_launch(graph)
                        wp.synchronize_device(active_dev)
                        summary = np.array(cache["summary_host_np"], dtype=np.float64, copy=True)
                else:
                    wp.capture_launch(graph)
                    if pinned_host is not None:
                        wp.synchronize_device(active_dev)
                        summary = np.array(cache["summary_host_np"], dtype=np.float64, copy=True)
                    else:
                        summary = np.array(cache["wp_summary_f64"].numpy(), dtype=np.float64, copy=True)
            else:
                has_min_wall = 1 if min_wall_mm is not None else 0
                viol_eps = min(1.0e-7, 1.0e-5 * float(min_wall_mm)) if min_wall_mm is not None else 0.0
                viol_floor_f64 = (float(min_wall_mm) - viol_eps) if min_wall_mm is not None else 0.0
                step_eps = min(1.0e-4, 0.25 * min_t) if min_t > 0.0 else 0.0
                t_start = step_eps
                refine_tol = max(1.0e-4, 2.0e-5 * float(bvh_part.diag_mm))
                r1_dim = min(n_rays, 65536)
                r2_dim = min(n_rays, 131072)
                tb_dim = min(n_rays, 4096)

                def _launch_gpu_pipeline() -> None:
                    # 0. Reset GPU scratch buffers on stream (<5 us)
                    wp.launch(
                        wk["reset_scratch"],
                        dim=3 * HIST2_BINS,
                        inputs=[
                            cache["wp_hist1_banked"],
                            cache["wp_super1"],
                            cache["wp_hist2"],
                            cache["wp_witness2"],
                            cache["wp_stats_striped"],
                            cache["wp_stats_i64"],
                            cache["wp_min_t_f32"],
                            cache["wp_tiebreak_cnt"],
                        ],
                        device=active_dev,
                    )

                    # 1-2. Primary raycast + opposing-wall filter & midpoint confirmation
                    # On Warp CPU, parallelize across disjoint zero-copy ray slices (Warp CPU kernels release GIL)
                    cpu_n_workers = _cpu_worker_count() if (not active_dev.startswith("cuda") and n_rays >= 4096) else 1
                    cpu_pool = _get_cpu_pool(cpu_n_workers) if cpu_n_workers > 1 else None
                    if cpu_pool is not None:
                        _ensure_warp_module_loaded(wk["raycast_raw_f32"], active_dev)
                        step_r = (n_rays + cpu_n_workers - 1) // cpu_n_workers
                        slices = [(i * step_r, min(n_rays, (i + 1) * step_r)) for i in range(cpu_n_workers) if i * step_r < n_rays]
                        rs_all = cache["wp_ray_start_f32"]
                        rd_all = cache["wp_ray_dir_f32"]
                        st_all = cache["wp_ray_st_i32"]
                        ch_all = cache["wp_chord_f32"]
                        hf_all = cache["wp_hit_face_i32"]
                        uv_all = cache["wp_hit_uv_f32"]
                        tn_all = cache["wp_tri_n_f32"]
                        sm_all = cache["wp_smooth_f32"]
                        mesh_id = mesh_obj.id

                        if confirm_mode == 1 or confirm_mode == 3:
                            aabb_lo_c = bvh_part.aabb_min_mm - bvh_part.origin_mm
                            aabb_hi_c = bvh_part.aabb_max_mm - bvh_part.origin_mm
                            lo_wp = wp.vec3f(float(aabb_lo_c[0]), float(aabb_lo_c[1]), float(aabb_lo_c[2]))
                            hi_wp = wp.vec3f(float(aabb_hi_c[0]), float(aabb_hi_c[1]), float(aabb_hi_c[2]))
                            tb_all = cache["wp_tiebreak_tids"]
                            tb_cnts = [wp.zeros(1, dtype=wp.int32, device=active_dev) for _ in slices]

                            def _cpu_slice_13(args_w: tuple[int, tuple[int, int]]) -> None:
                                wi, (a, b) = args_w
                                dim_w = b - a
                                wp.launch(
                                    wk["raycast_raw_f32"],
                                    dim=dim_w,
                                    inputs=[
                                        mesh_id, rs_all[a:b], rd_all[a:b], st_all[a:b],
                                        wp.float32(t_start), wp.float32(step_eps), wp.float32(max_t), wp.float32(min_t),
                                        wp.float32(vol_sign),
                                        ch_all[a:b], hf_all[a:b], uv_all[a:b],
                                    ],
                                    device=active_dev,
                                )
                                if use_back_ray:
                                    wp.launch(
                                        wk["filter_confirm_back_ray"],
                                        dim=dim_w,
                                        inputs=[
                                            mesh_id, rs_all[a:b], rd_all[a:b], tn_all, sm_all, uv_all[a:b],
                                            wp.float32(cos_opening), wp.float32(back_ray_confirm_thresh),
                                            ch_all[a:b], hf_all[a:b], tb_all[a:b], tb_cnts[wi],
                                        ],
                                        device=active_dev,
                                    )
                                else:
                                    wp.launch(
                                        wk["filter_confirm_parity"],
                                        dim=dim_w,
                                        inputs=[
                                            mesh_id, rs_all[a:b], rd_all[a:b], tn_all, sm_all, uv_all[a:b],
                                            lo_wp, hi_wp, wp.float32(cos_opening),
                                            ch_all[a:b], hf_all[a:b], tb_all[a:b], tb_cnts[wi],
                                        ],
                                        device=active_dev,
                                    )

                            list(cpu_pool.map(_cpu_slice_13, list(enumerate(slices))))
                            tb_np = tb_all.numpy()
                            gathered: list[np.ndarray] = []
                            for wi, (a, b) in enumerate(slices):
                                cw = min(int(tb_cnts[wi].numpy()[0]), b - a)
                                if cw > 0:
                                    gathered.append(tb_np[a : a + cw].copy() + np.int32(a))
                            if gathered:
                                merged_tb = np.concatenate(gathered)
                                tot_tb = int(merged_tb.size)
                                tb_np[:tot_tb] = merged_tb
                                cache["wp_tiebreak_cnt"].numpy()[0] = np.int32(tot_tb)
                                wp.launch(
                                    wk["confirm_parity_tiebreak"],
                                    dim=min(tot_tb, tb_dim),
                                    inputs=[
                                        mesh_id, rs_all, rd_all, lo_wp, hi_wp,
                                        tb_all, cache["wp_tiebreak_cnt"], wp.int32(min(tot_tb, tb_dim)),
                                        ch_all, hf_all,
                                    ],
                                    device=active_dev,
                                )
                            if confirm_mode == 3:
                                confirm_thresh = float(1.25 * min_wall_mm) if min_wall_mm is not None else float(max_t)
                                orig_id = bvh_part._wp_orig_mesh.id

                                def _cpu_slice_w3(ab: tuple[int, int]) -> None:
                                    a, b = ab
                                    wp.launch(
                                        wk["filter_confirm_winding"],
                                        dim=b - a,
                                        inputs=[
                                            orig_id, rs_all[a:b], rd_all[a:b], tn_all, sm_all, uv_all[a:b],
                                            wp.float32(cos_opening), wp.int32(0), wp.float32(max_t),
                                            wp.float32(confirm_thresh), wp.float32(vol_sign), ch_all[a:b], hf_all[a:b],
                                        ],
                                        device=active_dev,
                                    )

                                list(cpu_pool.map(_cpu_slice_w3, slices))
                        elif confirm_mode == 0:
                            def _cpu_slice_0(ab: tuple[int, int]) -> None:
                                a, b = ab
                                dim_w = b - a
                                wp.launch(
                                    wk["raycast_raw_f32"],
                                    dim=dim_w,
                                    inputs=[
                                        mesh_id, rs_all[a:b], rd_all[a:b], st_all[a:b],
                                        wp.float32(t_start), wp.float32(step_eps), wp.float32(max_t), wp.float32(min_t),
                                        wp.float32(vol_sign),
                                        ch_all[a:b], hf_all[a:b], uv_all[a:b],
                                    ],
                                    device=active_dev,
                                )
                                wp.launch(
                                    wk["filter_only_f32"],
                                    dim=dim_w,
                                    inputs=[
                                        rd_all[a:b], tn_all, sm_all, uv_all[a:b],
                                        wp.float32(cos_opening), ch_all[a:b], hf_all[a:b],
                                    ],
                                    device=active_dev,
                                )

                            list(cpu_pool.map(_cpu_slice_0, slices))
                        else:
                            confirm_thresh = float(1.25 * min_wall_mm) if min_wall_mm is not None else float(max_t)
                            orig_id = bvh_part._wp_orig_mesh.id

                            def _cpu_slice_2(ab: tuple[int, int]) -> None:
                                a, b = ab
                                dim_w = b - a
                                wp.launch(
                                    wk["raycast_raw_f32"],
                                    dim=dim_w,
                                    inputs=[
                                        mesh_id, rs_all[a:b], rd_all[a:b], st_all[a:b],
                                        wp.float32(t_start), wp.float32(step_eps), wp.float32(max_t), wp.float32(min_t),
                                        wp.float32(vol_sign),
                                        ch_all[a:b], hf_all[a:b], uv_all[a:b],
                                    ],
                                    device=active_dev,
                                )
                                wp.launch(
                                    wk["filter_confirm_winding"],
                                    dim=dim_w,
                                    inputs=[
                                        orig_id, rs_all[a:b], rd_all[a:b], tn_all, sm_all, uv_all[a:b],
                                        wp.float32(cos_opening), wp.int32(1), wp.float32(max_t),
                                        wp.float32(confirm_thresh), wp.float32(vol_sign), ch_all[a:b], hf_all[a:b],
                                    ],
                                    device=active_dev,
                                )

                            list(cpu_pool.map(_cpu_slice_2, slices))
                    else:
                        # 1. Ultra-lean 64-reg pure-FP32 primary raycast kernel (back-face sign filter only)
                        wp.launch(
                            wk["raycast_raw_f32"],
                            dim=n_rays,
                            inputs=[
                                mesh_obj.id,
                                cache["wp_ray_start_f32"],
                                cache["wp_ray_dir_f32"],
                                cache["wp_ray_st_i32"],
                                wp.float32(t_start),
                                wp.float32(step_eps),
                                wp.float32(max_t),
                                wp.float32(min_t),
                                wp.float32(vol_sign),
                                cache["wp_chord_f32"],
                                cache["wp_hit_face_i32"],
                                cache["wp_hit_uv_f32"],
                            ],
                            device=active_dev,
                        )

                        # 2. Fused smooth-normal opposing-wall filter + midpoint confirmation
                        if confirm_mode == 0:
                            wp.launch(
                                wk["filter_only_f32"],
                                dim=n_rays,
                                inputs=[
                                    cache["wp_ray_dir_f32"],
                                    cache["wp_tri_n_f32"],
                                    cache["wp_smooth_f32"],
                                    cache["wp_hit_uv_f32"],
                                    wp.float32(cos_opening),
                                    cache["wp_chord_f32"],
                                    cache["wp_hit_face_i32"],
                                ],
                                device=active_dev,
                            )
                        elif confirm_mode == 1 or confirm_mode == 3:
                            aabb_lo_c = bvh_part.aabb_min_mm - bvh_part.origin_mm
                            aabb_hi_c = bvh_part.aabb_max_mm - bvh_part.origin_mm
                            lo_wp = wp.vec3f(float(aabb_lo_c[0]), float(aabb_lo_c[1]), float(aabb_lo_c[2]))
                            hi_wp = wp.vec3f(float(aabb_hi_c[0]), float(aabb_hi_c[1]), float(aabb_hi_c[2]))
                            if use_back_ray:
                                wp.launch(
                                    wk["filter_confirm_back_ray"],
                                    dim=n_rays,
                                    inputs=[
                                        mesh_obj.id,
                                        cache["wp_ray_start_f32"],
                                        cache["wp_ray_dir_f32"],
                                        cache["wp_tri_n_f32"],
                                        cache["wp_smooth_f32"],
                                        cache["wp_hit_uv_f32"],
                                        wp.float32(cos_opening),
                                        wp.float32(back_ray_confirm_thresh),
                                        cache["wp_chord_f32"],
                                        cache["wp_hit_face_i32"],
                                        cache["wp_tiebreak_tids"],
                                        cache["wp_tiebreak_cnt"],
                                    ],
                                    device=active_dev,
                                )
                            else:
                                wp.launch(
                                    wk["filter_confirm_parity"],
                                    dim=n_rays,
                                    inputs=[
                                        mesh_obj.id,
                                        cache["wp_ray_start_f32"],
                                        cache["wp_ray_dir_f32"],
                                        cache["wp_tri_n_f32"],
                                        cache["wp_smooth_f32"],
                                        cache["wp_hit_uv_f32"],
                                        lo_wp,
                                        hi_wp,
                                        wp.float32(cos_opening),
                                        cache["wp_chord_f32"],
                                        cache["wp_hit_face_i32"],
                                        cache["wp_tiebreak_tids"],
                                        cache["wp_tiebreak_cnt"],
                                    ],
                                    device=active_dev,
                                )
                            wp.launch(
                                wk["confirm_parity_tiebreak"],
                                dim=tb_dim,
                                block_dim=32,
                                inputs=[
                                    mesh_obj.id,
                                    cache["wp_ray_start_f32"],
                                    cache["wp_ray_dir_f32"],
                                    lo_wp,
                                    hi_wp,
                                    cache["wp_tiebreak_tids"],
                                    cache["wp_tiebreak_cnt"],
                                    wp.int32(tb_dim),
                                    cache["wp_chord_f32"],
                                    cache["wp_hit_face_i32"],
                                ],
                                device=active_dev,
                            )
                            if confirm_mode == 3:
                                confirm_thresh = float(1.25 * min_wall_mm) if min_wall_mm is not None else float(max_t)
                                wp.launch(
                                    wk["filter_confirm_winding"],
                                    dim=n_rays,
                                    inputs=[
                                        bvh_part._wp_orig_mesh.id,
                                        cache["wp_ray_start_f32"],
                                        cache["wp_ray_dir_f32"],
                                        cache["wp_tri_n_f32"],
                                        cache["wp_smooth_f32"],
                                        cache["wp_hit_uv_f32"],
                                        wp.float32(cos_opening),
                                        wp.int32(0),
                                        wp.float32(max_t),
                                        wp.float32(confirm_thresh),
                                        wp.float32(vol_sign),
                                        cache["wp_chord_f32"],
                                        cache["wp_hit_face_i32"],
                                    ],
                                    device=active_dev,
                                )
                        else:
                            confirm_thresh = float(1.25 * min_wall_mm) if min_wall_mm is not None else float(max_t)
                            wp.launch(
                                wk["filter_confirm_winding"],
                                dim=n_rays,
                                inputs=[
                                    bvh_part._wp_orig_mesh.id,
                                    cache["wp_ray_start_f32"],
                                    cache["wp_ray_dir_f32"],
                                    cache["wp_tri_n_f32"],
                                    cache["wp_smooth_f32"],
                                    cache["wp_hit_uv_f32"],
                                    wp.float32(cos_opening),
                                    wp.int32(1),
                                    wp.float32(max_t),
                                    wp.float32(confirm_thresh),
                                    wp.float32(vol_sign),
                                    cache["wp_chord_f32"],
                                    cache["wp_hit_face_i32"],
                                ],
                                device=active_dev,
                            )

                    # 3. GPU Pass-1 grid-stride RLE reduction + 4-banked int64 log2 histogram
                    wp.launch(
                        wk["reduce_pass1"],
                        dim=r1_dim,
                        inputs=[
                            cache["wp_chord_f32"],
                            cache["wp_area_w_i64"],
                            wp.int32(n_rays),
                            wp.int32(r1_dim),
                            wp.float32(min_t),
                            wp.int32(has_min_wall),
                            wp.float32(viol_floor_f64),
                            cache["wp_hist1_banked"],
                            cache["wp_stats_striped"],
                            cache["wp_min_t_f32"],
                        ],
                        device=active_dev,
                    )

                    # 4. 2048-thread parallel collapse of 4 banks -> flat hist1[2048] + super1[64] + scalars
                    wp.launch(
                        wk["collapse_hist1"],
                        dim=HIST1_BINS,
                        inputs=[
                            cache["wp_hist1_banked"],
                            cache["wp_stats_striped"],
                            cache["wp_hist1"],
                            cache["wp_super1"],
                            cache["wp_stats_i64"],
                        ],
                        device=active_dev,
                    )

                    # 5. 3-thread parallel 2-level Pass-1 quantile bin selection
                    wp.launch(
                        wk["select_pass1"],
                        dim=3,
                        inputs=[
                            cache["wp_hist1"],
                            cache["wp_super1"],
                            cache["wp_stats_i64"],
                            cache["wp_q_b1"],
                            cache["wp_q_rem"],
                            cache["wp_q_lo"],
                            cache["wp_q_hi"],
                            cache["wp_q_inv_span"],
                        ],
                        device=active_dev,
                    )

                    # 6. Range-guarded Pass-2 4096-sub-bin zoom histogram + selective exact FP64 refinement
                    wp.launch(
                        wk["reduce_pass2"],
                        dim=r2_dim,
                        inputs=[
                            cache["wp_chord_f32"],
                            cache["wp_hit_face_i32"],
                            cache["wp_area_w_i64"],
                            bvh_part._wp_orig_verts_f64,
                            bvh_part._wp_orig_tris_i32,
                            bvh_part._wp_tri_normals_f64,
                            cache["wp_smooth_0"],
                            cache["wp_smooth_1"],
                            cache["wp_smooth_2"],
                            cache["wp_tri_insets"],
                            cache["wp_valid_t"],
                            cache["wp_offsets"],
                            wp.int32(cache["n_valid_tris"]),
                            wp.int32(n_rays),
                            wp.int32(r2_dim),
                            wp.float32(min_t),
                            wp.int32(has_min_wall),
                            wp.float64(viol_floor_f64),
                            wp.float32(viol_floor_f64),
                            wp.float32(refine_tol),
                            cache["wp_q_b1"],
                            cache["wp_q_lo"],
                            cache["wp_q_hi"],
                            cache["wp_q_inv_span"],
                            cache["wp_min_t_f32"],
                            wp.float64(vol_sign),
                            cache["wp_hist2"],
                            cache["wp_witness2"],
                            cache["wp_stats_i64"],
                        ],
                        device=active_dev,
                    )

                    # 7. Parallel super-bin reduction of 3 x 4096 Pass-2 histograms (192 threads)
                    wp.launch(
                        wk["sum_hist2_super"],
                        dim=3 * HIST2_GROUPS,
                        inputs=[
                            cache["wp_hist2"],
                            cache["wp_super2"],
                        ],
                        device=active_dev,
                    )

                    # 8. 4-thread parallel FP64 finalizer: worst endpoints + quantile witnesses -> 128B summary
                    wp.launch(
                        wk["finalize_f64"],
                        dim=4,
                        inputs=[
                            cache["wp_chord_f32"],
                            cache["wp_hit_face_i32"],
                            bvh_part._wp_orig_verts_f64,
                            bvh_part._wp_orig_tris_i32,
                            bvh_part._wp_tri_normals_f64,
                            cache["wp_smooth_0"],
                            cache["wp_smooth_1"],
                            cache["wp_smooth_2"],
                            cache["wp_tri_insets"],
                            cache["wp_valid_t"],
                            cache["wp_offsets"],
                            wp.int32(cache["n_valid_tris"]),
                            cache["wp_q_b1"],
                            cache["wp_q_rem"],
                            cache["wp_hist2"],
                            cache["wp_super2"],
                            cache["wp_witness2"],
                            cache["wp_stats_i64"],
                            wp.float64(vol_sign),
                            cache["wp_summary_f64"],
                        ],
                        device=active_dev,
                    )

                    if return_samples:
                        wp.launch(
                            wk["export_samples_f64"],
                            dim=n_rays,
                            inputs=[
                                cache["wp_chord_f32"],
                                cache["wp_hit_face_i32"],
                                bvh_part._wp_orig_verts_f64,
                                bvh_part._wp_orig_tris_i32,
                                bvh_part._wp_tri_normals_f64,
                                cache["wp_smooth_0"],
                                cache["wp_smooth_1"],
                                cache["wp_smooth_2"],
                                cache["wp_tri_insets"],
                                cache["wp_valid_t"],
                                cache["wp_offsets"],
                                wp.int32(cache["n_valid_tris"]),
                                wp.float32(min_t),
                                wp.float64(vol_sign),
                                cache["wp_sample_pts_f64"],
                                cache["wp_chords_f64"],
                            ],
                            device=active_dev,
                        )

                    if pinned_host is not None:
                        wp.copy(pinned_host, cache["wp_summary_f64"])

                def _run_and_read_summary() -> np.ndarray:
                    if active_dev.startswith("cuda") and len(graphs) < 8:
                        try:
                            with wp.ScopedCapture(device=active_dev) as cap:
                                _launch_gpu_pipeline()
                            graphs[graph_key] = cap.graph
                            wp.capture_launch(cap.graph)
                        except Exception:
                            _launch_gpu_pipeline()
                    else:
                        _launch_gpu_pipeline()
                    if pinned_host is not None:
                        wp.synchronize_device(active_dev)
                        return np.array(cache["summary_host_np"], dtype=np.float64, copy=True)
                    return np.array(cache["wp_summary_f64"].numpy(), dtype=np.float64, copy=True)

                if pinned_lock is not None:
                    with pinned_lock:
                        summary = _run_and_read_summary()
                else:
                    summary = _run_and_read_summary()

            sample_pts_out: np.ndarray | None = None
            chords_out: np.ndarray | None = None
            valid_out: np.ndarray | None = None
            sample_origin_tri_out: np.ndarray | None = None
            sample_hit_tri_out: np.ndarray | None = None
            if return_samples:
                sample_pts_out = np.array(cache["wp_sample_pts_f64"].numpy(), dtype=np.float64, copy=True)
                chords_out = np.array(cache["wp_chords_f64"].numpy(), dtype=np.float64, copy=True)
                raw_orig_tri = np.array(cache["wp_ray_st_i32"].numpy(), dtype=np.int32, copy=True)
                raw_hit_tri = np.array(cache["wp_hit_face_i32"].numpy(), dtype=np.int32, copy=True)
                valid_out = (
                    (chords_out > min_t)
                    & np.isfinite(chords_out)
                    & (raw_orig_tri >= 0)
                    & (raw_hit_tri >= 0)
                )
                sample_origin_tri_out = raw_orig_tri
                sample_hit_tri_out = np.where(valid_out, raw_hit_tri, np.int32(-1)).astype(
                    np.int32, copy=False
                )

        n_valid_hits = int(round(float(summary[0])))
        if n_valid_hits == 0:
            return WallThicknessResult(
                passed=None if min_wall_mm is None else False,
                thinnest_measured_mm=float("inf"),
                p01_mm=float("inf"),
                p05_mm=float("inf"),
                median_mm=float("inf"),
                worst_point_a=None,
                worst_point_b=None,
                n_rays=n_rays,
                n_valid_hits=0,
                n_violations=0,
                violation_area_frac=0.0,
                slenderness_ratio=None,
                wall_ms=(time.perf_counter() - t0) * 1.0e3,
                min_wall_mm=min_wall_mm,
                max_opening_deg=max_opening_deg,
                device=active_dev,
                sample_points_mm=sample_pts_out,
                sample_chords_mm=chords_out,
                sample_valid=valid_out,
                sample_origin_tri=sample_origin_tri_out,
                sample_hit_tri=sample_hit_tri_out,
                worst_origin_tri=None,
                worst_hit_tri=None,
            )

        thinnest = float(summary[4])
        worst_a = (float(summary[5]), float(summary[6]), float(summary[7]))
        worst_b = (float(summary[8]), float(summary[9]), float(summary[10]))
        p01 = max(thinnest, float(summary[12]))
        p05 = max(p01, float(summary[13]))
        med = max(p05, float(summary[14]))
        worst_orig_raw = int(round(float(summary[15])))
        worst_hit_raw = int(round(float(summary[16])))
        worst_origin_tri: int | None = worst_orig_raw if worst_orig_raw >= 0 else None
        worst_hit_tri: int | None = worst_hit_raw if worst_hit_raw >= 0 else None

        if min_wall_mm is not None:
            n_viols = max(0, int(round(float(summary[1]))))
            viol_frac = max(0.0, float(summary[2]) / cache["total_surface_weight"])
            passed: bool | None = n_viols == 0
        else:
            n_viols = 0
            viol_frac = 0.0
            passed = None

        max_extent = cache["max_extent_mm"]
        slenderness = (max_extent / thinnest) if thinnest > 1.0e-9 else None

        return WallThicknessResult(
            passed=passed,
            thinnest_measured_mm=thinnest,
            p01_mm=p01,
            p05_mm=p05,
            median_mm=med,
            worst_point_a=worst_a,
            worst_point_b=worst_b,
            n_rays=n_rays,
            n_valid_hits=n_valid_hits,
            n_violations=n_viols,
            violation_area_frac=viol_frac,
            slenderness_ratio=slenderness,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            min_wall_mm=min_wall_mm,
            max_opening_deg=max_opening_deg,
            device=active_dev,
            sample_points_mm=sample_pts_out,
            sample_chords_mm=chords_out,
            sample_valid=valid_out,
            sample_origin_tri=sample_origin_tri_out,
            sample_hit_tri=sample_hit_tri_out,
            worst_origin_tri=worst_origin_tri,
            worst_hit_tri=worst_hit_tri,
        )

    # Pure-NumPy CPU fallback path (caches deterministic stratified rays per geometry version)
    np_cache_key = (
        -2,
        int(n_samples),
        float(crease_angle_deg),
        float(crease_inset_mm),
        float(vol_sign),
    )
    np_geom_sig = (
        int(getattr(bvh_part, "_geom_version", 0)),
        float(bvh_part.origin_mm[0]),
        float(bvh_part.origin_mm[1]),
        float(bvh_part.origin_mm[2]),
        float(vol_sign),
    )
    with bvh_part._cache_lock:
        np_cached = bvh_part._wt_cache.get(np_cache_key)
        if np_cached is not None and np_cached.get("geom_sig") == np_geom_sig:
            sample_tri = np_cached["sample_tri"]
            sample_pts = np_cached["sample_pts"]
            sample_dirs = np_cached["sample_dirs"]
            sample_area = np_cached["sample_area"]
        else:
            sample_tri, sample_pts, sample_dirs, sample_area = _generate_stratified_surface_samples(
                bvh_part,
                crease_edges,
                corner_smooth,
                n_samples=n_samples,
                crease_inset_mm=crease_inset_mm,
                vol_sign=vol_sign,
            )
            bvh_part._wt_cache[np_cache_key] = {
                "geom_sig": np_geom_sig,
                "sample_tri": sample_tri,
                "sample_pts": sample_pts,
                "sample_dirs": sample_dirs,
                "sample_area": sample_area,
            }
    n_rays = int(sample_tri.size)
    if n_rays == 0:
        return WallThicknessResult(
            passed=None if min_wall_mm is None else False,
            thinnest_measured_mm=float("inf"),
            p01_mm=float("inf"),
            p05_mm=float("inf"),
            median_mm=float("inf"),
            worst_point_a=None,
            worst_point_b=None,
            n_rays=0,
            n_valid_hits=0,
            n_violations=0,
            violation_area_frac=0.0,
            slenderness_ratio=None,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            min_wall_mm=min_wall_mm,
            max_opening_deg=max_opening_deg,
            device=active_dev,
            sample_points_mm=np.zeros((0, 3), dtype=np.float64) if return_samples else None,
            sample_chords_mm=np.zeros(0, dtype=np.float64) if return_samples else None,
            sample_valid=np.zeros(0, dtype=bool) if return_samples else None,
            sample_origin_tri=np.zeros(0, dtype=np.int32) if return_samples else None,
            sample_hit_tri=np.zeros(0, dtype=np.int32) if return_samples else None,
            worst_origin_tri=None,
            worst_hit_tri=None,
        )
    tri_pts, cpu_bvh = bvh_part._get_cpu_orig_bvh()
    chords, exit_pts, valid, exit_tri = _cpu_raycast_wall_thickness(
        tri_pts,
        bvh_part.tri_normals,
        corner_smooth,
        cpu_bvh,
        sample_tri,
        sample_pts,
        sample_dirs,
        max_t=max_t,
        cos_opening=cos_opening,
        min_t=min_t,
        vol_sign=vol_sign,
    )
    if confirm_midpoints and bvh_part.watertight and np.any(valid):
        v_idx = np.flatnonzero(valid)
        order_v = v_idx[np.argsort(chords[v_idx], kind="mergesort")]
        check_set = order_v[: min(256, order_v.size)]
        if min_wall_mm is not None:
            near_viol = v_idx[chords[v_idx] < 1.25 * min_wall_mm]
            if near_viol.size > 0:
                check_set = np.unique(np.concatenate([check_set, near_viol]))
        mids = 0.5 * (sample_pts[check_set] + exit_pts[check_set])
        is_inside = _cpu_point_in_mesh_parity(mids, tri_pts, cpu_bvh)
        rejected = check_set[~is_inside]
        valid[rejected] = False
        exit_tri[rejected] = -1
    valid &= (sample_tri >= 0) & (exit_tri >= 0)
    exit_tri[~valid] = -1
    sample_pts_out = sample_pts.copy() if return_samples else None
    sample_origin_tri_out = sample_tri.astype(np.int32, copy=True) if return_samples else None
    sample_hit_tri_out = exit_tri.astype(np.int32, copy=True) if return_samples else None

    n_valid_hits = int(np.count_nonzero(valid))
    if n_valid_hits == 0:
        return WallThicknessResult(
            passed=None if min_wall_mm is None else False,
            thinnest_measured_mm=float("inf"),
            p01_mm=float("inf"),
            p05_mm=float("inf"),
            median_mm=float("inf"),
            worst_point_a=None,
            worst_point_b=None,
            n_rays=n_rays,
            n_valid_hits=0,
            n_violations=0,
            violation_area_frac=0.0,
            slenderness_ratio=None,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            min_wall_mm=min_wall_mm,
            max_opening_deg=max_opening_deg,
            device=active_dev,
            sample_points_mm=sample_pts_out,
            sample_chords_mm=chords.copy() if return_samples else None,
            sample_valid=valid.copy() if return_samples else None,
            sample_origin_tri=sample_origin_tri_out,
            sample_hit_tri=sample_hit_tri_out,
            worst_origin_tri=None,
            worst_hit_tri=None,
        )

    v_chords = chords[valid]
    v_areas = sample_area[valid]
    v_idx = np.flatnonzero(valid)
    worst_loc = int(np.argmin(v_chords))
    worst_ray = int(v_idx[worst_loc])
    thinnest = float(v_chords[worst_loc])
    p01 = _weighted_quantile_exact(v_chords, v_areas, 1.0)
    p05 = _weighted_quantile_exact(v_chords, v_areas, 5.0)
    med = _weighted_quantile_exact(v_chords, v_areas, 50.0)
    worst_a = (
        float(sample_pts[worst_ray, 0]),
        float(sample_pts[worst_ray, 1]),
        float(sample_pts[worst_ray, 2]),
    )
    worst_b = (
        float(exit_pts[worst_ray, 0]),
        float(exit_pts[worst_ray, 1]),
        float(exit_pts[worst_ray, 2]),
    )
    worst_origin_tri = int(sample_tri[worst_ray])
    worst_hit_tri = int(exit_tri[worst_ray])

    if min_wall_mm is not None:
        viol_eps = min(1.0e-7, 1.0e-5 * float(min_wall_mm))
        floor = min_wall_mm - viol_eps
        viol_mask = v_chords < floor
        n_viols = int(np.count_nonzero(viol_mask))
        viol_frac = float(v_areas[viol_mask].sum() / max(bvh_part.surface_area_mm2, 1.0e-12))
        passed = n_viols == 0
    else:
        n_viols = 0
        viol_frac = 0.0
        passed = None

    max_extent = float(np.max(bvh_part.aabb_max_mm - bvh_part.aabb_min_mm))
    slenderness = (max_extent / thinnest) if thinnest > 1.0e-9 else None

    return WallThicknessResult(
        passed=passed,
        thinnest_measured_mm=thinnest,
        p01_mm=p01,
        p05_mm=p05,
        median_mm=med,
        worst_point_a=worst_a,
        worst_point_b=worst_b,
        n_rays=n_rays,
        n_valid_hits=n_valid_hits,
        n_violations=n_viols,
        violation_area_frac=viol_frac,
        slenderness_ratio=slenderness,
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
        min_wall_mm=min_wall_mm,
        max_opening_deg=max_opening_deg,
        device=active_dev,
        sample_points_mm=sample_pts_out,
        sample_chords_mm=chords.copy() if return_samples else None,
        sample_valid=valid.copy() if return_samples else None,
        sample_origin_tri=sample_origin_tri_out,
        sample_hit_tri=sample_hit_tri_out,
        worst_origin_tri=worst_origin_tri,
        worst_hit_tri=worst_hit_tri,
    )


check_wall_thickness = check_wall_thickness_gpu
