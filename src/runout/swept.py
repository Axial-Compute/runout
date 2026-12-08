"""Continuous swept-prism disassembly and multi-step assembly sequence verification on GPU."""
from __future__ import annotations

import heapq
import math
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .cpu_bvh import _cpu_swept_interval_min_dist
from .distance import (
    _get_open_boundary_buckets_f32,
    _get_open_wn_grid_f32,
    _is_chord_tangent_exempt,
    _pair_distance_gpu_impl,
    _part_pen_mode,
    overlap_volume_mm3,
)
from .kernels import _get_warp_kernels
from .kernels_swept import _SweptGpuState, _get_swept_gpu_state, _get_swept_kernels
from .mesh_utils import _manifold3d_available, _orthonormal_basis_from_z, _unit_vec3
from .part import GpuBvhPart, _normalize_parts_map
from .runtime import _cpu_worker_count, _ensure_warp_module_loaded, _get_cpu_pool, resolve_device, warp_available
from .types import AssemblySequenceResult, OVERLAP_TOL_MM3, SequenceStepResult, SequenceStepSpec

_CPU_SWEPT_STATE_LOCAL = threading.local()


def _get_swept_state(dev: str) -> Any:
    """Return shared GPU state on CUDA or per-thread isolated state on Warp CPU."""
    if str(dev).startswith("cuda"):
        return _get_swept_gpu_state(dev)
    st = getattr(_CPU_SWEPT_STATE_LOCAL, "state", None)
    if st is None or st.device != dev:
        st = _SweptGpuState(dev)
        _CPU_SWEPT_STATE_LOCAL.state = st
    return st

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

# Weak caches keyed by GpuBvhPart -> {(geom_version, canonical_axis_key): ...}
# Avoids mutating GpuBvhPart while automatically invalidating on transform/geometry updates.
_PART_AXIS_CACHE_LOCK = threading.Lock()
_PART_AXIS_AABB_CACHE: weakref.WeakKeyDictionary[
    GpuBvhPart, dict[tuple[int, tuple[float, float, float]], tuple[float, float, float, float, float, float]]
] = weakref.WeakKeyDictionary()
_PART_AXIS_RADIAL_CACHE: weakref.WeakKeyDictionary[
    GpuBvhPart, dict[tuple[int, tuple[float, float, float]], tuple[float, float, float, float]]
] = weakref.WeakKeyDictionary()


def _names_tuple(val: Any) -> tuple[str, ...]:
    if isinstance(val, str):
        return (val,)
    return tuple(str(x) for x in val)


def _validate_welds(
    welds: Sequence[Sequence[str]] | None, parts: Mapping[str, GpuBvhPart]
) -> list[tuple[str, str]]:
    if welds is None:
        return []
    out: list[tuple[str, str]] = []
    for w in welds:
        if not isinstance(w, (list, tuple)) or len(w) != 2:
            raise ValueError("welds must be a sequence of (part_a, part_b) pairs")
        a, b = str(w[0]), str(w[1])
        if a == b or a not in parts or b not in parts:
            raise ValueError(f"Invalid weld pair ({a!r}, {b!r})")
        out.append((a, b))
    return out


def _split_weld(
    moving: tuple[str, ...], welds: list[tuple[str, str]]
) -> tuple[str, str] | None:
    mset = set(moving)
    for a, b in welds:
        if (a in mset) != (b in mset):
            return (a, b) if a in mset else (b, a)
    return None


def _swept_f32_margin(qa: GpuBvhPart, qb: GpuBvhPart, scene_scale: float) -> float:
    """Conservative FP32 screening margin consistent with exact distance kernels."""
    return max(1.0e-3, 2.0 * (qa.bvh_eps_mm + qb.bvh_eps_mm) + 5.0e-6 * scene_scale)


def _swept_pass_margin(thresh: float) -> float:
    """Exact inclusive clearance threshold (`min_gap_mm >= min_clearance_mm`)."""
    return float(thresh)


def _canonical_axis_basis(
    u: np.ndarray,
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Canonicalize undirected axis ±u so +u and -u share 2D transverse projections & radial bounds.

    Returns ``(canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh)`` where ``(e1_rh, e2_rh, u)``
    is a right-handed orthonormal basis and ``(e1_c, e2_c)`` is the canonical transverse plane.
    """
    sign = 1.0
    for c in (float(u[0]), float(u[1]), float(u[2])):
        if abs(c) > 1.0e-12:
            sign = 1.0 if c > 0.0 else -1.0
            break
    u_canon = u if sign > 0.0 else -u
    canon_key = (
        round(float(u_canon[0]), 12) + 0.0,
        round(float(u_canon[1]), 12) + 0.0,
        round(float(u_canon[2]), 12) + 0.0,
    )
    e1_c, e2_c, _ = _orthonormal_basis_from_z(u_canon)
    e1_rh = e1_c
    e2_rh = e2_c if sign > 0.0 else -e2_c
    return canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh


def _cardinal_axis_proj(axis: np.ndarray) -> tuple[int, float] | None:
    """If unit `axis` is cardinal (±X/±Y/±Z), return `(index, sign)`, else `None`."""
    ax0 = abs(float(axis[0]))
    ax1 = abs(float(axis[1]))
    ax2 = abs(float(axis[2]))
    if ax0 >= ax1 and ax0 >= ax2:
        idx, val, other_max = 0, float(axis[0]), max(ax1, ax2)
    elif ax1 >= ax2:
        idx, val, other_max = 1, float(axis[1]), max(ax0, ax2)
    else:
        idx, val, other_max = 2, float(axis[2]), max(ax0, ax1)
    if other_max <= 1.0e-14 and abs(abs(val) - 1.0) <= 1.0e-14:
        return idx, (1.0 if val > 0.0 else -1.0)
    return None


def _project_part_basis(
    part: GpuBvhPart, e1: np.ndarray, e2: np.ndarray, u: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Return `(x_min, x_max, y_min, y_max, s_min, s_max)` of `part.verts_mm` in `(e1, e2, u)`."""
    c1 = _cardinal_axis_proj(e1)
    c2 = _cardinal_axis_proj(e2)
    cu = _cardinal_axis_proj(u)
    if c1 is not None and c2 is not None and cu is not None:
        lo = part.aabb_min_mm
        hi = part.aabb_max_mm
        i1, s1 = c1
        i2, s2 = c2
        iu, su = cu
        x0, x1 = (float(lo[i1]), float(hi[i1])) if s1 > 0.0 else (float(-hi[i1]), float(-lo[i1]))
        y0, y1 = (float(lo[i2]), float(hi[i2])) if s2 > 0.0 else (float(-hi[i2]), float(-lo[i2]))
        u0, u1 = (float(lo[iu]), float(hi[iu])) if su > 0.0 else (float(-hi[iu]), float(-lo[iu]))
        return x0, x1, y0, y1, u0, u1
    v = part.verts_mm
    px = v @ e1
    py = v @ e2
    ps = v @ u
    return (
        float(px.min()),
        float(px.max()),
        float(py.min()),
        float(py.max()),
        float(ps.min()),
        float(ps.max()),
    )


def _get_parts_axis_aabb(
    parts_list: Sequence[GpuBvhPart],
    canon_key: tuple[float, float, float],
    e1_c: np.ndarray,
    e2_c: np.ndarray,
    u_canon: np.ndarray,
) -> np.ndarray:
    """Return `(N, 6)` FP64 array `[x0, x1, y0, y1, s0_c, s1_c]` in canonical basis (cached)."""
    n_p = len(parts_list)
    out = np.empty((n_p, 6), dtype=np.float64)
    c1 = _cardinal_axis_proj(e1_c)
    c2 = _cardinal_axis_proj(e2_c)
    cu = _cardinal_axis_proj(u_canon)
    if c1 is not None and c2 is not None and cu is not None:
        i1, s1 = c1
        i2, s2 = c2
        iu, su = cu
        if n_p == 0:
            return out
        lo_all = np.array([p.aabb_min_mm for p in parts_list], dtype=np.float64)
        hi_all = np.array([p.aabb_max_mm for p in parts_list], dtype=np.float64)
        if s1 > 0.0:
            out[:, 0] = lo_all[:, i1]
            out[:, 1] = hi_all[:, i1]
        else:
            out[:, 0] = -hi_all[:, i1]
            out[:, 1] = -lo_all[:, i1]
        if s2 > 0.0:
            out[:, 2] = lo_all[:, i2]
            out[:, 3] = hi_all[:, i2]
        else:
            out[:, 2] = -hi_all[:, i2]
            out[:, 3] = -lo_all[:, i2]
        if su > 0.0:
            out[:, 4] = lo_all[:, iu]
            out[:, 5] = hi_all[:, iu]
        else:
            out[:, 4] = -hi_all[:, iu]
            out[:, 5] = -lo_all[:, iu]
        return out

    for idx, p in enumerate(parts_list):
        ckey = (p._geom_version, canon_key)
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_AABB_CACHE.get(p)
            val = None if pmap is None else pmap.get(ckey)
        if val is None:
            val = _project_part_basis(p, e1_c, e2_c, u_canon)
            with _PART_AXIS_CACHE_LOCK:
                pmap = _PART_AXIS_AABB_CACHE.get(p)
                if pmap is None:
                    pmap = {}
                    _PART_AXIS_AABB_CACHE[p] = pmap
                pmap[ckey] = val
        out[idx, :] = val
    return out


def _min_r_tris_2d_cpu(pts2: np.ndarray, tris: np.ndarray, cx: float, cy: float) -> float:
    """Exact FP64 minimum 2D distance from `(cx, cy)` to any triangle in `(pts2, tris)`."""
    ctr = np.array([cx, cy], dtype=np.float64)
    a = pts2[tris[:, 0]] - ctr
    b = pts2[tris[:, 1]] - ctr
    d = pts2[tris[:, 2]] - ctr
    area2 = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    c0 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c1 = b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0]
    c2 = d[:, 0] * a[:, 1] - d[:, 1] * a[:, 0]
    inside = (np.abs(area2) > 1.0e-18) & (
        ((c0 >= 0.0) & (c1 >= 0.0) & (c2 >= 0.0)) | ((c0 <= 0.0) & (c1 <= 0.0) & (c2 <= 0.0))
    )
    if np.any(inside):
        return 0.0

    def _seg_d2(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        e = p1 - p0
        ee = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
        t = np.where(
            ee > 1.0e-30,
            np.clip(-(p0[:, 0] * e[:, 0] + p0[:, 1] * e[:, 1]) / np.maximum(ee, 1.0e-30), 0.0, 1.0),
            0.0,
        )
        qx = p0[:, 0] + t * e[:, 0]
        qy = p0[:, 1] + t * e[:, 1]
        return qx * qx + qy * qy

    d2 = np.minimum(_seg_d2(a, b), np.minimum(_seg_d2(b, d), _seg_d2(d, a)))
    return max(0.0, math.sqrt(max(0.0, float(d2.min()))) - 1.0e-12)


def _ensure_parts_radial_bounds(
    parts_list: Sequence[GpuBvhPart],
    canon_key: tuple[float, float, float],
    e1_c: np.ndarray,
    e2_c: np.ndarray,
    u_canon: np.ndarray,
) -> dict[GpuBvhPart, tuple[float, float, float, float]]:
    """Compute/cache exact FP64 `(cx, cy, r_min, r_max)` around each part's projected center.

    100% mathematically sound: `r_max` is exact max distance from `(cx, cy)` to any vertex (+1e-12);
    `r_min` is exact min 2D distance from `(cx, cy)` to any triangle surface (-1e-12, clamped >= 0).
    """
    out: dict[GpuBvhPart, tuple[float, float, float, float]] = {}
    misses_gpu: dict[str, list[tuple[GpuBvhPart, float, float]]] = {}
    misses_cpu: list[tuple[GpuBvhPart, float, float]] = []
    wp_ready = (
        any(p.device != "numpy" for p in parts_list)
        and wp is not None
        and warp_available()
    )

    for p in parts_list:
        if p in out:
            continue
        ckey = (p._geom_version, canon_key)
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_RADIAL_CACHE.get(p)
            val = None if pmap is None else pmap.get(ckey)
        if val is not None:
            out[p] = val
            continue
        cx = float(p.origin_mm[0] * e1_c[0] + p.origin_mm[1] * e1_c[1] + p.origin_mm[2] * e1_c[2])
        cy = float(p.origin_mm[0] * e2_c[0] + p.origin_mm[1] * e2_c[1] + p.origin_mm[2] * e2_c[2])
        if wp_ready and p.device != "numpy" and p._wp_orig_verts_f64 is not None and p._wp_orig_tris_i32 is not None:
            misses_gpu.setdefault(p.device, []).append((p, cx, cy))
        else:
            misses_cpu.append((p, cx, cy))

    if misses_gpu:
        ks = _get_swept_kernels()
        e1_d = wp.vec3d(float(e1_c[0]), float(e1_c[1]), float(e1_c[2]))
        e2_d = wp.vec3d(float(e2_c[0]), float(e2_c[1]), float(e2_c[2]))
        u_d = wp.vec3d(float(u_canon[0]), float(u_canon[1]), float(u_canon[2]))
        for dev, dev_misses in misses_gpu.items():
            n_m = len(dev_misses)
            _ensure_warp_module_loaded(ks["init_radial_f64"], dev)
            st = _get_swept_state(dev)
            with st.lock:
                st.ensure_radial(n_m)
                n_streams = st.ensure_streams(min(16, n_m))
                use_ms = n_streams > 1
                main_stream = wp.get_stream(dev) if use_ms else None
                wp.launch(
                    ks["init_radial_f64"],
                    dim=n_m,
                    inputs=[st.batch_radial_f64],
                    device=dev,
                    stream=main_stream,
                )
                if use_ms:
                    main_stream.record_event(st.init_event)
                    for s in range(n_streams):
                        st.streams[s].wait_event(st.init_event)
                for idx, (p, cx, cy) in enumerate(dev_misses):
                    cur_stream = st.streams[idx % n_streams] if use_ms else None
                    wp.launch(
                        ks["part_radial_bounds_f64"],
                        dim=int(p.tris.shape[0]),
                        inputs=[
                            p._wp_orig_verts_f64,
                            p._wp_orig_tris_i32,
                            e1_d,
                            e2_d,
                            u_d,
                            wp.float64(cx),
                            wp.float64(cy),
                            wp.int32(0),
                            st.batch_radial_f64,
                            wp.int32(idx * 8),
                        ],
                        device=dev,
                        stream=cur_stream,
                    )
                if use_ms:
                    for s in range(n_streams):
                        st.streams[s].record_event(st.done_events[s])
                        main_stream.wait_event(st.done_events[s])
                raw = np.array(st.batch_radial_f64.numpy()[: n_m * 8], dtype=np.float64, copy=True).reshape(n_m, 8)
            for idx, (p, cx, cy) in enumerate(dev_misses):
                rmax = math.sqrt(max(0.0, float(raw[idx, 6]))) + 1.0e-12
                rmin = max(0.0, math.sqrt(max(0.0, float(raw[idx, 7]))) - 1.0e-12)
                rec = (cx, cy, rmin, rmax)
                out[p] = rec
                with _PART_AXIS_CACHE_LOCK:
                    pmap = _PART_AXIS_RADIAL_CACHE.get(p)
                    if pmap is None:
                        pmap = {}
                        _PART_AXIS_RADIAL_CACHE[p] = pmap
                    pmap[(p._geom_version, canon_key)] = rec

    for p, cx, cy in misses_cpu:
        v = p.verts_mm
        px = v @ e1_c
        py = v @ e2_c
        rmax = float(np.hypot(px - cx, py - cy).max()) + 1.0e-12
        pts2 = np.column_stack([px, py])
        rmin = _min_r_tris_2d_cpu(pts2, p.tris, cx, cy)
        rec = (cx, cy, rmin, rmax)
        out[p] = rec
        with _PART_AXIS_CACHE_LOCK:
            pmap = _PART_AXIS_RADIAL_CACHE.get(p)
            if pmap is None:
                pmap = {}
                _PART_AXIS_RADIAL_CACHE[p] = pmap
            pmap[(p._geom_version, canon_key)] = rec

    return out


def _batched_positions_min_dist_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_vals: np.ndarray,
    cull_rad_mm: float,
) -> np.ndarray:
    """Evaluate exact FP64 min distance (capped at `cull_rad_mm`) for `K` poses (CPU fallback)."""
    n_k = int(t_vals.shape[0])
    out = np.full(n_k, cull_rad_mm, dtype=np.float64)
    for i in range(n_k):
        off = outward * float(t_vals[i])
        d_best = cull_rad_mm
        for m in moving_parts:
            res = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off,
                check_penetration=False,
                max_dist_mm=d_best,
                exact=True,
            )
            if res.min_distance_mm < d_best:
                d_best = res.min_distance_mm
        out[i] = d_best
    return out


_SLIDING_OPEN_WN_GRID_MIN_PT_POSES_CUDA: int = 32_768
_SLIDING_OPEN_WN_GRID_MIN_PT_POSES_CPU: int = 1_000_000
_SLIDING_MAX_LAUNCH_THREADS: int = 1 << 30


def _batched_sliding_screen(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    outward: np.ndarray,
    t_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Screen all `K` sliding positions in ONE GPU launch.

    Returns `(max_pen_mm [K], has_tri_crossing [K] bool)`.
    """
    n_k = int(t_vals.shape[0])
    max_pen = np.zeros(n_k, dtype=np.float64)
    has_cross = np.zeros(n_k, dtype=bool)
    if n_k == 0:
        return max_pen, has_cross

    use_gpu = (
        guide_part.device != "numpy"
        and all(m.device == guide_part.device for m in moving_parts)
        and warp_available()
        and wp is not None
    )
    if not use_gpu:
        for m in moving_parts:
            _, bm = m._get_cpu_bvh()
            bm.get_kdtree()
            _ = m.watertight
            _ = m._rep_verts_mm
            _ = m._pen_pts_mm
        _, bg = guide_part._get_cpu_bvh()
        bg.get_kdtree()
        _ = guide_part.watertight
        _ = guide_part._rep_verts_mm
        _ = guide_part._pen_pts_mm

        def _eval_slide_i(i: int) -> tuple[int, float, bool]:
            off = outward * float(t_vals[i])
            mp_i = 0.0
            hc_i = False
            for m in moving_parts:
                res = _pair_distance_gpu_impl(
                    m,
                    guide_part,
                    offset_a=off,
                    check_penetration=True,
                    max_dist_mm=1.0e-3,
                    exact=True,
                )
                if res.max_penetration_mm > mp_i:
                    mp_i = res.max_penetration_mm
                if res.has_strict_crossing:
                    hc_i = True
            return i, mp_i, hc_i

        n_w_sl = min(_cpu_worker_count(max_workers=2), n_k // 4) if n_k >= 8 else 1
        slide_pool = _get_cpu_pool(n_w_sl, max_workers=2) if n_w_sl > 1 else None
        if slide_pool is not None:
            sl_buckets: list[list[int]] = [[] for _ in range(n_w_sl)]
            for idx_s in range(n_k):
                sl_buckets[idx_s % n_w_sl].append(idx_s)

            def _eval_slide_bucket(idxs: list[int]) -> list[tuple[int, float, bool]]:
                return [_eval_slide_i(i) for i in idxs]

            for ch in slide_pool.map(_eval_slide_bucket, [b for b in sl_buckets if b]):
                for i, mp_i, hc_i in ch:
                    max_pen[i] = mp_i
                    has_cross[i] = hc_i
        else:
            for i in range(n_k):
                _, mp_i, hc_i = _eval_slide_i(i)
                max_pen[i] = mp_i
                has_cross[i] = hc_i
        return max_pen, has_cross

    dev = guide_part.device
    wt_g = bool(guide_part.watertight)
    pm_g = _part_pen_mode(guide_part, wt_g)
    if pm_g == 3 and not bool(getattr(guide_part._wp_mesh, "support_winding_number", False)):
        guide_part._upgrade_bvh_winding_number()
    wt_m_list = [bool(m.watertight) for m in moving_parts]
    k = _get_warp_kernels()
    _ensure_warp_module_loaded(k["batched_sliding_pen_pts"], dev)
    t_wp = wp.array(np.ascontiguousarray(t_vals, dtype=np.float64), dtype=wp.float64, device=dev)
    pen_wp = wp.zeros(n_k, dtype=wp.float64, device=dev)
    cross_wp = wp.zeros(n_k, dtype=wp.int32, device=dev)
    out_vec = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    orig_g = wp.vec3d(float(guide_part.origin_mm[0]), float(guide_part.origin_mm[1]), float(guide_part.origin_mm[2]))
    g_lo = wp.vec3d(float(guide_part.aabb_min_mm[0]), float(guide_part.aabb_min_mm[1]), float(guide_part.aabb_min_mm[2]))
    g_hi = wp.vec3d(float(guide_part.aabb_max_mm[0]), float(guide_part.aabb_max_mm[1]), float(guide_part.aabb_max_mm[2]))
    g_lo_rel = guide_part.aabb_min_mm - guide_part.origin_mm
    g_hi_rel = guide_part.aabb_max_mm - guide_part.origin_mm
    g_lof = wp.vec3f(float(g_lo_rel[0]), float(g_lo_rel[1]), float(g_lo_rel[2]))
    g_hif = wp.vec3f(float(g_hi_rel[0]), float(g_hi_rel[1]), float(g_hi_rel[2]))
    safe_g = 4.0 * guide_part.bvh_eps_mm + 1.0e-4
    mesh_g_wn = guide_part._wp_mesh
    mesh_g_cubql = (guide_part._ensure_bvh_cubql_mesh() if pm_g == 3 else guide_part._wp_mesh_cubql) or mesh_g_wn
    pts_g_wp: Any = None
    dummy_wn_grid: Any = None

    def _get_dummy_wn_grid() -> Any:
        nonlocal dummy_wn_grid
        if dummy_wn_grid is None:
            dummy_wn_grid = wp.zeros(1, dtype=wp.float32, device=dev)
        return dummy_wn_grid

    def _resolve_open_wn_oracle(
        dst_part: GpuBvhPart,
        mesh_cubql: Any,
        mesh_wn: Any,
        dst_lof: Any,
        max_r: float,
        n_pt_poses: int,
    ) -> tuple[Any, int, Any, float]:
        cached = getattr(dst_part, "_open_wn_grid_cache", None)
        expected_key = (int(getattr(dst_part, "_geom_version", 0)), str(dst_part.device), int(dst_part.n_tris), 48)
        has_valid_cached = cached is not None and cached.get("key") == expected_key
        min_pt_poses = (
            _SLIDING_OPEN_WN_GRID_MIN_PT_POSES_CUDA
            if str(dev).startswith("cuda")
            else _SLIDING_OPEN_WN_GRID_MIN_PT_POSES_CPU
        )
        if not has_valid_cached and n_pt_poses < min_pt_poses:
            return _get_dummy_wn_grid(), 0, wp.vec3f(1.0, 1.0, 1.0), 0.0
        bdry_lo, bdry_hi, bdry_len, n_bdry = _get_open_boundary_buckets_f32(dst_part)
        max_r_grid = max(float(max_r), float(dst_part.diag_mm) + 1.0)
        return _get_open_wn_grid_f32(
            dst_part,
            mesh_cubql,
            mesh_wn,
            bdry_lo,
            bdry_hi,
            bdry_len,
            n_bdry,
            dst_lof,
            max_r_grid,
            k,
        )

    def _iter_pose_slices(n_per_pose: int) -> list[tuple[int, Any, Any, Any]]:
        if n_per_pose <= 0:
            return []
        max_thr = max(1, int(_SLIDING_MAX_LAUNCH_THREADS))
        if n_k * n_per_pose <= max_thr:
            return [(n_k, t_wp, pen_wp, cross_wp)]
        k_step = max(1, max_thr // n_per_pose)
        return [
            (
                min(n_k, k0 + k_step) - k0,
                t_wp[k0 : min(n_k, k0 + k_step)],
                pen_wp[k0 : min(n_k, k0 + k_step)],
                cross_wp[k0 : min(n_k, k0 + k_step)],
            )
            for k0 in range(0, n_k, k_step)
        ]

    for m, wt_m in zip(moving_parts, wt_m_list):
        pm_m = _part_pen_mode(m, wt_m)
        if pm_m == 3 and not bool(getattr(m._wp_mesh, "support_winding_number", False)):
            m._upgrade_bvh_winding_number()
        max_r = float(max(m.diag_mm, guide_part.diag_mm) + 1.0)
        safe_m = 4.0 * m.bvh_eps_mm + 1.0e-4
        orig_m = wp.vec3d(float(m.origin_mm[0]), float(m.origin_mm[1]), float(m.origin_mm[2]))
        m_lo = wp.vec3d(float(m.aabb_min_mm[0]), float(m.aabb_min_mm[1]), float(m.aabb_min_mm[2]))
        m_hi = wp.vec3d(float(m.aabb_max_mm[0]), float(m.aabb_max_mm[1]), float(m.aabb_max_mm[2]))
        m_lo_rel = m.aabb_min_mm - m.origin_mm
        m_hi_rel = m.aabb_max_mm - m.origin_mm
        m_lof = wp.vec3f(float(m_lo_rel[0]), float(m_lo_rel[1]), float(m_lo_rel[2]))
        m_hif = wp.vec3f(float(m_hi_rel[0]), float(m_hi_rel[1]), float(m_hi_rel[2]))
        mesh_m_wn = m._wp_mesh
        mesh_m_cubql = (m._ensure_bvh_cubql_mesh() if pm_m == 3 else m._wp_mesh_cubql) or mesh_m_wn

        # 1. Penetration depth: moving -> guide (F3 BVH vertices + centroids, F4 + F2)
        if pm_g != 0:
            pts_m_wp = m._get_bvh_pen_pts_f64()
            n_pts_m = int(pts_m_wp.shape[0]) if pts_m_wp is not None else 0
            if n_pts_m > 0:
                if pm_g == 3:
                    g_wn_grid, g_wn_res, g_wn_inv_dx, g_wn_pad_s = _resolve_open_wn_oracle(
                        guide_part, mesh_g_cubql, mesh_g_wn, g_lof, max_r, n_k * n_pts_m
                    )
                else:
                    g_wn_grid, g_wn_res, g_wn_inv_dx, g_wn_pad_s = (
                        _get_dummy_wn_grid(),
                        0,
                        wp.vec3f(1.0, 1.0, 1.0),
                        0.0,
                    )
                for n_kc, t_c, pen_c, _ in _iter_pose_slices(n_pts_m):
                    wp.launch(
                        k["batched_sliding_pen_pts"],
                        dim=n_kc * n_pts_m,
                        inputs=[
                            pts_m_wp,
                            wp.int32(n_pts_m),
                            out_vec,
                            t_c,
                            wp.float64(1.0),
                            mesh_g_cubql.id,
                            mesh_g_wn.id,
                            guide_part._wp_verts_f64,
                            guide_part._wp_tris_i32,
                            orig_g,
                            g_lo,
                            g_hi,
                            g_lof,
                            g_hif,
                            wp.float64(safe_g),
                            wp.float32(max_r),
                            wp.int32(pm_g),
                            g_wn_grid,
                            wp.int32(g_wn_res),
                            g_wn_inv_dx,
                            wp.float32(g_wn_pad_s),
                            pen_c,
                        ],
                        device=dev,
                    )

        # 2. Strict triangle crossings: moving -> guide ONLY (skipped in guide -> moving)
        if m.n_bvh_tris > 0:
            for n_kc, t_c, _, cross_c in _iter_pose_slices(int(m.n_bvh_tris)):
                wp.launch(
                    k["batched_sliding_cross_tris"],
                    dim=n_kc * int(m.n_bvh_tris),
                    inputs=[
                        m._wp_verts_f64,
                        m._wp_tris_i32,
                        wp.int32(m.n_bvh_tris),
                        out_vec,
                        t_c,
                        wp.float64(1.0),
                        mesh_g_cubql.id,
                        guide_part._wp_verts_f64,
                        guide_part._wp_tris_i32,
                        orig_g,
                        g_lo,
                        g_hi,
                        wp.float64(safe_g),
                        cross_c,
                    ],
                    device=dev,
                )

        # 3. Penetration depth: guide -> moving (F3 BVH vertices + centroids, F4 + F2)
        if pm_m != 0:
            if pts_g_wp is None:
                pts_g_wp = guide_part._get_bvh_pen_pts_f64()
            n_pts_g = int(pts_g_wp.shape[0]) if pts_g_wp is not None else 0
            if n_pts_g > 0:
                if pm_m == 3:
                    m_wn_grid, m_wn_res, m_wn_inv_dx, m_wn_pad_s = _resolve_open_wn_oracle(
                        m, mesh_m_cubql, mesh_m_wn, m_lof, max_r, n_k * n_pts_g
                    )
                else:
                    m_wn_grid, m_wn_res, m_wn_inv_dx, m_wn_pad_s = (
                        _get_dummy_wn_grid(),
                        0,
                        wp.vec3f(1.0, 1.0, 1.0),
                        0.0,
                    )
                for n_kc, t_c, pen_c, _ in _iter_pose_slices(n_pts_g):
                    wp.launch(
                        k["batched_sliding_pen_pts"],
                        dim=n_kc * n_pts_g,
                        inputs=[
                            pts_g_wp,
                            wp.int32(n_pts_g),
                            out_vec,
                            t_c,
                            wp.float64(-1.0),
                            mesh_m_cubql.id,
                            mesh_m_wn.id,
                            m._wp_verts_f64,
                            m._wp_tris_i32,
                            orig_m,
                            m_lo,
                            m_hi,
                            m_lof,
                            m_hif,
                            wp.float64(safe_m),
                            wp.float32(max_r),
                            wp.int32(pm_m),
                            m_wn_grid,
                            wp.int32(m_wn_res),
                            m_wn_inv_dx,
                            wp.float32(m_wn_pad_s),
                            pen_c,
                        ],
                        device=dev,
                    )

    return np.asarray(pen_wp.numpy(), dtype=np.float64), (np.asarray(cross_wp.numpy()) > 0)


def _aabb_proj_bounds_centered(
    part: GpuBvhPart, axis: np.ndarray
) -> tuple[float, float]:
    """Conservative O(1) projection bounds of `part` AABB in `part.origin_mm`-centered frame."""
    lo = part.aabb_min_mm - part.origin_mm
    hi = part.aabb_max_mm - part.origin_mm
    c = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    center_p = float(c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2])
    half_p = float(abs(axis[0]) * h[0] + abs(axis[1]) * h[1] + abs(axis[2]) * h[2])
    return center_p - half_p, center_p + half_p


def _swept_interval_min_dist_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_lo: float,
    t_hi: float,
    cull_rad_mm: float,
    early_stop_d_mm: float = 0.0,
    require_exact_gap: bool = False,
) -> float:
    """Exact FP64 continuous minimum distance `min_{t in [t_lo, t_hi]} dist(M + t*u, placed)`.

    Uses coplanar-safe 6-plane-SAT pure-FP32 broad-screen + compact flat FP64 pair-refine.
    """
    dev = placed_part.device
    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_buffers"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _swept_interval_min_dist_gpu_locked(
            moving_parts,
            placed_part,
            outward,
            e1,
            e2,
            t_lo,
            t_hi,
            cull_rad_mm,
            st=st,
            ks=ks,
            early_stop_d_mm=early_stop_d_mm,
            require_exact_gap=require_exact_gap,
        )


def _swept_interval_min_dist_gpu_locked(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_lo: float,
    t_hi: float,
    cull_rad_mm: float,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    early_stop_d_mm: float = 0.0,
    require_exact_gap: bool = False,
) -> float:
    dev = placed_part.device

    span = max(0.0, float(t_hi) - float(t_lo))
    axis_align = float(np.max(np.abs(outward)))
    if span <= 6.0:
        n_chunks = 1
    elif axis_align >= 0.995:
        n_chunks = min(16, max(1, int(math.ceil(span / 8.0))))
    else:
        n_chunks = min(16, max(1, int(math.ceil(span / 15.0))))
    t_step = span / float(n_chunks)

    st.ensure_slots(n_chunks)
    st.ensure_pairs(262_144)

    u_pos = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg = wp.vec3d(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_wp = wp.vec3d(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_wp = wp.vec3d(float(e2[0]), float(e2[1]), float(e2[2]))
    u_pos_f = wp.vec3f(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg_f = wp.vec3f(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_f = wp.vec3f(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_f = wp.vec3f(float(e2[0]), float(e2[1]), float(e2[2]))

    floor_rad = float(early_stop_d_mm) + 1.0e-4 if early_stop_d_mm > 0.0 else min(float(cull_rad_mm), 1.0e-3)
    mode = 0 if (not require_exact_gap and cull_rad_mm <= floor_rad + 2.0e-3) else 1

    wp.launch(
        ks["init_buffers"],
        dim=n_chunks,
        inputs=[
            st.slot_lb_f32,
            st.slot_d_f64,
            st.global_ub_f32,
            st.pair_cnt,
            st.cand_cnt,
            st.pair_best_k,
            wp.float32(cull_rad_mm),
            wp.float64(cull_rad_mm),
            wp.float32(cull_rad_mm),
            wp.int32(0),
        ],
        device=dev,
    )

    need_f64 = False
    skipped_min_lb = float("inf")
    for m_idx, m in enumerate(moving_parts):
        if m_idx > 0:
            wp.launch(
                ks["init_buffers"],
                dim=1,
                inputs=[
                    st.slot_lb_f32,
                    st.slot_d_f64,
                    st.global_ub_f32,
                    st.pair_cnt,
                    st.cand_cnt,
                    st.pair_best_k,
                    wp.float32(cull_rad_mm),
                    wp.float64(cull_rad_mm),
                    wp.float32(cull_rad_mm),
                    wp.int32(1),
                ],
                device=dev,
            )

        if m.n_bvh_tris <= placed_part.n_bvh_tris:
            qa, qb, u_wp, u_f, u_np = m, placed_part, u_pos, u_pos_f, outward
        else:
            qa, qb, u_wp, u_f, u_np = placed_part, m, u_neg, u_neg_f, -outward

        qb_mesh = qb._wp_mesh
        shift_ab = qa.origin_mm - qb.origin_mm
        shift_ab_f = wp.vec3f(float(shift_ab[0]), float(shift_ab[1]), float(shift_ab[2]))
        b_lof = qb.aabb_min_mm - qb.origin_mm
        b_hif = qb.aabb_max_mm - qb.origin_mm
        b_lof_wp = wp.vec3f(float(b_lof[0]), float(b_lof[1]), float(b_lof[2]))
        b_hif_wp = wp.vec3f(float(b_hif[0]), float(b_hif[1]), float(b_hif[2]))
        scene_scale = max(qa.diag_mm, qb.diag_mm, float(np.linalg.norm(shift_ab)) + abs(float(t_hi)))
        f32_margin = _swept_f32_margin(qa, qb, scene_scale)

        b1_lo, b1_hi = _aabb_proj_bounds_centered(qb, e1)
        b2_lo, b2_hi = _aabb_proj_bounds_centered(qb, e2)
        bu_lo, bu_hi = _aabb_proj_bounds_centered(qb, u_np)
        if qa.n_bvh_tris > 512:
            st.ensure_active(qa.n_bvh_tris)
            st.active_cnt.zero_()
            wp.launch(
                ks["filter_active_tris"],
                dim=qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    shift_ab_f,
                    u_f,
                    e1_f,
                    e2_f,
                    wp.float32(t_lo),
                    wp.float32(t_hi),
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(cull_rad_mm + f32_margin + 1.0e-3),
                    st.active_a,
                    st.active_cnt,
                ],
                device=dev,
            )
            n_active = int(st.active_cnt.numpy()[0])
            if n_active == 0:
                skipped_min_lb = min(skipped_min_lb, float(cull_rad_mm))
                continue
            use_active = 1
        else:
            st.ensure_active(1)
            n_active = qa.n_bvh_tris
            use_active = 0

        st.ensure_cands(n_chunks * n_active)
        emit_all_close = 1 if (require_exact_gap and qa.n_bvh_tris <= 256) else 0
        floor_use = float(cull_rad_mm) if mode == 0 else floor_rad

        wp.launch(
            ks["kary_f32_screen_batch"],
            dim=n_chunks * n_active,
            inputs=[
                qa._wp_points_f32,
                qa._wp_tris_i32,
                st.active_a,
                wp.int32(n_active if use_active else 0),
                wp.int32(n_chunks),
                shift_ab_f,
                u_f,
                e1_f,
                e2_f,
                wp.float32(t_lo),
                wp.float32(t_step),
                wp.float32(t_hi),
                qb_mesh.id,
                qb._wp_points_f32,
                qb._wp_tris_i32,
                b_lof_wp,
                b_hif_wp,
                wp.float32(b1_lo),
                wp.float32(b1_hi),
                wp.float32(b2_lo),
                wp.float32(b2_hi),
                wp.float32(bu_lo),
                wp.float32(bu_hi),
                wp.float32(f32_margin),
                wp.float32(floor_use),
                wp.int32(mode),
                wp.int32(emit_all_close),
                wp.int32(0),
                wp.int32(0),
                wp.int32(0),
                wp.int32(st.pair_cap),
                wp.int32(0),
                wp.int32(st.cand_cap),
                st.slot_lb_f32,
                st.global_ub_f32,
                st.pair_cnt,
                st.pair_queue,
                st.cand_cnt,
                st.cand_out,
            ],
            device=dev,
        )

        n_pairs = int(st.pair_cnt.numpy()[0])
        lb_f32_min = float(np.min(st.slot_lb_f32.numpy()[:n_chunks]))

        if n_pairs == 0:
            skipped_min_lb = min(skipped_min_lb, lb_f32_min)
            continue

        need_f64 = True
        if n_pairs > st.pair_cap:
            if n_pairs <= 4_000_000:
                st.ensure_pairs(n_pairs)
                st.pair_cnt.zero_()
                st.cand_cnt.zero_()
                wp.launch(
                    ks["kary_f32_screen_batch"],
                    dim=n_chunks * n_active,
                    inputs=[
                        qa._wp_points_f32,
                        qa._wp_tris_i32,
                        st.active_a,
                        wp.int32(n_active if use_active else 0),
                        wp.int32(n_chunks),
                        shift_ab_f,
                        u_f,
                        e1_f,
                        e2_f,
                        wp.float32(t_lo),
                        wp.float32(t_step),
                        wp.float32(t_hi),
                        qb_mesh.id,
                        qb._wp_points_f32,
                        qb._wp_tris_i32,
                        b_lof_wp,
                        b_hif_wp,
                        wp.float32(b1_lo),
                        wp.float32(b1_hi),
                        wp.float32(b2_lo),
                        wp.float32(b2_hi),
                        wp.float32(bu_lo),
                        wp.float32(bu_hi),
                        wp.float32(f32_margin),
                        wp.float32(floor_use),
                        wp.int32(mode),
                        wp.int32(emit_all_close),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(st.pair_cap),
                        wp.int32(0),
                        wp.int32(st.cand_cap),
                        st.slot_lb_f32,
                        st.global_ub_f32,
                        st.pair_cnt,
                        st.pair_queue,
                        st.cand_cnt,
                        st.cand_out,
                    ],
                    device=dev,
                )
                n_pairs = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
            else:
                if span > 1.0e-6:
                    mid_t = 0.5 * (float(t_lo) + float(t_hi))
                    d_hi_sub = _swept_interval_min_dist_gpu(
                        [m], placed_part, outward, e1, e2, mid_t, t_hi, cull_rad_mm,
                        early_stop_d_mm=early_stop_d_mm, require_exact_gap=require_exact_gap,
                    )
                    if d_hi_sub <= early_stop_d_mm:
                        return d_hi_sub
                    d_lo_sub = _swept_interval_min_dist_gpu(
                        [m], placed_part, outward, e1, e2, t_lo, mid_t, min(cull_rad_mm, d_hi_sub),
                        early_stop_d_mm=early_stop_d_mm, require_exact_gap=require_exact_gap,
                    )
                    skipped_min_lb = min(skipped_min_lb, d_hi_sub, d_lo_sub)
                    n_pairs = 0
                else:
                    n_pairs = st.pair_cap

        if n_pairs > 0:
            wp.launch(
                ks["kary_f64_pair_refine_batch"],
                dim=n_pairs,
                inputs=[
                    qa._wp_verts_f64,
                    qa._wp_tris_i32,
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    wp.int32(n_chunks),
                    u_wp,
                    e1_wp,
                    e2_wp,
                    wp.float64(t_lo),
                    wp.float64(t_step),
                    wp.float64(t_hi),
                    wp.float64(early_stop_d_mm),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    st.pair_queue,
                    st.slot_d_f64,
                    st.pair_best_k,
                ],
                device=dev,
            )
            skipped_min_lb = min(skipped_min_lb, lb_f32_min)

    if not need_f64:
        return float(skipped_min_lb)
    return min(float(np.min(st.slot_d_f64.numpy()[:n_chunks])), float(skipped_min_lb))


def _swept_kary_search_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    step_ub_cap_mm: float | None = None,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    """Direct K-ary continuous GPU swept solver with UB seeding & active-triangle compaction."""
    dev = placed_part.device
    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_buffers"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _swept_kary_search_gpu_locked(
            moving_parts,
            placed_part,
            outward,
            t_enter_mm,
            stop_mm,
            resolution_mm,
            max_evaluations,
            st=st,
            ks=ks,
            step_ub_cap_mm=step_ub_cap_mm,
            seating_window_mm=seating_window_mm,
        )


def _swept_kary_search_gpu_locked(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    step_ub_cap_mm: float | None = None,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    dev = placed_part.device

    thresh = resolution_mm / 0.9
    pass_margin = _swept_pass_margin(thresh)
    seat_win = float(resolution_mm) if seating_window_mm is None else float(seating_window_mm)
    e1, e2, _ = _orthonormal_basis_from_z(outward)

    u_pos = wp.vec3d(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg = wp.vec3d(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_wp = wp.vec3d(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_wp = wp.vec3d(float(e2[0]), float(e2[1]), float(e2[2]))
    u_pos_f = wp.vec3f(float(outward[0]), float(outward[1]), float(outward[2]))
    u_neg_f = wp.vec3f(float(-outward[0]), float(-outward[1]), float(-outward[2]))
    e1_f = wp.vec3f(float(e1[0]), float(e1[1]), float(e1[2]))
    e2_f = wp.vec3f(float(e2[0]), float(e2[1]), float(e2[2]))

    span_total = max(0.0, float(t_enter_mm) - float(stop_mm))
    evals = 0

    part_meta: list[dict[str, Any]] = []
    max_qa_tris = 0
    max_f32_margin = 0.0
    for m in moving_parts:
        if m.n_bvh_tris <= placed_part.n_bvh_tris:
            qa, qb, u_wp, u_f, u_np = m, placed_part, u_pos, u_pos_f, outward
            u_rev_wp = u_neg
        else:
            qa, qb, u_wp, u_f, u_np = placed_part, m, u_neg, u_neg_f, -outward
            u_rev_wp = u_pos
        shift_ab = qa.origin_mm - qb.origin_mm
        b_lof = qb.aabb_min_mm - qb.origin_mm
        b_hif = qb.aabb_max_mm - qb.origin_mm
        scene_scale = max(qa.diag_mm, qb.diag_mm, float(np.linalg.norm(shift_ab)) + abs(float(t_enter_mm)))
        f32_margin = _swept_f32_margin(qa, qb, scene_scale)
        max_q = scene_scale + 2.0
        max_qa_tris = max(max_qa_tris, qa.n_bvh_tris)
        max_f32_margin = max(max_f32_margin, f32_margin)
        part_meta.append({
            "m": m,
            "qa": qa,
            "qb": qb,
            "u_wp": u_wp,
            "u_rev_wp": u_rev_wp,
            "u_f": u_f,
            "u_np": u_np,
            "shift_ab_f": wp.vec3f(float(shift_ab[0]), float(shift_ab[1]), float(shift_ab[2])),
            "b_lof_wp": wp.vec3f(float(b_lof[0]), float(b_lof[1]), float(b_lof[2])),
            "b_hif_wp": wp.vec3f(float(b_hif[0]), float(b_hif[1]), float(b_hif[2])),
            "b_lo_d": wp.vec3d(float(qb.aabb_min_mm[0]), float(qb.aabb_min_mm[1]), float(qb.aabb_min_mm[2])),
            "b_hi_d": wp.vec3d(float(qb.aabb_max_mm[0]), float(qb.aabb_max_mm[1]), float(qb.aabb_max_mm[2])),
            "a_lo_d": wp.vec3d(float(qa.aabb_min_mm[0]), float(qa.aabb_min_mm[1]), float(qa.aabb_min_mm[2])),
            "a_hi_d": wp.vec3d(float(qa.aabb_max_mm[0]), float(qa.aabb_max_mm[1]), float(qa.aabb_max_mm[2])),
            "orig_b_d": wp.vec3d(float(qb.origin_mm[0]), float(qb.origin_mm[1]), float(qb.origin_mm[2])),
            "orig_a_d": wp.vec3d(float(qa.origin_mm[0]), float(qa.origin_mm[1]), float(qa.origin_mm[2])),
            "f32_margin": f32_margin,
            "max_q": max_q,
            "b1_bounds": _aabb_proj_bounds_centered(qb, e1),
            "b2_bounds": _aabb_proj_bounds_centered(qb, e2),
            "bu_bounds": _aabb_proj_bounds_centered(qb, u_np),
        })

    # Exact axial-overlap lower bound t_start: for t <= qb_u_lo - qa_u_hi, d(t) is strictly
    # non-increasing toward t_start (perpendicular distance is invariant while axial gap shrinks),
    # so both min_t d(t) and max{t : d(t) < pass_margin} lie strictly inside [t_start, t_enter_mm].
    t_ax_lo_min = float("inf")
    for pm in part_meta:
        qa_p = pm["qa"]
        qb_p = pm["qb"]
        u_v = pm["u_np"]
        qa_u_hi = float(np.dot(u_v, np.where(u_v >= 0.0, qa_p.aabb_max_mm, qa_p.aabb_min_mm)))
        qb_u_lo = float(np.dot(u_v, np.where(u_v >= 0.0, qb_p.aabb_min_mm, qb_p.aabb_max_mm)))
        t_ax_lo_min = min(t_ax_lo_min, qb_u_lo - qa_u_hi)
    t_start = min(float(t_enter_mm), max(float(stop_mm), t_ax_lo_min - max(1.0e-6, pass_margin)))
    span_total = max(0.0, float(t_enter_mm) - t_start)

    # Stage 0: Fused dual-direction + dense t=t_start FP64 upper-bound seed
    n_seed = 16 if span_total > 2.0 else (4 if span_total > 0.1 else 2)
    seed_dt = span_total / float(max(1, n_seed - 1))
    st.ensure_seed(n_seed)
    seed_init_cap = max(2.5, thresh + 1.0) if max_qa_tris > 256 else 1.0e30
    st.seed_ub_f64[:n_seed].fill_(seed_init_cap)
    for pm in part_meta:
        qa = pm["qa"]
        qb = pm["qb"]
        n_va = int(qa._bvh_verts_mm.shape[0])
        n_vb = int(qb._bvh_verts_mm.shape[0])
        n_da = min(n_va, 384)
        n_db = min(n_vb, 128)
        n_sa = min(n_va, 128)
        n_sb = min(n_vb, 64)
        dim_s = n_da + n_db + max(0, n_seed - 1) * (n_sa + n_sb)
        if dim_s > 0:
            wp.launch(
                ks["ub_seed_dual_batch"],
                dim=dim_s,
                inputs=[
                    qa._wp_verts_f64,
                    qa._wp_tris_i32,
                    qa._wp_mesh.id,
                    wp.int32(n_va),
                    pm["orig_a_d"],
                    pm["a_lo_d"],
                    pm["a_hi_d"],
                    qb._wp_verts_f64,
                    qb._wp_tris_i32,
                    qb._wp_mesh.id,
                    wp.int32(n_vb),
                    pm["orig_b_d"],
                    pm["b_lo_d"],
                    pm["b_hi_d"],
                    pm["u_wp"],
                    wp.float64(t_start),
                    wp.float64(seed_dt),
                    wp.float64(t_enter_mm),
                    wp.int32(n_seed),
                    wp.int32(n_da),
                    wp.int32(n_db),
                    wp.int32(n_sa),
                    wp.int32(n_sb),
                    wp.float32(pm["max_q"]),
                    wp.int32(0),
                    st.seed_ub_f64,
                ],
                device=dev,
            )

    seed_ub = st.seed_ub_f64.numpy()[:n_seed]
    ub_min = float(np.min(seed_ub))

    s_hit: int | None = None
    for s in range(n_seed - 1, -1, -1):
        t_s = t_enter_mm if (s + 1 >= n_seed) else (t_start + float(s) * seed_dt)
        if (seat_win <= 0.0 or t_s >= stop_mm + seat_win - 1.0e-12) and float(seed_ub[s]) < pass_margin:
            s_hit = s
            break

    floor_rad = max(1.0e-3, thresh + 1.0e-4) if thresh > 0.0 else 1.0e-3
    final_window = max(2.0e-6, min(1.0e-4, 0.05 * thresh)) if thresh > 1.0e-4 else 2.0e-6

    if s_hit is not None:
        t_hit = t_enter_mm if (s_hit + 1 >= n_seed) else (t_start + float(s_hit) * seed_dt)
        lo = min(t_enter_mm, t_hit)
        hi = float(t_enter_mm)
        known_blocked = True
        last_bad_d = float(seed_ub[s_hit])
    else:
        lo = float(t_start)
        hi = float(t_enter_mm)
        known_blocked = False
        last_bad_d = float("inf")

    single_part = len(part_meta) == 1
    st.ensure_pairs(262_144)

    cap_rad = max(2.0, thresh + 1.0)
    eff_ub = ub_min if step_ub_cap_mm is None else min(ub_min, float(step_ub_cap_mm))
    target_rad = min(eff_ub, cap_rad)
    rad_own = ub_min - max_f32_margin - 3.0e-4
    force_emit_all = False
    if known_blocked:
        init_rad = floor_rad
    elif max_qa_tris <= 256:
        init_rad = max(floor_rad, min(ub_min + 1.0e-3, 1.0e6))
        force_emit_all = True
    elif target_rad <= floor_rad:
        init_rad = floor_rad
    elif rad_own >= target_rad:
        init_rad = target_rad
    elif (
        (step_ub_cap_mm is not None and ub_min > float(step_ub_cap_mm) + 1.0e-9)
        or (rad_own < 0.5 * target_rad)
        or (max_f32_margin > 0.10 * target_rad and max_f32_margin > 5.0e-3)
    ):
        init_rad = max(floor_rad, min(eff_ub + 1.0e-3, cap_rad))
        force_emit_all = True
    else:
        # Sound tight screening cutoff: thresh_f = init_rad + f32_margin = ub_min - 0.3 um < ub_min,
        # rejecting uniform clearance walls at >= ub_min in SAT while preserving 100% soundness.
        init_rad = max(floor_rad, rad_own)

    active_bufs: list[Any] = []
    active_counts: list[int] = []
    use_active_flags: list[int] = []
    for pm in part_meta:
        qa = pm["qa"]
        if qa.n_bvh_tris > 512:
            if single_part:
                st.ensure_active(qa.n_bvh_tris)
                abuf = st.active_a
            else:
                abuf = wp.empty(qa.n_bvh_tris, dtype=wp.int32, device=dev)
            st.active_cnt.zero_()
            b1_lo, b1_hi = pm["b1_bounds"]
            b2_lo, b2_hi = pm["b2_bounds"]
            bu_lo, bu_hi = pm["bu_bounds"]
            wp.launch(
                ks["filter_active_tris"],
                dim=qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    pm["shift_ab_f"],
                    pm["u_f"],
                    e1_f,
                    e2_f,
                    wp.float32(lo),
                    wp.float32(hi),
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(init_rad + pm["f32_margin"] + 1.0e-3),
                    abuf,
                    st.active_cnt,
                ],
                device=dev,
            )
            n_act = int(st.active_cnt.numpy()[0])
            active_bufs.append(abuf)
            active_counts.append(n_act)
            use_active_flags.append(1)
        else:
            st.ensure_active(max(1, qa.n_bvh_tris))
            active_bufs.append(st.active_a)
            active_counts.append(qa.n_bvh_tris)
            use_active_flags.append(0)

    if sum(active_counts) == 0 and not known_blocked:
        return "clear", stop_mm, init_rad, max(1, evals)

    scratch_buf = st.active_b if single_part else None

    def _run_kary_level(
        lo_cur: float,
        hi_cur: float,
        n_slots: int,
        mode_cur: int,
        rad_cur: float,
        emit_all_cur: int,
        early_stop_cur: float,
    ) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
        st.ensure_slots(n_slots)
        span_cur = max(0.0, hi_cur - lo_cur)
        t_step_cur = span_cur / float(n_slots)

        wp.launch(
            ks["init_buffers"],
            dim=n_slots,
            inputs=[
                st.slot_lb_f32,
                st.slot_d_f64,
                st.global_ub_f32,
                st.pair_cnt,
                st.cand_cnt,
                st.pair_best_k,
                wp.float32(rad_cur),
                wp.float64(rad_cur),
                wp.float32(rad_cur),
                wp.int32(0),
            ],
            device=dev,
        )

        last_cands = 0
        last_pairs = 0
        floor_use = rad_cur if mode_cur == 0 else floor_rad
        for idx_pm, pm in enumerate(part_meta):
            n_act = active_counts[idx_pm]
            if n_act <= 0:
                continue
            if idx_pm > 0:
                wp.launch(
                    ks["init_buffers"],
                    dim=1,
                    inputs=[
                        st.slot_lb_f32,
                        st.slot_d_f64,
                        st.global_ub_f32,
                        st.pair_cnt,
                        st.cand_cnt,
                        st.pair_best_k,
                        wp.float32(rad_cur),
                        wp.float64(rad_cur),
                        wp.float32(rad_cur),
                        wp.int32(1),
                    ],
                    device=dev,
                )
            qa = pm["qa"]
            qb = pm["qb"]
            abuf = active_bufs[idx_pm]
            u_act = use_active_flags[idx_pm]
            b1_lo, b1_hi = pm["b1_bounds"]
            b2_lo, b2_hi = pm["b2_bounds"]
            bu_lo, bu_hi = pm["bu_bounds"]
            st.ensure_cands(n_slots * n_act)

            wp.launch(
                ks["kary_f32_screen_batch"],
                dim=n_slots * n_act,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    abuf,
                    wp.int32(n_act if u_act else 0),
                    wp.int32(n_slots),
                    pm["shift_ab_f"],
                    pm["u_f"],
                    e1_f,
                    e2_f,
                    wp.float32(lo_cur),
                    wp.float32(t_step_cur),
                    wp.float32(hi_cur),
                    qb._wp_mesh.id,
                    qb._wp_points_f32,
                    qb._wp_tris_i32,
                    pm["b_lof_wp"],
                    pm["b_hif_wp"],
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(pm["f32_margin"]),
                    wp.float32(floor_use),
                    wp.int32(mode_cur),
                    wp.int32(emit_all_cur),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(0),
                    wp.int32(st.pair_cap),
                    wp.int32(0),
                    wp.int32(st.cand_cap),
                    st.slot_lb_f32,
                    st.global_ub_f32,
                    st.pair_cnt,
                    st.pair_queue,
                    st.cand_cnt,
                    st.cand_out,
                ],
                device=dev,
            )

            n_pairs = int(st.pair_cnt.numpy()[0])
            if n_pairs > st.pair_cap:
                if n_pairs <= 4_000_000:
                    st.ensure_pairs(n_pairs)
                    st.pair_cnt.zero_()
                    st.cand_cnt.zero_()
                    wp.launch(
                        ks["kary_f32_screen_batch"],
                        dim=n_slots * n_act,
                        inputs=[
                            qa._wp_points_f32,
                            qa._wp_tris_i32,
                            abuf,
                            wp.int32(n_act if u_act else 0),
                            wp.int32(n_slots),
                            pm["shift_ab_f"],
                            pm["u_f"],
                            e1_f,
                            e2_f,
                            wp.float32(lo_cur),
                            wp.float32(t_step_cur),
                            wp.float32(hi_cur),
                            qb._wp_mesh.id,
                            qb._wp_points_f32,
                            qb._wp_tris_i32,
                            pm["b_lof_wp"],
                            pm["b_hif_wp"],
                            wp.float32(b1_lo),
                            wp.float32(b1_hi),
                            wp.float32(b2_lo),
                            wp.float32(b2_hi),
                            wp.float32(bu_lo),
                            wp.float32(bu_hi),
                            wp.float32(pm["f32_margin"]),
                            wp.float32(floor_use),
                            wp.int32(mode_cur),
                            wp.int32(emit_all_cur),
                            wp.int32(0),
                            wp.int32(0),
                            wp.int32(0),
                            wp.int32(st.pair_cap),
                            wp.int32(0),
                            wp.int32(st.cand_cap),
                            st.slot_lb_f32,
                            st.global_ub_f32,
                            st.pair_cnt,
                            st.pair_queue,
                            st.cand_cnt,
                            st.cand_out,
                        ],
                        device=dev,
                    )
                    n_pairs = min(int(st.pair_cnt.numpy()[0]), st.pair_cap)
                else:
                    return (
                        st.slot_lb_f32.numpy()[:n_slots],
                        st.slot_d_f64.numpy()[:n_slots],
                        0,
                        0,
                        True,
                    )

            if single_part:
                last_cands = int(st.cand_cnt.numpy()[0])
                last_pairs = n_pairs

            if n_pairs > 0:
                wp.launch(
                    ks["kary_f64_pair_refine_batch"],
                    dim=n_pairs,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        wp.int32(n_slots),
                        pm["u_wp"],
                        e1_wp,
                        e2_wp,
                        wp.float64(lo_cur),
                        wp.float64(t_step_cur),
                        wp.float64(hi_cur),
                        wp.float64(early_stop_cur),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(0),
                        wp.int32(1),
                        st.pair_queue,
                        st.slot_d_f64,
                        st.pair_best_k,
                    ],
                    device=dev,
                )

        return (
            st.slot_lb_f32.numpy()[:n_slots],
            st.slot_d_f64.numpy()[:n_slots],
            last_cands,
            last_pairs,
            False,
        )

    # Stage 1: Level 0
    span0 = max(0.0, hi - lo)
    if span0 <= final_window and known_blocked:
        pass
    else:
        if known_blocked:
            k0 = 16 if span0 > 0.5 else (8 if span0 > 0.02 else 4)
            mode0 = 0
            emit_all0 = 0
            early_stop0 = pass_margin
        else:
            k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
            mode0 = 1
            emit_all0 = 1 if force_emit_all else 0
            early_stop0 = 0.0 if emit_all0 else pass_margin

        lb0, d0, cands0, pairs0, ov0 = _run_kary_level(lo, hi, k0, mode0, init_rad, emit_all0, early_stop0)
        evals += 1
        if ov0:
            d_chk = _swept_interval_min_dist_gpu(
                moving_parts, placed_part, outward, e1, e2, lo, hi, init_rad,
                early_stop_d_mm=pass_margin, require_exact_gap=(not known_blocked),
            )
            if not known_blocked and d_chk >= pass_margin:
                return "clear", stop_mm, d_chk, evals
            known_blocked = True
            last_bad_d = d_chk
        else:
            bad0 = [k for k in range(k0) if float(d0[k]) < pass_margin]
            if not bad0:
                if not known_blocked:
                    d_clear = float(min(min(float(lb0[k]), float(d0[k])) for k in range(k0)))
                    return "clear", stop_mm, d_clear, evals
            else:
                k_star = bad0[-1]
                t_step0 = span0 / float(k0)
                new_lo = lo + float(k_star) * t_step0
                new_hi = hi if (k_star + 1 >= k0) else (new_lo + t_step0)
                last_bad_d = float(d0[k_star])
                known_blocked = True
                if single_part and pairs0 > 0 and (new_hi - new_lo) > final_window:
                    pm0 = part_meta[0]
                    qa0 = pm0["qa"]
                    qb0 = pm0["qb"]
                    wp.launch(
                        ks["init_max_t"],
                        dim=1,
                        inputs=[st.max_t_f64, wp.float64(new_lo), wp.float64(pass_margin)],
                        device=dev,
                    )
                    wp.launch(
                        ks["solve_pairs_max_t_batch"],
                        dim=pairs0,
                        inputs=[
                            qa0._wp_verts_f64,
                            qa0._wp_tris_i32,
                            qb0._wp_verts_f64,
                            qb0._wp_tris_i32,
                            pm0["u_wp"],
                            wp.int32(k_star),
                            wp.float64(new_lo),
                            wp.float64(new_hi),
                            wp.float64(pass_margin),
                            wp.float64(final_window),
                            wp.int32(0),
                            st.pair_queue,
                            st.max_t_f64,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        ks["eval_pairs_at_t_batch"],
                        dim=pairs0,
                        inputs=[
                            qa0._wp_verts_f64,
                            qa0._wp_tris_i32,
                            qb0._wp_verts_f64,
                            qb0._wp_tris_i32,
                            pm0["u_wp"],
                            wp.int32(k_star),
                            wp.int32(0),
                            st.pair_queue,
                            st.max_t_f64,
                        ],
                        device=dev,
                    )
                    evals += 1
                    mt = st.max_t_f64.numpy()
                    t_star = float(mt[0])
                    gap_star = float(mt[1])
                    lo = t_star
                    hi = min(new_hi, t_star + final_window)
                    if gap_star < pass_margin:
                        last_bad_d = gap_star
                else:
                    if single_part and cands0 > 0 and cands0 <= st.cand_cap and scratch_buf is not None:
                        st.ensure_active(max(active_counts[0], cands0))
                        scratch_buf = st.active_b if active_bufs[0] is st.active_a else st.active_a
                        st.active_cnt.zero_()
                        wp.launch(
                            ks["compact_slot_tris"],
                            dim=cands0,
                            inputs=[st.cand_out, wp.int32(k_star), scratch_buf, st.active_cnt],
                            device=dev,
                        )
                        n_next = int(st.active_cnt.numpy()[0])
                        if n_next > 0:
                            active_bufs[0] = scratch_buf
                            active_counts[0] = n_next
                            use_active_flags[0] = 1
                    lo, hi = new_lo, new_hi

    # Stage 2: Levels 1..N
    k_ref = 32
    while (hi - lo) > final_window and evals < max_evaluations:
        span_cur = hi - lo
        lb_r, d_r, cands_r, pairs_r, ov_r = _run_kary_level(
            lo, hi, k_ref, 0, floor_rad, 0, pass_margin
        )
        evals += 1
        if ov_r:
            mid = 0.5 * (lo + hi)
            d_hi_b = _swept_interval_min_dist_gpu(
                moving_parts, placed_part, outward, e1, e2, mid, hi, floor_rad,
                early_stop_d_mm=pass_margin,
            )
            if d_hi_b < pass_margin:
                lo = mid
                last_bad_d = d_hi_b
            else:
                hi = mid
            continue
        bad_r = [k for k in range(k_ref) if float(d_r[k]) < pass_margin]
        if not bad_r:
            break
        k_star = bad_r[-1]
        t_step_r = span_cur / float(k_ref)
        new_lo = lo + float(k_star) * t_step_r
        new_hi = hi if (k_star + 1 >= k_ref) else (new_lo + t_step_r)
        last_bad_d = float(d_r[k_star])
        if single_part and cands_r > 0 and cands_r <= st.cand_cap:
            next_buf = st.active_b if active_bufs[0] is st.active_a else st.active_a
            st.active_cnt.zero_()
            wp.launch(
                ks["compact_slot_tris"],
                dim=cands_r,
                inputs=[st.cand_out, wp.int32(k_star), next_buf, st.active_cnt],
                device=dev,
            )
            n_next = int(st.active_cnt.numpy()[0])
            if n_next > 0:
                active_bufs[0] = next_buf
                active_counts[0] = n_next
                use_active_flags[0] = 1
        lo, hi = new_lo, new_hi

    if (hi - lo) > final_window and evals >= max_evaluations:
        return "unresolved", hi, last_bad_d, evals

    # Stage 3: Seating-approach rule (disabled when min_clearance_mm > 0, i.e., seat_win == 0)
    if seat_win > 0.0 and hi <= stop_mm + seat_win + 1.0e-9:
        off_hi = outward * hi
        d_hi_exact = float("inf")
        for m in moving_parts:
            r_ex = _pair_distance_gpu_impl(
                m, placed_part, offset_a=off_hi, check_penetration=False,
                max_dist_mm=d_hi_exact if math.isfinite(d_hi_exact) else None, exact=True,
            )
            if r_ex.min_distance_mm < d_hi_exact:
                d_hi_exact = r_ex.min_distance_mm
        evals += 1
        if 0.9 * d_hi_exact >= (hi - stop_mm) - 1.0e-12:
            return "clear", stop_mm, min(d_hi_exact, ub_min), evals

    return "stopped", lo, last_bad_d, evals


@dataclass
class _SweptPairTask:
    step_idx: int
    order_rank: int
    moving_part: GpuBvhPart
    placed_part: GpuBvhPart
    placed_name: str
    outward: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    t_enter_mm: float
    stop_mm: float
    resolution_mm: float
    max_evaluations: int
    seating_window_mm: float | None = None


def _run_batched_swept_pairs_gpu(
    tasks: list[_SweptPairTask],
    dev: str,
) -> list[tuple[str, float, float, int]]:
    """Batch N independent single-part swept pairs across CUDA streams with consolidated D2H.

    Executes:
    - Wave 1: Batched dual-direction + dense t=stop_mm FP64 UB seeding (1 bulk D2H).
    - Exact per-step upper-bound tightening across active pairs belonging to the same step.
    - Wave 2: Batched pure-FP32 K-ary screen with fused AABB pre-filter & per-pair queue slices
      scheduled in LPT order across up to 16 CUDA streams (1 bulk D2H).
    - Wave 3: Selective flat FP64 refinement ONLY on pairs that emitted candidates (0-6 pairs on clear runs),
      plus direct `solve_pairs_max_t_batch` on any blocked pair without re-screening.
    """
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []
    if n_tasks == 1:
        t0 = tasks[0]
        return [
            _swept_kary_search_gpu(
                [t0.moving_part],
                t0.placed_part,
                t0.outward,
                t0.t_enter_mm,
                t0.stop_mm,
                t0.resolution_mm,
                t0.max_evaluations,
                seating_window_mm=t0.seating_window_mm,
            )
        ]

    # On Warp CPU, parallelize independent swept pairs across CPU cores using per-thread state
    if not str(dev).startswith("cuda"):
        n_w = min(_cpu_worker_count(), n_tasks)
        cpu_pool = _get_cpu_pool(n_w) if n_w > 1 else None
        if cpu_pool is not None:
            _ks_cpu = _get_swept_kernels()
            _wk_cpu = _get_warp_kernels()
            _ensure_warp_module_loaded(next(iter(_ks_cpu.values())), dev)
            _ensure_warp_module_loaded(next(iter(_wk_cpu.values())), dev)

            def _run_cpu_swept_task(tk: _SweptPairTask) -> tuple[str, float, float, int]:
                return _swept_kary_search_gpu(
                    [tk.moving_part],
                    tk.placed_part,
                    tk.outward,
                    tk.t_enter_mm,
                    tk.stop_mm,
                    tk.resolution_mm,
                    tk.max_evaluations,
                    seating_window_mm=tk.seating_window_mm,
                )

            return list(cpu_pool.map(_run_cpu_swept_task, tasks))

    ks = _get_swept_kernels()
    _ensure_warp_module_loaded(ks["init_batch_seed"], dev)
    st = _get_swept_state(dev)
    with st.lock:
        return _run_batched_swept_pairs_gpu_locked(tasks, dev, st=st, ks=ks)


def _run_batched_swept_pairs_gpu_locked(
    tasks: list[_SweptPairTask],
    dev: str,
    *,
    st: _SweptGpuState,
    ks: dict[str, Any],
    _allow_outer_pilots: bool = True,
    _step_already_blocked: bool = False,
) -> list[tuple[str, float, float, int]]:
    n_tasks = len(tasks)

    # Outermost-first full pilot waves (Wave 1 + Wave 2 + Wave 3) on single-step multi-obstacle calls:
    # certifying the top-2, then top-4, then top-8 outermost obstacles FIRST prunes 80-95% of
    # behind-blocker siblings BEFORE they ever launch Wave 1 UB seeding, Wave 2 FP32, or Wave 3 FP64.
    if _allow_outer_pilots and n_tasks >= 6 and all(tk.step_idx == tasks[0].step_idx for tk in tasks):
        order_p = sorted(range(n_tasks), key=lambda idx: (-float(tasks[idx].t_enter_mm), tasks[idx].order_rank))
        out_p: list[tuple[str, float, float, int] | None] = [None] * n_tasks
        best_t = -1.0
        pos_p = 0
        for p_cap in (2, 4, 8, n_tasks):
            if pos_p >= n_tasks:
                break
            chunk_orig_ids: list[int] = []
            chunk_tasks: list[_SweptPairTask] = []
            while pos_p < n_tasks and len(chunk_tasks) < p_cap:
                orig_i = order_p[pos_p]
                pos_p += 1
                tk_i = tasks[orig_i]
                th_i = tk_i.resolution_mm / 0.9
                flr_i = max(1.0e-3, th_i + 1.0e-4) if th_i > 0.0 else 1.0e-3
                if best_t >= 0.0 and float(tk_i.t_enter_mm) < best_t - 1.0e-7:
                    out_p[orig_i] = ("clear", best_t, flr_i, 0)
                    continue
                if best_t >= 0.0 and float(tk_i.stop_mm) < best_t - 1.0e-7:
                    tk_use = _SweptPairTask(
                        step_idx=tk_i.step_idx,
                        order_rank=tk_i.order_rank,
                        moving_part=tk_i.moving_part,
                        placed_part=tk_i.placed_part,
                        placed_name=tk_i.placed_name,
                        outward=tk_i.outward,
                        e1=tk_i.e1,
                        e2=tk_i.e2,
                        t_enter_mm=tk_i.t_enter_mm,
                        stop_mm=best_t - 1.0e-7,
                        resolution_mm=tk_i.resolution_mm,
                        max_evaluations=tk_i.max_evaluations,
                        seating_window_mm=0.0,
                    )
                else:
                    tk_use = tk_i
                chunk_orig_ids.append(orig_i)
                chunk_tasks.append(tk_use)
            if not chunk_tasks:
                continue
            chunk_res = _run_batched_swept_pairs_gpu_locked(
                chunk_tasks,
                dev,
                st=st,
                ks=ks,
                _allow_outer_pilots=False,
                _step_already_blocked=(best_t >= 0.0),
            )
            for orig_i, res_i in zip(chunk_orig_ids, chunk_res):
                out_p[orig_i] = res_i
                tk_i = tasks[orig_i]
                sw_d = float(tk_i.resolution_mm) if tk_i.seating_window_mm is None else float(tk_i.seating_window_mm)
                th_d = tk_i.resolution_mm / 0.9
                def_flr = max(float(tk_i.stop_mm) + sw_d, th_d if th_d > 2.0e-5 else 0.0) + 1.0e-5
                if res_i[0] == "stopped" and float(res_i[1]) > def_flr and float(res_i[1]) > best_t:
                    best_t = float(res_i[1])
        return [r for r in out_p if r is not None]

    # Pre-cache per-part Warp vectors once per unique part
    part_vecs: dict[GpuBvhPart, tuple[Any, Any, Any, Any, Any]] = {}
    for tk in tasks:
        for p in (tk.moving_part, tk.placed_part):
            if p not in part_vecs:
                o = p.origin_mm
                lo = p.aabb_min_mm
                hi = p.aabb_max_mm
                lof = lo - o
                hif = hi - o
                part_vecs[p] = (
                    wp.vec3d(float(o[0]), float(o[1]), float(o[2])),
                    wp.vec3d(float(lo[0]), float(lo[1]), float(lo[2])),
                    wp.vec3d(float(hi[0]), float(hi[1]), float(hi[2])),
                    wp.vec3f(float(lof[0]), float(lof[1]), float(lof[2])),
                    wp.vec3f(float(hif[0]), float(hif[1]), float(hif[2])),
                )

    # Precompute orientation metadata per task
    qa_list: list[GpuBvhPart] = []
    qb_list: list[GpuBvhPart] = []
    u_np_list: list[np.ndarray] = []
    u_wp_list: list[Any] = []
    u_f_list: list[Any] = []
    e1_wp_list: list[Any] = []
    e2_wp_list: list[Any] = []
    e1_f_list: list[Any] = []
    e2_f_list: list[Any] = []
    shift_f_list: list[Any] = []
    f32_margins = np.empty(n_tasks, dtype=np.float64)
    max_qs = np.empty(n_tasks, dtype=np.float64)
    t_start_arr = np.empty(n_tasks, dtype=np.float64)
    n_seeds = np.empty(n_tasks, dtype=np.int32)
    seed_dts = np.empty(n_tasks, dtype=np.float64)
    thresh_arr = np.empty(n_tasks, dtype=np.float64)
    pass_margin_arr = np.empty(n_tasks, dtype=np.float64)
    floor_rad_arr = np.empty(n_tasks, dtype=np.float64)
    final_win_arr = np.empty(n_tasks, dtype=np.float64)
    seed_caps = np.empty(n_tasks, dtype=np.float64)

    # Cache wp.vec3d/f for repeated basis vectors
    vec3_cache: dict[tuple[float, float, float], tuple[Any, Any]] = {}

    def _get_v3(arr: np.ndarray) -> tuple[Any, Any]:
        key = (float(arr[0]), float(arr[1]), float(arr[2]))
        v = vec3_cache.get(key)
        if v is None:
            v = (wp.vec3d(key[0], key[1], key[2]), wp.vec3f(key[0], key[1], key[2]))
            vec3_cache[key] = v
        return v

    for i, tk in enumerate(tasks):
        m = tk.moving_part
        p = tk.placed_part
        if m.n_bvh_tris <= p.n_bvh_tris:
            qa, qb, u_np = m, p, tk.outward
        else:
            qa, qb, u_np = p, m, -tk.outward
        qa_list.append(qa)
        qb_list.append(qb)
        u_np_list.append(u_np)
        u_d, u_f = _get_v3(u_np)
        e1_d, e1_f = _get_v3(tk.e1)
        e2_d, e2_f = _get_v3(tk.e2)
        u_wp_list.append(u_d)
        u_f_list.append(u_f)
        e1_wp_list.append(e1_d)
        e2_wp_list.append(e2_d)
        e1_f_list.append(e1_f)
        e2_f_list.append(e2_f)

        shift = qa.origin_mm - qb.origin_mm
        shift_f_list.append(wp.vec3f(float(shift[0]), float(shift[1]), float(shift[2])))
        snorm = math.sqrt(float(shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2]))
        scene_scale = max(qa.diag_mm, qb.diag_mm, snorm + abs(float(tk.t_enter_mm)))
        f32_margins[i] = _swept_f32_margin(qa, qb, scene_scale)
        max_qs[i] = scene_scale + 2.0

        th = tk.resolution_mm / 0.9
        thresh_arr[i] = th
        pm_i = _swept_pass_margin(th)
        pass_margin_arr[i] = pm_i
        floor_rad_arr[i] = max(1.0e-3, th + 1.0e-4) if th > 0.0 else 1.0e-3
        final_win_arr[i] = max(2.0e-6, min(1.0e-4, 0.05 * th)) if th > 1.0e-4 else 2.0e-6
        seed_caps[i] = max(2.5, th + 1.0) if qa.n_bvh_tris > 256 else 1.0e30

        # Exact axial-overlap lower bound: d(t) is non-increasing on (-inf, qb_u_lo - qa_u_hi]
        qa_u_hi = float(np.dot(u_np, np.where(u_np >= 0.0, qa.aabb_max_mm, qa.aabb_min_mm)))
        qb_u_lo = float(np.dot(u_np, np.where(u_np >= 0.0, qb.aabb_min_mm, qb.aabb_max_mm)))
        t_st_i = min(float(tk.t_enter_mm), max(float(tk.stop_mm), qb_u_lo - qa_u_hi - max(1.0e-6, pm_i)))
        t_start_arr[i] = t_st_i
        span_tot = max(0.0, float(tk.t_enter_mm) - t_st_i)
        ns = 16 if span_tot > 2.0 else (4 if span_tot > 0.1 else 2)
        n_seeds[i] = ns
        seed_dts[i] = span_tot / float(max(1, ns - 1))

    # --- Wave 1: Batched Stage 0 dual-direction + dense t=stop_mm FP64 UB seeding ---
    seed_stride = 16
    st.ensure_batch_seed(n_tasks, seed_stride)
    n_streams = st.ensure_streams(min(16, n_tasks))
    use_ms = n_streams > 1
    main_stream = wp.get_stream(dev) if use_ms else None

    wp.copy(st.batch_seed_caps_f64, wp.array(seed_caps, dtype=wp.float64, device="cpu"), count=n_tasks, stream=main_stream)
    wp.launch(
        ks["init_batch_seed"],
        dim=n_tasks * seed_stride,
        inputs=[st.batch_seed_ub_f64, st.batch_seed_caps_f64, wp.int32(seed_stride)],
        device=dev,
        stream=main_stream,
    )
    if use_ms:
        main_stream.record_event(st.init_event)
        for s in range(n_streams):
            st.streams[s].wait_event(st.init_event)

    for i in range(n_tasks):
        qa = qa_list[i]
        qb = qb_list[i]
        tk = tasks[i]
        n_va = int(qa._bvh_verts_mm.shape[0])
        n_vb = int(qb._bvh_verts_mm.shape[0])
        n_da = min(n_va, 384)
        n_db = min(n_vb, 128)
        n_sa = min(n_va, 64)
        n_sb = min(n_vb, 32)
        ns = int(n_seeds[i])
        dim_s = n_da + n_db + max(0, ns - 1) * (n_sa + n_sb)
        if dim_s <= 0:
            continue
        oa_d, alo_d, ahi_d, _, _ = part_vecs[qa]
        ob_d, blo_d, bhi_d, _, _ = part_vecs[qb]
        cur_stream = st.streams[i % n_streams] if use_ms else None
        wp.launch(
            ks["ub_seed_dual_batch"],
            dim=dim_s,
            inputs=[
                qa._wp_verts_f64,
                qa._wp_tris_i32,
                qa._wp_mesh.id,
                wp.int32(n_va),
                oa_d,
                alo_d,
                ahi_d,
                qb._wp_verts_f64,
                qb._wp_tris_i32,
                qb._wp_mesh.id,
                wp.int32(n_vb),
                ob_d,
                blo_d,
                bhi_d,
                u_wp_list[i],
                wp.float64(t_start_arr[i]),
                wp.float64(seed_dts[i]),
                wp.float64(tk.t_enter_mm),
                wp.int32(ns),
                wp.int32(n_da),
                wp.int32(n_db),
                wp.int32(n_sa),
                wp.int32(n_sb),
                wp.float32(max_qs[i]),
                wp.int32(i * seed_stride),
                st.batch_seed_ub_f64,
            ],
            device=dev,
            stream=cur_stream,
        )

    if use_ms:
        for s in range(n_streams):
            st.streams[s].record_event(st.done_events[s])
            main_stream.wait_event(st.done_events[s])

    if st.is_cuda:
        wp.copy(st.h_batch_seed_ub_f64, st.batch_seed_ub_f64, count=n_tasks * seed_stride, stream=main_stream)
        wp.synchronize_device(dev)
        seed_ub_all = st.h_batch_seed_ub_np[: n_tasks * seed_stride].reshape(n_tasks, seed_stride)
    else:
        seed_ub_all = st.batch_seed_ub_f64.numpy()[: n_tasks * seed_stride].reshape(n_tasks, seed_stride)

    # Analyze Wave 1 seeds & compute exact per-step upper-bound tightening
    ub_mins = np.empty(n_tasks, dtype=np.float64)
    lo_arr = np.empty(n_tasks, dtype=np.float64)
    hi_arr = np.empty(n_tasks, dtype=np.float64)
    known_blocked = np.zeros(n_tasks, dtype=bool)
    last_bad_d = np.full(n_tasks, float("inf"), dtype=np.float64)

    step_to_tasks: dict[int, list[int]] = {}
    for i, tk in enumerate(tasks):
        step_to_tasks.setdefault(tk.step_idx, []).append(i)
        ns = int(n_seeds[i])
        su = seed_ub_all[i, :ns]
        ub_mins[i] = float(su.min())
        pm = float(pass_margin_arr[i])
        stop_v = float(tk.stop_mm)
        t_st_v = float(t_start_arr[i])
        t_ent = float(tk.t_enter_mm)
        dt_s = float(seed_dts[i])
        res_v = float(tk.resolution_mm)
        sw_v = res_v if tk.seating_window_mm is None else float(tk.seating_window_mm)
        s_hit: int | None = None
        for s in range(ns - 1, -1, -1):
            t_s = t_ent if (s + 1 >= ns) else (t_st_v + float(s) * dt_s)
            if (sw_v <= 0.0 or t_s >= stop_v + sw_v - 1.0e-12) and float(su[s]) < pm:
                s_hit = s
                break
        if s_hit is not None:
            t_hit = t_ent if (s_hit + 1 >= ns) else (t_st_v + float(s_hit) * dt_s)
            lo_arr[i] = min(t_ent, t_hit)
            hi_arr[i] = t_ent
            known_blocked[i] = True
            last_bad_d[i] = float(su[s_hit])
        else:
            lo_arr[i] = t_st_v
            hi_arr[i] = t_ent

    results: list[tuple[str, float, float, int] | None] = [None] * n_tasks
    wave2_ids: list[int] = []
    init_rad_map: dict[int, float] = {}
    mode_map: dict[int, int] = {}
    emit_all_map: dict[int, int] = {}
    k0_map: dict[int, int] = {}

    def _definite_blocker_floor(idx_t: int) -> float:
        tk_d = tasks[idx_t]
        sw_d = float(tk_d.resolution_mm) if tk_d.seating_window_mm is None else float(tk_d.seating_window_mm)
        th_d = float(thresh_arr[idx_t])
        return max(float(tk_d.stop_mm) + sw_d, th_d if th_d > 2.0e-5 else 0.0) + 1.0e-5

    for step_idx, t_ids in step_to_tasks.items():
        # Only pairs strictly outside both the Stage 3 seating window AND the flush-seat
        # lift-off window (t <= min_clearance_mm) are certified definite blockers for pruning siblings.
        confirmed_blocked_ids = [
            i
            for i in t_ids
            if bool(known_blocked[i]) and float(lo_arr[i]) > _definite_blocker_floor(i)
        ]
        step_has_blocked = bool(confirmed_blocked_ids)
        step_block_lo = max((float(lo_arr[i]) for i in confirmed_blocked_ids), default=0.0)
        # Exact upper bound across active pairs of this step (strictly from exact FP64 seed_ub!)
        step_ub = min(float(ub_mins[i]) for i in t_ids)
        step_tight_lb = min(
            (
                float(ub_mins[i])
                if qa_list[i].n_bvh_tris <= 256
                else max(float(floor_rad_arr[i]), float(ub_mins[i]) - float(f32_margins[i]) - 3.0e-4)
            )
            for i in t_ids
            if float(ub_mins[i]) <= step_ub + 1.0e-9
        )

        for i in t_ids:
            tk = tasks[i]
            qa = qa_list[i]
            flr = float(floor_rad_arr[i])
            fwin = float(final_win_arr[i])
            th = float(thresh_arr[i])
            if step_has_blocked:
                if float(hi_arr[i]) < step_block_lo - 1.0e-7:
                    # Strictly behind an already-certified definite blocker on this step
                    results[i] = ("clear", step_block_lo, max(flr, float(ub_mins[i])), 0)
                    continue
                if float(lo_arr[i]) < step_block_lo - 1.0e-7:
                    lo_arr[i] = step_block_lo
                    known_blocked[i] = False

            span0 = max(0.0, float(hi_arr[i]) - float(lo_arr[i]))
            if known_blocked[i] and span0 <= fwin:
                # Already localized within final_window by seed; check seating rule cleanly
                hi_v = float(hi_arr[i])
                lo_v = float(lo_arr[i])
                sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
                if sw_i > 0.0 and hi_v <= tk.stop_mm + sw_i + 1.0e-9:
                    r_ex = _pair_distance_gpu_impl(
                        tk.moving_part,
                        tk.placed_part,
                        offset_a=tk.outward * hi_v,
                        check_penetration=False,
                        max_dist_mm=None,
                        exact=True,
                    )
                    if 0.9 * r_ex.min_distance_mm >= (hi_v - tk.stop_mm) - 1.0e-12:
                        results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), 1)
                        continue
                results[i] = ("stopped", lo_v, float(last_bad_d[i]), 1)
                continue

            if known_blocked[i] or step_has_blocked or _step_already_blocked:
                if qa.n_bvh_tris >= 8192:
                    k0 = 8 if span0 > 2.0 else (4 if span0 > 0.05 else 2)
                else:
                    k0 = 16 if span0 > 1.0 else (8 if span0 > 0.05 else 4)
                mode_cur = 0
                emit_all_cur = 0
                rad_cur = flr
            elif qa.n_bvh_tris <= 256:
                k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
                mode_cur = 1
                emit_all_cur = 1
                rad_cur = max(flr, min(float(ub_mins[i]) + 1.0e-3, 1.0e6))
            else:
                k0 = 8 if span0 > 8.0 else (4 if span0 > 1.0 else 1)
                mode_cur = 1
                ub_i = float(ub_mins[i])
                f32_m = float(f32_margins[i])
                cap_i = max(2.0, th + 1.0)
                eff_ub = min(ub_i, step_ub)
                target_rad = min(eff_ub, cap_i)
                rad_own = ub_i - f32_m - 3.0e-4
                if target_rad <= flr:
                    emit_all_cur = 0
                    rad_cur = flr
                elif rad_own >= target_rad:
                    emit_all_cur = 0
                    rad_cur = target_rad
                elif (
                    (ub_i > step_ub + 1.0e-9 and rad_own < step_tight_lb - 1.0e-9)
                    or (rad_own < 0.5 * target_rad)
                    or (f32_m > 0.10 * target_rad and f32_m > 5.0e-3)
                ):
                    emit_all_cur = 1
                    rad_cur = max(flr, min(eff_ub + 1.0e-3, cap_i))
                else:
                    emit_all_cur = 0
                    rad_cur = max(flr, rad_own)

            wave2_ids.append(i)
            init_rad_map[i] = rad_cur
            mode_map[i] = mode_cur
            emit_all_map[i] = emit_all_cur
            k0_map[i] = k0

    if not wave2_ids:
        return [r for r in results if r is not None]

    # Seed step_best_t from any definite blocker already localized in Wave 1.
    step_best_t: dict[int, float] = {}
    for idx_r, res_r in enumerate(results):
        if res_r is not None and res_r[0] == "stopped" and float(res_r[1]) > _definite_blocker_floor(idx_r):
            s_id = tasks[idx_r].step_idx
            if float(res_r[1]) > step_best_t.get(s_id, -1.0):
                step_best_t[s_id] = float(res_r[1])

    # Cache _aabb_proj_bounds_centered per (part, axis_key) across pilot waves
    proj_b_cache: dict[tuple[GpuBvhPart, tuple[float, float, float]], tuple[float, float]] = {}

    def _get_pb(part: GpuBvhPart, axis: np.ndarray) -> tuple[float, float]:
        ak = (part, (float(axis[0]), float(axis[1]), float(axis[2])))
        v = proj_b_cache.get(ak)
        if v is None:
            v = _aabb_proj_bounds_centered(part, axis)
            proj_b_cache[ak] = v
        return v

    # Inner pilot loop only needed if outer pilot wrapper did not run
    pending_w2 = list(wave2_ids)
    pilot_sizes = (1_000_000_000,)
    use_pilot_waves = False

    for p_cap in pilot_sizes:
        if not pending_w2:
            break
        if use_pilot_waves and step_best_t:
            s_only = tasks[pending_w2[0]].step_idx
            bt_live = step_best_t.get(s_only, -1.0)
            if bt_live >= 0.0:
                kept_w2: list[int] = []
                for i_chk in pending_w2:
                    if float(hi_arr[i_chk]) < bt_live - 1.0e-7:
                        results[i_chk] = ("clear", bt_live, max(float(floor_rad_arr[i_chk]), float(ub_mins[i_chk])), 0)
                        continue
                    if float(lo_arr[i_chk]) < bt_live - 1.0e-7:
                        lo_arr[i_chk] = bt_live - 1.0e-7
                        known_blocked[i_chk] = False
                        mode_map[i_chk] = 0
                        emit_all_map[i_chk] = 0
                        init_rad_map[i_chk] = float(floor_rad_arr[i_chk])
                        sp_n = max(0.0, float(hi_arr[i_chk]) - float(lo_arr[i_chk]))
                        if qa_list[i_chk].n_bvh_tris >= 8192:
                            k0_map[i_chk] = 8 if sp_n > 2.0 else (4 if sp_n > 0.05 else 2)
                        else:
                            k0_map[i_chk] = 16 if sp_n > 1.0 else (8 if sp_n > 0.05 else 4)
                    kept_w2.append(i_chk)
                pending_w2 = kept_w2
                if not pending_w2:
                    break

        cur_wave_ids = pending_w2[:p_cap]
        pending_w2 = pending_w2[p_cap:]
        n_w2 = len(cur_wave_ids)

        # LPT scheduling within the active wave so heavy pairs spread evenly across streams
        cur_wave_ids.sort(key=lambda idx: qa_list[idx].n_bvh_tris * k0_map[idx], reverse=True)

        # --- Wave 2: Batched Level-0 FP32 screen with fused AABB pre-filter & per-pair queue slices ---
        k_stride = max(k0_map[i] for i in cur_wave_ids)
        slice_cap = max(4096, min(65536, 4_194_304 // max(1, n_w2)))
        st.ensure_batch_slots(n_w2, k_stride)
        st.ensure_batch_pair_queue(n_w2 * slice_cap)
        st.ensure_batch_cand_out(16)

        n_streams2 = st.ensure_streams(min(16, n_w2))
        use_ms2 = n_streams2 > 1
        main_stream2 = wp.get_stream(dev) if use_ms2 else None

        init_rad_host = np.array([init_rad_map[i] for i in cur_wave_ids], dtype=np.float32)
        init_d_host = np.array([init_rad_map[i] for i in cur_wave_ids], dtype=np.float64)
        wp.copy(st.batch_init_rad_f32, wp.array(init_rad_host, dtype=wp.float32, device="cpu"), count=n_w2, stream=main_stream2)
        wp.copy(st.batch_init_d_f64, wp.array(init_d_host, dtype=wp.float64, device="cpu"), count=n_w2, stream=main_stream2)
        wp.launch(
            ks["init_batch_buffers"],
            dim=n_w2 * k_stride,
            inputs=[
                st.batch_slot_lb_f32,
                st.batch_slot_d_f64,
                st.batch_global_ub_f32,
                st.batch_pair_cnt,
                st.batch_cand_cnt,
                st.batch_pair_best_k,
                st.batch_init_rad_f32,
                st.batch_init_d_f64,
                wp.int32(k_stride),
            ],
            device=dev,
            stream=main_stream2,
        )
        if use_ms2:
            main_stream2.record_event(st.init_event)
            for s in range(n_streams2):
                st.streams[s].wait_event(st.init_event)

        for w_idx, i in enumerate(cur_wave_ids):
            qa = qa_list[i]
            qb = qb_list[i]
            tk = tasks[i]
            k0 = k0_map[i]
            lo_v = float(lo_arr[i])
            hi_v = float(hi_arr[i])
            t_step = max(0.0, hi_v - lo_v) / float(k0)
            mode_cur = mode_map[i]
            emit_all_cur = emit_all_map[i]
            floor_use = init_rad_map[i] if mode_cur == 0 else float(floor_rad_arr[i])
            _, _, _, b_lof_wp, b_hif_wp = part_vecs[qb]
            b1_lo, b1_hi = _get_pb(qb, tk.e1)
            b2_lo, b2_hi = _get_pb(qb, tk.e2)
            bu_lo, bu_hi = _get_pb(qb, u_np_list[i])
            mesh_b_q = qb._wp_mesh_cubql if (st.is_cuda and qb._wp_mesh_cubql is not None) else qb._wp_mesh
            cur_stream = st.streams[w_idx % n_streams2] if use_ms2 else None

            wp.launch(
                ks["kary_f32_screen_batch"],
                dim=k0 * qa.n_bvh_tris,
                inputs=[
                    qa._wp_points_f32,
                    qa._wp_tris_i32,
                    st.dummy_active,
                    wp.int32(0),
                    wp.int32(k0),
                    shift_f_list[i],
                    u_f_list[i],
                    e1_f_list[i],
                    e2_f_list[i],
                    wp.float32(lo_v),
                    wp.float32(t_step),
                    wp.float32(hi_v),
                    mesh_b_q.id,
                    qb._wp_points_f32,
                    qb._wp_tris_i32,
                    b_lof_wp,
                    b_hif_wp,
                    wp.float32(b1_lo),
                    wp.float32(b1_hi),
                    wp.float32(b2_lo),
                    wp.float32(b2_hi),
                    wp.float32(bu_lo),
                    wp.float32(bu_hi),
                    wp.float32(f32_margins[i]),
                    wp.float32(floor_use),
                    wp.int32(mode_cur),
                    wp.int32(emit_all_cur),
                    wp.int32(w_idx),
                    wp.int32(w_idx * k_stride),
                    wp.int32(w_idx * slice_cap),
                    wp.int32(slice_cap),
                    wp.int32(0),
                    wp.int32(0),
                    st.batch_slot_lb_f32,
                    st.batch_global_ub_f32,
                    st.batch_pair_cnt,
                    st.batch_pair_queue,
                    st.batch_cand_cnt,
                    st.batch_cand_out,
                ],
                device=dev,
                stream=cur_stream,
            )

        if use_ms2:
            for s in range(n_streams2):
                st.streams[s].record_event(st.done_events[s])
                main_stream2.wait_event(st.done_events[s])

        if st.is_cuda:
            wp.copy(st.h_batch_pair_cnt, st.batch_pair_cnt, count=n_w2, stream=main_stream2)
            wp.copy(st.h_batch_slot_lb_f32, st.batch_slot_lb_f32, count=n_w2 * k_stride, stream=main_stream2)
            wp.synchronize_device(dev)
            pair_cnt_host = st.h_batch_pair_cnt_np[:n_w2]
            slot_lb_host = st.h_batch_slot_lb_np[: n_w2 * k_stride].reshape(n_w2, k_stride)
        else:
            pair_cnt_host = st.batch_pair_cnt.numpy()[:n_w2]
            slot_lb_host = st.batch_slot_lb_f32.numpy()[: n_w2 * k_stride].reshape(n_w2, k_stride)

        # --- Wave 3: Selective flat FP64 pair refinement ONLY on pairs that emitted candidates ---
        refine_w_ids: list[int] = []
        overflow_w_ids: set[int] = set()
        for w_idx in range(n_w2):
            cnt = int(pair_cnt_host[w_idx])
            if cnt > slice_cap:
                overflow_w_ids.add(w_idx)
            elif cnt > 0:
                refine_w_ids.append(w_idx)

        slot_d_host: np.ndarray | None = None
        if refine_w_ids:
            n_ref = len(refine_w_ids)
            n_streams3 = st.ensure_streams(min(16, n_ref))
            use_ms3 = n_streams3 > 1
            main_stream3 = wp.get_stream(dev) if use_ms3 else None
            if use_ms3:
                main_stream3.record_event(st.init_event)
                for s in range(n_streams3):
                    st.streams[s].wait_event(st.init_event)
            for r_idx, w_idx in enumerate(refine_w_ids):
                i = cur_wave_ids[w_idx]
                qa = qa_list[i]
                qb = qb_list[i]
                k0 = k0_map[i]
                lo_v = float(lo_arr[i])
                hi_v = float(hi_arr[i])
                t_step = max(0.0, hi_v - lo_v) / float(k0)
                early_stop_cur = 0.0 if emit_all_map[i] else float(pass_margin_arr[i])
                cur_stream = st.streams[r_idx % n_streams3] if use_ms3 else None
                wp.launch(
                    ks["kary_f64_pair_refine_batch"],
                    dim=int(pair_cnt_host[w_idx]),
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        wp.int32(k0),
                        u_wp_list[i],
                        e1_wp_list[i],
                        e2_wp_list[i],
                        wp.float64(lo_v),
                        wp.float64(t_step),
                        wp.float64(hi_v),
                        wp.float64(early_stop_cur),
                        wp.int32(w_idx * slice_cap),
                        wp.int32(w_idx * k_stride),
                        wp.int32(w_idx),
                        wp.int32(1),
                        st.batch_pair_queue,
                        st.batch_slot_d_f64,
                        st.batch_pair_best_k,
                    ],
                    device=dev,
                    stream=cur_stream,
                )
            if use_ms3:
                for s in range(n_streams3):
                    st.streams[s].record_event(st.done_events[s])
                    main_stream3.wait_event(st.done_events[s])
            if st.is_cuda:
                wp.copy(st.h_batch_slot_d_f64, st.batch_slot_d_f64, count=n_w2 * k_stride, stream=main_stream3)
                wp.synchronize_device(dev)
                slot_d_host = st.h_batch_slot_d_np[: n_w2 * k_stride].reshape(n_w2, k_stride)
            else:
                slot_d_host = st.batch_slot_d_f64.numpy()[: n_w2 * k_stride].reshape(n_w2, k_stride)

        blocked_solve_list: list[tuple[int, int, int, float, float, float]] = []
        overflow_list: list[tuple[int, int]] = []

        for w_idx, i in enumerate(cur_wave_ids):
            tk = tasks[i]
            if w_idx in overflow_w_ids:
                overflow_list.append((w_idx, i))
                continue

            k0 = k0_map[i]
            cnt = int(pair_cnt_host[w_idx])
            lb0 = slot_lb_host[w_idx, :k0]
            d0 = slot_d_host[w_idx, :k0] if (slot_d_host is not None and cnt > 0) else None
            pm = float(pass_margin_arr[i])

            bad0 = [k for k in range(k0) if d0 is not None and float(d0[k]) < pm]
            if not bad0:
                if not known_blocked[i]:
                    if d0 is not None:
                        d_clear = float(min(min(float(lb0[k]), float(d0[k])) for k in range(k0)))
                    else:
                        d_clear = float(np.min(lb0))
                    results[i] = ("clear", tk.stop_mm, d_clear, 1)
                    continue
                lo_v = float(lo_arr[i])
                sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
                if sw_i > 0.0 and lo_v <= tk.stop_mm + sw_i + 1.0e-9:
                    r_ex = _pair_distance_gpu_impl(
                        tk.moving_part,
                        tk.placed_part,
                        offset_a=tk.outward * lo_v,
                        check_penetration=False,
                        max_dist_mm=None,
                        exact=True,
                    )
                    if 0.9 * r_ex.min_distance_mm >= (lo_v - tk.stop_mm) - 1.0e-12:
                        results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), 2)
                        continue
                results[i] = ("stopped", lo_v, float(last_bad_d[i]), 1)
                if lo_v > _definite_blocker_floor(i) and lo_v > step_best_t.get(tk.step_idx, -1.0):
                    step_best_t[tk.step_idx] = lo_v
                continue

            k_star = bad0[-1]
            lo_v = float(lo_arr[i])
            hi_v = float(hi_arr[i])
            t_step0 = max(0.0, hi_v - lo_v) / float(k0)
            new_lo = lo_v + float(k_star) * t_step0
            new_hi = hi_v if (k_star + 1 >= k0) else (new_lo + t_step0)
            bad_gap = float(d0[k_star])  # type: ignore[index]
            if new_lo > _definite_blocker_floor(i) and new_lo > step_best_t.get(tk.step_idx, -1.0):
                step_best_t[tk.step_idx] = new_lo
            blocked_solve_list.append((w_idx, i, k_star, new_lo, new_hi, bad_gap))

        # Process highest-t_hi blockers first within each step so sibling blockers strictly behind
        # the winning t* skip solve_pairs_max_t_batch completely (exact tie-breaking preserved).
        blocked_solve_list.sort(key=lambda item: (tasks[item[1]].step_idx, -item[4], tasks[item[1]].order_rank))
        for w_idx, i, k_star, new_lo, new_hi, bad_gap in blocked_solve_list:
            tk = tasks[i]
            pm = float(pass_margin_arr[i])
            fwin = float(final_win_arr[i])
            cnt = int(pair_cnt_host[w_idx])
            best_t = step_best_t.get(tk.step_idx, -1.0)
            if best_t >= 0.0 and new_hi < best_t - 1.0e-7:
                results[i] = ("stopped", new_lo, bad_gap, 1)
                continue

            evals_i = 1
            if cnt > 0 and (new_hi - new_lo) > fwin:
                qa = qa_list[i]
                qb = qb_list[i]
                t_init = max(new_lo, best_t - 1.0e-7) if best_t >= 0.0 else new_lo
                wp.launch(
                    ks["init_max_t"],
                    dim=1,
                    inputs=[st.max_t_f64, wp.float64(t_init), wp.float64(pm)],
                    device=dev,
                )
                wp.launch(
                    ks["solve_pairs_max_t_batch"],
                    dim=cnt,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        u_wp_list[i],
                        wp.int32(k_star),
                        wp.float64(t_init),
                        wp.float64(new_hi),
                        wp.float64(pm),
                        wp.float64(fwin),
                        wp.int32(w_idx * slice_cap),
                        st.batch_pair_queue,
                        st.max_t_f64,
                    ],
                    device=dev,
                )
                wp.launch(
                    ks["eval_pairs_at_t_batch"],
                    dim=cnt,
                    inputs=[
                        qa._wp_verts_f64,
                        qa._wp_tris_i32,
                        qb._wp_verts_f64,
                        qb._wp_tris_i32,
                        u_wp_list[i],
                        wp.int32(k_star),
                        wp.int32(w_idx * slice_cap),
                        st.batch_pair_queue,
                        st.max_t_f64,
                    ],
                    device=dev,
                )
                evals_i += 1
                wp.copy(st.h_max_t_f64, st.max_t_f64, count=2)
                wp.synchronize_device(dev)
                t_star = float(st.h_max_t_np[0])
                gap_star = float(st.h_max_t_np[1])
                if t_init > new_lo + 1.0e-12 and t_star <= t_init + 1.0e-12 and gap_star >= pm:
                    fin_lo = new_lo
                    fin_hi = min(new_hi, t_init)
                else:
                    fin_lo = t_star
                    fin_hi = min(new_hi, t_star + fwin)
                    if gap_star < pm:
                        bad_gap = gap_star
            else:
                fin_lo = new_lo
                fin_hi = new_hi

            sw_i = float(tk.resolution_mm) if tk.seating_window_mm is None else float(tk.seating_window_mm)
            if sw_i > 0.0 and fin_hi <= tk.stop_mm + sw_i + 1.0e-9:
                r_ex = _pair_distance_gpu_impl(
                    tk.moving_part,
                    tk.placed_part,
                    offset_a=tk.outward * fin_hi,
                    check_penetration=False,
                    max_dist_mm=None,
                    exact=True,
                )
                evals_i += 1
                if 0.9 * r_ex.min_distance_mm >= (fin_hi - tk.stop_mm) - 1.0e-12:
                    results[i] = ("clear", tk.stop_mm, min(r_ex.min_distance_mm, float(ub_mins[i])), evals_i)
                    continue
            results[i] = ("stopped", fin_lo, bad_gap, evals_i)
            if fin_lo > _definite_blocker_floor(i) and fin_lo > step_best_t.get(tk.step_idx, -1.0):
                step_best_t[tk.step_idx] = fin_lo

        # Resolve any overflow pairs last, pruned/tightened by live step_best_t!
        overflow_list.sort(key=lambda item: (tasks[item[1]].step_idx, -float(hi_arr[item[1]]), tasks[item[1]].order_rank))
        for _, i in overflow_list:
            tk = tasks[i]
            best_t = step_best_t.get(tk.step_idx, -1.0)
            hi_v = float(hi_arr[i])
            if best_t >= 0.0 and hi_v < best_t - 1.0e-7:
                results[i] = ("clear", best_t, max(float(floor_rad_arr[i]), float(ub_mins[i])), 0)
                continue
            eff_stop = max(float(lo_arr[i]), best_t - 1.0e-7) if best_t >= 0.0 else float(lo_arr[i])
            res_ov = _swept_kary_search_gpu(
                [tk.moving_part],
                tk.placed_part,
                tk.outward,
                hi_v,
                eff_stop,
                tk.resolution_mm,
                tk.max_evaluations,
                seating_window_mm=tk.seating_window_mm,
            )
            results[i] = res_ov
            if res_ov[0] == "stopped" and float(res_ov[1]) > _definite_blocker_floor(i):
                if float(res_ov[1]) > step_best_t.get(tk.step_idx, -1.0):
                    step_best_t[tk.step_idx] = float(res_ov[1])

    return [r for r in results if r is not None]


def _advance_free_part_gpu(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    outward: np.ndarray,
    t_enter_mm: float,
    stop_mm: float,
    resolution_mm: float,
    max_evaluations: int,
    *,
    seating_window_mm: float | None = None,
) -> tuple[str, float, float, int]:
    """Conservative swept-interval + sphere-tracing of `moving_parts` past `placed_part`."""
    offset = max(stop_mm, t_enter_mm)
    evals = 0
    min_gap_seen = float("inf")
    small_step_streak = 0
    prev_gap = float("inf")
    last_gap = float("inf")

    thresh = resolution_mm / 0.9
    pass_margin = _swept_pass_margin(thresh)
    seat_win = float(resolution_mm) if seating_window_mm is None else float(seating_window_mm)
    final_window = max(2.0e-6, min(1.0e-4, 0.05 * thresh)) if thresh > 1.0e-4 else 2.0e-6

    use_gpu = (
        placed_part.device != "numpy"
        and all(m.device == placed_part.device for m in moving_parts)
        and warp_available()
        and wp is not None
    )
    if use_gpu and t_enter_mm > stop_mm:
        return _swept_kary_search_gpu(
            moving_parts,
            placed_part,
            outward,
            t_enter_mm,
            stop_mm,
            resolution_mm,
            max_evaluations,
            seating_window_mm=seat_win,
        )
    swept_tried = False

    def _exact_gap_at(t_val: float) -> float:
        off_v = outward * t_val
        ex_g = float("inf")
        for m in moving_parts:
            r_ex = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off_v,
                check_penetration=False,
                max_dist_mm=ex_g if math.isfinite(ex_g) else None,
                exact=True,
            )
            if r_ex.min_distance_mm < ex_g:
                ex_g = r_ex.min_distance_mm
        return ex_g

    while True:
        off_vec = outward * offset
        gap = float("inf")
        for m in moving_parts:
            res = _pair_distance_gpu_impl(
                m,
                placed_part,
                offset_a=off_vec,
                check_penetration=False,
                max_dist_mm=gap if math.isfinite(gap) else None,
                exact=False,
                lb_shortcut_ratio=0.5,
            )
            if res.min_distance_mm < gap:
                gap = res.min_distance_mm
        evals += 1
        last_gap = gap
        if gap < min_gap_seen:
            min_gap_seen = gap

        remaining = offset - stop_mm
        if remaining <= 0.0:
            if gap < pass_margin:
                exact_gap = _exact_gap_at(offset)
                evals += 1
                gap = exact_gap
                if gap < min_gap_seen:
                    min_gap_seen = gap
                if gap < pass_margin and seat_win <= 0.0:
                    return "stopped", offset, gap, evals
            return "clear", offset, min_gap_seen, evals

        # 1-Lipschitz safe step preserving d(t) >= thresh across [offset - step, offset]
        safe_margin = gap if thresh <= 2.0e-6 else max(0.0, gap - thresh)
        step = min(0.9 * safe_margin, remaining)
        min_safe_step = resolution_mm if thresh <= 2.0e-6 else min(resolution_mm, max(1.0e-6, 0.05 * thresh))

        if gap < pass_margin or (step < min_safe_step and step < remaining):
            gap = _exact_gap_at(offset)
            evals += 1
            last_gap = gap
            if gap < min_gap_seen:
                min_gap_seen = gap
            if gap < pass_margin:
                if (
                    seat_win > 0.0
                    and offset <= stop_mm + seat_win + 1.0e-9
                    and 0.9 * gap >= (offset - stop_mm) - 1.0e-12
                ):
                    return "clear", stop_mm, min_gap_seen, evals
                return "stopped", offset, gap, evals
            safe_margin = gap if thresh <= 2.0e-6 else max(0.0, gap - thresh)
            step = min(0.9 * safe_margin, remaining)
            if thresh <= 2.0e-6 and step < resolution_mm and step < remaining:
                return "stopped", offset, gap, evals

        if evals >= max_evaluations:
            return "unresolved", offset, gap, evals

        if remaining > 6.0 * step and step < 4.0 and gap >= 0.65 * prev_gap:
            small_step_streak += 1
        else:
            small_step_streak = 0
        prev_gap = gap

        want_swept = (not swept_tried) and (
            (small_step_streak >= (1 if not use_gpu else 2) and remaining > (4.0 if not use_gpu else 6.0) * max(step, 1.0e-9))
            or (thresh > 2.0e-6 and remaining > 2.0 * max(step, 1.0e-9) and step < max(0.05, 0.1 * thresh))
            or (step <= 0.0 and remaining > 0.0)
        )
        if want_swept:
            if not use_gpu:
                swept_tried = True
                e1, e2, _ = _orthonormal_basis_from_z(outward)
                cull_full = max(pass_margin + 1.0e-4, min(max(2.0, thresh + 1.0), max(0.05, 1.25 * gap)))
                _, bvh_b = placed_part._get_cpu_bvh()

                def _cpu_swept_multi(t_a: float, t_b: float, c_rad: float, e_stop: float | None) -> float:
                    d_best_m = c_rad
                    for m_p in moving_parts:
                        _, bvh_m = m_p._get_cpu_bvh()
                        dm = _cpu_swept_interval_min_dist(
                            bvh_m,
                            bvh_b,
                            outward,
                            e1,
                            e2,
                            t_a,
                            t_b,
                            cull_rad_mm=d_best_m,
                            early_stop_d_mm=e_stop,
                        )
                        if dm < d_best_m:
                            d_best_m = dm
                        if e_stop is not None and d_best_m < e_stop:
                            break
                    return d_best_m

                d_swept = _cpu_swept_multi(stop_mm, offset, cull_full, pass_margin)
                evals += 1
                if d_swept >= pass_margin:
                    return "clear", stop_mm, min(min_gap_seen, d_swept), evals
                lo_b = stop_mm
                hi_b = offset
                last_bad_b = d_swept
                bisect_cull = max(1.0e-3, thresh + 1.0e-3)
                while (hi_b - lo_b) > final_window and evals < max_evaluations:
                    mid = 0.5 * (lo_b + hi_b)
                    d_hi = _cpu_swept_multi(mid, hi_b, bisect_cull, pass_margin)
                    evals += 1
                    if d_hi < pass_margin:
                        lo_b = mid
                        last_bad_b = d_hi
                    else:
                        hi_b = mid
                if (hi_b - lo_b) > final_window and evals >= max_evaluations:
                    return "unresolved", hi_b, last_bad_b, evals
                if seat_win > 0.0 and hi_b <= stop_mm + seat_win + 1.0e-9:
                    d_hi_ex = _exact_gap_at(hi_b)
                    evals += 1
                    if 0.9 * d_hi_ex >= (hi_b - stop_mm) - 1.0e-12:
                        return "clear", stop_mm, min(min_gap_seen, d_hi_ex), evals
                return "stopped", lo_b, last_bad_b, evals

            if use_gpu:
                swept_tried = True
                e1, e2, _ = _orthonormal_basis_from_z(outward)
                cull_full = max(pass_margin + 1.0e-4, min(max(2.0, thresh + 1.0), max(0.05, 1.25 * gap)))
                d_swept = _swept_interval_min_dist_gpu(
                    moving_parts,
                    placed_part,
                    outward,
                    e1,
                    e2,
                    stop_mm,
                    offset,
                    cull_rad_mm=cull_full,
                    early_stop_d_mm=pass_margin,
                    require_exact_gap=True,
                )
                evals += 1
                if d_swept >= pass_margin:
                    return "clear", stop_mm, min(min_gap_seen, d_swept), evals
                lo_b = stop_mm
                hi_b = offset
                last_bad_b = d_swept
                bisect_cull = max(1.0e-3, thresh + 1.0e-3)
                while (hi_b - lo_b) > final_window and evals < max_evaluations:
                    mid = 0.5 * (lo_b + hi_b)
                    d_hi = _swept_interval_min_dist_gpu(
                        moving_parts,
                        placed_part,
                        outward,
                        e1,
                        e2,
                        mid,
                        hi_b,
                        cull_rad_mm=bisect_cull,
                        early_stop_d_mm=pass_margin,
                    )
                    evals += 1
                    if d_hi < pass_margin:
                        lo_b = mid
                        last_bad_b = d_hi
                    else:
                        hi_b = mid
                if (hi_b - lo_b) > final_window and evals >= max_evaluations:
                    return "unresolved", hi_b, last_bad_b, evals
                if seat_win > 0.0 and hi_b <= stop_mm + seat_win + 1.0e-9:
                    d_hi_ex = _exact_gap_at(hi_b)
                    evals += 1
                    if 0.9 * d_hi_ex >= (hi_b - stop_mm) - 1.0e-12:
                        return "clear", stop_mm, min(min_gap_seen, d_hi_ex), evals
                return "stopped", lo_b, last_bad_b, evals

        if step <= 0.0:
            return "stopped", offset, gap, evals
        offset = max(stop_mm, offset - step)

    return "unresolved", offset, last_gap, evals  # pragma: no cover


def _broadphase_free_step(
    moving_parts: list[GpuBvhPart],
    free_names: list[str],
    parts_map: Mapping[str, GpuBvhPart],
    u: np.ndarray,
    travel_mm: float,
    min_clearance_mm: float,
    *,
    all_aabb_arr: np.ndarray | None = None,
    part_to_idx: Mapping[str, int] | None = None,
    moving_t: tuple[str, ...] | None = None,
    radial_arr: np.ndarray | None = None,
    radial_by_part: Mapping[GpuBvhPart, tuple[float, float, float, float]] | None = None,
    is_cad_arr: np.ndarray | None = None,
    canon_info: tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray] | None = None,
) -> tuple[
    float,  # eff_travel
    float,  # culled_min_gap
    list[str],  # need_t0_names (culled pairs with gap <= allowance + 1e-7)
    list[tuple[float, str, float]],  # active_free: (d_perp_sort, pname, t_enter)
    tuple[float, float, float, float, float, float],  # (mx0, mx1, my0, my1, ms0, ms1)
    np.ndarray,  # e1_rh
    np.ndarray,  # e2_rh
]:
    """Vectorized 3D-sound broadphase (AABB + optional exact FP64 2D disk/annulus) for one step.

    Guarantees exact 3D lower-bound distance `hypot(d_perp_tight, max(0, ms0 - ps1))` for all
    culled pairs so axially disjoint parts never underreport `min_gap_mm`.
    """
    if canon_info is None:
        canon_info = _canonical_axis_basis(u)
    canon_key, u_canon, e1_c, e2_c, sign, e1_rh, e2_rh = canon_info

    req_clr = max(float(min_clearance_mm), 0.0)
    seating_stop = 0.0 if req_clr > 0.0 else 1.0e-5
    clear_thresh = req_clr + 1.0e-6

    if all_aabb_arr is not None and part_to_idx is not None and moving_t is not None:
        m_idx_list = [part_to_idx[n] for n in moving_t]
        m_rows = all_aabb_arr[m_idx_list]
    else:
        m_idx_list = None
        m_rows = _get_parts_axis_aabb(moving_parts, canon_key, e1_c, e2_c, u_canon)

    mx0 = float(m_rows[:, 0].min())
    mx1 = float(m_rows[:, 1].max())
    my0 = float(m_rows[:, 2].min())
    my1 = float(m_rows[:, 3].max())
    if sign > 0.0:
        ms0 = float(m_rows[:, 4].min())
        ms1 = float(m_rows[:, 5].max())
    else:
        ms0 = float(-m_rows[:, 5].max())
        ms1 = float(-m_rows[:, 4].min())

    if not free_names:
        return float(travel_mm), float("inf"), [], [], (mx0, mx1, my0, my1, ms0, ms1), e1_rh, e2_rh

    if all_aabb_arr is not None and part_to_idx is not None:
        f_idx = np.fromiter((part_to_idx[n] for n in free_names), dtype=np.intp, count=len(free_names))
        p_rows = all_aabb_arr[f_idx]
        free_parts = None
    else:
        f_idx = None
        free_parts = [parts_map[n] for n in free_names]
        p_rows = _get_parts_axis_aabb(free_parts, canon_key, e1_c, e2_c, u_canon)

    px0 = p_rows[:, 0]
    px1 = p_rows[:, 1]
    py0 = p_rows[:, 2]
    py1 = p_rows[:, 3]
    if sign > 0.0:
        ps1 = p_rows[:, 5]
    else:
        ps1 = -p_rows[:, 4]

    eff_travel = max(float(travel_mm), float(np.max(ps1)) - ms0 + 1.0)

    dx = np.maximum(0.0, np.maximum(mx0 - px1, px0 - mx1))
    dy = np.maximum(0.0, np.maximum(my0 - py1, py0 - my1))
    d_perp = np.hypot(dx, dy)
    d_ax = np.maximum(0.0, ms0 - ps1)
    ax_disjoint = ms0 >= (ps1 - 1.0e-9)
    perp_disjoint = d_perp > clear_thresh

    # Level-1 exact FP64 2D disk & radial-annulus cull on surviving CAD pairs (> 256 tris)
    rad_mask = (~perp_disjoint) & ((~ax_disjoint) | (d_ax <= clear_thresh + 1.0e-3))
    if len(moving_parts) == 1 and moving_parts[0].n_bvh_tris > 256 and np.any(rad_mask):
        if f_idx is not None and radial_arr is not None and is_cad_arr is not None and m_idx_list is not None:
            cad_local = np.flatnonzero(rad_mask & is_cad_arr[f_idx])
            if cad_local.size > 0:
                m_row_rad = radial_arr[m_idx_list[0]]
                mcx, mcy, mrmin, mrmax = float(m_row_rad[0]), float(m_row_rad[1]), float(m_row_rad[2]), float(m_row_rad[3])
                p_rad = radial_arr[f_idx[cad_local]]
                pcx = p_rad[:, 0]
                pcy = p_rad[:, 1]
                prmin = p_rad[:, 2]
                prmax = p_rad[:, 3]
                idx_np = cad_local
            else:
                idx_np = None
        else:
            if free_parts is None:
                free_parts = [parts_map[n] for n in free_names]
            cand_idx = np.flatnonzero(rad_mask)
            cad_idx = [int(k) for k in cand_idx.tolist() if free_parts[int(k)].n_bvh_tris > 256]
            if cad_idx:
                m0 = moving_parts[0]
                if radial_by_part is None:
                    need_parts = [m0] + [free_parts[k] for k in cad_idx]
                    rad_map = _ensure_parts_radial_bounds(need_parts, canon_key, e1_c, e2_c, u_canon)
                else:
                    rad_map = radial_by_part
                mcx, mcy, mrmin, mrmax = rad_map[m0]
                idx_np = np.array(cad_idx, dtype=np.intp)
                pcx = np.empty(idx_np.size, dtype=np.float64)
                pcy = np.empty(idx_np.size, dtype=np.float64)
                prmin = np.empty(idx_np.size, dtype=np.float64)
                prmax = np.empty(idx_np.size, dtype=np.float64)
                for j, k in enumerate(cad_idx):
                    c_x, c_y, r_mn, r_mx = rad_map[free_parts[k]]
                    pcx[j] = c_x
                    pcy[j] = c_y
                    prmin[j] = r_mn
                    prmax[j] = r_mx
            else:
                idx_np = None

        if idx_np is not None:
            dc = np.hypot(mcx - pcx, mcy - pcy)
            d_disk = np.maximum(0.0, dc - mrmax - prmax)
            rm_from_cp = np.minimum(
                mrmax + dc,
                np.hypot(
                    np.maximum(np.abs(mx0 - pcx), np.abs(mx1 - pcx)),
                    np.maximum(np.abs(my0 - pcy), np.abs(my1 - pcy)),
                ),
            )
            rp_from_cm = np.minimum(
                prmax + dc,
                np.hypot(
                    np.maximum(np.abs(px0[idx_np] - mcx), np.abs(px1[idx_np] - mcx)),
                    np.maximum(np.abs(py0[idx_np] - mcy), np.abs(py1[idx_np] - mcy)),
                ),
            )
            d_hole_p = np.maximum(0.0, prmin - rm_from_cp)
            d_hole_m = np.maximum(0.0, mrmin - rp_from_cm)
            d_m_aabb_to_cp = np.hypot(
                np.maximum(0.0, np.maximum(mx0 - pcx, pcx - mx1)),
                np.maximum(0.0, np.maximum(my0 - pcy, pcy - my1)),
            )
            d_p_aabb_to_cm = np.hypot(
                np.maximum(0.0, np.maximum(px0[idx_np] - mcx, mcx - px1[idx_np])),
                np.maximum(0.0, np.maximum(py0[idx_np] - mcy, mcy - py1[idx_np])),
            )
            d_ext_p = np.maximum(0.0, d_m_aabb_to_cp - prmax)
            d_ext_m = np.maximum(0.0, d_p_aabb_to_cm - mrmax)

            d_perp_rad = np.maximum(
                np.maximum(d_disk, np.maximum(d_hole_p, d_hole_m)),
                np.maximum(d_ext_p, d_ext_m),
            )
            d_perp[idx_np] = np.maximum(d_perp[idx_np], d_perp_rad)
            perp_disjoint = d_perp > clear_thresh

    d_3d_lb = np.hypot(d_perp, d_ax)
    behind_clear = (ax_disjoint & (d_3d_lb > clear_thresh)) if req_clr > 0.0 else ax_disjoint
    culled_mask = behind_clear | perp_disjoint
    culled_min_gap = float(d_3d_lb[culled_mask].min()) if np.any(culled_mask) else float("inf")

    # Only non-axial-disjoint culled pairs with d_3d_lb <= seating_stop + 1e-7 need t=0 overlap check
    need_t0_idx = np.flatnonzero(perp_disjoint & (~ax_disjoint) & (d_3d_lb <= seating_stop + 1.0e-7))
    need_t0_names = [free_names[int(k)] for k in need_t0_idx.tolist()]

    active_free: list[tuple[float, str, float]] = []
    rem_idx = np.flatnonzero(~culled_mask)
    if rem_idx.size > 0:
        pad_enter = max(0.5, req_clr + 0.5)
        ps1_rem = ps1[rem_idx]
        t_enter_rem = np.minimum(eff_travel, np.maximum(seating_stop, ps1_rem - ms0 + pad_enter))
        stop_cull = (t_enter_rem <= seating_stop) & ((ms0 + seating_stop - ps1_rem) > clear_thresh)
        if np.any(stop_cull):
            sc_i = rem_idx[stop_cull]
            g3_stop = np.hypot(d_perp[sc_i], np.maximum(0.0, ms0 + seating_stop - ps1[sc_i]))
            g3_smin = float(g3_stop.min())
            if g3_smin < culled_min_gap:
                culled_min_gap = g3_smin
            for k in sc_i.tolist():
                need_t0_names.append(free_names[int(k)])
        keep_mask = ~stop_cull
        if np.any(keep_mask):
            keep_i = rem_idx[keep_mask]
            keep_t = t_enter_rem[keep_mask]
            keep_dp = d_perp[keep_i]
            for k, dp_v, te_v in zip(keep_i.tolist(), keep_dp.tolist(), keep_t.tolist()):
                active_free.append((float(dp_v), free_names[int(k)], float(te_v)))
            active_free.sort(key=lambda x: (x[0], x[1]))

    return eff_travel, culled_min_gap, need_t0_names, active_free, (mx0, mx1, my0, my1, ms0, ms1), e1_rh, e2_rh


def _clip_poly_2d_halfplane(
    poly: list[tuple[float, float]],
    ax: float,
    ay: float,
    c: float,
) -> list[tuple[float, float]]:
    """Clip 2D convex polygon to half-plane `ax * x + ay * y + c >= 0` (Sutherland-Hodgman)."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    px, py = poly[-1]
    pd = ax * px + ay * py + c
    eps = 1.0e-13
    for cx, cy in poly:
        cd = ax * cx + ay * cy + c
        if cd >= -eps:
            if pd < -eps:
                denom = pd - cd
                if abs(denom) > 1.0e-30:
                    s = pd / denom
                    out.append((px + s * (cx - px), py + s * (cy - py)))
            out.append((cx, cy))
        elif pd >= -eps:
            denom = pd - cd
            if abs(denom) > 1.0e-30:
                s = pd / denom
                out.append((px + s * (cx - px), py + s * (cy - py)))
        px, py, pd = cx, cy, cd
    return out


def _poly_area_and_centroid_2d(
    poly: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """Return `(area, cx, cy)` of a 2D convex polygon (exact fan triangulation)."""
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    x0, y0 = poly[0]
    for i in range(1, n - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        cr = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        a2 += cr
        cx += (x0 + x1 + x2) * cr
        cy += (y0 + y1 + y2) * cr
    area = 0.5 * abs(a2)
    if area <= 1.0e-16 or abs(a2) <= 1.0e-30:
        return 0.0, 0.0, 0.0
    inv = 1.0 / (3.0 * a2)
    return area, cx * inv, cy * inv


def _prep_sliding_tris_2d(
    part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> dict[str, Any]:
    """Project `part` triangles into `(e1, e2, u)` and precompute axial plane equations `z(x, y)`."""
    verts = part.verts_mm
    tris = part.tris
    n_t = int(tris.shape[0])
    wt = bool(part.watertight)
    if n_t == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return {"wt": wt, "n": 0, "nz": z0}
    vol_sign = -1.0 if (wt and float(part.signed_volume_mm3) < 0.0) else 1.0
    out_n = part.tri_normals * vol_sign
    nx = out_n @ e1
    ny = out_n @ e2
    nz = out_n @ u

    px = verts @ e1
    py = verts @ e2
    pz = verts @ u

    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]
    v0x, v1x, v2x = px[i0], px[i1], px[i2]
    v0y, v1y, v2y = py[i0], py[i1], py[i2]
    v0z, v1z, v2z = pz[i0], pz[i1], pz[i2]

    x_lo = np.minimum(v0x, np.minimum(v1x, v2x))
    x_hi = np.maximum(v0x, np.maximum(v1x, v2x))
    y_lo = np.minimum(v0y, np.minimum(v1y, v2y))
    y_hi = np.maximum(v0y, np.maximum(v1y, v2y))
    z_lo = np.minimum(v0z, np.minimum(v1z, v2z))
    z_hi = np.maximum(v0z, np.maximum(v1z, v2z))

    safe_nz = np.where(np.abs(nz) > 1.0e-12, nz, 1.0)
    gx = -nx / safe_nz
    gy = -ny / safe_nz
    gz = (nx * v0x + ny * v0y + nz * v0z) / safe_nz
    area2 = (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x)

    return {
        "wt": wt,
        "n": n_t,
        "nz": nz,
        "v0x": v0x, "v0y": v0y, "v1x": v1x, "v1y": v1y, "v2x": v2x, "v2y": v2y,
        "x_lo": x_lo, "x_hi": x_hi, "y_lo": y_lo, "y_hi": y_hi, "z_lo": z_lo, "z_hi": z_hi,
        "gx": gx, "gy": gy, "gz": gz, "area2": area2,
    }


def _eval_axial_neighbor_z_batch(
    px: np.ndarray,
    py: np.ndarray,
    z_ref: np.ndarray,
    want_below: bool,
    data: dict[str, Any],
    sel_idx: np.ndarray,
    max_cells: int = 1 << 21,
) -> np.ndarray:
    """Nearest axial surface hit strictly below (`want_below=True`) or above `z_ref` at each `(px, py)`; z_ref if none."""
    out = np.array(z_ref, dtype=np.float64, copy=True)
    if sel_idx.size == 0 or px.size == 0:
        return out
    x_lo = data["x_lo"][sel_idx]
    x_hi = data["x_hi"][sel_idx]
    y_lo = data["y_lo"][sel_idx]
    y_hi = data["y_hi"][sel_idx]
    v0x = data["v0x"][sel_idx]
    v0y = data["v0y"][sel_idx]
    v1x = data["v1x"][sel_idx]
    v1y = data["v1y"][sel_idx]
    v2x = data["v2x"][sel_idx]
    v2y = data["v2y"][sel_idx]
    a2 = data["area2"][sel_idx]
    sgn = np.where(a2 >= 0.0, 1.0, -1.0)
    tol = -1.0e-10 * np.abs(a2)
    gx = data["gx"][sel_idx]
    gy = data["gy"][sel_idx]
    gz = data["gz"][sel_idx]
    chunk = max(1, min(512, max_cells // sel_idx.size))  # bounds the (points x tris) masks to ~max_cells
    for c0 in range(0, px.size, chunk):
        qx = px[c0 : c0 + chunk, None]
        qy = py[c0 : c0 + chunk, None]
        qz = z_ref[c0 : c0 + chunk]
        m = (qx >= x_lo - 1.0e-11) & (qx <= x_hi + 1.0e-11) & (qy >= y_lo - 1.0e-11) & (qy <= y_hi + 1.0e-11)
        rows, cols = np.nonzero(m)
        if rows.size == 0:
            continue
        rx = px[c0 + rows]
        ry = py[c0 + rows]
        s0 = (v1x[cols] - v0x[cols]) * (ry - v0y[cols]) - (v1y[cols] - v0y[cols]) * (rx - v0x[cols])
        s1 = (v2x[cols] - v1x[cols]) * (ry - v1y[cols]) - (v2y[cols] - v1y[cols]) * (rx - v1x[cols])
        s2 = (v0x[cols] - v2x[cols]) * (ry - v2y[cols]) - (v0y[cols] - v2y[cols]) * (rx - v2x[cols])
        sg = sgn[cols]
        tl = tol[cols]
        inside = (s0 * sg >= tl) & (s1 * sg >= tl) & (s2 * sg >= tl)
        rows, cols, rx, ry = rows[inside], cols[inside], rx[inside], ry[inside]
        if rows.size == 0:
            continue
        z_vals = gx[cols] * rx + gy[cols] * ry + gz[cols]
        zr = qz[rows]
        if want_below:
            keep = z_vals < zr - 1.0e-11
            best = np.full(qz.size, -np.inf)
            np.maximum.at(best, rows[keep], z_vals[keep])
        else:
            keep = z_vals > zr + 1.0e-11
            best = np.full(qz.size, np.inf)
            np.minimum.at(best, rows[keep], z_vals[keep])
        hit = np.zeros(qz.size, dtype=bool)
        hit[rows[keep]] = True
        out[c0 : c0 + qz.size][hit] = best[hit]
    return out


def _resolve_sliding_probes(
    deferred: list[tuple[Any, ...]],
    wt_m: bool,
    wt_g: bool,
    m_data: dict[str, Any],
    g_data: dict[str, Any],
    m_back_all: np.ndarray,
    g_front_all: np.ndarray,
    reach: float,
) -> list[float]:
    """Evaluate the deferred heuristic event probes of `_analyze_continuous_sliding_events_cpu` in batches."""
    pcx = np.array([d[0] for d in deferred], dtype=np.float64)
    pcy = np.array([d[1] for d in deferred], dtype=np.float64)
    zac = np.array([d[2] for d in deferred], dtype=np.float64)
    zbc = np.array([d[3] for d in deferred], dtype=np.float64)
    a_back = _eval_axial_neighbor_z_batch(pcx, pcy, zac, True, m_data, m_back_all) if wt_m else zac
    d_front = _eval_axial_neighbor_z_batch(pcx, pcy, zbc, False, g_data, g_front_all) if wt_g else zbc
    owner = [i for i, d in enumerate(deferred) for _ in d[4]]
    vin = [v for d in deferred for v in d[4]]
    vx = np.array([v[0] for v in vin], dtype=np.float64)
    vy = np.array([v[1] for v in vin], dtype=np.float64)
    vza = np.array([v[2] for v in vin], dtype=np.float64)
    ab = _eval_axial_neighbor_z_batch(vx, vy, vza, True, m_data, m_back_all) if wt_m else vza
    per_owner: list[list[float]] = [[] for _ in deferred]
    for o, v, abv in zip(owner, vin, ab.tolist()):
        per_owner[o].append(v[3] - abv)
    probes: list[float] = []
    for i, rec in enumerate(deferred):
        px_c, py_c, za_c, zb_c, _v, act_lo, act_hi, b_front_hi, za_min, a_back_lo, t_fb_min, t_fb_max = rec
        a_back_c = float(a_back[i])
        d_front_c = float(d_front[i])
        t_bb_min = zb_c - a_back_c
        t_bb_max = zb_c - a_back_c
        for t_bb_v in per_owner[i]:
            if t_bb_v < t_bb_min:
                t_bb_min = t_bb_v
            if t_bb_v > t_bb_max:
                t_bb_max = t_bb_v
        t_lo_c = max(0.0, zb_c - za_c)
        t_hi_c = min(reach, d_front_c - a_back_c)
        cands = [
            0.5 * (t_lo_c + t_hi_c) if t_hi_c > t_lo_c else 0.5 * (act_lo + act_hi),
            0.5 * (act_lo + act_hi),
            zb_c - a_back_c,
            d_front_c - za_c,
            b_front_hi - za_c,
            b_front_hi - za_min,
            zb_c - a_back_lo,
            t_bb_min,
            t_bb_max,
            t_fb_min,
            t_fb_max,
        ]
        for tc in cands:
            if 0.0 <= tc <= reach:
                probes.append(float(tc))
    return probes


def _find_2d_overlapping_tri_pairs(
    a_ids: np.ndarray,
    b_ids: np.ndarray,
    m_data: dict[str, Any],
    g_data: dict[str, Any],
    ov_x0: float,
    ov_x1: float,
    ov_y0: float,
    ov_y1: float,
    reach: float,
    *,
    filter_bz0_le_az1_reach: bool = True,
) -> tuple[list[int], list[int]]:
    """Return local index lists `(pair_a, pair_b)` of strictly 2D-overlapping triangle pairs."""
    na = int(a_ids.size)
    nb = int(b_ids.size)
    if na == 0 or nb == 0:
        return [], []
    ax0, ax1 = m_data["x_lo"][a_ids], m_data["x_hi"][a_ids]
    ay0, ay1 = m_data["y_lo"][a_ids], m_data["y_hi"][a_ids]
    az0, az1 = m_data["z_lo"][a_ids], m_data["z_hi"][a_ids]
    bx0, bx1 = g_data["x_lo"][b_ids], g_data["x_hi"][b_ids]
    by0, by1 = g_data["y_lo"][b_ids], g_data["y_hi"][b_ids]
    bz0, bz1 = g_data["z_lo"][b_ids], g_data["z_hi"][b_ids]

    if na * nb <= 8192:
        ov2d = (
            (ax0[:, None] < bx1[None, :])
            & (bx0[None, :] < ax1[:, None])
            & (ay0[:, None] < by1[None, :])
            & (by0[None, :] < ay1[:, None])
        )
        if filter_bz0_le_az1_reach:
            ov2d &= bz0[None, :] <= az1[:, None] + reach + 1.0e-9
        else:
            ov2d &= bz1[None, :] >= az0[:, None] - 1.0e-9
        pa_i, pb_i = np.nonzero(ov2d)
        return pa_i.tolist(), pb_i.tolist()

    g_dim = max(4, min(64, int(math.sqrt(max(na, nb)))))
    inv_dx = float(g_dim) / max(ov_x1 - ov_x0, 1.0e-12)
    inv_dy = float(g_dim) / max(ov_y1 - ov_y0, 1.0e-12)
    cells: dict[int, list[int]] = {}
    large_b: list[int] = []
    for j in range(nb):
        ix0 = max(0, min(g_dim - 1, int((float(bx0[j]) - ov_x0) * inv_dx)))
        ix1 = max(0, min(g_dim - 1, int((float(bx1[j]) - ov_x0) * inv_dx)))
        iy0 = max(0, min(g_dim - 1, int((float(by0[j]) - ov_y0) * inv_dy)))
        iy1 = max(0, min(g_dim - 1, int((float(by1[j]) - ov_y0) * inv_dy)))
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 64:
            large_b.append(j)
        else:
            for gx_c in range(ix0, ix1 + 1):
                base = gx_c * g_dim
                for gy_c in range(iy0, iy1 + 1):
                    cells.setdefault(base + gy_c, []).append(j)
    pair_a_list: list[int] = []
    pair_b_list: list[int] = []
    for i in range(na):
        ix0 = max(0, min(g_dim - 1, int((float(ax0[i]) - ov_x0) * inv_dx)))
        ix1 = max(0, min(g_dim - 1, int((float(ax1[i]) - ov_x0) * inv_dx)))
        iy0 = max(0, min(g_dim - 1, int((float(ay0[i]) - ov_y0) * inv_dy)))
        iy1 = max(0, min(g_dim - 1, int((float(ay1[i]) - ov_y0) * inv_dy)))
        seen_j: set[int] = set()
        ax0_i, ax1_i = float(ax0[i]), float(ax1[i])
        ay0_i, ay1_i = float(ay0[i]), float(ay1[i])
        az0_m = float(az0[i]) - 1.0e-9
        az1_reach = float(az1[i]) + reach + 1.0e-9
        for j in large_b:
            if (
                ax0_i < float(bx1[j])
                and float(bx0[j]) < ax1_i
                and ay0_i < float(by1[j])
                and float(by0[j]) < ay1_i
                and (float(bz0[j]) <= az1_reach if filter_bz0_le_az1_reach else float(bz1[j]) >= az0_m)
            ):
                pair_a_list.append(i)
                pair_b_list.append(j)
        for gx_c in range(ix0, ix1 + 1):
            base = gx_c * g_dim
            for gy_c in range(iy0, iy1 + 1):
                bucket = cells.get(base + gy_c)
                if not bucket:
                    continue
                for j in bucket:
                    if j in seen_j:
                        continue
                    seen_j.add(j)
                    if (
                        ax0_i < float(bx1[j])
                        and float(bx0[j]) < ax1_i
                        and ay0_i < float(by1[j])
                        and float(by0[j]) < ay1_i
                        and (float(bz0[j]) <= az1_reach if filter_bz0_le_az1_reach else float(bz1[j]) >= az0_m)
                    ):
                        pair_a_list.append(i)
                        pair_b_list.append(j)
    return pair_a_list, pair_b_list


def _clip_tri_pair_2d(
    ia: int, ib: int, m_data: dict[str, Any], g_data: dict[str, Any]
) -> list[tuple[float, float]]:
    poly: list[tuple[float, float]] = [
        (float(m_data["v0x"][ia]), float(m_data["v0y"][ia])),
        (float(m_data["v1x"][ia]), float(m_data["v1y"][ia])),
        (float(m_data["v2x"][ia]), float(m_data["v2y"][ia])),
    ]
    b0 = (float(g_data["v0x"][ib]), float(g_data["v0y"][ib]))
    b1 = (float(g_data["v1x"][ib]), float(g_data["v1y"][ib]))
    b2 = (float(g_data["v2x"][ib]), float(g_data["v2y"][ib]))
    if float(g_data["area2"][ib]) < 0.0:
        b1, b2 = b2, b1
    for ep0, ep1 in ((b0, b1), (b1, b2), (b2, b0)):
        hx = -(ep1[1] - ep0[1])
        hy = ep1[0] - ep0[0]
        hc = -(hx * ep0[0] + hy * ep0[1])
        poly = _clip_poly_2d_halfplane(poly, hx, hy, hc)
        if len(poly) < 3:
            return []
    return poly


def _tri_overlaps_poly_2d_conservative(
    poly: list[tuple[float, float]],
    v0x: float,
    v0y: float,
    v1x: float,
    v1y: float,
    v2x: float,
    v2y: float,
    area2: float,
    tol: float,
) -> bool:
    """Conservative 2D convex-polygon vs triangle SAT overlap check (zero false negatives)."""
    n_p = len(poly)
    if n_p < 3:
        return False
    # Ensure poly is CCW for outward edge normals (dy, -dx)
    p0x, p0y = poly[0]
    p_a2 = 0.0
    for i in range(1, n_p - 1):
        p_a2 += (poly[i][0] - p0x) * (poly[i + 1][1] - p0y) - (poly[i][1] - p0y) * (poly[i + 1][0] - p0x)
    if abs(p_a2) <= 1.0e-18:
        return True
    pts_p = poly if p_a2 > 0.0 else list(reversed(poly))

    # Test poly's outward edge normals against the 3 triangle vertices
    for i in range(n_p):
        ex0, ey0 = pts_p[i]
        ex1, ey1 = pts_p[(i + 1) % n_p]
        dx = ex1 - ex0
        dy = ey1 - ey0
        elen = math.hypot(dx, dy)
        if elen <= 1.0e-15:
            continue
        thr = tol * elen
        if (
            dy * (v0x - ex0) - dx * (v0y - ey0) > thr
            and dy * (v1x - ex0) - dx * (v1y - ey0) > thr
            and dy * (v2x - ex0) - dx * (v2y - ey0) > thr
        ):
            return False

    # Degenerate triangle: cannot certify separation using its normals
    if abs(area2) <= 1.0e-18:
        return True
    if area2 < 0.0:
        v1x, v1y, v2x, v2y = v2x, v2y, v1x, v1y
    for (ex0, ey0), (ex1, ey1) in (
        ((v0x, v0y), (v1x, v1y)),
        ((v1x, v1y), (v2x, v2y)),
        ((v2x, v2y), (v0x, v0y)),
    ):
        dx = ex1 - ex0
        dy = ey1 - ey0
        elen = math.hypot(dx, dy)
        if elen <= 1.0e-15:
            continue
        thr = tol * elen
        all_out = True
        for px, py in pts_p:
            if dy * (px - ex0) - dx * (py - ey0) <= thr:
                all_out = False
                break
        if all_out:
            return False
    return True


def _max_z_hi_over_poly_2d(
    poly: list[tuple[float, float]],
    px0: float,
    px1: float,
    py0: float,
    py1: float,
    z_floor: float,
    data: dict[str, Any],
    sorted_desc_ids: np.ndarray,
    x_lo_s: np.ndarray,
    x_hi_s: np.ndarray,
    y_lo_s: np.ndarray,
    y_hi_s: np.ndarray,
    z_hi_s: np.ndarray,
    fallback_z: float,
    tol_2d: float,
) -> float:
    """Exact conservative upper bound on `z` over all faces in `sorted_desc_ids` overlapping `poly` in 2D."""
    if sorted_desc_ids.size == 0:
        return fallback_z
    m = (
        (x_hi_s >= px0 - tol_2d)
        & (x_lo_s <= px1 + tol_2d)
        & (y_hi_s >= py0 - tol_2d)
        & (y_lo_s <= py1 + tol_2d)
        & (z_hi_s >= z_floor - 1.0e-11)
    )
    if not np.any(m):
        return fallback_z
    v0x, v0y = data["v0x"], data["v0y"]
    v1x, v1y = data["v1x"], data["v1y"]
    v2x, v2y = data["v2x"], data["v2y"]
    area2 = data["area2"]
    for loc_i in np.flatnonzero(m).tolist():
        tid = int(sorted_desc_ids[loc_i])
        if _tri_overlaps_poly_2d_conservative(
            poly,
            float(v0x[tid]),
            float(v0y[tid]),
            float(v1x[tid]),
            float(v1y[tid]),
            float(v2x[tid]),
            float(v2y[tid]),
            float(area2[tid]),
            tol_2d,
        ):
            return float(z_hi_s[loc_i])
    return fallback_z


def _min_z_lo_over_poly_2d(
    poly: list[tuple[float, float]],
    px0: float,
    px1: float,
    py0: float,
    py1: float,
    z_ceil: float,
    data: dict[str, Any],
    sorted_asc_ids: np.ndarray,
    x_lo_s: np.ndarray,
    x_hi_s: np.ndarray,
    y_lo_s: np.ndarray,
    y_hi_s: np.ndarray,
    z_lo_s: np.ndarray,
    fallback_z: float,
    tol_2d: float,
) -> float:
    """Exact conservative lower bound on `z` over all faces in `sorted_asc_ids` overlapping `poly` in 2D."""
    if sorted_asc_ids.size == 0:
        return fallback_z
    m = (
        (x_hi_s >= px0 - tol_2d)
        & (x_lo_s <= px1 + tol_2d)
        & (y_hi_s >= py0 - tol_2d)
        & (y_lo_s <= py1 + tol_2d)
        & (z_lo_s <= z_ceil + 1.0e-11)
    )
    if not np.any(m):
        return fallback_z
    v0x, v0y = data["v0x"], data["v0y"]
    v1x, v1y = data["v1x"], data["v1y"]
    v2x, v2y = data["v2x"], data["v2y"]
    area2 = data["area2"]
    for loc_i in np.flatnonzero(m).tolist():
        tid = int(sorted_asc_ids[loc_i])
        if _tri_overlaps_poly_2d_conservative(
            poly,
            float(v0x[tid]),
            float(v0y[tid]),
            float(v1x[tid]),
            float(v1y[tid]),
            float(v2x[tid]),
            float(v2y[tid]),
            float(area2[tid]),
            tol_2d,
        ):
            return float(z_lo_s[loc_i])
    return fallback_z


def _analyze_continuous_sliding_events_cpu(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    reach: float,
) -> tuple[
    list[float],
    list[tuple[float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
]:
    """Continuous FP64 sliding-guide event finder + sound Reynolds-transport Lipschitz bounds.

    Returns ``(probes, active_intervals, up_terms, dn_terms)`` where:
    - ``probes`` contains exact critical vertex/face-coincidence and midpoint times in ``[0, reach]``.
    - ``active_intervals`` contains merged disjoint intervals in ``[0, reach]`` where volume overlap > 0
      is geometrically possible (derived conservatively over all 2D-overlapping face extents without
      truncating via sampled opposing-face estimates).
    - ``up_terms`` / ``dn_terms`` contain ``(t_lo, t_hi, area_2d)`` tuples bounding ``+V'(t)`` and ``-V'(t)``
      via Reynolds transport across every active ``(A_front, B_back)`` and ``(A_back, B_front)`` pair.
    """
    if reach <= 0.0 or guide_part.n_tris == 0:
        return [], [], [], []

    g_data = _prep_sliding_tris_2d(guide_part, u, e1, e2)
    wt_g = bool(g_data["wt"])
    g_nz = g_data["nz"]
    g_back_all = np.flatnonzero(g_nz < -1.0e-7) if wt_g else np.flatnonzero(np.abs(g_nz) > 1.0e-7)
    if g_back_all.size == 0:
        return [], [], [], []
    g_front_all = np.flatnonzero(g_nz > 1.0e-7) if wt_g else np.zeros(0, dtype=np.int32)
    g_z_global_min = float(g_data["z_lo"].min())
    g_z_global_max = float(g_data["z_hi"].max())

    # Pre-sort guide opposing faces by axial extent for O(1)-break conservative 2D overlap queries
    if g_front_all.size > 0:
        gf_desc = g_front_all[np.argsort(-g_data["z_hi"][g_front_all])]
        gf_desc_x0 = g_data["x_lo"][gf_desc]
        gf_desc_x1 = g_data["x_hi"][gf_desc]
        gf_desc_y0 = g_data["y_lo"][gf_desc]
        gf_desc_y1 = g_data["y_hi"][gf_desc]
        gf_desc_z1 = g_data["z_hi"][gf_desc]
    else:
        gf_desc = np.zeros(0, dtype=np.int32)
        gf_desc_x0 = gf_desc_x1 = gf_desc_y0 = gf_desc_y1 = gf_desc_z1 = np.zeros(0, dtype=np.float64)

    gb_asc = g_back_all[np.argsort(g_data["z_lo"][g_back_all])]
    gb_asc_x0 = g_data["x_lo"][gb_asc]
    gb_asc_x1 = g_data["x_hi"][gb_asc]
    gb_asc_y0 = g_data["y_lo"][gb_asc]
    gb_asc_y1 = g_data["y_hi"][gb_asc]
    gb_asc_z0 = g_data["z_lo"][gb_asc]

    raw_active: list[tuple[float, float]] = []
    up_terms: list[tuple[float, float, float]] = []
    dn_terms: list[tuple[float, float, float]] = []
    raw_probes: list[float] = []

    for m_part in moving_parts:
        if m_part.n_tris == 0:
            continue
        m_data = _prep_sliding_tris_2d(m_part, u, e1, e2)
        wt_m = bool(m_data["wt"])
        m_nz = m_data["nz"]
        m_front_all = np.flatnonzero(m_nz > 1.0e-7) if wt_m else np.flatnonzero(np.abs(m_nz) > 1.0e-7)
        if m_front_all.size == 0:
            continue
        m_back_all = np.flatnonzero(m_nz < -1.0e-7) if wt_m else np.zeros(0, dtype=np.int32)
        m_z_global_min = float(m_data["z_lo"].min())
        both_wt_pair = wt_m and wt_g
        tol_2d = 1.0e-10 * max(1.0, float(m_part.diag_mm), float(guide_part.diag_mm))

        if m_back_all.size > 0:
            mb_asc = m_back_all[np.argsort(m_data["z_lo"][m_back_all])]
            mb_asc_x0 = m_data["x_lo"][mb_asc]
            mb_asc_x1 = m_data["x_hi"][mb_asc]
            mb_asc_y0 = m_data["y_lo"][mb_asc]
            mb_asc_y1 = m_data["y_hi"][mb_asc]
            mb_asc_z0 = m_data["z_lo"][mb_asc]
        else:
            mb_asc = np.zeros(0, dtype=np.int32)
            mb_asc_x0 = mb_asc_x1 = mb_asc_y0 = mb_asc_y1 = mb_asc_z0 = np.zeros(0, dtype=np.float64)

        # 1) (m_front, g_back) pairs: entry events, conservative active intervals, and +V'(t) Lipschitz terms
        mx_lo, mx_hi = m_data["x_lo"][m_front_all], m_data["x_hi"][m_front_all]
        my_lo, my_hi = m_data["y_lo"][m_front_all], m_data["y_hi"][m_front_all]
        mz_hi = m_data["z_hi"][m_front_all]

        gx_lo, gx_hi = g_data["x_lo"][g_back_all], g_data["x_hi"][g_back_all]
        gy_lo, gy_hi = g_data["y_lo"][g_back_all], g_data["y_hi"][g_back_all]
        gz_lo = g_data["z_lo"][g_back_all]

        ov_x0 = max(float(mx_lo.min()), float(gx_lo.min()))
        ov_x1 = min(float(mx_hi.max()), float(gx_hi.max()))
        ov_y0 = max(float(my_lo.min()), float(gy_lo.min()))
        ov_y1 = min(float(my_hi.max()), float(gy_hi.max()))
        if ov_x1 <= ov_x0 or ov_y1 <= ov_y0:
            continue

        m_keep = (
            (mx_hi > ov_x0)
            & (mx_lo < ov_x1)
            & (my_hi > ov_y0)
            & (my_lo < ov_y1)
            & (mz_hi + reach >= float(gz_lo.min()) - 1.0e-9)
        )
        g_keep = (
            (gx_hi > ov_x0)
            & (gx_lo < ov_x1)
            & (gy_hi > ov_y0)
            & (gy_lo < ov_y1)
            & (gz_lo <= float(mz_hi.max()) + reach + 1.0e-9)
        )
        if not np.any(m_keep) or not np.any(g_keep):
            continue

        a_ids = m_front_all[m_keep]
        b_ids = g_back_all[g_keep]
        pair_a_list, pair_b_list = _find_2d_overlapping_tri_pairs(
            a_ids, b_ids, m_data, g_data, ov_x0, ov_x1, ov_y0, ov_y1, reach, filter_bz0_le_az1_reach=True
        )
        if not pair_a_list:
            continue

        mgx, mgy, mgz = m_data["gx"], m_data["gy"], m_data["gz"]
        ggx, ggy, ggz = g_data["gx"], g_data["gy"], g_data["gz"]

        deferred: list[tuple[Any, ...]] = []
        for loc_a, loc_b in zip(pair_a_list, pair_b_list):
            ia = int(a_ids[loc_a])
            ib = int(b_ids[loc_b])
            poly = _clip_tri_pair_2d(ia, ib, m_data, g_data)
            if len(poly) < 3:
                continue

            dx_t = float(ggx[ib] - mgx[ia])
            dy_t = float(ggy[ib] - mgy[ia])
            dc_t = float(ggz[ib] - mgz[ia])
            poly_le = _clip_poly_2d_halfplane(poly, -dx_t, -dy_t, reach - dc_t)
            area_le, px_le, py_le = _poly_area_and_centroid_2d(poly_le)
            if area_le <= 1.0e-14:
                continue

            poly_pos = _clip_poly_2d_halfplane(poly_le, dx_t, dy_t, dc_t)
            area_pos, px_pos, py_pos = _poly_area_and_centroid_2d(poly_pos)
            px_c, py_c = (px_pos, py_pos) if area_pos > 1.0e-14 else (px_le, py_le)

            za_c = float(mgx[ia]) * px_c + float(mgy[ia]) * py_c + float(mgz[ia])
            zb_c = float(ggx[ib]) * px_c + float(ggy[ib]) * py_c + float(ggz[ib])

            # Exact affine extrema of z_a, z_b, and (z_b - z_a) over all vertices of poly_le
            px0_p = float("inf")
            px1_p = -float("inf")
            py0_p = float("inf")
            py1_p = -float("inf")
            za_min = float("inf")
            za_max = -float("inf")
            zb_min = float("inf")
            zb_max = -float("inf")
            t_fb_min = float("inf")
            t_fb_max = -float("inf")
            for vx, vy in poly_le:
                if vx < px0_p:
                    px0_p = vx
                if vx > px1_p:
                    px1_p = vx
                if vy < py0_p:
                    py0_p = vy
                if vy > py1_p:
                    py1_p = vy
                za_v = float(mgx[ia]) * vx + float(mgy[ia]) * vy + float(mgz[ia])
                zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                if za_v < za_min:
                    za_min = za_v
                if za_v > za_max:
                    za_max = za_v
                if zb_v < zb_min:
                    zb_min = zb_v
                if zb_v > zb_max:
                    zb_max = zb_v
                t_fb_v = zb_v - za_v
                if t_fb_v < t_fb_min:
                    t_fb_min = t_fb_v
                if t_fb_v > t_fb_max:
                    t_fb_max = t_fb_v

            # Sound conservative opposing-face axial extents across the ENTIRE 2D footprint of poly_le
            # (never truncated by sampling vertices/centroid, so interior far-side bosses are never missed)
            if wt_g:
                b_front_hi = _max_z_hi_over_poly_2d(
                    poly_le,
                    px0_p,
                    px1_p,
                    py0_p,
                    py1_p,
                    zb_min,
                    g_data,
                    gf_desc,
                    gf_desc_x0,
                    gf_desc_x1,
                    gf_desc_y0,
                    gf_desc_y1,
                    gf_desc_z1,
                    g_z_global_max,
                    tol_2d,
                )
            else:
                b_front_hi = zb_max
            if wt_m:
                a_back_lo = _min_z_lo_over_poly_2d(
                    poly_le,
                    px0_p,
                    px1_p,
                    py0_p,
                    py1_p,
                    za_max,
                    m_data,
                    mb_asc,
                    mb_asc_x0,
                    mb_asc_x1,
                    mb_asc_y0,
                    mb_asc_y1,
                    mb_asc_z0,
                    m_z_global_min,
                    tol_2d,
                )
            else:
                a_back_lo = za_min

            act_lo = max(0.0, t_fb_min)
            act_hi = min(reach, b_front_hi - a_back_lo)
            if act_hi > act_lo + 1.0e-11:
                raw_active.append((act_lo, act_hi))
                up_lo = max(0.0, t_fb_min)
                up_hi = min(reach, b_front_hi - za_min)
                if up_hi > up_lo - 1.0e-12:
                    up_terms.append((up_lo, up_hi, float(area_le)))

                # Heuristic exact event probes (centroid/vertex crossings + opposing-extent coincidences);
                # continuous soundness is guaranteed independently by the conservative active_ivs + B&B certifier.
                verts_in = []
                for vx, vy in poly_le:
                    vx_in = vx + 1.0e-7 * (px_le - vx)
                    vy_in = vy + 1.0e-7 * (py_le - vy)
                    za_in = float(mgx[ia]) * vx_in + float(mgy[ia]) * vy_in + float(mgz[ia])
                    zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                    verts_in.append((vx_in, vy_in, za_in, zb_v))
                deferred.append(
                    (
                        px_c, py_c, za_c, zb_c, verts_in,
                        act_lo, act_hi, b_front_hi, za_min, a_back_lo, t_fb_min, t_fb_max,
                    )
                )
            elif (not both_wt_pair) and (0.0 <= zb_c - za_c <= reach):
                raw_probes.append(float(zb_c - za_c))

        if deferred:
            raw_probes.extend(
                _resolve_sliding_probes(deferred, wt_m, wt_g, m_data, g_data, m_back_all, g_front_all, reach)
            )

        # 2) (m_back, g_front) pairs: -V'(t) Lipschitz terms + union into active intervals
        if both_wt_pair and m_back_all.size > 0 and g_front_all.size > 0:
            mbx_lo, mbx_hi = m_data["x_lo"][m_back_all], m_data["x_hi"][m_back_all]
            mby_lo, mby_hi = m_data["y_lo"][m_back_all], m_data["y_hi"][m_back_all]
            mbz_lo, mbz_hi = m_data["z_lo"][m_back_all], m_data["z_hi"][m_back_all]

            gfx_lo, gfx_hi = g_data["x_lo"][g_front_all], g_data["x_hi"][g_front_all]
            gfy_lo, gfy_hi = g_data["y_lo"][g_front_all], g_data["y_hi"][g_front_all]
            gfz_hi = g_data["z_hi"][g_front_all]

            dx0 = max(float(mbx_lo.min()), float(gfx_lo.min()))
            dx1 = min(float(mbx_hi.max()), float(gfx_hi.max()))
            dy0 = max(float(mby_lo.min()), float(gfy_lo.min()))
            dy1 = min(float(mby_hi.max()), float(gfy_hi.max()))
            if dx1 > dx0 and dy1 > dy0:
                mb_keep = (
                    (mbx_hi > dx0)
                    & (mbx_lo < dx1)
                    & (mby_hi > dy0)
                    & (mby_lo < dy1)
                    & (mbz_lo <= float(gfz_hi.max()) + 1.0e-9)
                    & (mbz_hi + reach >= g_z_global_min - 1.0e-9)
                )
                gf_keep = (
                    (gfx_hi > dx0)
                    & (gfx_lo < dx1)
                    & (gfy_hi > dy0)
                    & (gfy_lo < dy1)
                    & (gfz_hi >= float(mbz_lo.min()) - 1.0e-9)
                )
                if np.any(mb_keep) and np.any(gf_keep):
                    ba_ids = m_back_all[mb_keep]
                    fb_ids = g_front_all[gf_keep]
                    pa_dn, pb_dn = _find_2d_overlapping_tri_pairs(
                        ba_ids, fb_ids, m_data, g_data, dx0, dx1, dy0, dy1, reach, filter_bz0_le_az1_reach=False
                    )
                    for loc_a, loc_b in zip(pa_dn, pb_dn):
                        ia = int(ba_ids[loc_a])
                        ib = int(fb_ids[loc_b])
                        poly_dn = _clip_tri_pair_2d(ia, ib, m_data, g_data)
                        if len(poly_dn) < 3:
                            continue
                        # Only points with z_g_front - z_m_back >= 0 can exit at t >= 0
                        dx_d = float(ggx[ib] - mgx[ia])
                        dy_d = float(ggy[ib] - mgy[ia])
                        dc_d = float(ggz[ib] - mgz[ia])
                        poly_dn = _clip_poly_2d_halfplane(poly_dn, dx_d, dy_d, dc_d)
                        area_dn, _, _ = _poly_area_and_centroid_2d(poly_dn)
                        if area_dn <= 1.0e-14:
                            continue
                        px0_d = float("inf")
                        px1_d = -float("inf")
                        py0_d = float("inf")
                        py1_d = -float("inf")
                        za_max_d = -float("inf")
                        zb_max_d = -float("inf")
                        t_dn_hi = -float("inf")
                        for vx, vy in poly_dn:
                            if vx < px0_d:
                                px0_d = vx
                            if vx > px1_d:
                                px1_d = vx
                            if vy < py0_d:
                                py0_d = vy
                            if vy > py1_d:
                                py1_d = vy
                            za_v = float(mgx[ia]) * vx + float(mgy[ia]) * vy + float(mgz[ia])
                            zb_v = float(ggx[ib]) * vx + float(ggy[ib]) * vy + float(ggz[ib])
                            if za_v > za_max_d:
                                za_max_d = za_v
                            if zb_v > zb_max_d:
                                zb_max_d = zb_v
                            hi_v = zb_v - za_v
                            if hi_v > t_dn_hi:
                                t_dn_hi = hi_v
                        b_back_lo = _min_z_lo_over_poly_2d(
                            poly_dn,
                            px0_d,
                            px1_d,
                            py0_d,
                            py1_d,
                            zb_max_d,
                            g_data,
                            gb_asc,
                            gb_asc_x0,
                            gb_asc_x1,
                            gb_asc_y0,
                            gb_asc_y1,
                            gb_asc_z0,
                            g_z_global_min,
                            tol_2d,
                        )
                        d_lo = max(0.0, b_back_lo - za_max_d)
                        d_hi = min(reach, t_dn_hi)
                        if d_hi > d_lo - 1.0e-12:
                            dn_terms.append((d_lo, d_hi, float(area_dn)))
                            if d_hi > d_lo + 1.0e-11:
                                raw_active.append((d_lo, d_hi))
                                for tc in (d_lo, 0.5 * (d_lo + d_hi), d_hi):
                                    if 0.0 <= tc <= reach:
                                        raw_probes.append(float(tc))

    # Merge overlapping active intervals into sorted disjoint maximal intervals
    active_intervals: list[tuple[float, float]] = []
    if raw_active:
        raw_active.sort()
        cur_lo, cur_hi = raw_active[0]
        for lo_i, hi_i in raw_active[1:]:
            if lo_i <= cur_hi + 1.0e-9:
                if hi_i > cur_hi:
                    cur_hi = hi_i
            else:
                active_intervals.append((cur_lo, cur_hi))
                cur_lo, cur_hi = lo_i, hi_i
        active_intervals.append((cur_lo, cur_hi))

    # Deduplicate exact critical event probes (keeping all distinct face/vertex events)
    probes: list[float] = []
    if raw_probes:
        raw_probes.sort()
        last_pt = -1.0
        for tp in raw_probes:
            if tp - last_pt > 1.0e-7:
                probes.append(tp)
                last_pt = tp
        if len(probes) > 512:
            # Preserve exact endpoints + evenly distributed critical events; branch-and-bound certifies gaps
            idx_keep = np.unique(np.linspace(0, len(probes) - 1, 512, dtype=np.int32))
            probes = [probes[int(k)] for k in idx_keep]
    return probes, active_intervals, up_terms, dn_terms


def _find_continuous_sliding_events_cpu(
    moving_parts: list[GpuBvhPart],
    guide_part: GpuBvhPart,
    u: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    reach: float,
) -> list[float]:
    """Exact FP64 continuous event finder for sliding-guide interference along `+t * u` on `[0, reach]`.

    Eliminates discrete-step tunneling through arbitrarily thin retaining lips or localized flanges
    while generating zero event probes for flush tangential sliding walls (`|n · u| == 0`).
    """
    probes, _, _, _ = _analyze_continuous_sliding_events_cpu(
        moving_parts, guide_part, u, e1, e2, reach
    )
    return probes


def _check_flush_seat_lift(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    u: np.ndarray,
    end_t: float,
    min_clearance_mm: float,
    max_evaluations: int,
) -> tuple[bool, float, int]:
    """Return `(is_valid_flush_seat, lift_gap_mm, extra_evals)` for a part seated flush at t=0.

    When `min_clearance_mm > 0` and a part starts in flush contact with its seat at `t = 0`
    (`d(0) <= 1e-5`), cleanly lifts off along `u` without physical collision across `(0, min_clearance_mm]`,
    and achieves `d(min_clearance_mm) >= min_clearance_mm`, treat the `[0, min_clearance_mm]`
    lift-off as a valid seating window (still subject to the `t = 0` exact overlap check).
    """
    req = float(min_clearance_mm)
    if req <= 0.0 or end_t > req + max(1.0e-5, 1.0e-4 * req):
        return False, 0.0, 0
    zero_off = np.zeros(3, dtype=np.float64)
    d0 = float("inf")
    for m in moving_parts:
        r0 = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=zero_off,
            check_penetration=False,
            max_dist_mm=1.0e-4,
            exact=True,
        )
        if r0.min_distance_mm < d0:
            d0 = r0.min_distance_mm
    if d0 > 1.0e-5:
        return False, 0.0, 1

    off_req = u * req
    d_req = float("inf")
    for m in moving_parts:
        r_req = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=off_req,
            check_penetration=False,
            max_dist_mm=d_req if math.isfinite(d_req) else None,
            exact=True,
        )
        if r_req.min_distance_mm < d_req:
            d_req = r_req.min_distance_mm
    if d_req < req - 1.0e-6:
        return False, d_req, 2

    col_state, _, col_gap, col_ev = _advance_free_part_gpu(
        moving_parts,
        placed_part,
        u,
        max(1.0e-5, req),
        1.0e-5,
        1.0e-6,
        min(max_evaluations, 2000),
        seating_window_mm=1.0e-6,
    )
    if col_state != "clear":
        return False, col_gap, 2 + col_ev
    return True, d_req, 2 + col_ev


def _exact_gap_at_t(
    moving_parts: list[GpuBvhPart],
    placed_part: GpuBvhPart,
    u: np.ndarray,
    t_val: float,
    max_dist_mm: float | None = None,
) -> float:
    off_v = u * float(t_val)
    best = float("inf") if max_dist_mm is None else float(max_dist_mm)
    for m in moving_parts:
        r = _pair_distance_gpu_impl(
            m,
            placed_part,
            offset_a=off_v,
            check_penetration=False,
            max_dist_mm=best if math.isfinite(best) else None,
            exact=True,
        )
        if r.min_distance_mm < best:
            best = r.min_distance_mm
    return best


def _finish_step_post_free(
    *,
    t0: float,
    moving_t: tuple[str, ...],
    placed_t: tuple[str, ...],
    out_tuple: tuple[float, float, float],
    u: np.ndarray,
    e1_rh: np.ndarray,
    e2_rh: np.ndarray,
    moving_parts: list[GpuBvhPart],
    free_names: list[str],
    guides: list[str],
    parts_map: Mapping[str, GpuBvhPart],
    m_bounds: tuple[float, float, float, float, float, float],
    eff_travel: float,
    travel_mm: float,
    allowance: float,
    min_clearance_mm: float,
    sliding_step_mm: float | None,
    max_evaluations: int,
    overlap_tol_mm3: float,
    chord_penetration_guard: bool,
    active_dev: str,
    total_evals: int,
    gpu_evals: int,
    overall_min_gap: float,
    worst_fail: tuple[str, str, float, float] | None,
    need_t0_names: list[str],
) -> SequenceStepResult:
    """Shared post-swept finalization: failure formatting, t=0 overlap check, and sliding guides."""
    if worst_fail is not None:
        bname, state, fail_t, gap = worst_fail
        if state == "stopped":
            collided = gap <= 1.0e-5
            if (not collided) and min_clearance_mm > 0.0 and bname in parts_map:
                # Distinguish true physical collision (d <= 1e-5) on [1e-5, fail_t] from pure clearance violation
                col_state, col_t, col_gap, col_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[bname],
                    u,
                    max(1.0e-5, float(fail_t)),
                    1.0e-5,
                    1.0e-6,
                    min(max_evaluations, 2000),
                    seating_window_mm=1.0e-6,
                )
                total_evals += col_ev
                if active_dev != "numpy" and col_ev > 0:
                    gpu_evals += col_ev
                if col_state == "stopped" and col_gap <= 1.0e-5:
                    collided = True
                    fail_t = col_t
                    gap = col_gap
                else:
                    # Keep reported (gap, fail_t) strictly consistent: gap must equal the
                    # exact distance at fail_t across CPU, NumPy, and CUDA backends.
                    b_part = parts_map[bname]
                    t_hi_chk = max(0.0, float(fail_t))
                    t_col_chk = max(0.0, min(float(col_t), t_hi_chk))
                    d_hi_chk = _exact_gap_at_t(moving_parts, b_part, u, t_hi_chk)
                    best_t, best_d = t_hi_chk, d_hi_chk
                    for t_cand in (t_col_chk, 0.0):
                        if abs(t_cand - best_t) <= 1.0e-12:
                            continue
                        d_cand = _exact_gap_at_t(moving_parts, b_part, u, t_cand)
                        if d_cand < best_d - 1.0e-9:
                            best_t, best_d = t_cand, d_cand
                    if col_gap < best_d - 1.0e-5 and t_hi_chk > 1.0e-9:
                        # Minimum gap occurred strictly inside (0, t_hi_chk); refine deterministically
                        lo_s, hi_s = 0.0, t_hi_chk
                        for n_pts in (33, 17, 17):
                            ts_grid = np.linspace(lo_s, hi_s, n_pts, dtype=np.float64)
                            for tv in ts_grid.tolist():
                                dv = _exact_gap_at_t(moving_parts, b_part, u, tv, max_dist_mm=best_d + 1.0e-4)
                                if dv < best_d - 1.0e-9 or (abs(dv - best_d) <= 1.0e-9 and tv > best_t):
                                    best_t, best_d = tv, dv
                            step_g = (hi_s - lo_s) / float(max(1, n_pts - 1))
                            lo_s = max(0.0, best_t - step_g)
                            hi_s = min(t_hi_chk, best_t + step_g)
                            if (hi_s - lo_s) <= 1.0e-6:
                                break
                    fail_t = best_t
                    gap = best_d
            reason = "blocked" if collided else "clearance"
            note = (
                f"stopped by {bname} at {fail_t:.4f} mm from final position"
                if collided
                else f"gap to {bname} is {gap:.4f} mm at {fail_t:.4f} mm (< {min_clearance_mm:g} mm)"
            )
        else:
            reason = "unresolved"
            note = f"not certified within {max_evaluations} evaluations against {bname} (at {fail_t:.4f} mm)"
        return SequenceStepResult(
            passed=False,
            status="fail",
            reason=reason,
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=bname,
            min_gap_mm=gap,
            failure_t_mm=fail_t,
            certified_travel_mm=0.0,
            n_evals=total_evals,
            gpu_evals=gpu_evals,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=note,
        )

    has_m3d = _manifold3d_available()
    final_overlaps: dict[str, float] = dict.fromkeys(free_names, 0.0)
    if need_t0_names:
        zero_off = np.zeros(3, dtype=np.float64)
        for pname in need_t0_names:
            p_placed = parts_map[pname]
            vol = 0.0
            pen_fail_no_m3d = False
            pen_depth_no_m3d = 0.0
            for m in moving_parts:
                pd0 = _pair_distance_gpu_impl(
                    m,
                    p_placed,
                    offset_a=zero_off,
                    check_penetration=True,
                    max_dist_mm=1.0e-4,
                    exact=True,
                )
                both_wt_0 = bool(m.watertight) and bool(p_placed.watertight)
                min_ov_0 = float(
                    np.min(
                        np.minimum(m.aabb_max_mm, p_placed.aabb_max_mm)
                        - np.maximum(m.aabb_min_mm, p_placed.aabb_min_mm)
                    )
                )
                is_bvh_pen_0 = (pd0.max_penetration_mm > 0.0) or pd0.has_strict_crossing
                shallow_0 = (
                    both_wt_0
                    and (min_ov_0 > 0.0)
                    and (pd0.min_distance_mm <= 1.0e-9)
                )
                if not (is_bvh_pen_0 or shallow_0):
                    continue
                if has_m3d and both_wt_0:
                    ov0 = overlap_volume_mm3(m, p_placed)
                    if not math.isfinite(ov0):
                        pen_fail_no_m3d = True
                        pen_depth_no_m3d = max(pen_depth_no_m3d, float(pd0.max_penetration_mm))
                    elif (
                        chord_penetration_guard
                        and ov0 > overlap_tol_mm3
                        and _is_chord_tangent_exempt(
                            m,
                            p_placed,
                            max_penetration_mm=pd0.max_penetration_mm,
                            chord_penetration_guard=chord_penetration_guard,
                            overlap_mm3=ov0,
                            overlap_tol_mm3=overlap_tol_mm3,
                            use_boolean_thickness=True,
                        )
                    ):
                        continue
                    else:
                        vol += ov0
                elif is_bvh_pen_0:
                    if _is_chord_tangent_exempt(
                        m,
                        p_placed,
                        max_penetration_mm=pd0.max_penetration_mm,
                        chord_penetration_guard=chord_penetration_guard,
                        overlap_mm3=None,
                        overlap_tol_mm3=overlap_tol_mm3,
                        use_boolean_thickness=False,
                    ):
                        continue
                    pen_fail_no_m3d = True
                    pen_depth_no_m3d = max(pen_depth_no_m3d, float(pd0.max_penetration_mm))
            final_overlaps[pname] = vol
            if vol > overlap_tol_mm3 or pen_fail_no_m3d:
                note_ov = (
                    f"final position penetrates {pname} (penetration={pen_depth_no_m3d:.4g} mm)"
                    if pen_fail_no_m3d
                    else f"final position overlaps {pname} by {vol:.4g} mm3"
                )
                return SequenceStepResult(
                    passed=False,
                    status="fail",
                    reason="overlap",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=pname,
                    min_gap_mm=0.0,
                    failure_t_mm=0.0,
                    final_overlap_mm3=final_overlaps,
                    certified_travel_mm=0.0,
                    n_evals=total_evals,
                    gpu_evals=gpu_evals,
                    wall_ms=(time.perf_counter() - t0) * 1.0e3,
                    note=note_ov,
                )

    step_s: float | None = None
    uncertified_slide_reasons: list[str] = []
    if guides:
        mx0, mx1, my0, my1, ms0, ms1 = m_bounds
        length = max(ms1 - ms0, 1.0e-3)
        step_s = float(sliding_step_mm) if sliding_step_mm is not None else (length / 8.0)
        if not (math.isfinite(step_s) and step_s > 0.0):
            raise ValueError(f"sliding_step_mm must be finite and > 0, got {step_s}")
        reach = float(travel_mm)
        for gname in guides:
            gp = _project_part_basis(parts_map[gname], e1_rh, e2_rh, u)
            reach = max(reach, gp[5] - ms0 + 1.0)
        n_steps = int(math.ceil(reach / step_s))
        base_t_samples = np.array(
            [min(k * step_s, reach) for k in range(n_steps, -1, -1)],
            dtype=np.float64,
        )
        if base_t_samples.size > 1:
            keep_m = np.empty(base_t_samples.size, dtype=bool)
            keep_m[0] = True
            keep_m[1:] = np.abs(np.diff(base_t_samples)) > 1.0e-12
            base_t_samples = base_t_samples[keep_m]

        for g_idx, gname in enumerate(guides):
            gpart = parts_map[gname]
            gp = _project_part_basis(gpart, e1_rh, e2_rh, u)
            # Note: use canonical e1_rh/e2_rh bounds for moving group too
            mp_g = [_project_part_basis(m, e1_rh, e2_rh, u) for m in moving_parts]
            gmx0 = min(p[0] for p in mp_g)
            gmx1 = max(p[1] for p in mp_g)
            gmy0 = min(p[2] for p in mp_g)
            gmy1 = max(p[3] for p in mp_g)
            ov_x = min(gmx1, gp[1]) - max(gmx0, gp[0])
            ov_y = min(gmy1, gp[3]) - max(gmy0, gp[2])
            span_z = min(
                max(p[5] for p in mp_g) - min(p[4] for p in mp_g),
                gp[5] - gp[4],
            )
            if (
                ov_x <= 0.0
                or ov_y <= 0.0
                or (ov_x * ov_y * max(0.0, span_z) < 0.5 * float(overlap_tol_mm3))
            ):
                if overall_min_gap == float("inf"):
                    overall_min_gap = 0.0
                continue

            # Continuous event-driven probe augmentation + sound Reynolds-transport volume bounds
            event_t_vals, active_ivs, up_terms, dn_terms = _analyze_continuous_sliding_events_cpu(
                moving_parts, gpart, u, e1_rh, e2_rh, reach
            )
            if event_t_vals:
                raw_pairs = [(float(tv), False) for tv in base_t_samples.tolist()] + [
                    (float(tv), True) for tv in event_t_vals
                ]
                raw_pairs.sort(key=lambda item: item[0], reverse=True)
                merged_t: list[float] = []
                merged_ev: list[bool] = []
                for tv, is_ev_p in raw_pairs:
                    if merged_t and abs(merged_t[-1] - tv) <= 1.0e-12:
                        if is_ev_p:
                            merged_ev[-1] = True
                    else:
                        merged_t.append(tv)
                        merged_ev.append(is_ev_p)
                t_samples = np.asarray(merged_t, dtype=np.float64)
                is_event_arr = np.asarray(merged_ev, dtype=bool)
            else:
                t_samples = base_t_samples
                is_event_arr = np.zeros(t_samples.size, dtype=bool)

            pen_arr, cross_arr = _batched_sliding_screen(moving_parts, gpart, u, t_samples)
            total_evals += int(t_samples.size)
            if active_dev != "numpy" and t_samples.size > 0:
                gpu_evals += 1
            chord_tol = (
                max((0.5 * (m.chord_deflection_mm + gpart.chord_deflection_mm) for m in moving_parts), default=0.0)
                if chord_penetration_guard
                else 0.0
            )
            evaluated_vols: dict[float, float] = {}
            cand_idx = np.flatnonzero((pen_arr > 1.0e-5) | cross_arr | is_event_arr)
            for idx in cand_idx.tolist():
                at = float(t_samples[idx])
                pen_at = float(pen_arr[idx])
                is_cr = bool(cross_arr[idx])
                is_ev = bool(is_event_arr[idx])
                off_vec = u * at
                vol = 0.0
                open_or_err_fail = False
                fail_pen_depth = pen_at
                for m in moving_parts:
                    both_wt_g = bool(m.watertight) and bool(gpart.watertight)
                    if has_m3d and both_wt_g:
                        ov_m = overlap_volume_mm3(m, gpart, offset_a_mm=off_vec)
                        if not math.isfinite(ov_m):
                            open_or_err_fail = True
                        elif (
                            chord_penetration_guard
                            and ov_m > overlap_tol_mm3
                            and _is_chord_tangent_exempt(
                                m,
                                gpart,
                                max_penetration_mm=pen_at,
                                chord_penetration_guard=chord_penetration_guard,
                                offset_a_mm=off_vec,
                                overlap_mm3=ov_m,
                                overlap_tol_mm3=overlap_tol_mm3,
                                use_boolean_thickness=True,
                            )
                        ):
                            continue
                        else:
                            vol += ov_m
                    else:
                        if pen_at > 1.0e-5 or is_cr or is_ev:
                            r_ev = _pair_distance_gpu_impl(
                                m,
                                gpart,
                                offset_a=off_vec,
                                check_penetration=True,
                                max_dist_mm=1.0e-4,
                                exact=True,
                            )
                            if r_ev.is_penetrating:
                                if not _is_chord_tangent_exempt(
                                    m,
                                    gpart,
                                    max_penetration_mm=r_ev.max_penetration_mm,
                                    chord_penetration_guard=chord_penetration_guard,
                                    offset_a_mm=off_vec,
                                    overlap_mm3=None,
                                    overlap_tol_mm3=overlap_tol_mm3,
                                    use_boolean_thickness=False,
                                ):
                                    open_or_err_fail = True
                                    fail_pen_depth = max(fail_pen_depth, float(r_ev.max_penetration_mm))
                if not open_or_err_fail:
                    evaluated_vols[at] = vol
                failed_slide = open_or_err_fail or (vol > overlap_tol_mm3)
                if failed_slide:
                    note_sl = (
                        f"penetrates sliding guide {gname} at {at:.4f} mm "
                        f"(penetration={fail_pen_depth:.4g} mm, step {step_s:g} mm)"
                        if open_or_err_fail
                        else f"overlaps sliding guide {gname} by {vol:.4g} mm3 at {at:.4f} mm "
                        f"(step {step_s:g} mm)"
                    )
                    return SequenceStepResult(
                        passed=False,
                        status="fail",
                        reason="blocked",
                        moving=moving_t,
                        placed=placed_t,
                        outward=out_tuple,
                        blocked_by=gname,
                        min_gap_mm=0.0,
                        failure_t_mm=at,
                        final_overlap_mm3=final_overlaps,
                        sliding=tuple(guides),
                        sliding_step_mm=step_s,
                        certified_travel_mm=0.0,
                        n_evals=total_evals,
                        gpu_evals=gpu_evals,
                        wall_ms=(time.perf_counter() - t0) * 1.0e3,
                        note=note_sl,
                    )

            # Sound continuous branch-and-bound overlap-volume certificate over every active interval:
            # guarantees max_{t in [0, reach]} V(t) <= overlap_tol_mm3 before returning a continuous pass.
            all_wt_guide = has_m3d and bool(gpart.watertight) and all(bool(m.watertight) for m in moving_parts)
            if all_wt_guide and active_ivs:
                def _eval_slide_vol(t_val: float) -> tuple[float, bool]:
                    nonlocal total_evals
                    cached_v = evaluated_vols.get(t_val)
                    if cached_v is not None:
                        return cached_v, False
                    total_evals += 1
                    ov_vec = u * t_val
                    v_sum = 0.0
                    for m_p in moving_parts:
                        ov_p = overlap_volume_mm3(m_p, gpart, offset_a_mm=ov_vec)
                        if not math.isfinite(ov_p):
                            return float("nan"), True
                        v_sum += ov_p
                    if v_sum > overlap_tol_mm3 and chord_tol > 0.0:
                        chord_exempt = True
                        for m_p in moving_parts:
                            r_cg = _pair_distance_gpu_impl(
                                m_p,
                                gpart,
                                offset_a=ov_vec,
                                check_penetration=True,
                                max_dist_mm=1.0e-4,
                                exact=True,
                            )
                            if r_cg.has_strict_crossing or r_cg.max_penetration_mm > chord_tol:
                                chord_exempt = False
                                break
                        if chord_exempt:
                            v_sum = 0.0
                    evaluated_vols[t_val] = v_sum
                    return v_sum, False

                def _lip_bound(a_t: float, b_t: float, va_t: float, vb_t: float) -> tuple[float, float]:
                    dt_iv = b_t - a_t
                    if dt_iv <= 0.0:
                        return max(va_t, vb_t), a_t
                    l_up = 0.0
                    for lo_u, hi_u, ar_u in up_terms:
                        if hi_u >= a_t - 1.0e-12 and lo_u <= b_t + 1.0e-12:
                            l_up += ar_u
                    l_dn = 0.0
                    for lo_d, hi_d, ar_d in dn_terms:
                        if hi_d >= a_t - 1.0e-12 and lo_d <= b_t + 1.0e-12:
                            l_dn += ar_d
                    if l_up <= 0.0 and l_dn <= 0.0:
                        return max(va_t, vb_t), 0.5 * (a_t + b_t)
                    if l_up <= 0.0:
                        return va_t, a_t
                    if l_dn <= 0.0:
                        return vb_t, b_t
                    t_star = (vb_t - va_t + l_up * a_t + l_dn * b_t) / (l_up + l_dn)
                    if t_star <= a_t:
                        return va_t, a_t
                    if t_star >= b_t:
                        return vb_t, b_t
                    return va_t + l_up * (t_star - a_t), t_star

                bnb_heap: list[tuple[float, float, float, float, float, float]] = []
                for iv_lo, iv_hi in active_ivs:
                    pts_in = sorted(
                        {iv_lo, iv_hi}
                        | {t_e for t_e in evaluated_vols if iv_lo <= t_e <= iv_hi}
                    )
                    vals_in: list[float] = []
                    for tp in pts_in:
                        vp, is_err = _eval_slide_vol(tp)
                        if is_err or vp > overlap_tol_mm3:
                            note_sl = (
                                f"penetrates sliding guide {gname} at {tp:.4f} mm (manifold fail-closed)"
                                if is_err
                                else f"overlaps sliding guide {gname} by {vp:.4g} mm3 at {tp:.4f} mm "
                                f"(step {step_s:g} mm)"
                            )
                            return SequenceStepResult(
                                passed=False,
                                status="fail",
                                reason="blocked",
                                moving=moving_t,
                                placed=placed_t,
                                outward=out_tuple,
                                blocked_by=gname,
                                min_gap_mm=0.0,
                                failure_t_mm=tp,
                                final_overlap_mm3=final_overlaps,
                                sliding=tuple(guides),
                                sliding_step_mm=step_s,
                                certified_travel_mm=0.0,
                                n_evals=total_evals,
                                gpu_evals=gpu_evals,
                                wall_ms=(time.perf_counter() - t0) * 1.0e3,
                                note=note_sl,
                            )
                        vals_in.append(vp)
                    for k_seg in range(len(pts_in) - 1):
                        a_t, b_t = pts_in[k_seg], pts_in[k_seg + 1]
                        va_t, vb_t = vals_in[k_seg], vals_in[k_seg + 1]
                        v_ub, t_st = _lip_bound(a_t, b_t, va_t, vb_t)
                        if v_ub > overlap_tol_mm3:
                            heapq.heappush(bnb_heap, (-v_ub, a_t, b_t, va_t, vb_t, t_st))

                max_bnb_evals = min(max(256, int(max_evaluations) // 10), 512)
                bnb_done = 0
                while bnb_heap and bnb_done < max_bnb_evals:
                    neg_ub, a_t, b_t, va_t, vb_t, t_st = heapq.heappop(bnb_heap)
                    if -neg_ub <= overlap_tol_mm3:
                        bnb_heap.clear()
                        break
                    span_ab = b_t - a_t
                    if span_ab <= 1.0e-12:
                        continue
                    t_mid = min(max(t_st, a_t + 0.15 * span_ab), b_t - 0.15 * span_ab)
                    v_mid, is_err = _eval_slide_vol(t_mid)
                    bnb_done += 1
                    if is_err or v_mid > overlap_tol_mm3:
                        note_sl = (
                            f"penetrates sliding guide {gname} at {t_mid:.4f} mm (manifold fail-closed)"
                            if is_err
                            else f"overlaps sliding guide {gname} by {v_mid:.4g} mm3 at {t_mid:.4f} mm "
                            f"(step {step_s:g} mm)"
                        )
                        return SequenceStepResult(
                            passed=False,
                            status="fail",
                            reason="blocked",
                            moving=moving_t,
                            placed=placed_t,
                            outward=out_tuple,
                            blocked_by=gname,
                            min_gap_mm=0.0,
                            failure_t_mm=t_mid,
                            final_overlap_mm3=final_overlaps,
                            sliding=tuple(guides),
                            sliding_step_mm=step_s,
                            certified_travel_mm=0.0,
                            n_evals=total_evals,
                            gpu_evals=gpu_evals,
                            wall_ms=(time.perf_counter() - t0) * 1.0e3,
                            note=note_sl,
                        )
                    ub_l, ts_l = _lip_bound(a_t, t_mid, va_t, v_mid)
                    if ub_l > overlap_tol_mm3:
                        heapq.heappush(bnb_heap, (-ub_l, a_t, t_mid, va_t, v_mid, ts_l))
                    ub_r, ts_r = _lip_bound(t_mid, b_t, v_mid, vb_t)
                    if ub_r > overlap_tol_mm3:
                        heapq.heappush(bnb_heap, (-ub_r, t_mid, b_t, v_mid, vb_t, ts_r))

                if bnb_heap and -bnb_heap[0][0] > overlap_tol_mm3:
                    worst_ub = -bnb_heap[0][0]
                    worst_t = bnb_heap[0][5]
                    return SequenceStepResult(
                        passed=False,
                        status="fail",
                        reason="unresolved",
                        moving=moving_t,
                        placed=placed_t,
                        outward=out_tuple,
                        blocked_by=gname,
                        min_gap_mm=0.0,
                        failure_t_mm=worst_t,
                        final_overlap_mm3=final_overlaps,
                        sliding=tuple(guides),
                        sliding_step_mm=step_s,
                        certified_travel_mm=0.0,
                        n_evals=total_evals,
                        gpu_evals=gpu_evals,
                        wall_ms=(time.perf_counter() - t0) * 1.0e3,
                        note=(
                            f"sliding guide {gname} continuous overlap volume bound "
                            f"({worst_ub:.4g} mm3) not certified <= {overlap_tol_mm3:g} mm3 "
                            f"near t={worst_t:.4f} mm"
                        ),
                    )
            elif not all_wt_guide:
                non_wt_names = [
                    m.name for m in moving_parts if not bool(m.watertight)
                ] + ([] if bool(gpart.watertight) else [gname])
                if non_wt_names or active_ivs:
                    if non_wt_names and not has_m3d:
                        why = f"non-watertight ({', '.join(non_wt_names)}) and manifold3d unavailable"
                    elif non_wt_names:
                        why = f"non-watertight ({', '.join(non_wt_names)})"
                    else:
                        why = "manifold3d unavailable"
                    uncertified_slide_reasons.append(f"guide {gname}: {why}")
            if overall_min_gap == float("inf"):
                overall_min_gap = 0.0

    pass_note = (
        f"sampled-only sliding check (step {step_s:g} mm); continuous overlap "
        f"certification skipped ({'; '.join(uncertified_slide_reasons)})"
        if uncertified_slide_reasons and step_s is not None
        else ""
    )

    return SequenceStepResult(
        passed=True,
        status="pass",
        reason="",
        moving=moving_t,
        placed=placed_t,
        outward=out_tuple,
        blocked_by=None,
        min_gap_mm=overall_min_gap if math.isfinite(overall_min_gap) else None,
        failure_t_mm=None,
        final_overlap_mm3=final_overlaps,
        sliding=tuple(guides),
        sliding_step_mm=step_s,
        certified_travel_mm=eff_travel - allowance,
        n_evals=total_evals,
        gpu_evals=gpu_evals,
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
        note=pass_note,
    )


def check_removable_gpu(
    parts: Mapping[str, Any] | Sequence[Any],
    moving: str | Sequence[str],
    outward: Sequence[float] | np.ndarray,
    *,
    placed: Sequence[str] | None = None,
    travel_mm: float = 200.0,
    min_clearance_mm: float = 0.0,
    sliding: Sequence[str] = (),
    sliding_step_mm: float | None = None,
    max_evaluations: int = 10000,
    overlap_tol_mm3: float = OVERLAP_TOL_MM3,
    chord_penetration_guard: bool = True,
    welds: Sequence[Sequence[str]] | None = None,
    device: str | None = None,
) -> SequenceStepResult:
    """Test whether rigid group `moving` can be withdrawn along `outward` past `placed`.

    Continuous rigid-body disassembly verification semantics:
    - Auto-extends travel beyond every placed part's projection along `outward`.
    - Exact 3D broadphase lower bound `hypot(d_perp, max(0, ms0 - ps1))` + exact FP64 2D radial
      annulus broadphase culls provably disjoint pairs without underreporting `min_gap_mm`.
    - Batched multi-stream GPU continuous swept K-ary solver certifies the continuous interval
      across `[0, travel_mm]` (checking collision across the full withdrawal and permitting a
      flush-seated part at `t = 0` to lift cleanly off its seat across `(0, min_clearance_mm]`
      when it is collision-free on `(0, min_clearance_mm]` and achieves `>= min_clearance_mm`
      for all `t >= min_clearance_mm`).
    - Final position overlap check (`<= overlap_tol_mm3`) via `manifold3d`, skipped whenever
      the gap at seating approach exceeds the remaining travel.
    - Parts named in `sliding` are screened across all `K` sampled positions in ONE batched
      GPU launch, escalating only penetrating/crossing poses to `manifold3d`.
    """
    t0 = time.perf_counter()
    moving_t = _names_tuple(moving)
    sliding_t = _names_tuple(sliding)

    try:
        parts_map = _normalize_parts_map(parts, device=device)
        moving_set = set(moving_t)
        placed_t = (
            tuple(n for n in parts_map if n not in moving_set)
            if placed is None
            else _names_tuple(placed)
        )
        if not moving_t or len(moving_set) != len(moving_t):
            raise ValueError(f"Unknown, repeated, or overlapping part names: {moving_t}")
        if (
            not all(n in parts_map for n in moving_t)
            or (placed is not None and not all(n in parts_map for n in placed_t))
            or (sliding_t and not all(n in parts_map for n in sliding_t))
        ):
            unknown = [n for n in (*moving_t, *placed_t, *sliding_t) if n not in parts_map]
            raise ValueError(f"Unknown, repeated, or overlapping part names: {unknown}")
        if placed is not None and any(n in moving_set for n in placed_t):
            raise ValueError(f"Unknown, repeated, or overlapping part names: {moving_t}")
        if not (
            math.isfinite(float(travel_mm))
            and float(travel_mm) > 0.0
            and math.isfinite(float(min_clearance_mm))
            and float(min_clearance_mm) >= 0.0
            and math.isfinite(float(overlap_tol_mm3))
            and float(overlap_tol_mm3) >= 0.0
            and int(max_evaluations) > 0
        ):
            raise ValueError(
                "Finite travel_mm > 0, min_clearance_mm >= 0, overlap_tol_mm3 >= 0, "
                "and max_evaluations > 0 required"
            )
        if sliding_step_mm is not None and not (
            math.isfinite(float(sliding_step_mm)) and float(sliding_step_mm) > 0.0
        ):
            raise ValueError(f"sliding_step_mm must be finite and > 0, got {sliding_step_mm!r}")
        u = _unit_vec3(outward)
        weld_pairs = _validate_welds(welds, parts_map)
    except Exception as exc:
        return SequenceStepResult(
            passed=False,
            status="checker_error",
            reason="error",
            moving=moving_t,
            placed=(),
            outward=(0.0, 0.0, 0.0),
            blocked_by=None,
            min_gap_mm=None,
            failure_t_mm=None,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=f"{type(exc).__name__}: {exc}",
        )

    active_dev = parts_map[moving_t[0]].device if moving_t else resolve_device(device)
    out_tuple = (float(u[0]), float(u[1]), float(u[2]))
    torn = _split_weld(moving_t, weld_pairs)
    if torn is not None:
        return SequenceStepResult(
            passed=False,
            status="fail",
            reason="welded",
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=torn[1],
            min_gap_mm=None,
            failure_t_mm=0.0,
            certified_travel_mm=0.0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            note=f"{torn[0]} is welded to {torn[1]}, which does not move with it",
        )

    if not placed_t:
        return SequenceStepResult(
            passed=True,
            status="pass",
            reason="",
            moving=moving_t,
            placed=placed_t,
            outward=out_tuple,
            blocked_by=None,
            min_gap_mm=float("inf"),
            failure_t_mm=None,
            certified_travel_mm=float(travel_mm),
            n_evals=0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
        )

    moving_parts = [parts_map[n] for n in moving_t]
    if sliding_t:
        sliding_set = set(sliding_t)
        guides = [n for n in placed_t if n in sliding_set]
        free_names = [n for n in placed_t if n not in sliding_set]
    else:
        guides = []
        free_names = list(placed_t)

    seating_stop = 0.0 if float(min_clearance_mm) > 0.0 else 1.0e-5
    resolution = max(1.0e-6, 0.9 * float(min_clearance_mm))
    seating_window = 0.0 if float(min_clearance_mm) > 0.0 else resolution

    eff_travel, overall_min_gap, need_t0_names, active_free, m_bounds, e1_rh, e2_rh = _broadphase_free_step(
        moving_parts, free_names, parts_map, u, travel_mm, min_clearance_mm
    )

    total_evals = 0
    gpu_evals = 0
    worst_fail: tuple[str, str, float, float] | None = None

    use_gpu_batch = (
        len(moving_parts) == 1
        and len(active_free) >= 1
        and active_dev != "numpy"
        and all(parts_map[pn].device == active_dev for _, pn, _ in active_free)
        and warp_available()
        and wp is not None
    )

    if use_gpu_batch:
        m0 = moving_parts[0]
        tasks = [
            _SweptPairTask(
                step_idx=0,
                order_rank=r_i,
                moving_part=m0,
                placed_part=parts_map[pname],
                placed_name=pname,
                outward=u,
                e1=e1_rh,
                e2=e2_rh,
                t_enter_mm=t_enter,
                stop_mm=seating_stop,
                resolution_mm=resolution,
                max_evaluations=max_evaluations,
                seating_window_mm=seating_window,
            )
            for r_i, (_, pname, t_enter) in enumerate(active_free)
        ]
        pair_results = _run_batched_swept_pairs_gpu(tasks, active_dev)
        for (_, pname, _), (end_state, end_t, end_gap, n_ev) in zip(active_free, pair_results):
            total_evals += n_ev
            if n_ev > 0:
                gpu_evals += n_ev
            if end_state == "stopped" and min_clearance_mm > 0.0:
                is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                    moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                )
                total_evals += seat_ev
                if seat_ev > 0:
                    gpu_evals += seat_ev
                if is_seat:
                    end_state = "clear"
                    end_gap = seat_gap
                    need_t0_names.append(pname)
            if end_gap < overall_min_gap:
                overall_min_gap = end_gap
            if end_state != "clear":
                if worst_fail is None or end_t > worst_fail[2] + 1.0e-9:
                    worst_fail = (pname, end_state, end_t, end_gap)
            elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                need_t0_names.append(pname)
    else:
        n_w_rem = min(_cpu_worker_count(max_workers=2), len(active_free)) if (active_dev == "numpy" and len(active_free) >= 2) else 1
        cpu_rem_pool = _get_cpu_pool(n_w_rem, max_workers=2) if n_w_rem > 1 else None
        if cpu_rem_pool is not None:
            for m in moving_parts:
                _, bm = m._get_cpu_bvh()
                bm.get_kdtree()
            for _, pname, _ in active_free:
                _, bp = parts_map[pname]._get_cpu_bvh()
                bp.get_kdtree()

            def _run_rem_bucket(items_b: list[tuple[float, str, float]]) -> list[tuple[str, str, float, float, int]]:
                out_r: list[tuple[str, str, float, float, int]] = []
                for _, pname_i, t_enter_i in items_b:
                    st_i, et_i, eg_i, nev_i = _advance_free_part_gpu(
                        moving_parts,
                        parts_map[pname_i],
                        u,
                        t_enter_i,
                        seating_stop,
                        resolution,
                        max_evaluations,
                        seating_window_mm=seating_window,
                    )
                    out_r.append((pname_i, st_i, et_i, eg_i, nev_i))
                return out_r

            r_buckets: list[list[tuple[float, str, float]]] = [[] for _ in range(n_w_rem)]
            for ri_b, item_r in enumerate(active_free):
                r_buckets[ri_b % n_w_rem].append(item_r)
            flat_rem = [x for ch in cpu_rem_pool.map(_run_rem_bucket, [b for b in r_buckets if b]) for x in ch]
            for pname, end_state, end_t, end_gap, n_ev in flat_rem:
                total_evals += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                    )
                    total_evals += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        need_t0_names.append(pname)
                if end_gap < overall_min_gap:
                    overall_min_gap = end_gap
                if end_state != "clear":
                    if worst_fail is None or end_t > worst_fail[2] + 1.0e-9:
                        worst_fail = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                    need_t0_names.append(pname)
        else:
            for _, pname, t_enter in active_free:
                stop = seating_stop if worst_fail is None else worst_fail[2]
                if worst_fail is not None and t_enter <= stop:
                    continue
                end_state, end_t, end_gap, n_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[pname],
                    u,
                    t_enter,
                    stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                total_evals += n_ev
                if active_dev != "numpy" and n_ev > 0:
                    gpu_evals += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts, parts_map[pname], u, end_t, min_clearance_mm, max_evaluations
                    )
                    total_evals += seat_ev
                    if active_dev != "numpy" and seat_ev > 0:
                        gpu_evals += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        need_t0_names.append(pname)
                if end_gap < overall_min_gap:
                    overall_min_gap = end_gap
                if end_state != "clear":
                    worst_fail = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in need_t0_names:
                    need_t0_names.append(pname)

    return _finish_step_post_free(
        t0=t0,
        moving_t=moving_t,
        placed_t=placed_t,
        out_tuple=out_tuple,
        u=u,
        e1_rh=e1_rh,
        e2_rh=e2_rh,
        moving_parts=moving_parts,
        free_names=free_names,
        guides=guides,
        parts_map=parts_map,
        m_bounds=m_bounds,
        eff_travel=eff_travel,
        travel_mm=travel_mm,
        allowance=seating_stop,
        min_clearance_mm=min_clearance_mm,
        sliding_step_mm=sliding_step_mm,
        max_evaluations=max_evaluations,
        overlap_tol_mm3=overlap_tol_mm3,
        chord_penetration_guard=chord_penetration_guard,
        active_dev=active_dev,
        total_evals=total_evals,
        gpu_evals=gpu_evals,
        overall_min_gap=overall_min_gap,
        worst_fail=worst_fail,
        need_t0_names=need_t0_names,
    )


def check_assembly_sequence_gpu(
    parts: Mapping[str, Any] | Sequence[Any],
    steps: Sequence[SequenceStepSpec | Mapping[str, Any]],
    *,
    min_clearance_mm: float = 0.0,
    max_evaluations: int = 10000,
    overlap_tol_mm3: float = OVERLAP_TOL_MM3,
    chord_penetration_guard: bool = True,
    welds: Sequence[Sequence[str]] | None = None,
    stop_on_first_failure: bool = False,
    device: str | None = None,
) -> AssemblySequenceResult:
    """Verify a multi-step assembly insertion order using batched GPU BVH swept disassembly.

    Multi-step assembly sequence verification semantics:
    - Parts not named in any step form the stationary base placed from the start.
    - Each step specifies `direction` (insertion direction; `outward = -direction`)
      or explicit `outward` withdrawal direction.
    - Every step is tested against earlier steps + base; later steps are absent.
    - When `stop_on_first_failure=True`, evaluation halts as soon as the earliest failing step
      is identified; when `False` (default), all steps are evaluated and reported in `per_step`.
    """
    t0 = time.perf_counter()
    parts_map = _normalize_parts_map(parts, device=device)
    try:
        if not (
            math.isfinite(float(min_clearance_mm))
            and float(min_clearance_mm) >= 0.0
            and math.isfinite(float(overlap_tol_mm3))
            and float(overlap_tol_mm3) >= 0.0
            and int(max_evaluations) > 0
        ):
            raise ValueError(
                "Finite min_clearance_mm >= 0, overlap_tol_mm3 >= 0, and max_evaluations > 0 required"
            )
        weld_pairs = _validate_welds(welds, parts_map)
    except ValueError as exc:
        return AssemblySequenceResult(
            passed=False,
            status="checker_error",
            first_blocked_step=None,
            blocked_by=None,
            min_gap_mm=None,
            failure_t_mm=None,
            n_evals=0,
            wall_ms=(time.perf_counter() - t0) * 1.0e3,
            per_step=[],
            problems=[str(exc)],
        )

    stepped: list[str] = []
    for st_spec in steps:
        pnames = (
            st_spec.parts
            if isinstance(st_spec, SequenceStepSpec)
            else _names_tuple(st_spec.get("parts") or st_spec.get("moving") or ())
        )
        stepped.extend(pnames)

    problems: list[str] = []
    has_dup = len(set(stepped)) != len(stepped)
    if has_dup:
        problems.append("a part is named by more than one step")

    stepped_set = set(stepped)
    placed_running: list[str] = [n for n in parts_map if n not in stepped_set]
    placed_running_set: set[str] = set(placed_running)
    n_steps_total = len(steps)

    # Parse all step specs upfront & snapshot each step's placed list
    parsed_steps: list[dict[str, Any]] = []
    for idx, st_spec in enumerate(steps):
        step_num = idx + 1
        placed_snap = tuple(placed_running)
        if isinstance(st_spec, SequenceStepSpec):
            moving_t = st_spec.parts
            outward_raw: tuple[float, float, float] | None = (
                -float(st_spec.direction[0]),
                -float(st_spec.direction[1]),
                -float(st_spec.direction[2]),
            )
            travel = float(st_spec.travel_mm)
            sliding = st_spec.sliding
            s_step = st_spec.sliding_step_mm
            step_id = st_spec.step_id or f"{step_num:03d}"
        else:
            moving_t = _names_tuple(st_spec.get("parts") or st_spec.get("moving") or ())
            step_id = str(st_spec.get("id", f"{step_num:03d}"))
            travel = float(st_spec.get("travel_mm", 200.0))
            sliding = _names_tuple(st_spec.get("sliding", ()))
            s_step = st_spec.get("sliding_step_mm")
            if "outward" in st_spec:
                ow = st_spec["outward"]
                outward_raw = (float(ow[0]), float(ow[1]), float(ow[2]))
            elif "direction" in st_spec:
                dr = st_spec["direction"]
                outward_raw = (-float(dr[0]), -float(dr[1]), -float(dr[2]))
            else:
                outward_raw = None

        overlap_placed = any(n in placed_running_set for n in moving_t)
        parsed_steps.append({
            "step_num": step_num,
            "step_id": step_id,
            "moving_t": moving_t,
            "placed_t": placed_snap,
            "overlap_placed": overlap_placed,
            "outward_raw": outward_raw,
            "travel": travel,
            "sliding": sliding,
            "s_step": s_step,
        })
        for n in moving_t:
            if n in parts_map and n not in placed_running_set:
                placed_running.append(n)
                placed_running_set.add(n)

    # Process steps in waves: 1 full wave when stop_on_first_failure=False, 32-step waves when True
    wave_size = 32 if stop_on_first_failure else max(1, n_steps_total)
    seating_stop = 0.0 if float(min_clearance_mm) > 0.0 else 1.0e-5
    resolution = max(1.0e-6, 0.9 * float(min_clearance_mm))
    seating_window = 0.0 if float(min_clearance_mm) > 0.0 else resolution

    # Shared axis caches across the entire sequence call
    all_part_names = list(parts_map.keys())
    all_parts_list = [parts_map[n] for n in all_part_names]
    part_to_idx = {n: i for i, n in enumerate(all_part_names)}
    n_all_parts = len(all_parts_list)
    is_cad_arr = np.array([p.n_bvh_tris > 256 for p in all_parts_list], dtype=bool)
    cad_indices = np.flatnonzero(is_cad_arr)
    cad_parts_list = [all_parts_list[int(i)] for i in cad_indices.tolist()]

    axis_aabb_arrs: dict[tuple[float, float, float], np.ndarray] = {}
    axis_radial_arrs: dict[tuple[float, float, float], np.ndarray | None] = {}
    wp_ready = (
        any(p.device != "numpy" for p in all_parts_list)
        and wp is not None
        and warp_available()
    )

    per_step: list[SequenceStepResult] = []
    total_evals = 0
    total_gpu_evals = 0
    min_gap_all = float("inf")

    for w_start in range(0, n_steps_total, wave_size):
        wave_specs = parsed_steps[w_start : w_start + wave_size]
        wave_len = len(wave_specs)
        wave_results: list[SequenceStepResult | None] = [None] * wave_len
        wave_ctx: list[dict[str, Any] | None] = [None] * wave_len
        gpu_tasks_by_dev: dict[str, list[_SweptPairTask]] = {}
        cpu_or_multi_steps: list[int] = []

        # 1. Validate each step in wave & collect unique canonical axes
        wave_axes: dict[
            tuple[float, float, float],
            tuple[tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray],
        ] = {}
        for loc_i, sp in enumerate(wave_specs):
            t_s0 = time.perf_counter()
            step_num = sp["step_num"]
            step_id = sp["step_id"]
            moving_t = sp["moving_t"]
            placed_t = sp["placed_t"]
            outward_raw = sp["outward_raw"]
            travel = sp["travel"]
            sliding = sp["sliding"]

            if outward_raw is None:
                res = SequenceStepResult(
                    passed=False,
                    status="checker_error",
                    reason="error",
                    moving=moving_t,
                    placed=placed_t,
                    outward=(0.0, 0.0, 0.0),
                    blocked_by=None,
                    min_gap_mm=None,
                    failure_t_mm=None,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note="Step requires 'direction' or 'outward'",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            try:
                unknown = [n for n in (*moving_t, *sliding) if n not in parts_map]
                if unknown or not moving_t or sp["overlap_placed"] or (len(moving_t) > 1 and len(set(moving_t)) != len(moving_t)):
                    raise ValueError(f"Unknown, repeated, or overlapping part names: {unknown or moving_t}")
                if not (
                    math.isfinite(float(travel))
                    and float(travel) > 0.0
                    and math.isfinite(float(min_clearance_mm))
                    and float(min_clearance_mm) >= 0.0
                    and int(max_evaluations) > 0
                ):
                    raise ValueError("Finite travel_mm > 0, min_clearance_mm >= 0, max_evaluations > 0 required")
                if sp["s_step"] is not None and not (
                    math.isfinite(float(sp["s_step"])) and float(sp["s_step"]) > 0.0
                ):
                    raise ValueError(f"sliding_step_mm must be finite and > 0, got {sp['s_step']!r}")
                u = _unit_vec3(outward_raw)
            except Exception as exc:
                res = SequenceStepResult(
                    passed=False,
                    status="checker_error",
                    reason="error",
                    moving=moving_t,
                    placed=(),
                    outward=(0.0, 0.0, 0.0),
                    blocked_by=None,
                    min_gap_mm=None,
                    failure_t_mm=None,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note=f"{type(exc).__name__}: {exc}",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            out_tuple = (float(u[0]), float(u[1]), float(u[2]))
            torn = _split_weld(moving_t, weld_pairs) if weld_pairs else None
            if torn is not None:
                res = SequenceStepResult(
                    passed=False,
                    status="fail",
                    reason="welded",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=torn[1],
                    min_gap_mm=None,
                    failure_t_mm=0.0,
                    certified_travel_mm=0.0,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                    note=f"{torn[0]} is welded to {torn[1]}, which does not move with it",
                )
                wave_results[loc_i] = res
                if stop_on_first_failure:
                    break
                continue

            if not placed_t:
                wave_results[loc_i] = SequenceStepResult(
                    passed=True,
                    status="pass",
                    reason="",
                    moving=moving_t,
                    placed=placed_t,
                    outward=out_tuple,
                    blocked_by=None,
                    min_gap_mm=float("inf"),
                    failure_t_mm=None,
                    certified_travel_mm=float(travel),
                    n_evals=0,
                    step=step_num,
                    step_id=step_id,
                    wall_ms=(time.perf_counter() - t_s0) * 1.0e3,
                )
                continue

            cinfo = _canonical_axis_basis(u)
            ckey = cinfo[0]
            if ckey not in axis_aabb_arrs:
                axis_aabb_arrs[ckey] = _get_parts_axis_aabb(all_parts_list, ckey, cinfo[2], cinfo[3], cinfo[1])
            wave_axes[ckey] = cinfo

            moving_parts = [parts_map[n] for n in moving_t]
            if sliding:
                sliding_set = set(sliding)
                guides = [n for n in placed_t if n in sliding_set]
                free_names: Any = [n for n in placed_t if n not in sliding_set]
            else:
                guides = []
                free_names = placed_t
            active_dev = moving_parts[0].device if moving_parts else resolve_device(device)
            wave_ctx[loc_i] = {
                "t0": t_s0,
                "sp": sp,
                "u": u,
                "out_tuple": out_tuple,
                "cinfo": cinfo,
                "moving_parts": moving_parts,
                "guides": guides,
                "free_names": free_names,
                "active_dev": active_dev,
            }

        # 2. Precompute exact FP64 2D radial bounds in ONE batched GPU launch per unique axis
        #    for CAD parts (> 256 tris), stored in a flat (N, 4) array for zero-dict broadphase!
        for ckey, cinfo in wave_axes.items():
            if ckey not in axis_radial_arrs:
                if cad_parts_list:
                    rad_map = _ensure_parts_radial_bounds(
                        cad_parts_list, ckey, cinfo[2], cinfo[3], cinfo[1]
                    )
                    rad_arr = np.zeros((n_all_parts, 4), dtype=np.float64)
                    for idx_i, p_cad in zip(cad_indices.tolist(), cad_parts_list):
                        rad_arr[idx_i] = rad_map[p_cad]
                    axis_radial_arrs[ckey] = rad_arr
                else:
                    axis_radial_arrs[ckey] = None

        # 3. Vectorized broadphase across every step in the wave -> collect all active GPU tasks
        for loc_i, ctx in enumerate(wave_ctx):
            if ctx is None:
                continue
            sp = ctx["sp"]
            cinfo = ctx["cinfo"]
            ckey = cinfo[0]
            eff_travel, overall_min_gap, need_t0_names, active_free, m_bounds, e1_rh, e2_rh = _broadphase_free_step(
                ctx["moving_parts"],
                ctx["free_names"],
                parts_map,
                ctx["u"],
                sp["travel"],
                min_clearance_mm,
                all_aabb_arr=axis_aabb_arrs[ckey],
                part_to_idx=part_to_idx,
                moving_t=sp["moving_t"],
                radial_arr=axis_radial_arrs[ckey],
                is_cad_arr=is_cad_arr,
                canon_info=cinfo,
            )
            ctx["eff_travel"] = eff_travel
            ctx["overall_min_gap"] = overall_min_gap
            ctx["need_t0_names"] = need_t0_names
            ctx["active_free"] = active_free
            ctx["m_bounds"] = m_bounds
            ctx["e1_rh"] = e1_rh
            ctx["e2_rh"] = e2_rh
            ctx["total_evals"] = 0
            ctx["gpu_evals"] = 0
            ctx["worst_fail"] = None

            if not active_free:
                continue

            moving_parts = ctx["moving_parts"]
            active_dev = ctx["active_dev"]
            can_batch_gpu = (
                len(moving_parts) == 1
                and active_dev != "numpy"
                and all(parts_map[pn].device == active_dev for _, pn, _ in active_free)
                and wp_ready
            )
            if can_batch_gpu:
                m0 = moving_parts[0]
                tlist = gpu_tasks_by_dev.setdefault(active_dev, [])
                for r_i, (_, pname, t_enter) in enumerate(active_free):
                    tlist.append(
                        _SweptPairTask(
                            step_idx=loc_i,
                            order_rank=r_i,
                            moving_part=m0,
                            placed_part=parts_map[pname],
                            placed_name=pname,
                            outward=ctx["u"],
                            e1=e1_rh,
                            e2=e2_rh,
                            t_enter_mm=t_enter,
                            stop_mm=seating_stop,
                            resolution_mm=resolution,
                            max_evaluations=max_evaluations,
                            seating_window_mm=seating_window,
                        )
                    )
            else:
                cpu_or_multi_steps.append(loc_i)

        # 4. Execute ALL active GPU pairs across ALL steps in the wave in ONE multi-stream batch!
        t_batch0 = time.perf_counter()
        for dev, dev_tasks in gpu_tasks_by_dev.items():
            pair_outs = _run_batched_swept_pairs_gpu(dev_tasks, dev)
            for tk, (end_state, end_t, end_gap, n_ev) in zip(dev_tasks, pair_outs):
                ctx = wave_ctx[tk.step_idx]
                assert ctx is not None
                ctx["total_evals"] += n_ev
                if n_ev > 0:
                    ctx["gpu_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        ctx["moving_parts"],
                        parts_map[tk.placed_name],
                        ctx["u"],
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if seat_ev > 0:
                        ctx["gpu_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(tk.placed_name)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    wf = ctx["worst_fail"]
                    if wf is None or end_t > wf[2] + 1.0e-9:
                        ctx["worst_fail"] = (tk.placed_name, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and tk.placed_name not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(tk.placed_name)
        batch_wall_ms = (time.perf_counter() - t_batch0) * 1.0e3
        tot_batch_tasks = sum(len(v) for v in gpu_tasks_by_dev.values())

        # 5. Execute any CPU or multi-moving-part steps (parallelized across CPU cores for NumPy)
        cpu_seq_jobs: list[tuple[int, str, float]] = []
        serial_steps: list[int] = []
        for loc_i in cpu_or_multi_steps:
            ctx = wave_ctx[loc_i]
            assert ctx is not None
            if ctx["active_dev"] == "numpy":
                for _, pname, t_enter in ctx["active_free"]:
                    cpu_seq_jobs.append((loc_i, pname, t_enter))
            else:
                serial_steps.append(loc_i)

        if cpu_seq_jobs:
            # Pre-warm CPU BVHs + kdtree on all unique parts in these jobs
            warm_p: dict[int, GpuBvhPart] = {}
            for loc_i, pname, _ in cpu_seq_jobs:
                ctx = wave_ctx[loc_i]
                assert ctx is not None
                for m_p in ctx["moving_parts"]:
                    warm_p[id(m_p)] = m_p
                pp = parts_map[pname]
                warm_p[id(pp)] = pp
            for p_w in warm_p.values():
                _, bv_w = p_w._get_cpu_bvh()
                bv_w.get_kdtree()

            def _run_seq_cpu_job(job: tuple[int, str, float]) -> tuple[int, str, str, float, float, int]:
                loc_j, pname_j, t_enter_j = job
                ctx_j = wave_ctx[loc_j]
                assert ctx_j is not None
                st_j, et_j, eg_j, nev_j = _advance_free_part_gpu(
                    ctx_j["moving_parts"],
                    parts_map[pname_j],
                    ctx_j["u"],
                    t_enter_j,
                    seating_stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                return loc_j, pname_j, st_j, et_j, eg_j, nev_j

            n_w_seq = min(_cpu_worker_count(max_workers=2), len(cpu_seq_jobs)) if len(cpu_seq_jobs) >= 2 else 1
            seq_cpu_pool = _get_cpu_pool(n_w_seq, max_workers=2) if n_w_seq > 1 else None
            if seq_cpu_pool is not None:
                s_buckets: list[list[tuple[int, str, float]]] = [[] for _ in range(n_w_seq)]
                for si_b, j_s in enumerate(cpu_seq_jobs):
                    s_buckets[si_b % n_w_seq].append(j_s)

                def _run_seq_cpu_bucket(jobs_b: list[tuple[int, str, float]]) -> list[tuple[int, str, str, float, float, int]]:
                    return [_run_seq_cpu_job(j) for j in jobs_b]

                seq_cpu_outs = [x for ch in seq_cpu_pool.map(_run_seq_cpu_bucket, [b for b in s_buckets if b]) for x in ch]
            else:
                seq_cpu_outs = [_run_seq_cpu_job(j) for j in cpu_seq_jobs]
            for loc_j, pname_j, end_state, end_t, end_gap, n_ev in seq_cpu_outs:
                ctx = wave_ctx[loc_j]
                assert ctx is not None
                ctx["total_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        ctx["moving_parts"],
                        parts_map[pname_j],
                        ctx["u"],
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(pname_j)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    wf = ctx["worst_fail"]
                    if wf is None or end_t > wf[2] + 1.0e-9:
                        ctx["worst_fail"] = (pname_j, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname_j not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(pname_j)

        for loc_i in serial_steps:
            ctx = wave_ctx[loc_i]
            assert ctx is not None
            active_dev = ctx["active_dev"]
            moving_parts = ctx["moving_parts"]
            u = ctx["u"]
            for _, pname, t_enter in ctx["active_free"]:
                wf = ctx["worst_fail"]
                stop = seating_stop if wf is None else wf[2]
                if wf is not None and t_enter <= stop:
                    continue
                end_state, end_t, end_gap, n_ev = _advance_free_part_gpu(
                    moving_parts,
                    parts_map[pname],
                    u,
                    t_enter,
                    stop,
                    resolution,
                    max_evaluations,
                    seating_window_mm=seating_window,
                )
                ctx["total_evals"] += n_ev
                if active_dev != "numpy" and n_ev > 0:
                    ctx["gpu_evals"] += n_ev
                if end_state == "stopped" and min_clearance_mm > 0.0:
                    is_seat, seat_gap, seat_ev = _check_flush_seat_lift(
                        moving_parts,
                        parts_map[pname],
                        u,
                        end_t,
                        min_clearance_mm,
                        max_evaluations,
                    )
                    ctx["total_evals"] += seat_ev
                    if active_dev != "numpy" and seat_ev > 0:
                        ctx["gpu_evals"] += seat_ev
                    if is_seat:
                        end_state = "clear"
                        end_gap = seat_gap
                        ctx["need_t0_names"].append(pname)
                if end_gap < ctx["overall_min_gap"]:
                    ctx["overall_min_gap"] = end_gap
                if end_state != "clear":
                    ctx["worst_fail"] = (pname, end_state, end_t, end_gap)
                elif end_gap <= seating_stop + 1.0e-7 and pname not in ctx["need_t0_names"]:
                    ctx["need_t0_names"].append(pname)

        # 6. Finalize each step in strict sequential order (t=0 overlap, sliding, stop_on_first_failure)
        stopped_early = False
        for loc_i in range(wave_len):
            res = wave_results[loc_i]
            if res is None:
                ctx = wave_ctx[loc_i]
                if ctx is None:
                    # Wave terminated earlier on checker_error/weld under stop_on_first_failure
                    break
                sp = ctx["sp"]
                t_fin0 = time.perf_counter()
                res = _finish_step_post_free(
                    t0=t_fin0,
                    moving_t=sp["moving_t"],
                    placed_t=sp["placed_t"],
                    out_tuple=ctx["out_tuple"],
                    u=ctx["u"],
                    e1_rh=ctx["e1_rh"],
                    e2_rh=ctx["e2_rh"],
                    moving_parts=ctx["moving_parts"],
                    free_names=ctx["free_names"],
                    guides=ctx["guides"],
                    parts_map=parts_map,
                    m_bounds=ctx["m_bounds"],
                    eff_travel=ctx["eff_travel"],
                    travel_mm=sp["travel"],
                    allowance=seating_stop,
                    min_clearance_mm=min_clearance_mm,
                    sliding_step_mm=sp["s_step"],
                    max_evaluations=max_evaluations,
                    overlap_tol_mm3=overlap_tol_mm3,
                    chord_penetration_guard=chord_penetration_guard,
                    active_dev=ctx["active_dev"],
                    total_evals=ctx["total_evals"],
                    gpu_evals=ctx["gpu_evals"],
                    overall_min_gap=ctx["overall_min_gap"],
                    worst_fail=ctx["worst_fail"],
                    need_t0_names=ctx["need_t0_names"],
                )
                res.step = sp["step_num"]
                res.step_id = sp["step_id"]
                if tot_batch_tasks > 0 and ctx["gpu_evals"] > 0 and loc_i not in cpu_or_multi_steps:
                    res.wall_ms += batch_wall_ms * (len(ctx["active_free"]) / float(tot_batch_tasks))

            per_step.append(res)
            total_evals += res.n_evals
            total_gpu_evals += res.gpu_evals
            if res.min_gap_mm is not None and res.min_gap_mm < min_gap_all:
                min_gap_all = res.min_gap_mm
            if not res.passed:
                problems.append(f"step {res.step} ({', '.join(res.moving)}): {res.note}")
                if stop_on_first_failure:
                    stopped_early = True
                    break
        if stopped_early:
            break

    first_bad = next((r for r in per_step if not r.passed), None)
    has_err = any(r.status == "checker_error" for r in per_step) or has_dup
    status = "checker_error" if has_err else ("fail" if first_bad is not None else "pass")
    return AssemblySequenceResult(
        passed=(status == "pass"),
        status=status,
        first_blocked_step=None if first_bad is None else first_bad.step,
        blocked_by=None if first_bad is None else first_bad.blocked_by,
        min_gap_mm=min_gap_all if math.isfinite(min_gap_all) else None,
        failure_t_mm=None if first_bad is None else first_bad.failure_t_mm,
        n_evals=total_evals,
        gpu_evals=total_gpu_evals,
        wall_ms=(time.perf_counter() - t0) * 1.0e3,
        per_step=per_step,
        problems=problems,
    )
