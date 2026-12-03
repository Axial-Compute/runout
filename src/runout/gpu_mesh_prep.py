"""Dedicated NVIDIA Warp GPU kernels for cold mesh preparation (`GpuBvhPart.from_mesh`).

Replaces CPU bottlenecks in `GpuBvhPart.__init__`, watertight validation, penetration
probe generation, longest-edge subdivision, crease/smooth-normal computation, and
connected-components analysis with fused FP64 Warp GPU kernels and CUB-backed GPU radix sort.
"""
from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from .mesh_utils import _classify_watertight_shells_fp64
from .runtime import _ensure_warp_module_loaded

try:
    import warp as wp
    import warp.utils as wp_utils
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]
    wp_utils = None  # type: ignore[assignment]

_PREP_KERNELS: dict[str, Any] | None = None
_PREP_KERNELS_LOCK = threading.Lock()
_PREP_TLS = threading.local()

# High-occupancy worker counts to saturate all 170 SMs on RTX 5090 with zero float64 atomics
_VERTEX_REDUCE_MAX = 16384
_TRI_REDUCE_MAX = 32768
_STAGE2_WORKERS = 128


def _get_prep_kernels() -> dict[str, Any]:
    """Lazily define and cache Warp GPU mesh-prep kernels (thread-safe)."""
    global _PREP_KERNELS
    if _PREP_KERNELS is not None:
        return _PREP_KERNELS
    if wp is None:
        raise RuntimeError("warp-lang is not installed")
    with _PREP_KERNELS_LOCK:
        if _PREP_KERNELS is not None:
            return _PREP_KERNELS
        return _build_prep_kernels_locked()


def _build_prep_kernels_locked() -> dict[str, Any]:
    global _PREP_KERNELS

    @wp.func
    def _uf_unite(parent: wp.array(dtype=wp.int32), u_in: wp.int32, v_in: wp.int32):
        """Lock-free concurrent Union-Find with safe non-root atomic_min path halving."""
        u = u_in
        v = v_in
        while True:
            ru = u
            pu = parent[ru]
            while ru != pu:
                gpu = parent[pu]
                if gpu < pu:
                    wp.atomic_min(parent, ru, gpu)
                    pu = gpu
                ru = pu
                pu = parent[ru]

            rv = v
            pv = parent[rv]
            while rv != pv:
                gpv = parent[pv]
                if gpv < pv:
                    wp.atomic_min(parent, rv, gpv)
                    pv = gpv
                rv = pv
                pv = parent[rv]

            if ru == rv:
                return
            if ru > rv:
                tmp = ru
                ru = rv
                rv = tmp

            old = wp.atomic_cas(parent, rv, rv, ru)
            if old == rv:
                return
            u = ru
            v = old

    @wp.kernel
    def _vertex_stats_reduce_kernel(
        verts: wp.array(dtype=wp.vec3d),
        n_verts: wp.int32,
        n_workers: wp.int32,
        out_min: wp.array(dtype=wp.vec3d),
        out_max: wp.array(dtype=wp.vec3d),
        out_sum: wp.array(dtype=wp.vec3d),
        out_nf: wp.array(dtype=wp.int32),
    ) -> None:
        w = wp.tid()
        v0 = verts[w]
        mn_x = v0[0]
        mn_y = v0[1]
        mn_z = v0[2]
        mx_x = v0[0]
        mx_y = v0[1]
        mx_z = v0[2]
        sx = v0[0]
        sy = v0[1]
        sz = v0[2]
        nf = wp.int32(0)
        if not (wp.isfinite(v0[0]) and wp.isfinite(v0[1]) and wp.isfinite(v0[2])):
            nf = wp.int32(1)

        i = w + n_workers
        while i < n_verts:
            v = verts[i]
            vx = v[0]
            vy = v[1]
            vz = v[2]
            if not (wp.isfinite(vx) and wp.isfinite(vy) and wp.isfinite(vz)):
                nf = wp.int32(1)
            mn_x = wp.min(mn_x, vx)
            mn_y = wp.min(mn_y, vy)
            mn_z = wp.min(mn_z, vz)
            mx_x = wp.max(mx_x, vx)
            mx_y = wp.max(mx_y, vy)
            mx_z = wp.max(mx_z, vz)
            sx += vx
            sy += vy
            sz += vz
            i += n_workers

        out_min[w] = wp.vec3d(mn_x, mn_y, mn_z)
        out_max[w] = wp.vec3d(mx_x, mx_y, mx_z)
        out_sum[w] = wp.vec3d(sx, sy, sz)
        out_nf[w] = nf

    @wp.kernel
    def _vertex_stats_stage2_kernel(
        in_min: wp.array(dtype=wp.vec3d),
        in_max: wp.array(dtype=wp.vec3d),
        in_sum: wp.array(dtype=wp.vec3d),
        in_nf: wp.array(dtype=wp.int32),
        n_in: wp.int32,
        n_s2: wp.int32,
        out_min: wp.array(dtype=wp.vec3d),
        out_max: wp.array(dtype=wp.vec3d),
        out_sum: wp.array(dtype=wp.vec3d),
        out_nf: wp.array(dtype=wp.int32),
    ) -> None:
        w = wp.tid()
        v0 = in_min[w]
        w0 = in_max[w]
        s0 = in_sum[w]
        mn_x = v0[0]
        mn_y = v0[1]
        mn_z = v0[2]
        mx_x = w0[0]
        mx_y = w0[1]
        mx_z = w0[2]
        sx = s0[0]
        sy = s0[1]
        sz = s0[2]
        nf = in_nf[w]

        i = w + n_s2
        while i < n_in:
            vi = in_min[i]
            wi = in_max[i]
            si = in_sum[i]
            mn_x = wp.min(mn_x, vi[0])
            mn_y = wp.min(mn_y, vi[1])
            mn_z = wp.min(mn_z, vi[2])
            mx_x = wp.max(mx_x, wi[0])
            mx_y = wp.max(mx_y, wi[1])
            mx_z = wp.max(mx_z, wi[2])
            sx += si[0]
            sy += si[1]
            sz += si[2]
            nf = nf | in_nf[i]
            i += n_s2

        out_min[w] = wp.vec3d(mn_x, mn_y, mn_z)
        out_max[w] = wp.vec3d(mx_x, mx_y, mx_z)
        out_sum[w] = wp.vec3d(sx, sy, sz)
        out_nf[w] = nf

    @wp.kernel
    def _vertex_stats_finalize_kernel(
        b_min: wp.array(dtype=wp.vec3d),
        b_max: wp.array(dtype=wp.vec3d),
        b_sum: wp.array(dtype=wp.vec3d),
        b_nf: wp.array(dtype=wp.int32),
        n_active: wp.int32,
        inv_n_verts: wp.float64,
        out_scalars: wp.array(dtype=wp.float64),
    ) -> None:
        v0 = b_min[0]
        w0 = b_max[0]
        s0 = b_sum[0]
        mn_x = v0[0]
        mn_y = v0[1]
        mn_z = v0[2]
        mx_x = w0[0]
        mx_y = w0[1]
        mx_z = w0[2]
        sx = s0[0]
        sy = s0[1]
        sz = s0[2]
        nf = b_nf[0]
        for i in range(1, n_active):
            vi = b_min[i]
            wi = b_max[i]
            si = b_sum[i]
            mn_x = wp.min(mn_x, vi[0])
            mn_y = wp.min(mn_y, vi[1])
            mn_z = wp.min(mn_z, vi[2])
            mx_x = wp.max(mx_x, wi[0])
            mx_y = wp.max(mx_y, wi[1])
            mx_z = wp.max(mx_z, wi[2])
            sx += si[0]
            sy += si[1]
            sz += si[2]
            nf = nf | b_nf[i]

        out_scalars[0] = mn_x
        out_scalars[1] = mn_y
        out_scalars[2] = mn_z
        out_scalars[3] = mx_x
        out_scalars[4] = mx_y
        out_scalars[5] = mx_z
        out_scalars[6] = sx * inv_n_verts
        out_scalars[7] = sy * inv_n_verts
        out_scalars[8] = sz * inv_n_verts
        out_scalars[11] = wp.float64(nf)

    @wp.kernel
    def _tri_metrics_reduce_kernel(
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        n_verts: wp.int32,
        n_tris: wp.int32,
        n_workers: wp.int32,
        scalars: wp.array(dtype=wp.float64),
        out_normals: wp.array(dtype=wp.vec3d),
        out_areas: wp.array(dtype=wp.float64),
        out_area_sum: wp.array(dtype=wp.float64),
        out_vol6_sum: wp.array(dtype=wp.float64),
        out_max_edge_sq: wp.array(dtype=wp.float64),
        out_flags: wp.array(dtype=wp.int32),
    ) -> None:
        w = wp.tid()
        c = wp.vec3d(scalars[6], scalars[7], scalars[8])
        half = wp.float64(0.5)
        eps = wp.float64(1.0e-30)
        zero = wp.float64(0.0)
        zvec = wp.vec3d(zero, zero, zero)

        sum_area = zero
        sum_vol6 = zero
        max_esq = zero
        flags = wp.int32(0)
        i = w
        while i < n_tris:
            t = tris[i]
            i0 = t[0]
            i1 = t[1]
            i2 = t[2]
            if (
                i0 < wp.int32(0)
                or i0 >= n_verts
                or i1 < wp.int32(0)
                or i1 >= n_verts
                or i2 < wp.int32(0)
                or i2 >= n_verts
            ):
                flags = flags | wp.int32(1)
                out_areas[i] = zero
                out_normals[i] = zvec
                i += n_workers
                continue
            if i0 == i1 or i1 == i2 or i2 == i0:
                flags = flags | wp.int32(2)

            v0 = verts[i0]
            v1 = verts[i1]
            v2 = verts[i2]
            e1 = v1 - v0
            e2 = v2 - v0
            e12 = v2 - v1

            e01_sq = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]
            e20_sq = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]
            e12_sq = e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]
            max_esq = wp.max(max_esq, wp.max(e01_sq, wp.max(e20_sq, e12_sq)))

            # Scale-normalized collinearity / vanishing-area check matching CPU validation
            e_scale = wp.max(
                wp.max(wp.abs(e1[0]), wp.max(wp.abs(e1[1]), wp.abs(e1[2]))),
                wp.max(wp.abs(e2[0]), wp.max(wp.abs(e2[1]), wp.abs(e2[2]))),
            )
            if e_scale <= zero:
                flags = flags | wp.int32(2)
            else:
                inv_es = wp.float64(1.0) / e_scale
                e1n = e1 * inv_es
                e2n = e2 * inv_es
                crn = wp.vec3d(
                    e1n[1] * e2n[2] - e1n[2] * e2n[1],
                    e1n[2] * e2n[0] - e1n[0] * e2n[2],
                    e1n[0] * e2n[1] - e1n[1] * e2n[0],
                )
                a2n_sq = crn[0] * crn[0] + crn[1] * crn[1] + crn[2] * crn[2]
                e1n_sq = e1n[0] * e1n[0] + e1n[1] * e1n[1] + e1n[2] * e1n[2]
                e2n_sq = e2n[0] * e2n[0] + e2n[1] * e2n[1] + e2n[2] * e2n[2]
                if not (a2n_sq > zero and a2n_sq > wp.float64(1.0e-28) * (e1n_sq * e2n_sq)):
                    flags = flags | wp.int32(2)

            cr = wp.vec3d(
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            )
            dbl_a = wp.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
            area = half * dbl_a
            out_areas[i] = area
            if dbl_a > eps:
                inv_d = wp.float64(1.0) / dbl_a
                out_normals[i] = wp.vec3d(cr[0] * inv_d, cr[1] * inv_d, cr[2] * inv_d)
            else:
                out_normals[i] = zvec
            sum_area += area

            w0 = v0 - c
            w1 = v1 - c
            w2 = v2 - c
            c12 = wp.vec3d(
                w1[1] * w2[2] - w1[2] * w2[1],
                w1[2] * w2[0] - w1[0] * w2[2],
                w1[0] * w2[1] - w1[1] * w2[0],
            )
            sum_vol6 += w0[0] * c12[0] + w0[1] * c12[1] + w0[2] * c12[2]
            i += n_workers

        out_area_sum[w] = sum_area
        out_vol6_sum[w] = sum_vol6
        out_max_edge_sq[w] = max_esq
        out_flags[w] = flags

    @wp.kernel
    def _tri_metrics_stage2_kernel(
        in_area: wp.array(dtype=wp.float64),
        in_vol6: wp.array(dtype=wp.float64),
        in_mesq: wp.array(dtype=wp.float64),
        in_flags: wp.array(dtype=wp.int32),
        n_in: wp.int32,
        n_s2: wp.int32,
        out_area: wp.array(dtype=wp.float64),
        out_vol6: wp.array(dtype=wp.float64),
        out_mesq: wp.array(dtype=wp.float64),
        out_flags: wp.array(dtype=wp.int32),
    ) -> None:
        w = wp.tid()
        sa = wp.float64(0.0)
        sv = wp.float64(0.0)
        me = wp.float64(0.0)
        fl = wp.int32(0)
        i = w
        while i < n_in:
            sa += in_area[i]
            sv += in_vol6[i]
            me = wp.max(me, in_mesq[i])
            fl = fl | in_flags[i]
            i += n_s2
        out_area[w] = sa
        out_vol6[w] = sv
        out_mesq[w] = me
        out_flags[w] = fl

    @wp.kernel
    def _tri_metrics_finalize_kernel(
        b_area: wp.array(dtype=wp.float64),
        b_vol6: wp.array(dtype=wp.float64),
        b_mesq: wp.array(dtype=wp.float64),
        b_flags: wp.array(dtype=wp.int32),
        n_active: wp.int32,
        out_scalars: wp.array(dtype=wp.float64),
    ) -> None:
        sa = wp.float64(0.0)
        sv = wp.float64(0.0)
        me = wp.float64(0.0)
        fl = wp.int32(0)
        for i in range(n_active):
            sa += b_area[i]
            sv += b_vol6[i]
            me = wp.max(me, b_mesq[i])
            fl = fl | b_flags[i]
        out_scalars[9] = sa
        out_scalars[10] = sv / wp.float64(6.0)
        out_scalars[12] = me
        out_scalars[13] = wp.float64(fl)

    @wp.kernel
    def _center_verts_f32_from_scalars_kernel(
        verts: wp.array(dtype=wp.vec3d),
        scalars: wp.array(dtype=wp.float64),
        out_pts_f32: wp.array(dtype=wp.vec3f),
    ) -> None:
        i = wp.tid()
        if scalars[11] != wp.float64(0.0):
            out_pts_f32[i] = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            return
        ox = wp.float64(0.5) * (scalars[0] + scalars[3])
        oy = wp.float64(0.5) * (scalars[1] + scalars[4])
        oz = wp.float64(0.5) * (scalars[2] + scalars[5])
        v = verts[i]
        out_pts_f32[i] = wp.vec3f(
            wp.float32(v[0] - ox),
            wp.float32(v[1] - oy),
            wp.float32(v[2] - oz),
        )

    @wp.kernel
    def _center_verts_init_uf_meta_kernel(
        verts: wp.array(dtype=wp.vec3d),
        scalars: wp.array(dtype=wp.float64),
        out_pts_f32: wp.array(dtype=wp.vec3f),
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
        meta_i32: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        v_parent[i] = i
        v_used[i] = wp.int32(0)
        if i == wp.int32(0):
            meta_i32[0] = wp.int32(0)
            meta_i32[1] = wp.int32(0)
            meta_i32[2] = wp.int32(0)
            meta_i32[3] = wp.int32(0)
        if scalars[11] != wp.float64(0.0):
            out_pts_f32[i] = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            return
        ox = wp.float64(0.5) * (scalars[0] + scalars[3])
        oy = wp.float64(0.5) * (scalars[1] + scalars[4])
        oz = wp.float64(0.5) * (scalars[2] + scalars[5])
        v = verts[i]
        out_pts_f32[i] = wp.vec3f(
            wp.float32(v[0] - ox),
            wp.float32(v[1] - oy),
            wp.float32(v[2] - oz),
        )

    @wp.kernel
    def _center_verts_f32_kernel(
        verts: wp.array(dtype=wp.vec3d),
        origin: wp.vec3d,
        out_pts_f32: wp.array(dtype=wp.vec3f),
    ) -> None:
        i = wp.tid()
        v = verts[i]
        out_pts_f32[i] = wp.vec3f(
            wp.float32(v[0] - origin[0]),
            wp.float32(v[1] - origin[1]),
            wp.float32(v[2] - origin[2]),
        )

    @wp.kernel
    def _flip_winding_kernel(
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
    ) -> None:
        i = wp.tid()
        t = tris[i]
        tris[i] = wp.vec3i(t[0], t[2], t[1])
        n = tri_normals[i]
        tri_normals[i] = wp.vec3d(-n[0], -n[1], -n[2])

    @wp.kernel
    def _flip_winding_masked_kernel(
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        tri_flip_u8: wp.array(dtype=wp.uint8),
    ) -> None:
        i = wp.tid()
        if tri_flip_u8[i] != wp.uint8(0):
            t = tris[i]
            tris[i] = wp.vec3i(t[0], t[2], t[1])
            n = tri_normals[i]
            tri_normals[i] = wp.vec3d(-n[0], -n[1], -n[2])

    @wp.kernel
    def _build_pen_pts_kernel(
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        n_verts: wp.int32,
        out_pts: wp.array(dtype=wp.vec3d),
    ) -> None:
        tid = wp.tid()
        if tid < n_verts:
            out_pts[tid] = verts[tid]
        else:
            t = tris[tid - n_verts]
            inv3 = wp.float64(1.0) / wp.float64(3.0)
            out_pts[tid] = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * inv3

    @wp.kernel
    def _pack_half_edges_kernel(
        tris: wp.array(dtype=wp.vec3i),
        shift: wp.int32,
        out_keys: wp.array(dtype=wp.uint64),
        out_vals: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        i0 = t[0]
        i1 = t[1]
        i2 = t[2]
        sh = wp.uint64(shift)

        base = tid * wp.int32(3)
        lo0 = wp.uint64(wp.min(i0, i1))
        hi0 = wp.uint64(wp.max(i0, i1))
        d0 = wp.int32(0)
        if i0 < i1:
            d0 = wp.int32(1)
        out_keys[base] = (lo0 << sh) | hi0
        out_vals[base] = (tid << wp.int32(3)) | wp.int32(0) | d0

        lo1 = wp.uint64(wp.min(i1, i2))
        hi1 = wp.uint64(wp.max(i1, i2))
        d1 = wp.int32(0)
        if i1 < i2:
            d1 = wp.int32(1)
        out_keys[base + wp.int32(1)] = (lo1 << sh) | hi1
        out_vals[base + wp.int32(1)] = (tid << wp.int32(3)) | wp.int32(2) | d1

        lo2 = wp.uint64(wp.min(i2, i0))
        hi2 = wp.uint64(wp.max(i2, i0))
        d2 = wp.int32(0)
        if i2 < i0:
            d2 = wp.int32(1)
        out_keys[base + wp.int32(2)] = (lo2 << sh) | hi2
        out_vals[base + wp.int32(2)] = (tid << wp.int32(3)) | wp.int32(4) | d2

    @wp.kernel
    def _pack_half_edges_and_uf_unite_kernel(
        tris: wp.array(dtype=wp.vec3i),
        shift: wp.int32,
        out_keys: wp.array(dtype=wp.uint64),
        out_vals: wp.array(dtype=wp.int32),
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        i0 = t[0]
        i1 = t[1]
        i2 = t[2]
        sh = wp.uint64(shift)

        base = tid * wp.int32(3)
        lo0 = wp.uint64(wp.min(i0, i1))
        hi0 = wp.uint64(wp.max(i0, i1))
        d0 = wp.int32(1) if i0 < i1 else wp.int32(0)
        out_keys[base] = (lo0 << sh) | hi0
        out_vals[base] = (tid << wp.int32(3)) | wp.int32(0) | d0

        lo1 = wp.uint64(wp.min(i1, i2))
        hi1 = wp.uint64(wp.max(i1, i2))
        d1 = wp.int32(1) if i1 < i2 else wp.int32(0)
        out_keys[base + wp.int32(1)] = (lo1 << sh) | hi1
        out_vals[base + wp.int32(1)] = (tid << wp.int32(3)) | wp.int32(2) | d1

        lo2 = wp.uint64(wp.min(i2, i0))
        hi2 = wp.uint64(wp.max(i2, i0))
        d2 = wp.int32(1) if i2 < i0 else wp.int32(0)
        out_keys[base + wp.int32(2)] = (lo2 << sh) | hi2
        out_vals[base + wp.int32(2)] = (tid << wp.int32(3)) | wp.int32(4) | d2

        one = wp.int32(1)
        if v_used[i0] == wp.int32(0):
            wp.atomic_max(v_used, i0, one)
        if v_used[i1] == wp.int32(0):
            wp.atomic_max(v_used, i1, one)
        if v_used[i2] == wp.int32(0):
            wp.atomic_max(v_used, i2, one)
        _uf_unite(v_parent, i0, i1)
        _uf_unite(v_parent, i1, i2)

    @wp.kernel
    def _check_watertight_pairs_kernel(
        sorted_keys: wp.array(dtype=wp.uint64),
        sorted_vals: wp.array(dtype=wp.int32),
        out_not_wt: wp.array(dtype=wp.int32),
    ) -> None:
        k = wp.tid()
        i = k * wp.int32(2)
        k0 = sorted_keys[i]
        k1 = sorted_keys[i + wp.int32(1)]
        if k0 != k1:
            wp.atomic_max(out_not_wt, 0, wp.int32(1))
            return
        if k > wp.int32(0) and k0 == sorted_keys[i - wp.int32(1)]:
            wp.atomic_max(out_not_wt, 0, wp.int32(1))
            return
        if (sorted_vals[i] & wp.int32(1)) == (sorted_vals[i + wp.int32(1)] & wp.int32(1)):
            wp.atomic_max(out_not_wt, 0, wp.int32(1))

    @wp.kernel
    def _init_crease_uf_kernel(
        parent: wp.array(dtype=wp.int32),
        crease_u8: wp.array(dtype=wp.uint8),
    ) -> None:
        t = wp.tid()
        parent[t] = t
        b = t * wp.int32(3)
        one = wp.uint8(1)
        crease_u8[b] = one
        crease_u8[b + wp.int32(1)] = one
        crease_u8[b + wp.int32(2)] = one

    @wp.kernel
    def _smooth_edges_and_unite_kernel(
        sorted_keys: wp.array(dtype=wp.uint64),
        sorted_vals: wp.array(dtype=wp.int32),
        m_edges: wp.int32,
        tri_normals: wp.array(dtype=wp.vec3d),
        cos_thr: wp.float64,
        crease_u8: wp.array(dtype=wp.uint8),
        parent: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        if i + wp.int32(1) >= m_edges:
            return
        ki = sorted_keys[i]
        if sorted_keys[i + wp.int32(1)] != ki:
            return
        if i > wp.int32(0) and sorted_keys[i - wp.int32(1)] == ki:
            return
        if i + wp.int32(2) < m_edges and sorted_keys[i + wp.int32(2)] == ki:
            return

        v1 = sorted_vals[i]
        t1 = v1 >> wp.int32(3)
        e1 = (v1 >> wp.int32(1)) & wp.int32(3)
        v2 = sorted_vals[i + wp.int32(1)]
        t2 = v2 >> wp.int32(3)
        e2 = (v2 >> wp.int32(1)) & wp.int32(3)

        n1 = tri_normals[t1]
        n2 = tri_normals[t2]
        d = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
        if d >= cos_thr:
            crease_u8[t1 * wp.int32(3) + e1] = wp.uint8(0)
            crease_u8[t2 * wp.int32(3) + e2] = wp.uint8(0)
            _uf_unite(parent, t1, t2)

    @wp.kernel
    def _uf_compress_kernel(parent: wp.array(dtype=wp.int32)) -> None:
        t = wp.tid()
        r = parent[t]
        while r != parent[r]:
            r = parent[r]
        parent[t] = r

    @wp.kernel
    def _pack_vg_keys_kernel(
        tris: wp.array(dtype=wp.vec3i),
        parent: wp.array(dtype=wp.int32),
        shift_t: wp.int32,
        out_keys: wp.array(dtype=wp.uint64),
        out_vals: wp.array(dtype=wp.int32),
    ) -> None:
        t = wp.tid()
        tri = tris[t]
        g = wp.uint64(parent[t])
        sh = wp.uint64(shift_t)
        base = t * wp.int32(3)
        t_sh = t << wp.int32(2)

        out_keys[base] = (wp.uint64(tri[0]) << sh) | g
        out_vals[base] = t_sh | wp.int32(0)

        out_keys[base + wp.int32(1)] = (wp.uint64(tri[1]) << sh) | g
        out_vals[base + wp.int32(1)] = t_sh | wp.int32(1)

        out_keys[base + wp.int32(2)] = (wp.uint64(tri[2]) << sh) | g
        out_vals[base + wp.int32(2)] = t_sh | wp.int32(2)

    @wp.kernel
    def _smooth_normals_from_runs_kernel(
        vg_keys: wp.array(dtype=wp.uint64),
        vg_vals: wp.array(dtype=wp.int32),
        m_corners: wp.int32,
        tri_normals: wp.array(dtype=wp.vec3d),
        tri_areas: wp.array(dtype=wp.float64),
        out_s0: wp.array(dtype=wp.vec3d),
        out_s1: wp.array(dtype=wp.vec3d),
        out_s2: wp.array(dtype=wp.vec3d),
    ) -> None:
        i = wp.tid()
        key = vg_keys[i]
        if i > wp.int32(0) and vg_keys[i - wp.int32(1)] == key:
            return

        ax = wp.float64(0.0)
        ay = wp.float64(0.0)
        az = wp.float64(0.0)
        two = wp.float64(2.0)

        j = i
        while j < m_corners and vg_keys[j] == key:
            t = vg_vals[j] >> wp.int32(2)
            w2a = two * tri_areas[t]
            tn = tri_normals[t]
            ax += w2a * tn[0]
            ay += w2a * tn[1]
            az += w2a * tn[2]
            j += wp.int32(1)
        run_end = j

        nrm = wp.sqrt(ax * ax + ay * ay + az * az)
        sx = wp.float64(0.0)
        sy = wp.float64(0.0)
        sz = wp.float64(0.0)
        if nrm > wp.float64(1.0e-30):
            inv_n = wp.float64(1.0) / nrm
            sx = ax * inv_n
            sy = ay * inv_n
            sz = az * inv_n
        svec = wp.vec3d(sx, sy, sz)

        j = i
        while j < run_end:
            val = vg_vals[j]
            t = val >> wp.int32(2)
            slot = val & wp.int32(3)
            tn = tri_normals[t]
            align = sx * tn[0] + sy * tn[1] + sz * tn[2]
            out_n = tn if align < wp.float64(0.5) else svec
            if slot == wp.int32(0):
                out_s0[t] = out_n
            elif slot == wp.int32(1):
                out_s1[t] = out_n
            else:
                out_s2[t] = out_n
            j += wp.int32(1)

    # --- GPU Longest-Edge Midpoint Subdivision Kernels (1 D2H sync per round!) ---
    @wp.kernel
    def _subdiv_init_meta_kernel(
        meta: wp.array(dtype=wp.int32),
        n_v_orig: wp.int32,
    ) -> None:
        meta[0] = wp.int32(0)
        meta[1] = n_v_orig

    @wp.kernel
    def _subdiv_reset_cnt_kernel(meta: wp.array(dtype=wp.int32)) -> None:
        meta[0] = wp.int32(0)

    @wp.kernel
    def _subdiv_mark_kernel(
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        thr_sq: wp.float64,
        shift: wp.int32,
        max_n_big: wp.int32,
        meta: wp.array(dtype=wp.int32),
        out_tri_idx: wp.array(dtype=wp.int32),
        out_l_idx: wp.array(dtype=wp.int32),
        out_ekeys: wp.array(dtype=wp.uint64),
        out_evals: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        t = tris[i]
        v0 = verts[t[0]]
        v1 = verts[t[1]]
        v2 = verts[t[2]]
        d01 = v1 - v0
        e01 = d01[0] * d01[0] + d01[1] * d01[1] + d01[2] * d01[2]
        d12 = v2 - v1
        e12 = d12[0] * d12[0] + d12[1] * d12[1] + d12[2] * d12[2]
        d20 = v0 - v2
        e20 = d20[0] * d20[0] + d20[1] * d20[1] + d20[2] * d20[2]

        l_idx = wp.int32(0)
        lsq = e01
        if e12 > lsq:
            l_idx = wp.int32(1)
            lsq = e12
        if e20 > lsq:
            l_idx = wp.int32(2)
            lsq = e20

        if lsq > thr_sq:
            slot = wp.atomic_add(meta, 0, wp.int32(1))
            if slot < max_n_big:
                out_tri_idx[slot] = i
                out_l_idx[slot] = l_idx
                i0 = t[0]
                i1 = t[1]
                if l_idx == wp.int32(1):
                    i0 = t[1]
                    i1 = t[2]
                elif l_idx == wp.int32(2):
                    i0 = t[2]
                    i1 = t[0]
                sh = wp.uint64(shift)
                lo = wp.uint64(wp.min(i0, i1))
                hi = wp.uint64(wp.max(i0, i1))
                out_ekeys[slot] = (lo << sh) | hi
                out_evals[slot] = slot

    @wp.kernel
    def _subdiv_mark_heads_kernel(
        ekeys: wp.array(dtype=wp.uint64),
        out_is_head: wp.array(dtype=wp.int32),
    ) -> None:
        k = wp.tid()
        if k == wp.int32(0) or ekeys[k] != ekeys[k - wp.int32(1)]:
            out_is_head[k] = wp.int32(1)
        else:
            out_is_head[k] = wp.int32(0)

    @wp.kernel
    def _subdiv_scatter_mids_kernel(
        evals: wp.array(dtype=wp.int32),
        is_head: wp.array(dtype=wp.int32),
        head_scan: wp.array(dtype=wp.int32),
        tri_idx: wp.array(dtype=wp.int32),
        l_idx: wp.array(dtype=wp.int32),
        n_big: wp.int32,
        meta: wp.array(dtype=wp.int32),
        tris: wp.array(dtype=wp.vec3i),
        verts: wp.array(dtype=wp.vec3d),
        out_mid_vert: wp.array(dtype=wp.int32),
    ) -> None:
        k = wp.tid()
        n_v_cur = meta[1]
        slot = evals[k]
        im = n_v_cur + (head_scan[k] - wp.int32(1))
        out_mid_vert[slot] = im
        if is_head[k] != wp.int32(0):
            ti = tri_idx[slot]
            li = l_idx[slot]
            t = tris[ti]
            i0 = t[0]
            i1 = t[1]
            if li == wp.int32(1):
                i0 = t[1]
                i1 = t[2]
            elif li == wp.int32(2):
                i0 = t[2]
                i1 = t[0]
            verts[im] = wp.float64(0.5) * (verts[i0] + verts[i1])

    @wp.kernel
    def _subdiv_emit_tris_and_bump_nv_kernel(
        tri_idx: wp.array(dtype=wp.int32),
        l_idx: wp.array(dtype=wp.int32),
        mid_vert: wp.array(dtype=wp.int32),
        head_scan: wp.array(dtype=wp.int32),
        n_big: wp.int32,
        n_t_cur: wp.int32,
        meta: wp.array(dtype=wp.int32),
        tris: wp.array(dtype=wp.vec3i),
    ) -> None:
        slot = wp.tid()
        if slot == wp.int32(0):
            meta[1] = meta[1] + head_scan[n_big - wp.int32(1)]
        ti = tri_idx[slot]
        li = l_idx[slot]
        im = mid_vert[slot]
        t = tris[ti]
        i0 = t[0]
        i1 = t[1]
        i2 = t[2]
        if li == wp.int32(1):
            i0 = t[1]
            i1 = t[2]
            i2 = t[0]
        elif li == wp.int32(2):
            i0 = t[2]
            i1 = t[0]
            i2 = t[1]
        tris[ti] = wp.vec3i(i0, im, i2)
        tris[n_t_cur + slot] = wp.vec3i(im, i1, i2)

    # --- GPU Connected Components Kernels ---
    @wp.kernel
    def _init_vert_uf_kernel(
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
    ) -> None:
        v = wp.tid()
        v_parent[v] = v
        v_used[v] = wp.int32(0)

    @wp.kernel
    def _vert_uf_unite_kernel(
        tris: wp.array(dtype=wp.vec3i),
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        i0 = t[0]
        i1 = t[1]
        i2 = t[2]
        one = wp.int32(1)
        if v_used[i0] == wp.int32(0):
            wp.atomic_max(v_used, i0, one)
        if v_used[i1] == wp.int32(0):
            wp.atomic_max(v_used, i1, one)
        if v_used[i2] == wp.int32(0):
            wp.atomic_max(v_used, i2, one)
        _uf_unite(v_parent, i0, i1)
        _uf_unite(v_parent, i1, i2)

    @wp.kernel
    def _collect_comp_roots_kernel(
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
        n_cc_buf: wp.array(dtype=wp.int32),
        out_rep_v: wp.array(dtype=wp.int32),
        out_root_to_cid: wp.array(dtype=wp.int32),
    ) -> None:
        v = wp.tid()
        if v_used[v] != wp.int32(0) and v_parent[v] == v:
            cid = wp.atomic_add(n_cc_buf, 0, wp.int32(1))
            out_rep_v[cid] = v
            out_root_to_cid[v] = cid

    @wp.kernel
    def _reset_fused_meta_kernel(meta_i32: wp.array(dtype=wp.int32)) -> None:
        meta_i32[0] = wp.int32(0)  # not_watertight
        meta_i32[1] = wp.int32(0)  # n_cc
        meta_i32[2] = wp.int32(0)  # rep_v_0
        meta_i32[3] = wp.int32(0)  # has_unused_v

    @wp.kernel
    def _collect_comp_roots_fused_kernel(
        v_parent: wp.array(dtype=wp.int32),
        v_used: wp.array(dtype=wp.int32),
        meta_i32: wp.array(dtype=wp.int32),
        out_rep_v: wp.array(dtype=wp.int32),
        out_root_to_cid: wp.array(dtype=wp.int32),
    ) -> None:
        v = wp.tid()
        if v_used[v] == wp.int32(0):
            if meta_i32[3] == wp.int32(0):
                wp.atomic_max(meta_i32, 3, wp.int32(1))
            return
        if v_parent[v] == v:
            cid = wp.atomic_add(meta_i32, 1, wp.int32(1))
            out_rep_v[cid] = v
            out_root_to_cid[v] = cid
            if cid == wp.int32(0):
                meta_i32[2] = v

    @wp.kernel
    def _batch_compute_slab_vmax_f32_kernel(
        miss_t_prefix: wp.array(dtype=wp.int32),
        miss_v_off: wp.array(dtype=wp.int32),
        miss_t_off: wp.array(dtype=wp.int32),
        n_miss: wp.int32,
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        out_pack_vmax: wp.array(dtype=wp.float32),
    ) -> None:
        """Compute per-vertex max incident edge length across all newly packed slab parts in ONE launch."""
        gid = wp.tid()
        lo = wp.int32(0)
        hi = n_miss - wp.int32(1)
        while lo < hi:
            mid = (lo + hi + wp.int32(1)) >> wp.int32(1)
            if miss_t_prefix[mid] <= gid:
                lo = mid
            else:
                hi = mid - wp.int32(1)
        loc_t = gid - miss_t_prefix[lo]
        vo = miss_v_off[lo]
        to = miss_t_off[lo]
        tri = pack_tris_i32[to + loc_t]
        i0 = vo + tri[0]
        i1 = vo + tri[1]
        i2 = vo + tri[2]
        v0 = pack_verts_f64[i0]
        v1 = pack_verts_f64[i1]
        v2 = pack_verts_f64[i2]
        d01 = v1 - v0
        d12 = v2 - v1
        d20 = v0 - v2
        l01 = wp.float32(wp.sqrt(d01[0] * d01[0] + d01[1] * d01[1] + d01[2] * d01[2]) * wp.float64(1.000001))
        l12 = wp.float32(wp.sqrt(d12[0] * d12[0] + d12[1] * d12[1] + d12[2] * d12[2]) * wp.float64(1.000001))
        l20 = wp.float32(wp.sqrt(d20[0] * d20[0] + d20[1] * d20[1] + d20[2] * d20[2]) * wp.float64(1.000001))
        e0 = wp.max(l01, l20)
        e1 = wp.max(l01, l12)
        e2 = wp.max(l12, l20)
        if e0 > out_pack_vmax[i0]:
            wp.atomic_max(out_pack_vmax, i0, e0)
        if e1 > out_pack_vmax[i1]:
            wp.atomic_max(out_pack_vmax, i1, e1)
        if e2 > out_pack_vmax[i2]:
            wp.atomic_max(out_pack_vmax, i2, e2)

    @wp.kernel
    def _tri_comp_ids_kernel(
        tris: wp.array(dtype=wp.vec3i),
        v_parent: wp.array(dtype=wp.int32),
        root_to_cid: wp.array(dtype=wp.int32),
        out_tri_cc: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        out_tri_cc[tid] = root_to_cid[v_parent[t[0]]]

    @wp.kernel
    def _comp_signed_vols_kernel(
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        v_parent: wp.array(dtype=wp.int32),
        root_to_cid: wp.array(dtype=wp.int32),
        center: wp.vec3d,
        out_cc_vols: wp.array(dtype=wp.float64),
        out_rep_tri: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        cid = root_to_cid[v_parent[t[0]]]
        v0 = verts[t[0]]
        v1 = verts[t[1]]
        v2 = verts[t[2]]
        w0 = v0 - center
        w1 = v1 - center
        w2 = v2 - center
        c12 = wp.vec3d(
            w1[1] * w2[2] - w1[2] * w2[1],
            w1[2] * w2[0] - w1[0] * w2[2],
            w1[0] * w2[1] - w1[1] * w2[0],
        )
        vol6 = w0[0] * c12[0] + w0[1] * c12[1] + w0[2] * c12[2]
        wp.atomic_add(out_cc_vols, cid, vol6)
        e0 = v1 - v0
        e1 = v2 - v0
        cr = wp.vec3d(
            e0[1] * e1[2] - e0[2] * e1[1],
            e0[2] * e1[0] - e0[0] * e1[2],
            e0[0] * e1[1] - e0[1] * e1[0],
        )
        if cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] > wp.float64(1.0e-24):
            wp.atomic_min(out_rep_tri, cid, tid)

    _PREP_KERNELS = {
        "vertex_stats_reduce": _vertex_stats_reduce_kernel,
        "vertex_stats_stage2": _vertex_stats_stage2_kernel,
        "vertex_stats_finalize": _vertex_stats_finalize_kernel,
        "tri_metrics_reduce": _tri_metrics_reduce_kernel,
        "tri_metrics_stage2": _tri_metrics_stage2_kernel,
        "tri_metrics_finalize": _tri_metrics_finalize_kernel,
        "center_verts_f32_from_scalars": _center_verts_f32_from_scalars_kernel,
        "center_verts_init_uf_meta": _center_verts_init_uf_meta_kernel,
        "center_verts_f32": _center_verts_f32_kernel,
        "flip_winding": _flip_winding_kernel,
        "flip_winding_masked": _flip_winding_masked_kernel,
        "build_pen_pts": _build_pen_pts_kernel,
        "pack_half_edges": _pack_half_edges_kernel,
        "pack_half_edges_and_uf_unite": _pack_half_edges_and_uf_unite_kernel,
        "check_watertight_pairs": _check_watertight_pairs_kernel,
        "init_crease_uf": _init_crease_uf_kernel,
        "smooth_edges_and_unite": _smooth_edges_and_unite_kernel,
        "uf_compress": _uf_compress_kernel,
        "pack_vg_keys": _pack_vg_keys_kernel,
        "smooth_normals_from_runs": _smooth_normals_from_runs_kernel,
        "subdiv_init_meta": _subdiv_init_meta_kernel,
        "subdiv_reset_cnt": _subdiv_reset_cnt_kernel,
        "subdiv_mark": _subdiv_mark_kernel,
        "subdiv_mark_heads": _subdiv_mark_heads_kernel,
        "subdiv_scatter_mids": _subdiv_scatter_mids_kernel,
        "subdiv_emit_tris_and_bump_nv": _subdiv_emit_tris_and_bump_nv_kernel,
        "init_vert_uf": _init_vert_uf_kernel,
        "vert_uf_unite": _vert_uf_unite_kernel,
        "collect_comp_roots": _collect_comp_roots_kernel,
        "reset_fused_meta": _reset_fused_meta_kernel,
        "collect_comp_roots_fused": _collect_comp_roots_fused_kernel,
        "batch_compute_slab_vmax_f32": _batch_compute_slab_vmax_f32_kernel,
        "comp_signed_vols": _comp_signed_vols_kernel,
        "tri_comp_ids": _tri_comp_ids_kernel,
    }
    return _PREP_KERNELS


def _get_scratch(device: str) -> dict[str, Any]:
    cache = getattr(_PREP_TLS, "by_device", None)
    if cache is None:
        cache = {}
        _PREP_TLS.by_device = cache
    st = cache.get(device)
    if st is None:
        is_cuda = str(device).startswith("cuda")
        h_scalars = wp.empty(14, dtype=wp.float64, device="cpu", pinned=is_cuda)
        h_meta_i32 = wp.empty(4, dtype=wp.int32, device="cpu", pinned=is_cuda)
        st = {
            "v_min": wp.empty(_VERTEX_REDUCE_MAX, dtype=wp.vec3d, device=device),
            "v_max": wp.empty(_VERTEX_REDUCE_MAX, dtype=wp.vec3d, device=device),
            "v_sum": wp.empty(_VERTEX_REDUCE_MAX, dtype=wp.vec3d, device=device),
            "v_nf": wp.empty(_VERTEX_REDUCE_MAX, dtype=wp.int32, device=device),
            "v_min2": wp.empty(_STAGE2_WORKERS, dtype=wp.vec3d, device=device),
            "v_max2": wp.empty(_STAGE2_WORKERS, dtype=wp.vec3d, device=device),
            "v_sum2": wp.empty(_STAGE2_WORKERS, dtype=wp.vec3d, device=device),
            "v_nf2": wp.empty(_STAGE2_WORKERS, dtype=wp.int32, device=device),
            "t_area": wp.empty(_TRI_REDUCE_MAX, dtype=wp.float64, device=device),
            "t_vol6": wp.empty(_TRI_REDUCE_MAX, dtype=wp.float64, device=device),
            "t_mesq": wp.empty(_TRI_REDUCE_MAX, dtype=wp.float64, device=device),
            "t_flags": wp.empty(_TRI_REDUCE_MAX, dtype=wp.int32, device=device),
            "t_area2": wp.empty(_STAGE2_WORKERS, dtype=wp.float64, device=device),
            "t_vol62": wp.empty(_STAGE2_WORKERS, dtype=wp.float64, device=device),
            "t_mesq2": wp.empty(_STAGE2_WORKERS, dtype=wp.float64, device=device),
            "t_flags2": wp.empty(_STAGE2_WORKERS, dtype=wp.int32, device=device),
            "scalars": wp.empty(14, dtype=wp.float64, device=device),
            "h_scalars": h_scalars,
            "h_scalars_np": h_scalars.numpy(),
            "meta_i32": wp.empty(4, dtype=wp.int32, device=device),
            "h_meta_i32": h_meta_i32,
            "h_meta_i32_np": h_meta_i32.numpy(),
            "flag_i32": wp.empty(1, dtype=wp.int32, device=device),
            "sub_meta": wp.empty(2, dtype=wp.int32, device=device),
            "sub_cap": 0,
            "he_cap": 0,
            "uf_cap": 0,
            "vg_cap": 0,
        }
        cache[device] = st
    return st


def _ensure_he_scratch(st: dict[str, Any], m_edges: int, device: str) -> None:
    if st["he_cap"] >= m_edges:
        return
    c = max(65_536, int(m_edges * 1.25))
    st["he_keys"] = wp.empty(2 * c, dtype=wp.uint64, device=device)
    st["he_vals"] = wp.empty(2 * c, dtype=wp.int32, device=device)
    st["he_cap"] = c


def _ensure_vg_scratch(st: dict[str, Any], m_edges: int, device: str) -> None:
    if st["vg_cap"] >= m_edges:
        return
    c = max(65_536, int(m_edges * 1.25))
    st["vg_keys"] = wp.empty(2 * c, dtype=wp.uint64, device=device)
    st["vg_vals"] = wp.empty(2 * c, dtype=wp.int32, device=device)
    st["vg_cap"] = c


def _ensure_uf_scratch(st: dict[str, Any], n_verts: int, device: str) -> None:
    if st["uf_cap"] >= n_verts:
        return
    c = max(32_768, int(n_verts * 1.25))
    st["uf_parent"] = wp.empty(c, dtype=wp.int32, device=device)
    st["uf_used"] = wp.empty(c, dtype=wp.int32, device=device)
    st["uf_rep_v"] = wp.empty(c, dtype=wp.int32, device=device)
    st["uf_root_to_cid"] = wp.empty(c, dtype=wp.int32, device=device)
    st["uf_cap"] = c


def _ensure_subdiv_scratch(st: dict[str, Any], cap: int, device: str) -> None:
    if st["sub_cap"] >= cap:
        return
    c = max(24_000, int(cap))
    st["sub_ekeys"] = wp.empty(2 * c, dtype=wp.uint64, device=device)
    st["sub_evals"] = wp.empty(2 * c, dtype=wp.int32, device=device)
    st["sub_tri_idx"] = wp.empty(c, dtype=wp.int32, device=device)
    st["sub_l_idx"] = wp.empty(c, dtype=wp.int32, device=device)
    st["sub_is_head"] = wp.empty(c, dtype=wp.int32, device=device)
    st["sub_head_scan"] = wp.empty(c, dtype=wp.int32, device=device)
    st["sub_mid_vert"] = wp.empty(c, dtype=wp.int32, device=device)
    st["sub_cap"] = c


def _view_indices_as_vec3i(wp_indices: Any, n_tris: int) -> Any:
    """Zero-copy `wp.vec3i` view over a contiguous `(3 * n_tris,)` `wp.int32` array."""
    return wp_indices.reshape((n_tris, 3)).view(wp.vec3i)


def gpu_read_prep_scalars(device: str) -> dict[str, Any]:
    """Read back the 14-float64 scalar summary queued by `gpu_prep_mesh_geometry`."""
    st = _get_scratch(device)
    wp.copy(st["h_scalars"], st["scalars"], count=14)
    wp.synchronize_device(device)
    scalars = st["h_scalars_np"]
    tri_flags = int(scalars[13])
    return {
        "aabb_min_mm": np.array(scalars[0:3], dtype=np.float64, copy=True),
        "aabb_max_mm": np.array(scalars[3:6], dtype=np.float64, copy=True),
        "mean_c_mm": np.array(scalars[6:9], dtype=np.float64, copy=True),
        "surface_area_mm2": float(scalars[9]),
        "signed_volume_mm3": float(scalars[10]),
        "nonfinite": bool(scalars[11] != 0.0),
        "max_edge_sq": float(scalars[12]),
        "has_oob": bool(tri_flags & 1),
        "has_degen": bool(tri_flags & 2),
    }


def _enqueue_prep_metrics(
    wp_verts_f64: Any,
    wp_tris_i32: Any,
    n_v: int,
    n_t: int,
    wp_tri_normals: Any,
    wp_tri_areas: Any,
    k: dict[str, Any],
    st: dict[str, Any],
    device: str,
) -> None:
    # Single-stage finalize for <=8k verts / <=16k tris saves 2 kernel launches per part
    if n_v <= 8_192:
        n_vw = min(n_v, 128)
        wp.launch(
            k["vertex_stats_reduce"],
            dim=n_vw,
            inputs=[wp_verts_f64, wp.int32(n_v), wp.int32(n_vw), st["v_min"], st["v_max"], st["v_sum"], st["v_nf"]],
            device=device,
        )
        wp.launch(
            k["vertex_stats_finalize"],
            dim=1,
            inputs=[st["v_min"], st["v_max"], st["v_sum"], st["v_nf"], wp.int32(n_vw), wp.float64(1.0 / n_v), st["scalars"]],
            device=device,
        )
    else:
        n_vw = min(n_v, _VERTEX_REDUCE_MAX)
        n_vs2 = _STAGE2_WORKERS
        wp.launch(
            k["vertex_stats_reduce"],
            dim=n_vw,
            inputs=[wp_verts_f64, wp.int32(n_v), wp.int32(n_vw), st["v_min"], st["v_max"], st["v_sum"], st["v_nf"]],
            device=device,
        )
        wp.launch(
            k["vertex_stats_stage2"],
            dim=n_vs2,
            inputs=[
                st["v_min"], st["v_max"], st["v_sum"], st["v_nf"],
                wp.int32(n_vw), wp.int32(n_vs2),
                st["v_min2"], st["v_max2"], st["v_sum2"], st["v_nf2"],
            ],
            device=device,
        )
        wp.launch(
            k["vertex_stats_finalize"],
            dim=1,
            inputs=[st["v_min2"], st["v_max2"], st["v_sum2"], st["v_nf2"], wp.int32(n_vs2), wp.float64(1.0 / n_v), st["scalars"]],
            device=device,
        )

    if n_t <= 16_384:
        n_tw = min(n_t, 128)
        wp.launch(
            k["tri_metrics_reduce"],
            dim=n_tw,
            inputs=[
                wp_verts_f64,
                wp_tris_i32,
                wp.int32(n_v),
                wp.int32(n_t),
                wp.int32(n_tw),
                st["scalars"],
                wp_tri_normals,
                wp_tri_areas,
                st["t_area"],
                st["t_vol6"],
                st["t_mesq"],
                st["t_flags"],
            ],
            device=device,
        )
        wp.launch(
            k["tri_metrics_finalize"],
            dim=1,
            inputs=[st["t_area"], st["t_vol6"], st["t_mesq"], st["t_flags"], wp.int32(n_tw), st["scalars"]],
            device=device,
        )
    else:
        n_tw = min(n_t, _TRI_REDUCE_MAX)
        n_ts2 = _STAGE2_WORKERS
        wp.launch(
            k["tri_metrics_reduce"],
            dim=n_tw,
            inputs=[
                wp_verts_f64,
                wp_tris_i32,
                wp.int32(n_v),
                wp.int32(n_t),
                wp.int32(n_tw),
                st["scalars"],
                wp_tri_normals,
                wp_tri_areas,
                st["t_area"],
                st["t_vol6"],
                st["t_mesq"],
                st["t_flags"],
            ],
            device=device,
        )
        wp.launch(
            k["tri_metrics_stage2"],
            dim=n_ts2,
            inputs=[
                st["t_area"], st["t_vol6"], st["t_mesq"], st["t_flags"],
                wp.int32(n_tw), wp.int32(n_ts2),
                st["t_area2"], st["t_vol62"], st["t_mesq2"], st["t_flags2"],
            ],
            device=device,
        )
        wp.launch(
            k["tri_metrics_finalize"],
            dim=1,
            inputs=[st["t_area2"], st["t_vol62"], st["t_mesq2"], st["t_flags2"], wp.int32(n_ts2), st["scalars"]],
            device=device,
        )


def gpu_prep_mesh_geometry(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    device: str,
    *,
    build_centered_f32: bool = False,
    sync_scalars: bool = True,
) -> dict[str, Any]:
    """Upload vertices + triangles ONCE and compute all FP64 metrics + normals + AABB on GPU."""
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)

    n_v = int(verts_mm.shape[0])
    n_t = int(tris.shape[0])

    wp_verts_f64 = wp.array(verts_mm, dtype=wp.vec3d, device=device)
    wp_indices = wp.array(tris.ravel(), dtype=wp.int32, device=device)
    wp_tris_i32 = _view_indices_as_vec3i(wp_indices, n_t)

    wp_tri_normals = wp.empty(n_t, dtype=wp.vec3d, device=device)
    wp_tri_areas = wp.empty(n_t, dtype=wp.float64, device=device)

    _enqueue_prep_metrics(wp_verts_f64, wp_tris_i32, n_v, n_t, wp_tri_normals, wp_tri_areas, k, st, device)

    wp_points_f32 = None
    if build_centered_f32:
        wp_points_f32 = wp.empty(n_v, dtype=wp.vec3f, device=device)
        wp.launch(
            k["center_verts_f32_from_scalars"],
            dim=n_v,
            inputs=[wp_verts_f64, st["scalars"], wp_points_f32],
            device=device,
        )

    out: dict[str, Any] = {
        "wp_verts_f64": wp_verts_f64,
        "wp_indices": wp_indices,
        "wp_tris_i32": wp_tris_i32,
        "wp_tri_normals": wp_tri_normals,
        "wp_tri_areas": wp_tri_areas,
        "wp_points_f32": wp_points_f32,
    }
    if sync_scalars:
        out.update(gpu_read_prep_scalars(device))
    return out


def gpu_prep_part_fused(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    device: str,
    *,
    ensure_outward: bool,
    enqueue_mesh_fn: Any = None,
) -> dict[str, Any]:
    """Single-sync fused CUDA mesh prep: metrics + max_edge_sq + degen + watertight + UF + optional LBVH.

    Eliminates 4-5 per-part CUDA syncs and 6 per-part cudaMallocs on the common single-shell path.
    """
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)

    n_v = int(verts_mm.shape[0])
    n_t = int(tris.shape[0])

    wp_verts_f64 = wp.array(verts_mm, dtype=wp.vec3d, device=device)
    wp_indices = wp.array(tris.ravel(), dtype=wp.int32, device=device)
    wp_tris_i32 = _view_indices_as_vec3i(wp_indices, n_t)

    wp_tri_normals = wp.empty(n_t, dtype=wp.vec3d, device=device)
    wp_tri_areas = wp.empty(n_t, dtype=wp.float64, device=device)

    _enqueue_prep_metrics(wp_verts_f64, wp_tris_i32, n_v, n_t, wp_tri_normals, wp_tri_areas, k, st, device)

    wp_points_f32 = wp.empty(n_v, dtype=wp.vec3f, device=device)
    m_edges = 3 * n_t
    keep_edge_cache = ensure_outward and (n_t >= 50_000)
    edge_cache: tuple[Any, Any] | None = None

    if ensure_outward:
        _ensure_uf_scratch(st, n_v, device)
        v_parent = st["uf_parent"]
        v_used = st["uf_used"]
        rep_v_buf = st["uf_rep_v"]
        root_to_cid = st["uf_root_to_cid"]
        # Fused center + UF init + meta reset (saves 2 launches per part)
        wp.launch(
            k["center_verts_init_uf_meta"],
            dim=n_v,
            inputs=[wp_verts_f64, st["scalars"], wp_points_f32, v_parent, v_used, st["meta_i32"]],
            device=device,
        )

        if keep_edge_cache:
            he_keys = wp.empty(2 * m_edges, dtype=wp.uint64, device=device)
            he_vals = wp.empty(2 * m_edges, dtype=wp.int32, device=device)
            edge_cache = (he_keys, he_vals)
        else:
            _ensure_he_scratch(st, m_edges, device)
            he_keys = st["he_keys"]
            he_vals = st["he_vals"]

        shift = max(1, int(n_v).bit_length())
        end_bit = min(64, 2 * shift)
        # Fused half-edge pack + UF unite (single tris pass, saves 1 launch per part)
        wp.launch(
            k["pack_half_edges_and_uf_unite"],
            dim=n_t,
            inputs=[wp_tris_i32, wp.int32(shift), he_keys, he_vals, v_parent, v_used],
            device=device,
        )
        wp_utils.radix_sort_pairs(he_keys, he_vals, m_edges, begin_bit=0, end_bit=end_bit)
        if n_t >= 4 and (m_edges & 1) == 0:
            wp.launch(k["check_watertight_pairs"], dim=m_edges // 2, inputs=[he_keys, he_vals, st["meta_i32"]], device=device)

        # Root test (v_parent[v] == v) does not require path compression; compress lazily only when n_cc > 1.
        wp.launch(
            k["collect_comp_roots_fused"],
            dim=n_v,
            inputs=[v_parent, v_used, st["meta_i32"], rep_v_buf, root_to_cid],
            device=device,
        )
    else:
        wp.launch(
            k["center_verts_f32_from_scalars"],
            dim=n_v,
            inputs=[wp_verts_f64, st["scalars"], wp_points_f32],
            device=device,
        )

    prebuilt_mesh = None
    if enqueue_mesh_fn is not None:
        prebuilt_mesh = enqueue_mesh_fn(wp_points_f32, wp_indices)

    wp.copy(st["h_scalars"], st["scalars"], count=14)
    if ensure_outward:
        wp.copy(st["h_meta_i32"], st["meta_i32"], count=4)
    wp.synchronize_device(device)

    scalars = st["h_scalars_np"]
    tri_flags = int(scalars[13])
    out: dict[str, Any] = {
        "wp_verts_f64": wp_verts_f64,
        "wp_indices": wp_indices,
        "wp_tris_i32": wp_tris_i32,
        "wp_tri_normals": wp_tri_normals,
        "wp_tri_areas": wp_tri_areas,
        "wp_points_f32": wp_points_f32,
        "prebuilt_mesh": prebuilt_mesh,
        "aabb_min_mm": np.array(scalars[0:3], dtype=np.float64, copy=True),
        "aabb_max_mm": np.array(scalars[3:6], dtype=np.float64, copy=True),
        "mean_c_mm": np.array(scalars[6:9], dtype=np.float64, copy=True),
        "surface_area_mm2": float(scalars[9]),
        "signed_volume_mm3": float(scalars[10]),
        "nonfinite": bool(scalars[11] != 0.0),
        "max_edge_sq": float(scalars[12]),
        "has_oob": bool(tri_flags & 1),
        "has_degen": bool(tri_flags & 2),
        "edge_cache": edge_cache,
    }
    if ensure_outward:
        meta = st["h_meta_i32_np"]
        wt = (n_t >= 4) and ((m_edges & 1) == 0) and (int(meta[0]) == 0)
        out["watertight"] = bool(wt)
        out["n_cc"] = int(meta[1])
        out["rep_v_0"] = int(meta[2])
        out["has_unused_v"] = bool(meta[3] != 0)
    return out


def gpu_finish_multi_shell_repair(
    wp_verts_f64: Any,
    wp_tris_i32: Any,
    wp_tri_normals: Any,
    raw_v: np.ndarray,
    raw_t: np.ndarray,
    n_cc: int,
    signed_vol: float,
    *,
    ensure_outward: bool,
    device: str,
) -> tuple[np.ndarray, float, bool, int, np.ndarray, np.ndarray]:
    """Finish multi-shell (n_cc > 1) watertight classification using UF state already in scratch."""
    k = _get_prep_kernels()
    st = _get_scratch(device)
    n_v = int(raw_v.shape[0])
    n_t = int(raw_t.shape[0])
    rep_v_idx = np.sort(np.asarray(st["uf_rep_v"][:n_cc].numpy(), dtype=np.int32))
    wp.launch(k["uf_compress"], dim=n_v, inputs=[st["uf_parent"]], device=device)
    tri_cc_wp = wp.empty(n_t, dtype=wp.int32, device=device)
    wp.launch(
        k["tri_comp_ids"],
        dim=n_t,
        inputs=[wp_tris_i32, st["uf_parent"], st["uf_root_to_cid"], tri_cc_wp],
        device=device,
    )
    tri_cc_np = np.asarray(tri_cc_wp.numpy(), dtype=np.int32)
    n_solids, cc_vols, depths, rep_tris = _classify_watertight_shells_fp64(raw_v, raw_t, tri_cc_np, n_cc)
    cav_mask = (rep_tris >= 0) & ((depths & 1) == 1)
    neg_rep_tris = (
        rep_tris[cav_mask].astype(np.int32, copy=True)
        if np.any(cav_mask)
        else np.zeros(0, dtype=np.int32)
    )
    tris_out = raw_t
    sv_out = float(signed_vol)
    flipped = False
    if ensure_outward and cc_vols.size == depths.size:
        flip_cc = ((depths & 1) == 0) & (cc_vols < 0.0)
        flip_cc |= ((depths & 1) == 1) & (cc_vols > 0.0)
        if np.any(flip_cc):
            tri_flip = flip_cc[tri_cc_np]
            gpu_flip_winding_masked(wp_tris_i32, wp_tri_normals, tri_flip, device)
            tris_out = raw_t.copy()
            tris_out[tri_flip] = tris_out[tri_flip][:, [0, 2, 1]]
            tris_out = np.ascontiguousarray(tris_out, dtype=np.int32)
            sv_out = float(np.sum(np.where(flip_cc, -cc_vols, cc_vols)))
            flipped = True
    return tris_out, sv_out, flipped, int(n_solids), rep_v_idx, neg_rep_tris


def gpu_batch_compute_slab_vmax_f32(
    miss_v_offs: np.ndarray,
    miss_t_offs: np.ndarray,
    miss_t_cnts: np.ndarray,
    v_start: int,
    v_count: int,
    pack_verts_f64: Any,
    pack_tris_i32: Any,
    pack_vmax_f32: Any,
    device: str,
) -> None:
    """Populate `pack_vmax_f32[v_start : v_start + v_count]` in ONE kernel launch across all newly packed parts."""
    n_miss = int(miss_t_cnts.size)
    if v_count <= 0 or n_miss == 0:
        return
    tot_t = int(np.sum(miss_t_cnts))
    pack_vmax_f32[v_start : v_start + v_count].zero_()
    if tot_t <= 0:
        return
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["batch_compute_slab_vmax_f32"], device)
    t_prefix = np.zeros(n_miss, dtype=np.int32)
    if n_miss > 1:
        np.cumsum(miss_t_cnts[:-1], out=t_prefix[1:])
    wp.launch(
        k["batch_compute_slab_vmax_f32"],
        dim=tot_t,
        inputs=[
            wp.array(t_prefix, dtype=wp.int32, device=device),
            wp.array(miss_v_offs, dtype=wp.int32, device=device),
            wp.array(miss_t_offs, dtype=wp.int32, device=device),
            wp.int32(n_miss),
            pack_verts_f64,
            pack_tris_i32,
            pack_vmax_f32,
        ],
        device=device,
    )


def gpu_subdivide_large_triangles(
    wp_verts_f64: Any,
    wp_indices: Any,
    wp_tris_i32: Any,
    max_edge_mm: float,
    *,
    max_total_tris: int,
    max_rounds: int,
    device: str,
) -> tuple[Any, Any, Any, bool]:
    """Exact FP64 longest-edge midpoint bisection executed 100% on GPU (1 sync/round)."""
    n_t_orig = int(wp_tris_i32.shape[0])
    n_v_orig = int(wp_verts_f64.shape[0])
    if n_t_orig == 0 or max_edge_mm <= 0.0 or n_t_orig >= max_total_tris:
        return wp_verts_f64, wp_indices, wp_tris_i32, False

    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)
    max_add = max_total_tris - n_t_orig
    _ensure_subdiv_scratch(st, max_add, device)

    thr_sq = float(max_edge_mm * max_edge_mm)
    # Fixed bit-shift covering maximum possible vertex index across all rounds
    shift = max(1, int(n_v_orig + max_add).bit_length())
    end_bit = min(64, 2 * shift)

    wp.launch(k["subdiv_init_meta"], dim=1, inputs=[st["sub_meta"], wp.int32(n_v_orig)], device=device)

    v_cur = wp_verts_f64
    t_cur = wp_tris_i32
    idx_buf = None
    v_buf = None
    n_t_cur = n_t_orig
    n_v_cur = n_v_orig
    did_split = False

    for r in range(max_rounds):
        rem = max_total_tris - n_t_cur
        if rem <= 0:
            break
        if r > 0:
            wp.launch(k["subdiv_reset_cnt"], dim=1, inputs=[st["sub_meta"]], device=device)
        wp.launch(
            k["subdiv_mark"],
            dim=n_t_cur,
            inputs=[
                v_cur,
                t_cur,
                wp.float64(thr_sq),
                wp.int32(shift),
                wp.int32(rem),
                st["sub_meta"],
                st["sub_tri_idx"],
                st["sub_l_idx"],
                st["sub_ekeys"],
                st["sub_evals"],
            ],
            device=device,
        )
        meta_host = st["sub_meta"].numpy()
        n_big = int(meta_host[0])
        n_v_cur = int(meta_host[1])
        if n_big == 0 or n_big > rem:
            break

        if not did_split:
            v_buf = wp.empty(n_v_orig + max_add, dtype=wp.vec3d, device=device)
            wp.copy(v_buf[:n_v_orig], wp_verts_f64)
            idx_buf = wp.empty(3 * max_total_tris, dtype=wp.int32, device=device)
            wp.copy(idx_buf[: 3 * n_t_orig], wp_indices)
            t_cur = _view_indices_as_vec3i(idx_buf, max_total_tris)
            v_cur = v_buf
            did_split = True

        wp_utils.radix_sort_pairs(st["sub_ekeys"], st["sub_evals"], n_big, begin_bit=0, end_bit=end_bit)
        wp.launch(
            k["subdiv_mark_heads"],
            dim=n_big,
            inputs=[st["sub_ekeys"], st["sub_is_head"]],
            device=device,
        )
        wp_utils.array_scan(st["sub_is_head"][:n_big], st["sub_head_scan"][:n_big], inclusive=True)

        wp.launch(
            k["subdiv_scatter_mids"],
            dim=n_big,
            inputs=[
                st["sub_evals"],
                st["sub_is_head"],
                st["sub_head_scan"],
                st["sub_tri_idx"],
                st["sub_l_idx"],
                wp.int32(n_big),
                st["sub_meta"],
                t_cur,
                v_cur,
                st["sub_mid_vert"],
            ],
            device=device,
        )
        wp.launch(
            k["subdiv_emit_tris_and_bump_nv"],
            dim=n_big,
            inputs=[
                st["sub_tri_idx"],
                st["sub_l_idx"],
                st["sub_mid_vert"],
                st["sub_head_scan"],
                wp.int32(n_big),
                wp.int32(n_t_cur),
                st["sub_meta"],
                t_cur,
            ],
            device=device,
        )
        n_t_cur += n_big
        if r == max_rounds - 1 or n_t_cur >= max_total_tris:
            n_v_cur = int(st["sub_meta"].numpy()[1])

    if not did_split:
        return wp_verts_f64, wp_indices, wp_tris_i32, False

    assert v_buf is not None and idx_buf is not None
    out_v = v_buf[:n_v_cur]
    out_idx = idx_buf[: 3 * n_t_cur]
    out_t = _view_indices_as_vec3i(out_idx, n_t_cur)
    return out_v, out_idx, out_t, True


def gpu_count_components(
    wp_verts_f64: Any,
    wp_tris_i32: Any,
    mean_c_mm: np.ndarray,
    *,
    watertight: bool,
    device: str,
    return_neg_rep_tris: bool = False,
    return_shell_details: bool = False,
) -> tuple[Any, ...]:
    """Compute exact mesh connected components + representative vertex indices 100% on GPU."""
    n_v = int(wp_verts_f64.shape[0])
    n_t = int(wp_tris_i32.shape[0])
    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f64 = np.zeros(0, dtype=np.float64)
    if n_v == 0 or n_t == 0:
        if return_shell_details:
            return (0, empty_i32, empty_i32, empty_i32, empty_f64, empty_i32)
        return (0, empty_i32, empty_i32) if return_neg_rep_tris else (0, empty_i32)

    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)

    v_parent = wp.empty(n_v, dtype=wp.int32, device=device)
    v_used = wp.empty(n_v, dtype=wp.int32, device=device)
    wp.launch(k["init_vert_uf"], dim=n_v, inputs=[v_parent, v_used], device=device)
    wp.launch(k["vert_uf_unite"], dim=n_t, inputs=[wp_tris_i32, v_parent, v_used], device=device)
    wp.launch(k["uf_compress"], dim=n_v, inputs=[v_parent], device=device)

    st["flag_i32"].zero_()
    rep_v_buf = wp.empty(n_v, dtype=wp.int32, device=device)
    root_to_cid = wp.empty(n_v, dtype=wp.int32, device=device)
    wp.launch(
        k["collect_comp_roots"],
        dim=n_v,
        inputs=[v_parent, v_used, st["flag_i32"], rep_v_buf, root_to_cid],
        device=device,
    )
    n_cc = int(st["flag_i32"].numpy()[0])
    if n_cc <= 0:
        if return_shell_details:
            return (0, empty_i32, empty_i32, empty_i32, empty_f64, empty_i32)
        return (0, empty_i32, empty_i32) if return_neg_rep_tris else (0, empty_i32)

    rep_v_idx = np.sort(np.asarray(rep_v_buf[:n_cc].numpy(), dtype=np.int32))
    neg_rep_tris = empty_i32
    if watertight and n_cc > 1:
        tri_cc_wp = wp.empty(n_t, dtype=wp.int32, device=device)
        wp.launch(
            k["tri_comp_ids"],
            dim=n_t,
            inputs=[wp_tris_i32, v_parent, root_to_cid, tri_cc_wp],
            device=device,
        )
        verts_np = np.asarray(wp_verts_f64.numpy(), dtype=np.float64)
        tris_np = np.asarray(wp_tris_i32.numpy(), dtype=np.int32)
        tri_cc_np = np.asarray(tri_cc_wp.numpy(), dtype=np.int32)
        n_solids, cc_vols, depths, rep_tris = _classify_watertight_shells_fp64(
            verts_np, tris_np, tri_cc_np, n_cc
        )
        cav_mask = (rep_tris >= 0) & ((depths & 1) == 1)
        if np.any(cav_mask):
            neg_rep_tris = rep_tris[cav_mask].astype(np.int32, copy=True)
        if return_shell_details:
            return (int(n_solids), rep_v_idx, neg_rep_tris, tri_cc_np, cc_vols, depths)
        return (
            (int(n_solids), rep_v_idx, neg_rep_tris)
            if return_neg_rep_tris
            else (int(n_solids), rep_v_idx)
        )
    if return_shell_details:
        tri_cc_zero = np.zeros(n_t, dtype=np.int32)
        depths_zero = np.zeros(int(n_cc), dtype=np.int32)
        return (int(n_cc), rep_v_idx, neg_rep_tris, tri_cc_zero, empty_f64, depths_zero)
    return (int(n_cc), rep_v_idx, neg_rep_tris) if return_neg_rep_tris else (int(n_cc), rep_v_idx)


def gpu_center_verts_f32(wp_verts_f64: Any, origin_mm: np.ndarray, device: str) -> Any:
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    n_v = int(wp_verts_f64.shape[0])
    out = wp.empty(n_v, dtype=wp.vec3f, device=device)
    orig = wp.vec3d(float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2]))
    wp.launch(k["center_verts_f32"], dim=n_v, inputs=[wp_verts_f64, orig, out], device=device)
    return out


def gpu_flip_winding(wp_tris_i32: Any, wp_tri_normals: Any, device: str) -> None:
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    wp.launch(k["flip_winding"], dim=int(wp_tris_i32.shape[0]), inputs=[wp_tris_i32, wp_tri_normals], device=device)


def gpu_flip_winding_masked(
    wp_tris_i32: Any, wp_tri_normals: Any, tri_flip_mask: np.ndarray, device: str
) -> None:
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    flip_u8 = wp.array(
        np.ascontiguousarray(tri_flip_mask, dtype=np.uint8), dtype=wp.uint8, device=device
    )
    wp.launch(
        k["flip_winding_masked"],
        dim=int(wp_tris_i32.shape[0]),
        inputs=[wp_tris_i32, wp_tri_normals, flip_u8],
        device=device,
    )


def gpu_repair_shell_orientations(
    wp_verts_f64: Any,
    wp_tris_i32: Any,
    wp_tri_normals: Any,
    raw_t: np.ndarray,
    mean_c_mm: np.ndarray,
    signed_vol: float,
    *,
    ensure_outward: bool,
    device: str,
) -> tuple[bool, np.ndarray, float, bool, tuple[Any, Any] | None, int | None, np.ndarray | None, np.ndarray | None]:
    """Check watertightness and repair per-shell outward/cavity orientation on GPU/Warp buffers.

    Returns ``(watertight, tris_out, signed_vol_out, flipped, edge_cache, n_solids, rep_v_idx, neg_rep_tris)``.
    """
    n_v = int(wp_verts_f64.shape[0])
    wt, sk, sv = gpu_sort_half_edges_and_watertight(wp_tris_i32, n_v, device)
    if not wt:
        return False, raw_t, float(signed_vol), False, (sk, sv), None, None, None

    n_solids, rep_v_idx, neg_rep_tris, tri_cc, cc_vols, depths = gpu_count_components(
        wp_verts_f64,
        wp_tris_i32,
        mean_c_mm,
        watertight=True,
        device=device,
        return_shell_details=True,
    )
    flipped = False
    edge_cache: tuple[Any, Any] | None = (sk, sv)
    tris_out = raw_t
    sv_out = float(signed_vol)
    if ensure_outward:
        if depths.size <= 1:
            if sv_out < 0.0:
                gpu_flip_winding(wp_tris_i32, wp_tri_normals, device)
                tris_out = np.ascontiguousarray(raw_t[:, [0, 2, 1]], dtype=np.int32)
                sv_out = -sv_out
                edge_cache = None
                flipped = True
        elif cc_vols.size == depths.size:
            flip_cc = ((depths & 1) == 0) & (cc_vols < 0.0)
            flip_cc |= ((depths & 1) == 1) & (cc_vols > 0.0)
            if np.any(flip_cc):
                tri_flip = flip_cc[tri_cc]
                gpu_flip_winding_masked(wp_tris_i32, wp_tri_normals, tri_flip, device)
                tris_out = raw_t.copy()
                tris_out[tri_flip] = tris_out[tri_flip][:, [0, 2, 1]]
                tris_out = np.ascontiguousarray(tris_out, dtype=np.int32)
                sv_out = float(np.sum(np.where(flip_cc, -cc_vols, cc_vols)))
                edge_cache = None
                flipped = True
    return True, tris_out, sv_out, flipped, edge_cache, int(n_solids), rep_v_idx, neg_rep_tris


def gpu_build_pen_pts(wp_verts_f64: Any, wp_tris_i32: Any, device: str) -> Any:
    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    n_v = int(wp_verts_f64.shape[0])
    n_t = int(wp_tris_i32.shape[0])
    out = wp.empty(n_v + n_t, dtype=wp.vec3d, device=device)
    wp.launch(k["build_pen_pts"], dim=n_v + n_t, inputs=[wp_verts_f64, wp_tris_i32, wp.int32(n_v), out], device=device)
    return out


def gpu_sort_half_edges_and_watertight(
    wp_tris_i32: Any,
    n_verts: int,
    device: str,
    *,
    check_watertight: bool = True,
    use_scratch: bool = False,
) -> tuple[bool | None, Any, Any]:
    """Sort all `3*T` undirected half-edges on GPU via radix sort and optionally check watertightness."""
    n_t = int(wp_tris_i32.shape[0])
    if n_t == 0 or n_verts == 0:
        return (False if check_watertight else None), None, None

    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)
    m = 3 * n_t
    shift = max(1, int(n_verts).bit_length())
    end_bit = min(64, 2 * shift)

    if use_scratch:
        _ensure_he_scratch(st, m, device)
        keys = st["he_keys"]
        vals = st["he_vals"]
    else:
        keys = wp.empty(2 * m, dtype=wp.uint64, device=device)
        vals = wp.empty(2 * m, dtype=wp.int32, device=device)
    wp.launch(k["pack_half_edges"], dim=n_t, inputs=[wp_tris_i32, wp.int32(shift), keys, vals], device=device)
    wp_utils.radix_sort_pairs(keys, vals, m, begin_bit=0, end_bit=end_bit)

    watertight: bool | None = None
    if check_watertight:
        if n_t < 4 or (m & 1) != 0:
            watertight = False
        else:
            st["flag_i32"].zero_()
            wp.launch(k["check_watertight_pairs"], dim=m // 2, inputs=[keys, vals, st["flag_i32"]], device=device)
            watertight = int(st["flag_i32"].numpy()[0]) == 0

    return watertight, keys, vals


def gpu_crease_and_smooth_normals(
    wp_tris_i32: Any,
    wp_tri_normals: Any,
    wp_tri_areas: Any,
    n_verts: int,
    crease_angle_deg: float,
    device: str,
    *,
    sorted_edges: tuple[Any, Any] | None = None,
    check_watertight: bool = True,
    return_cpu_crease: bool = True,
) -> tuple[Any, Any, Any, Any, bool | None, tuple[Any, Any] | None]:
    """Compute crease edges & area-weighted smooth corner normals 100% on GPU (zero-sync when `return_cpu_crease=False`)."""
    n_t = int(wp_tris_i32.shape[0])
    if n_t == 0:
        empty_v3 = wp.empty(0, dtype=wp.vec3d, device=device)
        empty_c = np.zeros((0, 3), dtype=bool) if return_cpu_crease else wp.empty((0, 3), dtype=wp.uint8, device=device)
        return empty_c, empty_v3, empty_v3, empty_v3, (False if check_watertight else None), None

    k = _get_prep_kernels()
    _ensure_warp_module_loaded(k["vertex_stats_reduce"], device)
    st = _get_scratch(device)
    wt_out: bool | None = None
    if sorted_edges is not None:
        s_keys, s_vals = sorted_edges
    else:
        use_he_scratch = n_t < 50_000
        wt_out, s_keys, s_vals = gpu_sort_half_edges_and_watertight(
            wp_tris_i32,
            n_verts,
            device,
            check_watertight=check_watertight,
            use_scratch=use_he_scratch,
        )
        sorted_edges = None if use_he_scratch else (s_keys, s_vals)

    m = 3 * n_t
    cos_thr = float(math.cos(math.radians(crease_angle_deg)))

    _ensure_uf_scratch(st, n_t, device)
    parent = st["uf_parent"]
    crease_u8 = wp.empty(m, dtype=wp.uint8, device=device)
    wp.launch(k["init_crease_uf"], dim=n_t, inputs=[parent, crease_u8], device=device)

    wp.launch(
        k["smooth_edges_and_unite"],
        dim=m,
        inputs=[s_keys, s_vals, wp.int32(m), wp_tri_normals, wp.float64(cos_thr), crease_u8, parent],
        device=device,
    )
    wp.launch(k["uf_compress"], dim=n_t, inputs=[parent], device=device)

    shift_v = max(1, int(n_verts).bit_length())
    shift_t = max(1, int(n_t).bit_length())
    end_bit = min(64, shift_v + shift_t)

    _ensure_vg_scratch(st, m, device)
    vg_keys = st["vg_keys"]
    vg_vals = st["vg_vals"]
    wp.launch(
        k["pack_vg_keys"],
        dim=n_t,
        inputs=[wp_tris_i32, parent, wp.int32(shift_t), vg_keys, vg_vals],
        device=device,
    )
    wp_utils.radix_sort_pairs(vg_keys, vg_vals, m, begin_bit=0, end_bit=end_bit)

    wp_s0 = wp.empty(n_t, dtype=wp.vec3d, device=device)
    wp_s1 = wp.empty(n_t, dtype=wp.vec3d, device=device)
    wp_s2 = wp.empty(n_t, dtype=wp.vec3d, device=device)
    wp.launch(
        k["smooth_normals_from_runs"],
        dim=m,
        inputs=[vg_keys, vg_vals, wp.int32(m), wp_tri_normals, wp_tri_areas, wp_s0, wp_s1, wp_s2],
        device=device,
    )

    if return_cpu_crease:
        crease_out: Any = np.asarray(crease_u8.numpy(), dtype=np.uint8).reshape(n_t, 3).view(bool)
    else:
        crease_out = crease_u8.reshape((n_t, 3))
    return crease_out, wp_s0, wp_s1, wp_s2, wt_out, sorted_edges
