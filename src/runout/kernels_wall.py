"""Dedicated high-throughput GPU kernels for inward-normal CAD wall-thickness scanning.

Architecture (RTX 5090 / Blackwell sm_120 optimized):
1. Precomputed centered FP32 ray cache + packed contiguous FP32 smooth/flat normals +
   compact 32-bit fixed-point area weights + leaf-tuned cuBQL BVH (built once per
   part/sampling config on GPU; auto-invalidated on rigid transforms).
2. Split 64-register pure-FP32 primary raycast kernel (`grid_stride=False`,
   `enable_backward=False`): runs `wp.mesh_query_ray` with `rq.sign < 0` back-face filter
   only (dead-code-eliminating `rq.normal` inside Warp's triangle intersector and removing
   smooth-normal registers from the BVH traversal loop -> exact 64 regs = 4 blocks/SM).
3. Fused opposing-wall smooth-normal filter + midpoint confirmation kernel:
   - Outward-oriented watertight solids (`signed_volume_mm3 > 0`): ultra-short bounded
     backward ray (`mid + s * (-d)`, `max_t = 0.5*t + max(0.05, 0.05*t)`) checking
     `rq.result and rq.sign < 0` (Jordan-Brouwer exact, hits hot L1/L2 BVH leaves along
     the chord segment), falling back to an isolated 3-ray majority-vote
     `wp.mesh_query_ray_count_intersections` tie-breaker on any apparent-exterior/grazing ray.
   - Inverted-winding watertight solids: direct `wp.mesh_query_ray_count_intersections`
     along the nearest AABB exit face + 3-ray tie-breaker.
   - Non-watertight shells / hybrid mode: generalized winding-number confirmation.
4. Zero-full-D2H deterministic `int64` fixed-point 2-pass log2/linear weighted histogram
   with grid-stride RLE coalescing, 4-banked L2 histogram, 64-way striped scalars,
   range-guarded Pass-2 (skipping `log2` and weight loads on ~97% of rays), parallel
   2048-thread collapse, parallel 3-thread Pass-1 selection, parallel 4-thread FP64
   finalizer, and CUDA Graph replay with pinned 128-byte D2H transfer.
"""
from __future__ import annotations

import threading
from typing import Any

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

_WALL_KERNELS: dict[str, Any] | None = None
_WALL_KERNELS_LOCK = threading.Lock()

HIST1_BINS = 2048
HIST1_BANKS = 4
HIST1_GROUPS = 64       # 64 * 32 = 2048
HIST2_BINS = 4096
HIST2_GROUPS = 64       # 64 * 64 = 4096
SCALAR_STRIPES = 64
WALL_SUMMARY_LEN = 20
AREA_WEIGHT_MAX_I32 = float(1 << 30)  # legacy export
AREA_WEIGHT_TOTAL_I64 = float(1 << 50)  # exact in FP64 (<2^53) and safe in int64 sum


def _get_wall_warp_kernels() -> dict[str, Any]:
    """Lazily define and cache dedicated forward-only Warp wall-thickness kernels."""
    global _WALL_KERNELS
    if _WALL_KERNELS is not None:
        return _WALL_KERNELS
    with _WALL_KERNELS_LOCK:
        if _WALL_KERNELS is not None:
            return _WALL_KERNELS
        return _build_wall_warp_kernels_unlocked()


def _build_wall_warp_kernels_unlocked() -> dict[str, Any]:
    global _WALL_KERNELS
    if wp is None:
        raise RuntimeError("warp-lang is not installed")

    wp.set_module_options({"enable_backward": False})

    @wp.func
    def _dot3d(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @wp.func
    def _cross3d(a: wp.vec3d, b: wp.vec3d) -> wp.vec3d:
        return wp.vec3d(
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @wp.func
    def _hist1_bin(t: wp.float32) -> wp.int32:
        lg = wp.log2(wp.max(t, wp.float32(1.0e-12)))
        b = wp.int32((lg - wp.float32(-24.0)) * wp.float32(42.666666666666664))
        return wp.clamp(b, wp.int32(0), wp.int32(2047))

    @wp.func
    def _bin1_lo_f32(b: wp.int32) -> wp.float32:
        if b <= wp.int32(0):
            return wp.float32(0.0)
        exp_val = wp.float32(-24.0) + wp.float32(b) * wp.float32(0.0234375)
        return wp.exp(exp_val * wp.float32(0.6931471805599453))

    @wp.func
    def _bin1_hi_f32(b: wp.int32) -> wp.float32:
        if b >= wp.int32(2047):
            return wp.float32(1.0e20)
        exp_val = wp.float32(-24.0) + wp.float32(b + wp.int32(1)) * wp.float32(0.0234375)
        return wp.exp(exp_val * wp.float32(0.6931471805599453))

    @wp.func
    def _nearest_aabb_dir_dist(mid: wp.vec3f, aabb_lo: wp.vec3f, aabb_hi: wp.vec3f) -> wp.vec4f:
        """Return (dx, dy, dz, dist_to_nearest_face) along near-axis exit direction."""
        dxp = aabb_hi[0] - mid[0]
        dxn = mid[0] - aabb_lo[0]
        dyp = aabb_hi[1] - mid[1]
        dyn = mid[1] - aabb_lo[1]
        dzp = aabb_hi[2] - mid[2]
        dzn = mid[2] - aabb_lo[2]

        best = dxp
        out = wp.vec4f(wp.float32(1.0), wp.float32(0.0013719), wp.float32(0.0029137), dxp)
        if dxn < best:
            best = dxn
            out = wp.vec4f(wp.float32(-1.0), wp.float32(0.0013719), wp.float32(0.0029137), dxn)
        if dyp < best:
            best = dyp
            out = wp.vec4f(wp.float32(0.0013719), wp.float32(1.0), wp.float32(0.0029137), dyp)
        if dyn < best:
            best = dyn
            out = wp.vec4f(wp.float32(0.0013719), wp.float32(-1.0), wp.float32(0.0029137), dyn)
        if dzp < best:
            best = dzp
            out = wp.vec4f(wp.float32(0.0013719), wp.float32(0.0029137), wp.float32(1.0), dzp)
        if dzn < best:
            out = wp.vec4f(wp.float32(0.0013719), wp.float32(0.0029137), wp.float32(-1.0), dzn)
        return out

    @wp.func
    def _passes_opposing_wall_f32(
        d: wp.vec3f,
        hf: wp.int32,
        uv: wp.vec2f,
        tri_n_f32: wp.array(dtype=wp.vec3f),
        smooth_f32: wp.array2d(dtype=wp.vec3f),
        cos_opening: wp.float32,
    ) -> wp.int32:
        """Exact opposing-wall flat + crease-split smooth-normal opening-angle test."""
        en_flat = tri_n_f32[hf]
        if wp.dot(d, en_flat) <= wp.float32(1.0e-6):
            return wp.int32(0)
        bu = uv[0]
        bv = uv[1]
        bw = wp.max(wp.float32(0.0), wp.float32(1.0) - bu - bv)
        en_s = bu * smooth_f32[hf, 0] + bv * smooth_f32[hf, 1] + bw * smooth_f32[hf, 2]
        en_l2 = wp.dot(en_s, en_s)
        if en_l2 > wp.float32(1.0e-24):
            en_s = en_s * (wp.float32(1.0) / wp.sqrt(en_l2))
        else:
            en_s = en_flat
        if wp.dot(d, en_s) >= cos_opening:
            return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _bary_r2_inset_f64(
        tid: wp.int32,
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
    ) -> wp.vec4d:
        """Return (u, v, w, float64(st)) matching CPU reference R2 sampler bit-for-bit."""
        lo = wp.int32(0)
        hi = n_valid_tris - wp.int32(1)
        while lo < hi:
            mid = (lo + hi + wp.int32(1)) >> wp.int32(1)
            if tri_offsets[mid] <= tid:
                lo = mid
            else:
                hi = mid - wp.int32(1)
        st = valid_tri_ids[lo]
        local_j = tid - tri_offsets[lo]
        k_cnt = tri_offsets[lo + wp.int32(1)] - tri_offsets[lo]

        u = wp.float64(0.3333333333333333)
        v = wp.float64(0.3333333333333333)
        if k_cnt > wp.int32(1):
            jm = wp.float64(local_j) + wp.float64(0.5)
            phase_i = (wp.int64(st) * wp.int64(31337)) % wp.int64(1009)
            phase = wp.float64(phase_i) / wp.float64(1009.0)
            raw1 = phase + jm * wp.float64(0.7548776662466927)
            r1 = raw1 - wp.floor(raw1)
            raw2 = phase * wp.float64(0.6180339887) + jm * wp.float64(0.5698402909980532)
            r2 = raw2 - wp.floor(raw2)
            if r1 + r2 > wp.float64(1.0):
                u = wp.float64(1.0) - r1
                v = wp.float64(1.0) - r2
            else:
                u = r1
                v = r2
        w = wp.max(wp.float64(0.0), wp.float64(1.0) - u - v)
        ins = tri_insets[st]
        rem_b = wp.max(wp.float64(0.0), wp.float64(1.0) - ins[0] - ins[1] - ins[2])
        u = ins[0] + rem_b * u
        v = ins[1] + rem_b * v
        w = ins[2] + rem_b * w
        return wp.vec4d(u, v, w, wp.float64(st))

    @wp.func
    def _refine_chord_f64(
        tid: wp.int32,
        hf: wp.int32,
        fallback_t: wp.float64,
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
        vol_sign: wp.float64,
    ) -> wp.float64:
        """Exact FP64 Moller-Trumbore ray-triangle chord distance for (tid, hf)."""
        if hf < wp.int32(0):
            return fallback_t
        bw = _bary_r2_inset_f64(tid, tri_insets, valid_tri_ids, tri_offsets, n_valid_tris)
        u = bw[0]
        v = bw[1]
        w = bw[2]
        st = wp.int32(bw[3])
        ts = tris[st]
        p_f64 = u * verts_f64[ts[0]] + v * verts_f64[ts[1]] + w * verts_f64[ts[2]]
        n_out = u * corner_smooth_0[st] + v * corner_smooth_1[st] + w * corner_smooth_2[st]
        n_len = wp.sqrt(_dot3d(n_out, n_out))
        if n_len > wp.float64(1.0e-12):
            n_out = n_out / n_len
        else:
            n_out = tri_normals[st]
        d_f64 = wp.vec3d(-vol_sign * n_out[0], -vol_sign * n_out[1], -vol_sign * n_out[2])

        tb = tris[hf]
        v0 = verts_f64[tb[0]]
        v1 = verts_f64[tb[1]]
        v2 = verts_f64[tb[2]]
        e1 = v1 - v0
        e2 = v2 - v0
        h_vec = _cross3d(d_f64, e2)
        det = _dot3d(e1, h_vec)
        if wp.abs(det) > wp.float64(1.0e-24):
            inv_det = wp.float64(1.0) / det
            s_vec = p_f64 - v0
            q_vec = _cross3d(s_vec, e1)
            t_cand = inv_det * _dot3d(e2, q_vec)
            if t_cand > wp.float64(0.0):
                return t_cand
        return fallback_t

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_precompute_rays_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        tri_areas_f64: wp.array(dtype=wp.float64),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
        origin_f64: wp.vec3d,
        area_scale_f64: wp.float64,
        vol_sign: wp.float64,
        out_start_f32: wp.array(dtype=wp.vec3f),
        out_dir_f32: wp.array(dtype=wp.vec3f),
        out_st_i32: wp.array(dtype=wp.int32),
        out_area_w_i64: wp.array(dtype=wp.int64),
    ) -> None:
        tid = wp.tid()
        lo = wp.int32(0)
        hi = n_valid_tris - wp.int32(1)
        while lo < hi:
            mid = (lo + hi + wp.int32(1)) >> wp.int32(1)
            if tri_offsets[mid] <= tid:
                lo = mid
            else:
                hi = mid - wp.int32(1)
        st = valid_tri_ids[lo]
        local_j = tid - tri_offsets[lo]
        k_cnt = tri_offsets[lo + wp.int32(1)] - tri_offsets[lo]

        u = wp.float64(0.3333333333333333)
        v = wp.float64(0.3333333333333333)
        if k_cnt > wp.int32(1):
            jm = wp.float64(local_j) + wp.float64(0.5)
            phase_i = (wp.int64(st) * wp.int64(31337)) % wp.int64(1009)
            phase = wp.float64(phase_i) / wp.float64(1009.0)
            raw1 = phase + jm * wp.float64(0.7548776662466927)
            r1 = raw1 - wp.floor(raw1)
            raw2 = phase * wp.float64(0.6180339887) + jm * wp.float64(0.5698402909980532)
            r2 = raw2 - wp.floor(raw2)
            if r1 + r2 > wp.float64(1.0):
                u = wp.float64(1.0) - r1
                v = wp.float64(1.0) - r2
            else:
                u = r1
                v = r2
        w = wp.max(wp.float64(0.0), wp.float64(1.0) - u - v)
        ins = tri_insets[st]
        rem_b = wp.max(wp.float64(0.0), wp.float64(1.0) - ins[0] - ins[1] - ins[2])
        u = ins[0] + rem_b * u
        v = ins[1] + rem_b * v
        w = ins[2] + rem_b * w

        ts = tris[st]
        p_f64 = u * verts_f64[ts[0]] + v * verts_f64[ts[1]] + w * verts_f64[ts[2]]
        n_out = u * corner_smooth_0[st] + v * corner_smooth_1[st] + w * corner_smooth_2[st]
        n_len = wp.sqrt(_dot3d(n_out, n_out))
        if n_len > wp.float64(1.0e-12):
            n_out = n_out / n_len
        else:
            n_out = tri_normals[st]

        rel = p_f64 - origin_f64
        out_start_f32[tid] = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        out_dir_f32[tid] = wp.vec3f(
            wp.float32(-vol_sign * n_out[0]),
            wp.float32(-vol_sign * n_out[1]),
            wp.float32(-vol_sign * n_out[2]),
        )
        out_st_i32[tid] = st
        area_i = tri_areas_f64[st] / wp.float64(k_cnt)
        w_i64 = wp.int64(
            wp.clamp(wp.round(area_i * area_scale_f64), wp.float64(1.0), wp.float64(4503599627370496.0))
        )
        out_area_w_i64[tid] = w_i64

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_compute_tri_insets_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_areas_f64: wp.array(dtype=wp.float64),
        crease_edges_u8: wp.array2d(dtype=wp.uint8),
        crease_inset_mm: wp.float64,
        out_insets: wp.array(dtype=wp.vec3d),
    ) -> None:
        tid = wp.tid()
        t = tris[tid]
        v0 = verts_f64[t[0]]
        v1 = verts_f64[t[1]]
        v2 = verts_f64[t[2]]
        d0 = v1 - v0
        d1 = v2 - v1
        d2 = v0 - v2
        len_e0 = wp.max(wp.sqrt(_dot3d(d0, d0)), wp.float64(1.0e-12))
        len_e1 = wp.max(wp.sqrt(_dot3d(d1, d1)), wp.float64(1.0e-12))
        len_e2 = wp.max(wp.sqrt(_dot3d(d2, d2)), wp.float64(1.0e-12))
        two_a = wp.float64(2.0) * tri_areas_f64[tid]
        alt_w = two_a / len_e0
        alt_u = two_a / len_e1
        alt_v = two_a / len_e2
        min_w = (
            wp.min(wp.float64(0.22), crease_inset_mm / wp.max(alt_w, wp.float64(1.0e-9)))
            if crease_edges_u8[tid, 0] != wp.uint8(0)
            else wp.float64(1.0e-4)
        )
        min_u = (
            wp.min(wp.float64(0.22), crease_inset_mm / wp.max(alt_u, wp.float64(1.0e-9)))
            if crease_edges_u8[tid, 1] != wp.uint8(0)
            else wp.float64(1.0e-4)
        )
        min_v = (
            wp.min(wp.float64(0.22), crease_inset_mm / wp.max(alt_v, wp.float64(1.0e-9)))
            if crease_edges_u8[tid, 2] != wp.uint8(0)
            else wp.float64(1.0e-4)
        )
        out_insets[tid] = wp.vec3d(min_u, min_v, min_w)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_pack_normals_f32_kernel(
        tri_normals_f64: wp.array(dtype=wp.vec3d),
        s0_f64: wp.array(dtype=wp.vec3d),
        s1_f64: wp.array(dtype=wp.vec3d),
        s2_f64: wp.array(dtype=wp.vec3d),
        vol_sign: wp.float64,
        out_tri_n_f32: wp.array(dtype=wp.vec3f),
        out_smooth_f32: wp.array2d(dtype=wp.vec3f),
    ) -> None:
        tid = wp.tid()
        tn = tri_normals_f64[tid]
        out_tri_n_f32[tid] = wp.vec3f(
            wp.float32(vol_sign * tn[0]),
            wp.float32(vol_sign * tn[1]),
            wp.float32(vol_sign * tn[2]),
        )
        c0 = s0_f64[tid]
        c1 = s1_f64[tid]
        c2 = s2_f64[tid]
        out_smooth_f32[tid, 0] = wp.vec3f(
            wp.float32(vol_sign * c0[0]),
            wp.float32(vol_sign * c0[1]),
            wp.float32(vol_sign * c0[2]),
        )
        out_smooth_f32[tid, 1] = wp.vec3f(
            wp.float32(vol_sign * c1[0]),
            wp.float32(vol_sign * c1[1]),
            wp.float32(vol_sign * c1[2]),
        )
        out_smooth_f32[tid, 2] = wp.vec3f(
            wp.float32(vol_sign * c2[0]),
            wp.float32(vol_sign * c2[1]),
            wp.float32(vol_sign * c2[2]),
        )

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_reset_scratch_kernel(
        hist1_banked: wp.array(dtype=wp.int64),
        super1: wp.array(dtype=wp.int64),
        hist2: wp.array(dtype=wp.int64),
        witness2: wp.array(dtype=wp.int32),
        stats_striped: wp.array(dtype=wp.int64),
        stats_i64: wp.array(dtype=wp.int64),
        min_t_f32: wp.array(dtype=wp.float32),
        tiebreak_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        # dim = 12288 (= 3 * HIST2_BINS)
        tid = wp.tid()
        hist2[tid] = wp.int64(0)
        witness2[tid] = wp.int32(2147483647)
        if tid < wp.int32(8192):
            hist1_banked[tid] = wp.int64(0)
        if tid < wp.int32(192):
            stats_striped[tid] = wp.int64(0)
        if tid < wp.int32(64):
            super1[tid] = wp.int64(0)
        if tid == wp.int32(0):
            stats_i64[0] = wp.int64(0)
            stats_i64[1] = wp.int64(0)
            stats_i64[2] = wp.int64(0)
            stats_i64[3] = wp.int64(0)
            stats_i64[4] = wp.int64(9223372036854775807)
            min_t_f32[0] = wp.float32(1.0e30)
            tiebreak_cnt[0] = wp.int32(0)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_raycast_raw_f32_kernel(
        mesh_id: wp.uint64,
        ray_start: wp.array(dtype=wp.vec3f),
        ray_dir: wp.array(dtype=wp.vec3f),
        ray_st: wp.array(dtype=wp.int32),
        t_start: wp.float32,
        step_eps: wp.float32,
        max_t: wp.float32,
        min_t: wp.float32,
        vol_sign_f32: wp.float32,
        out_chord: wp.array(dtype=wp.float32),
        out_hit_face: wp.array(dtype=wp.int32),
        out_uv: wp.array(dtype=wp.vec2f),
    ) -> None:
        """Ultra-lean 64-reg pure-FP32 primary raycast (back-face sign filter only)."""
        tid = wp.tid()
        p = ray_start[tid]
        d = ray_dir[tid]
        st = ray_st[tid]

        t_cursor = t_start
        ulp_dir = wp.max(
            wp.abs(p[0] * d[0]),
            wp.max(wp.abs(p[1] * d[1]), wp.abs(p[2] * d[2])),
        ) * wp.float32(1.5e-7)
        base_step = wp.max(wp.max(step_eps, ulp_dir), wp.float32(1.0e-12))
        bump = wp.float32(1.0)
        for _ in range(8):
            rem = max_t - t_cursor
            if rem <= wp.float32(0.0):
                break
            rq = wp.mesh_query_ray(mesh_id, p + d * t_cursor, d, rem)
            if not rq.result:
                break
            hf = rq.face
            t_tot = t_cursor + rq.t
            if (
                hf == st
                or t_tot <= min_t
                or (t_tot <= base_step and rq.sign * vol_sign_f32 >= wp.float32(0.0))
            ):
                t_cursor = t_tot + base_step * bump
                bump = bump * wp.float32(2.0)
                continue
            if rq.sign * vol_sign_f32 < wp.float32(0.0):
                out_chord[tid] = t_tot
                out_hit_face[tid] = hf
                out_uv[tid] = wp.vec2f(rq.u, rq.v)
                return
            break

        out_chord[tid] = wp.float32(-1.0)
        out_hit_face[tid] = wp.int32(-1)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_filter_only_f32_kernel(
        ray_dir: wp.array(dtype=wp.vec3f),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        smooth_f32: wp.array2d(dtype=wp.vec3f),
        uv_in: wp.array(dtype=wp.vec2f),
        cos_opening: wp.float32,
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
    ) -> None:
        """Opposing-wall smooth-normal filter when confirm_midpoints=False."""
        tid = wp.tid()
        t = chords[tid]
        if t <= wp.float32(0.0):
            return
        if _passes_opposing_wall_f32(
            ray_dir[tid], hit_faces[tid], uv_in[tid], tri_n_f32, smooth_f32, cos_opening
        ) == wp.int32(0):
            chords[tid] = wp.float32(-1.0)
            hit_faces[tid] = wp.int32(-1)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_check_nested_cavities_kernel(
        mesh_id: wp.uint64,
        neg_tri_ids: wp.array(dtype=wp.int32),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        origin_f64: wp.vec3d,
        aabb_lo: wp.vec3f,
        aabb_hi: wp.vec3f,
        t_start: wp.float32,
        step_eps: wp.float32,
        max_t: wp.float32,
        out_ok: wp.array(dtype=wp.int32),
    ) -> None:
        """Verify each negative-volume shell is an internal cavity (solid on -normal side)."""
        idx = wp.tid()
        st = neg_tri_ids[idx]
        if st < wp.int32(0):
            wp.atomic_min(out_ok, 0, wp.int32(0))
            return
        ts = tris[st]
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        c_f64 = (verts_f64[ts[0]] + verts_f64[ts[1]] + verts_f64[ts[2]]) * inv3
        rel = c_f64 - origin_f64
        p_f = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        n_out = tri_n_f32[st]
        d = wp.vec3f(-n_out[0], -n_out[1], -n_out[2])
        t_cursor = t_start
        ulp_dir = wp.max(
            wp.abs(p_f[0] * d[0]),
            wp.max(wp.abs(p_f[1] * d[1]), wp.abs(p_f[2] * d[2])),
        ) * wp.float32(5.0e-7)
        base_step = wp.max(step_eps, ulp_dir)
        bump = wp.float32(1.0)
        hit_t = wp.float32(-1.0)
        for _ in range(12):
            rem = max_t - t_cursor
            if rem <= wp.float32(0.0):
                break
            rq = wp.mesh_query_ray(mesh_id, p_f + d * t_cursor, d, rem)
            if not rq.result:
                break
            t_tot = t_cursor + rq.t
            if rq.face == st or t_tot <= wp.float32(1.0e-5):
                t_cursor = t_tot + base_step * bump
                bump = bump * wp.float32(2.0)
                continue
            hit_t = t_tot
            break
        if hit_t <= wp.float32(0.0):
            wp.atomic_min(out_ok, 0, wp.int32(0))
            return
        mid = p_f + d * (wp.float32(0.5) * hit_t)
        dd = _nearest_aabb_dir_dist(mid, aabb_lo, aabb_hi)
        pdir1 = wp.vec3f(dd[0], dd[1], dd[2])
        pdir2 = wp.vec3f(
            dd[0] + wp.float32(0.0313),
            dd[1] - wp.float32(0.0279),
            dd[2] + wp.float32(0.0193),
        )
        pdir3 = wp.vec3f(
            dd[0] - wp.float32(0.0247),
            dd[1] + wp.float32(0.0371),
            dd[2] - wp.float32(0.0239),
        )
        c1 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir1)
        c2 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir2)
        c3 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir3)
        votes = (c1 & wp.int32(1)) + (c2 & wp.int32(1)) + (c3 & wp.int32(1))
        if votes < wp.int32(2):
            wp.atomic_min(out_ok, 0, wp.int32(0))

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_filter_confirm_back_ray_kernel(
        mesh_id: wp.uint64,
        ray_start: wp.array(dtype=wp.vec3f),
        ray_dir: wp.array(dtype=wp.vec3f),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        smooth_f32: wp.array2d(dtype=wp.vec3f),
        uv_in: wp.array(dtype=wp.vec2f),
        cos_opening: wp.float32,
        confirm_thresh: wp.float32,
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
        tiebreak_tids: wp.array(dtype=wp.int32),
        tiebreak_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        """Fused opposing-wall filter + ultra-short bounded back-ray midpoint sign confirmation."""
        tid = wp.tid()
        t = chords[tid]
        if t <= wp.float32(0.0):
            return
        d = ray_dir[tid]
        if _passes_opposing_wall_f32(
            d, hit_faces[tid], uv_in[tid], tri_n_f32, smooth_f32, cos_opening
        ) == wp.int32(0):
            chords[tid] = wp.float32(-1.0)
            hit_faces[tid] = wp.int32(-1)
            return

        if confirm_thresh > wp.float32(0.0) and t <= confirm_thresh:
            slot = wp.atomic_add(tiebreak_cnt, 0, wp.int32(1))
            tiebreak_tids[slot] = tid
            return

        half_t = wp.float32(0.5) * t
        mid = ray_start[tid] + d * half_t
        back_d = wp.vec3f(-d[0], -d[1], -d[2])
        max_back = half_t + wp.max(wp.float32(0.05), wp.float32(0.05) * t)
        rq = wp.mesh_query_ray(mesh_id, mid, back_d, max_back)
        if not (rq.result and rq.sign < wp.float32(0.0)):
            slot = wp.atomic_add(tiebreak_cnt, 0, wp.int32(1))
            tiebreak_tids[slot] = tid

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_filter_confirm_parity_kernel(
        mesh_id: wp.uint64,
        ray_start: wp.array(dtype=wp.vec3f),
        ray_dir: wp.array(dtype=wp.vec3f),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        smooth_f32: wp.array2d(dtype=wp.vec3f),
        uv_in: wp.array(dtype=wp.vec2f),
        aabb_lo: wp.vec3f,
        aabb_hi: wp.vec3f,
        cos_opening: wp.float32,
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
        tiebreak_tids: wp.array(dtype=wp.int32),
        tiebreak_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        """Fused smooth-normal filter + orientation-independent ray-parity midpoint check."""
        tid = wp.tid()
        t = chords[tid]
        if t <= wp.float32(0.0):
            return
        d = ray_dir[tid]
        if _passes_opposing_wall_f32(
            d, hit_faces[tid], uv_in[tid], tri_n_f32, smooth_f32, cos_opening
        ) == wp.int32(0):
            chords[tid] = wp.float32(-1.0)
            hit_faces[tid] = wp.int32(-1)
            return

        mid = ray_start[tid] + d * (wp.float32(0.5) * t)
        dd = _nearest_aabb_dir_dist(mid, aabb_lo, aabb_hi)
        pdir = wp.vec3f(dd[0], dd[1], dd[2])
        c0 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir)
        if (c0 & wp.int32(1)) == wp.int32(0):
            slot = wp.atomic_add(tiebreak_cnt, 0, wp.int32(1))
            tiebreak_tids[slot] = tid

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_confirm_parity_tiebreak_kernel(
        mesh_id: wp.uint64,
        ray_start: wp.array(dtype=wp.vec3f),
        ray_dir: wp.array(dtype=wp.vec3f),
        aabb_lo: wp.vec3f,
        aabb_hi: wp.vec3f,
        tiebreak_tids: wp.array(dtype=wp.int32),
        tiebreak_cnt: wp.array(dtype=wp.int32),
        stride: wp.int32,
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
    ) -> None:
        """Independent 3-ray majority-vote parity confirmation for flagged candidate rays."""
        cnt = tiebreak_cnt[0]
        i = wp.tid()
        while i < cnt:
            tid = tiebreak_tids[i]
            t = chords[tid]
            if t > wp.float32(0.0):
                mid = ray_start[tid] + ray_dir[tid] * (wp.float32(0.5) * t)
                dd = _nearest_aabb_dir_dist(mid, aabb_lo, aabb_hi)
                pdir1 = wp.vec3f(dd[0], dd[1], dd[2])
                pdir2 = wp.vec3f(
                    dd[0] + wp.float32(0.0313),
                    dd[1] - wp.float32(0.0279),
                    dd[2] + wp.float32(0.0193),
                )
                pdir3 = wp.vec3f(
                    dd[0] - wp.float32(0.0247),
                    dd[1] + wp.float32(0.0371),
                    dd[2] - wp.float32(0.0239),
                )
                v1 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir1) & wp.int32(1)
                v2 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir2) & wp.int32(1)
                if v1 == v2:
                    if v1 == wp.int32(0):
                        chords[tid] = wp.float32(-1.0)
                        hit_faces[tid] = wp.int32(-1)
                else:
                    v3 = wp.mesh_query_ray_count_intersections(mesh_id, mid, pdir3) & wp.int32(1)
                    if v3 == wp.int32(0):
                        chords[tid] = wp.float32(-1.0)
                        hit_faces[tid] = wp.int32(-1)
            i = i + stride

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_filter_confirm_winding_kernel(
        orig_mesh_id: wp.uint64,
        ray_start: wp.array(dtype=wp.vec3f),
        ray_dir: wp.array(dtype=wp.vec3f),
        tri_n_f32: wp.array(dtype=wp.vec3f),
        smooth_f32: wp.array2d(dtype=wp.vec3f),
        uv_in: wp.array(dtype=wp.vec2f),
        cos_opening: wp.float32,
        do_filter: wp.int32,
        max_t: wp.float32,
        confirm_thresh: wp.float32,
        vol_sign_f32: wp.float32,
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
    ) -> None:
        """Generalized winding-number midpoint check for non-watertight shells / hybrid mode."""
        tid = wp.tid()
        t = chords[tid]
        if t <= wp.float32(0.0):
            return
        d = ray_dir[tid]
        if do_filter != wp.int32(0):
            if _passes_opposing_wall_f32(
                d, hit_faces[tid], uv_in[tid], tri_n_f32, smooth_f32, cos_opening
            ) == wp.int32(0):
                chords[tid] = wp.float32(-1.0)
                hit_faces[tid] = wp.int32(-1)
                return
        if t > confirm_thresh:
            return
        mid = ray_start[tid] + d * (wp.float32(0.5) * t)
        wn_thresh = wp.float32(0.5) if vol_sign_f32 >= wp.float32(0.0) else wp.float32(-0.5)
        wq = wp.mesh_query_point_sign_winding_number(
            orig_mesh_id, mid, max_t, wp.float32(2.0), wn_thresh
        )
        if not (wq.result and wq.sign * vol_sign_f32 < wp.float32(0.0)):
            chords[tid] = wp.float32(-1.0)
            hit_faces[tid] = wp.int32(-1)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_reduce_pass1_kernel(
        chords: wp.array(dtype=wp.float32),
        area_w_i64: wp.array(dtype=wp.int64),
        n_rays: wp.int32,
        stride: wp.int32,
        min_t_cut: wp.float32,
        has_min_wall: wp.int32,
        viol_floor_f32: wp.float32,
        hist1_banked: wp.array(dtype=wp.int64),
        stats_striped: wp.array(dtype=wp.int64),
        min_t_f32: wp.array(dtype=wp.float32),
    ) -> None:
        """Grid-stride Pass-1 reduction with RLE bin coalescing, 4-way banked hist, striped scalars."""
        tid = wp.tid()
        bank_base = (tid & wp.int32(3)) * wp.int32(2048)

        loc_n_valid = wp.int64(0)
        loc_n_viol = wp.int64(0)
        loc_viol_w = wp.int64(0)
        loc_min_t = wp.float32(1.0e30)
        prev_b1 = wp.int32(-1)
        prev_w = wp.int64(0)

        i = tid
        while i < n_rays:
            t = chords[i]
            if t > min_t_cut and wp.isfinite(t):
                w = area_w_i64[i]
                loc_n_valid = loc_n_valid + wp.int64(1)
                if t < loc_min_t:
                    loc_min_t = t
                b1 = _hist1_bin(t)
                if b1 == prev_b1:
                    prev_w = prev_w + w
                else:
                    if prev_b1 >= wp.int32(0):
                        wp.atomic_add(hist1_banked, bank_base + prev_b1, prev_w)
                    prev_b1 = b1
                    prev_w = w
                if has_min_wall != wp.int32(0) and t < viol_floor_f32:
                    loc_n_viol = loc_n_viol + wp.int64(1)
                    loc_viol_w = loc_viol_w + w
            i = i + stride

        if prev_b1 >= wp.int32(0):
            wp.atomic_add(hist1_banked, bank_base + prev_b1, prev_w)
        if loc_n_valid > wp.int64(0):
            s = tid & wp.int32(63)
            wp.atomic_add(stats_striped, s, loc_n_valid)
            if loc_n_viol > wp.int64(0):
                wp.atomic_add(stats_striped, wp.int32(64) + s, loc_n_viol)
                wp.atomic_add(stats_striped, wp.int32(128) + s, loc_viol_w)
            if loc_min_t < min_t_f32[0]:
                wp.atomic_min(min_t_f32, 0, loc_min_t)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_collapse_hist1_kernel(
        hist1_banked: wp.array(dtype=wp.int64),
        stats_striped: wp.array(dtype=wp.int64),
        out_hist1: wp.array(dtype=wp.int64),
        out_super1: wp.array(dtype=wp.int64),
        out_stats_i64: wp.array(dtype=wp.int64),
    ) -> None:
        """2048-thread parallel collapse of 4-banked hist1 -> flat hist1[2048] + super1[64] + scalars."""
        b = wp.tid()
        s = (
            hist1_banked[b]
            + hist1_banked[wp.int32(2048) + b]
            + hist1_banked[wp.int32(4096) + b]
            + hist1_banked[wp.int32(6144) + b]
        )
        out_hist1[b] = s
        if s > wp.int64(0):
            wp.atomic_add(out_super1, b >> wp.int32(5), s)

        if b == wp.int32(0):
            nv = wp.int64(0)
            nvi = wp.int64(0)
            vw = wp.int64(0)
            for k in range(64):
                nv = nv + stats_striped[k]
                nvi = nvi + stats_striped[wp.int32(64) + k]
                vw = vw + stats_striped[wp.int32(128) + k]
            out_stats_i64[0] = nv
            out_stats_i64[2] = nvi
            out_stats_i64[3] = vw

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_select_pass1_kernel(
        hist1: wp.array(dtype=wp.int64),
        super1: wp.array(dtype=wp.int64),
        stats_i64: wp.array(dtype=wp.int64),
        out_q_b1: wp.array(dtype=wp.int32),
        out_q_rem: wp.array(dtype=wp.int64),
        out_q_lo: wp.array(dtype=wp.float32),
        out_q_hi: wp.array(dtype=wp.float32),
        out_q_inv_span: wp.array(dtype=wp.float32),
    ) -> None:
        """3-thread parallel 2-level super-bin Pass-1 quantile selector (p01, p05, median)."""
        k = wp.tid()
        n_valid = stats_i64[0]
        if n_valid <= wp.int64(0):
            if k == wp.int32(0):
                stats_i64[1] = wp.int64(0)
            out_q_b1[k] = wp.int32(-1)
            out_q_rem[k] = wp.int64(0)
            out_q_lo[k] = wp.float32(0.0)
            out_q_hi[k] = wp.float32(0.0)
            out_q_inv_span[k] = wp.float32(0.0)
            return

        tot_w = wp.int64(0)
        last_nz_g = wp.int32(0)
        for g in range(64):
            gw = super1[g]
            if gw > wp.int64(0):
                last_nz_g = g
                tot_w = tot_w + gw
        if k == wp.int32(0):
            stats_i64[1] = tot_w

        q_frac = wp.float64(0.01)
        if k == wp.int32(1):
            q_frac = wp.float64(0.05)
        elif k == wp.int32(2):
            q_frac = wp.float64(0.50)
        target = wp.int64(wp.float64(tot_w) * q_frac)

        cum = wp.int64(0)
        win_g = last_nz_g
        for g in range(64):
            gw = super1[g]
            if gw > wp.int64(0):
                if cum + gw >= target:
                    win_g = g
                    break
                cum = cum + gw

        base = win_g * wp.int32(32)
        win_b = base
        win_r = wp.int64(0)
        found = wp.int32(0)
        for j in range(32):
            hw = hist1[base + j]
            if hw > wp.int64(0):
                win_b = base + j
                if cum + hw >= target:
                    win_r = target - cum
                    found = wp.int32(1)
                    break
                cum = cum + hw
        if found == wp.int32(0):
            win_r = hist1[win_b]

        out_q_b1[k] = win_b
        out_q_rem[k] = win_r
        lo_k = _bin1_lo_f32(win_b)
        hi_k = _bin1_hi_f32(win_b)
        span_k = wp.max(hi_k - lo_k, wp.float32(1.0e-12))
        out_q_lo[k] = lo_k
        out_q_hi[k] = hi_k
        out_q_inv_span[k] = wp.float32(4096.0) / span_k

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_reduce_pass2_kernel(
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
        area_w_i64: wp.array(dtype=wp.int64),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
        n_rays: wp.int32,
        stride: wp.int32,
        min_t_cut: wp.float32,
        has_min_wall: wp.int32,
        viol_floor_f64: wp.float64,
        viol_floor_f32: wp.float32,
        refine_tol_f32: wp.float32,
        q_b1: wp.array(dtype=wp.int32),
        q_lo: wp.array(dtype=wp.float32),
        q_hi: wp.array(dtype=wp.float32),
        q_inv_span: wp.array(dtype=wp.float32),
        min_t_f32: wp.array(dtype=wp.float32),
        vol_sign: wp.float64,
        hist2: wp.array(dtype=wp.int64),
        witness2: wp.array(dtype=wp.int32),
        stats_i64: wp.array(dtype=wp.int64),
    ) -> None:
        """Range-guarded Pass-2 sub-histogram: skips log2 & area_w loads on ~97% of rays!"""
        b1_0 = q_b1[0]
        b1_1 = q_b1[1]
        b1_2 = q_b1[2]
        use1 = b1_1 != b1_0
        use2 = (b1_2 != b1_0) and (b1_2 != b1_1)

        lo0 = q_lo[0]
        hi0 = q_hi[0]
        lo1 = q_lo[1]
        hi1 = q_hi[1]
        lo2 = q_lo[2]
        hi2 = q_hi[2]
        inv0 = q_inv_span[0]
        inv1 = q_inv_span[1]
        inv2 = q_inv_span[2]

        # Padded float32 range guards (exact _hist1_bin verified inside, skips log2 on ~97% of rays)
        lo0_p = lo0 * wp.float32(0.999)
        hi0_p = hi0 * wp.float32(1.001)
        lo1_p = lo1 * wp.float32(0.999)
        hi1_p = hi1 * wp.float32(1.001)
        lo2_p = lo2 * wp.float32(0.999)
        hi2_p = hi2 * wp.float32(1.001)

        mt = min_t_f32[0]
        min_tol = wp.max(refine_tol_f32, wp.float32(5.0e-4) * mt)
        min_cut = mt + min_tol
        btol = wp.max(refine_tol_f32, wp.float32(5.0e-4) * viol_floor_f32)

        tid = wp.tid()
        while tid < n_rays:
            t = chords[tid]
            if t > min_t_cut and wp.isfinite(t):
                in_any = (
                    (t >= lo0_p and t <= hi0_p)
                    or (use1 and t >= lo1_p and t <= hi1_p)
                    or (use2 and t >= lo2_p and t <= hi2_p)
                )
                if in_any:
                    b1 = _hist1_bin(t)
                    m0 = b1 == b1_0
                    m1 = use1 and (b1 == b1_1)
                    m2 = use2 and (b1 == b1_2)
                    if m0 or m1 or m2:
                        w = area_w_i64[tid]
                        if m0:
                            sub0 = wp.clamp(wp.int32((t - lo0) * inv0), wp.int32(0), wp.int32(4095))
                            wp.atomic_add(hist2, sub0, w)
                            wp.atomic_min(witness2, sub0, tid)
                        if m1:
                            sub1 = wp.clamp(wp.int32((t - lo1) * inv1), wp.int32(0), wp.int32(4095))
                            idx1 = wp.int32(4096) + sub1
                            wp.atomic_add(hist2, idx1, w)
                            wp.atomic_min(witness2, idx1, tid)
                        if m2:
                            sub2 = wp.clamp(wp.int32((t - lo2) * inv2), wp.int32(0), wp.int32(4095))
                            idx2 = wp.int32(8192) + sub2
                            wp.atomic_add(hist2, idx2, w)
                            wp.atomic_min(witness2, idx2, tid)

                near_min = t <= min_cut
                near_bound = (has_min_wall != wp.int32(0)) and (wp.abs(t - viol_floor_f32) <= btol)
                if near_min or near_bound:
                    hf = hit_faces[tid]
                    t_ex = _refine_chord_f64(
                        tid, hf, wp.float64(t),
                        verts_f64, tris, tri_normals,
                        corner_smooth_0, corner_smooth_1, corner_smooth_2,
                        tri_insets, valid_tri_ids, tri_offsets, n_valid_tris,
                        vol_sign,
                    )
                    if near_min:
                        min_base = wp.max(wp.float64(0.0), wp.float64(mt) - wp.float64(min_tol))
                        denom = wp.max(wp.float64(2.0) * wp.float64(min_tol), wp.float64(1.0e-12))
                        norm_k = wp.clamp((t_ex - min_base) / denom, wp.float64(0.0), wp.float64(1.0))
                        t_key = wp.int64(wp.round(norm_k * wp.float64(1.0e11)))
                        packed = (t_key << wp.int64(26)) | wp.int64(tid & wp.int32(67108863))
                        wp.atomic_min(stats_i64, 4, packed)
                    if near_bound:
                        was_viol = t < viol_floor_f32
                        is_viol = t_ex < viol_floor_f64
                        if is_viol and not was_viol:
                            wb = area_w_i64[tid]
                            wp.atomic_add(stats_i64, 2, wp.int64(1))
                            wp.atomic_add(stats_i64, 3, wb)
                        elif was_viol and not is_viol:
                            wb = area_w_i64[tid]
                            wp.atomic_add(stats_i64, 2, wp.int64(-1))
                            wp.atomic_add(stats_i64, 3, -wb)
            tid = tid + stride

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_sum_hist2_super_kernel(
        hist2: wp.array(dtype=wp.int64),
        out_super2: wp.array(dtype=wp.int64),
    ) -> None:
        """192-thread parallel super-bin reduction of 3 x 4096 Pass-2 sub-histograms."""
        tid = wp.tid()
        base = tid * wp.int32(64)
        s = wp.int64(0)
        for j in range(64):
            s = s + hist2[base + j]
        out_super2[tid] = s

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_finalize_f64_kernel(
        chords: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
        q_b1: wp.array(dtype=wp.int32),
        q_rem: wp.array(dtype=wp.int64),
        hist2: wp.array(dtype=wp.int64),
        super2: wp.array(dtype=wp.int64),
        witness2: wp.array(dtype=wp.int32),
        stats_i64: wp.array(dtype=wp.int64),
        vol_sign: wp.float64,
        out_summary_f64: wp.array(dtype=wp.float64),
    ) -> None:
        """4-thread parallel FP64 finalizer: tid=0 worst ray/endpoints, tid=1..3 p01/p05/median."""
        lane = wp.tid()
        n_valid = stats_i64[0]
        if lane == wp.int32(0):
            out_summary_f64[0] = wp.float64(n_valid)
            out_summary_f64[1] = wp.float64(stats_i64[2])
            out_summary_f64[2] = wp.float64(stats_i64[3])
            out_summary_f64[3] = wp.float64(stats_i64[1])
            out_summary_f64[15] = wp.float64(-1.0)
            out_summary_f64[16] = wp.float64(-1.0)
        if n_valid <= wp.int64(0):
            return

        packed_min = stats_i64[4]
        worst_tid = wp.int32(packed_min & wp.int64(67108863))

        if lane == wp.int32(0):
            worst_hf = hit_faces[worst_tid]
            bw = _bary_r2_inset_f64(worst_tid, tri_insets, valid_tri_ids, tri_offsets, n_valid_tris)
            u = bw[0]
            v = bw[1]
            w = bw[2]
            st = wp.int32(bw[3])
            ts = tris[st]
            p_f64 = u * verts_f64[ts[0]] + v * verts_f64[ts[1]] + w * verts_f64[ts[2]]
            n_out = u * corner_smooth_0[st] + v * corner_smooth_1[st] + w * corner_smooth_2[st]
            n_len = wp.sqrt(_dot3d(n_out, n_out))
            if n_len > wp.float64(1.0e-12):
                n_out = n_out / n_len
            else:
                n_out = tri_normals[st]
            d_f64 = wp.vec3d(-vol_sign * n_out[0], -vol_sign * n_out[1], -vol_sign * n_out[2])

            t_worst = wp.float64(chords[worst_tid])
            if worst_hf >= wp.int32(0):
                tb = tris[worst_hf]
                v0 = verts_f64[tb[0]]
                v1 = verts_f64[tb[1]]
                v2 = verts_f64[tb[2]]
                e1 = v1 - v0
                e2 = v2 - v0
                h_vec = _cross3d(d_f64, e2)
                det = _dot3d(e1, h_vec)
                if wp.abs(det) > wp.float64(1.0e-24):
                    inv_det = wp.float64(1.0) / det
                    s_vec = p_f64 - v0
                    q_vec = _cross3d(s_vec, e1)
                    t_cand = inv_det * _dot3d(e2, q_vec)
                    if t_cand > wp.float64(0.0):
                        t_worst = t_cand

            exit_pt = p_f64 + d_f64 * t_worst
            out_summary_f64[4] = t_worst
            out_summary_f64[5] = p_f64[0]
            out_summary_f64[6] = p_f64[1]
            out_summary_f64[7] = p_f64[2]
            out_summary_f64[8] = exit_pt[0]
            out_summary_f64[9] = exit_pt[1]
            out_summary_f64[10] = exit_pt[2]
            out_summary_f64[11] = wp.float64(worst_tid)
            out_summary_f64[15] = wp.float64(st)
            out_summary_f64[16] = wp.float64(worst_hf)
            return

        k = lane - wp.int32(1)
        b0 = q_b1[0]
        b1 = q_b1[1]
        b2 = q_b1[2]
        slot = wp.int32(0)
        if k == wp.int32(1):
            slot = wp.int32(0) if b1 == b0 else wp.int32(1)
        elif k == wp.int32(2):
            if b2 == b0:
                slot = wp.int32(0)
            elif b2 == b1:
                slot = wp.int32(0) if b1 == b0 else wp.int32(1)
            else:
                slot = wp.int32(2)

        s_base = slot * wp.int32(64)
        rem = q_rem[k]
        cum = wp.int64(0)
        win_g = wp.int32(0)
        for g in range(64):
            gw = super2[s_base + g]
            if gw > wp.int64(0):
                win_g = g
                if cum + gw >= rem:
                    break
                cum = cum + gw

        h_base = (s_base + win_g) * wp.int32(64)
        win_tid = worst_tid
        for j in range(64):
            hw = hist2[h_base + j]
            if hw > wp.int64(0):
                wt = witness2[h_base + j]
                if wt < wp.int32(2147483647):
                    win_tid = wt
                cum = cum + hw
                if cum >= rem:
                    break

        q_val = _refine_chord_f64(
            win_tid, hit_faces[win_tid], wp.float64(chords[win_tid]),
            verts_f64, tris, tri_normals,
            corner_smooth_0, corner_smooth_1, corner_smooth_2,
            tri_insets, valid_tri_ids, tri_offsets, n_valid_tris,
            vol_sign,
        )
        out_summary_f64[12 + k] = q_val

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_export_samples_f64_kernel(
        chords_f32: wp.array(dtype=wp.float32),
        hit_faces: wp.array(dtype=wp.int32),
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        tri_insets: wp.array(dtype=wp.vec3d),
        valid_tri_ids: wp.array(dtype=wp.int32),
        tri_offsets: wp.array(dtype=wp.int32),
        n_valid_tris: wp.int32,
        min_t_cut: wp.float32,
        vol_sign: wp.float64,
        out_sample_pts_f64: wp.array(dtype=wp.vec3d),
        out_chords_f64: wp.array(dtype=wp.float64),
    ) -> None:
        """Export exact FP64 sample points and Moller-Trumbore chords when return_samples=True."""
        tid = wp.tid()
        bw = _bary_r2_inset_f64(tid, tri_insets, valid_tri_ids, tri_offsets, n_valid_tris)
        u = bw[0]
        v = bw[1]
        w = bw[2]
        st = wp.int32(bw[3])
        ts = tris[st]
        p_f64 = u * verts_f64[ts[0]] + v * verts_f64[ts[1]] + w * verts_f64[ts[2]]
        out_sample_pts_f64[tid] = p_f64

        t_f32 = chords_f32[tid]
        hf = hit_faces[tid]
        if t_f32 <= min_t_cut or hf < wp.int32(0) or not wp.isfinite(t_f32):
            out_chords_f64[tid] = wp.float64(-1.0)
            return

        n_out = u * corner_smooth_0[st] + v * corner_smooth_1[st] + w * corner_smooth_2[st]
        n_len = wp.sqrt(_dot3d(n_out, n_out))
        if n_len > wp.float64(1.0e-12):
            n_out = n_out / n_len
        else:
            n_out = tri_normals[st]
        d_f64 = wp.vec3d(-vol_sign * n_out[0], -vol_sign * n_out[1], -vol_sign * n_out[2])

        tb = tris[hf]
        v0 = verts_f64[tb[0]]
        v1 = verts_f64[tb[1]]
        v2 = verts_f64[tb[2]]
        e1 = v1 - v0
        e2 = v2 - v0
        h_vec = _cross3d(d_f64, e2)
        det = _dot3d(e1, h_vec)
        t_ex = wp.float64(t_f32)
        if wp.abs(det) > wp.float64(1.0e-24):
            inv_det = wp.float64(1.0) / det
            s_vec = p_f64 - v0
            q_vec = _cross3d(s_vec, e1)
            t_cand = inv_det * _dot3d(e2, q_vec)
            if t_cand > wp.float64(0.0):
                t_ex = t_cand
        out_chords_f64[tid] = t_ex

    # --- 100% GPU-Resident Deterministic Triangle Sample Allocation Kernels ---
    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_mark_valid_kernel(
        tri_areas_f64: wp.array(dtype=wp.float64),
        out_valid_flag: wp.array(dtype=wp.int32),
    ) -> None:
        t = wp.tid()
        out_valid_flag[t] = wp.int32(1) if tri_areas_f64[t] > wp.float64(1.0e-12) else wp.int32(0)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_compact_valid_kernel(
        valid_flag: wp.array(dtype=wp.int32),
        valid_prefix: wp.array(dtype=wp.int32),
        out_valid_t: wp.array(dtype=wp.int32),
    ) -> None:
        t = wp.tid()
        if valid_flag[t] != wp.int32(0):
            out_valid_t[valid_prefix[t] - wp.int32(1)] = t

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_init_identity_kernel(
        out_valid_t: wp.array(dtype=wp.int32),
        out_offsets: wp.array(dtype=wp.int32),
        n_valid: wp.int32,
        fill_offsets: wp.int32,
    ) -> None:
        i = wp.tid()
        out_valid_t[i] = i
        if fill_offsets != wp.int32(0):
            out_offsets[i] = i
            if i == wp.int32(0):
                out_offsets[n_valid] = n_valid

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_fill_unit_offsets_kernel(
        out_offsets: wp.array(dtype=wp.int32),
        n_valid: wp.int32,
    ) -> None:
        i = wp.tid()
        out_offsets[i] = i
        if i == wp.int32(0):
            out_offsets[n_valid] = n_valid

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_sum_valid_area_kernel(
        tri_areas_f64: wp.array(dtype=wp.float64),
        valid_t: wp.array(dtype=wp.int32),
        n_valid: wp.int32,
        n_workers: wp.int32,
        out_stripes: wp.array(dtype=wp.float64),
    ) -> None:
        w = wp.tid()
        acc = wp.float64(0.0)
        i = w
        while i < n_valid:
            acc += tri_areas_f64[valid_t[i]]
            i += n_workers
        out_stripes[w] = acc

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_floor_frac_kernel(
        tri_areas_f64: wp.array(dtype=wp.float64),
        valid_t: wp.array(dtype=wp.int32),
        total_area_f64: wp.float64,
        n_extra_f64: wp.float64,
        out_extra: wp.array(dtype=wp.int32),
        out_keys_u64: wp.array(dtype=wp.uint64),
        out_vals_i32: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        a = tri_areas_f64[valid_t[i]]
        exact_ex = n_extra_f64 * (a / total_area_f64)
        ex = wp.int32(wp.floor(exact_ex))
        frac = wp.clamp(exact_ex - wp.float64(ex), wp.float64(0.0), wp.float64(1.0))
        out_extra[i] = ex
        q53 = wp.uint64(wp.floor(frac * wp.float64(9007199254740992.0)))
        out_keys_u64[i] = wp.uint64(9007199254740992) - q53
        out_vals_i32[i] = i

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_add_rem_kernel(
        sorted_vals_i32: wp.array(dtype=wp.int32),
        out_extra: wp.array(dtype=wp.int32),
    ) -> None:
        k = wp.tid()
        idx = sorted_vals_i32[k]
        out_extra[idx] = out_extra[idx] + wp.int32(1)

    @wp.kernel(enable_backward=False, grid_stride=False)
    def _wall_alloc_finalize_counts_kernel(
        extra_i32: wp.array(dtype=wp.int32),
        add_const: wp.int32,
        out_counts: wp.array(dtype=wp.int32),
        out_offsets: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        out_counts[i] = extra_i32[i] + add_const
        if i == wp.int32(0):
            out_offsets[0] = wp.int32(0)

    _WALL_KERNELS = {
        "alloc_mark_valid": _wall_alloc_mark_valid_kernel,
        "alloc_compact_valid": _wall_alloc_compact_valid_kernel,
        "alloc_init_identity": _wall_alloc_init_identity_kernel,
        "alloc_fill_unit_offsets": _wall_alloc_fill_unit_offsets_kernel,
        "alloc_sum_valid_area": _wall_alloc_sum_valid_area_kernel,
        "alloc_floor_frac": _wall_alloc_floor_frac_kernel,
        "alloc_add_rem": _wall_alloc_add_rem_kernel,
        "alloc_finalize_counts": _wall_alloc_finalize_counts_kernel,
        "precompute_rays": _wall_precompute_rays_kernel,
        "compute_tri_insets": _wall_compute_tri_insets_kernel,
        "pack_normals_f32": _wall_pack_normals_f32_kernel,
        "reset_scratch": _wall_reset_scratch_kernel,
        "raycast_raw_f32": _wall_raycast_raw_f32_kernel,
        "filter_only_f32": _wall_filter_only_f32_kernel,
        "check_nested_cavities": _wall_check_nested_cavities_kernel,
        "filter_confirm_back_ray": _wall_filter_confirm_back_ray_kernel,
        "filter_confirm_parity": _wall_filter_confirm_parity_kernel,
        "confirm_parity_tiebreak": _wall_confirm_parity_tiebreak_kernel,
        "filter_confirm_winding": _wall_filter_confirm_winding_kernel,
        "reduce_pass1": _wall_reduce_pass1_kernel,
        "collapse_hist1": _wall_collapse_hist1_kernel,
        "select_pass1": _wall_select_pass1_kernel,
        "reduce_pass2": _wall_reduce_pass2_kernel,
        "sum_hist2_super": _wall_sum_hist2_super_kernel,
        "finalize_f64": _wall_finalize_f64_kernel,
        "export_samples_f64": _wall_export_samples_f64_kernel,
    }
    return _WALL_KERNELS
