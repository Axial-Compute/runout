"""NVIDIA Warp GPU device functions and kernels for exact FP64 CAD spatial verification."""
from __future__ import annotations

import threading
from typing import Any

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

_WARP_KERNELS: dict[str, Any] | None = None
_WARP_KERNELS_LOCK = threading.Lock()


def _get_warp_kernels() -> dict[str, Any]:
    """Lazily define and cache NVIDIA Warp FP64-refined BVH kernels (thread-safe)."""
    global _WARP_KERNELS
    if _WARP_KERNELS is not None:
        return _WARP_KERNELS
    if wp is None:
        raise RuntimeError("warp-lang is not installed")
    with _WARP_KERNELS_LOCK:
        if _WARP_KERNELS is not None:
            return _WARP_KERNELS
        return _build_warp_kernels_locked()


def _build_warp_kernels_locked() -> dict[str, Any]:
    global _WARP_KERNELS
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
    def _aabb_gap_sq_f64(
        lo_a: wp.vec3d, hi_a: wp.vec3d, lo_b: wp.vec3d, hi_b: wp.vec3d
    ) -> wp.float64:
        zero = wp.float64(0.0)
        dx = wp.max(zero, wp.max(lo_a[0] - hi_b[0], lo_b[0] - hi_a[0]))
        dy = wp.max(zero, wp.max(lo_a[1] - hi_b[1], lo_b[1] - hi_a[1]))
        dz = wp.max(zero, wp.max(lo_a[2] - hi_b[2], lo_b[2] - hi_a[2]))
        return dx * dx + dy * dy + dz * dz

    @wp.func
    def _point_tri_dist_sq_f64(
        p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d
    ) -> wp.float64:
        """Exact Christer Ericson (RTCD §5.1.5) closest-point-on-triangle squared distance in FP64."""
        zero = wp.float64(0.0)
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = _dot3d(ab, ap)
        d2 = _dot3d(ac, ap)
        if d1 <= zero and d2 <= zero:
            return _dot3d(ap, ap)

        bp = p - b
        d3 = _dot3d(ab, bp)
        d4 = _dot3d(ac, bp)
        if d3 >= zero and d4 <= d3:
            return _dot3d(bp, bp)

        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            denom = d1 - d3
            v = d1 / denom if denom > wp.float64(1.0e-30) else zero
            diff = p - (a + v * ab)
            return _dot3d(diff, diff)

        cp = p - c
        d5 = _dot3d(ab, cp)
        d6 = _dot3d(ac, cp)
        if d6 >= zero and d5 <= d6:
            return _dot3d(cp, cp)

        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            denom = d2 - d6
            w = d2 / denom if denom > wp.float64(1.0e-30) else zero
            diff = p - (a + w * ac)
            return _dot3d(diff, diff)

        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            denom = (d4 - d3) + (d5 - d6)
            w = (d4 - d3) / denom if denom > wp.float64(1.0e-30) else zero
            diff = p - (b + w * (c - b))
            return _dot3d(diff, diff)

        denom = va + vb + vc
        if denom > wp.float64(1.0e-30):
            inv_d = wp.float64(1.0) / denom
            v = vb * inv_d
            w = vc * inv_d
            diff = p - (a + v * ab + w * ac)
            return _dot3d(diff, diff)
        # Degenerate triangle fallback: minimum distance to the 3 edges
        e_ab = _dot3d(ab, ab)
        t_ab = wp.clamp(_dot3d(ap, ab) / e_ab, zero, wp.float64(1.0)) if e_ab > wp.float64(1.0e-30) else zero
        r0 = p - (a + t_ab * ab)
        best = _dot3d(r0, r0)
        e_ac = _dot3d(ac, ac)
        t_ac = wp.clamp(_dot3d(ap, ac) / e_ac, zero, wp.float64(1.0)) if e_ac > wp.float64(1.0e-30) else zero
        r1 = p - (a + t_ac * ac)
        best = wp.min(best, _dot3d(r1, r1))
        bc = c - b
        e_bc = _dot3d(bc, bc)
        t_bc = wp.clamp(_dot3d(bp, bc) / e_bc, zero, wp.float64(1.0)) if e_bc > wp.float64(1.0e-30) else zero
        r2 = p - (b + t_bc * bc)
        return wp.min(best, _dot3d(r2, r2))

    @wp.func
    def _dd_two_sum(a: wp.float64, b: wp.float64) -> wp.vec2d:
        s = a + b
        bb = s - a
        e = (a - (s - bb)) + (b - bb)
        return wp.vec2d(s, e)

    @wp.func
    def _dd_split(a: wp.float64) -> wp.vec2d:
        c = wp.float64(134217729.0) * a
        hi = c - (c - a)
        lo = a - hi
        return wp.vec2d(hi, lo)

    @wp.func
    def _dd_two_prod(a: wp.float64, b: wp.float64) -> wp.vec2d:
        p = a * b
        sa = _dd_split(a)
        sb = _dd_split(b)
        err = ((sa[0] * sb[0] - p) + sa[0] * sb[1] + sa[1] * sb[0]) + sa[1] * sb[1]
        return wp.vec2d(p, err)

    @wp.func
    def _dd_add(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
        s = _dd_two_sum(a[0], b[0])
        t = _dd_two_sum(a[1], b[1])
        c = s[1] + t[0]
        v = _dd_two_sum(s[0], c)
        w = t[1] + v[1]
        return _dd_two_sum(v[0], w)

    @wp.func
    def _dd_sub(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
        return _dd_add(a, wp.vec2d(-b[0], -b[1]))

    @wp.func
    def _dd_mul(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
        p = _dd_two_prod(a[0], b[0])
        c = a[0] * b[1] + a[1] * b[0]
        return _dd_two_sum(p[0], p[1] + c)

    @wp.func
    def _dd_pt_seg_dist_sq_f64(
        p: wp.vec3d,
        a: wp.vec3d,
        dx: wp.vec2d,
        dy: wp.vec2d,
        dz: wp.vec2d,
        len_sq_f: wp.float64,
    ) -> wp.float64:
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        vx = _dd_two_sum(p[0], -a[0])
        vy = _dd_two_sum(p[1], -a[1])
        vz = _dd_two_sum(p[2], -a[2])
        t_f = zero
        if len_sq_f > zero:
            pr = _dd_add(_dd_add(_dd_mul(vx, dx), _dd_mul(vy, dy)), _dd_mul(vz, dz))
            t_f = wp.clamp((pr[0] + pr[1]) / len_sq_f, zero, one)
        td = wp.vec2d(t_f, zero)
        rx = _dd_sub(vx, _dd_mul(td, dx))
        ry = _dd_sub(vy, _dd_mul(td, dy))
        rz = _dd_sub(vz, _dd_mul(td, dz))
        if t_f > zero and t_f < one and len_sq_f > zero:
            res = _dd_add(_dd_add(_dd_mul(rx, dx), _dd_mul(ry, dy)), _dd_mul(rz, dz))
            dt = wp.clamp(t_f + (res[0] + res[1]) / len_sq_f, zero, one) - t_f
            dtd = wp.vec2d(dt, zero)
            rx = _dd_sub(rx, _dd_mul(dtd, dx))
            ry = _dd_sub(ry, _dd_mul(dtd, dy))
            rz = _dd_sub(rz, _dd_mul(dtd, dz))
        d2 = _dd_add(_dd_add(_dd_mul(rx, rx), _dd_mul(ry, ry)), _dd_mul(rz, rz))
        return wp.max(zero, d2[0] + d2[1])

    @wp.func
    def _seg_seg_dist_sq_dd_f64(
        p1: wp.vec3d, q1: wp.vec3d, p2: wp.vec3d, q2: wp.vec3d
    ) -> wp.float64:
        """106-bit double-double exact segment-segment squared distance for nearly-parallel skew edges."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        d1x = _dd_two_sum(q1[0], -p1[0])
        d1y = _dd_two_sum(q1[1], -p1[1])
        d1z = _dd_two_sum(q1[2], -p1[2])

        d2x = _dd_two_sum(q2[0], -p2[0])
        d2y = _dd_two_sum(q2[1], -p2[1])
        d2z = _dd_two_sum(q2[2], -p2[2])

        rx = _dd_two_sum(p1[0], -p2[0])
        ry = _dd_two_sum(p1[1], -p2[1])
        rz = _dd_two_sum(p1[2], -p2[2])

        a_dd = _dd_add(_dd_add(_dd_mul(d1x, d1x), _dd_mul(d1y, d1y)), _dd_mul(d1z, d1z))
        e_dd = _dd_add(_dd_add(_dd_mul(d2x, d2x), _dd_mul(d2y, d2y)), _dd_mul(d2z, d2z))
        a_f = a_dd[0] + a_dd[1]
        e_f = e_dd[0] + e_dd[1]

        wx = _dd_sub(_dd_mul(d1y, d2z), _dd_mul(d1z, d2y))
        wy = _dd_sub(_dd_mul(d1z, d2x), _dd_mul(d1x, d2z))
        wz = _dd_sub(_dd_mul(d1x, d2y), _dd_mul(d1y, d2x))
        wsq_dd = _dd_add(_dd_add(_dd_mul(wx, wx), _dd_mul(wy, wy)), _dd_mul(wz, wz))
        wsq_f = wsq_dd[0] + wsq_dd[1]

        if a_f > zero and e_f > zero and wsq_f > wp.float64(1.0e-300):
            rd1 = _dd_add(_dd_add(_dd_mul(rx, d1x), _dd_mul(ry, d1y)), _dd_mul(rz, d1z))
            k = (rd1[0] + rd1[1]) / a_f
            kd = wp.vec2d(k, zero)
            rsx = _dd_sub(rx, _dd_mul(kd, d1x))
            rsy = _dd_sub(ry, _dd_mul(kd, d1y))
            rsz = _dd_sub(rz, _dd_mul(kd, d1z))

            c2x = _dd_sub(_dd_mul(d2y, rsz), _dd_mul(d2z, rsy))
            c2y = _dd_sub(_dd_mul(d2z, rsx), _dd_mul(d2x, rsz))
            c2z = _dd_sub(_dd_mul(d2x, rsy), _dd_mul(d2y, rsx))
            snum = _dd_add(_dd_add(_dd_mul(wx, c2x), _dd_mul(wy, c2y)), _dd_mul(wz, c2z))
            s_raw = (snum[0] + snum[1]) / wsq_f - k
            if s_raw >= zero and s_raw <= one:
                c1x = _dd_sub(_dd_mul(d1y, rsz), _dd_mul(d1z, rsy))
                c1y = _dd_sub(_dd_mul(d1z, rsx), _dd_mul(d1x, rsz))
                c1z = _dd_sub(_dd_mul(d1x, rsy), _dd_mul(d1y, rsx))
                tnum = _dd_add(_dd_add(_dd_mul(wx, c1x), _dd_mul(wy, c1y)), _dd_mul(wz, c1z))
                t_raw = (tnum[0] + tnum[1]) / wsq_f
                if t_raw >= zero and t_raw <= one:
                    wr_dd = _dd_add(_dd_add(_dd_mul(wx, rsx), _dd_mul(wy, rsy)), _dd_mul(wz, rsz))
                    wr_f = wr_dd[0] + wr_dd[1]
                    return wp.max(zero, (wr_f * wr_f) / wsq_f)

        best = _dd_pt_seg_dist_sq_f64(p1, p2, d2x, d2y, d2z, e_f)
        best = wp.min(best, _dd_pt_seg_dist_sq_f64(q1, p2, d2x, d2y, d2z, e_f))
        best = wp.min(best, _dd_pt_seg_dist_sq_f64(p2, p1, d1x, d1y, d1z, a_f))
        best = wp.min(best, _dd_pt_seg_dist_sq_f64(q2, p1, d1x, d1y, d1z, a_f))
        return best

    @wp.func
    def _pt_seg_dist_sq_f64(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d) -> wp.float64:
        zero = wp.float64(0.0)
        ab = b - a
        ap = p - a
        e = _dot3d(ab, ab)
        if e <= wp.float64(1.0e-30):
            return _dot3d(ap, ap)
        t = wp.clamp(_dot3d(ap, ab) / e, zero, wp.float64(1.0))
        d = ap - t * ab
        return _dot3d(d, d)

    @wp.func
    def _seg_seg_dist_sq_f64(
        p1: wp.vec3d, q1: wp.vec3d, p2: wp.vec3d, q2: wp.vec3d
    ) -> wp.float64:
        """Exact cancellation-free FP64 segment-segment squared distance with scale-aware 106-bit fallback."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        eps = wp.float64(1.0e-30)
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = _dot3d(d1, d1)
        e = _dot3d(d2, d2)
        f = _dot3d(d2, r)
        s = zero
        t = zero
        if a <= eps and e <= eps:
            return _dot3d(r, r)
        if a <= eps:
            t = wp.clamp(f / e, zero, one)
        else:
            c = _dot3d(d1, r)
            if e <= eps:
                s = wp.clamp(-c / a, zero, one)
            else:
                b = _dot3d(d1, d2)
                l1 = wp.sqrt(a)
                l2 = wp.sqrt(e)
                u_hat = d1 / l1
                v_hat = d2 / l2
                w = _cross3d(u_hat, v_hat)
                w_sq = _dot3d(w, w)
                scale_sq = wp.max(a, wp.max(e, _dot3d(r, r)))
                w_thresh = wp.max(wp.float64(1.0e-16), wp.float64(1.0e-13) * scale_sq)
                if w_sq > w_thresh and scale_sq <= wp.float64(1.0e8):
                    ru = _dot3d(r, u_hat)
                    rs = r - ru * u_hat
                    s_raw = (_dot3d(w, _cross3d(v_hat, rs)) / w_sq - ru) / l1
                    if s_raw >= zero and s_raw <= one:
                        t_raw = _dot3d(w, _cross3d(u_hat, rs)) / (l2 * w_sq)
                        if t_raw >= zero and t_raw <= one:
                            rc = rs + (s_raw * l1 + ru) * u_hat - t_raw * d2
                            wr = _dot3d(w, rc)
                            return wp.max(zero, (wr * wr) / w_sq)
                        s = s_raw
                        t = t_raw
                    else:
                        s = wp.clamp(s_raw, zero, one)
                        t = (b * s + f) / e
                    if t < zero:
                        t = zero
                        s = wp.clamp(-c / a, zero, one)
                    elif t > one:
                        t = one
                        s = wp.clamp((b - c) / a, zero, one)
                else:
                    if scale_sq <= wp.float64(1.0e6):
                        delta_sq = wp.float64(2.0) * wp.min(a, e) * (w_sq + wp.float64(1.0e-29))
                        d_bnd = _pt_seg_dist_sq_f64(p1, p2, q2)
                        d_bnd = wp.min(d_bnd, _pt_seg_dist_sq_f64(q1, p2, q2))
                        d_bnd = wp.min(d_bnd, _pt_seg_dist_sq_f64(p2, p1, q1))
                        d_bnd = wp.min(d_bnd, _pt_seg_dist_sq_f64(q2, p1, q1))
                        if delta_sq <= wp.float64(1.0e-24) or (
                            delta_sq <= wp.float64(0.5) * d_bnd
                            and delta_sq * delta_sq <= wp.float64(1.0e-24) * d_bnd
                        ):
                            return d_bnd
                    return _seg_seg_dist_sq_dd_f64(p1, q1, p2, q2)
        diff = r + (s * d1 - t * d2)
        return _dot3d(diff, diff)

    @wp.func
    def _seg_intersects_tri_f64(
        p0: wp.vec3d, p1: wp.vec3d, v0: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d
    ) -> wp.int32:
        """Coplanar-safe exact FP64 plane-crossing segment-triangle intersection test."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        e0 = v1 - v0
        e2_raw = v2 - v0
        n_raw = _cross3d(e0, e2_raw)
        n_sq = _dot3d(n_raw, n_raw)
        if n_sq <= wp.float64(1.0e-30):
            return wp.int32(0)
        n_unit = n_raw / wp.sqrt(n_sq)
        h0 = _dot3d(p0 - v0, n_unit)
        h1 = _dot3d(p1 - v0, n_unit)
        tol = wp.float64(1.0e-11)
        if (h0 > tol and h1 > tol) or (h0 < -tol and h1 < -tol):
            return wp.int32(0)
        dh = h0 - h1
        if wp.abs(dh) <= wp.float64(1.0e-20):
            return wp.int32(0)
        t = wp.clamp(h0 / dh, zero, one)
        hit = p0 + t * (p1 - p0)
        if wp.abs(_dot3d(hit - v0, n_unit)) > wp.float64(1.0e-10):
            return wp.int32(0)
        tol_sq = tol * tol
        d0 = _dot3d(_cross3d(e0, hit - v0), n_unit)
        if d0 < zero and d0 * d0 > tol_sq * _dot3d(e0, e0):
            return wp.int32(0)
        e1 = v2 - v1
        d1 = _dot3d(_cross3d(e1, hit - v1), n_unit)
        if d1 < zero and d1 * d1 > tol_sq * _dot3d(e1, e1):
            return wp.int32(0)
        e2 = v0 - v2
        d2 = _dot3d(_cross3d(e2, hit - v2), n_unit)
        if d2 < zero and d2 * d2 > tol_sq * _dot3d(e2, e2):
            return wp.int32(0)
        return wp.int32(1)

    @wp.func
    def _tri_tri_dist_sq_f64(
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        b0: wp.vec3d,
        b1: wp.vec3d,
        b2: wp.vec3d,
        aabb_overlap: wp.int32,
    ) -> wp.float64:
        """Exact FP64 squared Euclidean distance between triangles (a0,a1,a2) and (b0,b1,b2)."""
        zero = wp.float64(0.0)
        if aabb_overlap != wp.int32(0):
            if _seg_intersects_tri_f64(a0, a1, b0, b1, b2) != wp.int32(0):
                return zero
            if _seg_intersects_tri_f64(a1, a2, b0, b1, b2) != wp.int32(0):
                return zero
            if _seg_intersects_tri_f64(a2, a0, b0, b1, b2) != wp.int32(0):
                return zero
            if _seg_intersects_tri_f64(b0, b1, a0, a1, a2) != wp.int32(0):
                return zero
            if _seg_intersects_tri_f64(b1, b2, a0, a1, a2) != wp.int32(0):
                return zero
            if _seg_intersects_tri_f64(b2, b0, a0, a1, a2) != wp.int32(0):
                return zero

        best = _point_tri_dist_sq_f64(a0, b0, b1, b2)
        best = wp.min(best, _point_tri_dist_sq_f64(a1, b0, b1, b2))
        best = wp.min(best, _point_tri_dist_sq_f64(a2, b0, b1, b2))
        best = wp.min(best, _point_tri_dist_sq_f64(b0, a0, a1, a2))
        best = wp.min(best, _point_tri_dist_sq_f64(b1, a0, a1, a2))
        best = wp.min(best, _point_tri_dist_sq_f64(b2, a0, a1, a2))

        best = wp.min(best, _seg_seg_dist_sq_f64(a0, a1, b0, b1))
        best = wp.min(best, _seg_seg_dist_sq_f64(a0, a1, b1, b2))
        best = wp.min(best, _seg_seg_dist_sq_f64(a0, a1, b2, b0))
        best = wp.min(best, _seg_seg_dist_sq_f64(a1, a2, b0, b1))
        best = wp.min(best, _seg_seg_dist_sq_f64(a1, a2, b1, b2))
        best = wp.min(best, _seg_seg_dist_sq_f64(a1, a2, b2, b0))
        best = wp.min(best, _seg_seg_dist_sq_f64(a2, a0, b0, b1))
        best = wp.min(best, _seg_seg_dist_sq_f64(a2, a0, b1, b2))
        best = wp.min(best, _seg_seg_dist_sq_f64(a2, a0, b2, b0))
        return wp.max(zero, best)

    @wp.func
    def _aabb_gap_sq_f32(
        lo_a: wp.vec3f, hi_a: wp.vec3f, lo_b: wp.vec3f, hi_b: wp.vec3f
    ) -> wp.float32:
        zero = wp.float32(0.0)
        dx = wp.max(zero, wp.max(lo_a[0] - hi_b[0], lo_b[0] - hi_a[0]))
        dy = wp.max(zero, wp.max(lo_a[1] - hi_b[1], lo_b[1] - hi_a[1]))
        dz = wp.max(zero, wp.max(lo_a[2] - hi_b[2], lo_b[2] - hi_a[2]))
        return dx * dx + dy * dy + dz * dz

    @wp.func
    def _point_tri_dist_sq_f32(
        p: wp.vec3f, a: wp.vec3f, b: wp.vec3f, c: wp.vec3f
    ) -> wp.float32:
        zero = wp.float32(0.0)
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= zero and d2 <= zero:
            return wp.dot(ap, ap)
        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= zero and d4 <= d3:
            return wp.dot(bp, bp)
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            denom = d1 - d3
            v = d1 / denom if denom > wp.float32(1.0e-18) else zero
            diff = p - (a + v * ab)
            return wp.dot(diff, diff)
        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= zero and d5 <= d6:
            return wp.dot(cp, cp)
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            denom = d2 - d6
            w = d2 / denom if denom > wp.float32(1.0e-18) else zero
            diff = p - (a + w * ac)
            return wp.dot(diff, diff)
        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            denom = (d4 - d3) + (d5 - d6)
            w = (d4 - d3) / denom if denom > wp.float32(1.0e-18) else zero
            diff = p - (b + w * (c - b))
            return wp.dot(diff, diff)
        denom = va + vb + vc
        if denom > wp.float32(1.0e-18):
            inv_d = wp.float32(1.0) / denom
            v = vb * inv_d
            w = vc * inv_d
            diff = p - (a + v * ab + w * ac)
            return wp.dot(diff, diff)
        e_ab = wp.dot(ab, ab)
        t_ab = wp.clamp(wp.dot(ap, ab) / e_ab, zero, wp.float32(1.0)) if e_ab > wp.float32(1.0e-18) else zero
        r0 = p - (a + t_ab * ab)
        best = wp.dot(r0, r0)
        e_ac = wp.dot(ac, ac)
        t_ac = wp.clamp(wp.dot(ap, ac) / e_ac, zero, wp.float32(1.0)) if e_ac > wp.float32(1.0e-18) else zero
        r1 = p - (a + t_ac * ac)
        best = wp.min(best, wp.dot(r1, r1))
        bc = c - b
        e_bc = wp.dot(bc, bc)
        t_bc = wp.clamp(wp.dot(bp, bc) / e_bc, zero, wp.float32(1.0)) if e_bc > wp.float32(1.0e-18) else zero
        r2 = p - (b + t_bc * bc)
        return wp.min(best, wp.dot(r2, r2))

    @wp.func
    def _seg_seg_dist_sq_f32(
        p1: wp.vec3f, q1: wp.vec3f, p2: wp.vec3f, q2: wp.vec3f
    ) -> wp.float32:
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        eps = wp.float32(1.0e-20)
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = wp.dot(d1, d1)
        e = wp.dot(d2, d2)
        if a <= eps and e <= eps:
            return wp.dot(r, r)
        if a <= eps:
            t = wp.clamp(wp.dot(d2, r) / e, zero, one)
            diff = r - t * d2
            return wp.dot(diff, diff)
        if e <= eps:
            s = wp.clamp(-wp.dot(d1, r) / a, zero, one)
            diff = r + s * d1
            return wp.dot(diff, diff)
        b = wp.dot(d1, d2)
        denom = a * e - b * b
        if denom > wp.float32(1.0e-2) * a * e:
            c = wp.dot(d1, r)
            f = wp.dot(d2, r)
            s = wp.clamp((b * f - c * e) / denom, zero, one)
            t = (b * s + f) / e
            if t < zero:
                t = zero
                s = wp.clamp(-c / a, zero, one)
            elif t > one:
                t = one
                s = wp.clamp((b - c) / a, zero, one)
            diff = r + (s * d1 - t * d2)
            return wp.dot(diff, diff)
        # Parallel or nearly-parallel: conservative orthogonal decomposition lower bound
        L = wp.sqrt(a)
        u = d1 / L
        p21 = p2 - p1
        q21 = q2 - p1
        d_other = d2
        if e > a:
            L = wp.sqrt(e)
            u = d2 / L
            p21 = p1 - p2
            q21 = q1 - p2
            d_other = d1
        u_a = wp.dot(p21, u)
        u_b = wp.dot(q21, u)
        g_u = wp.max(zero, wp.max(-wp.max(u_a, u_b), wp.min(u_a, u_b) - L))
        w0 = p21 - u_a * u
        wd = d_other - wp.dot(d_other, u) * u
        wdd = wp.dot(wd, wd)
        w_sq = wp.dot(w0, w0)
        if wdd > eps:
            wd_len = wp.sqrt(wdd)
            wd_u = wd / wd_len
            alpha = wp.clamp(-wp.dot(w0, wd_u), zero, wd_len)
            w_min = w0 + alpha * wd_u
            w_sq = wp.dot(w_min, w_min)
        return g_u * g_u + w_sq

    @wp.func
    def _pt_seg_dist_sq_f32(p: wp.vec3f, a: wp.vec3f, b: wp.vec3f) -> wp.float32:
        ab = b - a
        e = wp.dot(ab, ab)
        if e <= wp.float32(1.0e-20):
            d = p - a
            return wp.dot(d, d)
        t = wp.clamp(wp.dot(p - a, ab) / e, wp.float32(0.0), wp.float32(1.0))
        d = p - (a + t * ab)
        return wp.dot(d, d)

    @wp.func
    def _seg_seg_dist_sq_f32_checked(
        p1: wp.vec3f, q1: wp.vec3f, p2: wp.vec3f, q2: wp.vec3f, cut_sq: wp.float32
    ) -> wp.float32:
        """Realizable FP32 seg-seg squared distance; returns -1.0 when near-parallel LB beats cut_sq."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        eps = wp.float32(1.0e-20)
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = wp.dot(d1, d1)
        e = wp.dot(d2, d2)
        if a <= eps and e <= eps:
            return wp.dot(r, r)
        if a <= eps:
            t = wp.clamp(wp.dot(d2, r) / e, zero, one)
            diff = r - t * d2
            return wp.dot(diff, diff)
        if e <= eps:
            s = wp.clamp(-wp.dot(d1, r) / a, zero, one)
            diff = r + s * d1
            return wp.dot(diff, diff)
        b = wp.dot(d1, d2)
        l1 = wp.sqrt(a)
        l2 = wp.sqrt(e)
        u_hat = d1 / l1
        v_hat = d2 / l2
        w = wp.cross(u_hat, v_hat)
        w_sq = wp.dot(w, w)
        if w_sq > wp.float32(1.0e-2):
            c = wp.dot(d1, r)
            f = wp.dot(d2, r)
            s_raw = wp.dot(w, wp.cross(v_hat, r)) / (l1 * w_sq)
            if s_raw >= zero and s_raw <= one:
                t_raw = wp.dot(w, wp.cross(u_hat, r)) / (l2 * w_sq)
                if t_raw >= zero and t_raw <= one:
                    wr = wp.dot(w, r)
                    return wp.max(zero, (wr * wr) / w_sq)
                s = s_raw
                t = t_raw
            else:
                s = wp.clamp(s_raw, zero, one)
                t = (b * s + f) / e
            if t < zero:
                t = zero
                s = wp.clamp(-c / a, zero, one)
            elif t > one:
                t = one
                s = wp.clamp((b - c) / a, zero, one)
            diff = r + (s * d1 - t * d2)
            return wp.dot(diff, diff)
        L = l1
        u = u_hat
        p21 = p2 - p1
        q21 = q2 - p1
        d_other = d2
        if e > a:
            L = l2
            u = v_hat
            p21 = p1 - p2
            q21 = q1 - p2
            d_other = d1
        u_a = wp.dot(p21, u)
        u_b = wp.dot(q21, u)
        g_u = wp.max(zero, wp.max(-wp.max(u_a, u_b), wp.min(u_a, u_b) - L))
        w0 = p21 - u_a * u
        wd = d_other - wp.dot(d_other, u) * u
        wdd = wp.dot(wd, wd)
        w_sq_p = wp.dot(w0, w0)
        if wdd > eps:
            wd_len = wp.sqrt(wdd)
            wd_u = wd / wd_len
            alpha = wp.clamp(-wp.dot(w0, wd_u), zero, wd_len)
            w_min = w0 + alpha * wd_u
            w_sq_p = wp.dot(w_min, w_min)
        lb_sq = g_u * g_u + w_sq_p
        if lb_sq > cut_sq:
            return lb_sq
        return wp.float32(-1.0)

    @wp.func
    def _seg_intersects_tri_f32_conservative(
        p0: wp.vec3f, p1: wp.vec3f, v0: wp.vec3f, v1: wp.vec3f, v2: wp.vec3f
    ) -> wp.int32:
        """Conservative FP32 segment-triangle hit test (zero false negatives; escalates to FP64)."""
        d = p1 - p0
        e1 = v1 - v0
        e2 = v2 - v0
        h = wp.cross(d, e2)
        det = wp.dot(e1, h)
        if wp.abs(det) <= wp.float32(1.0e-10):
            # Parallel/coplanar: handled exactly by point-tri & seg-seg distances right below!
            return wp.int32(0)
        inv_det = wp.float32(1.0) / det
        s = p0 - v0
        tol = wp.float32(1.0e-5)
        d_len = wp.sqrt(wp.dot(d, d))
        t_tol = wp.min(tol, wp.float32(1.0e-5) / wp.max(wp.float32(1.0), d_len))
        u = inv_det * wp.dot(s, h)
        if u < -tol or u > wp.float32(1.0) + tol:
            return wp.int32(0)
        q = wp.cross(s, e1)
        v = inv_det * wp.dot(d, q)
        if v < -tol or (u + v) > wp.float32(1.0) + tol:
            return wp.int32(0)
        t = inv_det * wp.dot(e2, q)
        if t >= -t_tol and t <= wp.float32(1.0) + t_tol:
            return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _tri_tri_dist_sq_f32(
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        aabb_overlap: wp.int32,
    ) -> wp.float32:
        """Fast centered FP32 broad-screen triangle-triangle squared distance (64x throughput on sm_120).

        Returns `-1.0` when conservative edge-triangle intersection triggers (lower bound = 0,
        do NOT tighten upper bound); returns `>= 0.0` exact FP32 squared distance otherwise.
        """
        zero = wp.float32(0.0)
        neg1 = wp.float32(-1.0)
        if aabb_overlap != wp.int32(0):
            if _seg_intersects_tri_f32_conservative(a0, a1, b0, b1, b2) != wp.int32(0):
                return neg1
            if _seg_intersects_tri_f32_conservative(a1, a2, b0, b1, b2) != wp.int32(0):
                return neg1
            if _seg_intersects_tri_f32_conservative(a2, a0, b0, b1, b2) != wp.int32(0):
                return neg1
            if _seg_intersects_tri_f32_conservative(b0, b1, a0, a1, a2) != wp.int32(0):
                return neg1
            if _seg_intersects_tri_f32_conservative(b1, b2, a0, a1, a2) != wp.int32(0):
                return neg1
            if _seg_intersects_tri_f32_conservative(b2, b0, a0, a1, a2) != wp.int32(0):
                return neg1
        best = _point_tri_dist_sq_f32(a0, b0, b1, b2)
        best = wp.min(best, _point_tri_dist_sq_f32(a1, b0, b1, b2))
        best = wp.min(best, _point_tri_dist_sq_f32(a2, b0, b1, b2))
        best = wp.min(best, _point_tri_dist_sq_f32(b0, a0, a1, a2))
        best = wp.min(best, _point_tri_dist_sq_f32(b1, a0, a1, a2))
        best = wp.min(best, _point_tri_dist_sq_f32(b2, a0, a1, a2))
        d = _seg_seg_dist_sq_f32_checked(a0, a1, b0, b1, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a0, a1, b1, b2, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a0, a1, b2, b0, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a1, a2, b0, b1, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a1, a2, b1, b2, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a1, a2, b2, b0, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a2, a0, b0, b1, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a2, a0, b1, b2, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_checked(a2, a0, b2, b0, best)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        return wp.max(zero, best)

    @wp.func
    def _closest_point_dist_on_bvh_f64(
        mesh_id: wp.uint64,
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        origin_f64: wp.vec3d,
        p_f64: wp.vec3d,
        max_dist_f32: wp.float32,
    ) -> wp.float64:
        rel = p_f64 - origin_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_no_sign(mesh_id, pf, max_dist_f32)
        if pq.result:
            tb = tris[pq.face]
            d2 = _point_tri_dist_sq_f64(
                p_f64, verts_f64[tb[0]], verts_f64[tb[1]], verts_f64[tb[2]]
            )
            return wp.sqrt(wp.max(wp.float64(0.0), d2))
        return wp.float64(max_dist_f32)

    @wp.kernel
    def _tri_bounds_vs_bvh_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        delta_a: wp.vec3d,
        mesh_b_id: wp.uint64,
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        safe_eps_b: wp.float64,
        max_dist_f32: wp.float32,
        tri_lb_out: wp.array(dtype=wp.float64),
        bounds_out: wp.array(dtype=wp.float64),  # [off+0]=min_lb, [off+1]=min_ub
        bounds_offset: wp.int32,
    ) -> None:
        tid = wp.tid()
        ta = tris_a[tid]
        a0 = verts_a[ta[0]] + delta_a
        a1 = verts_a[ta[1]] + delta_a
        a2 = verts_a[ta[2]] + delta_a
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3

        r0 = _dot3d(a0 - ca, a0 - ca)
        r1 = _dot3d(a1 - ca, a1 - ca)
        r2 = _dot3d(a2 - ca, a2 - ca)
        ra = wp.sqrt(wp.max(r0, wp.max(r1, r2)))

        dc = _closest_point_dist_on_bvh_f64(
            mesh_b_id, verts_b, tris_b, origin_b, ca, max_dist_f32
        )
        lb = wp.max(wp.float64(0.0), dc - ra - safe_eps_b)
        tri_lb_out[tid] = lb
        ub_idx = bounds_offset + wp.int32(1)
        if lb < bounds_out[bounds_offset]:
            wp.atomic_min(bounds_out, bounds_offset, lb)
        if dc < bounds_out[ub_idx]:
            wp.atomic_min(bounds_out, ub_idx, dc)

    @wp.kernel
    def _vert_ub_vs_bvh_kernel(
        verts_src: wp.array(dtype=wp.vec3d),
        delta_src: wp.vec3d,
        mesh_dst_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        max_dist_f32: wp.float32,
        bounds_out: wp.array(dtype=wp.float64),  # updates index bounds_offset + 1 (min_ub)
        bounds_offset: wp.int32,
    ) -> None:
        tid = wp.tid()
        p = verts_src[tid] + delta_src
        ub_idx = bounds_offset + wp.int32(1)
        cur_ub = bounds_out[ub_idx]
        gap2 = _aabb_gap_sq_f64(p, p, dst_lo, dst_hi)
        if gap2 > cur_ub * cur_ub + wp.float64(1.0e-9):
            return
        q_rad = wp.min(max_dist_f32, wp.float32(cur_ub) + wp.float32(0.05))
        d = _closest_point_dist_on_bvh_f64(
            mesh_dst_id, verts_dst, tris_dst, origin_dst, p, q_rad
        )
        if d < cur_ub:
            wp.atomic_min(bounds_out, ub_idx, d)

    @wp.kernel
    def _tri_tri_exact_bvh_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        delta_a: wp.vec3d,
        tri_lb_a: wp.array(dtype=wp.float64),
        mesh_b_id: wp.uint64,
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        bounds_buf: wp.array(dtype=wp.float64),  # [off+0]=min_lb, [off+1]=ub, [off+2]=exact_d
        active_cnt: wp.array(dtype=wp.int32),
        bounds_offset: wp.int32,
        active_slot: wp.int32,
    ) -> None:
        tid = wp.tid()
        ub_idx = bounds_offset + wp.int32(1)
        ex_idx = bounds_offset + wp.int32(2)
        best_d = wp.min(bounds_buf[ub_idx], bounds_buf[ex_idx])
        if best_d <= wp.float64(0.0):
            return
        if tri_lb_a[tid] > best_d + wp.float64(1.0e-9):
            return
        ta = tris_a[tid]
        a0 = verts_a[ta[0]] + delta_a
        a1 = verts_a[ta[1]] + delta_a
        a2 = verts_a[ta[2]] + delta_a

        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, b_lo, b_hi) > best_d * best_d + wp.float64(1.0e-9):
            return

        wp.atomic_add(active_cnt, active_slot, wp.int32(1))
        pad = best_d + safe_eps_b + wp.float64(1.0e-3)
        q_lo_d = lo_a - origin_b - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - origin_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))

        best_d2 = best_d * best_d
        found_better = wp.int32(0)
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        tol_ov = wp.float64(1.0e-12)
        while wp.mesh_query_aabb_next(q, tb_idx):
            g_best = wp.min(bounds_buf[ub_idx], bounds_buf[ex_idx])
            if g_best <= wp.float64(0.0):
                return
            g_best2 = g_best * g_best
            if g_best2 < best_d2:
                best_d2 = g_best2
            tb = tris_b[tb_idx]
            b0 = verts_b[tb[0]]
            b1 = verts_b[tb[1]]
            b2 = verts_b[tb[2]]
            lo_b = wp.vec3d(
                wp.min(b0[0], wp.min(b1[0], b2[0])),
                wp.min(b0[1], wp.min(b1[1], b2[1])),
                wp.min(b0[2], wp.min(b1[2], b2[2])),
            )
            hi_b = wp.vec3d(
                wp.max(b0[0], wp.max(b1[0], b2[0])),
                wp.max(b0[1], wp.max(b1[1], b2[1])),
                wp.max(b0[2], wp.max(b1[2], b2[2])),
            )
            if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + wp.float64(1.0e-12):
                continue
            ov = wp.int32(1)
            if (
                hi_a[0] < lo_b[0] - tol_ov
                or hi_b[0] < lo_a[0] - tol_ov
                or hi_a[1] < lo_b[1] - tol_ov
                or hi_b[1] < lo_a[1] - tol_ov
                or hi_a[2] < lo_b[2] - tol_ov
                or hi_b[2] < lo_a[2] - tol_ov
            ):
                ov = wp.int32(0)
            d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
            if d2 < best_d2:
                best_d2 = d2
                found_better = wp.int32(1)
                if best_d2 <= wp.float64(0.0):
                    break

        if found_better != wp.int32(0):
            d_final = wp.sqrt(wp.max(wp.float64(0.0), best_d2))
            if d_final < bounds_buf[ex_idx]:
                wp.atomic_min(bounds_buf, ex_idx, d_final)
            if d_final < bounds_buf[ub_idx]:
                wp.atomic_min(bounds_buf, ub_idx, d_final)

    @wp.func
    def _seg_strictly_pierces_tri_f64(
        p0: wp.vec3d,
        p1: wp.vec3d,
        v0: wp.vec3d,
        v1: wp.vec3d,
        v2: wp.vec3d,
        plane_tol: wp.float64,
    ) -> wp.int32:
        """Return 1 iff segment (p0,p1) strictly crosses the plane of triangle (v0,v1,v2) within the triangle."""
        e1 = v1 - v0
        e2 = v2 - v0
        n_raw = _cross3d(e1, e2)
        n_len2 = _dot3d(n_raw, n_raw)
        if n_len2 <= wp.float64(1.0e-30):
            return wp.int32(0)
        n_unit = n_raw / wp.sqrt(n_len2)
        h0 = _dot3d(p0 - v0, n_unit)
        h1 = _dot3d(p1 - v0, n_unit)
        if (h0 > plane_tol and h1 < -plane_tol) or (h0 < -plane_tol and h1 > plane_tol):
            t = h0 / (h0 - h1)
            hit = p0 + t * (p1 - p0)
            ap = hit - v0
            d00 = _dot3d(e1, e1)
            d01 = _dot3d(e1, e2)
            d11 = _dot3d(e2, e2)
            d20 = _dot3d(ap, e1)
            d21 = _dot3d(ap, e2)
            det = d00 * d11 - d01 * d01
            if det > wp.float64(1.0e-26) * (d00 * d11 + wp.float64(1.0e-30)):
                inv_d = wp.float64(1.0) / det
                u = (d11 * d20 - d01 * d21) * inv_d
                v = (d00 * d21 - d01 * d20) * inv_d
                eps_in = wp.float64(1.0e-6)
                eps_bd = wp.float64(1.0e-9)
                if u > eps_in and v > eps_in and (u + v) < wp.float64(1.0) - eps_in:
                    return wp.int32(2)
                if u >= -eps_bd and v >= -eps_bd and (u + v) <= wp.float64(1.0) + eps_bd:
                    return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _seg_pierce_hit_probe_f64(
        p0: wp.vec3d,
        p1: wp.vec3d,
        v0: wp.vec3d,
        v1: wp.vec3d,
        v2: wp.vec3d,
        n_src_out: wp.vec3d,
        c_src: wp.vec3d,
        sign_dst: wp.float64,
    ) -> wp.vec3d:
        """Compute an inward witness point strictly inside source solid A on the `-n_dst_out` side."""
        e1 = v1 - v0
        e2 = v2 - v0
        n_raw = _cross3d(e1, e2)
        n_unit = (n_raw / wp.max(wp.sqrt(_dot3d(n_raw, n_raw)), wp.float64(1.0e-15))) * sign_dst
        h0 = _dot3d(p0 - v0, n_unit)
        h1 = _dot3d(p1 - v0, n_unit)
        t = h0 / (h0 - h1)
        hit = p0 + t * (p1 - p0)
        seg = p1 - p0
        seg_len = wp.max(wp.sqrt(_dot3d(seg, seg)), wp.float64(1.0e-15))
        d_seg = seg / seg_len
        step = wp.min(wp.float64(1.0e-3), wp.float64(0.25) * wp.min(wp.abs(h0), wp.abs(h1)))
        if _dot3d(d_seg, n_unit) > wp.float64(0.0):
            d_seg = -d_seg
        to_c = c_src - hit
        to_c = to_c - d_seg * _dot3d(to_c, d_seg)
        to_c_len = wp.sqrt(_dot3d(to_c, to_c))
        c_step = wp.min(wp.float64(1.0e-3), wp.float64(0.25) * to_c_len)
        c_off = (to_c / to_c_len) * c_step if to_c_len > wp.float64(1.0e-12) else wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        return hit + d_seg * step + c_off - n_src_out * wp.float64(1.0e-3)

    @wp.func
    def _tri_tri_strict_cross_f64(
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        b0: wp.vec3d,
        b1: wp.vec3d,
        b2: wp.vec3d,
        plane_tol: wp.float64,
    ) -> wp.int32:
        """Return 1 iff non-coplanar triangles A and B strictly cross in their interiors (Möller interval overlap)."""
        na_raw = _cross3d(a1 - a0, a2 - a0)
        na_len2 = _dot3d(na_raw, na_raw)
        if na_len2 <= wp.float64(1.0e-30):
            return wp.int32(0)
        nb_raw = _cross3d(b1 - b0, b2 - b0)
        nb_len2 = _dot3d(nb_raw, nb_raw)
        if nb_len2 <= wp.float64(1.0e-30):
            return wp.int32(0)
        na = na_raw / wp.sqrt(na_len2)
        nb = nb_raw / wp.sqrt(nb_len2)

        ha0 = _dot3d(a0 - b0, nb)
        ha1 = _dot3d(a1 - b0, nb)
        ha2 = _dot3d(a2 - b0, nb)
        if wp.min(ha0, wp.min(ha1, ha2)) >= -plane_tol or wp.max(ha0, wp.max(ha1, ha2)) <= plane_tol:
            return wp.int32(0)

        hb0 = _dot3d(b0 - a0, na)
        hb1 = _dot3d(b1 - a0, na)
        hb2 = _dot3d(b2 - a0, na)
        if wp.min(hb0, wp.min(hb1, hb2)) >= -plane_tol or wp.max(hb0, wp.max(hb1, hb2)) <= plane_tol:
            return wp.int32(0)

        d_line = _cross3d(na, nb)
        d_len = wp.sqrt(_dot3d(d_line, d_line))
        if d_len <= wp.float64(1.0e-12):
            return wp.int32(0)
        d_dir = d_line / d_len

        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        eps_dh = wp.float64(1.0e-15)
        sa_min = wp.float64(1.0e300)
        sa_max = wp.float64(-1.0e300)
        if ha0 * ha1 <= zero and wp.abs(ha0 - ha1) > eps_dh:
            t = wp.clamp(ha0 / (ha0 - ha1), zero, one)
            s = _dot3d(a0 + t * (a1 - a0) - b0, d_dir)
            sa_min = wp.min(sa_min, s)
            sa_max = wp.max(sa_max, s)
        if ha1 * ha2 <= zero and wp.abs(ha1 - ha2) > eps_dh:
            t = wp.clamp(ha1 / (ha1 - ha2), zero, one)
            s = _dot3d(a1 + t * (a2 - a1) - b0, d_dir)
            sa_min = wp.min(sa_min, s)
            sa_max = wp.max(sa_max, s)
        if ha2 * ha0 <= zero and wp.abs(ha2 - ha0) > eps_dh:
            t = wp.clamp(ha2 / (ha2 - ha0), zero, one)
            s = _dot3d(a2 + t * (a0 - a2) - b0, d_dir)
            sa_min = wp.min(sa_min, s)
            sa_max = wp.max(sa_max, s)

        sb_min = wp.float64(1.0e300)
        sb_max = wp.float64(-1.0e300)
        if hb0 * hb1 <= zero and wp.abs(hb0 - hb1) > eps_dh:
            t = wp.clamp(hb0 / (hb0 - hb1), zero, one)
            s = _dot3d(b0 + t * (b1 - b0) - b0, d_dir)
            sb_min = wp.min(sb_min, s)
            sb_max = wp.max(sb_max, s)
        if hb1 * hb2 <= zero and wp.abs(hb1 - hb2) > eps_dh:
            t = wp.clamp(hb1 / (hb1 - hb2), zero, one)
            s = _dot3d(b1 + t * (b2 - b1) - b0, d_dir)
            sb_min = wp.min(sb_min, s)
            sb_max = wp.max(sb_max, s)
        if hb2 * hb0 <= zero and wp.abs(hb2 - hb0) > eps_dh:
            t = wp.clamp(hb2 / (hb2 - hb0), zero, one)
            s = _dot3d(b2 + t * (b0 - b2) - b0, d_dir)
            sb_min = wp.min(sb_min, s)
            sb_max = wp.max(sb_max, s)

        ov = wp.min(sa_max, sb_max) - wp.max(sa_min, sb_min)
        if ov > plane_tol:
            return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _seg_plane_hit_f64(
        p0: wp.vec3d,
        p1: wp.vec3d,
        v0: wp.vec3d,
        v1: wp.vec3d,
        v2: wp.vec3d,
    ) -> wp.vec3d:
        n_raw = _cross3d(v1 - v0, v2 - v0)
        h0 = _dot3d(p0 - v0, n_raw)
        h1 = _dot3d(p1 - v0, n_raw)
        dh = h0 - h1
        t = wp.clamp(h0 / dh, wp.float64(0.0), wp.float64(1.0)) if wp.abs(dh) > wp.float64(1.0e-30) else wp.float64(0.5)
        return p0 + t * (p1 - p0)

    @wp.func
    def _open_seam_straddle_f64(
        hit: wp.vec3d,
        n_src_geom: wp.vec3d,
        mesh_dst_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        plane_tol: wp.float64,
    ) -> wp.int32:
        """Return 1 iff destination triangles touching `hit` extend strictly onto both sides of `n_src_geom`."""
        rel = hit - origin_dst
        pad_f = wp.float32(1.0e-3)
        q_lo = wp.vec3f(wp.float32(rel[0]) - pad_f, wp.float32(rel[1]) - pad_f, wp.float32(rel[2]) - pad_f)
        q_hi = wp.vec3f(wp.float32(rel[0]) + pad_f, wp.float32(rel[1]) + pad_f, wp.float32(rel[2]) + pad_f)
        q = wp.mesh_query_aabb(mesh_dst_id, q_lo, q_hi)
        min_h = wp.float64(0.0)
        max_h = wp.float64(0.0)
        t_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, t_idx):
            tt = tris_dst[t_idx]
            u0 = verts_dst[tt[0]]
            u1 = verts_dst[tt[1]]
            u2 = verts_dst[tt[2]]
            if _point_tri_dist_sq_f64(hit, u0, u1, u2) <= wp.float64(1.0e-10):
                h0 = _dot3d(u0 - hit, n_src_geom)
                h1 = _dot3d(u1 - hit, n_src_geom)
                h2 = _dot3d(u2 - hit, n_src_geom)
                min_h = wp.min(min_h, wp.min(h0, wp.min(h1, h2)))
                max_h = wp.max(max_h, wp.max(h0, wp.max(h1, h2)))
                if min_h < -plane_tol and max_h > plane_tol:
                    return wp.int32(1)
        return wp.int32(0)

    @wp.kernel
    def _init_bounds_kernel(
        bounds_buf: wp.array(dtype=wp.float64),
        v0: wp.float64,
        v1: wp.float64,
        v2: wp.float64,
    ) -> None:
        bounds_buf[0] = v0
        bounds_buf[1] = v1
        bounds_buf[2] = v2

    @wp.kernel
    def _init_batch_pair_buffers_kernel(
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
        max_pen: wp.array(dtype=wp.float64),
        has_cross: wp.array(dtype=wp.int32),
        lb_init: wp.float64,
        ub_init: wp.float64,
    ) -> None:
        i = wp.tid()
        base = i * wp.int32(3)
        bounds_flat[base] = lb_init
        bounds_flat[base + wp.int32(1)] = ub_init
        bounds_flat[base + wp.int32(2)] = ub_init
        active_cnt[i] = wp.int32(0)
        max_pen[i] = wp.float64(0.0)
        has_cross[i] = wp.int32(0)

    @wp.kernel
    def _penetration_points_kernel(
        pts_src: wp.array(dtype=wp.vec3d),
        delta_src: wp.vec3d,
        mesh_dst_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        surf_tol: wp.float64,
        max_dist_f32: wp.float32,
        dst_pen_mode: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        out_slot: wp.int32,
    ) -> None:
        """Fast GPU inside-depth check: strict AABB interior -> sign_parity -> winding confirm (mode 1) or parity (mode 2)."""
        if dst_pen_mode == wp.int32(0):
            return
        tid = wp.tid()
        p = pts_src[tid] + delta_src
        box_eps = wp.float64(1.0e-7)
        if (
            p[0] <= dst_lo[0] + box_eps
            or p[0] >= dst_hi[0] - box_eps
            or p[1] <= dst_lo[1] + box_eps
            or p[1] >= dst_hi[1] - box_eps
            or p[2] <= dst_lo[2] + box_eps
            or p[2] >= dst_hi[2] - box_eps
        ):
            return
        rel = p - origin_dst
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        if dst_pen_mode == wp.int32(3):
            wq = wp.mesh_query_point_sign_winding_number(
                mesh_dst_id, pf, max_dist_f32, wp.float32(2.0), wp.float32(0.5)
            )
            if wq.result:
                tb = tris_dst[wq.face]
                d2 = _point_tri_dist_sq_f64(
                    p, verts_dst[tb[0]], verts_dst[tb[1]], verts_dst[tb[2]]
                )
                d = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d > surf_tol and d > out_max_pen[out_slot]:
                    is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
                    if is_in == wp.int32(0):
                        wq_neg = wp.mesh_query_point_sign_winding_number(
                            mesh_dst_id, pf, max_dist_f32, wp.float32(2.0), wp.float32(-0.5001)
                        )
                        if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                            is_in = wp.int32(1)
                    if is_in != wp.int32(0):
                        wp.atomic_max(out_max_pen, out_slot, d)
            return
        pq = wp.mesh_query_point_sign_parity(
            mesh_dst_id, pf, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
        )
        if pq.result and pq.sign < wp.float32(0.0):
            tb = tris_dst[pq.face]
            d2 = _point_tri_dist_sq_f64(
                p, verts_dst[tb[0]], verts_dst[tb[1]], verts_dst[tb[2]]
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d > surf_tol and d > out_max_pen[out_slot]:
                if dst_pen_mode == wp.int32(2):
                    wp.atomic_max(out_max_pen, out_slot, d)
                else:
                    wq = wp.mesh_query_point_sign_winding_number(
                        mesh_dst_id, pf, max_dist_f32, wp.float32(2.0), wp.float32(0.5)
                    )
                    if wq.result and wq.sign < wp.float32(0.0):
                        wp.atomic_max(out_max_pen, out_slot, d)

    @wp.func
    def _ray_hits_mesh_parity_f64(
        p: wp.vec3d,
        d_ray: wp.vec3d,
        mesh_id: wp.uint64,
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        origin: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        pad_f64: wp.float64,
    ) -> wp.int32:
        """Exact FP64 Moller-Trumbore parity raycast along d_ray via tight needle mesh_query_aabb."""
        rx = (dst_hi[0] - p[0]) if d_ray[0] >= wp.float64(0.0) else (p[0] - dst_lo[0])
        ry = (dst_hi[1] - p[1]) if d_ray[1] >= wp.float64(0.0) else (p[1] - dst_lo[1])
        rz = (dst_hi[2] - p[2]) if d_ray[2] >= wp.float64(0.0) else (p[2] - dst_lo[2])
        ax = wp.abs(d_ray[0])
        ay = wp.abs(d_ray[1])
        az = wp.abs(d_ray[2])
        tx = (rx / ax) if ax > wp.float64(1.0e-12) else wp.float64(1.0e30)
        ty = (ry / ay) if ay > wp.float64(1.0e-12) else wp.float64(1.0e30)
        tz = (rz / az) if az > wp.float64(1.0e-12) else wp.float64(1.0e30)
        t_max = wp.min(tx, wp.min(ty, tz)) + pad_f64
        if t_max <= wp.float64(0.0):
            return wp.int32(0)
        p_end = p + d_ray * t_max
        q_lo_d = (
            wp.vec3d(wp.min(p[0], p_end[0]), wp.min(p[1], p_end[1]), wp.min(p[2], p_end[2]))
            - origin
            - wp.vec3d(pad_f64, pad_f64, pad_f64)
        )
        q_hi_d = (
            wp.vec3d(wp.max(p[0], p_end[0]), wp.max(p[1], p_end[1]), wp.max(p[2], p_end[2]))
            - origin
            + wp.vec3d(pad_f64, pad_f64, pad_f64)
        )
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))
        q = wp.mesh_query_aabb(mesh_id, q_lo, q_hi)
        t_idx = wp.int32(0)
        hits = wp.int32(0)
        while wp.mesh_query_aabb_next(q, t_idx):
            tri = tris[t_idx]
            v0 = verts[tri[0]]
            v1 = verts[tri[1]]
            v2 = verts[tri[2]]
            e1 = v1 - v0
            e2 = v2 - v0
            h = _cross3d(d_ray, e2)
            det = _dot3d(e1, h)
            if wp.abs(det) > wp.float64(1.0e-24):
                inv_det = wp.float64(1.0) / det
                s = p - v0
                u = inv_det * _dot3d(s, h)
                if u >= wp.float64(0.0) and u <= wp.float64(1.0):
                    qv = _cross3d(s, e1)
                    v = inv_det * _dot3d(d_ray, qv)
                    if v >= wp.float64(0.0) and u + v <= wp.float64(1.0):
                        t_hit = inv_det * _dot3d(e2, qv)
                        if t_hit > wp.float64(1.0e-11):
                            hits = hits + wp.int32(1)
        return hits & wp.int32(1)

    @wp.func
    def _point_inside_mesh_parity_f64(
        p: wp.vec3d,
        mesh_id: wp.uint64,
        verts: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        origin: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        pad_f64: wp.float64,
    ) -> wp.int32:
        """3-ray majority-vote exact FP64 point-in-watertight-mesh parity test toward nearest AABB faces."""
        if (
            p[0] <= dst_lo[0]
            or p[0] >= dst_hi[0]
            or p[1] <= dst_lo[1]
            or p[1] >= dst_hi[1]
            or p[2] <= dst_lo[2]
            or p[2] >= dst_hi[2]
        ):
            return wp.int32(0)
        sx = wp.float64(1.0) if (dst_hi[0] - p[0]) <= (p[0] - dst_lo[0]) else wp.float64(-1.0)
        sy = wp.float64(1.0) if (dst_hi[1] - p[1]) <= (p[1] - dst_lo[1]) else wp.float64(-1.0)
        sz = wp.float64(1.0) if (dst_hi[2] - p[2]) <= (p[2] - dst_lo[2]) else wp.float64(-1.0)
        dx_m = wp.min(dst_hi[0] - p[0], p[0] - dst_lo[0])
        dy_m = wp.min(dst_hi[1] - p[1], p[1] - dst_lo[1])
        dz_m = wp.min(dst_hi[2] - p[2], p[2] - dst_lo[2])
        rx = wp.normalize(wp.vec3d(sx, wp.float64(1.372931e-6), wp.float64(2.718281e-6)))
        ry = wp.normalize(wp.vec3d(wp.float64(-2.113719e-6), sy, wp.float64(1.618034e-6)))
        rz = wp.normalize(wp.vec3d(wp.float64(1.414214e-6), wp.float64(-1.732051e-6), sz))
        # Order rays shortest-exit-first so surface-adjacent points exit AABB in O(1) tris!
        d0 = rx
        d1 = ry
        d2 = rz
        if dy_m <= dx_m and dy_m <= dz_m:
            d0 = ry
            d1 = rx if dx_m <= dz_m else rz
            d2 = rz if dx_m <= dz_m else rx
        elif dz_m <= dx_m and dz_m <= dy_m:
            d0 = rz
            d1 = rx if dx_m <= dy_m else ry
            d2 = ry if dx_m <= dy_m else rx
        elif dz_m < dy_m:
            d1 = rz
            d2 = ry
        v0 = _ray_hits_mesh_parity_f64(p, d0, mesh_id, verts, tris, origin, dst_lo, dst_hi, pad_f64)
        v1 = _ray_hits_mesh_parity_f64(p, d1, mesh_id, verts, tris, origin, dst_lo, dst_hi, pad_f64)
        if v0 == v1:
            return v0
        return _ray_hits_mesh_parity_f64(p, d2, mesh_id, verts, tris, origin, dst_lo, dst_hi, pad_f64)

    @wp.kernel
    def _shallow_pen_pts_f64_kernel(
        pts_src: wp.array(dtype=wp.vec3d),
        r0: wp.vec3d,
        r1: wp.vec3d,
        r2: wp.vec3d,
        delta_src: wp.vec3d,
        mesh_dst_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        box_eps: wp.float64,
        surf_tol: wp.float64,
        safe_eps: wp.float64,
        max_dist_f32: wp.float32,
        out_max_pen: wp.array(dtype=wp.float64),
        out_slot: wp.int32,
    ) -> None:
        """GPU-native exact FP64 shallow-penetration refinement for watertight touching pairs."""
        tid = wp.tid()
        pt = pts_src[tid]
        p = wp.vec3d(
            _dot3d(r0, pt) + delta_src[0],
            _dot3d(r1, pt) + delta_src[1],
            _dot3d(r2, pt) + delta_src[2],
        )
        if (
            p[0] <= dst_lo[0] + box_eps
            or p[0] >= dst_hi[0] - box_eps
            or p[1] <= dst_lo[1] + box_eps
            or p[1] >= dst_hi[1] - box_eps
            or p[2] <= dst_lo[2] + box_eps
            or p[2] >= dst_hi[2] - box_eps
        ):
            return
        rel = p - origin_dst
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        # Wave C already confirmed no inside point deeper than max(2*bvh_eps, 1e-5);
        # restricting search to this narrow boundary band prunes 99.9% of vertices at the BVH root!
        band_d = wp.float64(6.0) * safe_eps + wp.float64(2.0e-3)
        search_r = wp.min(max_dist_f32, wp.float32(band_d))
        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, search_r)
        if not pq.result:
            return
        tf = tris_dst[pq.face]
        best_d2 = _point_tri_dist_sq_f64(p, verts_dst[tf[0]], verts_dst[tf[1]], verts_dst[tf[2]])
        surf_tol_sq = surf_tol * surf_tol
        if best_d2 <= surf_tol_sq:
            return
        d_ub = wp.sqrt(wp.max(wp.float64(0.0), best_d2))
        cur_best = out_max_pen[out_slot]
        if d_ub <= cur_best:
            return
        # Tighten FP64 distance in the tiny local band first so flush points exit before any FP64 raycast!
        pad_d = safe_eps + wp.float64(1.0e-4)
        rad = wp.min(d_ub, band_d) + pad_d
        q_lo = wp.vec3f(wp.float32(rel[0] - rad), wp.float32(rel[1] - rad), wp.float32(rel[2] - rad))
        q_hi = wp.vec3f(wp.float32(rel[0] + rad), wp.float32(rel[1] + rad), wp.float32(rel[2] + rad))
        qa = wp.mesh_query_aabb(mesh_dst_id, q_lo, q_hi)
        t_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(qa, t_idx):
            tb = tris_dst[t_idx]
            d2 = _point_tri_dist_sq_f64(p, verts_dst[tb[0]], verts_dst[tb[1]], verts_dst[tb[2]])
            if d2 < best_d2:
                best_d2 = d2
                if best_d2 <= surf_tol_sq:
                    return
        d_exact = wp.sqrt(wp.max(wp.float64(0.0), best_d2))
        if d_exact <= surf_tol or d_exact <= out_max_pen[out_slot]:
            return
        if _point_inside_mesh_parity_f64(
            p, mesh_dst_id, verts_dst, tris_dst, origin_dst, dst_lo, dst_hi, pad_d
        ) != wp.int32(0):
            wp.atomic_max(out_max_pen, out_slot, d_exact)

    @wp.kernel
    def _strict_interior_crossing_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        delta_a: wp.vec3d,
        mesh_b_id: wp.uint64,
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        plane_tol: wp.float64,
        max_dist_f32: wp.float32,
        sign_a: wp.float64,
        sign_b: wp.float64,
        dst_wt: wp.int32,
        out_has_cross: wp.array(dtype=wp.int32),
        out_slot: wp.int32,
    ) -> None:
        """Detect strict transverse edge-triangle piercing or congruent same-side coplanar overlap."""
        if out_has_cross[out_slot] != wp.int32(0):
            return
        tid = wp.tid()
        ta = tris_a[tid]
        a0 = verts_a[ta[0]] + delta_a
        a1 = verts_a[ta[1]] + delta_a
        a2 = verts_a[ta[2]] + delta_a
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, b_lo, b_hi) > wp.float64(1.0e-12):
            return

        na_raw = _cross3d(a1 - a0, a2 - a0)
        na_len = wp.sqrt(_dot3d(na_raw, na_raw))
        na = (na_raw / na_len) * sign_a if na_len > wp.float64(1.0e-15) else wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3

        pad = safe_eps_b + wp.float64(1.0e-4)
        q_lo_d = lo_a - origin_b - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - origin_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        ambig_sq = wp.max(wp.float64(1.0e-8), wp.float64(16.0) * safe_eps_b * safe_eps_b)
        n_def = wp.int32(0)
        def0 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        def1 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        tol_box = wp.max(plane_tol, wp.float64(1.0e-4)) + wp.float64(1.0e-6)
        while wp.mesh_query_aabb_next(q, tb_idx):
            if out_has_cross[out_slot] != wp.int32(0):
                return
            tb = tris_b[tb_idx]
            b0 = verts_b[tb[0]]
            b1 = verts_b[tb[1]]
            b2 = verts_b[tb[2]]
            if (
                hi_a[0] < wp.min(b0[0], wp.min(b1[0], b2[0])) - tol_box
                or wp.max(b0[0], wp.max(b1[0], b2[0])) < lo_a[0] - tol_box
                or hi_a[1] < wp.min(b0[1], wp.min(b1[1], b2[1])) - tol_box
                or wp.max(b0[1], wp.max(b1[1], b2[1])) < lo_a[1] - tol_box
                or hi_a[2] < wp.min(b0[2], wp.min(b1[2], b2[2])) - tol_box
                or wp.max(b0[2], wp.max(b1[2], b2[2])) < lo_a[2] - tol_box
            ):
                continue
            c0 = _seg_strictly_pierces_tri_f64(a0, a1, b0, b1, b2, plane_tol)
            c1 = _seg_strictly_pierces_tri_f64(a1, a2, b0, b1, b2, plane_tol)
            c2 = _seg_strictly_pierces_tri_f64(a2, a0, b0, b1, b2, plane_tol)
            c3 = _seg_strictly_pierces_tri_f64(b0, b1, a0, a1, a2, plane_tol)
            c4 = _seg_strictly_pierces_tri_f64(b1, b2, a0, a1, a2, plane_tol)
            c5 = _seg_strictly_pierces_tri_f64(b2, b0, a0, a1, a2, plane_tol)
            if (
                c0 == wp.int32(2)
                or c1 == wp.int32(2)
                or c2 == wp.int32(2)
                or c3 == wp.int32(2)
                or c4 == wp.int32(2)
                or c5 == wp.int32(2)
                or _tri_tri_strict_cross_f64(a0, a1, a2, b0, b1, b2, plane_tol) != wp.int32(0)
            ):
                wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                return
            if dst_wt == wp.int32(0):
                if (c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1)) and na_len > wp.float64(1.0e-15):
                    na_geom = na_raw / na_len
                    hit_s = _seg_plane_hit_f64(a0, a1, b0, b1, b2)
                    if c1 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a1, a2, b0, b1, b2)
                    elif c2 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a2, a0, b0, b1, b2)
                    if _open_seam_straddle_f64(hit_s, na_geom, mesh_b_id, verts_b, tris_b, origin_b, plane_tol) != wp.int32(0):
                        wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                        return
                continue
            # Boundary-edge crossing (e.g. crossed bars vs flush L-bracket corner):
            # confirm witness point strictly enters interior of solid B (strictly off ∂B)!
            if c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1):
                q_w = _seg_pierce_hit_probe_f64(a0, a1, b0, b1, b2, na, ca, sign_b)
                if c1 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a1, a2, b0, b1, b2, na, ca, sign_b)
                elif c2 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a2, a0, b0, b1, b2, na, ca, sign_b)
                rel_w = q_w - origin_b
                pf_w = wp.vec3f(wp.float32(rel_w[0]), wp.float32(rel_w[1]), wp.float32(rel_w[2]))
                r_sw = wp.min(max_dist_f32, wp.float32(0.05))
                pq_w = wp.mesh_query_point_sign_parity(
                    mesh_b_id, pf_w, r_sw, wp.int32(3), wp.float32(1.0e-3)
                )
                if not pq_w.result and r_sw < max_dist_f32:
                    pq_w = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_w, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                    )
                w_tol_sq = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                if pq_w.result:
                    tf_w = tris_b[pq_w.face]
                    dw2 = _point_tri_dist_sq_f64(
                        q_w, verts_b[tf_w[0]], verts_b[tf_w[1]], verts_b[tf_w[2]]
                    )
                    if dw2 > w_tol_sq:
                        if pq_w.sign < wp.float32(0.0):
                            wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                            return
                        if dw2 < ambig_sq:
                            if n_def == wp.int32(0):
                                def0 = q_w
                                n_def = wp.int32(1)
                            elif n_def == wp.int32(1):
                                def1 = q_w
                                n_def = wp.int32(2)
            # Same-side coplanar overlap (e.g. congruent boxes A == B, NOT opposite-normal flush touches!)
            nb_raw = _cross3d(b1 - b0, b2 - b0)
            nb_len = wp.sqrt(_dot3d(nb_raw, nb_raw))
            if na_len > wp.float64(1.0e-15) and nb_len > wp.float64(1.0e-15):
                nb = (nb_raw / nb_len) * sign_b
                if _dot3d(na, nb) > wp.float64(0.999) and wp.abs(_dot3d(ca - b0, nb)) < wp.float64(1.0e-4):
                    p_in = ca - na * wp.float64(1.0e-3)
                    rel_in = p_in - origin_b
                    pf_in = wp.vec3f(wp.float32(rel_in[0]), wp.float32(rel_in[1]), wp.float32(rel_in[2]))
                    r_co = wp.min(max_dist_f32, wp.float32(0.5))
                    pq_in = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_in, r_co, wp.int32(3), wp.float32(1.0e-3)
                    )
                    if not pq_in.result and r_co < max_dist_f32:
                        pq_in = wp.mesh_query_point_sign_parity(
                            mesh_b_id, pf_in, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                        )
                    w_tol_sq2 = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                    if pq_in.result:
                        tf_in = tris_b[pq_in.face]
                        din2 = _point_tri_dist_sq_f64(
                            p_in, verts_b[tf_in[0]], verts_b[tf_in[1]], verts_b[tf_in[2]]
                        )
                        if din2 > w_tol_sq2:
                            if pq_in.sign < wp.float32(0.0):
                                wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                                return
                            if din2 < ambig_sq:
                                if n_def == wp.int32(0):
                                    def0 = p_in
                                    n_def = wp.int32(1)
                                elif n_def == wp.int32(1):
                                    def1 = p_in
                                    n_def = wp.int32(2)
        # Run deferred FP64 parity probes strictly AFTER outer mesh_query_aabb completes (Warp shared BVH stack!)
        if n_def >= wp.int32(1) and out_has_cross[out_slot] == wp.int32(0):
            if _point_inside_mesh_parity_f64(def0, mesh_b_id, verts_b, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                return
            if n_def >= wp.int32(2) and out_has_cross[out_slot] == wp.int32(0):
                if _point_inside_mesh_parity_f64(def1, mesh_b_id, verts_b, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                    wp.atomic_max(out_has_cross, out_slot, wp.int32(1))
                    return

    @wp.func
    def _tri_tri_aabb_guarded_dist_sq_f64(
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        b0: wp.vec3d,
        b1: wp.vec3d,
        b2: wp.vec3d,
        lo_b: wp.vec3d,
        hi_b: wp.vec3d,
        best_d2: wp.float64,
    ) -> wp.float64:
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) >= best_d2:
            return best_d2
        tol_ov = wp.float64(1.0e-12)
        ov = wp.int32(1)
        if (
            hi_a[0] < lo_b[0] - tol_ov
            or hi_b[0] < lo_a[0] - tol_ov
            or hi_a[1] < lo_b[1] - tol_ov
            or hi_b[1] < lo_a[1] - tol_ov
            or hi_a[2] < lo_b[2] - tol_ov
            or hi_b[2] < lo_a[2] - tol_ov
        ):
            ov = wp.int32(0)
        d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
        return wp.min(best_d2, d2)

    @wp.func
    def _point_in_swept_tri_prism_f64(
        p: wp.vec3d,
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        u_dir: wp.vec3d,
        t_lo: wp.float64,
        t_hi: wp.float64,
    ) -> wp.int32:
        """Exact FP64 test: does `p` lie in `Prism((a0,a1,a2), [t_lo, t_hi]*u_dir)`?"""
        d = -u_dir
        e1 = a1 - a0
        e2 = a2 - a0
        h = _cross3d(d, e2)
        det = _dot3d(e1, h)
        if wp.abs(det) <= wp.float64(1.0e-24):
            return wp.int32(0)
        inv_det = wp.float64(1.0) / det
        s = p - a0
        tol = wp.float64(1.0e-12)
        u = inv_det * _dot3d(s, h)
        if u < -tol or u > wp.float64(1.0) + tol:
            return wp.int32(0)
        q = _cross3d(s, e1)
        v = inv_det * _dot3d(d, q)
        if v < -tol or (u + v) > wp.float64(1.0) + tol:
            return wp.int32(0)
        t = inv_det * _dot3d(e2, q)
        if t >= t_lo - tol and t <= t_hi + tol:
            return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _tri_tri_aabb_guarded_dist_sq_f32(
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        lo_b: wp.vec3f,
        hi_b: wp.vec3f,
        thresh_sq: wp.float32,
    ) -> wp.float32:
        lo_a = wp.vec3f(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3f(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f32(lo_a, hi_a, lo_b, hi_b) > thresh_sq:
            return thresh_sq + wp.float32(1.0)
        tol_ov = wp.float32(1.0e-3)
        ov = wp.int32(1)
        if (
            hi_a[0] < lo_b[0] - tol_ov
            or hi_b[0] < lo_a[0] - tol_ov
            or hi_a[1] < lo_b[1] - tol_ov
            or hi_b[1] < lo_a[1] - tol_ov
            or hi_a[2] < lo_b[2] - tol_ov
            or hi_b[2] < lo_a[2] - tol_ov
        ):
            ov = wp.int32(0)
        return _tri_tri_dist_sq_f32(a0, a1, a2, b0, b1, b2, ov)

    @wp.func
    def _point_in_swept_tri_prism_f32_conservative(
        p: wp.vec3f,
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        u_dir: wp.vec3f,
        t_lo: wp.float32,
        t_hi: wp.float32,
    ) -> wp.int32:
        """Conservative FP32 point-in-swept-prism test (escalates to exact FP64 on hit)."""
        d = -u_dir
        e1 = a1 - a0
        e2 = a2 - a0
        h = wp.cross(d, e2)
        det = wp.dot(e1, h)
        if wp.abs(det) <= wp.float32(1.0e-10):
            return wp.int32(0)
        inv_det = wp.float32(1.0) / det
        s = p - a0
        tol = wp.float32(1.0e-3)
        u = inv_det * wp.dot(s, h)
        if u < -tol or u > wp.float32(1.0) + tol:
            return wp.int32(0)
        q = wp.cross(s, e1)
        v = inv_det * wp.dot(d, q)
        if v < -tol or (u + v) > wp.float32(1.0) + tol:
            return wp.int32(0)
        t = inv_det * wp.dot(e2, q)
        if t >= t_lo - tol and t <= t_hi + tol:
            return wp.int32(1)
        return wp.int32(0)

    @wp.kernel
    def _swept_prism_f32_screen_kernel(
        points_a_f32: wp.array(dtype=wp.vec3f),
        tris_a: wp.array(dtype=wp.vec3i),
        n_tris_a: wp.int32,
        n_chunks: wp.int32,
        shift_a_in_b: wp.vec3f,
        u_dir: wp.vec3f,
        e1_dir: wp.vec3f,
        e2_dir: wp.vec3f,
        t_base: wp.float32,
        t_step: wp.float32,
        t_end_max: wp.float32,
        mesh_b_id: wp.uint64,
        points_b_f32: wp.array(dtype=wp.vec3f),
        tris_b: wp.array(dtype=wp.vec3i),
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        f32_margin: wp.float32,
        out_tri_lb_f32: wp.array(dtype=wp.float32),
        out_ub_f32: wp.array(dtype=wp.float32),
    ) -> None:
        """Pure-FP32 high-occupancy swept-prism broad-screen (zero FP64 ops -> full sm_120 speed!)."""
        gid = wp.tid()
        chunk = gid // n_tris_a
        tid = gid - chunk * n_tris_a

        cur_ub = out_ub_f32[0]
        t_lo = t_base + wp.float32(chunk) * t_step
        t_hi = t_end_max if (chunk + wp.int32(1) >= n_chunks) else (t_lo + t_step)

        ta = tris_a[tid]
        a0f = points_a_f32[ta[0]] + shift_a_in_b
        a1f = points_a_f32[ta[1]] + shift_a_in_b
        a2f = points_a_f32[ta[2]] + shift_a_in_b

        da_lo = u_dir * t_lo
        da_hi = u_dir * t_hi
        p0f = a0f + da_lo
        p1f = a1f + da_lo
        p2f = a2f + da_lo
        q0f = a0f + da_hi
        q1f = a1f + da_hi
        q2f = a2f + da_hi

        sw_lof = wp.vec3f(
            wp.min(wp.min(p0f[0], wp.min(p1f[0], p2f[0])), wp.min(q0f[0], wp.min(q1f[0], q2f[0]))),
            wp.min(wp.min(p0f[1], wp.min(p1f[1], p2f[1])), wp.min(q0f[1], wp.min(q1f[1], q2f[1]))),
            wp.min(wp.min(p0f[2], wp.min(p1f[2], p2f[2])), wp.min(q0f[2], wp.min(q1f[2], q2f[2]))),
        )
        sw_hif = wp.vec3f(
            wp.max(wp.max(p0f[0], wp.max(p1f[0], p2f[0])), wp.max(q0f[0], wp.max(q1f[0], q2f[0]))),
            wp.max(wp.max(p0f[1], wp.max(p1f[1], p2f[1])), wp.max(q0f[1], wp.max(q1f[1], q2f[1]))),
            wp.max(wp.max(p0f[2], wp.max(p1f[2], p2f[2])), wp.max(q0f[2], wp.max(q1f[2], q2f[2]))),
        )
        thresh_f = cur_ub + f32_margin
        thresh_sq = thresh_f * thresh_f
        if _aabb_gap_sq_f32(sw_lof, sw_hif, b_lof, b_hif) > thresh_sq:
            out_tri_lb_f32[gid] = cur_ub + wp.float32(1.0)
            return

        a1_lo_f = wp.min(wp.dot(p0f, e1_dir), wp.min(wp.dot(p1f, e1_dir), wp.dot(p2f, e1_dir)))
        a1_hi_f = wp.max(wp.dot(p0f, e1_dir), wp.max(wp.dot(p1f, e1_dir), wp.dot(p2f, e1_dir)))
        a2_lo_f = wp.min(wp.dot(p0f, e2_dir), wp.min(wp.dot(p1f, e2_dir), wp.dot(p2f, e2_dir)))
        a2_hi_f = wp.max(wp.dot(p0f, e2_dir), wp.max(wp.dot(p1f, e2_dir), wp.dot(p2f, e2_dir)))
        au_lo_f = wp.min(wp.dot(p0f, u_dir), wp.min(wp.dot(p1f, u_dir), wp.dot(p2f, u_dir)))
        au_hi_f = wp.max(wp.dot(q0f, u_dir), wp.max(wp.dot(q1f, u_dir), wp.dot(q2f, u_dir)))

        pad = thresh_f + wp.float32(1.0e-3)
        q_lo = sw_lof - wp.vec3f(pad, pad, pad)
        q_hi = sw_hif + wp.vec3f(pad, pad, pad)

        zerof = wp.float32(0.0)
        best_sq = thresh_sq
        cur_ub_local = cur_ub
        found_closer = wp.int32(0)
        hit_cons = wp.int32(0)
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            g_ub_val = out_ub_f32[0]
            g_ub = g_ub_val + f32_margin
            g_ub_sq = g_ub * g_ub
            if g_ub_sq < best_sq:
                best_sq = g_ub_sq
                cur_ub_local = g_ub_val
                found_closer = wp.int32(0)

            tb = tris_b[tb_idx]
            b0f = points_b_f32[tb[0]]
            b1f = points_b_f32[tb[1]]
            b2f = points_b_f32[tb[2]]
            lo_bf = wp.vec3f(
                wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
                wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
                wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
                wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
                wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
            )
            if _aabb_gap_sq_f32(sw_lof, sw_hif, lo_bf, hi_bf) > best_sq:
                continue

            b0_1f = wp.dot(b0f, e1_dir)
            b1_1f = wp.dot(b1f, e1_dir)
            b2_1f = wp.dot(b2f, e1_dir)
            g1f = wp.max(zerof, wp.max(a1_lo_f - wp.max(b0_1f, wp.max(b1_1f, b2_1f)), wp.min(b0_1f, wp.min(b1_1f, b2_1f)) - a1_hi_f))
            if g1f * g1f > best_sq:
                continue

            b0_2f = wp.dot(b0f, e2_dir)
            b1_2f = wp.dot(b1f, e2_dir)
            b2_2f = wp.dot(b2f, e2_dir)
            g2f = wp.max(zerof, wp.max(a2_lo_f - wp.max(b0_2f, wp.max(b1_2f, b2_2f)), wp.min(b0_2f, wp.min(b1_2f, b2_2f)) - a2_hi_f))
            if g1f * g1f + g2f * g2f > best_sq:
                continue

            b0_uf = wp.dot(b0f, u_dir)
            b1_uf = wp.dot(b1f, u_dir)
            b2_uf = wp.dot(b2f, u_dir)
            guf = wp.max(zerof, wp.max(au_lo_f - wp.max(b0_uf, wp.max(b1_uf, b2_uf)), wp.min(b0_uf, wp.min(b1_uf, b2_uf)) - au_hi_f))
            if g1f * g1f + g2f * g2f + guf * guf > best_sq:
                continue

            if (
                b0_1f >= a1_lo_f - f32_margin
                and b0_1f <= a1_hi_f + f32_margin
                and b0_2f >= a2_lo_f - f32_margin
                and b0_2f <= a2_hi_f + f32_margin
                and b0_uf >= au_lo_f - f32_margin
                and b0_uf <= au_hi_f + f32_margin
            ):
                if _point_in_swept_tri_prism_f32_conservative(b0f, a0f, a1f, a2f, u_dir, t_lo, t_hi) != wp.int32(0):
                    hit_cons = wp.int32(1)
                    break

            for f in range(8):
                faf = p0f
                fbf = p1f
                fcf = p2f
                if f == 1:
                    faf = q0f
                    fbf = q1f
                    fcf = q2f
                elif f == 2:
                    faf = p0f
                    fbf = p1f
                    fcf = q1f
                elif f == 3:
                    faf = p0f
                    fbf = q1f
                    fcf = q0f
                elif f == 4:
                    faf = p1f
                    fbf = p2f
                    fcf = q2f
                elif f == 5:
                    faf = p1f
                    fbf = q2f
                    fcf = q1f
                elif f == 6:
                    faf = p2f
                    fbf = p0f
                    fcf = q0f
                elif f == 7:
                    faf = p2f
                    fbf = q0f
                    fcf = q2f
                d2_f = _tri_tri_aabb_guarded_dist_sq_f32(
                    faf, fbf, fcf, b0f, b1f, b2f, lo_bf, hi_bf, best_sq
                )
                if d2_f < zerof:
                    hit_cons = wp.int32(1)
                    d_pt_sq = wp.min(
                        _point_tri_dist_sq_f32(faf, b0f, b1f, b2f),
                        _point_tri_dist_sq_f32(b0f, faf, fbf, fcf),
                    )
                    if d_pt_sq < best_sq:
                        best_sq = d_pt_sq
                    break
                if d2_f < best_sq:
                    best_sq = d2_f
                    found_closer = wp.int32(1)
            if hit_cons != wp.int32(0):
                break

        if hit_cons != wp.int32(0):
            out_tri_lb_f32[gid] = zerof
            wp.atomic_min(out_ub_f32, 1, zerof)
            if best_sq < thresh_sq:
                wp.atomic_min(out_ub_f32, 0, wp.sqrt(wp.max(zerof, best_sq)) + f32_margin)
            return
        if found_closer == wp.int32(0):
            # Exact FP64 distance is provably >= cur_ub_local >= final out_ub_f32[0]; skip Pass 2!
            out_tri_lb_f32[gid] = cur_ub_local + wp.float32(1.0)
            wp.atomic_min(out_ub_f32, 1, cur_ub_local)
            return
        d_f = wp.sqrt(wp.max(zerof, best_sq))
        lb_f = wp.max(zerof, d_f - f32_margin)
        out_tri_lb_f32[gid] = lb_f
        wp.atomic_min(out_ub_f32, 1, lb_f)
        if best_sq < thresh_sq:
            wp.atomic_min(out_ub_f32, 0, d_f + f32_margin)

    @wp.kernel
    def _swept_prism_f64_refine_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        n_tris_a: wp.int32,
        n_chunks: wp.int32,
        u_dir: wp.vec3d,
        e1_dir: wp.vec3d,
        e2_dir: wp.vec3d,
        t_base: wp.float64,
        t_step: wp.float64,
        t_end_max: wp.float64,
        mesh_b_id: wp.uint64,
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        early_stop_d: wp.float64,
        tri_lb_f32: wp.array(dtype=wp.float32),
        ub_f32: wp.array(dtype=wp.float32),
        out_min_d: wp.array(dtype=wp.float64),
    ) -> None:
        """Pure-FP64 exact refinement running ONLY on the ~1% of threads surviving the FP32 screen."""
        gid = wp.tid()
        if out_min_d[0] <= early_stop_d:
            return
        ub_cand = wp.min(out_min_d[0], wp.float64(ub_f32[0]))
        if wp.float64(tri_lb_f32[gid]) > ub_cand + wp.float64(1.0e-5):
            return

        chunk = gid // n_tris_a
        tid = gid - chunk * n_tris_a
        t_lo = t_base + wp.float64(chunk) * t_step
        t_hi = t_end_max if (chunk + wp.int32(1) >= n_chunks) else (t_lo + t_step)

        ta = tris_a[tid]
        a0 = verts_a[ta[0]]
        a1 = verts_a[ta[1]]
        a2 = verts_a[ta[2]]

        da_lo = u_dir * t_lo
        da_hi = u_dir * t_hi
        p0 = a0 + da_lo
        p1 = a1 + da_lo
        p2 = a2 + da_lo
        q0 = a0 + da_hi
        q1 = a1 + da_hi
        q2 = a2 + da_hi

        sw_lo = wp.vec3d(
            wp.min(wp.min(p0[0], wp.min(p1[0], p2[0])), wp.min(q0[0], wp.min(q1[0], q2[0]))),
            wp.min(wp.min(p0[1], wp.min(p1[1], p2[1])), wp.min(q0[1], wp.min(q1[1], q2[1]))),
            wp.min(wp.min(p0[2], wp.min(p1[2], p2[2])), wp.min(q0[2], wp.min(q1[2], q2[2]))),
        )
        sw_hi = wp.vec3d(
            wp.max(wp.max(p0[0], wp.max(p1[0], p2[0])), wp.max(q0[0], wp.max(q1[0], q2[0]))),
            wp.max(wp.max(p0[1], wp.max(p1[1], p2[1])), wp.max(q0[1], wp.max(q1[1], q2[1]))),
            wp.max(wp.max(p0[2], wp.max(p1[2], p2[2])), wp.max(q0[2], wp.max(q1[2], q2[2]))),
        )
        best_d2 = ub_cand * ub_cand
        if _aabb_gap_sq_f64(sw_lo, sw_hi, b_lo, b_hi) >= best_d2:
            return

        a0_1 = _dot3d(a0, e1_dir)
        a1_1 = _dot3d(a1, e1_dir)
        a2_1 = _dot3d(a2, e1_dir)
        a1_lo = wp.min(a0_1, wp.min(a1_1, a2_1))
        a1_hi = wp.max(a0_1, wp.max(a1_1, a2_1))

        a0_2 = _dot3d(a0, e2_dir)
        a1_2 = _dot3d(a1, e2_dir)
        a2_2 = _dot3d(a2, e2_dir)
        a2_lo = wp.min(a0_2, wp.min(a1_2, a2_2))
        a2_hi = wp.max(a0_2, wp.max(a1_2, a2_2))

        a0_u = _dot3d(a0, u_dir)
        a1_u = _dot3d(a1, u_dir)
        a2_u = _dot3d(a2, u_dir)
        au_lo = wp.min(a0_u, wp.min(a1_u, a2_u)) + t_lo
        au_hi = wp.max(a0_u, wp.max(a1_u, a2_u)) + t_hi

        pad = ub_cand + safe_eps_b + wp.float64(1.0e-3)
        q_lo_d = sw_lo - origin_b - wp.vec3d(pad, pad, pad)
        q_hi_d = sw_hi - origin_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))

        early_stop_d2 = early_stop_d * early_stop_d
        zero = wp.float64(0.0)
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            g_best = out_min_d[0]
            if g_best <= early_stop_d:
                return
            if g_best * g_best < best_d2:
                best_d2 = g_best * g_best

            tb = tris_b[tb_idx]
            b0 = verts_b[tb[0]]
            b1 = verts_b[tb[1]]
            b2 = verts_b[tb[2]]
            lo_b = wp.vec3d(
                wp.min(b0[0], wp.min(b1[0], b2[0])),
                wp.min(b0[1], wp.min(b1[1], b2[1])),
                wp.min(b0[2], wp.min(b1[2], b2[2])),
            )
            hi_b = wp.vec3d(
                wp.max(b0[0], wp.max(b1[0], b2[0])),
                wp.max(b0[1], wp.max(b1[1], b2[1])),
                wp.max(b0[2], wp.max(b1[2], b2[2])),
            )
            if _aabb_gap_sq_f64(sw_lo, sw_hi, lo_b, hi_b) >= best_d2:
                continue

            b0_1 = _dot3d(b0, e1_dir)
            b1_1 = _dot3d(b1, e1_dir)
            b2_1 = _dot3d(b2, e1_dir)
            g1 = wp.max(zero, wp.max(a1_lo - wp.max(b0_1, wp.max(b1_1, b2_1)), wp.min(b0_1, wp.min(b1_1, b2_1)) - a1_hi))
            if g1 * g1 >= best_d2:
                continue

            b0_2 = _dot3d(b0, e2_dir)
            b1_2 = _dot3d(b1, e2_dir)
            b2_2 = _dot3d(b2, e2_dir)
            g2 = wp.max(zero, wp.max(a2_lo - wp.max(b0_2, wp.max(b1_2, b2_2)), wp.min(b0_2, wp.min(b1_2, b2_2)) - a2_hi))
            if g1 * g1 + g2 * g2 >= best_d2:
                continue

            b0_u = _dot3d(b0, u_dir)
            b1_u = _dot3d(b1, u_dir)
            b2_u = _dot3d(b2, u_dir)
            gu = wp.max(zero, wp.max(au_lo - wp.max(b0_u, wp.max(b1_u, b2_u)), wp.min(b0_u, wp.min(b1_u, b2_u)) - au_hi))
            if g1 * g1 + g2 * g2 + gu * gu >= best_d2:
                continue

            if (
                b0_1 >= a1_lo - wp.float64(1.0e-12)
                and b0_1 <= a1_hi + wp.float64(1.0e-12)
                and b0_2 >= a2_lo - wp.float64(1.0e-12)
                and b0_2 <= a2_hi + wp.float64(1.0e-12)
                and b0_u >= au_lo - wp.float64(1.0e-12)
                and b0_u <= au_hi + wp.float64(1.0e-12)
            ):
                if _point_in_swept_tri_prism_f64(b0, a0, a1, a2, u_dir, t_lo, t_hi) != wp.int32(0):
                    wp.atomic_min(out_min_d, 0, zero)
                    return

            for f in range(8):
                fa = p0
                fb = p1
                fc = p2
                if f == 1:
                    fa = q0
                    fb = q1
                    fc = q2
                elif f == 2:
                    fa = p0
                    fb = p1
                    fc = q1
                elif f == 3:
                    fa = p0
                    fb = q1
                    fc = q0
                elif f == 4:
                    fa = p1
                    fb = p2
                    fc = q2
                elif f == 5:
                    fa = p1
                    fb = q2
                    fc = q1
                elif f == 6:
                    fa = p2
                    fb = p0
                    fc = q0
                elif f == 7:
                    fa = p2
                    fb = q0
                    fc = q2
                best_d2 = _tri_tri_aabb_guarded_dist_sq_f64(
                    fa, fb, fc, b0, b1, b2, lo_b, hi_b, best_d2
                )
                if best_d2 <= early_stop_d2:
                    wp.atomic_min(out_min_d, 0, wp.sqrt(wp.max(zero, best_d2)))
                    return

        if best_d2 < ub_cand * ub_cand:
            wp.atomic_min(out_min_d, 0, wp.sqrt(wp.max(zero, best_d2)))

    @wp.kernel(enable_backward=False)
    def _batched_sliding_pen_pts_kernel(
        pts_src: wp.array(dtype=wp.vec3d),
        n_pts_src: wp.int32,
        outward: wp.vec3d,
        offsets_t: wp.array(dtype=wp.float64),
        sign_dir: wp.float64,
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        safe_eps_dst: wp.float64,
        max_dist_f32: wp.float32,
        dst_pen_mode: wp.int32,
        wn_grid: wp.array(dtype=wp.float32),
        wn_res: wp.int32,
        wn_inv_dx: wp.vec3f,
        wn_pad_s: wp.float32,
        out_max_pen: wp.array(dtype=wp.float64),  # [K]
    ) -> None:
        """Screen K sliding positions over deduplicated BVH vertices + centroids for penetration depth."""
        gid = wp.tid()
        k = gid // n_pts_src
        pid = gid - k * n_pts_src
        delta = outward * (sign_dir * offsets_t[k])
        p = pts_src[pid] + delta

        box_eps = wp.float64(1.0e-7)
        if (
            p[0] <= dst_lo[0] + box_eps
            or p[0] >= dst_hi[0] - box_eps
            or p[1] <= dst_lo[1] + box_eps
            or p[1] >= dst_hi[1] - box_eps
            or p[2] <= dst_lo[2] + box_eps
            or p[2] >= dst_hi[2] - box_eps
        ):
            return

        surf_tol = wp.max(wp.float64(2.0) * safe_eps_dst, wp.float64(1.0e-5))
        rel = p - origin_dst
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        if dst_pen_mode == wp.int32(3):
            # F2: 1-load conservative Biot-Savart 48^3 harmonic winding-number voxel oracle
            if (
                wn_res > wp.int32(0)
                and wn_pad_s > wp.float32(0.0)
                and pf[0] >= dst_lof[0]
                and pf[0] <= dst_hif[0]
                and pf[1] >= dst_lof[1]
                and pf[1] <= dst_hif[1]
                and pf[2] >= dst_lof[2]
                and pf[2] <= dst_hif[2]
            ):
                rm1 = wn_res - wp.int32(1)
                ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lof[0]) * wn_inv_dx[0])), wp.int32(0), rm1)
                iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lof[1]) * wn_inv_dx[1])), wp.int32(0), rm1)
                iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lof[2]) * wn_inv_dx[2])), wp.int32(0), rm1)
                gv = wn_grid[(iz * wn_res + iy) * wn_res + ix]
                if gv > wp.float32(0.0):
                    return
                if gv < wp.float32(0.0):
                    d_ub_v = wp.float64(-gv)
                    if d_ub_v + safe_eps_dst <= surf_tol or d_ub_v + safe_eps_dst <= out_max_pen[k]:
                        return
                    r_v = wp.min(
                        max_dist_f32,
                        wp.float32(d_ub_v) + wp.float32(safe_eps_dst) + wp.float32(1.0e-3),
                    )
                    pq_v = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, r_v)
                    if pq_v.result:
                        tb_v = tris_dst[pq_v.face]
                        d2_v = _point_tri_dist_sq_f64(
                            p, verts_dst[tb_v[0]], verts_dst[tb_v[1]], verts_dst[tb_v[2]]
                        )
                        d_v = wp.sqrt(wp.max(wp.float64(0.0), d2_v))
                        if d_v > surf_tol and d_v > out_max_pen[k]:
                            wp.atomic_max(out_max_pen, k, d_v)
                    return

            # F4: Distance-first closest-point query without sign; skip winding unless d > max(surf_tol, out_max_pen[k])
            pq = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, max_dist_f32)
            if not pq.result:
                return
            tb = tris_dst[pq.face]
            d2 = _point_tri_dist_sq_f64(
                p, verts_dst[tb[0]], verts_dst[tb[1]], verts_dst[tb[2]]
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d <= surf_tol or d <= out_max_pen[k]:
                return
            r_tight = wp.min(
                max_dist_f32,
                wp.float32(d) * wp.float32(1.05) + wp.float32(safe_eps_dst) + wp.float32(1.0e-3),
            )
            wq = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(0.5)
            )
            is_in = wp.int32(1) if (wq.result and wq.sign < wp.float32(0.0)) else wp.int32(0)
            if is_in == wp.int32(0):
                wq_neg = wp.mesh_query_point_sign_winding_number(
                    mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(-0.5001)
                )
                if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                    is_in = wp.int32(1)
            if is_in != wp.int32(0):
                wp.atomic_max(out_max_pen, k, d)
            return

        # Watertight modes (1 = outward solid, 2 = inverted solid):
        # Distance-first closest-point check avoids 3 raycasts for flush/shallow points.
        pq0 = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, max_dist_f32)
        if not pq0.result:
            return
        tb = tris_dst[pq0.face]
        d2 = _point_tri_dist_sq_f64(
            p, verts_dst[tb[0]], verts_dst[tb[1]], verts_dst[tb[2]]
        )
        d = wp.sqrt(wp.max(wp.float64(0.0), d2))
        if d <= surf_tol or d <= out_max_pen[k]:
            return
        r_tight = wp.min(
            max_dist_f32,
            wp.float32(d) * wp.float32(1.05) + wp.float32(safe_eps_dst) + wp.float32(1.0e-3),
        )
        pq = wp.mesh_query_point_sign_parity(
            mesh_dst_cubql_id, pf, r_tight, wp.int32(3), wp.float32(1.0e-3)
        )
        if pq.result and pq.sign < wp.float32(0.0):
            if dst_pen_mode == wp.int32(2):
                wp.atomic_max(out_max_pen, k, d)
            elif d > out_max_pen[k]:
                wq = wp.mesh_query_point_sign_winding_number(
                    mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(0.5)
                )
                if wq.result and wq.sign < wp.float32(0.0):
                    wp.atomic_max(out_max_pen, k, d)

    @wp.kernel(enable_backward=False)
    def _batched_sliding_cross_tris_kernel(
        verts_src: wp.array(dtype=wp.vec3d),
        tris_src: wp.array(dtype=wp.vec3i),
        n_tris_src: wp.int32,
        outward: wp.vec3d,
        offsets_t: wp.array(dtype=wp.float64),
        sign_dir: wp.float64,
        mesh_dst_cubql_id: wp.uint64,
        verts_dst: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst: wp.vec3d,
        dst_lo: wp.vec3d,
        dst_hi: wp.vec3d,
        safe_eps_dst: wp.float64,
        out_has_cross: wp.array(dtype=wp.int32),  # [K]
    ) -> None:
        """Screen K sliding positions in ONE launch for strict triangle-triangle crossings."""
        gid = wp.tid()
        k = gid // n_tris_src
        if out_has_cross[k] != wp.int32(0):
            return
        tid = gid - k * n_tris_src
        delta = outward * (sign_dir * offsets_t[k])

        ta = tris_src[tid]
        a0 = verts_src[ta[0]] + delta
        a1 = verts_src[ta[1]] + delta
        a2 = verts_src[ta[2]] + delta
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, dst_lo, dst_hi) > wp.float64(1.0e-12):
            return

        plane_tol = wp.float64(1.0e-5)
        pad = safe_eps_dst + wp.float64(1.0e-4)
        q_lo_d = lo_a - origin_dst - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - origin_dst + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))
        q = wp.mesh_query_aabb(mesh_dst_cubql_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            tb = tris_dst[tb_idx]
            b0 = verts_dst[tb[0]]
            b1 = verts_dst[tb[1]]
            b2 = verts_dst[tb[2]]
            if (
                _seg_strictly_pierces_tri_f64(a0, a1, b0, b1, b2, plane_tol) == wp.int32(2)
                or _seg_strictly_pierces_tri_f64(a1, a2, b0, b1, b2, plane_tol) == wp.int32(2)
                or _seg_strictly_pierces_tri_f64(a2, a0, b0, b1, b2, plane_tol) == wp.int32(2)
                or _seg_strictly_pierces_tri_f64(b0, b1, a0, a1, a2, plane_tol) == wp.int32(2)
                or _seg_strictly_pierces_tri_f64(b1, b2, a0, a1, a2, plane_tol) == wp.int32(2)
                or _seg_strictly_pierces_tri_f64(b2, b0, a0, a1, a2, plane_tol) == wp.int32(2)
                or _tri_tri_strict_cross_f64(a0, a1, a2, b0, b1, b2, plane_tol) != wp.int32(0)
            ):
                wp.atomic_max(out_has_cross, k, wp.int32(1))
                break

    @wp.kernel
    def _wall_thickness_raycast_kernel(
        mesh_id: wp.uint64,
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        tri_normals: wp.array(dtype=wp.vec3d),
        corner_smooth_0: wp.array(dtype=wp.vec3d),
        corner_smooth_1: wp.array(dtype=wp.vec3d),
        corner_smooth_2: wp.array(dtype=wp.vec3d),
        origin_f64: wp.vec3d,
        bvh_eps_f32: wp.float32,
        sample_tri: wp.array(dtype=wp.int32),
        sample_pts: wp.array(dtype=wp.vec3d),
        sample_dirs: wp.array(dtype=wp.vec3d),
        max_t_f64: wp.float64,
        min_t_f64: wp.float64,
        cos_opening: wp.float64,
        out_chord: wp.array(dtype=wp.float64),
        out_exit_face: wp.array(dtype=wp.int32),
        out_exit_pt: wp.array(dtype=wp.vec3d),
        out_exit_n: wp.array(dtype=wp.vec3d),
    ) -> None:
        tid = wp.tid()
        st = sample_tri[tid]
        p_f64 = sample_pts[tid]
        d_f64 = sample_dirs[tid]

        rel = p_f64 - origin_f64
        p_f32 = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        d_f32 = wp.vec3f(wp.float32(d_f64[0]), wp.float32(d_f64[1]), wp.float32(d_f64[2]))
        max_t_f32 = wp.float32(max_t_f64)

        t_cursor = wp.max(wp.float32(2.0) * bvh_eps_f32, wp.float32(1.0e-4))
        found_valid = wp.int32(0)
        best_chord = wp.float64(-1.0)
        best_face = wp.int32(-1)
        best_pt = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        best_en = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))

        for _ in range(8):
            rem_f32 = max_t_f32 - t_cursor
            if rem_f32 <= wp.float32(1.0e-6):
                break
            q_start = p_f32 + d_f32 * t_cursor
            rq = wp.mesh_query_ray(mesh_id, q_start, d_f32, rem_f32)
            if not rq.result:
                break
            hf = rq.face
            # Compute exact FP64 ray-plane intersection against triangle `hf`
            tb = tris[hf]
            v0 = verts_f64[tb[0]]
            v1 = verts_f64[tb[1]]
            v2 = verts_f64[tb[2]]
            e1 = v1 - v0
            e2 = v2 - v0
            h_vec = _cross3d(d_f64, e2)
            det = _dot3d(e1, h_vec)
            t_exact = wp.float64(t_cursor + rq.t)
            bu = wp.float64(rq.u)
            bv = wp.float64(rq.v)
            if wp.abs(det) > wp.float64(1.0e-24):
                inv_det = wp.float64(1.0) / det
                s_vec = p_f64 - v0
                u_ex = inv_det * _dot3d(s_vec, h_vec)
                q_vec = _cross3d(s_vec, e1)
                v_ex = inv_det * _dot3d(d_f64, q_vec)
                t_cand = inv_det * _dot3d(e2, q_vec)
                if t_cand > wp.float64(0.0):
                    t_exact = t_cand
                    # Note Warp mesh_query_ray returns (u, v) for (v0, v1) with w=1-u-v for v2,
                    # whereas Möller-Trumbore returns u_ex for v1, v_ex for v2, (1-u_ex-v_ex) for v0.
                    bu = wp.clamp(wp.float64(1.0) - u_ex - v_ex, wp.float64(0.0), wp.float64(1.0))
                    bv = wp.clamp(u_ex, wp.float64(0.0), wp.float64(1.0))

            if hf == st or t_exact <= min_t_f64:
                step_f32 = wp.max(rq.t, wp.float32(1.0e-4)) + wp.float32(2.0) * bvh_eps_f32
                t_cursor = t_cursor + step_f32
                continue

            # First real boundary hit reached! Stop after evaluating opposing-wall criteria.
            en_flat = tri_normals[hf]
            if _dot3d(d_f64, en_flat) > wp.float64(1.0e-6):
                bw = wp.max(wp.float64(0.0), wp.float64(1.0) - bu - bv)
                en_s = bu * corner_smooth_0[hf] + bv * corner_smooth_1[hf] + bw * corner_smooth_2[hf]
                en_len = wp.sqrt(_dot3d(en_s, en_s))
                if en_len > wp.float64(1.0e-12):
                    en_s = en_s / en_len
                else:
                    en_s = en_flat
                if _dot3d(d_f64, en_s) >= cos_opening:
                    found_valid = wp.int32(1)
                    best_chord = t_exact
                    best_face = hf
                    best_pt = p_f64 + d_f64 * t_exact
                    best_en = en_s
            break

        if found_valid != wp.int32(0):
            out_chord[tid] = best_chord
            out_exit_face[tid] = best_face
            out_exit_pt[tid] = best_pt
            out_exit_n[tid] = best_en
        else:
            out_chord[tid] = wp.float64(-1.0)
            out_exit_face[tid] = wp.int32(-1)

    @wp.kernel
    def _confirm_points_inside_kernel(
        mesh_id: wp.uint64,
        origin_f64: wp.vec3d,
        pts_f64: wp.array(dtype=wp.vec3d),
        max_dist_f32: wp.float32,
        out_inside: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        rel = pts_f64[tid] - origin_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_sign_winding_number(
            mesh_id, pf, max_dist_f32, wp.float32(2.0), wp.float32(0.5)
        )
        out_inside[tid] = wp.int32(1) if (pq.result and pq.sign < wp.float32(0.0)) else wp.int32(0)

    @wp.kernel
    def _rigid_transform_bvh_kernel(
        src_f64: wp.array(dtype=wp.vec3d),
        r0: wp.vec3d,
        r1: wp.vec3d,
        r2: wp.vec3d,
        t_mm: wp.vec3d,
        origin_mm: wp.vec3d,
        dst_f64: wp.array(dtype=wp.vec3d),
        dst_f32_centered: wp.array(dtype=wp.vec3f),
    ) -> None:
        tid = wp.tid()
        p = src_f64[tid]
        q = wp.vec3d(
            wp.dot(r0, p) + t_mm[0],
            wp.dot(r1, p) + t_mm[1],
            wp.dot(r2, p) + t_mm[2],
        )
        dst_f64[tid] = q
        rel = q - origin_mm
        dst_f32_centered[tid] = wp.vec3f(
            wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2])
        )

    @wp.kernel
    def _rigid_transform_vec3d_kernel(
        src_f64: wp.array(dtype=wp.vec3d),
        r0: wp.vec3d,
        r1: wp.vec3d,
        r2: wp.vec3d,
        t_mm: wp.vec3d,
        dst_f64: wp.array(dtype=wp.vec3d),
    ) -> None:
        tid = wp.tid()
        p = src_f64[tid]
        dst_f64[tid] = wp.vec3d(
            wp.dot(r0, p) + t_mm[0],
            wp.dot(r1, p) + t_mm[1],
            wp.dot(r2, p) + t_mm[2],
        )


    @wp.kernel
    def _wall_thickness_fused_kernel(
        mesh_id: wp.uint64,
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
        origin_f64: wp.vec3d,
        bvh_eps_f32: wp.float32,
        max_t_f64: wp.float64,
        min_t_f64: wp.float64,
        cos_opening: wp.float64,
        confirm_mode: wp.int32,
        confirm_thresh_f64: wp.float64,
        write_samples: wp.int32,
        out_chord: wp.array(dtype=wp.float64),
        out_sample_pts: wp.array(dtype=wp.vec3d),
        out_exit_pts: wp.array(dtype=wp.vec3d),
    ) -> None:
        tid = wp.tid()

        # Binary search triangle index in prefix sums tri_offsets[0..n_valid_tris]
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

        # Exact deterministic R2 low-discrepancy barycentric sample (matches CPU reference bit-for-bit)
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

        # Affine contraction away from sharp dihedral creases
        ins = tri_insets[st]
        rem_b = wp.max(wp.float64(0.0), wp.float64(1.0) - ins[0] - ins[1] - ins[2])
        u = ins[0] + rem_b * u
        v = ins[1] + rem_b * v
        w = ins[2] + rem_b * w

        # Exact FP64 surface point and crease-split smooth inward normal
        ts = tris[st]
        p_f64 = u * verts_f64[ts[0]] + v * verts_f64[ts[1]] + w * verts_f64[ts[2]]
        n_out = u * corner_smooth_0[st] + v * corner_smooth_1[st] + w * corner_smooth_2[st]
        n_len = wp.sqrt(_dot3d(n_out, n_out))
        if n_len > wp.float64(1.0e-12):
            n_out = n_out / n_len
        else:
            n_out = tri_normals[st]
        d_f64 = wp.vec3d(-n_out[0], -n_out[1], -n_out[2])

        rel = p_f64 - origin_f64
        p_f32 = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        d_f32 = wp.vec3f(wp.float32(d_f64[0]), wp.float32(d_f64[1]), wp.float32(d_f64[2]))
        max_t_f32 = wp.float32(max_t_f64)

        t_cursor = wp.max(wp.float32(2.0) * bvh_eps_f32, wp.float32(1.0e-4))
        found_valid = wp.int32(0)
        best_chord = wp.float64(-1.0)
        best_pt = p_f64

        for _ in range(8):
            rem_f32 = max_t_f32 - t_cursor
            if rem_f32 <= wp.float32(1.0e-6):
                break
            q_start = p_f32 + d_f32 * t_cursor
            rq = wp.mesh_query_ray(mesh_id, q_start, d_f32, rem_f32)
            if not rq.result:
                break
            hf = rq.face
            tb = tris[hf]
            v0 = verts_f64[tb[0]]
            v1 = verts_f64[tb[1]]
            v2 = verts_f64[tb[2]]
            e1 = v1 - v0
            e2 = v2 - v0
            h_vec = _cross3d(d_f64, e2)
            det = _dot3d(e1, h_vec)
            t_exact = wp.float64(t_cursor + rq.t)
            bu = wp.float64(rq.u)
            bv = wp.float64(rq.v)
            if wp.abs(det) > wp.float64(1.0e-24):
                inv_det = wp.float64(1.0) / det
                s_vec = p_f64 - v0
                u_ex = inv_det * _dot3d(s_vec, h_vec)
                q_vec = _cross3d(s_vec, e1)
                v_ex = inv_det * _dot3d(d_f64, q_vec)
                t_cand = inv_det * _dot3d(e2, q_vec)
                if t_cand > wp.float64(0.0):
                    t_exact = t_cand
                    bu = wp.clamp(wp.float64(1.0) - u_ex - v_ex, wp.float64(0.0), wp.float64(1.0))
                    bv = wp.clamp(u_ex, wp.float64(0.0), wp.float64(1.0))

            if hf == st or t_exact <= min_t_f64:
                step_f32 = wp.max(rq.t, wp.float32(1.0e-4)) + wp.float32(2.0) * bvh_eps_f32
                t_cursor = t_cursor + step_f32
                continue

            en_flat = tri_normals[hf]
            if _dot3d(d_f64, en_flat) > wp.float64(1.0e-6):
                bw = wp.max(wp.float64(0.0), wp.float64(1.0) - bu - bv)
                en_s = bu * corner_smooth_0[hf] + bv * corner_smooth_1[hf] + bw * corner_smooth_2[hf]
                en_len = wp.sqrt(_dot3d(en_s, en_s))
                if en_len > wp.float64(1.0e-12):
                    en_s = en_s / en_len
                else:
                    en_s = en_flat
                if _dot3d(d_f64, en_s) >= cos_opening:
                    found_valid = wp.int32(1)
                    best_chord = t_exact
                    best_pt = p_f64 + d_f64 * t_exact
            break

        # Fused midpoint inside-solid confirmation (eliminates air-gap false thin walls with ZERO 2nd launch!)
        if found_valid != wp.int32(0) and confirm_mode != wp.int32(0):
            mid_rel = wp.float64(0.5) * (p_f64 + best_pt) - origin_f64
            mid_f32 = wp.vec3f(wp.float32(mid_rel[0]), wp.float32(mid_rel[1]), wp.float32(mid_rel[2]))
            if confirm_mode == wp.int32(1):
                # Fast watertight ray-parity inside check (compatible with cubql AND sah!)
                pq = wp.mesh_query_point_sign_parity(mesh_id, mid_f32, max_t_f32)
                if not (pq.result and pq.sign < wp.float32(0.0)):
                    found_valid = wp.int32(0)
            elif confirm_mode == wp.int32(2) and best_chord <= confirm_thresh_f64:
                # Generalized winding number (robust even on non-watertight shells)
                wq = wp.mesh_query_point_sign_winding_number(
                    mesh_id, mid_f32, max_t_f32, wp.float32(2.0), wp.float32(0.5)
                )
                if not (wq.result and wq.sign < wp.float32(0.0)):
                    found_valid = wp.int32(0)
            elif confirm_mode == wp.int32(3):
                # Hybrid: fast parity for all rays + winding-number confirmation on tight rays
                pq = wp.mesh_query_point_sign_parity(mesh_id, mid_f32, max_t_f32)
                if not (pq.result and pq.sign < wp.float32(0.0)):
                    found_valid = wp.int32(0)
                elif best_chord <= confirm_thresh_f64:
                    wq = wp.mesh_query_point_sign_winding_number(
                        mesh_id, mid_f32, max_t_f32, wp.float32(2.0), wp.float32(0.5)
                    )
                    if not (wq.result and wq.sign < wp.float32(0.0)):
                        found_valid = wp.int32(0)

        out_chord[tid] = best_chord if found_valid != wp.int32(0) else wp.float64(-1.0)
        if write_samples != wp.int32(0):
            out_sample_pts[tid] = p_f64
            out_exit_pts[tid] = best_pt

    @wp.kernel
    def _wall_thickness_single_ray_endpoints_kernel(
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
        target_tid: wp.int32,
        chord_f64: wp.float64,
        out_endpoints: wp.array(dtype=wp.vec3d),
    ) -> None:
        lo = wp.int32(0)
        hi = n_valid_tris - wp.int32(1)
        while lo < hi:
            mid = (lo + hi + wp.int32(1)) >> wp.int32(1)
            if tri_offsets[mid] <= target_tid:
                lo = mid
            else:
                hi = mid - wp.int32(1)
        st = valid_tri_ids[lo]
        local_j = target_tid - tri_offsets[lo]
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
        d_f64 = wp.vec3d(-n_out[0], -n_out[1], -n_out[2])
        out_endpoints[0] = p_f64
        out_endpoints[1] = p_f64 + d_f64 * chord_f64

    @wp.func
    def _xform_pt_f64(
        r0: wp.vec3d, r1: wp.vec3d, r2: wp.vec3d, t: wp.vec3d, p: wp.vec3d
    ) -> wp.vec3d:
        return wp.vec3d(
            _dot3d(r0, p) + t[0],
            _dot3d(r1, p) + t[1],
            _dot3d(r2, p) + t[2],
        )

    @wp.func
    def _xform_pt_f32(
        r0: wp.vec3f, r1: wp.vec3f, r2: wp.vec3f, t: wp.vec3f, p: wp.vec3f
    ) -> wp.vec3f:
        return wp.vec3f(
            wp.dot(r0, p) + t[0],
            wp.dot(r1, p) + t[1],
            wp.dot(r2, p) + t[2],
        )

    @wp.func
    def _rot_vec_f32(
        r0: wp.vec3f, r1: wp.vec3f, r2: wp.vec3f, v: wp.vec3f
    ) -> wp.vec3f:
        return wp.vec3f(wp.dot(r0, v), wp.dot(r1, v), wp.dot(r2, v))

    @wp.kernel(enable_backward=False)
    def _center_pts_f64_to_f32_kernel(
        pts_f64: wp.array(dtype=wp.vec3d),
        origin_f64: wp.vec3d,
        out_f32: wp.array(dtype=wp.vec3f),
    ) -> None:
        tid = wp.tid()
        rel = pts_f64[tid] - origin_f64
        out_f32[tid] = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

    @wp.kernel(enable_backward=False)
    def _build_tri_frames_f32_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris: wp.array(dtype=wp.vec3i),
        origin_f64: wp.vec3d,
        out_n_f32: wp.array(dtype=wp.vec3f),
        out_m_f32: wp.array(dtype=wp.vec3f),
        out_plane_f32: wp.array(dtype=wp.vec4f),
    ) -> None:
        """Precompute exact FP64-derived unit face normals, centered plane eqs, & outward edge normals in FP32."""
        tid = wp.tid()
        t = tris[tid]
        v0 = verts_f64[t[0]]
        v1 = verts_f64[t[1]]
        v2 = verts_f64[t[2]]
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        l0 = wp.sqrt(_dot3d(e0, e0))
        l1 = wp.sqrt(_dot3d(e1, e1))
        l2 = wp.sqrt(_dot3d(e2, e2))
        n_raw = _cross3d(e0, v2 - v0)
        n_len = wp.sqrt(_dot3d(n_raw, n_raw))
        z = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        z4 = wp.vec4f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        base_m = tid * wp.int32(3)
        if (
            n_len > wp.float64(1.0e-12)
            and l0 > wp.float64(1.0e-9)
            and l1 > wp.float64(1.0e-9)
            and l2 > wp.float64(1.0e-9)
        ):
            nu = n_raw / n_len
            m0 = _cross3d(e0, nu) / l0
            m1 = _cross3d(e1, nu) / l1
            m2 = _cross3d(e2, nu) / l2
            d_pl = -_dot3d(v0 - origin_f64, nu)
            out_n_f32[tid] = wp.vec3f(wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2]))
            out_plane_f32[tid] = wp.vec4f(
                wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2]), wp.float32(d_pl)
            )
            out_m_f32[base_m] = wp.vec3f(wp.float32(m0[0]), wp.float32(m0[1]), wp.float32(m0[2]))
            out_m_f32[base_m + wp.int32(1)] = wp.vec3f(
                wp.float32(m1[0]), wp.float32(m1[1]), wp.float32(m1[2])
            )
            out_m_f32[base_m + wp.int32(2)] = wp.vec3f(
                wp.float32(m2[0]), wp.float32(m2[1]), wp.float32(m2[2])
            )
        else:
            out_n_f32[tid] = z
            out_plane_f32[tid] = z4
            out_m_f32[base_m] = z
            out_m_f32[base_m + wp.int32(1)] = z
            out_m_f32[base_m + wp.int32(2)] = z

    @wp.func
    def _point_tri_dist_sq_f32_safe(
        p: wp.vec3f, a: wp.vec3f, b: wp.vec3f, c: wp.vec3f
    ) -> wp.float32:
        """Condition-guarded FP32 point-triangle squared distance; returns -1.0 on slivers."""
        zero = wp.float32(0.0)
        ab = b - a
        ac = c - a
        bc = c - b
        e_ab = wp.dot(ab, ab)
        e_ac = wp.dot(ac, ac)
        e_bc = wp.dot(bc, bc)
        n_tri = wp.cross(ab, ac)
        area2_sq = wp.dot(n_tri, n_tri)
        max_prod = wp.max(e_ab * e_ac, wp.max(e_ab * e_bc, e_ac * e_bc))
        if area2_sq <= wp.float32(1.0e-3) * max_prod + wp.float32(1.0e-18):
            return wp.float32(-1.0)
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= zero and d2 <= zero:
            return wp.dot(ap, ap)
        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= zero and d4 <= d3:
            return wp.dot(bp, bp)
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            denom = d1 - d3
            if denom <= wp.float32(1.0e-12):
                return wp.float32(-1.0)
            v = d1 / denom
            diff = p - (a + v * ab)
            return wp.dot(diff, diff)
        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= zero and d5 <= d6:
            return wp.dot(cp, cp)
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            denom = d2 - d6
            if denom <= wp.float32(1.0e-12):
                return wp.float32(-1.0)
            w = d2 / denom
            diff = p - (a + w * ac)
            return wp.dot(diff, diff)
        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            denom = (d4 - d3) + (d5 - d6)
            if denom <= wp.float32(1.0e-12):
                return wp.float32(-1.0)
            w = (d4 - d3) / denom
            diff = p - (b + w * bc)
            return wp.dot(diff, diff)
        denom = va + vb + vc
        if denom <= wp.float32(1.0e-12):
            return wp.float32(-1.0)
        inv_d = wp.float32(1.0) / denom
        v = vb * inv_d
        w = vc * inv_d
        diff = p - (a + v * ab + w * ac)
        return wp.dot(diff, diff)

    @wp.func
    def _seg_seg_dist_sq_f32_safe(
        p1: wp.vec3f, q1: wp.vec3f, p2: wp.vec3f, q2: wp.vec3f
    ) -> wp.float32:
        """Condition-guarded FP32 segment-segment squared distance; returns -1.0 if nearly parallel."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        eps = wp.float32(1.0e-20)
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = wp.dot(d1, d1)
        e = wp.dot(d2, d2)
        f = wp.dot(d2, r)
        s = zero
        t = zero
        if a <= eps and e <= eps:
            return wp.dot(r, r)
        if a <= eps:
            t = wp.clamp(f / e, zero, one)
        else:
            c = wp.dot(d1, r)
            if e <= eps:
                s = wp.clamp(-c / a, zero, one)
            else:
                b = wp.dot(d1, d2)
                denom = a * e - b * b
                if denom <= wp.float32(1.0e-3) * a * e:
                    return wp.float32(-1.0)
                s = wp.clamp((b * f - c * e) / denom, zero, one)
                t = (b * s + f) / e
                if t < zero:
                    t = zero
                    s = wp.clamp(-c / a, zero, one)
                elif t > one:
                    t = one
                    s = wp.clamp((b - c) / a, zero, one)
        diff = (p1 + s * d1) - (p2 + t * d2)
        return wp.dot(diff, diff)

    @wp.func
    def _tri_tri_dist_sq_f32_safe(
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        aabb_overlap: wp.int32,
    ) -> wp.float32:
        """Zero-false-cull centered FP32 tri-tri screen; returns -1.0 to escalate to exact FP64."""
        zero = wp.float32(0.0)
        neg1 = wp.float32(-1.0)
        if aabb_overlap != wp.int32(0):
            return neg1
        d = _point_tri_dist_sq_f32_safe(a0, b0, b1, b2)
        if d < zero:
            return neg1
        best = d
        d = _point_tri_dist_sq_f32_safe(a1, b0, b1, b2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _point_tri_dist_sq_f32_safe(a2, b0, b1, b2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _point_tri_dist_sq_f32_safe(b0, a0, a1, a2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _point_tri_dist_sq_f32_safe(b1, a0, a1, a2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _point_tri_dist_sq_f32_safe(b2, a0, a1, a2)
        if d < zero:
            return neg1
        best = wp.min(best, d)

        d = _seg_seg_dist_sq_f32_safe(a0, a1, b0, b1)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a0, a1, b1, b2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a0, a1, b2, b0)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a1, a2, b0, b1)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a1, a2, b1, b2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a1, a2, b2, b0)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a2, a0, b0, b1)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a2, a0, b1, b2)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        d = _seg_seg_dist_sq_f32_safe(a2, a0, b2, b0)
        if d < zero:
            return neg1
        best = wp.min(best, d)
        return wp.max(zero, best)

    @wp.func
    def _point_tri_lb_sq_f32(
        p: wp.vec3f,
        a: wp.vec3f,
        b: wp.vec3f,
        c: wp.vec3f,
        n_unit: wp.vec3f,
        has_n: wp.int32,
    ) -> wp.float32:
        """Condition-number-1 FP32 point-triangle squared lower bound (exact on face & edges, handles 1000:1 skinny tris)."""
        if has_n == wp.int32(0):
            return wp.float32(-1.0)
        e0 = b - a
        e1 = c - b
        e2 = a - c
        l0_sq = wp.dot(e0, e0)
        l1_sq = wp.dot(e1, e1)
        l2_sq = wp.dot(e2, e2)
        eps_l = wp.float32(1.0e-14)
        if l0_sq <= eps_l or l1_sq <= eps_l or l2_sq <= eps_l:
            return wp.float32(-1.0)
        h = wp.dot(p - a, n_unit)
        m0 = wp.cross(e0, n_unit) / wp.sqrt(l0_sq)
        m1 = wp.cross(e1, n_unit) / wp.sqrt(l1_sq)
        m2 = wp.cross(e2, n_unit) / wp.sqrt(l2_sq)
        g = wp.max(
            wp.float32(0.0),
            wp.max(wp.dot(p - a, m0), wp.max(wp.dot(p - b, m1), wp.dot(p - c, m2))),
        )
        return h * h + g * g

    @wp.func
    def _seg_seg_lb_sq_f32(
        p1: wp.vec3f, q1: wp.vec3f, p2: wp.vec3f, q2: wp.vec3f
    ) -> wp.float32:
        """Zero-division condition-number-1 FP32 segment-segment squared lower bound (handles parallel & skew edges)."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        eps = wp.float32(1.0e-20)
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = wp.dot(d1, d1)
        e = wp.dot(d2, d2)
        if a <= eps and e <= eps:
            return wp.dot(r, r)
        if a <= eps:
            t = wp.clamp(wp.dot(d2, r) / e, zero, one)
            diff = r - t * d2
            return wp.dot(diff, diff)
        if e <= eps:
            s = wp.clamp(-wp.dot(d1, r) / a, zero, one)
            diff = r + s * d1
            return wp.dot(diff, diff)

        b = wp.dot(d1, d2)
        denom = a * e - b * b
        if denom > wp.float32(1.0e-2) * a * e:
            c = wp.dot(d1, r)
            f = wp.dot(d2, r)
            s = wp.clamp((b * f - c * e) / denom, zero, one)
            t = (b * s + f) / e
            if t < zero:
                t = zero
                s = wp.clamp(-c / a, zero, one)
            elif t > one:
                t = one
                s = wp.clamp((b - c) / a, zero, one)
            diff = (p1 + s * d1) - (p2 + t * d2)
            return wp.dot(diff, diff)

        # Parallel or nearly-parallel (<= 1.8 deg): exact orthogonal decomposition lower bound
        L = wp.sqrt(a)
        u = d1 / L
        p21 = p2 - p1
        q21 = q2 - p1
        d_other = d2
        if e > a:
            L = wp.sqrt(e)
            u = d2 / L
            p21 = p1 - p2
            q21 = q1 - p2
            d_other = d1
        u_a = wp.dot(p21, u)
        u_b = wp.dot(q21, u)
        g_u = wp.max(zero, wp.max(-wp.max(u_a, u_b), wp.min(u_a, u_b) - L))
        w0 = p21 - u_a * u
        wd = d_other - wp.dot(d_other, u) * u
        wdd = wp.dot(wd, wd)
        w_sq = wp.dot(w0, w0)
        if wdd > eps:
            wd_len = wp.sqrt(wdd)
            wd_u = wd / wd_len
            alpha = wp.clamp(-wp.dot(w0, wd_u), zero, wd_len)
            w_min = w0 + alpha * wd_u
            w_sq = wp.dot(w_min, w_min)
        return g_u * g_u + w_sq

    @wp.func
    def _tri_tri_may_beat_f32(
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        na_unit: wp.vec3f,
        has_na: wp.int32,
        nb_unit: wp.vec3f,
        has_nb: wp.int32,
        aabb_overlap: wp.int32,
        scr_f2: wp.float32,
    ) -> wp.int32:
        """Return 0 iff FP32 lower bound provably proves dist^2(Ta, Tb) > scr_f2; 1 to escalate to FP64."""
        if aabb_overlap != wp.int32(0):
            return wp.int32(1)
        if _point_tri_lb_sq_f32(a0, b0, b1, b2, nb_unit, has_nb) <= scr_f2:
            return wp.int32(1)
        if _point_tri_lb_sq_f32(a1, b0, b1, b2, nb_unit, has_nb) <= scr_f2:
            return wp.int32(1)
        if _point_tri_lb_sq_f32(a2, b0, b1, b2, nb_unit, has_nb) <= scr_f2:
            return wp.int32(1)
        if _point_tri_lb_sq_f32(b0, a0, a1, a2, na_unit, has_na) <= scr_f2:
            return wp.int32(1)
        if _point_tri_lb_sq_f32(b1, a0, a1, a2, na_unit, has_na) <= scr_f2:
            return wp.int32(1)
        if _point_tri_lb_sq_f32(b2, a0, a1, a2, na_unit, has_na) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a0, a1, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a0, a1, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a0, a1, b2, b0) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b2, b0) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b2, b0) <= scr_f2:
            return wp.int32(1)
        return wp.int32(0)

    @wp.func
    def _edges_may_beat_f32(
        a0: wp.vec3f,
        a1: wp.vec3f,
        a2: wp.vec3f,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        scr_f2: wp.float32,
    ) -> wp.int32:
        """Return 0 iff all 9 edge-edge FP32 lower bounds exceed scr_f2."""
        if _seg_seg_lb_sq_f32(a0, a1, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a0, a1, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a0, a1, b2, b0) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a1, a2, b2, b0) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b0, b1) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b1, b2) <= scr_f2:
            return wp.int32(1)
        if _seg_seg_lb_sq_f32(a2, a0, b2, b0) <= scr_f2:
            return wp.int32(1)
        return wp.int32(0)

    @wp.kernel(enable_backward=False)
    def _coarse_cluster_screen_emit_kernel(
        coarse_center_f32: wp.array(dtype=wp.vec3f),
        coarse_half_f32: wp.array(dtype=wp.vec3f),
        coarse_fstart: wp.array(dtype=wp.int32),
        coarse_fcount: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        mesh_b_id: wp.uint64,
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_fine: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Stage 3a-1: 1-hit BVH coarse cluster OBB pre-cull; expands surviving coarse nodes into fine children."""
        gid = wp.tid()
        p = gid // n_coarse
        cid = gid - p * n_coarse

        base_b = p * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = coarse_center_f32[cid]
        h_loc = coarse_half_f32[cid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_c, hi_c, b_lof, b_hif) > q_pad_f * q_pad_f:
            return

        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            fs = coarse_fstart[cid]
            fc = coarse_fcount[cid]
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), fc)
            for j in range(fc):
                idx_j = slot + j
                if idx_j >= wp.int32(0) and idx_j < max_out:
                    out_fine[idx_j] = wp.vec2i(p, fs + j)

    @wp.kernel(enable_backward=False)
    def _fine_cluster_screen_emit_kernel(
        cand_fine: wp.array(dtype=wp.vec2i),
        fine_center_f32: wp.array(dtype=wp.vec3f),
        fine_half_f32: wp.array(dtype=wp.vec3f),
        mesh_b_id: wp.uint64,
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_active: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Stage 3a-2: 1-hit BVH fine <=8-tri leaf cluster pre-cull."""
        gid = wp.tid()
        rec = cand_fine[gid]
        p = rec[0]
        fid = rec[1]

        base_b = p * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = fine_center_f32[fid]
        h_loc = fine_half_f32[fid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_c, hi_c, b_lof, b_hif) > q_pad_f * q_pad_f:
            return

        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_out:
                out_active[slot] = wp.vec2i(p, fid)

    @wp.kernel(enable_backward=False)
    def _tri_bvh_aabb_plane_emit_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        points_a_f32: wp.array(dtype=wp.vec3f),
        sorted_tris_a: wp.array(dtype=wp.vec3i),
        sorted_tri_n_a: wp.array(dtype=wp.vec3f),
        mesh_b_id: wp.uint64,
        points_b_f32: wp.array(dtype=wp.vec3f),
        tris_b: wp.array(dtype=wp.vec3i),
        tri_plane_b: wp.array(dtype=wp.vec4f),
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
        max_pairs: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_out: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Stage 3b: Ultra-low-register BVH walk + 128-bit Plane-B-first reject + Plane-A reject."""
        gid = wp.tid()
        widx = gid // wp.int32(4)
        lane = gid - widx * wp.int32(4)
        rec = active_fine[widx]
        p = rec[0]
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        base_b = p * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = sorted_tris_a[tid]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[2]])
        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]

        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_af, hi_af, b_lof, b_hif) > q_pad_f * q_pad_f:
            return

        zero_f = wp.float32(0.0)
        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_af - pad_v, hi_af + pad_v)
        tb_idx = wp.int32(0)
        counted = wp.int32(0)
        has_na = wp.int32(0)
        na_unit = wp.vec3f(zero_f, zero_f, zero_f)
        scr_f = best_df * wp.float32(1.00002) + f32_margin

        while wp.mesh_query_aabb_next(q, tb_idx):
            if counted == wp.int32(0):
                wp.atomic_add(active_cnt, p, wp.int32(1))
                counted = wp.int32(1)
                na_loc = sorted_tri_n_a[tid]
                if wp.dot(na_loc, na_loc) > wp.float32(0.5):
                    has_na = wp.int32(1)
                    na_unit = _rot_vec_f32(rf0, rf1, rf2, na_loc)

            # Plane-B FIRST with ONE 128-bit load: rejects >50% of hits BEFORE loading tris_b or b0/b1/b2!
            pl_b = tri_plane_b[tb_idx]
            if pl_b[0] * pl_b[0] + pl_b[1] * pl_b[1] + pl_b[2] * pl_b[2] > wp.float32(0.5):
                da0 = a0f[0] * pl_b[0] + a0f[1] * pl_b[1] + a0f[2] * pl_b[2] + pl_b[3]
                da1 = a1f[0] * pl_b[0] + a1f[1] * pl_b[1] + a1f[2] * pl_b[2] + pl_b[3]
                da2 = a2f[0] * pl_b[0] + a2f[1] * pl_b[1] + a2f[2] * pl_b[2] + pl_b[3]
                if wp.min(da0, wp.min(da1, da2)) > scr_f or wp.max(da0, wp.max(da1, da2)) < -scr_f:
                    continue

            if has_na != wp.int32(0):
                tb = tris_b[tb_idx]
                db0 = wp.dot(points_b_f32[tb[0]] - a0f, na_unit)
                db1 = wp.dot(points_b_f32[tb[1]] - a0f, na_unit)
                db2 = wp.dot(points_b_f32[tb[2]] - a0f, na_unit)
                if wp.min(db0, wp.min(db1, db2)) > scr_f or wp.max(db0, wp.max(db1, db2)) < -scr_f:
                    continue

            if pair_cnt[0] >= wp.int32(33_554_433):
                return
            slot = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_pairs:
                pair_out[slot] = wp.vec3i(p, tid, tb_idx)

    @wp.kernel(enable_backward=False)
    def _tri_pair_fp32_sat_filter_kernel(
        raw_pairs: wp.array(dtype=wp.vec3i),
        points_a_f32: wp.array(dtype=wp.vec3f),
        sorted_tris_a: wp.array(dtype=wp.vec3i),
        sorted_tri_n_a: wp.array(dtype=wp.vec3f),
        sorted_tri_m_a: wp.array(dtype=wp.vec3f),
        points_b_f32: wp.array(dtype=wp.vec3f),
        tris_b: wp.array(dtype=wp.vec3i),
        tri_n_b: wp.array(dtype=wp.vec3f),
        tri_m_b: wp.array(dtype=wp.vec3f),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_pairs: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Stage 3c: Dense zero-BVH 8-axis SAT + 6 pt-tri + 9 seg-seg FP32 filter over flat candidate pairs."""
        idx = wp.tid()
        rec = raw_pairs[idx]
        p = rec[0]
        tid = rec[1]
        tb_idx = rec[2]

        base_b = p * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = sorted_tris_a[tid]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[2]])
        tb = tris_b[tb_idx]
        b0f = points_b_f32[tb[0]]
        b1f = points_b_f32[tb[1]]
        b2f = points_b_f32[tb[2]]

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        scr_f = best_df * wp.float32(1.00002) + f32_margin
        scr_f2 = scr_f * scr_f
        zero_f = wp.float32(0.0)

        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )
        lo_bf = wp.vec3f(
            wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
            wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
            wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
        )
        hi_bf = wp.vec3f(
            wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
            wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
            wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
        )
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > q_pad_f * q_pad_f:
            return
        may_intersect = wp.int32(1)
        if (
            hi_af[0] < lo_bf[0] - q_eps_f
            or hi_bf[0] < lo_af[0] - q_eps_f
            or hi_af[1] < lo_bf[1] - q_eps_f
            or hi_bf[1] < lo_af[1] - q_eps_f
            or hi_af[2] < lo_bf[2] - q_eps_f
            or hi_bf[2] < lo_af[2] - q_eps_f
        ):
            may_intersect = wp.int32(0)

        na_loc = sorted_tri_n_a[tid]
        has_na = wp.int32(0)
        db0 = zero_f
        db1 = zero_f
        db2 = zero_f
        gb0 = zero_f
        gb1 = zero_f
        gb2 = zero_f
        if wp.dot(na_loc, na_loc) > wp.float32(0.5):
            has_na = wp.int32(1)
            na_unit = _rot_vec_f32(rf0, rf1, rf2, na_loc)
            db0 = wp.dot(b0f - a0f, na_unit)
            db1 = wp.dot(b1f - a0f, na_unit)
            db2 = wp.dot(b2f - a0f, na_unit)
            min_db = wp.min(db0, wp.min(db1, db2))
            max_db = wp.max(db0, wp.max(db1, db2))
            if min_db > f32_margin or max_db < -f32_margin:
                may_intersect = wp.int32(0)

            base_ma = tid * wp.int32(3)
            ma0 = _rot_vec_f32(rf0, rf1, rf2, sorted_tri_m_a[base_ma])
            t0 = wp.dot(b0f - a0f, ma0)
            t1 = wp.dot(b1f - a0f, ma0)
            t2 = wp.dot(b2f - a0f, ma0)
            mg = wp.min(t0, wp.min(t1, t2))
            if mg > scr_f:
                return
            if mg > f32_margin:
                may_intersect = wp.int32(0)
            gb0 = wp.max(gb0, t0)
            gb1 = wp.max(gb1, t1)
            gb2 = wp.max(gb2, t2)

            ma1 = _rot_vec_f32(rf0, rf1, rf2, sorted_tri_m_a[base_ma + wp.int32(1)])
            t0 = wp.dot(b0f - a1f, ma1)
            t1 = wp.dot(b1f - a1f, ma1)
            t2 = wp.dot(b2f - a1f, ma1)
            mg = wp.min(t0, wp.min(t1, t2))
            if mg > scr_f:
                return
            if mg > f32_margin:
                may_intersect = wp.int32(0)
            gb0 = wp.max(gb0, t0)
            gb1 = wp.max(gb1, t1)
            gb2 = wp.max(gb2, t2)

            ma2 = _rot_vec_f32(rf0, rf1, rf2, sorted_tri_m_a[base_ma + wp.int32(2)])
            t0 = wp.dot(b0f - a2f, ma2)
            t1 = wp.dot(b1f - a2f, ma2)
            t2 = wp.dot(b2f - a2f, ma2)
            mg = wp.min(t0, wp.min(t1, t2))
            if mg > scr_f:
                return
            if mg > f32_margin:
                may_intersect = wp.int32(0)
            gb0 = wp.max(gb0, t0)
            gb1 = wp.max(gb1, t1)
            gb2 = wp.max(gb2, t2)

        nb_unit = tri_n_b[tb_idx]
        has_nb = wp.int32(0)
        da0 = zero_f
        da1 = zero_f
        da2 = zero_f
        ga0 = zero_f
        ga1 = zero_f
        ga2 = zero_f
        if wp.dot(nb_unit, nb_unit) > wp.float32(0.5):
            has_nb = wp.int32(1)
            da0 = wp.dot(a0f - b0f, nb_unit)
            da1 = wp.dot(a1f - b0f, nb_unit)
            da2 = wp.dot(a2f - b0f, nb_unit)
            min_da = wp.min(da0, wp.min(da1, da2))
            max_da = wp.max(da0, wp.max(da1, da2))
            if min_da > f32_margin or max_da < -f32_margin:
                may_intersect = wp.int32(0)

            base_mb = tb_idx * wp.int32(3)
            mb0 = tri_m_b[base_mb]
            t0 = wp.dot(a0f - b0f, mb0)
            t1 = wp.dot(a1f - b0f, mb0)
            t2 = wp.dot(a2f - b0f, mb0)
            mh = wp.min(t0, wp.min(t1, t2))
            if mh > scr_f:
                return
            if mh > f32_margin:
                may_intersect = wp.int32(0)
            ga0 = wp.max(ga0, t0)
            ga1 = wp.max(ga1, t1)
            ga2 = wp.max(ga2, t2)

            mb1 = tri_m_b[base_mb + wp.int32(1)]
            t0 = wp.dot(a0f - b1f, mb1)
            t1 = wp.dot(a1f - b1f, mb1)
            t2 = wp.dot(a2f - b1f, mb1)
            mh = wp.min(t0, wp.min(t1, t2))
            if mh > scr_f:
                return
            if mh > f32_margin:
                may_intersect = wp.int32(0)
            ga0 = wp.max(ga0, t0)
            ga1 = wp.max(ga1, t1)
            ga2 = wp.max(ga2, t2)

            mb2 = tri_m_b[base_mb + wp.int32(2)]
            t0 = wp.dot(a0f - b2f, mb2)
            t1 = wp.dot(a1f - b2f, mb2)
            t2 = wp.dot(a2f - b2f, mb2)
            mh = wp.min(t0, wp.min(t1, t2))
            if mh > scr_f:
                return
            if mh > f32_margin:
                may_intersect = wp.int32(0)
            ga0 = wp.max(ga0, t0)
            ga1 = wp.max(ga1, t1)
            ga2 = wp.max(ga2, t2)

        if may_intersect == wp.int32(0) and has_na != wp.int32(0) and has_nb != wp.int32(0):
            min_pt_sq = wp.min(
                wp.min(db0 * db0 + gb0 * gb0, wp.min(db1 * db1 + gb1 * gb1, db2 * db2 + gb2 * gb2)),
                wp.min(da0 * da0 + ga0 * ga0, wp.min(da1 * da1 + ga1 * ga1, da2 * da2 + ga2 * ga2)),
            )
            if min_pt_sq > scr_f2:
                if _edges_may_beat_f32(a0f, a1f, a2f, b0f, b1f, b2f, scr_f2) == wp.int32(0):
                    return

        if out_cnt[0] >= wp.int32(1_000_000_000):
            return
        slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_out:
            out_pairs[slot] = rec

    @wp.kernel(enable_backward=False)
    def _cross_coarse_screen_emit_kernel(
        coarse_center_f32: wp.array(dtype=wp.vec3f),
        coarse_half_f32: wp.array(dtype=wp.vec3f),
        coarse_fstart: wp.array(dtype=wp.int32),
        coarse_fcount: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_b_id: wp.uint64,
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        safe_eps_b_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_fine: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Wave D coarse cluster pre-cull for strict interior crossing."""
        gid = wp.tid()
        sub = gid // n_coarse
        cid = gid - sub * n_coarse
        p = pose_ids[sub]

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = coarse_center_f32[cid]
        h_loc = coarse_half_f32[cid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        q_eps_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        pad_f = safe_eps_b_f + q_eps_f + wp.float32(2.0e-4)
        if _aabb_gap_sq_f32(lo_c, hi_c, b_lof, b_hif) > pad_f * pad_f:
            return

        pad_v = wp.vec3f(pad_f, pad_f, pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            fs = coarse_fstart[cid]
            fc = coarse_fcount[cid]
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), fc)
            for j in range(fc):
                idx_j = slot + j
                if idx_j >= wp.int32(0) and idx_j < max_out:
                    out_fine[idx_j] = wp.vec2i(p, fs + j)

    @wp.kernel(enable_backward=False)
    def _cross_fine_screen_emit_kernel(
        cand_fine: wp.array(dtype=wp.vec2i),
        fine_center_f32: wp.array(dtype=wp.vec3f),
        fine_half_f32: wp.array(dtype=wp.vec3f),
        mesh_b_id: wp.uint64,
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        safe_eps_b_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_active: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Wave D fine <=8-tri leaf cluster pre-cull for strict interior crossing."""
        gid = wp.tid()
        rec = cand_fine[gid]
        p = rec[0]
        fid = rec[1]

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = fine_center_f32[fid]
        h_loc = fine_half_f32[fid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        q_eps_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        pad_f = safe_eps_b_f + q_eps_f + wp.float32(2.0e-4)
        if _aabb_gap_sq_f32(lo_c, hi_c, b_lof, b_hif) > pad_f * pad_f:
            return

        pad_v = wp.vec3f(pad_f, pad_f, pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_out:
                out_active[slot] = wp.vec2i(p, fid)

    @wp.kernel(enable_backward=False)
    def _cross_pair_emit_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        points_a_f32: wp.array(dtype=wp.vec3f),
        sorted_tris_a: wp.array(dtype=wp.vec3i),
        sorted_tri_n_a: wp.array(dtype=wp.vec3f),
        mesh_b_id: wp.uint64,
        points_b_f32: wp.array(dtype=wp.vec3f),
        tris_b: wp.array(dtype=wp.vec3i),
        tri_n_b: wp.array(dtype=wp.vec3f),
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        safe_eps_b_f: wp.float32,
        out_has_cross: wp.array(dtype=wp.int32),
        max_pairs: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_out: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Wave D low-register FP32 BVH + Plane-A/B pair emitter for strict crossing."""
        gid = wp.tid()
        widx = gid // wp.int32(4)
        lane = gid - widx * wp.int32(4)
        rec = active_fine[widx]
        p = rec[0]
        if out_has_cross[p] != wp.int32(0):
            return
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = sorted_tris_a[tid]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[2]])
        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )

        mb = p * wp.int32(4)
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]
        pad_f = safe_eps_b_f + q_eps_f + wp.float32(2.0e-4)
        pad_f2 = pad_f * pad_f
        if _aabb_gap_sq_f32(lo_af, hi_af, b_lof, b_hif) > pad_f2:
            return

        scr_c = wp.float32(1.0e-4) + f32_margin
        pad_v = wp.vec3f(pad_f, pad_f, pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_af - pad_v, hi_af + pad_v)
        tb_idx = wp.int32(0)
        has_na = wp.int32(-1)
        na_unit = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

        while wp.mesh_query_aabb_next(q, tb_idx):
            if has_na < wp.int32(0):
                na_loc = sorted_tri_n_a[tid]
                if wp.dot(na_loc, na_loc) > wp.float32(0.5):
                    has_na = wp.int32(1)
                    na_unit = _rot_vec_f32(rf0, rf1, rf2, na_loc)
                else:
                    has_na = wp.int32(0)

            tb = tris_b[tb_idx]
            b0f = points_b_f32[tb[0]]
            b1f = points_b_f32[tb[1]]
            b2f = points_b_f32[tb[2]]
            lo_bf = wp.vec3f(
                wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
                wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
                wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
                wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
                wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
            )
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > pad_f2:
                continue

            if has_na != wp.int32(0):
                db0 = wp.dot(b0f - a0f, na_unit)
                db1 = wp.dot(b1f - a0f, na_unit)
                db2 = wp.dot(b2f - a0f, na_unit)
                if wp.min(db0, wp.min(db1, db2)) > scr_c or wp.max(db0, wp.max(db1, db2)) < -scr_c:
                    continue

            nb_unit = tri_n_b[tb_idx]
            if wp.dot(nb_unit, nb_unit) > wp.float32(0.5):
                da0 = wp.dot(a0f - b0f, nb_unit)
                da1 = wp.dot(a1f - b0f, nb_unit)
                da2 = wp.dot(a2f - b0f, nb_unit)
                if wp.min(da0, wp.min(da1, da2)) > scr_c or wp.max(da0, wp.max(da1, da2)) < -scr_c:
                    continue

            if pair_cnt[0] >= wp.int32(33_554_433):
                return
            slot = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_pairs:
                pair_out[slot] = wp.vec3i(p, tid, tb_idx)

    @wp.kernel(enable_backward=False)
    def _strict_interior_crossing_pairs_kernel(
        pair_queue: wp.array(dtype=wp.vec3i),
        verts_a_f64: wp.array(dtype=wp.vec3d),
        sorted_tris_a: wp.array(dtype=wp.vec3i),
        mesh_b_id: wp.uint64,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        plane_tol: wp.float64,
        max_dist_f32: wp.float32,
        sign_a: wp.float64,
        sign_b: wp.float64,
        dst_wt: wp.int32,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        out_has_cross: wp.array(dtype=wp.int32),
    ) -> None:
        """Wave D compact FP64 strict crossing over ONLY overlapping candidate triangle pairs."""
        idx = wp.tid()
        rec = pair_queue[idx]
        p = rec[0]
        if out_has_cross[p] != wp.int32(0):
            return
        tid = rec[1]
        tb_idx = rec[2]

        xb = p * wp.int32(8)
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = sorted_tris_a[tid]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
        tb = tris_b[tb_idx]
        b0 = verts_b_f64[tb[0]]
        b1 = verts_b_f64[tb[1]]
        b2 = verts_b_f64[tb[2]]

        c0 = _seg_strictly_pierces_tri_f64(a0, a1, b0, b1, b2, plane_tol)
        c1 = _seg_strictly_pierces_tri_f64(a1, a2, b0, b1, b2, plane_tol)
        c2 = _seg_strictly_pierces_tri_f64(a2, a0, b0, b1, b2, plane_tol)
        c3 = _seg_strictly_pierces_tri_f64(b0, b1, a0, a1, a2, plane_tol)
        c4 = _seg_strictly_pierces_tri_f64(b1, b2, a0, a1, a2, plane_tol)
        c5 = _seg_strictly_pierces_tri_f64(b2, b0, a0, a1, a2, plane_tol)
        if (
            c0 == wp.int32(2)
            or c1 == wp.int32(2)
            or c2 == wp.int32(2)
            or c3 == wp.int32(2)
            or c4 == wp.int32(2)
            or c5 == wp.int32(2)
            or _tri_tri_strict_cross_f64(a0, a1, a2, b0, b1, b2, plane_tol) != wp.int32(0)
        ):
            wp.atomic_max(out_has_cross, p, wp.int32(1))
            return

        na_raw = _cross3d(a1 - a0, a2 - a0)
        na_len = wp.sqrt(_dot3d(na_raw, na_raw))
        if dst_wt == wp.int32(0):
            if (c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1)) and na_len > wp.float64(1.0e-15):
                na_geom = na_raw / na_len
                hit_s = _seg_plane_hit_f64(a0, a1, b0, b1, b2)
                if c1 == wp.int32(1):
                    hit_s = _seg_plane_hit_f64(a1, a2, b0, b1, b2)
                elif c2 == wp.int32(1):
                    hit_s = _seg_plane_hit_f64(a2, a0, b0, b1, b2)
                if _open_seam_straddle_f64(hit_s, na_geom, mesh_b_id, verts_b_f64, tris_b, origin_b, plane_tol) != wp.int32(0):
                    wp.atomic_max(out_has_cross, p, wp.int32(1))
            return

        na = (na_raw / na_len) * sign_a if na_len > wp.float64(1.0e-15) else wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3

        if c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1):
            q_w = _seg_pierce_hit_probe_f64(a0, a1, b0, b1, b2, na, ca, sign_b)
            if c1 == wp.int32(1):
                q_w = _seg_pierce_hit_probe_f64(a1, a2, b0, b1, b2, na, ca, sign_b)
            elif c2 == wp.int32(1):
                q_w = _seg_pierce_hit_probe_f64(a2, a0, b0, b1, b2, na, ca, sign_b)
            rel_w = q_w - origin_b
            pf_w = wp.vec3f(wp.float32(rel_w[0]), wp.float32(rel_w[1]), wp.float32(rel_w[2]))
            r_small = wp.min(max_dist_f32, wp.float32(0.05))
            pq_w = wp.mesh_query_point_sign_parity(
                mesh_b_id, pf_w, r_small, wp.int32(3), wp.float32(1.0e-3)
            )
            if not pq_w.result and r_small < max_dist_f32:
                pq_w = wp.mesh_query_point_sign_parity(
                    mesh_b_id, pf_w, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                )
            w_tol_sq = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
            if pq_w.result:
                tf_w = tris_b[pq_w.face]
                dw2 = _point_tri_dist_sq_f64(
                    q_w, verts_b_f64[tf_w[0]], verts_b_f64[tf_w[1]], verts_b_f64[tf_w[2]]
                )
                if dw2 > w_tol_sq:
                    is_in_w = wp.int32(1) if pq_w.sign < wp.float32(0.0) else wp.int32(0)
                    if is_in_w == wp.int32(0) and dw2 < wp.float64(1.0e-6):
                        is_in_w = _point_inside_mesh_parity_f64(
                            q_w, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, safe_eps_b + wp.float64(1.0e-4)
                        )
                    if is_in_w != wp.int32(0):
                        wp.atomic_max(out_has_cross, p, wp.int32(1))
                        return

        nb_raw = _cross3d(b1 - b0, b2 - b0)
        nb_len = wp.sqrt(_dot3d(nb_raw, nb_raw))
        if na_len > wp.float64(1.0e-15) and nb_len > wp.float64(1.0e-15):
            nb = (nb_raw / nb_len) * sign_b
            if _dot3d(na, nb) > wp.float64(0.999) and wp.abs(_dot3d(ca - b0, nb)) < wp.float64(1.0e-4):
                p_in = ca - na * wp.float64(1.0e-3)
                rel_in = p_in - origin_b
                pf_in = wp.vec3f(wp.float32(rel_in[0]), wp.float32(rel_in[1]), wp.float32(rel_in[2]))
                r_co = wp.min(max_dist_f32, wp.float32(0.5))
                pq_in = wp.mesh_query_point_sign_parity(
                    mesh_b_id, pf_in, r_co, wp.int32(3), wp.float32(1.0e-3)
                )
                if not pq_in.result and r_co < max_dist_f32:
                    pq_in = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_in, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                    )
                w_tol_sq2 = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                if pq_in.result:
                    tf_in = tris_b[pq_in.face]
                    din2 = _point_tri_dist_sq_f64(
                        p_in, verts_b_f64[tf_in[0]], verts_b_f64[tf_in[1]], verts_b_f64[tf_in[2]]
                    )
                    if din2 > w_tol_sq2:
                        is_in_c = wp.int32(1) if pq_in.sign < wp.float32(0.0) else wp.int32(0)
                        if is_in_c == wp.int32(0) and din2 < wp.float64(1.0e-6):
                            is_in_c = _point_inside_mesh_parity_f64(
                                p_in, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, safe_eps_b + wp.float64(1.0e-4)
                            )
                        if is_in_c != wp.int32(0):
                            wp.atomic_max(out_has_cross, p, wp.int32(1))
                            return

    @wp.kernel(enable_backward=False)
    def _strict_interior_crossing_clusters_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        verts_a_f64: wp.array(dtype=wp.vec3d),
        sorted_tris_a: wp.array(dtype=wp.vec3i),
        mesh_b_id: wp.uint64,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        plane_tol: wp.float64,
        max_dist_f32: wp.float32,
        sign_a: wp.float64,
        sign_b: wp.float64,
        dst_wt: wp.int32,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        out_has_cross: wp.array(dtype=wp.int32),
    ) -> None:
        """Wave D exact FP64 strict crossing over ONLY active <=4-tri leaf clusters."""
        gid = wp.tid()
        widx = gid // wp.int32(4)
        lane = gid - widx * wp.int32(4)
        rec = active_fine[widx]
        p = rec[0]
        if out_has_cross[p] != wp.int32(0):
            return
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        xb = p * wp.int32(8)
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = sorted_tris_a[tid]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, b_lo, b_hi) > wp.float64(1.0e-12):
            return

        na_raw = _cross3d(a1 - a0, a2 - a0)
        na_len = wp.sqrt(_dot3d(na_raw, na_raw))
        na = (na_raw / na_len) * sign_a if na_len > wp.float64(1.0e-15) else wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3

        pad = safe_eps_b + wp.float64(1.0e-4)
        q_lo_d = lo_a - origin_b - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - origin_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        ambig_sq = wp.max(wp.float64(1.0e-8), wp.float64(16.0) * safe_eps_b * safe_eps_b)
        n_def = wp.int32(0)
        def0 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        def1 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        while wp.mesh_query_aabb_next(q, tb_idx):
            if out_has_cross[p] != wp.int32(0):
                return
            tb = tris_b[tb_idx]
            b0 = verts_b_f64[tb[0]]
            b1 = verts_b_f64[tb[1]]
            b2 = verts_b_f64[tb[2]]
            c0 = _seg_strictly_pierces_tri_f64(a0, a1, b0, b1, b2, plane_tol)
            c1 = _seg_strictly_pierces_tri_f64(a1, a2, b0, b1, b2, plane_tol)
            c2 = _seg_strictly_pierces_tri_f64(a2, a0, b0, b1, b2, plane_tol)
            c3 = _seg_strictly_pierces_tri_f64(b0, b1, a0, a1, a2, plane_tol)
            c4 = _seg_strictly_pierces_tri_f64(b1, b2, a0, a1, a2, plane_tol)
            c5 = _seg_strictly_pierces_tri_f64(b2, b0, a0, a1, a2, plane_tol)
            if (
                c0 == wp.int32(2)
                or c1 == wp.int32(2)
                or c2 == wp.int32(2)
                or c3 == wp.int32(2)
                or c4 == wp.int32(2)
                or c5 == wp.int32(2)
                or _tri_tri_strict_cross_f64(a0, a1, a2, b0, b1, b2, plane_tol) != wp.int32(0)
            ):
                wp.atomic_max(out_has_cross, p, wp.int32(1))
                return
            if dst_wt == wp.int32(0):
                if (c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1)) and na_len > wp.float64(1.0e-15):
                    na_geom = na_raw / na_len
                    hit_s = _seg_plane_hit_f64(a0, a1, b0, b1, b2)
                    if c1 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a1, a2, b0, b1, b2)
                    elif c2 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a2, a0, b0, b1, b2)
                    if _open_seam_straddle_f64(hit_s, na_geom, mesh_b_id, verts_b_f64, tris_b, origin_b, plane_tol) != wp.int32(0):
                        wp.atomic_max(out_has_cross, p, wp.int32(1))
                        return
                continue
            if c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1):
                q_w = _seg_pierce_hit_probe_f64(a0, a1, b0, b1, b2, na, ca, sign_b)
                if c1 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a1, a2, b0, b1, b2, na, ca, sign_b)
                elif c2 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a2, a0, b0, b1, b2, na, ca, sign_b)
                rel_w = q_w - origin_b
                pf_w = wp.vec3f(wp.float32(rel_w[0]), wp.float32(rel_w[1]), wp.float32(rel_w[2]))
                r_sw = wp.min(max_dist_f32, wp.float32(0.05))
                pq_w = wp.mesh_query_point_sign_parity(
                    mesh_b_id, pf_w, r_sw, wp.int32(3), wp.float32(1.0e-3)
                )
                if not pq_w.result and r_sw < max_dist_f32:
                    pq_w = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_w, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                    )
                w_tol_sq = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                if pq_w.result:
                    tf_w = tris_b[pq_w.face]
                    dw2 = _point_tri_dist_sq_f64(
                        q_w, verts_b_f64[tf_w[0]], verts_b_f64[tf_w[1]], verts_b_f64[tf_w[2]]
                    )
                    if dw2 > w_tol_sq:
                        if pq_w.sign < wp.float32(0.0):
                            wp.atomic_max(out_has_cross, p, wp.int32(1))
                            return
                        if dw2 < ambig_sq:
                            if n_def == wp.int32(0):
                                def0 = q_w
                                n_def = wp.int32(1)
                            elif n_def == wp.int32(1):
                                def1 = q_w
                                n_def = wp.int32(2)
            nb_raw = _cross3d(b1 - b0, b2 - b0)
            nb_len = wp.sqrt(_dot3d(nb_raw, nb_raw))
            if na_len > wp.float64(1.0e-15) and nb_len > wp.float64(1.0e-15):
                nb = (nb_raw / nb_len) * sign_b
                if _dot3d(na, nb) > wp.float64(0.999) and wp.abs(_dot3d(ca - b0, nb)) < wp.float64(1.0e-4):
                    p_in = ca - na * wp.float64(1.0e-3)
                    rel_in = p_in - origin_b
                    pf_in = wp.vec3f(wp.float32(rel_in[0]), wp.float32(rel_in[1]), wp.float32(rel_in[2]))
                    r_co = wp.min(max_dist_f32, wp.float32(0.5))
                    pq_in = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_in, r_co, wp.int32(3), wp.float32(1.0e-3)
                    )
                    if not pq_in.result and r_co < max_dist_f32:
                        pq_in = wp.mesh_query_point_sign_parity(
                            mesh_b_id, pf_in, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                        )
                    w_tol_sq2 = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                    if pq_in.result:
                        tf_in = tris_b[pq_in.face]
                        din2 = _point_tri_dist_sq_f64(
                            p_in, verts_b_f64[tf_in[0]], verts_b_f64[tf_in[1]], verts_b_f64[tf_in[2]]
                        )
                        if din2 > w_tol_sq2:
                            if pq_in.sign < wp.float32(0.0):
                                wp.atomic_max(out_has_cross, p, wp.int32(1))
                                return
                            if din2 < ambig_sq:
                                if n_def == wp.int32(0):
                                    def0 = p_in
                                    n_def = wp.int32(1)
                                elif n_def == wp.int32(1):
                                    def1 = p_in
                                    n_def = wp.int32(2)
        if n_def >= wp.int32(1) and out_has_cross[p] == wp.int32(0):
            if _point_inside_mesh_parity_f64(def0, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                wp.atomic_max(out_has_cross, p, wp.int32(1))
                return
            if n_def >= wp.int32(2) and out_has_cross[p] == wp.int32(0):
                if _point_inside_mesh_parity_f64(def1, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                    wp.atomic_max(out_has_cross, p, wp.int32(1))
                    return

    @wp.kernel(enable_backward=False)
    def _tri_tri_fp32_screen_emit_kernel(
        points_a_f32: wp.array(dtype=wp.vec3f),
        tris_a: wp.array(dtype=wp.vec3i),
        tri_n_a: wp.array(dtype=wp.vec3f),
        tri_m_a: wp.array(dtype=wp.vec3f),
        n_tris_a: wp.int32,
        use_tri_lb: wp.int32,
        tri_lb_a: wp.array(dtype=wp.float64),
        mesh_b_id: wp.uint64,
        points_b_f32: wp.array(dtype=wp.vec3f),
        tris_b: wp.array(dtype=wp.vec3i),
        tri_n_b: wp.array(dtype=wp.vec3f),
        tri_m_b: wp.array(dtype=wp.vec3f),
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
        max_pairs: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_out: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Pure-FP32 high-occupancy BVH AABB walk + 8-axis SAT/LB screen; emits surviving (p, ta, tb) pairs."""
        gid = wp.tid()
        p = gid // n_tris_a
        tid = gid - p * n_tris_a

        base_b = p * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return
        if use_tri_lb != wp.int32(0):
            if tri_lb_a[gid] > best_d + wp.float64(1.0e-9):
                return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = tris_a[tid]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[2]])
        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]

        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        q_pad_f2 = q_pad_f * q_pad_f
        if _aabb_gap_sq_f32(lo_af, hi_af, b_lof, b_hif) > q_pad_f2:
            return

        zero_f = wp.float32(0.0)
        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_af - pad_v, hi_af + pad_v)
        tb_idx = wp.int32(0)
        counted = wp.int32(0)

        # Defer loading/rotating Ta's frame until at least one BVH leaf hits!
        has_na = wp.int32(0)
        na_unit = wp.vec3f(zero_f, zero_f, zero_f)
        ma0 = wp.vec3f(zero_f, zero_f, zero_f)
        ma1 = wp.vec3f(zero_f, zero_f, zero_f)
        ma2 = wp.vec3f(zero_f, zero_f, zero_f)

        scr_f = best_df * wp.float32(1.00002) + f32_margin
        scr_f2 = scr_f * scr_f

        while wp.mesh_query_aabb_next(q, tb_idx):
            if counted == wp.int32(0):
                wp.atomic_add(active_cnt, p, wp.int32(1))
                counted = wp.int32(1)
                na_loc = tri_n_a[tid]
                if wp.dot(na_loc, na_loc) > wp.float32(0.5):
                    has_na = wp.int32(1)
                    na_unit = _rot_vec_f32(rf0, rf1, rf2, na_loc)
                    base_ma = tid * wp.int32(3)
                    ma0 = _rot_vec_f32(rf0, rf1, rf2, tri_m_a[base_ma])
                    ma1 = _rot_vec_f32(rf0, rf1, rf2, tri_m_a[base_ma + wp.int32(1)])
                    ma2 = _rot_vec_f32(rf0, rf1, rf2, tri_m_a[base_ma + wp.int32(2)])

            tb = tris_b[tb_idx]
            b0f = points_b_f32[tb[0]]
            b1f = points_b_f32[tb[1]]
            b2f = points_b_f32[tb[2]]
            lo_bf = wp.vec3f(
                wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
                wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
                wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
                wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
                wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
            )
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > q_pad_f2:
                continue

            may_intersect = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - q_eps_f
                or hi_bf[0] < lo_af[0] - q_eps_f
                or hi_af[1] < lo_bf[1] - q_eps_f
                or hi_bf[1] < lo_af[1] - q_eps_f
                or hi_af[2] < lo_bf[2] - q_eps_f
                or hi_bf[2] < lo_af[2] - q_eps_f
            ):
                may_intersect = wp.int32(0)

            db0 = zero_f
            db1 = zero_f
            db2 = zero_f
            if has_na != wp.int32(0):
                db0 = wp.dot(b0f - a0f, na_unit)
                db1 = wp.dot(b1f - a0f, na_unit)
                db2 = wp.dot(b2f - a0f, na_unit)
                min_db = wp.min(db0, wp.min(db1, db2))
                max_db = wp.max(db0, wp.max(db1, db2))
                if min_db > scr_f or max_db < -scr_f:
                    continue
                if min_db > f32_margin or max_db < -f32_margin:
                    may_intersect = wp.int32(0)

            nb_unit = tri_n_b[tb_idx]
            has_nb = wp.int32(0)
            da0 = zero_f
            da1 = zero_f
            da2 = zero_f
            if wp.dot(nb_unit, nb_unit) > wp.float32(0.5):
                has_nb = wp.int32(1)
                da0 = wp.dot(a0f - b0f, nb_unit)
                da1 = wp.dot(a1f - b0f, nb_unit)
                da2 = wp.dot(a2f - b0f, nb_unit)
                min_da = wp.min(da0, wp.min(da1, da2))
                max_da = wp.max(da0, wp.max(da1, da2))
                if min_da > scr_f or max_da < -scr_f:
                    continue
                if min_da > f32_margin or max_da < -f32_margin:
                    may_intersect = wp.int32(0)

            g0_0 = zero_f
            g0_1 = zero_f
            g0_2 = zero_f
            g1_0 = zero_f
            g1_1 = zero_f
            g1_2 = zero_f
            g2_0 = zero_f
            g2_1 = zero_f
            g2_2 = zero_f
            if has_na != wp.int32(0):
                g0_0 = wp.dot(b0f - a0f, ma0)
                g0_1 = wp.dot(b1f - a0f, ma0)
                g0_2 = wp.dot(b2f - a0f, ma0)
                mg0 = wp.min(g0_0, wp.min(g0_1, g0_2))
                if mg0 > scr_f:
                    continue
                if mg0 > f32_margin:
                    may_intersect = wp.int32(0)
                g1_0 = wp.dot(b0f - a1f, ma1)
                g1_1 = wp.dot(b1f - a1f, ma1)
                g1_2 = wp.dot(b2f - a1f, ma1)
                mg1 = wp.min(g1_0, wp.min(g1_1, g1_2))
                if mg1 > scr_f:
                    continue
                if mg1 > f32_margin:
                    may_intersect = wp.int32(0)
                g2_0 = wp.dot(b0f - a2f, ma2)
                g2_1 = wp.dot(b1f - a2f, ma2)
                g2_2 = wp.dot(b2f - a2f, ma2)
                mg2 = wp.min(g2_0, wp.min(g2_1, g2_2))
                if mg2 > scr_f:
                    continue
                if mg2 > f32_margin:
                    may_intersect = wp.int32(0)

            h0_0 = zero_f
            h0_1 = zero_f
            h0_2 = zero_f
            h1_0 = zero_f
            h1_1 = zero_f
            h1_2 = zero_f
            h2_0 = zero_f
            h2_1 = zero_f
            h2_2 = zero_f
            if has_nb != wp.int32(0):
                base_mb = tb_idx * wp.int32(3)
                mb0 = tri_m_b[base_mb]
                h0_0 = wp.dot(a0f - b0f, mb0)
                h0_1 = wp.dot(a1f - b0f, mb0)
                h0_2 = wp.dot(a2f - b0f, mb0)
                mh0 = wp.min(h0_0, wp.min(h0_1, h0_2))
                if mh0 > scr_f:
                    continue
                if mh0 > f32_margin:
                    may_intersect = wp.int32(0)
                mb1 = tri_m_b[base_mb + wp.int32(1)]
                h1_0 = wp.dot(a0f - b1f, mb1)
                h1_1 = wp.dot(a1f - b1f, mb1)
                h1_2 = wp.dot(a2f - b1f, mb1)
                mh1 = wp.min(h1_0, wp.min(h1_1, h1_2))
                if mh1 > scr_f:
                    continue
                if mh1 > f32_margin:
                    may_intersect = wp.int32(0)
                mb2 = tri_m_b[base_mb + wp.int32(2)]
                h2_0 = wp.dot(a0f - b2f, mb2)
                h2_1 = wp.dot(a1f - b2f, mb2)
                h2_2 = wp.dot(a2f - b2f, mb2)
                mh2 = wp.min(h2_0, wp.min(h2_1, h2_2))
                if mh2 > scr_f:
                    continue
                if mh2 > f32_margin:
                    may_intersect = wp.int32(0)

            if may_intersect == wp.int32(0) and has_na != wp.int32(0) and has_nb != wp.int32(0):
                gb0 = wp.max(zero_f, wp.max(g0_0, wp.max(g1_0, g2_0)))
                gb1 = wp.max(zero_f, wp.max(g0_1, wp.max(g1_1, g2_1)))
                gb2 = wp.max(zero_f, wp.max(g0_2, wp.max(g1_2, g2_2)))
                ga0 = wp.max(zero_f, wp.max(h0_0, wp.max(h1_0, h2_0)))
                ga1 = wp.max(zero_f, wp.max(h0_1, wp.max(h1_1, h2_1)))
                ga2 = wp.max(zero_f, wp.max(h0_2, wp.max(h1_2, h2_2)))
                min_pt_sq = wp.min(
                    wp.min(db0 * db0 + gb0 * gb0, wp.min(db1 * db1 + gb1 * gb1, db2 * db2 + gb2 * gb2)),
                    wp.min(da0 * da0 + ga0 * ga0, wp.min(da1 * da1 + ga1 * ga1, da2 * da2 + ga2 * ga2)),
                )
                if min_pt_sq > scr_f2:
                    if _edges_may_beat_f32(a0f, a1f, a2f, b0f, b1f, b2f, scr_f2) == wp.int32(0):
                        continue

            if pair_cnt[0] >= wp.int32(33_554_433):
                return
            slot = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_pairs:
                pair_out[slot] = wp.vec3i(p, tid, tb_idx)

    @wp.kernel
    def _tri_tri_fp64_pair_refine_kernel(
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pair_queue: wp.array(dtype=wp.vec3i),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Compact exact FP64 triangle-triangle distance over ONLY surviving candidate pairs."""
        idx = wp.tid()
        rec = pair_queue[idx]
        p = rec[0]
        tid_a = rec[1]
        tid_b = rec[2]

        base_b = p * wp.int32(3)
        ub_idx = base_b + wp.int32(1)
        ex_idx = base_b + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        zero_d = wp.float64(0.0)
        if best_d <= zero_d:
            return

        xb = p * wp.int32(8)
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = tris_a[tid_a]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
        tb = tris_b[tid_b]
        b0 = verts_b_f64[tb[0]]
        b1 = verts_b_f64[tb[1]]
        b2 = verts_b_f64[tb[2]]

        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        lo_b = wp.vec3d(
            wp.min(b0[0], wp.min(b1[0], b2[0])),
            wp.min(b0[1], wp.min(b1[1], b2[1])),
            wp.min(b0[2], wp.min(b1[2], b2[2])),
        )
        hi_b = wp.vec3d(
            wp.max(b0[0], wp.max(b1[0], b2[0])),
            wp.max(b0[1], wp.max(b1[1], b2[1])),
            wp.max(b0[2], wp.max(b1[2], b2[2])),
        )
        tol_ov = wp.float64(1.0e-12)
        best_d2 = best_d * best_d
        if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov:
            return

        ov = wp.int32(1)
        if (
            hi_a[0] < lo_b[0] - tol_ov
            or hi_b[0] < lo_a[0] - tol_ov
            or hi_a[1] < lo_b[1] - tol_ov
            or hi_b[1] < lo_a[1] - tol_ov
            or hi_a[2] < lo_b[2] - tol_ov
            or hi_b[2] < lo_a[2] - tol_ov
        ):
            ov = wp.int32(0)

        d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
        if d2 < best_d2:
            d_val = wp.sqrt(wp.max(zero_d, d2))
            if d_val < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_val)
            if d_val < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_val)

    @wp.kernel
    def _penetration_ray_screen_emit_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        orig_src_f64: wp.vec3d,
        n_pts_src: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lo_f64: wp.vec3d,
        dst_hi_f64: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        max_cands: wp.int32,
        cand_cnt: wp.array(dtype=wp.int32),
        cand_out: wp.array(dtype=wp.vec3i),
        cand_t_ub_out: wp.array(dtype=wp.float32),
    ) -> None:
        """High-occupancy 2-ray first-hit penetration filter (ZERO winding/closest-point in this kernel!)."""
        gid = wp.tid()
        sub = gid // n_pts_src
        tid = gid - sub * n_pts_src
        p = pose_ids[sub]

        p_src = pts_src_f64[tid]
        p_rel_src = p_src - orig_src_f64
        p_af = wp.vec3f(
            wp.float32(p_rel_src[0]), wp.float32(p_rel_src[1]), wp.float32(p_rel_src[2])
        )
        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf_approx = _xform_pt_f32(rf0, rf1, rf2, tf_rel, p_af)

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf_approx[0] <= dst_lof[0] - box_pad_f
            or pf_approx[0] >= dst_hif[0] + box_pad_f
            or pf_approx[1] <= dst_lof[1] - box_pad_f
            or pf_approx[1] >= dst_hif[1] + box_pad_f
            or pf_approx[2] <= dst_lof[2] - box_pad_f
            or pf_approx[2] >= dst_hif[2] + box_pad_f
        ):
            return

        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, p_src)

        box_eps = wp.float64(1.0e-7)
        if (
            p_dst[0] <= dst_lo_f64[0] + box_eps
            or p_dst[0] >= dst_hi_f64[0] - box_eps
            or p_dst[1] <= dst_lo_f64[1] + box_eps
            or p_dst[1] >= dst_hi_f64[1] - box_eps
            or p_dst[2] <= dst_lo_f64[2] + box_eps
            or p_dst[2] >= dst_hi_f64[2] - box_eps
        ):
            return

        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        # Ray 1: skewed shortest-axis direction
        rq1 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_1, max_pen_r)
        if not rq1.result:
            return
        t_ub = rq1.t
        tb1 = tris_dst[rq1.face]
        v0f = points_dst_f32[tb1[0]]
        v1f = points_dst_f32[tb1[1]]
        v2f = points_dst_f32[tb1[2]]
        n1 = wp.cross(v1f - v0f, v2f - v0f)
        n1_len = wp.sqrt(wp.dot(n1, n1))
        d1_dot = wp.dot(ray_dir_1, n1)
        clean_hit1 = (
            n1_len > wp.float32(1.0e-12)
            and rq1.t > ray_near_eps_f
            and rq1.u > wp.float32(1.0e-3)
            and rq1.v > wp.float32(1.0e-3)
            and (rq1.u + rq1.v) < wp.float32(0.999)
        )
        if clean_hit1 and d1_dot < wp.float32(-1.0e-3) * n1_len:
            return

        clean_inside = wp.int32(0)
        if clean_hit1 and d1_dot > wp.float32(1.0e-2) * n1_len:
            clean_inside = wp.int32(1)
        else:
            # Ray 1 was grazing / edge-hit / near-surface -> test independent Ray 2 before emitting!
            rq2 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_2, max_pen_r)
            if not rq2.result:
                return
            t_ub = wp.min(t_ub, rq2.t)
            tb2 = tris_dst[rq2.face]
            u0f = points_dst_f32[tb2[0]]
            u1f = points_dst_f32[tb2[1]]
            u2f = points_dst_f32[tb2[2]]
            n2 = wp.cross(u1f - u0f, u2f - u0f)
            n2_len = wp.sqrt(wp.dot(n2, n2))
            d2_dot = wp.dot(ray_dir_2, n2)
            clean_hit2 = (
                n2_len > wp.float32(1.0e-12)
                and rq2.t > ray_near_eps_f
                and rq2.u > wp.float32(1.0e-3)
                and rq2.v > wp.float32(1.0e-3)
                and (rq2.u + rq2.v) < wp.float32(0.999)
            )
            if clean_hit2 and d2_dot < wp.float32(-1.0e-3) * n2_len:
                return
            if clean_hit2 and d2_dot > wp.float32(1.0e-2) * n2_len:
                clean_inside = wp.int32(2)

        if cand_cnt[0] >= wp.int32(16_777_217):
            return
        slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_cands:
            cand_out[slot] = wp.vec3i(p, tid, clean_inside)
            cand_t_ub_out[slot] = t_ub

    @wp.func
    def _pen_sdf_voxel_sign_f32(
        mesh_id: wp.uint64,
        q: wp.vec3f,
        cp: wp.vec3f,
        d: wp.float32,
        pq_face: wp.int32,
        pq_u: wp.float32,
        pq_v: wp.float32,
        tri_n: wp.array(dtype=wp.vec3f),
        safe_eps: wp.float32,
    ) -> wp.float32:
        if (
            pq_u > wp.float32(2.0e-3)
            and pq_v > wp.float32(2.0e-3)
            and (pq_u + pq_v) < wp.float32(0.998)
            and d > safe_eps
        ):
            nf = tri_n[pq_face]
            if wp.dot(nf, nf) > wp.float32(0.5):
                hn = wp.dot(q - cp, nf)
                if wp.abs(hn) > wp.float32(0.995) * d:
                    return wp.float32(1.0) if hn > wp.float32(0.0) else wp.float32(-1.0)
        pdir1 = wp.vec3f(wp.float32(0.97864193), wp.float32(0.11318034), wp.float32(0.17182818))
        pdir2 = wp.vec3f(wp.float32(-0.41318034), wp.float32(0.70824829), wp.float32(-0.57182818))
        v1 = wp.mesh_query_ray_count_intersections(mesh_id, q, pdir1) & wp.int32(1)
        v2 = wp.mesh_query_ray_count_intersections(mesh_id, q, pdir2) & wp.int32(1)
        if v1 == v2:
            return wp.float32(-1.0) if v1 != wp.int32(0) else wp.float32(1.0)
        pdir3 = wp.vec3f(wp.float32(0.23171941), wp.float32(-0.61942817), wp.float32(0.74986213))
        v3 = wp.mesh_query_ray_count_intersections(mesh_id, q, pdir3) & wp.int32(1)
        return wp.float32(-1.0) if v3 != wp.int32(0) else wp.float32(1.0)

    @wp.func
    def _pen_sdf_check_cell_f32(
        pf: wp.vec3f,
        ix: wp.int32,
        iy: wp.int32,
        iz: wp.int32,
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_pad: wp.float32,
        cur_max_f: wp.float32,
    ) -> wp.float32:
        """Return -2.0 (killed outside or shallow-inside), >0.0 (proven inside t_ub), or 0.0 (undecided)."""
        s = sdf_val[(iz * sdf_n + iy) * sdf_n + ix]
        cx = sdf_lo[0] + (wp.float32(ix) + wp.float32(0.5)) * sdf_h[0]
        cy = sdf_lo[1] + (wp.float32(iy) + wp.float32(0.5)) * sdf_h[1]
        cz = sdf_lo[2] + (wp.float32(iz) + wp.float32(0.5)) * sdf_h[2]
        dx = pf[0] - cx
        dy = pf[1] - cy
        dz = pf[2] - cz
        d_c = wp.sqrt(dx * dx + dy * dy + dz * dz)
        if s > d_c + sdf_pad:
            return wp.float32(-2.0)
        if s <= wp.float32(0.0):
            depth_ub = (-s) + d_c + sdf_pad
            if depth_ub <= cur_max_f:
                return wp.float32(-2.0)
            if s < -(d_c + sdf_pad):
                return depth_ub
        return wp.float32(0.0)

    @wp.func
    def _pen_sdf_point_probe_f32(
        pf: wp.vec3f,
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
        sdf_pad: wp.float32,
        cur_max_f: wp.float32,
    ) -> wp.float32:
        """Exact 1-Lipschitz home + 6-neighbor + gradient-guided empty-ball SDF oracle."""
        fx = (pf[0] - sdf_lo[0]) * sdf_inv_h[0]
        fy = (pf[1] - sdf_lo[1]) * sdf_inv_h[1]
        fz = (pf[2] - sdf_lo[2]) * sdf_inv_h[2]
        ix = wp.int32(wp.floor(fx))
        iy = wp.int32(wp.floor(fy))
        iz = wp.int32(wp.floor(fz))
        if ix < wp.int32(0) or ix >= sdf_n or iy < wp.int32(0) or iy >= sdf_n or iz < wp.int32(0) or iz >= sdf_n:
            return wp.float32(0.0)

        r0 = _pen_sdf_check_cell_f32(pf, ix, iy, iz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r0 != wp.float32(0.0):
            return r0

        nm1 = sdf_n - wp.int32(1)
        ix_m = wp.max(wp.int32(0), ix - wp.int32(1))
        ix_p = wp.min(nm1, ix + wp.int32(1))
        iy_m = wp.max(wp.int32(0), iy - wp.int32(1))
        iy_p = wp.min(nm1, iy + wp.int32(1))
        iz_m = wp.max(wp.int32(0), iz - wp.int32(1))
        iz_p = wp.min(nm1, iz + wp.int32(1))

        r = _pen_sdf_check_cell_f32(pf, ix_p, iy, iz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r
        r = _pen_sdf_check_cell_f32(pf, ix_m, iy, iz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r
        r = _pen_sdf_check_cell_f32(pf, ix, iy_p, iz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r
        r = _pen_sdf_check_cell_f32(pf, ix, iy_m, iz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r
        r = _pen_sdf_check_cell_f32(pf, ix, iy, iz_p, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r
        r = _pen_sdf_check_cell_f32(pf, ix, iy, iz_m, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
        if r != wp.float32(0.0):
            return r

        s_px = sdf_val[(iz * sdf_n + iy) * sdf_n + ix_p]
        s_mx = sdf_val[(iz * sdf_n + iy) * sdf_n + ix_m]
        s_py = sdf_val[(iz * sdf_n + iy_p) * sdf_n + ix]
        s_my = sdf_val[(iz * sdf_n + iy_m) * sdf_n + ix]
        s_pz = sdf_val[(iz_p * sdf_n + iy) * sdf_n + ix]
        s_mz = sdf_val[(iz_m * sdf_n + iy) * sdf_n + ix]
        gx = (s_px - s_mx) * sdf_inv_h[0]
        gy = (s_py - s_my) * sdf_inv_h[1]
        gz = (s_pz - s_mz) * sdf_inv_h[2]
        gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
        if gn > wp.float32(1.0e-6):
            inv_gn = wp.float32(1.0) / gn
            nx_g = gx * inv_gn
            ny_g = gy * inv_gn
            nz_g = gz * inv_gn
            # +2 / -2 / +4 gradient-guided empty-ball steps (shrinks conservative shell as 1/L)
            qx = wp.clamp(ix + wp.int32(wp.round(wp.float32(2.0) * nx_g)), wp.int32(0), nm1)
            qy = wp.clamp(iy + wp.int32(wp.round(wp.float32(2.0) * ny_g)), wp.int32(0), nm1)
            qz = wp.clamp(iz + wp.int32(wp.round(wp.float32(2.0) * nz_g)), wp.int32(0), nm1)
            r = _pen_sdf_check_cell_f32(pf, qx, qy, qz, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
            if r != wp.float32(0.0):
                return r
            qx2 = wp.clamp(ix - wp.int32(wp.round(wp.float32(2.0) * nx_g)), wp.int32(0), nm1)
            qy2 = wp.clamp(iy - wp.int32(wp.round(wp.float32(2.0) * ny_g)), wp.int32(0), nm1)
            qz2 = wp.clamp(iz - wp.int32(wp.round(wp.float32(2.0) * nz_g)), wp.int32(0), nm1)
            r = _pen_sdf_check_cell_f32(pf, qx2, qy2, qz2, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
            if r != wp.float32(0.0):
                return r
            qx4 = wp.clamp(ix + wp.int32(wp.round(wp.float32(4.0) * nx_g)), wp.int32(0), nm1)
            qy4 = wp.clamp(iy + wp.int32(wp.round(wp.float32(4.0) * ny_g)), wp.int32(0), nm1)
            qz4 = wp.clamp(iz + wp.int32(wp.round(wp.float32(4.0) * nz_g)), wp.int32(0), nm1)
            r = _pen_sdf_check_cell_f32(pf, qx4, qy4, qz4, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_pad, cur_max_f)
            if r != wp.float32(0.0):
                return r
        return wp.float32(0.0)

    @wp.func
    def _pen_sdf_cluster_probe_f32(
        c_b: wp.vec3f,
        r_half: wp.float32,
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
        sdf_pad: wp.float32,
        cur_max_f: wp.float32,
    ) -> wp.int32:
        """Return 0 (killed outside/shallow-inside), 2 (strictly deep-inside keep), or 1 (undecided)."""
        ix = wp.int32(wp.floor((c_b[0] - sdf_lo[0]) * sdf_inv_h[0]))
        iy = wp.int32(wp.floor((c_b[1] - sdf_lo[1]) * sdf_inv_h[1]))
        iz = wp.int32(wp.floor((c_b[2] - sdf_lo[2]) * sdf_inv_h[2]))
        if ix < wp.int32(0) or ix >= sdf_n or iy < wp.int32(0) or iy >= sdf_n or iz < wp.int32(0) or iz >= sdf_n:
            return wp.int32(1)
        s = sdf_val[(iz * sdf_n + iy) * sdf_n + ix]
        cx = sdf_lo[0] + (wp.float32(ix) + wp.float32(0.5)) * sdf_h[0]
        cy = sdf_lo[1] + (wp.float32(iy) + wp.float32(0.5)) * sdf_h[1]
        cz = sdf_lo[2] + (wp.float32(iz) + wp.float32(0.5)) * sdf_h[2]
        dx = c_b[0] - cx
        dy = c_b[1] - cy
        dz = c_b[2] - cz
        rad_tot = r_half + wp.sqrt(dx * dx + dy * dy + dz * dz) + sdf_pad
        if s > rad_tot:
            return wp.int32(0)
        if s <= wp.float32(0.0):
            if (-s) + rad_tot <= cur_max_f:
                return wp.int32(0)
            if s < -rad_tot:
                return wp.int32(2)
        return wp.int32(1)

    @wp.kernel(enable_backward=False)
    def _build_pen_sdf_coarse_f32_kernel(
        mesh_id: wp.uint64,
        points_f32: wp.array(dtype=wp.vec3f),
        tris_i32: wp.array(dtype=wp.vec3i),
        tri_n: wp.array(dtype=wp.vec3f),
        n_c: wp.int32,
        sdf_lo: wp.vec3f,
        h_coarse: wp.vec3f,
        max_r: wp.float32,
        safe_eps: wp.float32,
        out_coarse: wp.array(dtype=wp.float32),
    ) -> None:
        gid = wp.tid()
        iz = gid // (n_c * n_c)
        rem = gid - iz * (n_c * n_c)
        iy = rem // n_c
        ix = rem - iy * n_c
        q = wp.vec3f(
            sdf_lo[0] + (wp.float32(ix) + wp.float32(0.5)) * h_coarse[0],
            sdf_lo[1] + (wp.float32(iy) + wp.float32(0.5)) * h_coarse[1],
            sdf_lo[2] + (wp.float32(iz) + wp.float32(0.5)) * h_coarse[2],
        )
        pq = wp.mesh_query_point_no_sign(mesh_id, q, max_r)
        if not pq.result:
            out_coarse[gid] = wp.float32(0.0)
            return
        tb = tris_i32[pq.face]
        cp = (
            points_f32[tb[0]] * pq.u
            + points_f32[tb[1]] * pq.v
            + points_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
        )
        d = wp.length(q - cp)
        sgn = _pen_sdf_voxel_sign_f32(mesh_id, q, cp, d, pq.face, pq.u, pq.v, tri_n, safe_eps)
        out_coarse[gid] = sgn * d

    @wp.kernel(enable_backward=False)
    def _build_pen_sdf_fine_f32_kernel(
        mesh_id: wp.uint64,
        points_f32: wp.array(dtype=wp.vec3f),
        tris_i32: wp.array(dtype=wp.vec3i),
        tri_n: wp.array(dtype=wp.vec3f),
        coarse_sdf: wp.array(dtype=wp.float32),
        n_c: wp.int32,
        n_f: wp.int32,
        sdf_lo: wp.vec3f,
        h_fine: wp.vec3f,
        h_coarse: wp.vec3f,
        h_diag_fine: wp.float32,
        max_r: wp.float32,
        safe_eps: wp.float32,
        out_fine: wp.array(dtype=wp.float32),
    ) -> None:
        gid = wp.tid()
        iz = gid // (n_f * n_f)
        rem = gid - iz * (n_f * n_f)
        iy = rem // n_f
        ix = rem - iy * n_f
        qf = wp.vec3f(
            sdf_lo[0] + (wp.float32(ix) + wp.float32(0.5)) * h_fine[0],
            sdf_lo[1] + (wp.float32(iy) + wp.float32(0.5)) * h_fine[1],
            sdf_lo[2] + (wp.float32(iz) + wp.float32(0.5)) * h_fine[2],
        )
        cx = ix >> wp.int32(2)
        cy = iy >> wp.int32(2)
        cz = iz >> wp.int32(2)
        s_c = coarse_sdf[(cz * n_c + cy) * n_c + cx]
        qc = wp.vec3f(
            sdf_lo[0] + (wp.float32(cx) + wp.float32(0.5)) * h_coarse[0],
            sdf_lo[1] + (wp.float32(cy) + wp.float32(0.5)) * h_coarse[1],
            sdf_lo[2] + (wp.float32(cz) + wp.float32(0.5)) * h_coarse[2],
        )
        d_p = wp.length(qf - qc)

        # Far-outside zero-BVH skip: stores exact conservative positive lower bound <= sdf_true(qf)
        if s_c > d_p + h_diag_fine + safe_eps:
            out_fine[gid] = s_c - d_p - safe_eps
            return

        r_q = wp.min(max_r, wp.abs(s_c) + d_p + safe_eps + wp.float32(1.0e-3))
        pq = wp.mesh_query_point_no_sign(mesh_id, qf, r_q)
        if (not pq.result) and r_q < max_r:
            pq = wp.mesh_query_point_no_sign(mesh_id, qf, max_r)
        if not pq.result:
            out_fine[gid] = wp.float32(0.0)
            return
        tb = tris_i32[pq.face]
        cp = (
            points_f32[tb[0]] * pq.u
            + points_f32[tb[1]] * pq.v
            + points_f32[tb[2]] * (wp.float32(1.0) - pq.u - pq.v)
        )
        d = wp.length(qf - cp)
        if s_c < -(d_p + safe_eps):
            out_fine[gid] = -d
            return
        sgn = _pen_sdf_voxel_sign_f32(mesh_id, qf, cp, d, pq.face, pq.u, pq.v, tri_n, safe_eps)
        out_fine[gid] = sgn * d

    @wp.kernel(enable_backward=False)
    def _pen_coarse_seed_f64_kernel(
        coarse_fstart: wp.array(dtype=wp.int32),
        leaf_start: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        pts_src_f32: wp.array(dtype=wp.vec3f),
        pts_src_f64: wp.array(dtype=wp.vec3d),
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_dir_3: wp.vec3f,
        ray_near_eps_f: wp.float32,
        bvh_eps_d: wp.float64,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
    ) -> None:
        """Exact coarse-cluster representative lower-bound seed for out_max_pen (1 real point/cluster)."""
        gid = wp.tid()
        sub = gid // n_coarse
        cid = gid - sub * n_coarse
        p = pose_ids[sub]
        tid = leaf_start[coarse_fstart[cid]]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf_approx = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf_approx[0] <= dst_lof[0] - box_pad_f
            or pf_approx[0] >= dst_hif[0] + box_pad_f
            or pf_approx[1] <= dst_lof[1] - box_pad_f
            or pf_approx[1] >= dst_hif[1] + box_pad_f
            or pf_approx[2] <= dst_lof[2] - box_pad_f
            or pf_approx[2] >= dst_hif[2] + box_pad_f
        ):
            return

        sdf_t_ub = wp.float32(0.0)
        if sdf_n > wp.int32(0):
            cur_max_f = wp.float32(wp.max(surf_tol, out_max_pen[p]))
            sdf_pad = wp.float32(2.0) * box_pad_f + wp.float32(10.0) * wp.float32(bvh_eps_d) + wp.float32(5.0e-4)
            sr = _pen_sdf_point_probe_f32(pf_approx, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_inv_h, sdf_pad, cur_max_f)
            if sr < wp.float32(-1.0):
                return
            sdf_t_ub = sr

        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, pts_src_f64[tid])
        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        ub_pad = wp.float64(4.0) * bvh_eps_d + wp.float64(1.0e-4)
        t_min = max_pen_r
        if sdf_t_ub > wp.float32(0.0):
            # Proven strictly inside by exact SDF -> skip all 6 rays!
            t_min = wp.min(max_pen_r, sdf_t_ub)
        else:
            n_in_clean = wp.int32(0)
            for k in range(6):
                rdir = ray_dir_1
                if k == 1:
                    rdir = -ray_dir_1
                elif k == 2:
                    rdir = ray_dir_2
                elif k == 3:
                    rdir = -ray_dir_2
                elif k == 4:
                    rdir = ray_dir_3
                elif k == 5:
                    rdir = -ray_dir_3
                rq = wp.mesh_query_ray(mesh_dst_id, pf, rdir, max_pen_r)
                if not rq.result:
                    return
                if rq.t < t_min:
                    t_min = rq.t
                    if wp.float64(t_min) * wp.float64(1.0001) + ub_pad <= wp.max(surf_tol, out_max_pen[p]):
                        return
                nr = tri_n_dst[rq.face]
                clean_hit = (
                    wp.dot(nr, nr) > wp.float32(0.5)
                    and rq.t > ray_near_eps_f
                    and rq.u > wp.float32(1.0e-3)
                    and rq.v > wp.float32(1.0e-3)
                    and (rq.u + rq.v) < wp.float32(0.999)
                )
                if clean_hit:
                    rdot = wp.dot(rdir, nr)
                    if rdot < wp.float32(-1.0e-2):
                        return
                    if rdot > wp.float32(1.0e-2):
                        n_in_clean = n_in_clean + wp.int32(1)
            if n_in_clean < wp.int32(3):
                return

        q_pad_f = wp.float32(4.0) * wp.float32(bvh_eps_d) + wp.float32(1.0e-4)
        q_rad = wp.min(max_pen_r, t_min * wp.float32(1.001) + q_pad_f)
        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
        if not pq.result and q_rad < max_pen_r:
            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_pen_r)
        if not pq.result:
            return
        tb = tris_dst[pq.face]
        d2 = _point_tri_dist_sq_f64(
            p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
        )
        d = wp.sqrt(wp.max(wp.float64(0.0), d2))
        if d > surf_tol and d > out_max_pen[p]:
            wp.atomic_max(out_max_pen, p, d)

    @wp.kernel(enable_backward=False)
    def _pen_coarse_cluster_screen_emit_kernel(
        coarse_center_f32: wp.array(dtype=wp.vec3f),
        coarse_half_f32: wp.array(dtype=wp.vec3f),
        coarse_fstart: wp.array(dtype=wp.int32),
        coarse_fcount: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        dst_eps_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_fine: wp.array(dtype=wp.vec2i),
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
    ) -> None:
        """Exact connected-cluster inside/outside + sphere-triangle-inequality kill certificate on coarse <=512-pt clusters."""
        gid = wp.tid()
        sub = gid // n_coarse
        cid = gid - sub * n_coarse
        p = pose_ids[sub]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = coarse_center_f32[cid]
        h_loc = coarse_half_f32[cid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            hi_c[0] <= dst_lof[0] - box_pad_f
            or lo_c[0] >= dst_hif[0] + box_pad_f
            or hi_c[1] <= dst_lof[1] - box_pad_f
            or lo_c[1] >= dst_hif[1] + box_pad_f
            or hi_c[2] <= dst_lof[2] - box_pad_f
            or lo_c[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))
        r_half = wp.sqrt(wp.dot(h_b, h_b))
        pad_s = box_pad_f + wp.float32(2.0e-4)
        kill_margin = r_half + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
        keep = wp.int32(0)
        if sdf_n > wp.int32(0):
            sdf_pad = wp.float32(2.0) * box_pad_f + wp.float32(10.0) * dst_eps_f + wp.float32(5.0e-4)
            cs = _pen_sdf_cluster_probe_f32(c_b, r_half, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_inv_h, sdf_pad, cur_max_f)
            if cs == wp.int32(0):
                return
            if cs == wp.int32(2):
                keep = wp.int32(1)
        if keep == wp.int32(0):
            if cur_max_f > kill_margin:
                if wp.mesh_query_point_no_sign(mesh_dst_id, c_b, cur_max_f - kill_margin).result:
                    return
            pad_v = wp.vec3f(pad_s, pad_s, pad_s)
            q = wp.mesh_query_aabb(mesh_dst_id, lo_c - pad_v, hi_c + pad_v)
            tb_idx = wp.int32(0)
            if wp.mesh_query_aabb_next(q, tb_idx):
                diag_box = wp.float32(2.0) * r_half + wp.float32(1.7320508) * pad_s + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
                if diag_box > cur_max_f:
                    keep = wp.int32(1)
            else:
                # Connected box does not intersect boundary of watertight dst:
                # every point in the box has the exact same inside/outside state as c_b.
                rq = wp.mesh_query_ray(mesh_dst_id, c_b, ray_dir_1, max_pen_r)
                if rq.result:
                    n1 = tri_n_dst[rq.face]
                    clean_out = (
                        wp.dot(n1, n1) > wp.float32(0.5)
                        and rq.t > ray_near_eps_f
                        and rq.u > wp.float32(1.0e-3)
                        and rq.v > wp.float32(1.0e-3)
                        and (rq.u + rq.v) < wp.float32(0.999)
                        and wp.dot(ray_dir_1, n1) < wp.float32(-1.0e-3)
                    )
                    if not clean_out and rq.t + kill_margin > cur_max_f:
                        keep = wp.int32(1)

        if keep != wp.int32(0):
            fs = coarse_fstart[cid]
            fc = coarse_fcount[cid]
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), fc)
            for j in range(fc):
                idx_j = slot + j
                if idx_j >= wp.int32(0) and idx_j < max_out:
                    out_fine[idx_j] = wp.vec2i(p, fs + j)

    @wp.kernel(enable_backward=False)
    def _pen_fine_cluster_screen_emit_kernel(
        cand_fine: wp.array(dtype=wp.vec2i),
        fine_center_f32: wp.array(dtype=wp.vec3f),
        fine_half_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        dst_eps_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_active: wp.array(dtype=wp.vec2i),
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
    ) -> None:
        """Exact connected-cluster inside/outside + sphere-triangle-inequality kill certificate on fine <=32-pt clusters."""
        gid = wp.tid()
        rec = cand_fine[gid]
        p = rec[0]
        fid = rec[1]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = fine_center_f32[fid]
        h_loc = fine_half_f32[fid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            hi_c[0] <= dst_lof[0] - box_pad_f
            or lo_c[0] >= dst_hif[0] + box_pad_f
            or hi_c[1] <= dst_lof[1] - box_pad_f
            or lo_c[1] >= dst_hif[1] + box_pad_f
            or hi_c[2] <= dst_lof[2] - box_pad_f
            or lo_c[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))
        r_half = wp.sqrt(wp.dot(h_b, h_b))
        pad_s = box_pad_f + wp.float32(2.0e-4)
        kill_margin = r_half + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
        keep = wp.int32(0)
        if sdf_n > wp.int32(0):
            sdf_pad = wp.float32(2.0) * box_pad_f + wp.float32(10.0) * dst_eps_f + wp.float32(5.0e-4)
            cs = _pen_sdf_cluster_probe_f32(c_b, r_half, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_inv_h, sdf_pad, cur_max_f)
            if cs == wp.int32(0):
                return
            if cs == wp.int32(2):
                keep = wp.int32(1)
        if keep == wp.int32(0):
            if cur_max_f > kill_margin:
                if wp.mesh_query_point_no_sign(mesh_dst_id, c_b, cur_max_f - kill_margin).result:
                    return
            pad_v = wp.vec3f(pad_s, pad_s, pad_s)
            q = wp.mesh_query_aabb(mesh_dst_id, lo_c - pad_v, hi_c + pad_v)
            tb_idx = wp.int32(0)
            if wp.mesh_query_aabb_next(q, tb_idx):
                diag_box = wp.float32(2.0) * r_half + wp.float32(1.7320508) * pad_s + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
                if diag_box > cur_max_f:
                    keep = wp.int32(1)
            else:
                rq = wp.mesh_query_ray(mesh_dst_id, c_b, ray_dir_1, max_pen_r)
                if rq.result:
                    n1 = tri_n_dst[rq.face]
                    clean_out = (
                        wp.dot(n1, n1) > wp.float32(0.5)
                        and rq.t > ray_near_eps_f
                        and rq.u > wp.float32(1.0e-3)
                        and rq.v > wp.float32(1.0e-3)
                        and (rq.u + rq.v) < wp.float32(0.999)
                        and wp.dot(ray_dir_1, n1) < wp.float32(-1.0e-3)
                    )
                    if not clean_out and rq.t + kill_margin > cur_max_f:
                        keep = wp.int32(1)

        if keep != wp.int32(0):
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_out:
                out_active[slot] = wp.vec2i(p, fid)

    @wp.kernel(enable_backward=False)
    def _penetration_ray_cluster_screen_emit_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        bvh_eps_d: wp.float64,
        max_cands: wp.int32,
        cand_cnt: wp.array(dtype=wp.int32),
        cand_out: wp.array(dtype=wp.vec3i),
        cand_t_ub_out: wp.array(dtype=wp.float32),
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
    ) -> None:
        """Pure-FP32 warp-coherent SDF + 2-ray + live max_pen prune filter over active <=32-pt clusters."""
        gid = wp.tid()
        widx = gid // wp.int32(32)
        lane = gid - widx * wp.int32(32)
        rec = active_fine[widx]
        p = rec[0]
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf[0] <= dst_lof[0] - box_pad_f
            or pf[0] >= dst_hif[0] + box_pad_f
            or pf[1] <= dst_lof[1] - box_pad_f
            or pf[1] >= dst_hif[1] + box_pad_f
            or pf[2] <= dst_lof[2] - box_pad_f
            or pf[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max = wp.max(surf_tol_d, out_max_pen[p])
        r_pt_kill = wp.float32(cur_max) - wp.float32(2.0) * box_pad_f - wp.float32(4.0) * wp.float32(bvh_eps_d) - wp.float32(1.0e-3)
        if sdf_n > wp.int32(0):
            sdf_pad = wp.float32(2.0) * box_pad_f + wp.float32(10.0) * wp.float32(bvh_eps_d) + wp.float32(5.0e-4)
            sr = _pen_sdf_point_probe_f32(pf, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_inv_h, sdf_pad, wp.float32(cur_max))
            if sr < wp.float32(-1.0):
                return
            if sr > wp.float32(0.0):
                # Still kill shallow inside points <= cur_max before emitting to FP64 confirm!
                if r_pt_kill > wp.float32(0.0):
                    if wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_pt_kill).result:
                        return
                if cand_cnt[0] >= wp.int32(16_777_217):
                    return
                slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
                if slot >= wp.int32(0) and slot < max_cands:
                    cand_out[slot] = wp.vec3i(p, tid, wp.int32(3))
                    cand_t_ub_out[slot] = wp.min(max_pen_r, sr)
                return

        # Localized exact sphere kill against live out_max_pen[p] BEFORE ray traversal!
        # Kills shallow inside AND nearby outside points in ~4 cuBQL AABB steps with zero raycasts.
        if r_pt_kill > wp.float32(0.0):
            if wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_pt_kill).result:
                return

        rq1 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_1, max_pen_r)
        if not rq1.result:
            return
        t_ub = rq1.t
        ub_pad = wp.float64(4.0) * bvh_eps_d + wp.float64(1.0e-4)
        if wp.float64(t_ub) * wp.float64(1.0001) + ub_pad <= cur_max:
            return
        n1 = tri_n_dst[rq1.face]
        has_n1 = wp.dot(n1, n1) > wp.float32(0.5)
        d1_dot = wp.dot(ray_dir_1, n1)
        clean_hit1 = (
            has_n1
            and rq1.t > ray_near_eps_f
            and rq1.u > wp.float32(1.0e-3)
            and rq1.v > wp.float32(1.0e-3)
            and (rq1.u + rq1.v) < wp.float32(0.999)
        )
        if clean_hit1 and d1_dot < wp.float32(-1.0e-3):
            return

        clean_inside = wp.int32(0)
        if clean_hit1 and d1_dot > wp.float32(1.0e-2):
            clean_inside = wp.int32(1)
        else:
            rq2 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_2, max_pen_r)
            if not rq2.result:
                return
            t_ub = wp.min(t_ub, rq2.t)
            if wp.float64(t_ub) * wp.float64(1.0001) + ub_pad <= cur_max:
                return
            n2 = tri_n_dst[rq2.face]
            has_n2 = wp.dot(n2, n2) > wp.float32(0.5)
            d2_dot = wp.dot(ray_dir_2, n2)
            clean_hit2 = (
                has_n2
                and rq2.t > ray_near_eps_f
                and rq2.u > wp.float32(1.0e-3)
                and rq2.v > wp.float32(1.0e-3)
                and (rq2.u + rq2.v) < wp.float32(0.999)
            )
            if clean_hit2 and d2_dot < wp.float32(-1.0e-3):
                return
            if clean_hit2 and d2_dot > wp.float32(1.0e-2):
                clean_inside = wp.int32(2)

        if cand_cnt[0] >= wp.int32(16_777_217):
            return
        slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_cands:
            cand_out[slot] = wp.vec3i(p, tid, clean_inside)
            cand_t_ub_out[slot] = t_ub

    @wp.kernel(enable_backward=False)
    def _penetration_sdf_filter_split_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        bvh_eps_d: wp.float64,
        sdf_val: wp.array(dtype=wp.float32),
        sdf_n: wp.int32,
        sdf_lo: wp.vec3f,
        sdf_h: wp.vec3f,
        sdf_inv_h: wp.vec3f,
        max_shell: wp.int32,
        shell_cnt: wp.array(dtype=wp.int32),
        shell_out: wp.array(dtype=wp.vec2i),
        shell_sr_out: wp.array(dtype=wp.float32),
    ) -> None:
        """Pass 1 (ZERO BVH, ~28 regs, peak SM occupancy): exact L2 SDF filter + compaction."""
        gid = wp.tid()
        widx = gid // wp.int32(32)
        lane = gid - widx * wp.int32(32)
        rec = active_fine[widx]
        p = rec[0]
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf[0] <= dst_lof[0] - box_pad_f
            or pf[0] >= dst_hif[0] + box_pad_f
            or pf[1] <= dst_lof[1] - box_pad_f
            or pf[1] >= dst_hif[1] + box_pad_f
            or pf[2] <= dst_lof[2] - box_pad_f
            or pf[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))
        sdf_pad = wp.float32(2.0) * box_pad_f + wp.float32(10.0) * wp.float32(bvh_eps_d) + wp.float32(5.0e-4)
        sr = _pen_sdf_point_probe_f32(pf, sdf_val, sdf_n, sdf_lo, sdf_h, sdf_inv_h, sdf_pad, cur_max_f)
        if sr < wp.float32(-1.0):
            return

        if shell_cnt[0] >= wp.int32(16_777_217):
            return
        slot = wp.atomic_add(shell_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_shell:
            shell_out[slot] = wp.vec2i(p, tid)
            shell_sr_out[slot] = sr

    @wp.kernel(enable_backward=False)
    def _penetration_shell_resolve_emit_kernel(
        shell_in: wp.array(dtype=wp.vec2i),
        shell_sr_in: wp.array(dtype=wp.float32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_near_eps_f: wp.float32,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        bvh_eps_d: wp.float64,
        max_cands: wp.int32,
        cand_cnt: wp.array(dtype=wp.int32),
        cand_out: wp.array(dtype=wp.vec3i),
        cand_t_ub_out: wp.array(dtype=wp.float32),
    ) -> None:
        """Pass 2 (100% full warps over compacted shell survivors): localized r_pt_kill + ray filter."""
        idx = wp.tid()
        rec = shell_in[idx]
        p = rec[0]
        tid = rec[1]
        sr = shell_sr_in[idx]

        cur_max = wp.max(surf_tol_d, out_max_pen[p])
        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if sr > wp.float32(0.0) and wp.float64(sr) <= cur_max:
            return

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        r_pt_kill = wp.float32(cur_max) - wp.float32(2.0) * box_pad_f - wp.float32(4.0) * wp.float32(bvh_eps_d) - wp.float32(1.0e-3)
        if r_pt_kill > wp.float32(0.0):
            if wp.mesh_query_point_no_sign(mesh_dst_id, pf, r_pt_kill).result:
                return

        if sr > wp.float32(0.0):
            # Proven strictly inside by exact SDF and survived r_pt_kill -> emit zero-ray clean_inside=3!
            if cand_cnt[0] >= wp.int32(16_777_217):
                return
            slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_cands:
                cand_out[slot] = wp.vec3i(p, tid, wp.int32(3))
                cand_t_ub_out[slot] = wp.min(max_pen_r, sr)
            return

        rq1 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_1, max_pen_r)
        if not rq1.result:
            return
        t_ub = rq1.t
        ub_pad = wp.float64(4.0) * bvh_eps_d + wp.float64(1.0e-4)
        if wp.float64(t_ub) * wp.float64(1.0001) + ub_pad <= cur_max:
            return
        n1 = tri_n_dst[rq1.face]
        has_n1 = wp.dot(n1, n1) > wp.float32(0.5)
        d1_dot = wp.dot(ray_dir_1, n1)
        clean_hit1 = (
            has_n1
            and rq1.t > ray_near_eps_f
            and rq1.u > wp.float32(1.0e-3)
            and rq1.v > wp.float32(1.0e-3)
            and (rq1.u + rq1.v) < wp.float32(0.999)
        )
        if clean_hit1 and d1_dot < wp.float32(-1.0e-3):
            return

        clean_inside = wp.int32(0)
        if clean_hit1 and d1_dot > wp.float32(1.0e-2):
            clean_inside = wp.int32(1)
        else:
            rq2 = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_2, max_pen_r)
            if not rq2.result:
                return
            t_ub = wp.min(t_ub, rq2.t)
            if wp.float64(t_ub) * wp.float64(1.0001) + ub_pad <= cur_max:
                return
            n2 = tri_n_dst[rq2.face]
            has_n2 = wp.dot(n2, n2) > wp.float32(0.5)
            d2_dot = wp.dot(ray_dir_2, n2)
            clean_hit2 = (
                has_n2
                and rq2.t > ray_near_eps_f
                and rq2.u > wp.float32(1.0e-3)
                and rq2.v > wp.float32(1.0e-3)
                and (rq2.u + rq2.v) < wp.float32(0.999)
            )
            if clean_hit2 and d2_dot < wp.float32(-1.0e-3):
                return
            if clean_hit2 and d2_dot > wp.float32(1.0e-2):
                clean_inside = wp.int32(2)

        if cand_cnt[0] >= wp.int32(16_777_217):
            return
        slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_cands:
            cand_out[slot] = wp.vec3i(p, tid, clean_inside)
            cand_t_ub_out[slot] = t_ub

    @wp.kernel(enable_backward=False)
    def _pen_open_coarse_seed_f64_kernel(
        coarse_fstart: wp.array(dtype=wp.int32),
        leaf_start: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        pts_src_f32: wp.array(dtype=wp.vec3f),
        pts_src_f64: wp.array(dtype=wp.vec3d),
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lo_f64: wp.vec3d,
        dst_hi_f64: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Exact open-shell coarse-cluster seed for out_max_pen (1 real point/coarse cluster)."""
        gid = wp.tid()
        sub = gid // n_coarse
        cid = gid - sub * n_coarse
        p = pose_ids[sub]
        tid = leaf_start[coarse_fstart[cid]]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf_approx = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf_approx[0] <= dst_lof[0] - box_pad_f
            or pf_approx[0] >= dst_hif[0] + box_pad_f
            or pf_approx[1] <= dst_lof[1] - box_pad_f
            or pf_approx[1] >= dst_hif[1] + box_pad_f
            or pf_approx[2] <= dst_lof[2] - box_pad_f
            or pf_approx[2] >= dst_hif[2] + box_pad_f
        ):
            return

        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, pts_src_f64[tid])

        box_eps = wp.float64(1.0e-7)
        if (
            p_dst[0] <= dst_lo_f64[0] + box_eps
            or p_dst[0] >= dst_hi_f64[0] - box_eps
            or p_dst[1] <= dst_lo_f64[1] + box_eps
            or p_dst[1] >= dst_hi_f64[1] - box_eps
            or p_dst[2] <= dst_lo_f64[2] + box_eps
            or p_dst[2] >= dst_hi_f64[2] - box_eps
        ):
            return

        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, max_pen_r)
        if not pq.result:
            return
        tb = tris_dst[pq.face]
        d2 = _point_tri_dist_sq_f64(
            p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
        )
        d = wp.sqrt(wp.max(wp.float64(0.0), d2))
        if d <= surf_tol or d <= out_max_pen[p]:
            return
        r_tight = wp.min(max_pen_r, wp.float32(d) * wp.float32(1.05) + wp.float32(1.0e-3))
        wq = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(0.5)
        )
        is_in = wp.int32(1) if (wq.result and wq.sign < wp.float32(0.0)) else wp.int32(0)
        if is_in == wp.int32(0):
            wq_neg = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(-0.5001)
            )
            if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                is_in = wp.int32(1)
        if is_in != wp.int32(0):
            wp.atomic_max(out_max_pen, p, d)

    @wp.func
    def _biot_savart_open_cluster_outside_f32(
        c_b: wp.vec3f,
        lo_c: wp.vec3f,
        hi_c: wp.vec3f,
        r_eff: wp.float32,
        pad_s: wp.float32,
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        bdry_lo: wp.array(dtype=wp.vec3f),
        bdry_hi: wp.array(dtype=wp.vec3f),
        bdry_len: wp.array(dtype=wp.float32),
        n_bdry: wp.int32,
        max_pen_r: wp.float32,
    ) -> wp.int32:
        """Exact Biot-Savart harmonic winding-number certificate: returns 1 iff |w(q)| < 0.5 on entire box."""
        if n_bdry < wp.int32(0):
            return wp.int32(0)

        # Check pure-register Biot-Savart variation bound FIRST (skips BVH query whenever dw_sum >= 0.36):
        # |w(q) - w(c_b)| <= sum_k L_k * r / (4*pi * D_k * (D_k - r))
        dw_sum = wp.float32(0.0)
        inv_4pi = wp.float32(0.07957747154594767)
        for b in range(n_bdry):
            lk = bdry_len[b]
            if lk <= wp.float32(0.0):
                continue
            d2 = _aabb_gap_sq_f32(c_b, c_b, bdry_lo[b], bdry_hi[b])
            dk = wp.sqrt(d2)
            if dk <= r_eff + wp.float32(1.0e-5):
                return wp.int32(0)
            dw_sum = dw_sum + (lk * r_eff * inv_4pi) / (dk * (dk - r_eff))
            if dw_sum >= wp.float32(0.36):
                return wp.int32(0)

        pad_v = wp.vec3f(pad_s, pad_s, pad_s)
        q = wp.mesh_query_aabb(mesh_dst_cubql_id, lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            return wp.int32(0)

        delta_w = dw_sum + wp.float32(0.06)
        wq_hi = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, c_b, max_pen_r, wp.float32(2.0), wp.float32(0.5) - delta_w
        )
        if not (wq_hi.result and wq_hi.sign > wp.float32(0.0)):
            return wp.int32(0)
        tb = tris_dst[wq_hi.face]
        qp = (
            points_dst_f32[tb[0]] * wq_hi.u
            + points_dst_f32[tb[1]] * wq_hi.v
            + points_dst_f32[tb[2]] * (wp.float32(1.0) - wq_hi.u - wq_hi.v)
        )
        r_tight = wp.min(max_pen_r, wp.length(c_b - qp) * wp.float32(1.05) + pad_s + wp.float32(1.0e-3))
        wq_lo = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, c_b, r_tight, wp.float32(2.0), wp.float32(-0.5) + delta_w
        )
        if wq_lo.result and wq_lo.sign < wp.float32(0.0):
            return wp.int32(1)
        return wp.int32(0)

    @wp.kernel(enable_backward=False)
    def _pen_open_coarse_aabb_emit_kernel(
        coarse_center_f32: wp.array(dtype=wp.vec3f),
        coarse_half_f32: wp.array(dtype=wp.vec3f),
        coarse_fstart: wp.array(dtype=wp.int32),
        coarse_fcount: wp.array(dtype=wp.int32),
        n_coarse: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        bdry_lo: wp.array(dtype=wp.vec3f),
        bdry_hi: wp.array(dtype=wp.vec3f),
        bdry_len: wp.array(dtype=wp.float32),
        n_bdry: wp.int32,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        dst_eps_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_fine: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Open-shell coarse cluster AABB + r_kill sphere + Biot-Savart harmonic winding cull."""
        gid = wp.tid()
        sub = gid // n_coarse
        cid = gid - sub * n_coarse
        p = pose_ids[sub]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = coarse_center_f32[cid]
        h_loc = coarse_half_f32[cid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            hi_c[0] <= dst_lof[0] - box_pad_f
            or lo_c[0] >= dst_hif[0] + box_pad_f
            or hi_c[1] <= dst_lof[1] - box_pad_f
            or lo_c[1] >= dst_hif[1] + box_pad_f
            or hi_c[2] <= dst_lof[2] - box_pad_f
            or lo_c[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))
        r_half = wp.sqrt(wp.dot(h_b, h_b))
        kill_margin = r_half + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
        if cur_max_f > kill_margin:
            if wp.mesh_query_point_no_sign(mesh_dst_cubql_id, c_b, cur_max_f - kill_margin).result:
                return

        if _biot_savart_open_cluster_outside_f32(
            c_b, lo_c, hi_c, kill_margin, box_pad_f + wp.float32(2.0) * dst_eps_f + wp.float32(2.0e-4),
            mesh_dst_cubql_id, mesh_dst_wn_id, points_dst_f32, tris_dst,
            bdry_lo, bdry_hi, bdry_len, n_bdry, max_pen_r,
        ) != wp.int32(0):
            return

        fs = coarse_fstart[cid]
        fc = coarse_fcount[cid]
        if out_cnt[0] >= wp.int32(1_000_000_000):
            return
        slot = wp.atomic_add(out_cnt, wp.int32(0), fc)
        for j in range(fc):
            idx_j = slot + j
            if idx_j >= wp.int32(0) and idx_j < max_out:
                out_fine[idx_j] = wp.vec2i(p, fs + j)

    @wp.kernel(enable_backward=False)
    def _pen_open_fine_screen_emit_kernel(
        cand_fine: wp.array(dtype=wp.vec2i),
        fine_center_f32: wp.array(dtype=wp.vec3f),
        fine_half_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        bdry_lo: wp.array(dtype=wp.vec3f),
        bdry_hi: wp.array(dtype=wp.vec3f),
        bdry_len: wp.array(dtype=wp.float32),
        n_bdry: wp.int32,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        dst_eps_f: wp.float32,
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_active: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Open-shell fine <=32-pt cluster AABB + r_kill sphere + Biot-Savart harmonic winding cull."""
        gid = wp.tid()
        rec = cand_fine[gid]
        p = rec[0]
        fid = rec[1]

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = fine_center_f32[fid]
        h_loc = fine_half_f32[fid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            hi_c[0] <= dst_lof[0] - box_pad_f
            or lo_c[0] >= dst_hif[0] + box_pad_f
            or hi_c[1] <= dst_lof[1] - box_pad_f
            or lo_c[1] >= dst_hif[1] + box_pad_f
            or hi_c[2] <= dst_lof[2] - box_pad_f
            or lo_c[2] >= dst_hif[2] + box_pad_f
        ):
            return

        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))
        r_half = wp.sqrt(wp.dot(h_b, h_b))
        kill_margin = r_half + wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
        if cur_max_f > kill_margin:
            if wp.mesh_query_point_no_sign(mesh_dst_cubql_id, c_b, cur_max_f - kill_margin).result:
                return

        if _biot_savart_open_cluster_outside_f32(
            c_b, lo_c, hi_c, kill_margin, box_pad_f + wp.float32(2.0) * dst_eps_f + wp.float32(2.0e-4),
            mesh_dst_cubql_id, mesh_dst_wn_id, points_dst_f32, tris_dst,
            bdry_lo, bdry_hi, bdry_len, n_bdry, max_pen_r,
        ) != wp.int32(0):
            return

        if out_cnt[0] >= wp.int32(1_000_000_000):
            return
        slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_out:
            out_active[slot] = wp.vec2i(p, fid)

    @wp.kernel(enable_backward=False)
    def _build_open_wn_grid_kernel(
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        bdry_lo: wp.array(dtype=wp.vec3f),
        bdry_hi: wp.array(dtype=wp.vec3f),
        bdry_len: wp.array(dtype=wp.float32),
        n_bdry: wp.int32,
        dst_lof: wp.vec3f,
        dx_f: wp.vec3f,
        res: wp.int32,
        pad_s: wp.float32,
        max_r: wp.float32,
        out_grid: wp.array(dtype=wp.float32),
    ) -> None:
        """Build exact conservative Biot-Savart harmonic winding-number voxel oracle for an open shell.

        Values written to ``out_grid[gid]``:
          - ``+1.0``: rigorously certified ``|w(q)| < 0.5`` on the entire padded voxel (OUTSIDE)
          - ``-d_ub < 0.0``: rigorously certified ``|w(q)| >= 0.5`` on the entire padded voxel (INSIDE),
            with ``d_ub`` a strict upper bound on ``dist(q, S)`` for every point in the voxel
          - ``0.0``: ambiguous (voxel intersects ``S`` or is close to open boundary ``∂S``)
        """
        gid = wp.tid()
        res2 = res * res
        iz = gid // res2
        rem = gid - iz * res2
        iy = rem // res
        ix = rem - iy * res

        h_cell = wp.float32(0.5) * dx_f
        c_ijk = wp.vec3f(
            dst_lof[0] + (wp.float32(ix) + wp.float32(0.5)) * dx_f[0],
            dst_lof[1] + (wp.float32(iy) + wp.float32(0.5)) * dx_f[1],
            dst_lof[2] + (wp.float32(iz) + wp.float32(0.5)) * dx_f[2],
        )
        r_cell = wp.length(h_cell) + pad_s

        # 1. Pure-register Biot-Savart variation bound over <=16 boundary buckets FIRST (skips BVH near ∂S!)
        dw_sum = wp.float32(0.0)
        inv_4pi = wp.float32(0.07957747154594767)
        for b in range(n_bdry):
            lk = bdry_len[b]
            if lk <= wp.float32(0.0):
                continue
            d2 = _aabb_gap_sq_f32(c_ijk, c_ijk, bdry_lo[b], bdry_hi[b])
            dk = wp.sqrt(d2)
            if dk <= r_cell + wp.float32(1.0e-5):
                out_grid[gid] = wp.float32(0.0)
                return
            dw_sum = dw_sum + (lk * r_cell * inv_4pi) / (dk * (dk - r_cell))
            if dw_sum >= wp.float32(0.36):
                out_grid[gid] = wp.float32(0.0)
                return

        # 2. Fast cuBQL AABB disjointness check on padded voxel cell
        pad_v = wp.vec3f(pad_s, pad_s, pad_s)
        q = wp.mesh_query_aabb(mesh_dst_cubql_id, c_ijk - h_cell - pad_v, c_ijk + h_cell + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            out_grid[gid] = wp.float32(0.0)
            return

        # 3. Exact harmonic winding interval certification at voxel center
        delta_w = dw_sum + wp.float32(0.06)
        wq_hi = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, c_ijk, max_r, wp.float32(2.0), wp.float32(0.5) - delta_w
        )
        if not wq_hi.result:
            out_grid[gid] = wp.float32(0.0)
            return
        tb = tris_dst[wq_hi.face]
        qp = (
            points_dst_f32[tb[0]] * wq_hi.u
            + points_dst_f32[tb[1]] * wq_hi.v
            + points_dst_f32[tb[2]] * (wp.float32(1.0) - wq_hi.u - wq_hi.v)
        )
        d_c = wp.length(c_ijk - qp)
        r_tight = wp.min(max_r, d_c * wp.float32(1.05) + pad_s + wp.float32(1.0e-3))

        if wq_hi.sign > wp.float32(0.0):
            # w(c_ijk) < 0.5 - delta_w: test outside (-0.5 + delta_w <= w) or inverted inside (w < -0.5001 - delta_w)
            wq_lo = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, c_ijk, r_tight, wp.float32(2.0), wp.float32(-0.5) + delta_w
            )
            if wq_lo.result and wq_lo.sign < wp.float32(0.0):
                out_grid[gid] = wp.float32(1.0)
                return
            wq_neg = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, c_ijk, r_tight, wp.float32(2.0), wp.float32(-0.5001) - delta_w
            )
            if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                out_grid[gid] = -(d_c + r_cell + pad_s + wp.float32(1.0e-3))
                return
        else:
            # w(c_ijk) >= 0.5 - delta_w: test certified positive inside (w >= 0.5 + delta_w)
            wq_pos = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, c_ijk, r_tight, wp.float32(2.0), wp.float32(0.5) + delta_w
            )
            if wq_pos.result and wq_pos.sign < wp.float32(0.0):
                out_grid[gid] = -(d_c + r_cell + pad_s + wp.float32(1.0e-3))
                return

        out_grid[gid] = wp.float32(0.0)

    @wp.kernel(enable_backward=False)
    def _pen_open_winding_screen_emit_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
        pts_src_f32: wp.array(dtype=wp.vec3f),
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        tris_dst: wp.array(dtype=wp.vec3i),
        wn_grid: wp.array(dtype=wp.float32),
        wn_res: wp.int32,
        wn_inv_dx: wp.vec3f,
        wn_pad_s: wp.float32,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        surf_tol_d: wp.float64,
        dst_eps_f: wp.float32,
        max_cands: wp.int32,
        cand_cnt: wp.array(dtype=wp.int32),
        cand_out: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Slim pure-FP32 Morton-coherent open-shell winding screen with L2 Biot-Savart voxel oracle + cuBQL r_pt_kill."""
        gid = wp.tid()
        widx = gid // wp.int32(32)
        lane = gid - widx * wp.int32(32)
        rec = active_fine[widx]
        p = rec[0]
        fid = rec[1]
        if lane >= leaf_count[fid]:
            return
        tid = leaf_start[fid] + lane

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pts_src_f32[tid])

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf[0] <= dst_lof[0] - box_pad_f
            or pf[0] >= dst_hif[0] + box_pad_f
            or pf[1] <= dst_lof[1] - box_pad_f
            or pf[1] >= dst_hif[1] + box_pad_f
            or pf[2] <= dst_lof[2] - box_pad_f
            or pf[2] >= dst_hif[2] + box_pad_f
        ):
            return

        ub_pad_f = wp.float32(2.0) * box_pad_f + wp.float32(4.0) * dst_eps_f + wp.float32(1.0e-3)
        cur_max_f = wp.float32(wp.max(surf_tol_d, out_max_pen[p]))

        # Stage O-3a: 1-load L2-cached exact Biot-Savart voxel oracle (kills >85% of outside/shallow points with ZERO BVH!)
        if (
            wn_res > wp.int32(0)
            and box_pad_f <= wn_pad_s
            and pf[0] >= dst_lof[0]
            and pf[0] <= dst_hif[0]
            and pf[1] >= dst_lof[1]
            and pf[1] <= dst_hif[1]
            and pf[2] >= dst_lof[2]
            and pf[2] <= dst_hif[2]
        ):
            rm1 = wn_res - wp.int32(1)
            ix = wp.clamp(wp.int32(wp.floor((pf[0] - dst_lof[0]) * wn_inv_dx[0])), wp.int32(0), rm1)
            iy = wp.clamp(wp.int32(wp.floor((pf[1] - dst_lof[1]) * wn_inv_dx[1])), wp.int32(0), rm1)
            iz = wp.clamp(wp.int32(wp.floor((pf[2] - dst_lof[2]) * wn_inv_dx[2])), wp.int32(0), rm1)
            gv = wn_grid[(iz * wn_res + iy) * wn_res + ix]
            if gv > wp.float32(0.0):
                return
            if gv < wp.float32(0.0):
                d_ub_v = -gv
                if d_ub_v + ub_pad_f <= cur_max_f:
                    return
                r_pt_kill_v = cur_max_f - ub_pad_f
                if r_pt_kill_v > wp.float32(0.0):
                    if wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, r_pt_kill_v).result:
                        return
                pq_v = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, wp.min(max_pen_r, d_ub_v + ub_pad_f))
                if pq_v.result:
                    tb_v = tris_dst[pq_v.face]
                    qp_v = (
                        points_dst_f32[tb_v[0]] * pq_v.u
                        + points_dst_f32[tb_v[1]] * pq_v.v
                        + points_dst_f32[tb_v[2]] * (wp.float32(1.0) - pq_v.u - pq_v.v)
                    )
                    if wp.length(pf - qp_v) + ub_pad_f <= cur_max_f:
                        return
                    if cand_cnt[0] >= wp.int32(16_777_217):
                        return
                    slot_v = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
                    if slot_v >= wp.int32(0) and slot_v < max_cands:
                        cand_out[slot_v] = wp.vec3i(p, tid, pq_v.face)
                    return

        # Fast cuBQL sphere kill against live out_max_pen[p] BEFORE expensive Barnes-Hut winding!
        r_pt_kill = cur_max_f - ub_pad_f
        if r_pt_kill > wp.float32(0.0):
            if wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, r_pt_kill).result:
                return

        wq = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, pf, max_pen_r, wp.float32(2.0), wp.float32(0.5)
        )
        if not wq.result:
            return
        tb = tris_dst[wq.face]
        qp = (
            points_dst_f32[tb[0]] * wq.u
            + points_dst_f32[tb[1]] * wq.v
            + points_dst_f32[tb[2]] * (wp.float32(1.0) - wq.u - wq.v)
        )
        d_f32 = wp.length(pf - qp)
        if d_f32 + ub_pad_f <= cur_max_f:
            return

        is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
        if is_in == wp.int32(0):
            r_tight = wp.min(max_pen_r, d_f32 * wp.float32(1.05) + ub_pad_f)
            wq_neg = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(-0.5001)
            )
            if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                is_in = wp.int32(1)
        if is_in == wp.int32(0):
            return

        if cand_cnt[0] >= wp.int32(16_777_217):
            return
        slot = wp.atomic_add(cand_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_cands:
            cand_out[slot] = wp.vec3i(p, tid, wq.face)

    @wp.kernel(enable_backward=False)
    def _pen_open_confirm_f64_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        cand_queue: wp.array(dtype=wp.vec3i),
        mesh_dst_cubql_id: wp.uint64,
        mesh_dst_wn_id: wp.uint64,
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lo_f64: wp.vec3d,
        dst_hi_f64: wp.vec3d,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Exact FP64 confirmation of inside open-shell winding candidates."""
        idx = wp.tid()
        rec = cand_queue[idx]
        p = rec[0]
        tid = rec[1]

        xb = p * wp.int32(8) + xform_slot_offset
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, pts_src_f64[tid])

        box_eps = wp.float64(1.0e-7)
        if (
            p_dst[0] <= dst_lo_f64[0] + box_eps
            or p_dst[0] >= dst_hi_f64[0] - box_eps
            or p_dst[1] <= dst_lo_f64[1] + box_eps
            or p_dst[1] >= dst_hi_f64[1] - box_eps
            or p_dst[2] <= dst_lo_f64[2] + box_eps
            or p_dst[2] >= dst_hi_f64[2] - box_eps
        ):
            return

        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_no_sign(mesh_dst_cubql_id, pf, max_pen_r)
        if not pq.result:
            return
        tb = tris_dst[pq.face]
        d2 = _point_tri_dist_sq_f64(
            p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
        )
        d = wp.sqrt(wp.max(wp.float64(0.0), d2))
        if d <= surf_tol or d <= out_max_pen[p]:
            return
        r_tight = wp.min(max_pen_r, wp.float32(d) * wp.float32(1.05) + wp.float32(1.0e-3))
        wq = wp.mesh_query_point_sign_winding_number(
            mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(0.5)
        )
        is_in = wp.int32(1) if (wq.result and wq.sign < wp.float32(0.0)) else wp.int32(0)
        if is_in == wp.int32(0):
            wq_neg = wp.mesh_query_point_sign_winding_number(
                mesh_dst_wn_id, pf, r_tight, wp.float32(2.0), wp.float32(-0.5001)
            )
            if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                is_in = wp.int32(1)
        if is_in != wp.int32(0):
            wp.atomic_max(out_max_pen, p, d)

    @wp.kernel(enable_backward=False)
    def _rep_penetration_fast_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        orig_src_f64: wp.vec3d,
        n_pts_src: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lo_f64: wp.vec3d,
        dst_hi_f64: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_dir_3: wp.vec3f,
        ray_near_eps_f: wp.float32,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Fast 6-ray outside reject + progressive closest-point for Wave B nested-containment check."""
        gid = wp.tid()
        sub = gid // n_pts_src
        tid = gid - sub * n_pts_src
        p = pose_ids[sub]

        p_src = pts_src_f64[tid]
        p_rel_src = p_src - orig_src_f64
        p_af = wp.vec3f(
            wp.float32(p_rel_src[0]), wp.float32(p_rel_src[1]), wp.float32(p_rel_src[2])
        )
        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf_approx = _xform_pt_f32(rf0, rf1, rf2, tf_rel, p_af)

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf_approx[0] <= dst_lof[0] - box_pad_f
            or pf_approx[0] >= dst_hif[0] + box_pad_f
            or pf_approx[1] <= dst_lof[1] - box_pad_f
            or pf_approx[1] >= dst_hif[1] + box_pad_f
            or pf_approx[2] <= dst_lof[2] - box_pad_f
            or pf_approx[2] >= dst_hif[2] + box_pad_f
        ):
            return

        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, p_src)

        box_eps = wp.float64(1.0e-7)
        if (
            p_dst[0] <= dst_lo_f64[0] + box_eps
            or p_dst[0] >= dst_hi_f64[0] - box_eps
            or p_dst[1] <= dst_lo_f64[1] + box_eps
            or p_dst[1] >= dst_hi_f64[1] - box_eps
            or p_dst[2] <= dst_lo_f64[2] + box_eps
            or p_dst[2] >= dst_hi_f64[2] - box_eps
        ):
            return

        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        n_in_clean = wp.int32(0)
        n_out_clean = wp.int32(0)
        n_miss = wp.int32(0)
        t_min = max_pen_r
        for k in range(6):
            rdir = ray_dir_1
            if k == 1:
                rdir = -ray_dir_1
            elif k == 2:
                rdir = ray_dir_2
            elif k == 3:
                rdir = -ray_dir_2
            elif k == 4:
                rdir = ray_dir_3
            elif k == 5:
                rdir = -ray_dir_3
            rq = wp.mesh_query_ray(mesh_dst_id, pf, rdir, max_pen_r)
            if not rq.result:
                n_miss = n_miss + wp.int32(1)
                if k == wp.int32(0):
                    return
                if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
                    return
                continue
            if rq.t < t_min:
                t_min = rq.t
            nr = tri_n_dst[rq.face]
            clean_hit = (
                wp.dot(nr, nr) > wp.float32(0.5)
                and rq.t > ray_near_eps_f
                and rq.u > wp.float32(1.0e-3)
                and rq.v > wp.float32(1.0e-3)
                and (rq.u + rq.v) < wp.float32(0.999)
            )
            if clean_hit:
                rdot = wp.dot(rdir, nr)
                if rdot < wp.float32(-1.0e-3):
                    n_out_clean = n_out_clean + wp.int32(1)
                    if k == wp.int32(0):
                        return
                    if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
                        return
                elif rdot > wp.float32(1.0e-2):
                    n_in_clean = n_in_clean + wp.int32(1)

        if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
            return

        q_rad = wp.min(max_pen_r, t_min * wp.float32(1.001) + box_pad_f + wp.float32(1.0e-4))
        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
        if not pq.result and q_rad < max_pen_r:
            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_pen_r)
            q_rad = max_pen_r
        if not pq.result:
            return
        tb = tris_dst[pq.face]
        d2 = _point_tri_dist_sq_f64(
            p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
        )
        d = wp.sqrt(wp.max(wp.float64(0.0), d2))
        if d <= surf_tol or d <= out_max_pen[p]:
            return
        if n_in_clean >= wp.int32(3) and n_out_clean == wp.int32(0) and n_miss == wp.int32(0):
            wp.atomic_max(out_max_pen, p, d)
            return
        wq = wp.mesh_query_point_sign_winding_number(
            mesh_dst_id, pf, q_rad, wp.float32(2.0), wp.float32(0.5)
        )
        if wq.result and wq.sign < wp.float32(0.0):
            wp.atomic_max(out_max_pen, p, d)

    @wp.kernel(enable_backward=False)
    def _penetration_confirm_f64_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        cand_queue: wp.array(dtype=wp.vec3i),
        cand_t_ub: wp.array(dtype=wp.float32),
        mesh_dst_id: wp.uint64,
        tri_n_dst: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        ray_dir_1: wp.vec3f,
        ray_dir_2: wp.vec3f,
        ray_dir_3: wp.vec3f,
        ray_near_eps_f: wp.float32,
        bvh_eps_d: wp.float64,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
        max_fb: wp.int32,
        fb_cnt: wp.array(dtype=wp.int32),
        fb_queue: wp.array(dtype=wp.vec2i),
        fb_dist: wp.array(dtype=wp.float64),
        fb_rad: wp.array(dtype=wp.float32),
    ) -> None:
        """Progressive-radius exact FP64 closest-point BEFORE 5-ray consensus + tiny winding fallback."""
        idx = wp.tid()
        rec = cand_queue[idx]
        p = rec[0]
        tid = rec[1]
        clean_inside = rec[2]
        t_min = cand_t_ub[idx]

        ub_pad = wp.float64(4.0) * bvh_eps_d + wp.float64(1.0e-4)
        cur_max = out_max_pen[p]
        if wp.float64(t_min) * wp.float64(1.0001) + ub_pad <= wp.max(surf_tol, cur_max):
            return

        xb = p * wp.int32(8) + xform_slot_offset
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, pts_src_f64[tid])
        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        # Fast shallow probe FIRST: dominates shallow points BEFORE 5 rays, while deep/outside points run 5-ray reject BEFORE large-radius BVH search!
        q_pad_f = wp.float32(4.0) * wp.float32(bvh_eps_d) + wp.float32(1.0e-4)
        q_rad = wp.min(max_pen_r, t_min * wp.float32(1.001) + q_pad_f)

        # Zero-ray fast path for points proven strictly inside by exact SDF (clean_inside == 3)
        if clean_inside == wp.int32(3):
            pq_s = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
            if (not pq_s.result) and q_rad < max_pen_r:
                pq_s = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_pen_r)
            if not pq_s.result:
                return
            tb_s = tris_dst[pq_s.face]
            d2_s = _point_tri_dist_sq_f64(
                p_dst, verts_dst_f64[tb_s[0]], verts_dst_f64[tb_s[1]], verts_dst_f64[tb_s[2]]
            )
            d_s = wp.sqrt(wp.max(wp.float64(0.0), d2_s))
            if d_s > surf_tol and d_s > out_max_pen[p]:
                wp.atomic_max(out_max_pen, p, d_s)
            return

        r1_p = wp.min(q_rad, wp.max(wp.float32(0.08), wp.float32(2.0) * wp.float32(cur_max) + q_pad_f))
        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r1_p)
        has_d = wp.int32(0)
        d = wp.float64(0.0)
        if pq.result:
            tb = tris_dst[pq.face]
            v0 = verts_dst_f64[tb[0]]
            v1 = verts_dst_f64[tb[1]]
            v2 = verts_dst_f64[tb[2]]
            d2 = _point_tri_dist_sq_f64(p_dst, v0, v1, v2)
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d <= surf_tol or d <= out_max_pen[p]:
                return
            has_d = wp.int32(1)
            # Exact FP64 Interior Closest-Face Sign Theorem:
            # If orthogonal projection onto closest face lies strictly inside all 3 edges by > safe_eps
            # and d > safe_eps, open ball B(p_dst, d - 4*bvh_eps) is empty of boundary -> sign(h_n) is exact!
            safe_eps = wp.max(wp.float64(1.0e-4), wp.float64(8.0) * bvh_eps_d)
            if d > safe_eps:
                e0 = v1 - v0
                e_ac = v2 - v0
                cr = wp.cross(e0, e_ac)
                dbl_a = wp.length(cr)
                if dbl_a > wp.float64(1.0e-24):
                    nf = cr * (wp.float64(1.0) / dbl_a)
                    h_n = wp.dot(p_dst - v0, nf)
                    p_proj = p_dst - nf * h_n
                    e1 = v2 - v1
                    e2 = v0 - v2
                    l0 = wp.length(e0)
                    l1 = wp.length(e1)
                    l2 = wp.length(e2)
                    if l0 > wp.float64(1.0e-18) and l1 > wp.float64(1.0e-18) and l2 > wp.float64(1.0e-18):
                        de0 = wp.dot(p_proj - v0, wp.cross(nf, e0)) / l0
                        de1 = wp.dot(p_proj - v1, wp.cross(nf, e1)) / l1
                        de2 = wp.dot(p_proj - v2, wp.cross(nf, e2)) / l2
                        if de0 > safe_eps and de1 > safe_eps and de2 > safe_eps:
                            if h_n > wp.float64(0.0):
                                return
                            wp.atomic_max(out_max_pen, p, d)
                            return

        n_in_clean = wp.int32(1) if clean_inside != wp.int32(0) else wp.int32(0)
        n_out_clean = wp.int32(0)
        n_miss = wp.int32(0)

        for k in range(5):
            if has_d != wp.int32(0) and d <= out_max_pen[p]:
                return
            if k == 1 and clean_inside != wp.int32(1):
                continue
            rdir = -ray_dir_1
            if k == 1:
                rdir = ray_dir_2
            elif k == 2:
                rdir = -ray_dir_2
            elif k == 3:
                rdir = ray_dir_3
            elif k == 4:
                rdir = -ray_dir_3

            rq = wp.mesh_query_ray(mesh_dst_id, pf, rdir, max_pen_r)
            if not rq.result:
                n_miss = n_miss + wp.int32(1)
                if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
                    return
                continue

            if rq.t < t_min:
                t_min = rq.t
                if has_d == wp.int32(0) and wp.float64(t_min) * wp.float64(1.0001) + ub_pad <= wp.max(surf_tol, out_max_pen[p]):
                    return

            nr = tri_n_dst[rq.face]
            clean_hit = (
                wp.dot(nr, nr) > wp.float32(0.5)
                and rq.t > ray_near_eps_f
                and rq.u > wp.float32(1.0e-3)
                and rq.v > wp.float32(1.0e-3)
                and (rq.u + rq.v) < wp.float32(0.999)
            )
            if clean_hit:
                rdot = wp.dot(rdir, nr)
                if rdot > wp.float32(1.0e-2):
                    n_in_clean = n_in_clean + wp.int32(1)
                elif rdot < wp.float32(-1.0e-2):
                    n_out_clean = n_out_clean + wp.int32(1)
                    if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
                        return

        if n_in_clean == wp.int32(0) and (n_out_clean + n_miss) >= wp.int32(2):
            return

        if has_d == wp.int32(0):
            q_rad2 = wp.min(max_pen_r, t_min * wp.float32(1.001) + q_pad_f)
            r2_p = wp.min(q_rad2, wp.max(wp.float32(1.0), r1_p * wp.float32(12.0)))
            pq2 = wp.mesh_query_point_no_sign(mesh_dst_id, pf, r2_p)
            used_r = r2_p
            if not pq2.result and used_r < q_rad2:
                pq2 = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad2)
                used_r = q_rad2
            if not pq2.result and used_r < max_pen_r:
                pq2 = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_pen_r)
            if not pq2.result:
                return
            tb2 = tris_dst[pq2.face]
            d2 = _point_tri_dist_sq_f64(
                p_dst, verts_dst_f64[tb2[0]], verts_dst_f64[tb2[1]], verts_dst_f64[tb2[2]]
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d <= surf_tol or d <= out_max_pen[p]:
                return

        if n_in_clean >= wp.int32(3) and n_out_clean == wp.int32(0) and n_miss == wp.int32(0):
            wp.atomic_max(out_max_pen, p, d)
            return

        if fb_cnt[0] >= wp.int32(1_000_000_000):
            return
        slot = wp.atomic_add(fb_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_fb:
            fb_queue[slot] = wp.vec2i(p, tid)
            fb_dist[slot] = d
            fb_rad[slot] = wp.min(max_pen_r, wp.float32(d) * wp.float32(1.01) + q_pad_f)

    @wp.kernel
    def _penetration_winding_fallback_f64_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        fb_queue: wp.array(dtype=wp.vec2i),
        fb_dist: wp.array(dtype=wp.float64),
        fb_rad: wp.array(dtype=wp.float32),
        mesh_dst_id: wp.uint64,
        origin_dst_f64: wp.vec3d,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Exact winding-number confirmation for ONLY ambiguous/grazing/disagreeing penetration candidates."""
        idx = wp.tid()
        rec = fb_queue[idx]
        p = rec[0]
        tid = rec[1]
        d = fb_dist[idx]
        if d <= out_max_pen[p]:
            return
        xb = p * wp.int32(8) + xform_slot_offset
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, pts_src_f64[tid])
        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        wq = wp.mesh_query_point_sign_winding_number(
            mesh_dst_id, pf, fb_rad[idx], wp.float32(2.0), wp.float32(0.5)
        )
        if wq.result and wq.sign < wp.float32(0.0):
            wp.atomic_max(out_max_pen, p, d)

    @wp.kernel
    def _init_pose_buffers_kernel(
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
        max_pen: wp.array(dtype=wp.float64),
        has_cross: wp.array(dtype=wp.int32),
        lb_init: wp.float64,
        ub_init: wp.float64,
    ) -> None:
        p = wp.tid()
        base = p * wp.int32(3)
        bounds_flat[base] = lb_init
        bounds_flat[base + wp.int32(1)] = ub_init
        bounds_flat[base + wp.int32(2)] = ub_init
        active_cnt[p] = wp.int32(0)
        max_pen[p] = wp.float64(0.0)
        has_cross[p] = wp.int32(0)

    @wp.kernel(enable_backward=False)
    def _vert_ub_poses_rigid_kernel(
        points_src_f32: wp.array(dtype=wp.vec3f),
        verts_src_f64: wp.array(dtype=wp.vec3d),
        n_verts_src: wp.int32,
        n_sample: wp.int32,
        mesh_dst_id: wp.uint64,
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        rad_cap_f32: wp.float32,
        skip_if_below: wp.float64,
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Zero-refit batched vertex upper-bound tightening in pure FP32 with exact FP64 updates."""
        gid = wp.tid()
        p = gid // n_sample
        sid = gid - p * n_sample
        ub_idx = p * wp.int32(3) + wp.int32(1)
        cur_ub = bounds_flat[ub_idx]
        if cur_ub <= wp.float64(1.0e-7) or cur_ub <= skip_if_below:
            return

        vid = sid
        if n_sample < n_verts_src:
            vid = wp.int32((wp.int64(sid) * wp.int64(n_verts_src)) // wp.int64(n_sample))

        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_src_f32[vid])

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f32 = pose_meta_f32[mb + wp.int32(1)]

        cur_ub_clamped = wp.min(cur_ub, wp.float64(max_q_f32))
        q_rad = wp.min(
            wp.min(max_q_f32, rad_cap_f32),
            wp.float32(cur_ub_clamped) * wp.float32(1.00002) + q_eps_f32,
        )
        if _aabb_gap_sq_f32(pf, pf, dst_lof, dst_hif) > q_rad * q_rad:
            return

        pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, q_rad)
        if pq.result:
            r0 = pose_xform_f64[xb]
            r1 = pose_xform_f64[xb + wp.int32(1)]
            r2 = pose_xform_f64[xb + wp.int32(2)]
            t_d = pose_xform_f64[xb + wp.int32(3)]
            p_dst = _xform_pt_f64(r0, r1, r2, t_d, verts_src_f64[vid])
            tb = tris_dst[pq.face]
            d2 = _point_tri_dist_sq_f64(
                p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d)

    @wp.kernel
    def _tri_bounds_poses_rigid_kernel(
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        n_tris_a: wp.int32,
        mesh_b_id: wp.uint64,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        tri_lb_out: wp.array(dtype=wp.float64),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Zero-refit Pass 1a centroid lower-bound kernel with dynamic cur_ub radius shrinking."""
        gid = wp.tid()
        p = gid // n_tris_a
        tid = gid - p * n_tris_a

        xb = p * wp.int32(8)
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = tris_a[tid]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3
        r0_2 = _dot3d(a0 - ca, a0 - ca)
        r1_2 = _dot3d(a1 - ca, a1 - ca)
        r2_2 = _dot3d(a2 - ca, a2 - ca)
        ra = wp.sqrt(wp.max(r0_2, wp.max(r1_2, r2_2)))

        lb_idx = p * wp.int32(3)
        ub_idx = lb_idx + wp.int32(1)
        cur_ub = bounds_flat[ub_idx]
        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f32 = pose_meta_f32[mb + wp.int32(1)]

        sr_d = wp.min(
            wp.float64(max_q_f32),
            (cur_ub + ra + wp.float64(2.0) * safe_eps_b + wp.float64(q_eps_f32)) * wp.float64(1.00002)
            + wp.float64(1.0e-4),
        )
        if _aabb_gap_sq_f64(ca, ca, b_lo, b_hi) > sr_d * sr_d:
            tri_lb_out[gid] = cur_ub + wp.float64(1.0)
            if cur_ub < bounds_flat[lb_idx]:
                wp.atomic_min(bounds_flat, lb_idx, cur_ub)
            return

        rel = ca - origin_b
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, wp.float32(sr_d))
        if pq.result:
            tb = tris_b[pq.face]
            d2 = _point_tri_dist_sq_f64(
                ca, verts_b_f64[tb[0]], verts_b_f64[tb[1]], verts_b_f64[tb[2]]
            )
            dc = wp.sqrt(wp.max(wp.float64(0.0), d2))
            lb = wp.max(wp.float64(0.0), dc - ra - safe_eps_b)
            tri_lb_out[gid] = lb
            if lb < bounds_flat[lb_idx]:
                wp.atomic_min(bounds_flat, lb_idx, lb)
            if dc < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, dc)
        else:
            tri_lb_out[gid] = cur_ub + wp.float64(1.0)
            if cur_ub < bounds_flat[lb_idx]:
                wp.atomic_min(bounds_flat, lb_idx, cur_ub)

    @wp.kernel
    def _tri_tri_exact_poses_rigid_kernel(
        points_a_f32: wp.array(dtype=wp.vec3f),
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        n_tris_a: wp.int32,
        use_tri_lb: wp.int32,
        tri_lb_a: wp.array(dtype=wp.float64),
        mesh_b_id: wp.uint64,
        points_b_f32: wp.array(dtype=wp.vec3f),
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        b_lof: wp.vec3f,
        b_hif: wp.vec3f,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        """Zero-refit tight-AABB FP32 broad-screen + exact FP64 escalation narrowphase."""
        gid = wp.tid()
        p = gid // n_tris_a
        tid = gid - p * n_tris_a

        base_b = p * wp.int32(3)
        ub_idx = base_b + wp.int32(1)
        ex_idx = base_b + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return
        if use_tri_lb != wp.int32(0):
            if tri_lb_a[gid] > best_d + wp.float64(1.0e-9):
                return

        xb = p * wp.int32(8)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = tris_a[tid]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, points_a_f32[ta[2]])
        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )

        mb = p * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]

        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_af, hi_af, b_lof, b_hif) > q_pad_f * q_pad_f:
            return

        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(mesh_b_id, lo_af - pad_v, hi_af + pad_v)
        tb_idx = wp.int32(0)

        zero_d = wp.float64(0.0)
        a0 = wp.vec3d(zero_d, zero_d, zero_d)
        a1 = wp.vec3d(zero_d, zero_d, zero_d)
        a2 = wp.vec3d(zero_d, zero_d, zero_d)
        lo_a = wp.vec3d(zero_d, zero_d, zero_d)
        hi_a = wp.vec3d(zero_d, zero_d, zero_d)
        loaded_a64 = wp.int32(0)
        counted = wp.int32(0)
        found_better = wp.int32(0)
        best_d2 = best_d * best_d
        tol_ov64 = wp.float64(1.0e-12)

        while wp.mesh_query_aabb_next(q, tb_idx):
            if counted == wp.int32(0):
                wp.atomic_add(active_cnt, p, wp.int32(1))
                counted = wp.int32(1)
            g_best = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
            if g_best <= zero_d:
                return
            if g_best < best_d:
                best_d = g_best
                best_d2 = best_d * best_d

            tb = tris_b[tb_idx]
            b0f = points_b_f32[tb[0]]
            b1f = points_b_f32[tb[1]]
            b2f = points_b_f32[tb[2]]
            lo_bf = wp.vec3f(
                wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
                wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
                wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
                wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
                wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
            )

            best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
            q_pad_cur = best_df * wp.float32(1.00002) + q_eps_f
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > q_pad_cur * q_pad_cur:
                continue

            ov_f = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - q_eps_f
                or hi_bf[0] < lo_af[0] - q_eps_f
                or hi_af[1] < lo_bf[1] - q_eps_f
                or hi_bf[1] < lo_af[1] - q_eps_f
                or hi_af[2] < lo_bf[2] - q_eps_f
                or hi_bf[2] < lo_af[2] - q_eps_f
            ):
                ov_f = wp.int32(0)

            d2_f = _tri_tri_dist_sq_f32_safe(a0f, a1f, a2f, b0f, b1f, b2f, ov_f)
            scr_f = best_df * wp.float32(1.00002) + wp.float32(2.0) * f32_margin
            if d2_f >= wp.float32(0.0) and d2_f > scr_f * scr_f:
                continue

            if loaded_a64 == wp.int32(0):
                r0 = pose_xform_f64[xb]
                r1 = pose_xform_f64[xb + wp.int32(1)]
                r2 = pose_xform_f64[xb + wp.int32(2)]
                t_d = pose_xform_f64[xb + wp.int32(3)]
                a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
                a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
                a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
                lo_a = wp.vec3d(
                    wp.min(a0[0], wp.min(a1[0], a2[0])),
                    wp.min(a0[1], wp.min(a1[1], a2[1])),
                    wp.min(a0[2], wp.min(a1[2], a2[2])),
                )
                hi_a = wp.vec3d(
                    wp.max(a0[0], wp.max(a1[0], a2[0])),
                    wp.max(a0[1], wp.max(a1[1], a2[1])),
                    wp.max(a0[2], wp.max(a1[2], a2[2])),
                )
                loaded_a64 = wp.int32(1)

            b0 = verts_b_f64[tb[0]]
            b1 = verts_b_f64[tb[1]]
            b2 = verts_b_f64[tb[2]]
            lo_b = wp.vec3d(
                wp.min(b0[0], wp.min(b1[0], b2[0])),
                wp.min(b0[1], wp.min(b1[1], b2[1])),
                wp.min(b0[2], wp.min(b1[2], b2[2])),
            )
            hi_b = wp.vec3d(
                wp.max(b0[0], wp.max(b1[0], b2[0])),
                wp.max(b0[1], wp.max(b1[1], b2[1])),
                wp.max(b0[2], wp.max(b1[2], b2[2])),
            )
            if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov64:
                continue

            ov64 = wp.int32(1)
            if (
                hi_a[0] < lo_b[0] - tol_ov64
                or hi_b[0] < lo_a[0] - tol_ov64
                or hi_a[1] < lo_b[1] - tol_ov64
                or hi_b[1] < lo_a[1] - tol_ov64
                or hi_a[2] < lo_b[2] - tol_ov64
                or hi_b[2] < lo_a[2] - tol_ov64
            ):
                ov64 = wp.int32(0)

            d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov64)
            if d2 < best_d2:
                best_d2 = d2
                best_d = wp.sqrt(wp.max(zero_d, d2))
                found_better = wp.int32(1)
                if best_d2 <= zero_d:
                    break

        if found_better != wp.int32(0):
            d_final = wp.sqrt(wp.max(zero_d, best_d2))
            if d_final < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_final)
            if d_final < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_final)

    @wp.kernel
    def _penetration_poses_rigid_kernel(
        pts_src_f64: wp.array(dtype=wp.vec3d),
        orig_src_f64: wp.vec3d,
        n_pts_src: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_dst_id: wp.uint64,
        points_dst_f32: wp.array(dtype=wp.vec3f),
        verts_dst_f64: wp.array(dtype=wp.vec3d),
        tris_dst: wp.array(dtype=wp.vec3i),
        origin_dst_f64: wp.vec3d,
        dst_lo_f64: wp.vec3d,
        dst_hi_f64: wp.vec3d,
        dst_lof: wp.vec3f,
        dst_hif: wp.vec3f,
        ray_dir_f: wp.vec3f,
        ray_near_eps_f: wp.float32,
        use_ray_fastpath: wp.int32,
        dst_pen_mode: wp.int32,
        surf_tol: wp.float64,
        max_pen_r: wp.float32,
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        xform_slot_offset: wp.int32,
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Zero-refit penetration depth: FP32 AABB reject -> exact FP64 -> 1-ray outside reject -> winding/parity confirm."""
        if dst_pen_mode == wp.int32(0):
            return
        gid = wp.tid()
        sub = gid // n_pts_src
        tid = gid - sub * n_pts_src
        p = pose_ids[sub]

        p_src = pts_src_f64[tid]
        p_rel_src = p_src - orig_src_f64
        p_af = wp.vec3f(
            wp.float32(p_rel_src[0]), wp.float32(p_rel_src[1]), wp.float32(p_rel_src[2])
        )
        xb = p * wp.int32(8) + xform_slot_offset
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf_approx = _xform_pt_f32(rf0, rf1, rf2, tf_rel, p_af)

        box_pad_f = pose_meta_f32[p * wp.int32(4) + wp.int32(1)]
        if (
            pf_approx[0] <= dst_lof[0] - box_pad_f
            or pf_approx[0] >= dst_hif[0] + box_pad_f
            or pf_approx[1] <= dst_lof[1] - box_pad_f
            or pf_approx[1] >= dst_hif[1] + box_pad_f
            or pf_approx[2] <= dst_lof[2] - box_pad_f
            or pf_approx[2] >= dst_hif[2] + box_pad_f
        ):
            return

        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]
        p_dst = _xform_pt_f64(r0, r1, r2, t_d, p_src)

        box_eps = wp.float64(1.0e-7)
        if (
            p_dst[0] <= dst_lo_f64[0] + box_eps
            or p_dst[0] >= dst_hi_f64[0] - box_eps
            or p_dst[1] <= dst_lo_f64[1] + box_eps
            or p_dst[1] >= dst_hi_f64[1] - box_eps
            or p_dst[2] <= dst_lo_f64[2] + box_eps
            or p_dst[2] >= dst_hi_f64[2] - box_eps
        ):
            return

        rel = p_dst - origin_dst_f64
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

        if use_ray_fastpath != wp.int32(0):
            rq = wp.mesh_query_ray(mesh_dst_id, pf, ray_dir_f, max_pen_r)
            if not rq.result:
                return
            tb_r = tris_dst[rq.face]
            v0f = points_dst_f32[tb_r[0]]
            v1f = points_dst_f32[tb_r[1]]
            v2f = points_dst_f32[tb_r[2]]
            n_f = wp.cross(v1f - v0f, v2f - v0f)
            n_len = wp.sqrt(wp.dot(n_f, n_f))
            if (
                n_len > wp.float32(1.0e-12)
                and wp.dot(ray_dir_f, n_f) < wp.float32(-1.0e-3) * n_len
                and rq.t > ray_near_eps_f
                and rq.u > wp.float32(1.0e-3)
                and rq.v > wp.float32(1.0e-3)
                and (rq.u + rq.v) < wp.float32(0.999)
            ):
                return

            pq = wp.mesh_query_point_no_sign(mesh_dst_id, pf, max_pen_r)
            if pq.result:
                tb = tris_dst[pq.face]
                d2 = _point_tri_dist_sq_f64(
                    p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
                )
                d = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d > surf_tol and d > out_max_pen[p]:
                    wq = wp.mesh_query_point_sign_winding_number(
                        mesh_dst_id, pf, max_pen_r, wp.float32(2.0), wp.float32(0.5)
                    )
                    if wq.result and wq.sign < wp.float32(0.0):
                        wp.atomic_max(out_max_pen, p, d)
        else:
            if dst_pen_mode == wp.int32(3):
                wq = wp.mesh_query_point_sign_winding_number(
                    mesh_dst_id, pf, max_pen_r, wp.float32(2.0), wp.float32(0.5)
                )
                if wq.result:
                    tb = tris_dst[wq.face]
                    d2 = _point_tri_dist_sq_f64(
                        p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
                    )
                    d = wp.sqrt(wp.max(wp.float64(0.0), d2))
                    if d > surf_tol and d > out_max_pen[p]:
                        is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
                        if is_in == wp.int32(0):
                            wq_neg = wp.mesh_query_point_sign_winding_number(
                                mesh_dst_id, pf, max_pen_r, wp.float32(2.0), wp.float32(-0.5001)
                            )
                            if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                                is_in = wp.int32(1)
                        if is_in != wp.int32(0):
                            wp.atomic_max(out_max_pen, p, d)
                return
            pq_s = wp.mesh_query_point_sign_parity(
                mesh_dst_id, pf, max_pen_r, wp.int32(3), wp.float32(1.0e-3)
            )
            if pq_s.result and pq_s.sign < wp.float32(0.0):
                tb = tris_dst[pq_s.face]
                d2 = _point_tri_dist_sq_f64(
                    p_dst, verts_dst_f64[tb[0]], verts_dst_f64[tb[1]], verts_dst_f64[tb[2]]
                )
                d = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d > surf_tol and d > out_max_pen[p]:
                    if dst_pen_mode == wp.int32(2):
                        wp.atomic_max(out_max_pen, p, d)
                    else:
                        wq = wp.mesh_query_point_sign_winding_number(
                            mesh_dst_id, pf, max_pen_r, wp.float32(2.0), wp.float32(0.5)
                        )
                        if wq.result and wq.sign < wp.float32(0.0):
                            wp.atomic_max(out_max_pen, p, d)

    @wp.kernel
    def _strict_interior_crossing_poses_rigid_kernel(
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        n_tris_a: wp.int32,
        pose_ids: wp.array(dtype=wp.int32),
        mesh_b_id: wp.uint64,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        safe_eps_b: wp.float64,
        plane_tol: wp.float64,
        max_dist_f32: wp.float32,
        sign_a: wp.float64,
        sign_b: wp.float64,
        dst_wt: wp.int32,
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        xform_offset: wp.int32,
        out_has_cross: wp.array(dtype=wp.int32),
    ) -> None:
        """Zero-refit batched strict transverse crossing & congruent same-side coplanar probe."""
        gid = wp.tid()
        sub = gid // n_tris_a
        tid = gid - sub * n_tris_a
        p = pose_ids[sub]
        if out_has_cross[p] != wp.int32(0):
            return

        xb = p * wp.int32(8) + xform_offset
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = tris_a[tid]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, verts_a_f64[ta[2]])
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        if _aabb_gap_sq_f64(lo_a, hi_a, b_lo, b_hi) > wp.float64(1.0e-12):
            return

        na_raw = _cross3d(a1 - a0, a2 - a0)
        na_len = wp.sqrt(_dot3d(na_raw, na_raw))
        na = (na_raw / na_len) * sign_a if na_len > wp.float64(1.0e-15) else wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        ca = (a0 + a1 + a2) * inv3

        pad = safe_eps_b + wp.float64(1.0e-4)
        q_lo_d = lo_a - origin_b - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - origin_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))
        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        ambig_sq = wp.max(wp.float64(1.0e-8), wp.float64(16.0) * safe_eps_b * safe_eps_b)
        n_def = wp.int32(0)
        def0 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        def1 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        while wp.mesh_query_aabb_next(q, tb_idx):
            if out_has_cross[p] != wp.int32(0):
                return
            tb = tris_b[tb_idx]
            b0 = verts_b_f64[tb[0]]
            b1 = verts_b_f64[tb[1]]
            b2 = verts_b_f64[tb[2]]
            c0 = _seg_strictly_pierces_tri_f64(a0, a1, b0, b1, b2, plane_tol)
            c1 = _seg_strictly_pierces_tri_f64(a1, a2, b0, b1, b2, plane_tol)
            c2 = _seg_strictly_pierces_tri_f64(a2, a0, b0, b1, b2, plane_tol)
            c3 = _seg_strictly_pierces_tri_f64(b0, b1, a0, a1, a2, plane_tol)
            c4 = _seg_strictly_pierces_tri_f64(b1, b2, a0, a1, a2, plane_tol)
            c5 = _seg_strictly_pierces_tri_f64(b2, b0, a0, a1, a2, plane_tol)
            if (
                c0 == wp.int32(2)
                or c1 == wp.int32(2)
                or c2 == wp.int32(2)
                or c3 == wp.int32(2)
                or c4 == wp.int32(2)
                or c5 == wp.int32(2)
                or _tri_tri_strict_cross_f64(a0, a1, a2, b0, b1, b2, plane_tol) != wp.int32(0)
            ):
                wp.atomic_max(out_has_cross, p, wp.int32(1))
                return
            if dst_wt == wp.int32(0):
                if (c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1)) and na_len > wp.float64(1.0e-15):
                    na_geom = na_raw / na_len
                    hit_s = _seg_plane_hit_f64(a0, a1, b0, b1, b2)
                    if c1 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a1, a2, b0, b1, b2)
                    elif c2 == wp.int32(1):
                        hit_s = _seg_plane_hit_f64(a2, a0, b0, b1, b2)
                    if _open_seam_straddle_f64(hit_s, na_geom, mesh_b_id, verts_b_f64, tris_b, origin_b, plane_tol) != wp.int32(0):
                        wp.atomic_max(out_has_cross, p, wp.int32(1))
                        return
                continue
            if c0 == wp.int32(1) or c1 == wp.int32(1) or c2 == wp.int32(1):
                q_w = _seg_pierce_hit_probe_f64(a0, a1, b0, b1, b2, na, ca, sign_b)
                if c1 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a1, a2, b0, b1, b2, na, ca, sign_b)
                elif c2 == wp.int32(1):
                    q_w = _seg_pierce_hit_probe_f64(a2, a0, b0, b1, b2, na, ca, sign_b)
                rel_w = q_w - origin_b
                pf_w = wp.vec3f(wp.float32(rel_w[0]), wp.float32(rel_w[1]), wp.float32(rel_w[2]))
                r_sw = wp.min(max_dist_f32, wp.float32(0.05))
                pq_w = wp.mesh_query_point_sign_parity(
                    mesh_b_id, pf_w, r_sw, wp.int32(3), wp.float32(1.0e-3)
                )
                if not pq_w.result and r_sw < max_dist_f32:
                    pq_w = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_w, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                    )
                w_tol_sq = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                if pq_w.result:
                    tf_w = tris_b[pq_w.face]
                    dw2 = _point_tri_dist_sq_f64(
                        q_w, verts_b_f64[tf_w[0]], verts_b_f64[tf_w[1]], verts_b_f64[tf_w[2]]
                    )
                    if dw2 > w_tol_sq:
                        if pq_w.sign < wp.float32(0.0):
                            wp.atomic_max(out_has_cross, p, wp.int32(1))
                            return
                        if dw2 < ambig_sq:
                            if n_def == wp.int32(0):
                                def0 = q_w
                                n_def = wp.int32(1)
                            elif n_def == wp.int32(1):
                                def1 = q_w
                                n_def = wp.int32(2)
            nb_raw = _cross3d(b1 - b0, b2 - b0)
            nb_len = wp.sqrt(_dot3d(nb_raw, nb_raw))
            if na_len > wp.float64(1.0e-15) and nb_len > wp.float64(1.0e-15):
                nb = (nb_raw / nb_len) * sign_b
                if _dot3d(na, nb) > wp.float64(0.999) and wp.abs(_dot3d(ca - b0, nb)) < wp.float64(1.0e-4):
                    p_in = ca - na * wp.float64(1.0e-3)
                    rel_in = p_in - origin_b
                    pf_in = wp.vec3f(wp.float32(rel_in[0]), wp.float32(rel_in[1]), wp.float32(rel_in[2]))
                    r_co = wp.min(max_dist_f32, wp.float32(0.5))
                    pq_in = wp.mesh_query_point_sign_parity(
                        mesh_b_id, pf_in, r_co, wp.int32(3), wp.float32(1.0e-3)
                    )
                    if not pq_in.result and r_co < max_dist_f32:
                        pq_in = wp.mesh_query_point_sign_parity(
                            mesh_b_id, pf_in, max_dist_f32, wp.int32(3), wp.float32(1.0e-3)
                        )
                    w_tol_sq2 = wp.max(plane_tol * plane_tol, wp.float64(1.0e-20))
                    if pq_in.result:
                        tf_in = tris_b[pq_in.face]
                        din2 = _point_tri_dist_sq_f64(
                            p_in, verts_b_f64[tf_in[0]], verts_b_f64[tf_in[1]], verts_b_f64[tf_in[2]]
                        )
                        if din2 > w_tol_sq2:
                            if pq_in.sign < wp.float32(0.0):
                                wp.atomic_max(out_has_cross, p, wp.int32(1))
                                return
                            if din2 < ambig_sq:
                                if n_def == wp.int32(0):
                                    def0 = p_in
                                    n_def = wp.int32(1)
                                elif n_def == wp.int32(1):
                                    def1 = p_in
                                    n_def = wp.int32(2)
        if n_def >= wp.int32(1) and out_has_cross[p] == wp.int32(0):
            if _point_inside_mesh_parity_f64(def0, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                wp.atomic_max(out_has_cross, p, wp.int32(1))
                return
            if n_def >= wp.int32(2) and out_has_cross[p] == wp.int32(0):
                if _point_inside_mesh_parity_f64(def1, mesh_b_id, verts_b_f64, tris_b, origin_b, b_lo, b_hi, pad) != wp.int32(0):
                    wp.atomic_max(out_has_cross, p, wp.int32(1))
                    return


    # ------------------------------------------------------------------
    # Group A: 100% GPU-native 3D Hilbert 2-level cluster builders
    # ------------------------------------------------------------------

    @wp.func
    def _split3_i32(v: wp.int32) -> wp.int32:
        x = v & wp.int32(0x3FF)
        x = (x | (x << wp.int32(16))) & wp.int32(0x030000FF)
        x = (x | (x << wp.int32(8))) & wp.int32(0x0300F00F)
        x = (x | (x << wp.int32(4))) & wp.int32(0x030C30C3)
        x = (x | (x << wp.int32(2))) & wp.int32(0x09249249)
        return x

    @wp.func
    def _hilbert3d_10bit_i32(x0_in: wp.int32, x1_in: wp.int32, x2_in: wp.int32) -> wp.int32:
        """Skilling 10-bit 3D Hilbert index in [0, 2^30 - 1] (bijective, L1-continuous)."""
        a = x0_in & wp.int32(0x3FF)
        b = x1_in & wp.int32(0x3FF)
        c = x2_in & wp.int32(0x3FF)
        q = wp.int32(512)
        while q > wp.int32(1):
            pm = q - wp.int32(1)
            if (a & q) != wp.int32(0):
                a = a ^ pm
            if (b & q) != wp.int32(0):
                a = a ^ pm
            else:
                t = (a ^ b) & pm
                a = a ^ t
                b = b ^ t
            if (c & q) != wp.int32(0):
                a = a ^ pm
            else:
                t = (a ^ c) & pm
                a = a ^ t
                c = c ^ t
            q = q >> wp.int32(1)
        b = b ^ a
        c = c ^ b
        t2 = wp.int32(0)
        q = wp.int32(512)
        while q > wp.int32(1):
            if (c & q) != wp.int32(0):
                t2 = t2 ^ (q - wp.int32(1))
            q = q >> wp.int32(1)
        a = a ^ t2
        b = b ^ t2
        c = c ^ t2
        return (_split3_i32(a) << wp.int32(2)) | (_split3_i32(b) << wp.int32(1)) | _split3_i32(c)

    @wp.kernel(enable_backward=False)
    def _tri_hilbert_keys_kernel(
        pts_f32: wp.array(dtype=wp.vec3f),
        tris_i32: wp.array(dtype=wp.vec3i),
        lo_f32: wp.vec3f,
        inv_span_f32: wp.vec3f,
        out_keys: wp.array(dtype=wp.int32),
        out_vals: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        t = tris_i32[tid]
        p0 = pts_f32[t[0]]
        p1 = pts_f32[t[1]]
        p2 = pts_f32[t[2]]
        cx = wp.float32(0.5) * (
            wp.min(p0[0], wp.min(p1[0], p2[0])) + wp.max(p0[0], wp.max(p1[0], p2[0]))
        )
        cy = wp.float32(0.5) * (
            wp.min(p0[1], wp.min(p1[1], p2[1])) + wp.max(p0[1], wp.max(p1[1], p2[1]))
        )
        cz = wp.float32(0.5) * (
            wp.min(p0[2], wp.min(p1[2], p2[2])) + wp.max(p0[2], wp.max(p1[2], p2[2]))
        )
        qx = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cx - lo_f32[0]) * inv_span_f32[0])))
        qy = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cy - lo_f32[1]) * inv_span_f32[1])))
        qz = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cz - lo_f32[2]) * inv_span_f32[2])))
        out_keys[tid] = _hilbert3d_10bit_i32(qx, qy, qz)
        out_vals[tid] = tid

    @wp.kernel(enable_backward=False)
    def _permute_tris_and_frames_f32_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris_in: wp.array(dtype=wp.vec3i),
        order_i32: wp.array(dtype=wp.int32),
        out_sorted_tris: wp.array(dtype=wp.vec3i),
        out_n_f32: wp.array(dtype=wp.vec3f),
        out_m_f32: wp.array(dtype=wp.vec3f),
    ) -> None:
        tid = wp.tid()
        t = tris_in[order_i32[tid]]
        out_sorted_tris[tid] = t
        v0 = verts_f64[t[0]]
        v1 = verts_f64[t[1]]
        v2 = verts_f64[t[2]]
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        l0 = wp.sqrt(_dot3d(e0, e0))
        l1 = wp.sqrt(_dot3d(e1, e1))
        l2 = wp.sqrt(_dot3d(e2, e2))
        n_raw = _cross3d(e0, v2 - v0)
        n_len = wp.sqrt(_dot3d(n_raw, n_raw))
        z = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        base_m = tid * wp.int32(3)
        if (
            n_len > wp.float64(1.0e-12)
            and l0 > wp.float64(1.0e-9)
            and l1 > wp.float64(1.0e-9)
            and l2 > wp.float64(1.0e-9)
        ):
            nu = n_raw / n_len
            m0 = _cross3d(e0, nu) / l0
            m1 = _cross3d(e1, nu) / l1
            m2 = _cross3d(e2, nu) / l2
            out_n_f32[tid] = wp.vec3f(wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2]))
            out_m_f32[base_m] = wp.vec3f(wp.float32(m0[0]), wp.float32(m0[1]), wp.float32(m0[2]))
            out_m_f32[base_m + wp.int32(1)] = wp.vec3f(
                wp.float32(m1[0]), wp.float32(m1[1]), wp.float32(m1[2])
            )
            out_m_f32[base_m + wp.int32(2)] = wp.vec3f(
                wp.float32(m2[0]), wp.float32(m2[1]), wp.float32(m2[2])
            )
        else:
            out_n_f32[tid] = z
            out_m_f32[base_m] = z
            out_m_f32[base_m + wp.int32(1)] = z
            out_m_f32[base_m + wp.int32(2)] = z

    @wp.kernel(enable_backward=False)
    def _build_tri_fine_clusters_kernel(
        pts_f32: wp.array(dtype=wp.vec3f),
        sorted_tris: wp.array(dtype=wp.vec3i),
        n_tris: wp.int32,
        leaf_size: wp.int32,
        pad_half: wp.float32,
        fine_center: wp.array(dtype=wp.vec3f),
        fine_half: wp.array(dtype=wp.vec3f),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
    ) -> None:
        fi = wp.tid()
        start = fi * leaf_size
        cnt = wp.min(leaf_size, n_tris - start)
        leaf_start[fi] = start
        leaf_count[fi] = cnt
        t0 = sorted_tris[start]
        p = pts_f32[t0[0]]
        lo_x = p[0]
        lo_y = p[1]
        lo_z = p[2]
        hi_x = p[0]
        hi_y = p[1]
        hi_z = p[2]
        for k in range(cnt):
            tk = sorted_tris[start + k]
            q0 = pts_f32[tk[0]]
            q1 = pts_f32[tk[1]]
            q2 = pts_f32[tk[2]]
            lo_x = wp.min(lo_x, wp.min(q0[0], wp.min(q1[0], q2[0])))
            lo_y = wp.min(lo_y, wp.min(q0[1], wp.min(q1[1], q2[1])))
            lo_z = wp.min(lo_z, wp.min(q0[2], wp.min(q1[2], q2[2])))
            hi_x = wp.max(hi_x, wp.max(q0[0], wp.max(q1[0], q2[0])))
            hi_y = wp.max(hi_y, wp.max(q0[1], wp.max(q1[1], q2[1])))
            hi_z = wp.max(hi_z, wp.max(q0[2], wp.max(q1[2], q2[2])))
        mx = wp.float32(0.5) * (lo_x + hi_x)
        my = wp.float32(0.5) * (lo_y + hi_y)
        mz = wp.float32(0.5) * (lo_z + hi_z)
        hx = wp.max(hi_x - mx, mx - lo_x) + pad_half
        hy = wp.max(hi_y - my, my - lo_y) + pad_half
        hz = wp.max(hi_z - mz, mz - lo_z) + pad_half
        fine_center[fi] = wp.vec3f(mx, my, mz)
        fine_half[fi] = wp.vec3f(hx, hy, hz)

    @wp.kernel(enable_backward=False)
    def _build_coarse_from_fine_clusters_kernel(
        fine_center: wp.array(dtype=wp.vec3f),
        fine_half: wp.array(dtype=wp.vec3f),
        n_fine: wp.int32,
        group_size: wp.int32,
        pad_half: wp.float32,
        coarse_center: wp.array(dtype=wp.vec3f),
        coarse_half: wp.array(dtype=wp.vec3f),
        coarse_fstart: wp.array(dtype=wp.int32),
        coarse_fcount: wp.array(dtype=wp.int32),
    ) -> None:
        ci = wp.tid()
        fstart = ci * group_size
        fcnt = wp.min(group_size, n_fine - fstart)
        coarse_fstart[ci] = fstart
        coarse_fcount[ci] = fcnt
        c0 = fine_center[fstart]
        h0 = fine_half[fstart]
        lo_x = c0[0] - h0[0]
        lo_y = c0[1] - h0[1]
        lo_z = c0[2] - h0[2]
        hi_x = c0[0] + h0[0]
        hi_y = c0[1] + h0[1]
        hi_z = c0[2] + h0[2]
        for k in range(wp.int32(1), fcnt):
            ck = fine_center[fstart + k]
            hk = fine_half[fstart + k]
            lo_x = wp.min(lo_x, ck[0] - hk[0])
            lo_y = wp.min(lo_y, ck[1] - hk[1])
            lo_z = wp.min(lo_z, ck[2] - hk[2])
            hi_x = wp.max(hi_x, ck[0] + hk[0])
            hi_y = wp.max(hi_y, ck[1] + hk[1])
            hi_z = wp.max(hi_z, ck[2] + hk[2])
        mx = wp.float32(0.5) * (lo_x + hi_x)
        my = wp.float32(0.5) * (lo_y + hi_y)
        mz = wp.float32(0.5) * (lo_z + hi_z)
        hx = wp.max(hi_x - mx, mx - lo_x) + pad_half
        hy = wp.max(hi_y - my, my - lo_y) + pad_half
        hz = wp.max(hi_z - mz, mz - lo_z) + pad_half
        coarse_center[ci] = wp.vec3f(mx, my, mz)
        coarse_half[ci] = wp.vec3f(hx, hy, hz)

    @wp.kernel(enable_backward=False)
    def _pen_hilbert_keys_kernel(
        pts_f64: wp.array(dtype=wp.vec3d),
        origin_f64: wp.vec3d,
        lo_f32: wp.vec3f,
        inv_span_f32: wp.vec3f,
        out_keys: wp.array(dtype=wp.int32),
        out_vals: wp.array(dtype=wp.int32),
    ) -> None:
        tid = wp.tid()
        rel = pts_f64[tid] - origin_f64
        px = wp.float32(rel[0])
        py = wp.float32(rel[1])
        pz = wp.float32(rel[2])
        qx = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (px - lo_f32[0]) * inv_span_f32[0])))
        qy = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (py - lo_f32[1]) * inv_span_f32[1])))
        qz = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (pz - lo_f32[2]) * inv_span_f32[2])))
        out_keys[tid] = _hilbert3d_10bit_i32(qx, qy, qz)
        out_vals[tid] = tid

    @wp.kernel(enable_backward=False)
    def _permute_pen_pts_kernel(
        pts_f64: wp.array(dtype=wp.vec3d),
        order_i32: wp.array(dtype=wp.int32),
        origin_f64: wp.vec3d,
        out_pts_f64: wp.array(dtype=wp.vec3d),
        out_pts_f32: wp.array(dtype=wp.vec3f),
    ) -> None:
        tid = wp.tid()
        p = pts_f64[order_i32[tid]]
        out_pts_f64[tid] = p
        rel = p - origin_f64
        out_pts_f32[tid] = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))

    @wp.kernel(enable_backward=False)
    def _build_pen_fine_clusters_kernel(
        sorted_pts_f32: wp.array(dtype=wp.vec3f),
        n_pts: wp.int32,
        leaf_size: wp.int32,
        pad_half: wp.float32,
        fine_center: wp.array(dtype=wp.vec3f),
        fine_half: wp.array(dtype=wp.vec3f),
        leaf_start: wp.array(dtype=wp.int32),
        leaf_count: wp.array(dtype=wp.int32),
    ) -> None:
        fi = wp.tid()
        start = fi * leaf_size
        cnt = wp.min(leaf_size, n_pts - start)
        leaf_start[fi] = start
        leaf_count[fi] = cnt
        p0 = sorted_pts_f32[start]
        lo_x = p0[0]
        lo_y = p0[1]
        lo_z = p0[2]
        hi_x = p0[0]
        hi_y = p0[1]
        hi_z = p0[2]
        for k in range(wp.int32(1), cnt):
            pk = sorted_pts_f32[start + k]
            lo_x = wp.min(lo_x, pk[0])
            lo_y = wp.min(lo_y, pk[1])
            lo_z = wp.min(lo_z, pk[2])
            hi_x = wp.max(hi_x, pk[0])
            hi_y = wp.max(hi_y, pk[1])
            hi_z = wp.max(hi_z, pk[2])
        mx = wp.float32(0.5) * (lo_x + hi_x)
        my = wp.float32(0.5) * (lo_y + hi_y)
        mz = wp.float32(0.5) * (lo_z + hi_z)
        hx = wp.max(hi_x - mx, mx - lo_x) + pad_half
        hy = wp.max(hi_y - my, my - lo_y) + pad_half
        hz = wp.max(hi_z - mz, mz - lo_z) + pad_half
        fine_center[fi] = wp.vec3f(mx, my, mz)
        fine_half[fi] = wp.vec3f(hx, hy, hz)

    # ------------------------------------------------------------------
    # Group B: Mega-batched pair distance + Universal Pythagorean filter
    #          + Tiled sphere-screened active-pair & masked BVH exact
    #          + Mega-batched Wave-B rep penetration screen
    # ------------------------------------------------------------------

    @wp.kernel(enable_backward=False)
    def _compute_vert_max_edge_f32_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris_i32: wp.array(dtype=wp.vec3i),
        out_vmax_f32: wp.array(dtype=wp.float32),
    ) -> None:
        tid = wp.tid()
        t = tris_i32[tid]
        p0 = verts_f64[t[0]]
        p1 = verts_f64[t[1]]
        p2 = verts_f64[t[2]]
        d01 = p1 - p0
        d12 = p2 - p1
        d20 = p0 - p2
        l01 = wp.float32(wp.sqrt(_dot3d(d01, d01)) * wp.float64(1.00001) + wp.float64(1.0e-6))
        l12 = wp.float32(wp.sqrt(_dot3d(d12, d12)) * wp.float64(1.00001) + wp.float64(1.0e-6))
        l20 = wp.float32(wp.sqrt(_dot3d(d20, d20)) * wp.float64(1.00001) + wp.float64(1.0e-6))
        wp.atomic_max(out_vmax_f32, t[0], wp.max(l01, l20))
        wp.atomic_max(out_vmax_f32, t[1], wp.max(l01, l12))
        wp.atomic_max(out_vmax_f32, t[2], wp.max(l12, l20))

    @wp.func
    def _bsearch_prefix_i32(offsets: wp.array(dtype=wp.int32), n: wp.int32, gid: wp.int32) -> wp.int32:
        lo = wp.int32(0)
        hi = n - wp.int32(1)
        while lo < hi:
            mid = (lo + hi + wp.int32(1)) >> wp.int32(1)
            if offsets[mid] <= gid:
                lo = mid
            else:
                hi = mid - wp.int32(1)
        return lo

    @wp.kernel(enable_backward=False)
    def _batch_seed_ub_kernel(
        m_pairs: wp.int32,
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_v_off: wp.array(dtype=wp.int32),
        part_v_cnt: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """64-sample stratified exact UB seed per pair (32 from A->B + 32 from B->A)."""
        gid = wp.tid()
        slot = gid >> wp.int32(6)
        if slot >= m_pairs:
            return
        k = gid & wp.int32(63)
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        cur_ub = bounds_flat[ub_idx]
        if cur_ub <= wp.float64(0.0):
            return
        pa = pair_pa[slot]
        pb = pair_pb[slot]
        delta = pair_delta[slot]
        if k < wp.int32(32):
            src = pa
            dst = pb
            d_src = delta
            kl = k
        else:
            src = pb
            dst = pa
            d_src = -delta
            kl = k - wp.int32(32)
        n_v = part_v_cnt[src]
        if n_v <= wp.int32(0) or kl >= n_v:
            return
        vid = wp.int32((wp.int64(kl) * wp.int64(n_v)) // wp.int64(32))
        p = pack_verts_f64[part_v_off[src] + vid] + d_src
        rel = p - part_orig[dst]
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        max_q = pair_scene_diag[slot]
        q_rad = wp.min(max_q, wp.float32(cur_ub) + wp.float32(0.05))
        pq = wp.mesh_query_point_no_sign(part_mesh_id[dst], pf, q_rad)
        if pq.result:
            tb = pack_tris_i32[part_t_off[dst] + pq.face]
            dv_off = part_v_off[dst]
            d2 = _point_tri_dist_sq_f64(
                p,
                pack_verts_f64[dv_off + tb[0]],
                pack_verts_f64[dv_off + tb[1]],
                pack_verts_f64[dv_off + tb[2]],
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d)

    @wp.kernel(enable_backward=False)
    def _batch_vert_ub_lb_kernel(
        m_pairs: wp.int32,
        dir_flag: wp.int32,
        pair_v_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_lo: wp.array(dtype=wp.vec3d),
        part_hi: wp.array(dtype=wp.vec3d),
        part_safe_eps: wp.array(dtype=wp.float64),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        pack_vmax_edge_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        vert_lb_out: wp.array(dtype=wp.float32),
    ) -> None:
        """Exact FP64 vertex UB update + guaranteed conservative FP32 vertex lower bound."""
        gid = wp.tid()
        slot = _bsearch_prefix_i32(pair_v_off, m_pairs, gid)
        vid = gid - pair_v_off[slot]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        cur_ub = bounds_flat[ub_idx]
        if cur_ub <= wp.float64(0.0):
            vert_lb_out[gid] = wp.float32(0.0)
            return

        if dir_flag == wp.int32(0):
            src = pair_pa[slot]
            dst = pair_pb[slot]
            d_src = pair_delta[slot]
        else:
            src = pair_pb[slot]
            dst = pair_pa[slot]
            d_src = -pair_delta[slot]

        sv_idx = part_v_off[src] + vid
        p = pack_verts_f64[sv_idx] + d_src
        l_max = wp.float64(pack_vmax_edge_f32[sv_idx])
        dst_orig = part_orig[dst]
        rel = p - dst_orig
        rel_scale = wp.max(
            wp.float64(1.0),
            wp.max(wp.abs(rel[0]), wp.max(wp.abs(rel[1]), wp.abs(rel[2]))),
        )
        eps_v = part_safe_eps[dst] + wp.float64(2.0e-6) * rel_scale + wp.float64(1.0e-4)
        inv3 = wp.float64(1.0) / wp.float64(3.0)
        r_need = wp.sqrt(cur_ub * cur_ub + inv3 * l_max * l_max) + eps_v + wp.float64(1.0e-3)
        max_q_d = wp.float64(pair_scene_diag[slot])
        q_rad_d = wp.min(max_q_d, r_need)

        gap2 = _aabb_gap_sq_f64(p, p, part_lo[dst], part_hi[dst])
        if gap2 > q_rad_d * q_rad_d:
            lb_d = wp.sqrt(gap2)
            vert_lb_out[gid] = wp.float32(lb_d * wp.float64(0.999999))
            return

        q_rad_f = wp.float32(q_rad_d)
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        pq = wp.mesh_query_point_no_sign(part_mesh_id[dst], pf, q_rad_f)
        if pq.result:
            tb = pack_tris_i32[part_t_off[dst] + pq.face]
            dv_off = part_v_off[dst]
            d2 = _point_tri_dist_sq_f64(
                p,
                pack_verts_f64[dv_off + tb[0]],
                pack_verts_f64[dv_off + tb[1]],
                pack_verts_f64[dv_off + tb[2]],
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d)
            lb_d = wp.max(wp.float64(0.0), d - eps_v)
            vert_lb_out[gid] = wp.float32(lb_d * wp.float64(0.999999))
        else:
            lb_d = wp.max(wp.float64(0.0), wp.float64(q_rad_f) - eps_v)
            vert_lb_out[gid] = wp.float32(lb_d * wp.float64(0.999999))

    @wp.kernel(enable_backward=False)
    def _batch_pyth_tri_flag_kernel(
        m_pairs: wp.int32,
        dir_flag: wp.int32,
        compute_lb: wp.int32,
        pair_t_off: wp.array(dtype=wp.int32),
        pair_v_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_lo: wp.array(dtype=wp.vec3d),
        part_hi: wp.array(dtype=wp.vec3d),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        vert_lb_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        tri_flag_out: wp.array(dtype=wp.uint8),
        act_cnt_out: wp.array(dtype=wp.int32),
    ) -> None:
        """Universal Pythagorean triangle lower-bound screen + AABB cull."""
        gid = wp.tid()
        slot = _bsearch_prefix_i32(pair_t_off, m_pairs, gid)
        tid = gid - pair_t_off[slot]
        lb_idx = slot * wp.int32(3)
        ub_idx = lb_idx + wp.int32(1)
        best_d = bounds_flat[ub_idx]
        if best_d <= wp.float64(0.0):
            if compute_lb != wp.int32(0) and tid == wp.int32(0):
                bounds_flat[lb_idx] = wp.float64(0.0)
            tri_flag_out[gid] = wp.uint8(0)
            return

        if dir_flag == wp.int32(0):
            src = pair_pa[slot]
            dst = pair_pb[slot]
            d_src = pair_delta[slot]
        else:
            src = pair_pb[slot]
            dst = pair_pa[slot]
            d_src = -pair_delta[slot]

        t = pack_tris_i32[part_t_off[src] + tid]
        v_base = pair_v_off[slot]
        d0 = wp.float64(vert_lb_f32[v_base + t[0]])
        d1 = wp.float64(vert_lb_f32[v_base + t[1]])
        d2 = wp.float64(vert_lb_f32[v_base + t[2]])

        sv_off = part_v_off[src]
        p0 = pack_verts_f64[sv_off + t[0]] + d_src
        p1 = pack_verts_f64[sv_off + t[1]] + d_src
        p2 = pack_verts_f64[sv_off + t[2]] + d_src

        e01 = p1 - p0
        e12 = p2 - p1
        e20 = p0 - p2
        l01_sq = _dot3d(e01, e01)
        l12_sq = _dot3d(e12, e12)
        l20_sq = _dot3d(e20, e20)
        l_max_sq = wp.max(l01_sq, wp.max(l12_sq, l20_sq))
        l_other = (l01_sq + l12_sq + l20_sq) - l_max_sq
        r_cov_sq = (
            wp.float64(0.25) * l_max_sq
            if l_max_sq >= l_other
            else (wp.float64(1.0) / wp.float64(3.0)) * l_max_sq
        )
        r_cov_sq = r_cov_sq * wp.float64(1.000001) + wp.float64(1.0e-12)

        min_d_sq = wp.min(d0 * d0, wp.min(d1 * d1, d2 * d2))
        if compute_lb != wp.int32(0):
            lb_t = wp.sqrt(wp.max(wp.float64(0.0), min_d_sq - r_cov_sq))
            lb_idx = slot * wp.int32(3)
            if lb_t < bounds_flat[lb_idx]:
                wp.atomic_min(bounds_flat, lb_idx, lb_t)

        if best_d < wp.float64(1.0e29):
            best_d2 = best_d * best_d
            if min_d_sq > best_d2 + r_cov_sq + wp.float64(1.0e-9):
                tri_flag_out[gid] = wp.uint8(0)
                return
            lo_t = wp.vec3d(
                wp.min(p0[0], wp.min(p1[0], p2[0])),
                wp.min(p0[1], wp.min(p1[1], p2[1])),
                wp.min(p0[2], wp.min(p1[2], p2[2])),
            )
            hi_t = wp.vec3d(
                wp.max(p0[0], wp.max(p1[0], p2[0])),
                wp.max(p0[1], wp.max(p1[1], p2[1])),
                wp.max(p0[2], wp.max(p1[2], p2[2])),
            )
            if _aabb_gap_sq_f64(lo_t, hi_t, part_lo[dst], part_hi[dst]) > best_d2 + wp.float64(1.0e-9):
                tri_flag_out[gid] = wp.uint8(0)
                return

        tri_flag_out[gid] = wp.uint8(1)
        wp.atomic_add(act_cnt_out, slot, wp.int32(1))

    @wp.kernel(enable_backward=False)
    def _batch_compact_active_tris_kernel(
        m_pairs: wp.int32,
        dir_flag: wp.int32,
        pair_t_off: wp.array(dtype=wp.int32),
        pair_comp_off: wp.array(dtype=wp.int32),
        pair_comp_cursor: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        tri_flag: wp.array(dtype=wp.uint8),
        comp_tri_idx: wp.array(dtype=wp.int32),
        comp_sph_f32: wp.array(dtype=wp.vec4f),
    ) -> None:
        gid = wp.tid()
        if tri_flag[gid] == wp.uint8(0):
            return
        slot = _bsearch_prefix_i32(pair_t_off, m_pairs, gid)
        base = pair_comp_off[slot]
        if base < wp.int32(0):
            return
        tid = gid - pair_t_off[slot]
        out_i = base + wp.atomic_add(pair_comp_cursor, slot, wp.int32(1))
        comp_tri_idx[out_i] = tid

        pb = pair_pb[slot]
        orig_b = part_orig[pb]
        if dir_flag == wp.int32(0):
            src = pair_pa[slot]
            shift = pair_delta[slot] - orig_b
        else:
            src = pb
            shift = -orig_b
        t = pack_tris_i32[part_t_off[src] + tid]
        sv_off = part_v_off[src]
        q0 = pack_verts_f64[sv_off + t[0]] + shift
        q1 = pack_verts_f64[sv_off + t[1]] + shift
        q2 = pack_verts_f64[sv_off + t[2]] + shift
        f0 = wp.vec3f(wp.float32(q0[0]), wp.float32(q0[1]), wp.float32(q0[2]))
        f1 = wp.vec3f(wp.float32(q1[0]), wp.float32(q1[1]), wp.float32(q1[2]))
        f2 = wp.vec3f(wp.float32(q2[0]), wp.float32(q2[1]), wp.float32(q2[2]))
        inv3 = wp.float32(1.0) / wp.float32(3.0)
        c = (f0 + f1 + f2) * inv3
        r0 = wp.dot(f0 - c, f0 - c)
        r1 = wp.dot(f1 - c, f1 - c)
        r2 = wp.dot(f2 - c, f2 - c)
        r = wp.sqrt(wp.max(r0, wp.max(r1, r2))) * wp.float32(1.0002) + wp.float32(2.0e-4)
        comp_sph_f32[out_i] = wp.vec4f(c[0], c[1], c[2], r)

    @wp.kernel(enable_backward=False)
    def _batch_direct_tiled_exact_kernel(
        n_b1: wp.int32,
        b1_work_off: wp.array(dtype=wp.int32),
        b1_slot: wp.array(dtype=wp.int32),
        b1_a_off: wp.array(dtype=wp.int32),
        b1_b_off: wp.array(dtype=wp.int32),
        b1_b_cnt: wp.array(dtype=wp.int32),
        b1_n_tiles: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_safe_eps: wp.array(dtype=wp.float64),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        comp_a_tri: wp.array(dtype=wp.int32),
        comp_a_sph: wp.array(dtype=wp.vec4f),
        comp_b_tri: wp.array(dtype=wp.int32),
        comp_b_sph: wp.array(dtype=wp.vec4f),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Bucket-1 mega-batched tiled FP32-sphere + safe-FP32-tri-tri -> exact FP64 refinement."""
        gid = wp.tid()
        k = _bsearch_prefix_i32(b1_work_off, n_b1, gid)
        rem = gid - b1_work_off[k]
        nt = b1_n_tiles[k]
        ai = rem // nt
        tile_b = rem - ai * nt

        slot = b1_slot[k]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        ex_idx = slot * wp.int32(3) + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return

        a_idx = b1_a_off[k] + ai
        sa = comp_a_sph[a_idx]
        cax = sa[0]
        cay = sa[1]
        caz = sa[2]
        ra = sa[3]

        pa = pair_pa[slot]
        pb = pair_pb[slot]
        sdiag = pair_scene_diag[slot]
        scr_margin = wp.max(
            wp.float32(5.0e-4),
            wp.float32(2.0) * wp.float32(part_safe_eps[pa] + part_safe_eps[pb])
            + wp.float32(8.0e-6) * sdiag,
        )
        sph_eps_base = scr_margin + wp.float32(1.0e-3)

        j_start = tile_b * wp.int32(128)
        j_end = wp.min(j_start + wp.int32(128), b1_b_cnt[k])
        b_base = b1_b_off[k]

        best_d2 = best_d * best_d
        best_df = wp.float32(best_d)
        found_better = wp.int32(0)
        loaded_a_f32 = wp.int32(0)
        loaded_a_f64 = wp.int32(0)
        tol_ov = wp.float64(1.0e-12)

        z3d = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        z3f = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        a0 = z3d
        a1 = z3d
        a2 = z3d
        lo_a = z3d
        hi_a = z3d
        fa0 = z3f
        fa1 = z3f
        fa2 = z3f
        lo_af = z3f
        hi_af = z3f
        na_u = z3f
        da_pl = wp.float32(0.0)
        has_na = wp.int32(0)
        bv_off = part_v_off[pb]
        bt_off = part_t_off[pb]

        for j in range(j_start, j_end):
            sb = comp_b_sph[b_base + j]
            dx = cax - sb[0]
            dy = cay - sb[1]
            dz = caz - sb[2]
            lim = (best_df + ra + sb[3]) * wp.float32(1.0005) + sph_eps_base
            if dx * dx + dy * dy + dz * dz > lim * lim:
                continue

            if loaded_a_f32 == wp.int32(0):
                ta_id = comp_a_tri[a_idx]
                ta = pack_tris_i32[part_t_off[pa] + ta_id]
                av_off = part_v_off[pa]
                delta = pair_delta[slot]
                a0 = pack_verts_f64[av_off + ta[0]] + delta
                a1 = pack_verts_f64[av_off + ta[1]] + delta
                a2 = pack_verts_f64[av_off + ta[2]] + delta
                orig_b = part_orig[pb]
                qa0 = a0 - orig_b
                qa1 = a1 - orig_b
                qa2 = a2 - orig_b
                fa0 = wp.vec3f(wp.float32(qa0[0]), wp.float32(qa0[1]), wp.float32(qa0[2]))
                fa1 = wp.vec3f(wp.float32(qa1[0]), wp.float32(qa1[1]), wp.float32(qa1[2]))
                fa2 = wp.vec3f(wp.float32(qa2[0]), wp.float32(qa2[1]), wp.float32(qa2[2]))
                lo_af = wp.vec3f(
                    wp.min(fa0[0], wp.min(fa1[0], fa2[0])),
                    wp.min(fa0[1], wp.min(fa1[1], fa2[1])),
                    wp.min(fa0[2], wp.min(fa1[2], fa2[2])),
                )
                hi_af = wp.vec3f(
                    wp.max(fa0[0], wp.max(fa1[0], fa2[0])),
                    wp.max(fa0[1], wp.max(fa1[1], fa2[1])),
                    wp.max(fa0[2], wp.max(fa1[2], fa2[2])),
                )
                na_raw = wp.cross(fa1 - fa0, fa2 - fa0)
                na_len2 = wp.dot(na_raw, na_raw)
                if na_len2 > wp.float32(1.0e-20):
                    na_u = na_raw / wp.sqrt(na_len2)
                    da_pl = wp.dot(na_u, fa0)
                    has_na = wp.int32(1)
                loaded_a_f32 = wp.int32(1)

            tb_id = comp_b_tri[b_base + j]
            tb = pack_tris_i32[bt_off + tb_id]
            fb0 = pack_pts_f32[bv_off + tb[0]]
            fb1 = pack_pts_f32[bv_off + tb[1]]
            fb2 = pack_pts_f32[bv_off + tb[2]]
            lo_bf = wp.vec3f(
                wp.min(fb0[0], wp.min(fb1[0], fb2[0])),
                wp.min(fb0[1], wp.min(fb1[1], fb2[1])),
                wp.min(fb0[2], wp.min(fb1[2], fb2[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(fb0[0], wp.max(fb1[0], fb2[0])),
                wp.max(fb0[1], wp.max(fb1[1], fb2[1])),
                wp.max(fb0[2], wp.max(fb1[2], fb2[2])),
            )
            scr_lim = best_df + scr_margin
            scr_lim2 = scr_lim * scr_lim
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > scr_lim2:
                continue

            # Conservative two-sided triangle-plane separation screen before 300-FLOP tri-tri
            pl_lim = scr_lim * wp.float32(1.0002) + wp.float32(1.0e-4)
            if has_na != wp.int32(0):
                sa0 = wp.dot(na_u, fb0) - da_pl
                sa1 = wp.dot(na_u, fb1) - da_pl
                sa2 = wp.dot(na_u, fb2) - da_pl
                if wp.min(sa0, wp.min(sa1, sa2)) > pl_lim or wp.max(sa0, wp.max(sa1, sa2)) < -pl_lim:
                    continue
            nb_raw = wp.cross(fb1 - fb0, fb2 - fb0)
            nb_len2 = wp.dot(nb_raw, nb_raw)
            if nb_len2 > wp.float32(1.0e-20):
                nb_u = nb_raw / wp.sqrt(nb_len2)
                db_pl = wp.dot(nb_u, fb0)
                sb0 = wp.dot(nb_u, fa0) - db_pl
                sb1 = wp.dot(nb_u, fa1) - db_pl
                sb2 = wp.dot(nb_u, fa2) - db_pl
                if wp.min(sb0, wp.min(sb1, sb2)) > pl_lim or wp.max(sb0, wp.max(sb1, sb2)) < -pl_lim:
                    continue

            g_now = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
            if g_now <= wp.float64(0.0):
                return
            g_now2 = g_now * g_now
            if g_now2 < best_d2:
                best_d2 = g_now2
                best_df = wp.float32(g_now)
                scr_lim = best_df + scr_margin
                scr_lim2 = scr_lim * scr_lim

            ov_f = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - scr_margin
                or hi_bf[0] < lo_af[0] - scr_margin
                or hi_af[1] < lo_bf[1] - scr_margin
                or hi_bf[1] < lo_af[1] - scr_margin
                or hi_af[2] < lo_bf[2] - scr_margin
                or hi_bf[2] < lo_af[2] - scr_margin
            ):
                ov_f = wp.int32(0)

            d2_f32 = _tri_tri_dist_sq_f32_safe(fa0, fa1, fa2, fb0, fb1, fb2, ov_f)
            if d2_f32 >= wp.float32(0.0) and d2_f32 > scr_lim2:
                continue

            # Escalate to exact FP64
            g_best = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
            if g_best <= wp.float64(0.0):
                return
            g_best2 = g_best * g_best
            if g_best2 < best_d2:
                best_d2 = g_best2
                best_df = wp.float32(g_best)

            if loaded_a_f64 == wp.int32(0):
                lo_a = wp.vec3d(
                    wp.min(a0[0], wp.min(a1[0], a2[0])),
                    wp.min(a0[1], wp.min(a1[1], a2[1])),
                    wp.min(a0[2], wp.min(a1[2], a2[2])),
                )
                hi_a = wp.vec3d(
                    wp.max(a0[0], wp.max(a1[0], a2[0])),
                    wp.max(a0[1], wp.max(a1[1], a2[1])),
                    wp.max(a0[2], wp.max(a1[2], a2[2])),
                )
                loaded_a_f64 = wp.int32(1)

            b0 = pack_verts_f64[bv_off + tb[0]]
            b1 = pack_verts_f64[bv_off + tb[1]]
            b2 = pack_verts_f64[bv_off + tb[2]]
            lo_b = wp.vec3d(
                wp.min(b0[0], wp.min(b1[0], b2[0])),
                wp.min(b0[1], wp.min(b1[1], b2[1])),
                wp.min(b0[2], wp.min(b1[2], b2[2])),
            )
            hi_b = wp.vec3d(
                wp.max(b0[0], wp.max(b1[0], b2[0])),
                wp.max(b0[1], wp.max(b1[1], b2[1])),
                wp.max(b0[2], wp.max(b1[2], b2[2])),
            )
            if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov:
                continue
            ov = wp.int32(1)
            if (
                hi_a[0] < lo_b[0] - tol_ov
                or hi_b[0] < lo_a[0] - tol_ov
                or hi_a[1] < lo_b[1] - tol_ov
                or hi_b[1] < lo_a[1] - tol_ov
                or hi_a[2] < lo_b[2] - tol_ov
                or hi_b[2] < lo_a[2] - tol_ov
            ):
                ov = wp.int32(0)
            d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
            if d2 < best_d2:
                best_d2 = d2
                best_df = wp.float32(wp.sqrt(wp.max(wp.float64(0.0), d2)))
                found_better = wp.int32(1)
                if best_d2 <= wp.float64(0.0):
                    break

        if found_better != wp.int32(0):
            d_final = wp.sqrt(wp.max(wp.float64(0.0), best_d2))
            if d_final < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_final)
            if d_final < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_final)

    @wp.kernel(enable_backward=False)
    def _batch_bvh_masked_exact_kernel(
        n_b2: wp.int32,
        b2_work_off: wp.array(dtype=wp.int32),
        b2_slot: wp.array(dtype=wp.int32),
        b2_a_off: wp.array(dtype=wp.int32),
        pair_tb_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_safe_eps: wp.array(dtype=wp.float64),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        comp_a_tri: wp.array(dtype=wp.int32),
        tri_b_flag: wp.array(dtype=wp.uint8),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Bucket-2 mega-batched BVH AABB query over compacted active A with B-mask + safe-FP32 screen."""
        gid = wp.tid()
        k = _bsearch_prefix_i32(b2_work_off, n_b2, gid)
        ai = gid - b2_work_off[k]
        slot = b2_slot[k]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        ex_idx = slot * wp.int32(3) + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return

        pa = pair_pa[slot]
        pb = pair_pb[slot]
        ta_id = comp_a_tri[b2_a_off[k] + ai]
        ta = pack_tris_i32[part_t_off[pa] + ta_id]
        av_off = part_v_off[pa]
        delta = pair_delta[slot]
        a0 = pack_verts_f64[av_off + ta[0]] + delta
        a1 = pack_verts_f64[av_off + ta[1]] + delta
        a2 = pack_verts_f64[av_off + ta[2]] + delta
        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )

        orig_b = part_orig[pb]
        qa0 = a0 - orig_b
        qa1 = a1 - orig_b
        qa2 = a2 - orig_b
        fa0 = wp.vec3f(wp.float32(qa0[0]), wp.float32(qa0[1]), wp.float32(qa0[2]))
        fa1 = wp.vec3f(wp.float32(qa1[0]), wp.float32(qa1[1]), wp.float32(qa1[2]))
        fa2 = wp.vec3f(wp.float32(qa2[0]), wp.float32(qa2[1]), wp.float32(qa2[2]))
        lo_af = wp.vec3f(
            wp.min(fa0[0], wp.min(fa1[0], fa2[0])),
            wp.min(fa0[1], wp.min(fa1[1], fa2[1])),
            wp.min(fa0[2], wp.min(fa1[2], fa2[2])),
        )
        hi_af = wp.vec3f(
            wp.max(fa0[0], wp.max(fa1[0], fa2[0])),
            wp.max(fa0[1], wp.max(fa1[1], fa2[1])),
            wp.max(fa0[2], wp.max(fa1[2], fa2[2])),
        )
        na_raw = wp.cross(fa1 - fa0, fa2 - fa0)
        na_len2 = wp.dot(na_raw, na_raw)
        has_na = wp.int32(0)
        na_u = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        da_pl = wp.float32(0.0)
        if na_len2 > wp.float32(1.0e-20):
            na_u = na_raw / wp.sqrt(na_len2)
            da_pl = wp.dot(na_u, fa0)
            has_na = wp.int32(1)

        sdiag = pair_scene_diag[slot]
        scr_margin = wp.max(
            wp.float32(5.0e-4),
            wp.float32(2.0) * wp.float32(part_safe_eps[pa] + part_safe_eps[pb])
            + wp.float32(8.0e-6) * sdiag,
        )

        pad = best_d + part_safe_eps[pb] + wp.float64(1.0e-3)
        q_lo_d = lo_a - orig_b - wp.vec3d(pad, pad, pad)
        q_hi_d = hi_a - orig_b + wp.vec3d(pad, pad, pad)
        q_lo = wp.vec3f(wp.float32(q_lo_d[0]), wp.float32(q_lo_d[1]), wp.float32(q_lo_d[2]))
        q_hi = wp.vec3f(wp.float32(q_hi_d[0]), wp.float32(q_hi_d[1]), wp.float32(q_hi_d[2]))

        bv_off = part_v_off[pb]
        bt_off = part_t_off[pb]
        b_flag_base = pair_tb_off[slot]
        best_d2 = best_d * best_d
        best_df = wp.float32(best_d)
        found_better = wp.int32(0)
        tol_ov = wp.float64(1.0e-12)
        q = wp.mesh_query_aabb(part_mesh_id[pb], q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            if tri_b_flag[b_flag_base + tb_idx] == wp.uint8(0):
                continue
            if bounds_flat[ub_idx] <= wp.float64(0.0):
                return
            tb = pack_tris_i32[bt_off + tb_idx]
            fb0 = pack_pts_f32[bv_off + tb[0]]
            fb1 = pack_pts_f32[bv_off + tb[1]]
            fb2 = pack_pts_f32[bv_off + tb[2]]
            lo_bf = wp.vec3f(
                wp.min(fb0[0], wp.min(fb1[0], fb2[0])),
                wp.min(fb0[1], wp.min(fb1[1], fb2[1])),
                wp.min(fb0[2], wp.min(fb1[2], fb2[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(fb0[0], wp.max(fb1[0], fb2[0])),
                wp.max(fb0[1], wp.max(fb1[1], fb2[1])),
                wp.max(fb0[2], wp.max(fb1[2], fb2[2])),
            )
            scr_lim = best_df + scr_margin
            scr_lim2 = scr_lim * scr_lim
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > scr_lim2:
                continue
            # Conservative two-sided triangle-plane separation screen before 300-FLOP tri-tri
            pl_lim = scr_lim * wp.float32(1.0002) + wp.float32(1.0e-4)
            if has_na != wp.int32(0):
                sa0 = wp.dot(na_u, fb0) - da_pl
                sa1 = wp.dot(na_u, fb1) - da_pl
                sa2 = wp.dot(na_u, fb2) - da_pl
                if wp.min(sa0, wp.min(sa1, sa2)) > pl_lim or wp.max(sa0, wp.max(sa1, sa2)) < -pl_lim:
                    continue
            nb_raw = wp.cross(fb1 - fb0, fb2 - fb0)
            nb_len2 = wp.dot(nb_raw, nb_raw)
            if nb_len2 > wp.float32(1.0e-20):
                nb_u = nb_raw / wp.sqrt(nb_len2)
                db_pl = wp.dot(nb_u, fb0)
                sb0 = wp.dot(nb_u, fa0) - db_pl
                sb1 = wp.dot(nb_u, fa1) - db_pl
                sb2 = wp.dot(nb_u, fa2) - db_pl
                if wp.min(sb0, wp.min(sb1, sb2)) > pl_lim or wp.max(sb0, wp.max(sb1, sb2)) < -pl_lim:
                    continue
            g_now = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
            if g_now <= wp.float64(0.0):
                return
            g_now2 = g_now * g_now
            if g_now2 < best_d2:
                best_d2 = g_now2
                best_df = wp.float32(g_now)
                scr_lim = best_df + scr_margin
                scr_lim2 = scr_lim * scr_lim
            ov_f = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - scr_margin
                or hi_bf[0] < lo_af[0] - scr_margin
                or hi_af[1] < lo_bf[1] - scr_margin
                or hi_bf[1] < lo_af[1] - scr_margin
                or hi_af[2] < lo_bf[2] - scr_margin
                or hi_bf[2] < lo_af[2] - scr_margin
            ):
                ov_f = wp.int32(0)
            d2_f32 = _tri_tri_dist_sq_f32_safe(fa0, fa1, fa2, fb0, fb1, fb2, ov_f)
            if d2_f32 >= wp.float32(0.0) and d2_f32 > scr_lim2:
                continue

            g_best = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
            if g_best <= wp.float64(0.0):
                return
            g_best2 = g_best * g_best
            if g_best2 < best_d2:
                best_d2 = g_best2
                best_df = wp.float32(g_best)

            b0 = pack_verts_f64[bv_off + tb[0]]
            b1 = pack_verts_f64[bv_off + tb[1]]
            b2 = pack_verts_f64[bv_off + tb[2]]
            lo_b = wp.vec3d(
                wp.min(b0[0], wp.min(b1[0], b2[0])),
                wp.min(b0[1], wp.min(b1[1], b2[1])),
                wp.min(b0[2], wp.min(b1[2], b2[2])),
            )
            hi_b = wp.vec3d(
                wp.max(b0[0], wp.max(b1[0], b2[0])),
                wp.max(b0[1], wp.max(b1[1], b2[1])),
                wp.max(b0[2], wp.max(b1[2], b2[2])),
            )
            if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov:
                continue
            ov = wp.int32(1)
            if (
                hi_a[0] < lo_b[0] - tol_ov
                or hi_b[0] < lo_a[0] - tol_ov
                or hi_a[1] < lo_b[1] - tol_ov
                or hi_b[1] < lo_a[1] - tol_ov
                or hi_a[2] < lo_b[2] - tol_ov
                or hi_b[2] < lo_a[2] - tol_ov
            ):
                ov = wp.int32(0)
            d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
            if d2 < best_d2:
                best_d2 = d2
                best_df = wp.float32(wp.sqrt(wp.max(wp.float64(0.0), d2)))
                found_better = wp.int32(1)
                if best_d2 <= wp.float64(0.0):
                    break

        if found_better != wp.int32(0):
            d_final = wp.sqrt(wp.max(wp.float64(0.0), best_d2))
            if d_final < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_final)
            if d_final < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_final)

    @wp.kernel(enable_backward=False)
    def _batch_direct_tiled_fp32_emit_kernel(
        n_b1: wp.int32,
        b1_work_off: wp.array(dtype=wp.int32),
        b1_slot: wp.array(dtype=wp.int32),
        b1_a_off: wp.array(dtype=wp.int32),
        b1_b_off: wp.array(dtype=wp.int32),
        b1_b_cnt: wp.array(dtype=wp.int32),
        b1_n_tiles: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_safe_eps: wp.array(dtype=wp.float64),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        comp_a_tri: wp.array(dtype=wp.int32),
        comp_a_sph: wp.array(dtype=wp.vec4f),
        comp_b_tri: wp.array(dtype=wp.int32),
        comp_b_sph: wp.array(dtype=wp.vec4f),
        bounds_flat: wp.array(dtype=wp.float64),
        pair_cap: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_queue: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Pass-1 Bucket-1 pure-FP32 screen (zero FP64 tri-tri spill): emits candidate (slot, ta, tb)."""
        gid = wp.tid()
        k = _bsearch_prefix_i32(b1_work_off, n_b1, gid)
        rem = gid - b1_work_off[k]
        nt = b1_n_tiles[k]
        ai = rem // nt
        tile_b = rem - ai * nt

        slot = b1_slot[k]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        ex_idx = slot * wp.int32(3) + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return

        a_idx = b1_a_off[k] + ai
        sa = comp_a_sph[a_idx]
        cax = sa[0]
        cay = sa[1]
        caz = sa[2]
        ra = sa[3]

        pa = pair_pa[slot]
        pb = pair_pb[slot]
        sdiag = pair_scene_diag[slot]
        scr_margin = wp.max(
            wp.float32(5.0e-4),
            wp.float32(2.0) * wp.float32(part_safe_eps[pa] + part_safe_eps[pb])
            + wp.float32(8.0e-6) * sdiag,
        )
        sph_eps_base = scr_margin + wp.float32(1.0e-3)

        j_start = tile_b * wp.int32(128)
        j_end = wp.min(j_start + wp.int32(128), b1_b_cnt[k])
        b_base = b1_b_off[k]

        best_df = wp.float32(best_d)
        loaded_a_f32 = wp.int32(0)
        ta_id = wp.int32(0)
        z3f = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        fa0 = z3f
        fa1 = z3f
        fa2 = z3f
        lo_af = z3f
        hi_af = z3f
        na_u = z3f
        da_pl = wp.float32(0.0)
        has_na = wp.int32(0)
        bv_off = part_v_off[pb]
        bt_off = part_t_off[pb]

        for j in range(j_start, j_end):
            sb = comp_b_sph[b_base + j]
            dx = cax - sb[0]
            dy = cay - sb[1]
            dz = caz - sb[2]
            lim = (best_df + ra + sb[3]) * wp.float32(1.0005) + sph_eps_base
            if dx * dx + dy * dy + dz * dz > lim * lim:
                continue

            if loaded_a_f32 == wp.int32(0):
                ta_id = comp_a_tri[a_idx]
                ta = pack_tris_i32[part_t_off[pa] + ta_id]
                av_off = part_v_off[pa]
                rel_off = pair_delta[slot] - part_orig[pb]
                qa0 = pack_verts_f64[av_off + ta[0]] + rel_off
                qa1 = pack_verts_f64[av_off + ta[1]] + rel_off
                qa2 = pack_verts_f64[av_off + ta[2]] + rel_off
                fa0 = wp.vec3f(wp.float32(qa0[0]), wp.float32(qa0[1]), wp.float32(qa0[2]))
                fa1 = wp.vec3f(wp.float32(qa1[0]), wp.float32(qa1[1]), wp.float32(qa1[2]))
                fa2 = wp.vec3f(wp.float32(qa2[0]), wp.float32(qa2[1]), wp.float32(qa2[2]))
                lo_af = wp.vec3f(
                    wp.min(fa0[0], wp.min(fa1[0], fa2[0])),
                    wp.min(fa0[1], wp.min(fa1[1], fa2[1])),
                    wp.min(fa0[2], wp.min(fa1[2], fa2[2])),
                )
                hi_af = wp.vec3f(
                    wp.max(fa0[0], wp.max(fa1[0], fa2[0])),
                    wp.max(fa0[1], wp.max(fa1[1], fa2[1])),
                    wp.max(fa0[2], wp.max(fa1[2], fa2[2])),
                )
                na_raw = wp.cross(fa1 - fa0, fa2 - fa0)
                na_len2 = wp.dot(na_raw, na_raw)
                if na_len2 > wp.float32(1.0e-20):
                    na_u = na_raw / wp.sqrt(na_len2)
                    da_pl = wp.dot(na_u, fa0)
                    has_na = wp.int32(1)
                loaded_a_f32 = wp.int32(1)

            tb_id = comp_b_tri[b_base + j]
            tb = pack_tris_i32[bt_off + tb_id]
            fb0 = pack_pts_f32[bv_off + tb[0]]
            fb1 = pack_pts_f32[bv_off + tb[1]]
            fb2 = pack_pts_f32[bv_off + tb[2]]
            lo_bf = wp.vec3f(
                wp.min(fb0[0], wp.min(fb1[0], fb2[0])),
                wp.min(fb0[1], wp.min(fb1[1], fb2[1])),
                wp.min(fb0[2], wp.min(fb1[2], fb2[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(fb0[0], wp.max(fb1[0], fb2[0])),
                wp.max(fb0[1], wp.max(fb1[1], fb2[1])),
                wp.max(fb0[2], wp.max(fb1[2], fb2[2])),
            )
            scr_lim = best_df + scr_margin
            scr_lim2 = scr_lim * scr_lim
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > scr_lim2:
                continue

            pl_lim = scr_lim * wp.float32(1.0002) + wp.float32(1.0e-4)
            if has_na != wp.int32(0):
                sa0 = wp.dot(na_u, fb0) - da_pl
                sa1 = wp.dot(na_u, fb1) - da_pl
                sa2 = wp.dot(na_u, fb2) - da_pl
                if wp.min(sa0, wp.min(sa1, sa2)) > pl_lim or wp.max(sa0, wp.max(sa1, sa2)) < -pl_lim:
                    continue
            nb_raw = wp.cross(fb1 - fb0, fb2 - fb0)
            nb_len2 = wp.dot(nb_raw, nb_raw)
            if nb_len2 > wp.float32(1.0e-20):
                nb_u = nb_raw / wp.sqrt(nb_len2)
                db_pl = wp.dot(nb_u, fb0)
                sb0 = wp.dot(nb_u, fa0) - db_pl
                sb1 = wp.dot(nb_u, fa1) - db_pl
                sb2 = wp.dot(nb_u, fa2) - db_pl
                if wp.min(sb0, wp.min(sb1, sb2)) > pl_lim or wp.max(sb0, wp.max(sb1, sb2)) < -pl_lim:
                    continue

            ov_f = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - scr_margin
                or hi_bf[0] < lo_af[0] - scr_margin
                or hi_af[1] < lo_bf[1] - scr_margin
                or hi_bf[1] < lo_af[1] - scr_margin
                or hi_af[2] < lo_bf[2] - scr_margin
                or hi_bf[2] < lo_af[2] - scr_margin
            ):
                ov_f = wp.int32(0)

            if ov_f == wp.int32(0):
                d2_f32 = _tri_tri_dist_sq_f32_safe(fa0, fa1, fa2, fb0, fb1, fb2, wp.int32(0))
                if d2_f32 >= wp.float32(0.0) and d2_f32 > scr_lim2:
                    continue

            q_idx = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if q_idx < pair_cap:
                pair_queue[q_idx] = wp.vec3i(slot, ta_id, tb_id)

    @wp.kernel(enable_backward=False)
    def _batch_bvh_masked_fp32_emit_kernel(
        n_b2: wp.int32,
        b2_work_off: wp.array(dtype=wp.int32),
        b2_slot: wp.array(dtype=wp.int32),
        b2_a_off: wp.array(dtype=wp.int32),
        pair_tb_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        pair_scene_diag: wp.array(dtype=wp.float32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_safe_eps: wp.array(dtype=wp.float64),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        comp_a_tri: wp.array(dtype=wp.int32),
        tri_b_flag: wp.array(dtype=wp.uint8),
        bounds_flat: wp.array(dtype=wp.float64),
        pair_cap: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_queue: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Pass-1 Bucket-2 pure-FP32 BVH screen (zero FP64 tri-tri spill): emits (slot, ta, tb)."""
        gid = wp.tid()
        k = _bsearch_prefix_i32(b2_work_off, n_b2, gid)
        ai = gid - b2_work_off[k]
        slot = b2_slot[k]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        ex_idx = slot * wp.int32(3) + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return

        pa = pair_pa[slot]
        pb = pair_pb[slot]
        ta_id = comp_a_tri[b2_a_off[k] + ai]
        ta = pack_tris_i32[part_t_off[pa] + ta_id]
        av_off = part_v_off[pa]
        rel_off = pair_delta[slot] - part_orig[pb]
        qa0 = pack_verts_f64[av_off + ta[0]] + rel_off
        qa1 = pack_verts_f64[av_off + ta[1]] + rel_off
        qa2 = pack_verts_f64[av_off + ta[2]] + rel_off
        fa0 = wp.vec3f(wp.float32(qa0[0]), wp.float32(qa0[1]), wp.float32(qa0[2]))
        fa1 = wp.vec3f(wp.float32(qa1[0]), wp.float32(qa1[1]), wp.float32(qa1[2]))
        fa2 = wp.vec3f(wp.float32(qa2[0]), wp.float32(qa2[1]), wp.float32(qa2[2]))
        lo_af = wp.vec3f(
            wp.min(fa0[0], wp.min(fa1[0], fa2[0])),
            wp.min(fa0[1], wp.min(fa1[1], fa2[1])),
            wp.min(fa0[2], wp.min(fa1[2], fa2[2])),
        )
        hi_af = wp.vec3f(
            wp.max(fa0[0], wp.max(fa1[0], fa2[0])),
            wp.max(fa0[1], wp.max(fa1[1], fa2[1])),
            wp.max(fa0[2], wp.max(fa1[2], fa2[2])),
        )
        na_raw = wp.cross(fa1 - fa0, fa2 - fa0)
        na_len2 = wp.dot(na_raw, na_raw)
        has_na = wp.int32(0)
        na_u = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        da_pl = wp.float32(0.0)
        if na_len2 > wp.float32(1.0e-20):
            na_u = na_raw / wp.sqrt(na_len2)
            da_pl = wp.dot(na_u, fa0)
            has_na = wp.int32(1)

        sdiag = pair_scene_diag[slot]
        scr_margin = wp.max(
            wp.float32(5.0e-4),
            wp.float32(2.0) * wp.float32(part_safe_eps[pa] + part_safe_eps[pb])
            + wp.float32(8.0e-6) * sdiag,
        )
        pad_f = wp.float32(best_d + part_safe_eps[pb] + wp.float64(1.0e-3)) + scr_margin
        q_lo = lo_af - wp.vec3f(pad_f, pad_f, pad_f)
        q_hi = hi_af + wp.vec3f(pad_f, pad_f, pad_f)

        bv_off = part_v_off[pb]
        bt_off = part_t_off[pb]
        b_flag_base = pair_tb_off[slot]
        best_df = wp.float32(best_d)
        scr_lim = best_df + scr_margin
        scr_lim2 = scr_lim * scr_lim
        pl_lim = scr_lim * wp.float32(1.0002) + wp.float32(1.0e-4)

        q = wp.mesh_query_aabb(part_mesh_id[pb], q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            if tri_b_flag[b_flag_base + tb_idx] == wp.uint8(0):
                continue
            tb = pack_tris_i32[bt_off + tb_idx]
            fb0 = pack_pts_f32[bv_off + tb[0]]
            fb1 = pack_pts_f32[bv_off + tb[1]]
            fb2 = pack_pts_f32[bv_off + tb[2]]
            lo_bf = wp.vec3f(
                wp.min(fb0[0], wp.min(fb1[0], fb2[0])),
                wp.min(fb0[1], wp.min(fb1[1], fb2[1])),
                wp.min(fb0[2], wp.min(fb1[2], fb2[2])),
            )
            hi_bf = wp.vec3f(
                wp.max(fb0[0], wp.max(fb1[0], fb2[0])),
                wp.max(fb0[1], wp.max(fb1[1], fb2[1])),
                wp.max(fb0[2], wp.max(fb1[2], fb2[2])),
            )
            if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > scr_lim2:
                continue
            if has_na != wp.int32(0):
                sa0 = wp.dot(na_u, fb0) - da_pl
                sa1 = wp.dot(na_u, fb1) - da_pl
                sa2 = wp.dot(na_u, fb2) - da_pl
                if wp.min(sa0, wp.min(sa1, sa2)) > pl_lim or wp.max(sa0, wp.max(sa1, sa2)) < -pl_lim:
                    continue
            nb_raw = wp.cross(fb1 - fb0, fb2 - fb0)
            nb_len2 = wp.dot(nb_raw, nb_raw)
            if nb_len2 > wp.float32(1.0e-20):
                nb_u = nb_raw / wp.sqrt(nb_len2)
                db_pl = wp.dot(nb_u, fb0)
                sb0 = wp.dot(nb_u, fa0) - db_pl
                sb1 = wp.dot(nb_u, fa1) - db_pl
                sb2 = wp.dot(nb_u, fa2) - db_pl
                if wp.min(sb0, wp.min(sb1, sb2)) > pl_lim or wp.max(sb0, wp.max(sb1, sb2)) < -pl_lim:
                    continue
            ov_f = wp.int32(1)
            if (
                hi_af[0] < lo_bf[0] - scr_margin
                or hi_bf[0] < lo_af[0] - scr_margin
                or hi_af[1] < lo_bf[1] - scr_margin
                or hi_bf[1] < lo_af[1] - scr_margin
                or hi_af[2] < lo_bf[2] - scr_margin
                or hi_bf[2] < lo_af[2] - scr_margin
            ):
                ov_f = wp.int32(0)
            if ov_f == wp.int32(0):
                d2_f32 = _tri_tri_dist_sq_f32_safe(fa0, fa1, fa2, fb0, fb1, fb2, wp.int32(0))
                if d2_f32 >= wp.float32(0.0) and d2_f32 > scr_lim2:
                    continue
            q_idx = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if q_idx < pair_cap:
                pair_queue[q_idx] = wp.vec3i(slot, ta_id, tb_idx)

    @wp.kernel(enable_backward=False)
    def _batch_tri_pair_fp64_refine_kernel(
        pair_queue: wp.array(dtype=wp.vec3i),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_delta: wp.array(dtype=wp.vec3d),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Pass-2 massively parallel exact FP64 triangle-pair refine (1 thread per emitted pair)."""
        gid = wp.tid()
        item = pair_queue[gid]
        slot = item[0]
        ub_idx = slot * wp.int32(3) + wp.int32(1)
        ex_idx = slot * wp.int32(3) + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        if best_d <= wp.float64(0.0):
            return

        pa = pair_pa[slot]
        pb = pair_pb[slot]
        ta = pack_tris_i32[part_t_off[pa] + item[1]]
        tb = pack_tris_i32[part_t_off[pb] + item[2]]
        av_off = part_v_off[pa]
        bv_off = part_v_off[pb]
        delta = pair_delta[slot]
        a0 = pack_verts_f64[av_off + ta[0]] + delta
        a1 = pack_verts_f64[av_off + ta[1]] + delta
        a2 = pack_verts_f64[av_off + ta[2]] + delta
        b0 = pack_verts_f64[bv_off + tb[0]]
        b1 = pack_verts_f64[bv_off + tb[1]]
        b2 = pack_verts_f64[bv_off + tb[2]]

        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        lo_b = wp.vec3d(
            wp.min(b0[0], wp.min(b1[0], b2[0])),
            wp.min(b0[1], wp.min(b1[1], b2[1])),
            wp.min(b0[2], wp.min(b1[2], b2[2])),
        )
        hi_b = wp.vec3d(
            wp.max(b0[0], wp.max(b1[0], b2[0])),
            wp.max(b0[1], wp.max(b1[1], b2[1])),
            wp.max(b0[2], wp.max(b1[2], b2[2])),
        )
        tol_ov = wp.float64(1.0e-12)
        best_d2 = best_d * best_d
        if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov:
            return
        ov = wp.int32(1)
        if (
            hi_a[0] < lo_b[0] - tol_ov
            or hi_b[0] < lo_a[0] - tol_ov
            or hi_a[1] < lo_b[1] - tol_ov
            or hi_b[1] < lo_a[1] - tol_ov
            or hi_a[2] < lo_b[2] - tol_ov
            or hi_b[2] < lo_a[2] - tol_ov
        ):
            ov = wp.int32(0)
        d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
        if d2 < best_d2:
            d_final = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d_final < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_final)
            if d_final < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_final)

    @wp.kernel(enable_backward=False)
    def _batch_rep_pen_screen_kernel(
        rep_pts_f64: wp.array(dtype=wp.vec3d),
        rep_slot: wp.array(dtype=wp.int32),
        rep_dst_part: wp.array(dtype=wp.int32),
        rep_max_r: wp.array(dtype=wp.float32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_orig: wp.array(dtype=wp.vec3d),
        part_lo: wp.array(dtype=wp.vec3d),
        part_hi: wp.array(dtype=wp.vec3d),
        part_surf_tol: wp.array(dtype=wp.float64),
        part_pen_mode: wp.array(dtype=wp.int32),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        out_max_pen: wp.array(dtype=wp.float64),
    ) -> None:
        """Single-launch Wave-B representative-vertex containment screen across all pairs."""
        tid = wp.tid()
        p = rep_pts_f64[tid]
        dst = rep_dst_part[tid]
        pm = part_pen_mode[dst]
        if pm == wp.int32(0):
            return
        dst_lo = part_lo[dst]
        dst_hi = part_hi[dst]
        box_eps = wp.float64(1.0e-7)
        if (
            p[0] <= dst_lo[0] + box_eps
            or p[0] >= dst_hi[0] - box_eps
            or p[1] <= dst_lo[1] + box_eps
            or p[1] >= dst_hi[1] - box_eps
            or p[2] <= dst_lo[2] + box_eps
            or p[2] >= dst_hi[2] - box_eps
        ):
            return
        rel = p - part_orig[dst]
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        max_r = rep_max_r[tid]
        mid = part_mesh_id[dst]
        if pm == wp.int32(3):
            wq = wp.mesh_query_point_sign_winding_number(
                mid, pf, max_r, wp.float32(2.0), wp.float32(0.5)
            )
            if wq.result:
                tb = pack_tris_i32[part_t_off[dst] + wq.face]
                dv_off = part_v_off[dst]
                d2 = _point_tri_dist_sq_f64(
                    p,
                    pack_verts_f64[dv_off + tb[0]],
                    pack_verts_f64[dv_off + tb[1]],
                    pack_verts_f64[dv_off + tb[2]],
                )
                d = wp.sqrt(wp.max(wp.float64(0.0), d2))
                slot = rep_slot[tid]
                if d > part_surf_tol[dst] and d > out_max_pen[slot]:
                    is_in = wp.int32(1) if wq.sign < wp.float32(0.0) else wp.int32(0)
                    if is_in == wp.int32(0):
                        wq_neg = wp.mesh_query_point_sign_winding_number(
                            mid, pf, max_r, wp.float32(2.0), wp.float32(-0.5001)
                        )
                        if wq_neg.result and wq_neg.sign > wp.float32(0.0):
                            is_in = wp.int32(1)
                    if is_in != wp.int32(0):
                        wp.atomic_max(out_max_pen, slot, d)
            return
        pq = wp.mesh_query_point_sign_parity(mid, pf, max_r, wp.int32(3), wp.float32(1.0e-3))
        if pq.result and pq.sign < wp.float32(0.0):
            tb = pack_tris_i32[part_t_off[dst] + pq.face]
            dv_off = part_v_off[dst]
            d2 = _point_tri_dist_sq_f64(
                p,
                pack_verts_f64[dv_off + tb[0]],
                pack_verts_f64[dv_off + tb[1]],
                pack_verts_f64[dv_off + tb[2]],
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            slot = rep_slot[tid]
            if d > part_surf_tol[dst] and d > out_max_pen[slot]:
                if pm == wp.int32(2):
                    wp.atomic_max(out_max_pen, slot, d)
                else:
                    wq = wp.mesh_query_point_sign_winding_number(
                        mid, pf, max_r, wp.float32(2.0), wp.float32(0.5)
                    )
                    if wq.result and wq.sign < wp.float32(0.0):
                        wp.atomic_max(out_max_pen, slot, d)

    @wp.kernel(enable_backward=False)
    def _mega_pose_vert_ub_kernel(
        n_pairs: wp.int32,
        pair_work_off: wp.array(dtype=wp.int32),
        pair_g_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        pair_nsamp: wp.array(dtype=wp.int32),
        part_v_off: wp.array(dtype=wp.int32),
        part_v_cnt: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_lof: wp.array(dtype=wp.vec3f),
        part_hif: wp.array(dtype=wp.vec3f),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        pose_meta_f32: wp.array(dtype=wp.float32),
        rad_cap_f32: wp.float32,
        skip_if_below: wp.float64,
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Multi-pair mega-batched vertex upper-bound seed for arbitrary/unbounded max_dist_mm."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(pair_work_off, n_pairs, gid)
        rem = gid - pair_work_off[m]
        ns = pair_nsamp[m]
        p_loc = rem // ns
        sid = rem - p_loc * ns
        g = pair_g_off[m] + p_loc

        ub_idx = g * wp.int32(3) + wp.int32(1)
        cur_ub = bounds_flat[ub_idx]
        if cur_ub <= wp.float64(1.0e-7) or cur_ub <= skip_if_below:
            return

        pa = pair_pa[m]
        pb = pair_pb[m]
        nv = part_v_cnt[pa]
        if nv <= wp.int32(0):
            return
        vid = sid
        if ns < nv:
            vid = wp.int32((wp.int64(sid) * wp.int64(nv)) // wp.int64(ns))
        gvid = part_v_off[pa] + vid

        xb = g * wp.int32(4)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]
        pf = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[gvid])

        mb = g * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f32 = pose_meta_f32[mb + wp.int32(1)]
        cur_ub_clamped = wp.min(cur_ub, wp.float64(max_q_f32))
        q_rad = wp.min(
            wp.min(max_q_f32, rad_cap_f32),
            wp.float32(cur_ub_clamped) * wp.float32(1.00002) + q_eps_f32,
        )
        if _aabb_gap_sq_f32(pf, pf, part_lof[pb], part_hif[pb]) > q_rad * q_rad:
            return

        pq = wp.mesh_query_point_no_sign(part_mesh_id[pb], pf, q_rad)
        if pq.result:
            r0 = pose_xform_f64[xb]
            r1 = pose_xform_f64[xb + wp.int32(1)]
            r2 = pose_xform_f64[xb + wp.int32(2)]
            t_d = pose_xform_f64[xb + wp.int32(3)]
            p_dst = _xform_pt_f64(r0, r1, r2, t_d, pack_verts_f64[gvid])
            tb = pack_tris_i32[part_t_off[pb] + pq.face]
            vb_off = part_v_off[pb]
            d2 = _point_tri_dist_sq_f64(
                p_dst,
                pack_verts_f64[vb_off + tb[0]],
                pack_verts_f64[vb_off + tb[1]],
                pack_verts_f64[vb_off + tb[2]],
            )
            d = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d)

    @wp.kernel(enable_backward=False)
    def _mega_pose_coarse_emit_kernel(
        n_pairs: wp.int32,
        pair_work_off: wp.array(dtype=wp.int32),
        pair_g_off: wp.array(dtype=wp.int32),
        pair_pa: wp.array(dtype=wp.int32),
        pair_pb: wp.array(dtype=wp.int32),
        part_c_off: wp.array(dtype=wp.int32),
        part_c_cnt: wp.array(dtype=wp.int32),
        part_f_off: wp.array(dtype=wp.int32),
        pack_coarse_center: wp.array(dtype=wp.vec3f),
        pack_coarse_half: wp.array(dtype=wp.vec3f),
        pack_coarse_fstart: wp.array(dtype=wp.int32),
        pack_coarse_fcount: wp.array(dtype=wp.int32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_lof: wp.array(dtype=wp.vec3f),
        part_hif: wp.array(dtype=wp.vec3f),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_fine: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Multi-pair mega-batched Stage 3a-1 coarse cluster BVH OBB pre-cull."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(pair_work_off, n_pairs, gid)
        rem = gid - pair_work_off[m]
        pa = pair_pa[m]
        pb = pair_pb[m]
        nc = part_c_cnt[pa]
        p_loc = rem // nc
        cid_loc = rem - p_loc * nc
        g = pair_g_off[m] + p_loc

        base_b = g * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        xb = g * wp.int32(4)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        cid = part_c_off[pa] + cid_loc
        c_loc = pack_coarse_center[cid]
        h_loc = pack_coarse_half[cid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        mb = g * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_c, hi_c, part_lof[pb], part_hif[pb]) > q_pad_f * q_pad_f:
            return

        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(part_mesh_id[pb], lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            fs = part_f_off[pa] + pack_coarse_fstart[cid]
            fc = pack_coarse_fcount[cid]
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), fc)
            for j in range(fc):
                idx_j = slot + j
                if idx_j >= wp.int32(0) and idx_j < max_out:
                    out_fine[idx_j] = wp.vec2i(g, fs + j)

    @wp.kernel(enable_backward=False)
    def _mega_pose_fine_emit_kernel(
        cand_fine: wp.array(dtype=wp.vec2i),
        slot_pb: wp.array(dtype=wp.int32),
        pack_fine_center: wp.array(dtype=wp.vec3f),
        pack_fine_half: wp.array(dtype=wp.vec3f),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_lof: wp.array(dtype=wp.vec3f),
        part_hif: wp.array(dtype=wp.vec3f),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_active: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Multi-pair mega-batched Stage 3a-2 fine leaf cluster BVH pre-cull."""
        gid = wp.tid()
        rec = cand_fine[gid]
        g = rec[0]
        fid = rec[1]

        base_b = g * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        pb = slot_pb[g]
        xb = g * wp.int32(4)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        c_loc = pack_fine_center[fid]
        h_loc = pack_fine_half[fid]
        c_b = _xform_pt_f32(rf0, rf1, rf2, tf_rel, c_loc)
        h_b = wp.vec3f(
            wp.abs(rf0[0]) * h_loc[0] + wp.abs(rf0[1]) * h_loc[1] + wp.abs(rf0[2]) * h_loc[2],
            wp.abs(rf1[0]) * h_loc[0] + wp.abs(rf1[1]) * h_loc[1] + wp.abs(rf1[2]) * h_loc[2],
            wp.abs(rf2[0]) * h_loc[0] + wp.abs(rf2[1]) * h_loc[1] + wp.abs(rf2[2]) * h_loc[2],
        )
        lo_c = c_b - h_b
        hi_c = c_b + h_b

        mb = g * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_c, hi_c, part_lof[pb], part_hif[pb]) > q_pad_f * q_pad_f:
            return

        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(part_mesh_id[pb], lo_c - pad_v, hi_c + pad_v)
        tb_idx = wp.int32(0)
        if wp.mesh_query_aabb_next(q, tb_idx):
            if out_cnt[0] >= wp.int32(1_000_000_000):
                return
            slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_out:
                out_active[slot] = wp.vec2i(g, fid)

    @wp.kernel(enable_backward=False)
    def _mega_pose_bvh_plane_emit_kernel(
        active_fine: wp.array(dtype=wp.vec2i),
        slot_pa: wp.array(dtype=wp.int32),
        slot_pb: wp.array(dtype=wp.int32),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_st_off: wp.array(dtype=wp.int32),
        part_pl_off: wp.array(dtype=wp.int32),
        part_mesh_id: wp.array(dtype=wp.uint64),
        part_lof: wp.array(dtype=wp.vec3f),
        part_hif: wp.array(dtype=wp.vec3f),
        pack_leaf_start: wp.array(dtype=wp.int32),
        pack_leaf_count: wp.array(dtype=wp.int32),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        pack_sorted_tris: wp.array(dtype=wp.vec3i),
        pack_sorted_tri_n: wp.array(dtype=wp.vec3f),
        pack_tri_pl: wp.array(dtype=wp.vec4f),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        active_cnt: wp.array(dtype=wp.int32),
        max_pairs: wp.int32,
        pair_cnt: wp.array(dtype=wp.int32),
        pair_out: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Multi-pair mega-batched Stage 3b BVH walk + Plane-B-first + Plane-A reject."""
        gid = wp.tid()
        widx = gid // wp.int32(4)
        lane = gid - widx * wp.int32(4)
        rec = active_fine[widx]
        g = rec[0]
        fid = rec[1]
        if lane >= pack_leaf_count[fid]:
            return
        tid_loc = pack_leaf_start[fid] + lane

        base_b = g * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        pa = slot_pa[g]
        pb = slot_pb[g]
        av_off = part_v_off[pa]
        bv_off = part_v_off[pb]
        bt_off = part_t_off[pb]
        bpl_off = part_pl_off[pb]
        tid_glob = part_st_off[pa] + tid_loc

        xb = g * wp.int32(4)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = pack_sorted_tris[tid_glob]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[2]])
        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )

        mb = g * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_af, hi_af, part_lof[pb], part_hif[pb]) > q_pad_f * q_pad_f:
            return

        zero_f = wp.float32(0.0)
        pad_v = wp.vec3f(q_pad_f, q_pad_f, q_pad_f)
        q = wp.mesh_query_aabb(part_mesh_id[pb], lo_af - pad_v, hi_af + pad_v)
        tb_idx = wp.int32(0)
        counted = wp.int32(0)
        has_na = wp.int32(0)
        na_unit = wp.vec3f(zero_f, zero_f, zero_f)
        scr_f = best_df * wp.float32(1.00002) + f32_margin

        while wp.mesh_query_aabb_next(q, tb_idx):
            if counted == wp.int32(0):
                wp.atomic_add(active_cnt, g, wp.int32(1))
                counted = wp.int32(1)
                na_loc = pack_sorted_tri_n[tid_glob]
                if wp.dot(na_loc, na_loc) > wp.float32(0.5):
                    has_na = wp.int32(1)
                    na_unit = _rot_vec_f32(rf0, rf1, rf2, na_loc)

            pl_b = pack_tri_pl[bpl_off + tb_idx]
            if pl_b[0] * pl_b[0] + pl_b[1] * pl_b[1] + pl_b[2] * pl_b[2] > wp.float32(0.5):
                da0 = a0f[0] * pl_b[0] + a0f[1] * pl_b[1] + a0f[2] * pl_b[2] + pl_b[3]
                da1 = a1f[0] * pl_b[0] + a1f[1] * pl_b[1] + a1f[2] * pl_b[2] + pl_b[3]
                da2 = a2f[0] * pl_b[0] + a2f[1] * pl_b[1] + a2f[2] * pl_b[2] + pl_b[3]
                if wp.min(da0, wp.min(da1, da2)) > scr_f or wp.max(da0, wp.max(da1, da2)) < -scr_f:
                    continue

            if has_na != wp.int32(0):
                tb = pack_tris_i32[bt_off + tb_idx]
                db0 = wp.dot(pack_pts_f32[bv_off + tb[0]] - a0f, na_unit)
                db1 = wp.dot(pack_pts_f32[bv_off + tb[1]] - a0f, na_unit)
                db2 = wp.dot(pack_pts_f32[bv_off + tb[2]] - a0f, na_unit)
                if wp.min(db0, wp.min(db1, db2)) > scr_f or wp.max(db0, wp.max(db1, db2)) < -scr_f:
                    continue

            if pair_cnt[0] >= wp.int32(33_554_433):
                return
            slot = wp.atomic_add(pair_cnt, wp.int32(0), wp.int32(1))
            if slot >= wp.int32(0) and slot < max_pairs:
                pair_out[slot] = wp.vec3i(g, tid_loc, tb_idx)

    @wp.kernel(enable_backward=False)
    def _mega_pose_fp32_filter_kernel(
        raw_pairs: wp.array(dtype=wp.vec3i),
        slot_pa: wp.array(dtype=wp.int32),
        slot_pb: wp.array(dtype=wp.int32),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_st_off: wp.array(dtype=wp.int32),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        pack_sorted_tris: wp.array(dtype=wp.vec3i),
        pose_xform_f32: wp.array(dtype=wp.vec3f),
        pose_meta_f32: wp.array(dtype=wp.float32),
        bounds_flat: wp.array(dtype=wp.float64),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_pairs: wp.array(dtype=wp.vec3i),
    ) -> None:
        """Multi-pair mega-batched Stage 3c zero-BVH FP32 AABB + safe tri-tri filter."""
        idx = wp.tid()
        rec = raw_pairs[idx]
        g = rec[0]
        tid_loc = rec[1]
        tb_idx = rec[2]

        base_b = g * wp.int32(3)
        best_d = wp.min(bounds_flat[base_b + wp.int32(1)], bounds_flat[base_b + wp.int32(2)])
        if best_d <= wp.float64(0.0):
            return

        pa = slot_pa[g]
        pb = slot_pb[g]
        av_off = part_v_off[pa]
        bv_off = part_v_off[pb]
        xb = g * wp.int32(4)
        rf0 = pose_xform_f32[xb]
        rf1 = pose_xform_f32[xb + wp.int32(1)]
        rf2 = pose_xform_f32[xb + wp.int32(2)]
        tf_rel = pose_xform_f32[xb + wp.int32(3)]

        ta = pack_sorted_tris[part_st_off[pa] + tid_loc]
        a0f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[0]])
        a1f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[1]])
        a2f = _xform_pt_f32(rf0, rf1, rf2, tf_rel, pack_pts_f32[av_off + ta[2]])
        tb = pack_tris_i32[part_t_off[pb] + tb_idx]
        b0f = pack_pts_f32[bv_off + tb[0]]
        b1f = pack_pts_f32[bv_off + tb[1]]
        b2f = pack_pts_f32[bv_off + tb[2]]

        mb = g * wp.int32(4)
        max_q_f32 = pose_meta_f32[mb]
        q_eps_f = pose_meta_f32[mb + wp.int32(1)]
        f32_margin = pose_meta_f32[mb + wp.int32(2)]
        best_df = wp.float32(wp.min(best_d, wp.float64(max_q_f32)))
        scr_f = best_df * wp.float32(1.00002) + f32_margin
        scr_f2 = scr_f * scr_f

        lo_af = wp.vec3f(
            wp.min(a0f[0], wp.min(a1f[0], a2f[0])),
            wp.min(a0f[1], wp.min(a1f[1], a2f[1])),
            wp.min(a0f[2], wp.min(a1f[2], a2f[2])),
        )
        hi_af = wp.vec3f(
            wp.max(a0f[0], wp.max(a1f[0], a2f[0])),
            wp.max(a0f[1], wp.max(a1f[1], a2f[1])),
            wp.max(a0f[2], wp.max(a1f[2], a2f[2])),
        )
        lo_bf = wp.vec3f(
            wp.min(b0f[0], wp.min(b1f[0], b2f[0])),
            wp.min(b0f[1], wp.min(b1f[1], b2f[1])),
            wp.min(b0f[2], wp.min(b1f[2], b2f[2])),
        )
        hi_bf = wp.vec3f(
            wp.max(b0f[0], wp.max(b1f[0], b2f[0])),
            wp.max(b0f[1], wp.max(b1f[1], b2f[1])),
            wp.max(b0f[2], wp.max(b1f[2], b2f[2])),
        )
        q_pad_f = best_df * wp.float32(1.00002) + q_eps_f
        if _aabb_gap_sq_f32(lo_af, hi_af, lo_bf, hi_bf) > q_pad_f * q_pad_f:
            return
        may_ov = wp.int32(1)
        if (
            hi_af[0] < lo_bf[0] - q_eps_f
            or hi_bf[0] < lo_af[0] - q_eps_f
            or hi_af[1] < lo_bf[1] - q_eps_f
            or hi_bf[1] < lo_af[1] - q_eps_f
            or hi_af[2] < lo_bf[2] - q_eps_f
            or hi_bf[2] < lo_af[2] - q_eps_f
        ):
            may_ov = wp.int32(0)
        if may_ov != wp.int32(0):
            # 2-face-plane + 6-outward-edge-normal SAT clears AABB-overlapping non-intersecting pairs!
            ea0 = a1f - a0f
            ea1 = a2f - a1f
            ea2 = a0f - a2f
            na = wp.cross(ea0, a2f - a0f)
            na_l2 = wp.dot(na, na)
            if na_l2 > wp.float32(1.0e-18):
                na_u = na * (wp.float32(1.0) / wp.sqrt(na_l2))
                db0 = wp.dot(b0f - a0f, na_u)
                db1 = wp.dot(b1f - a0f, na_u)
                db2 = wp.dot(b2f - a0f, na_u)
                min_db = wp.min(db0, wp.min(db1, db2))
                max_db = wp.max(db0, wp.max(db1, db2))
                if min_db > scr_f or max_db < -scr_f:
                    return
                if min_db > f32_margin or max_db < -f32_margin:
                    may_ov = wp.int32(0)
                else:
                    el2 = wp.dot(ea0, ea0)
                    if el2 > wp.float32(1.0e-18):
                        m0 = wp.cross(ea0, na_u) * (wp.float32(1.0) / wp.sqrt(el2))
                        mg = wp.min(wp.dot(b0f - a0f, m0), wp.min(wp.dot(b1f - a0f, m0), wp.dot(b2f - a0f, m0)))
                        if mg > scr_f:
                            return
                        if mg > f32_margin:
                            may_ov = wp.int32(0)
                    if may_ov != wp.int32(0):
                        el2 = wp.dot(ea1, ea1)
                        if el2 > wp.float32(1.0e-18):
                            m1 = wp.cross(ea1, na_u) * (wp.float32(1.0) / wp.sqrt(el2))
                            mg = wp.min(wp.dot(b0f - a1f, m1), wp.min(wp.dot(b1f - a1f, m1), wp.dot(b2f - a1f, m1)))
                            if mg > scr_f:
                                return
                            if mg > f32_margin:
                                may_ov = wp.int32(0)
                    if may_ov != wp.int32(0):
                        el2 = wp.dot(ea2, ea2)
                        if el2 > wp.float32(1.0e-18):
                            m2 = wp.cross(ea2, na_u) * (wp.float32(1.0) / wp.sqrt(el2))
                            mg = wp.min(wp.dot(b0f - a2f, m2), wp.min(wp.dot(b1f - a2f, m2), wp.dot(b2f - a2f, m2)))
                            if mg > scr_f:
                                return
                            if mg > f32_margin:
                                may_ov = wp.int32(0)
            if may_ov != wp.int32(0):
                eb0 = b1f - b0f
                eb1 = b2f - b1f
                eb2 = b0f - b2f
                nb = wp.cross(eb0, b2f - b0f)
                nb_l2 = wp.dot(nb, nb)
                if nb_l2 > wp.float32(1.0e-18):
                    nb_u = nb * (wp.float32(1.0) / wp.sqrt(nb_l2))
                    da0 = wp.dot(a0f - b0f, nb_u)
                    da1 = wp.dot(a1f - b0f, nb_u)
                    da2 = wp.dot(a2f - b0f, nb_u)
                    min_da = wp.min(da0, wp.min(da1, da2))
                    max_da = wp.max(da0, wp.max(da1, da2))
                    if min_da > scr_f or max_da < -scr_f:
                        return
                    if min_da > f32_margin or max_da < -f32_margin:
                        may_ov = wp.int32(0)
                    else:
                        el2 = wp.dot(eb0, eb0)
                        if el2 > wp.float32(1.0e-18):
                            m0 = wp.cross(eb0, nb_u) * (wp.float32(1.0) / wp.sqrt(el2))
                            mg = wp.min(wp.dot(a0f - b0f, m0), wp.min(wp.dot(a1f - b0f, m0), wp.dot(a2f - b0f, m0)))
                            if mg > scr_f:
                                return
                            if mg > f32_margin:
                                may_ov = wp.int32(0)
                        if may_ov != wp.int32(0):
                            el2 = wp.dot(eb1, eb1)
                            if el2 > wp.float32(1.0e-18):
                                m1 = wp.cross(eb1, nb_u) * (wp.float32(1.0) / wp.sqrt(el2))
                                mg = wp.min(wp.dot(a0f - b1f, m1), wp.min(wp.dot(a1f - b1f, m1), wp.dot(a2f - b1f, m1)))
                                if mg > scr_f:
                                    return
                                if mg > f32_margin:
                                    may_ov = wp.int32(0)
                        if may_ov != wp.int32(0):
                            el2 = wp.dot(eb2, eb2)
                            if el2 > wp.float32(1.0e-18):
                                m2 = wp.cross(eb2, nb_u) * (wp.float32(1.0) / wp.sqrt(el2))
                                mg = wp.min(wp.dot(a0f - b2f, m2), wp.min(wp.dot(a1f - b2f, m2), wp.dot(a2f - b2f, m2)))
                                if mg > scr_f:
                                    return
                                if mg > f32_margin:
                                    may_ov = wp.int32(0)
        if may_ov == wp.int32(0):
            d2_f = _tri_tri_dist_sq_f32_safe(a0f, a1f, a2f, b0f, b1f, b2f, wp.int32(0))
            if d2_f >= wp.float32(0.0) and d2_f > scr_f2:
                return
        slot = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
        if slot >= wp.int32(0) and slot < max_out:
            out_pairs[slot] = rec

    @wp.kernel(enable_backward=False)
    def _mega_pose_fp64_refine_kernel(
        pair_queue: wp.array(dtype=wp.vec3i),
        slot_pa: wp.array(dtype=wp.int32),
        slot_pb: wp.array(dtype=wp.int32),
        part_v_off: wp.array(dtype=wp.int32),
        part_t_off: wp.array(dtype=wp.int32),
        part_st_off: wp.array(dtype=wp.int32),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        pack_sorted_tris: wp.array(dtype=wp.vec3i),
        pose_xform_f64: wp.array(dtype=wp.vec3d),
        bounds_flat: wp.array(dtype=wp.float64),
    ) -> None:
        """Multi-pair mega-batched Stage 3d exact FP64 triangle-pair refine."""
        idx = wp.tid()
        rec = pair_queue[idx]
        g = rec[0]
        tid_loc = rec[1]
        tb_idx = rec[2]

        base_b = g * wp.int32(3)
        ub_idx = base_b + wp.int32(1)
        ex_idx = base_b + wp.int32(2)
        best_d = wp.min(bounds_flat[ub_idx], bounds_flat[ex_idx])
        zero_d = wp.float64(0.0)
        if best_d <= zero_d:
            return

        pa = slot_pa[g]
        pb = slot_pb[g]
        av_off = part_v_off[pa]
        bv_off = part_v_off[pb]
        xb = g * wp.int32(4)
        r0 = pose_xform_f64[xb]
        r1 = pose_xform_f64[xb + wp.int32(1)]
        r2 = pose_xform_f64[xb + wp.int32(2)]
        t_d = pose_xform_f64[xb + wp.int32(3)]

        ta = pack_sorted_tris[part_st_off[pa] + tid_loc]
        a0 = _xform_pt_f64(r0, r1, r2, t_d, pack_verts_f64[av_off + ta[0]])
        a1 = _xform_pt_f64(r0, r1, r2, t_d, pack_verts_f64[av_off + ta[1]])
        a2 = _xform_pt_f64(r0, r1, r2, t_d, pack_verts_f64[av_off + ta[2]])
        tb = pack_tris_i32[part_t_off[pb] + tb_idx]
        b0 = pack_verts_f64[bv_off + tb[0]]
        b1 = pack_verts_f64[bv_off + tb[1]]
        b2 = pack_verts_f64[bv_off + tb[2]]

        lo_a = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(a0[0], wp.max(a1[0], a2[0])),
            wp.max(a0[1], wp.max(a1[1], a2[1])),
            wp.max(a0[2], wp.max(a1[2], a2[2])),
        )
        lo_b = wp.vec3d(
            wp.min(b0[0], wp.min(b1[0], b2[0])),
            wp.min(b0[1], wp.min(b1[1], b2[1])),
            wp.min(b0[2], wp.min(b1[2], b2[2])),
        )
        hi_b = wp.vec3d(
            wp.max(b0[0], wp.max(b1[0], b2[0])),
            wp.max(b0[1], wp.max(b1[1], b2[1])),
            wp.max(b0[2], wp.max(b1[2], b2[2])),
        )
        tol_ov = wp.float64(1.0e-12)
        best_d2 = best_d * best_d
        if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) > best_d2 + tol_ov:
            return
        ov = wp.int32(1)
        if (
            hi_a[0] < lo_b[0] - tol_ov
            or hi_b[0] < lo_a[0] - tol_ov
            or hi_a[1] < lo_b[1] - tol_ov
            or hi_b[1] < lo_a[1] - tol_ov
            or hi_a[2] < lo_b[2] - tol_ov
            or hi_b[2] < lo_a[2] - tol_ov
        ):
            ov = wp.int32(0)
        d2 = _tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, ov)
        if d2 < best_d2:
            d_final = wp.sqrt(wp.max(zero_d, d2))
            if d_final < bounds_flat[ex_idx]:
                wp.atomic_min(bounds_flat, ex_idx, d_final)
            if d_final < bounds_flat[ub_idx]:
                wp.atomic_min(bounds_flat, ub_idx, d_final)

    @wp.kernel(enable_backward=False)
    def _mega_batch_tri_hilbert_u64_kernel(
        n_miss: wp.int32,
        m_st_off: wp.array(dtype=wp.int32),
        m_v_off: wp.array(dtype=wp.int32),
        m_t_off: wp.array(dtype=wp.int32),
        m_nt: wp.array(dtype=wp.int32),
        m_lo_rel: wp.array(dtype=wp.vec3f),
        m_inv_span: wp.array(dtype=wp.vec3f),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        out_keys: wp.array(dtype=wp.uint64),
        out_vals: wp.array(dtype=wp.int32),
    ) -> None:
        """Compute batched (part_m << 30 | hilbert30) keys for one-shot multi-part CUB radix sort."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(m_st_off, n_miss, gid)
        tid_loc = gid - m_st_off[m]
        nt = m_nt[m]
        if nt <= wp.int32(512):
            h30 = tid_loc
        else:
            t = pack_tris_i32[m_t_off[m] + tid_loc]
            vo = m_v_off[m]
            p0 = pack_pts_f32[vo + t[0]]
            p1 = pack_pts_f32[vo + t[1]]
            p2 = pack_pts_f32[vo + t[2]]
            cx = wp.float32(0.5) * (
                wp.min(p0[0], wp.min(p1[0], p2[0])) + wp.max(p0[0], wp.max(p1[0], p2[0]))
            )
            cy = wp.float32(0.5) * (
                wp.min(p0[1], wp.min(p1[1], p2[1])) + wp.max(p0[1], wp.max(p1[1], p2[1]))
            )
            cz = wp.float32(0.5) * (
                wp.min(p0[2], wp.min(p1[2], p2[2])) + wp.max(p0[2], wp.max(p1[2], p2[2]))
            )
            lo = m_lo_rel[m]
            inv = m_inv_span[m]
            qx = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cx - lo[0]) * inv[0])))
            qy = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cy - lo[1]) * inv[1])))
            qz = wp.int32(wp.min(wp.float32(1023.0), wp.max(wp.float32(0.0), (cz - lo[2]) * inv[2])))
            h30 = _hilbert3d_10bit_i32(qx, qy, qz)
        out_keys[gid] = (wp.uint64(m) << wp.uint64(30)) | wp.uint64(h30)
        out_vals[gid] = tid_loc

    @wp.kernel(enable_backward=False)
    def _mega_batch_permute_tris_n_slab_kernel(
        n_miss: wp.int32,
        st_base: wp.int32,
        m_st_off: wp.array(dtype=wp.int32),
        m_v_off: wp.array(dtype=wp.int32),
        m_t_off: wp.array(dtype=wp.int32),
        order_vals: wp.array(dtype=wp.int32),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        out_pack_s_tris: wp.array(dtype=wp.vec3i),
        out_pack_s_tri_n: wp.array(dtype=wp.vec3f),
    ) -> None:
        """Write Hilbert-sorted triangles & FP64-derived unit normals directly into mstate slabs."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(m_st_off, n_miss, gid)
        src_tid = order_vals[gid]
        t = pack_tris_i32[m_t_off[m] + src_tid]
        dst_idx = st_base + gid
        out_pack_s_tris[dst_idx] = t
        vo = m_v_off[m]
        v0 = pack_verts_f64[vo + t[0]]
        v1 = pack_verts_f64[vo + t[1]]
        v2 = pack_verts_f64[vo + t[2]]
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        l0 = wp.sqrt(_dot3d(e0, e0))
        l1 = wp.sqrt(_dot3d(e1, e1))
        l2 = wp.sqrt(_dot3d(e2, e2))
        n_raw = _cross3d(e0, v2 - v0)
        n_len = wp.sqrt(_dot3d(n_raw, n_raw))
        if (
            n_len > wp.float64(1.0e-12)
            and l0 > wp.float64(1.0e-9)
            and l1 > wp.float64(1.0e-9)
            and l2 > wp.float64(1.0e-9)
        ):
            nu = n_raw / n_len
            out_pack_s_tri_n[dst_idx] = wp.vec3f(
                wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2])
            )
        else:
            out_pack_s_tri_n[dst_idx] = wp.vec3f(
                wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
            )

    @wp.kernel(enable_backward=False)
    def _mega_batch_build_fine_clusters_slab_kernel(
        n_miss: wp.int32,
        st_base: wp.int32,
        f_base: wp.int32,
        leaf_size: wp.int32,
        m_f_off: wp.array(dtype=wp.int32),
        m_st_off: wp.array(dtype=wp.int32),
        m_v_off: wp.array(dtype=wp.int32),
        m_nt: wp.array(dtype=wp.int32),
        m_pad_half: wp.array(dtype=wp.float32),
        pack_pts_f32: wp.array(dtype=wp.vec3f),
        pack_s_tris: wp.array(dtype=wp.vec3i),
        out_f_center: wp.array(dtype=wp.vec3f),
        out_f_half: wp.array(dtype=wp.vec3f),
        out_l_start: wp.array(dtype=wp.int32),
        out_l_count: wp.array(dtype=wp.int32),
    ) -> None:
        """Build fine cluster AABBs directly into mstate slabs for all cold qa parts in one launch."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(m_f_off, n_miss, gid)
        fi_loc = gid - m_f_off[m]
        start = fi_loc * leaf_size
        nt = m_nt[m]
        cnt = wp.min(leaf_size, nt - start)
        dst_f = f_base + gid
        out_l_start[dst_f] = start
        out_l_count[dst_f] = cnt
        s_off = st_base + m_st_off[m] + start
        vo = m_v_off[m]
        t0 = pack_s_tris[s_off]
        p = pack_pts_f32[vo + t0[0]]
        lo_x = p[0]
        lo_y = p[1]
        lo_z = p[2]
        hi_x = p[0]
        hi_y = p[1]
        hi_z = p[2]
        for k in range(cnt):
            tk = pack_s_tris[s_off + k]
            q0 = pack_pts_f32[vo + tk[0]]
            q1 = pack_pts_f32[vo + tk[1]]
            q2 = pack_pts_f32[vo + tk[2]]
            lo_x = wp.min(lo_x, wp.min(q0[0], wp.min(q1[0], q2[0])))
            lo_y = wp.min(lo_y, wp.min(q0[1], wp.min(q1[1], q2[1])))
            lo_z = wp.min(lo_z, wp.min(q0[2], wp.min(q1[2], q2[2])))
            hi_x = wp.max(hi_x, wp.max(q0[0], wp.max(q1[0], q2[0])))
            hi_y = wp.max(hi_y, wp.max(q0[1], wp.max(q1[1], q2[1])))
            hi_z = wp.max(hi_z, wp.max(q0[2], wp.max(q1[2], q2[2])))
        mx = wp.float32(0.5) * (lo_x + hi_x)
        my = wp.float32(0.5) * (lo_y + hi_y)
        mz = wp.float32(0.5) * (lo_z + hi_z)
        pad = m_pad_half[m]
        out_f_center[dst_f] = wp.vec3f(mx, my, mz)
        out_f_half[dst_f] = wp.vec3f(
            wp.max(hi_x - mx, mx - lo_x) + pad,
            wp.max(hi_y - my, my - lo_y) + pad,
            wp.max(hi_z - mz, mz - lo_z) + pad,
        )

    @wp.kernel(enable_backward=False)
    def _mega_batch_build_coarse_clusters_slab_kernel(
        n_miss: wp.int32,
        f_base: wp.int32,
        c_base: wp.int32,
        group_size: wp.int32,
        m_c_off: wp.array(dtype=wp.int32),
        m_f_off: wp.array(dtype=wp.int32),
        m_nf: wp.array(dtype=wp.int32),
        m_pad_half: wp.array(dtype=wp.float32),
        pack_f_center: wp.array(dtype=wp.vec3f),
        pack_f_half: wp.array(dtype=wp.vec3f),
        out_c_center: wp.array(dtype=wp.vec3f),
        out_c_half: wp.array(dtype=wp.vec3f),
        out_c_fstart: wp.array(dtype=wp.int32),
        out_c_fcount: wp.array(dtype=wp.int32),
    ) -> None:
        """Build coarse cluster AABBs directly into mstate slabs for all cold qa parts in one launch."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(m_c_off, n_miss, gid)
        ci_loc = gid - m_c_off[m]
        fstart = ci_loc * group_size
        fcnt = wp.min(group_size, m_nf[m] - fstart)
        dst_c = c_base + gid
        out_c_fstart[dst_c] = fstart
        out_c_fcount[dst_c] = fcnt
        fb = f_base + m_f_off[m] + fstart
        c0 = pack_f_center[fb]
        h0 = pack_f_half[fb]
        lo_x = c0[0] - h0[0]
        lo_y = c0[1] - h0[1]
        lo_z = c0[2] - h0[2]
        hi_x = c0[0] + h0[0]
        hi_y = c0[1] + h0[1]
        hi_z = c0[2] + h0[2]
        for k in range(wp.int32(1), fcnt):
            ck = pack_f_center[fb + k]
            hk = pack_f_half[fb + k]
            lo_x = wp.min(lo_x, ck[0] - hk[0])
            lo_y = wp.min(lo_y, ck[1] - hk[1])
            lo_z = wp.min(lo_z, ck[2] - hk[2])
            hi_x = wp.max(hi_x, ck[0] + hk[0])
            hi_y = wp.max(hi_y, ck[1] + hk[1])
            hi_z = wp.max(hi_z, ck[2] + hk[2])
        mx = wp.float32(0.5) * (lo_x + hi_x)
        my = wp.float32(0.5) * (lo_y + hi_y)
        mz = wp.float32(0.5) * (lo_z + hi_z)
        pad = m_pad_half[m]
        out_c_center[dst_c] = wp.vec3f(mx, my, mz)
        out_c_half[dst_c] = wp.vec3f(
            wp.max(hi_x - mx, mx - lo_x) + pad,
            wp.max(hi_y - my, my - lo_y) + pad,
            wp.max(hi_z - mz, mz - lo_z) + pad,
        )

    @wp.kernel(enable_backward=False)
    def _mega_batch_build_tri_planes_slab_kernel(
        n_miss: wp.int32,
        pl_base: wp.int32,
        m_pl_off: wp.array(dtype=wp.int32),
        m_v_off: wp.array(dtype=wp.int32),
        m_t_off: wp.array(dtype=wp.int32),
        m_orig: wp.array(dtype=wp.vec3d),
        pack_verts_f64: wp.array(dtype=wp.vec3d),
        pack_tris_i32: wp.array(dtype=wp.vec3i),
        out_pack_tri_pl: wp.array(dtype=wp.vec4f),
    ) -> None:
        """Compute FP64-derived centered plane vec4f directly into mstate.pack_tri_pl for all cold qb parts."""
        gid = wp.tid()
        m = _bsearch_prefix_i32(m_pl_off, n_miss, gid)
        tid_loc = gid - m_pl_off[m]
        t = pack_tris_i32[m_t_off[m] + tid_loc]
        vo = m_v_off[m]
        v0 = pack_verts_f64[vo + t[0]]
        v1 = pack_verts_f64[vo + t[1]]
        v2 = pack_verts_f64[vo + t[2]]
        e0 = v1 - v0
        e1 = v2 - v1
        e2 = v0 - v2
        l0 = wp.sqrt(_dot3d(e0, e0))
        l1 = wp.sqrt(_dot3d(e1, e1))
        l2 = wp.sqrt(_dot3d(e2, e2))
        n_raw = _cross3d(e0, v2 - v0)
        n_len = wp.sqrt(_dot3d(n_raw, n_raw))
        if (
            n_len > wp.float64(1.0e-12)
            and l0 > wp.float64(1.0e-9)
            and l1 > wp.float64(1.0e-9)
            and l2 > wp.float64(1.0e-9)
        ):
            nu = n_raw / n_len
            d_pl = -_dot3d(v0 - m_orig[m], nu)
            out_pack_tri_pl[pl_base + gid] = wp.vec4f(
                wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2]), wp.float32(d_pl)
            )
        else:
            out_pack_tri_pl[pl_base + gid] = wp.vec4f(
                wp.float32(0.0), wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
            )

    @wp.kernel(enable_backward=False)
    def _mega_pose_validate_broadphase_f64_kernel(
        raw_T_f64: wp.array(dtype=wp.float64),
        pose_qa: wp.array(dtype=wp.int32),
        pose_qb: wp.array(dtype=wp.int32),
        pose_sw: wp.array(dtype=wp.uint8),
        part_lo: wp.array(dtype=wp.vec3d),
        part_hi: wp.array(dtype=wp.vec3d),
        part_orig: wp.array(dtype=wp.vec3d),
        part_diag: wp.array(dtype=wp.float64),
        part_eps: wp.array(dtype=wp.float64),
        part_wt: wp.array(dtype=wp.uint8),
        max_coord_mm: wp.float64,
        proj_tol: wp.float64,
        max_dist_lim: wp.float64,
        eff_max_dist: wp.float64,
        out_xform_f64: wp.array(dtype=wp.vec3d),
        out_xform_f32: wp.array(dtype=wp.vec3f),
        out_meta_f32: wp.array(dtype=wp.float32),
        out_gaps_f64: wp.array(dtype=wp.float64),
        out_far_ub_f64: wp.array(dtype=wp.float64),
        out_flags_u8: wp.array(dtype=wp.uint8),
        out_err_i32: wp.array(dtype=wp.int32),
    ) -> None:
        """GPU-native FP64 rigid validation, Newton-Schulz, swap, dual-frame OBB broadphase & xform/meta pack."""
        g = wp.tid()
        base16 = g * wp.int32(16)
        r00 = raw_T_f64[base16]
        r01 = raw_T_f64[base16 + wp.int32(1)]
        r02 = raw_T_f64[base16 + wp.int32(2)]
        tx = raw_T_f64[base16 + wp.int32(3)]
        r10 = raw_T_f64[base16 + wp.int32(4)]
        r11 = raw_T_f64[base16 + wp.int32(5)]
        r12 = raw_T_f64[base16 + wp.int32(6)]
        ty = raw_T_f64[base16 + wp.int32(7)]
        r20 = raw_T_f64[base16 + wp.int32(8)]
        r21 = raw_T_f64[base16 + wp.int32(9)]
        r22 = raw_T_f64[base16 + wp.int32(10)]
        tz = raw_T_f64[base16 + wp.int32(11)]
        p0 = raw_T_f64[base16 + wp.int32(12)]
        p1 = raw_T_f64[base16 + wp.int32(13)]
        p2 = raw_T_f64[base16 + wp.int32(14)]
        p3 = raw_T_f64[base16 + wp.int32(15)]

        s_chk = r00 + r01 + r02 + tx + r10 + r11 + r12 + ty + r20 + r21 + r22 + tz + p0 + p1 + p2 + p3
        if not (s_chk == s_chk and wp.abs(s_chk) < wp.float64(1.0e300)):
            wp.atomic_max(out_err_i32, wp.int32(0), wp.int32(1))
            return

        ap0 = wp.abs(p0)
        ap1 = wp.abs(p1)
        ap2 = wp.abs(p2)
        if (
            wp.max(ap0, wp.max(ap1, ap2)) > wp.float64(1.0e-9)
            or wp.abs(p3 - wp.float64(1.0)) > wp.float64(1.0e-9)
            or (ap0 + ap1 + ap2) * max_coord_mm > wp.float64(1.0e-9)
        ):
            wp.atomic_max(out_err_i32, wp.int32(0), wp.int32(1))
            return

        # Gram matrix G = R^T R
        g00 = r00 * r00 + r10 * r10 + r20 * r20
        g01 = r00 * r01 + r10 * r11 + r20 * r21
        g02 = r00 * r02 + r10 * r12 + r20 * r22
        g11 = r01 * r01 + r11 * r11 + r21 * r21
        g12 = r01 * r02 + r11 * r12 + r21 * r22
        g22 = r02 * r02 + r12 * r12 + r22 * r22
        per_err = wp.max(
            wp.max(wp.abs(g00 - wp.float64(1.0)), wp.max(wp.abs(g11 - wp.float64(1.0)), wp.abs(g22 - wp.float64(1.0)))),
            wp.max(wp.abs(g01), wp.max(wp.abs(g02), wp.abs(g12))),
        )
        if per_err > wp.float64(1.0e-4):
            wp.atomic_max(out_err_i32, wp.int32(0), wp.int32(1))
            return

        det = r00 * (r11 * r22 - r12 * r21) - r01 * (r10 * r22 - r12 * r20) + r02 * (r10 * r21 - r11 * r20)
        if det <= wp.float64(0.0):
            wp.atomic_max(out_err_i32, wp.int32(0), wp.int32(1))
            return

        if per_err > proj_tol:
            if per_err >= wp.float64(1.0e-6):
                wp.atomic_max(out_err_i32, wp.int32(0), wp.int32(2))
                return
            # Exact 1-step Newton-Schulz: R = 0.5 * R * (3I - G)
            m00 = wp.float64(3.0) - g00
            m11 = wp.float64(3.0) - g11
            m22 = wp.float64(3.0) - g22
            m01 = -g01
            m02 = -g02
            m12 = -g12
            nr00 = wp.float64(0.5) * (r00 * m00 + r01 * m01 + r02 * m02)
            nr01 = wp.float64(0.5) * (r00 * m01 + r01 * m11 + r02 * m12)
            nr02 = wp.float64(0.5) * (r00 * m02 + r01 * m12 + r02 * m22)
            nr10 = wp.float64(0.5) * (r10 * m00 + r11 * m01 + r12 * m02)
            nr11 = wp.float64(0.5) * (r10 * m01 + r11 * m11 + r12 * m12)
            nr12 = wp.float64(0.5) * (r10 * m02 + r11 * m12 + r12 * m22)
            nr20 = wp.float64(0.5) * (r20 * m00 + r21 * m01 + r22 * m02)
            nr21 = wp.float64(0.5) * (r20 * m01 + r21 * m11 + r22 * m12)
            nr22 = wp.float64(0.5) * (r20 * m02 + r21 * m12 + r22 * m22)
            r00 = nr00
            r01 = nr01
            r02 = nr02
            r10 = nr10
            r11 = nr11
            r12 = nr12
            r20 = nr20
            r21 = nr21
            r22 = nr22

        # Orient (R_q, t_q) to map qa -> qb
        if pose_sw[g] != wp.uint8(0):
            q00 = r00
            q01 = r10
            q02 = r20
            q10 = r01
            q11 = r11
            q12 = r21
            q20 = r02
            q21 = r12
            q22 = r22
            tq_x = -(q00 * tx + q01 * ty + q02 * tz)
            tq_y = -(q10 * tx + q11 * ty + q12 * tz)
            tq_z = -(q20 * tx + q21 * ty + q22 * tz)
        else:
            q00 = r00
            q01 = r01
            q02 = r02
            q10 = r10
            q11 = r11
            q12 = r12
            q20 = r20
            q21 = r21
            q22 = r22
            tq_x = tx
            tq_y = ty
            tq_z = tz

        # Inverse transform (qb -> qa)
        ti_x = -(q00 * tq_x + q10 * tq_y + q20 * tq_z)
        ti_y = -(q01 * tq_x + q11 * tq_y + q21 * tq_z)
        ti_z = -(q02 * tq_x + q12 * tq_y + q22 * tq_z)

        qa = pose_qa[g]
        qb = pose_qb[g]
        loa = part_lo[qa]
        hia = part_hi[qa]
        lob = part_lo[qb]
        hib = part_hi[qb]
        ca = wp.float64(0.5) * (loa + hia)
        ha = wp.float64(0.5) * (hia - loa)
        cb = wp.float64(0.5) * (lob + hib)
        hb = wp.float64(0.5) * (hib - lob)

        aq00 = wp.abs(q00)
        aq01 = wp.abs(q01)
        aq02 = wp.abs(q02)
        aq10 = wp.abs(q10)
        aq11 = wp.abs(q11)
        aq12 = wp.abs(q12)
        aq20 = wp.abs(q20)
        aq21 = wp.abs(q21)
        aq22 = wp.abs(q22)

        cqb_x = q00 * ca[0] + q01 * ca[1] + q02 * ca[2] + tq_x
        cqb_y = q10 * ca[0] + q11 * ca[1] + q12 * ca[2] + tq_y
        cqb_z = q20 * ca[0] + q21 * ca[1] + q22 * ca[2] + tq_z
        hqb_x = aq00 * ha[0] + aq01 * ha[1] + aq02 * ha[2]
        hqb_y = aq10 * ha[0] + aq11 * ha[1] + aq12 * ha[2]
        hqb_z = aq20 * ha[0] + aq21 * ha[1] + aq22 * ha[2]
        loqb_x = cqb_x - hqb_x
        loqb_y = cqb_y - hqb_y
        loqb_z = cqb_z - hqb_z
        hiqb_x = cqb_x + hqb_x
        hiqb_y = cqb_y + hqb_y
        hiqb_z = cqb_z + hqb_z

        cbq_x = q00 * cb[0] + q10 * cb[1] + q20 * cb[2] + ti_x
        cbq_y = q01 * cb[0] + q11 * cb[1] + q21 * cb[2] + ti_y
        cbq_z = q02 * cb[0] + q12 * cb[1] + q22 * cb[2] + ti_z
        hbq_x = aq00 * hb[0] + aq10 * hb[1] + aq20 * hb[2]
        hbq_y = aq01 * hb[0] + aq11 * hb[1] + aq21 * hb[2]
        hbq_z = aq02 * hb[0] + aq12 * hb[1] + aq22 * hb[2]

        sbx = wp.max(loqb_x - hib[0], lob[0] - hiqb_x)
        sby = wp.max(loqb_y - hib[1], lob[1] - hiqb_y)
        sbz = wp.max(loqb_z - hib[2], lob[2] - hiqb_z)
        sax = wp.max((cbq_x - hbq_x) - hia[0], loa[0] - (cbq_x + hbq_x))
        say = wp.max((cbq_y - hbq_y) - hia[1], loa[1] - (cbq_y + hbq_y))
        saz = wp.max((cbq_z - hbq_z) - hia[2], loa[2] - (cbq_z + hbq_z))

        zd = wp.float64(0.0)
        dbx = wp.max(zd, sbx)
        dby = wp.max(zd, sby)
        dbz = wp.max(zd, sbz)
        dax = wp.max(zd, sax)
        day = wp.max(zd, say)
        daz = wp.max(zd, saz)
        gap_b = wp.sqrt(dbx * dbx + dby * dby + dbz * dbz)
        gap_a = wp.sqrt(dax * dax + day * day + daz * daz)
        gap = wp.max(gap_b, gap_a)
        out_gaps_f64[g] = gap

        ov_b = -wp.max(sbx, wp.max(sby, sbz))
        ov_a = -wp.max(sax, wp.max(say, saz))
        both_wt = (part_wt[qa] != wp.uint8(0)) and (part_wt[qb] != wp.uint8(0))
        pos_ov = (ov_b > zd) and (ov_a > zd)
        int_ov = pos_ov if both_wt else ((ov_b >= wp.float64(-1.0e-7)) and (ov_a >= wp.float64(-1.0e-7)))
        is_far = (max_dist_lim >= zd) and (gap > max_dist_lim)

        fl = wp.uint8(0)
        if is_far:
            fl = fl | wp.uint8(1)
            fx = wp.max(wp.abs(hiqb_x - lob[0]), wp.abs(hib[0] - loqb_x))
            fy = wp.max(wp.abs(hiqb_y - lob[1]), wp.abs(hib[1] - loqb_y))
            fz = wp.max(wp.abs(hiqb_z - lob[2]), wp.abs(hib[2] - loqb_z))
            out_far_ub_f64[g] = wp.sqrt(fx * fx + fy * fy + fz * fz)
        if int_ov:
            fl = fl | wp.uint8(2)
        if pos_ov:
            fl = fl | wp.uint8(4)
        out_flags_u8[g] = fl

        # Pack xform_f64, xform_f32, meta_f32 directly on GPU
        orig_a = part_orig[qa]
        orig_b = part_orig[qb]
        tr_x = q00 * orig_a[0] + q01 * orig_a[1] + q02 * orig_a[2] + tq_x - orig_b[0]
        tr_y = q10 * orig_a[0] + q11 * orig_a[1] + q12 * orig_a[2] + tq_y - orig_b[1]
        tr_z = q20 * orig_a[0] + q21 * orig_a[1] + q22 * orig_a[2] + tq_z - orig_b[2]

        xb = g * wp.int32(4)
        out_xform_f64[xb] = wp.vec3d(q00, q01, q02)
        out_xform_f64[xb + wp.int32(1)] = wp.vec3d(q10, q11, q12)
        out_xform_f64[xb + wp.int32(2)] = wp.vec3d(q20, q21, q22)
        out_xform_f64[xb + wp.int32(3)] = wp.vec3d(tq_x, tq_y, tq_z)

        out_xform_f32[xb] = wp.vec3f(wp.float32(q00), wp.float32(q01), wp.float32(q02))
        out_xform_f32[xb + wp.int32(1)] = wp.vec3f(wp.float32(q10), wp.float32(q11), wp.float32(q12))
        out_xform_f32[xb + wp.int32(2)] = wp.vec3f(wp.float32(q20), wp.float32(q21), wp.float32(q22))
        out_xform_f32[xb + wp.int32(3)] = wp.vec3f(wp.float32(tr_x), wp.float32(tr_y), wp.float32(tr_z))

        spx = wp.max(hiqb_x, hib[0]) - wp.min(loqb_x, lob[0])
        spy = wp.max(hiqb_y, hib[1]) - wp.min(loqb_y, lob[1])
        spz = wp.max(hiqb_z, hib[2]) - wp.min(loqb_z, lob[2])
        scene_diag = wp.sqrt(spx * spx + spy * spy + spz * spz) + wp.float64(1.0)
        rel_norm = wp.sqrt(tr_x * tr_x + tr_y * tr_y + tr_z * tr_z)
        diag_a = part_diag[qa]
        diag_b = part_diag[qb]
        scene_scale = wp.max(wp.max(diag_a, diag_b), rel_norm)
        max_q = (
            wp.min(eff_max_dist + diag_a + wp.float64(1.0), scene_diag + wp.float64(1.0))
            if eff_max_dist >= zd
            else (scene_diag + wp.float64(1.0))
        )
        eps_a = part_eps[qa]
        eps_b = part_eps[qb]
        eps_sum = eps_a + eps_b
        q_eps = wp.float64(2.0) * eps_sum + wp.float64(2.0e-6) * scene_scale + wp.float64(1.0e-4)
        f32_m = wp.max(wp.float64(2.5e-4), wp.float64(2.0) * eps_sum + wp.float64(4.0e-6) * scene_scale)
        safe_b = wp.float64(4.0) * eps_b + wp.float64(1.0e-4)

        out_meta_f32[xb] = wp.float32(max_q)
        out_meta_f32[xb + wp.int32(1)] = wp.float32(q_eps)
        out_meta_f32[xb + wp.int32(2)] = wp.float32(f32_m)
        out_meta_f32[xb + wp.int32(3)] = wp.float32(safe_b)

    @wp.kernel(enable_backward=False)
    def _mega_pose_gather_chunk_kernel(
        g_sel: wp.array(dtype=wp.int32),
        all_xform_f64: wp.array(dtype=wp.vec3d),
        all_xform_f32: wp.array(dtype=wp.vec3f),
        all_meta_f32: wp.array(dtype=wp.float32),
        dst_xform_f64: wp.array(dtype=wp.vec3d),
        dst_xform_f32: wp.array(dtype=wp.vec3f),
        dst_meta_f32: wp.array(dtype=wp.float32),
    ) -> None:
        """Gather non-contiguous chunk transforms/meta straight on GPU."""
        i = wp.tid()
        src = g_sel[i] * wp.int32(4)
        dst = i * wp.int32(4)
        for k in range(wp.int32(4)):
            dst_xform_f64[dst + k] = all_xform_f64[src + k]
            dst_xform_f32[dst + k] = all_xform_f32[src + k]
            dst_meta_f32[dst + k] = all_meta_f32[src + k]

    @wp.kernel(enable_backward=False)
    def _mega_pose_wave_b_emit_kernel(
        n_g: wp.int32,
        slot_pa: wp.array(dtype=wp.int32),
        slot_pb: wp.array(dtype=wp.int32),
        xform_f64: wp.array(dtype=wp.vec3d),
        bounds_flat: wp.array(dtype=wp.float64),
        ch_gaps_f64: wp.array(dtype=wp.float64),
        ch_wb_elig: wp.array(dtype=wp.uint8),
        use_bounds: wp.int32,
        eff_max_dist: wp.float64,
        part_lo: wp.array(dtype=wp.vec3d),
        part_hi: wp.array(dtype=wp.vec3d),
        part_diag: wp.array(dtype=wp.float64),
        part_vol: wp.array(dtype=wp.float64),
        part_max_ext: wp.array(dtype=wp.float64),
        part_ncomp: wp.array(dtype=wp.int32),
        part_pen_mode: wp.array(dtype=wp.int32),
        part_ext_cnt: wp.array(dtype=wp.int32),
        part_surf_ext: wp.array(dtype=wp.vec3d),
        part_rep0: wp.array(dtype=wp.vec3d),
        max_out: wp.int32,
        out_cnt: wp.array(dtype=wp.int32),
        out_pts: wp.array(dtype=wp.vec3d),
        out_slot: wp.array(dtype=wp.int32),
        out_dst: wp.array(dtype=wp.int32),
        out_maxr: wp.array(dtype=wp.float32),
    ) -> None:
        """GPU Wave-B Jordan-Brouwer volume/span + 6-extrema AABB containment filter for n_comp==1 parts."""
        g = wp.tid()
        if g >= n_g or ch_wb_elig[g] == wp.uint8(0):
            return
        gap = ch_gaps_f64[g]
        if use_bounds != wp.int32(0):
            base_b = g * wp.int32(3)
            ub = bounds_flat[base_b + wp.int32(1)]
            ex = bounds_flat[base_b + wp.int32(2)]
            if ex >= wp.float64(1.0e29):
                ex = ub if ub < wp.float64(1.0e29) else gap
            if ub < wp.float64(1.0e29) and ub < ex:
                ex = ub
            if gap > ex:
                ex = gap
        else:
            ex = wp.max(gap, eff_max_dist)
        if ex <= wp.float64(1.0e-4):
            return

        pa = slot_pa[g]
        pb = slot_pb[g]
        nca = part_ncomp[pa]
        ncb = part_ncomp[pb]
        va = part_vol[pa]
        vb = part_vol[pb]
        da = part_diag[pa]
        db = part_diag[pb]
        mea = part_max_ext[pa]
        meb = part_max_ext[pb]
        max_r = wp.float32(wp.max(da, db) + wp.float64(2.0))
        eps = wp.float64(1.0e-7)

        xb = g * wp.int32(4)
        r0 = xform_f64[xb]
        r1 = xform_f64[xb + wp.int32(1)]
        r2 = xform_f64[xb + wp.int32(2)]
        tq = xform_f64[xb + wp.int32(3)]

        # Direction A -> B (only single-component source handled here; multi-component handled on host)
        if nca == wp.int32(1) and part_pen_mode[pb] != wp.int32(0):
            vol_rej = (
                ncb == wp.int32(1)
                and va > wp.float64(0.0)
                and vb > wp.float64(0.0)
                and va > vb * wp.float64(1.0 + 1.0e-6)
            )
            span_rej = mea > db + wp.float64(1.0e-6)
            ec = part_ext_cnt[pa]
            if (not vol_rej) and (not span_rej) and ec > wp.int32(0):
                dlo = part_lo[pb] + wp.vec3d(eps, eps, eps)
                dhi = part_hi[pb] - wp.vec3d(eps, eps, eps)
                if dlo[0] < dhi[0] and dlo[1] < dhi[1] and dlo[2] < dhi[2]:
                    all_in = wp.int32(1)
                    eb = pa * wp.int32(6)
                    for k in range(ec):
                        ep = part_surf_ext[eb + k]
                        px = r0[0] * ep[0] + r0[1] * ep[1] + r0[2] * ep[2] + tq[0]
                        py = r1[0] * ep[0] + r1[1] * ep[1] + r1[2] * ep[2] + tq[1]
                        pz = r2[0] * ep[0] + r2[1] * ep[1] + r2[2] * ep[2] + tq[2]
                        if (
                            px <= dlo[0] or px >= dhi[0]
                            or py <= dlo[1] or py >= dhi[1]
                            or pz <= dlo[2] or pz >= dhi[2]
                        ):
                            all_in = wp.int32(0)
                            break
                    if all_in != wp.int32(0):
                        rp = part_rep0[pa]
                        rx = r0[0] * rp[0] + r0[1] * rp[1] + r0[2] * rp[2] + tq[0]
                        ry = r1[0] * rp[0] + r1[1] * rp[1] + r1[2] * rp[2] + tq[1]
                        rz = r2[0] * rp[0] + r2[1] * rp[1] + r2[2] * rp[2] + tq[2]
                        sl = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
                        if sl >= wp.int32(0) and sl < max_out:
                            out_pts[sl] = wp.vec3d(rx, ry, rz)
                            out_slot[sl] = g
                            out_dst[sl] = pb
                            out_maxr[sl] = max_r

        # Direction B -> A
        if ncb == wp.int32(1) and part_pen_mode[pa] != wp.int32(0):
            vol_rej_b = (
                nca == wp.int32(1)
                and vb > wp.float64(0.0)
                and va > wp.float64(0.0)
                and vb > va * wp.float64(1.0 + 1.0e-6)
            )
            span_rej_b = meb > da + wp.float64(1.0e-6)
            ec_b = part_ext_cnt[pb]
            if (not vol_rej_b) and (not span_rej_b) and ec_b > wp.int32(0):
                dlo_a = part_lo[pa] + wp.vec3d(eps, eps, eps)
                dhi_a = part_hi[pa] - wp.vec3d(eps, eps, eps)
                if dlo_a[0] < dhi_a[0] and dlo_a[1] < dhi_a[1] and dlo_a[2] < dhi_a[2]:
                    tix = -(r0[0] * tq[0] + r1[0] * tq[1] + r2[0] * tq[2])
                    tiy = -(r0[1] * tq[0] + r1[1] * tq[1] + r2[1] * tq[2])
                    tiz = -(r0[2] * tq[0] + r1[2] * tq[1] + r2[2] * tq[2])
                    all_in_b = wp.int32(1)
                    eb_b = pb * wp.int32(6)
                    for k in range(ec_b):
                        ep = part_surf_ext[eb_b + k]
                        px = r0[0] * ep[0] + r1[0] * ep[1] + r2[0] * ep[2] + tix
                        py = r0[1] * ep[0] + r1[1] * ep[1] + r2[1] * ep[2] + tiy
                        pz = r0[2] * ep[0] + r1[2] * ep[1] + r2[2] * ep[2] + tiz
                        if (
                            px <= dlo_a[0] or px >= dhi_a[0]
                            or py <= dlo_a[1] or py >= dhi_a[1]
                            or pz <= dlo_a[2] or pz >= dhi_a[2]
                        ):
                            all_in_b = wp.int32(0)
                            break
                    if all_in_b != wp.int32(0):
                        rp = part_rep0[pb]
                        rx = r0[0] * rp[0] + r1[0] * rp[1] + r2[0] * rp[2] + tix
                        ry = r0[1] * rp[0] + r1[1] * rp[1] + r2[1] * rp[2] + tiy
                        rz = r0[2] * rp[0] + r1[2] * rp[1] + r2[2] * rp[2] + tiz
                        sl = wp.atomic_add(out_cnt, wp.int32(0), wp.int32(1))
                        if sl >= wp.int32(0) and sl < max_out:
                            out_pts[sl] = wp.vec3d(rx, ry, rz)
                            out_slot[sl] = g
                            out_dst[sl] = pa
                            out_maxr[sl] = max_r

    _WARP_KERNELS = {
        "init_bounds": _init_bounds_kernel,
        "init_batch_pair_buffers": _init_batch_pair_buffers_kernel,
        "tri_bounds_vs_bvh": _tri_bounds_vs_bvh_kernel,
        "vert_ub_vs_bvh": _vert_ub_vs_bvh_kernel,
        "tri_tri_exact_bvh": _tri_tri_exact_bvh_kernel,
        "penetration_points": _penetration_points_kernel,
        "shallow_pen_pts_f64": _shallow_pen_pts_f64_kernel,
        "strict_interior_crossing": _strict_interior_crossing_kernel,
        "swept_prism_f32_screen": _swept_prism_f32_screen_kernel,
        "swept_prism_f64_refine": _swept_prism_f64_refine_kernel,
        "batched_sliding_pen_pts": _batched_sliding_pen_pts_kernel,
        "batched_sliding_cross_tris": _batched_sliding_cross_tris_kernel,
        "wall_thickness_raycast": _wall_thickness_raycast_kernel,
        "wall_thickness_fused": _wall_thickness_fused_kernel,
        "wall_thickness_single_endpoints": _wall_thickness_single_ray_endpoints_kernel,
        "confirm_points_inside": _confirm_points_inside_kernel,
        "rigid_transform_bvh": _rigid_transform_bvh_kernel,
        "rigid_transform_vec3d": _rigid_transform_vec3d_kernel,
        "init_pose_buffers": _init_pose_buffers_kernel,
        "vert_ub_poses_rigid": _vert_ub_poses_rigid_kernel,
        "tri_bounds_poses_rigid": _tri_bounds_poses_rigid_kernel,
        "tri_tri_exact_poses_rigid": _tri_tri_exact_poses_rigid_kernel,
        "penetration_poses_rigid": _penetration_poses_rigid_kernel,
        "strict_interior_crossing_poses_rigid": _strict_interior_crossing_poses_rigid_kernel,
        "tri_tri_fp32_screen_emit": _tri_tri_fp32_screen_emit_kernel,
        "coarse_cluster_screen_emit": _coarse_cluster_screen_emit_kernel,
        "fine_cluster_screen_emit": _fine_cluster_screen_emit_kernel,
        "tri_bvh_aabb_plane_emit": _tri_bvh_aabb_plane_emit_kernel,
        "tri_pair_fp32_sat_filter": _tri_pair_fp32_sat_filter_kernel,
        "cross_coarse_screen_emit": _cross_coarse_screen_emit_kernel,
        "cross_fine_screen_emit": _cross_fine_screen_emit_kernel,
        "cross_pair_emit": _cross_pair_emit_kernel,
        "strict_interior_crossing_pairs": _strict_interior_crossing_pairs_kernel,
        "strict_interior_crossing_clusters": _strict_interior_crossing_clusters_kernel,
        "build_pen_sdf_coarse_f32": _build_pen_sdf_coarse_f32_kernel,
        "build_pen_sdf_fine_f32": _build_pen_sdf_fine_f32_kernel,
        "pen_coarse_seed_f64": _pen_coarse_seed_f64_kernel,
        "pen_coarse_cluster_screen_emit": _pen_coarse_cluster_screen_emit_kernel,
        "pen_fine_cluster_screen_emit": _pen_fine_cluster_screen_emit_kernel,
        "penetration_ray_cluster_screen_emit": _penetration_ray_cluster_screen_emit_kernel,
        "penetration_sdf_filter_split": _penetration_sdf_filter_split_kernel,
        "penetration_shell_resolve_emit": _penetration_shell_resolve_emit_kernel,
        "pen_open_coarse_seed_f64": _pen_open_coarse_seed_f64_kernel,
        "pen_open_coarse_aabb_emit": _pen_open_coarse_aabb_emit_kernel,
        "pen_open_fine_screen_emit": _pen_open_fine_screen_emit_kernel,
        "build_open_wn_grid": _build_open_wn_grid_kernel,
        "pen_open_winding_screen_emit": _pen_open_winding_screen_emit_kernel,
        "pen_open_confirm_f64": _pen_open_confirm_f64_kernel,
        "rep_penetration_fast": _rep_penetration_fast_kernel,
        "center_pts_f64_to_f32": _center_pts_f64_to_f32_kernel,
        "build_tri_frames_f32": _build_tri_frames_f32_kernel,
        "tri_tri_fp64_pair_refine": _tri_tri_fp64_pair_refine_kernel,
        "penetration_ray_screen_emit": _penetration_ray_screen_emit_kernel,
        "penetration_confirm_f64": _penetration_confirm_f64_kernel,
        "penetration_winding_fallback_f64": _penetration_winding_fallback_f64_kernel,
        "tri_hilbert_keys": _tri_hilbert_keys_kernel,
        "permute_tris_and_frames_f32": _permute_tris_and_frames_f32_kernel,
        "build_tri_fine_clusters": _build_tri_fine_clusters_kernel,
        "build_coarse_from_fine_clusters": _build_coarse_from_fine_clusters_kernel,
        "pen_hilbert_keys": _pen_hilbert_keys_kernel,
        "permute_pen_pts": _permute_pen_pts_kernel,
        "build_pen_fine_clusters": _build_pen_fine_clusters_kernel,
        "compute_vert_max_edge_f32": _compute_vert_max_edge_f32_kernel,
        "batch_seed_ub": _batch_seed_ub_kernel,
        "batch_vert_ub_lb": _batch_vert_ub_lb_kernel,
        "batch_pyth_tri_flag": _batch_pyth_tri_flag_kernel,
        "batch_compact_active_tris": _batch_compact_active_tris_kernel,
        "batch_direct_tiled_exact": _batch_direct_tiled_exact_kernel,
        "batch_bvh_masked_exact": _batch_bvh_masked_exact_kernel,
        "batch_direct_tiled_fp32_emit": _batch_direct_tiled_fp32_emit_kernel,
        "batch_bvh_masked_fp32_emit": _batch_bvh_masked_fp32_emit_kernel,
        "batch_tri_pair_fp64_refine": _batch_tri_pair_fp64_refine_kernel,
        "batch_rep_pen_screen": _batch_rep_pen_screen_kernel,
        "mega_pose_vert_ub": _mega_pose_vert_ub_kernel,
        "mega_pose_coarse_emit": _mega_pose_coarse_emit_kernel,
        "mega_pose_fine_emit": _mega_pose_fine_emit_kernel,
        "mega_pose_bvh_plane_emit": _mega_pose_bvh_plane_emit_kernel,
        "mega_pose_fp32_filter": _mega_pose_fp32_filter_kernel,
        "mega_pose_fp64_refine": _mega_pose_fp64_refine_kernel,
        "mega_batch_tri_hilbert_u64": _mega_batch_tri_hilbert_u64_kernel,
        "mega_batch_permute_tris_n_slab": _mega_batch_permute_tris_n_slab_kernel,
        "mega_batch_build_fine_clusters_slab": _mega_batch_build_fine_clusters_slab_kernel,
        "mega_batch_build_coarse_clusters_slab": _mega_batch_build_coarse_clusters_slab_kernel,
        "mega_batch_build_tri_planes_slab": _mega_batch_build_tri_planes_slab_kernel,
        "mega_pose_validate_broadphase_f64": _mega_pose_validate_broadphase_f64_kernel,
        "mega_pose_gather_chunk": _mega_pose_gather_chunk_kernel,
        "mega_pose_wave_b_emit": _mega_pose_wave_b_emit_kernel,
    }
    return _WARP_KERNELS

