"""Dedicated GPU Warp kernels for fast continuous swept-prism disassembly verification."""
from __future__ import annotations

import threading
from typing import Any

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

_SWEPT_KERNELS: dict[str, Any] | None = None
_SWEPT_KERNELS_LOCK = threading.Lock()
_SWEPT_GPU_STATES: dict[str, _SweptGpuState] = {}
_SWEPT_STATE_LOCK = threading.Lock()


class _SweptGpuState:
    """Reusable per-device GPU scratch buffers and CUDA streams for K-ary & batched swept disassembly."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self.lock = threading.RLock()
        self.slot_cap = 0
        self.pair_cap = 0
        self.cand_cap = 0
        self.active_cap = 0
        self.seed_cap = 0

        self.slot_lb_f32: Any = None
        self.slot_d_f64: Any = None
        if wp is not None:
            self.global_ub_f32: Any = wp.empty(1, dtype=wp.float32, device=device)
            self.pair_cnt: Any = wp.empty(1, dtype=wp.int32, device=device)
            self.cand_cnt: Any = wp.empty(1, dtype=wp.int32, device=device)
            self.pair_best_k: Any = wp.empty(1, dtype=wp.int32, device=device)
            self.active_cnt: Any = wp.empty(1, dtype=wp.int32, device=device)
            self.max_t_f64: Any = wp.empty(2, dtype=wp.float64, device=device)  # [0]=max_t, [1]=gap_at_max_t
            self.h_max_t_f64: Any = wp.empty(2, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_max_t_np: Any = self.h_max_t_f64.numpy()
        else:
            self.global_ub_f32 = None
            self.pair_cnt = None
            self.cand_cnt = None
            self.pair_best_k = None
            self.active_cnt = None
            self.max_t_f64 = None
            self.h_max_t_f64 = None
            self.h_max_t_np = None
        self.pair_queue: Any = None
        self.cand_out: Any = None
        self.active_a: Any = None
        self.active_b: Any = None
        self.seed_ub_f64: Any = None

        # Multi-stream pool for concurrent batched swept execution
        self.streams: list[Any] = []
        self.done_events: list[Any] = []
        self.init_event: Any = None

        # Reusable batched buffers (zero per-call GPU allocations)
        self.radial_cap = 0
        self.batch_radial_f64: Any = None

        self.batch_seed_total_cap = 0
        self.batch_seed_pairs_cap = 0
        self.batch_seed_ub_f64: Any = None
        self.h_batch_seed_ub_f64: Any = None
        self.h_batch_seed_ub_np: Any = None
        self.batch_seed_caps_f64: Any = None

        self.batch_pairs_cap = 0
        self.batch_slots_total_cap = 0
        self.batch_slot_lb_f32: Any = None
        self.batch_slot_d_f64: Any = None
        self.h_batch_slot_lb_f32: Any = None
        self.h_batch_slot_lb_np: Any = None
        self.h_batch_slot_d_f64: Any = None
        self.h_batch_slot_d_np: Any = None
        self.batch_global_ub_f32: Any = None
        self.batch_pair_cnt: Any = None
        self.h_batch_pair_cnt: Any = None
        self.h_batch_pair_cnt_np: Any = None
        self.batch_cand_cnt: Any = None
        self.batch_pair_best_k: Any = None
        self.batch_init_rad_f32: Any = None
        self.batch_init_d_f64: Any = None

        self.batch_pq_cap = 0
        self.batch_pair_queue: Any = None
        self.batch_cand_cap = 0
        self.batch_cand_out: Any = None
        self.dummy_active: Any = wp.zeros(1, dtype=wp.int32, device=device) if wp is not None else None

    def ensure_streams(self, n_streams: int) -> int:
        if not self.is_cuda or n_streams <= 1:
            return 1
        target = min(16, int(n_streams))
        if self.init_event is None:
            self.init_event = wp.Event(self.device)
        while len(self.streams) < target:
            self.streams.append(wp.Stream(self.device))
            self.done_events.append(wp.Event(self.device))
        return target

    def ensure_slots(self, n_slots: int) -> None:
        if n_slots > self.slot_cap:
            cap = max(64, n_slots)
            self.slot_lb_f32 = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.slot_d_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.slot_cap = cap

    def ensure_pairs(self, n_pairs: int) -> None:
        if n_pairs > self.pair_cap:
            cap = max(262_144, n_pairs)
            self.pair_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.pair_cap = cap

    def ensure_cands(self, n_cands: int) -> None:
        if n_cands > self.cand_cap:
            cap = max(65_536, n_cands)
            self.cand_out = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.cand_cap = cap

    def ensure_active(self, n_active: int) -> None:
        if n_active > self.active_cap:
            cap = max(32_768, n_active)
            self.active_a = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.active_b = wp.empty(cap, dtype=wp.int32, device=self.device)
            self.active_cap = cap

    def ensure_seed(self, n_poses: int) -> None:
        if n_poses > self.seed_cap:
            cap = max(32, n_poses)
            self.seed_ub_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.seed_cap = cap

    def ensure_radial(self, n_parts: int) -> None:
        if n_parts > self.radial_cap:
            cap = max(256, n_parts)
            self.batch_radial_f64 = wp.empty(cap * 8, dtype=wp.float64, device=self.device)
            self.radial_cap = cap

    def ensure_batch_seed(self, n_pairs: int, seed_stride: int) -> None:
        total = n_pairs * seed_stride
        if total > self.batch_seed_total_cap:
            cap = max(8192, total)
            self.batch_seed_ub_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.h_batch_seed_ub_f64 = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_batch_seed_ub_np = self.h_batch_seed_ub_f64.numpy()
            self.batch_seed_total_cap = cap
        if n_pairs > self.batch_seed_pairs_cap:
            cap_p = max(512, n_pairs)
            self.batch_seed_caps_f64 = wp.empty(cap_p, dtype=wp.float64, device=self.device)
            self.batch_seed_pairs_cap = cap_p

    def ensure_batch_slots(self, n_pairs: int, k_stride: int) -> None:
        total = n_pairs * k_stride
        if total > self.batch_slots_total_cap:
            cap = max(4096, total)
            self.batch_slot_lb_f32 = wp.empty(cap, dtype=wp.float32, device=self.device)
            self.batch_slot_d_f64 = wp.empty(cap, dtype=wp.float64, device=self.device)
            self.h_batch_slot_lb_f32 = wp.empty(cap, dtype=wp.float32, device="cpu", pinned=self.is_cuda)
            self.h_batch_slot_lb_np = self.h_batch_slot_lb_f32.numpy()
            self.h_batch_slot_d_f64 = wp.empty(cap, dtype=wp.float64, device="cpu", pinned=self.is_cuda)
            self.h_batch_slot_d_np = self.h_batch_slot_d_f64.numpy()
            self.batch_slots_total_cap = cap
        if n_pairs > self.batch_pairs_cap:
            cap_p = max(512, n_pairs)
            self.batch_global_ub_f32 = wp.empty(cap_p, dtype=wp.float32, device=self.device)
            self.batch_pair_cnt = wp.empty(cap_p, dtype=wp.int32, device=self.device)
            self.h_batch_pair_cnt = wp.empty(cap_p, dtype=wp.int32, device="cpu", pinned=self.is_cuda)
            self.h_batch_pair_cnt_np = self.h_batch_pair_cnt.numpy()
            self.batch_cand_cnt = wp.empty(cap_p, dtype=wp.int32, device=self.device)
            self.batch_pair_best_k = wp.empty(cap_p, dtype=wp.int32, device=self.device)
            self.batch_init_rad_f32 = wp.empty(cap_p, dtype=wp.float32, device=self.device)
            self.batch_init_d_f64 = wp.empty(cap_p, dtype=wp.float64, device=self.device)
            self.batch_pairs_cap = cap_p

    def ensure_batch_pair_queue(self, total_cap: int) -> None:
        if total_cap > self.batch_pq_cap:
            cap = max(524_288, total_cap)
            self.batch_pair_queue = wp.empty(cap, dtype=wp.vec3i, device=self.device)
            self.batch_pq_cap = cap

    def ensure_batch_cand_out(self, total_cap: int) -> None:
        if total_cap > self.batch_cand_cap:
            cap = max(16, total_cap)
            self.batch_cand_out = wp.empty(cap, dtype=wp.vec2i, device=self.device)
            self.batch_cand_cap = cap


def _get_swept_gpu_state(device: str) -> _SweptGpuState:
    st = _SWEPT_GPU_STATES.get(device)
    if st is None:
        with _SWEPT_STATE_LOCK:
            st = _SWEPT_GPU_STATES.get(device)
            if st is None:
                st = _SweptGpuState(device)
                _SWEPT_GPU_STATES[device] = st
    return st


def _get_swept_kernels() -> dict[str, Any]:
    """Lazily define and cache NVIDIA Warp swept-prism disassembly kernels (thread-safe)."""
    global _SWEPT_KERNELS
    if _SWEPT_KERNELS is not None:
        return _SWEPT_KERNELS
    if wp is None:
        raise RuntimeError("warp-lang is not installed")
    with _SWEPT_KERNELS_LOCK:
        if _SWEPT_KERNELS is not None:
            return _SWEPT_KERNELS
        return _build_swept_kernels_locked()


def _build_swept_kernels_locked() -> dict[str, Any]:
    global _SWEPT_KERNELS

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
    def _aabb_gap_sq_f32(
        lo_a: wp.vec3f, hi_a: wp.vec3f, lo_b: wp.vec3f, hi_b: wp.vec3f
    ) -> wp.float32:
        zero = wp.float32(0.0)
        dx = wp.max(zero, wp.max(lo_a[0] - hi_b[0], lo_b[0] - hi_a[0]))
        dy = wp.max(zero, wp.max(lo_a[1] - hi_b[1], lo_b[1] - hi_a[1]))
        dz = wp.max(zero, wp.max(lo_a[2] - hi_b[2], lo_b[2] - hi_a[2]))
        return dx * dx + dy * dy + dz * dz

    @wp.func
    def _seg_origin_dist_sq_2d_f64(
        ax: wp.float64, ay: wp.float64, bx: wp.float64, by: wp.float64
    ) -> wp.float64:
        """Exact FP64 squared distance from 2D origin (0, 0) to segment (a, b)."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        ex = bx - ax
        ey = by - ay
        ee = ex * ex + ey * ey
        t = zero
        if ee > wp.float64(1.0e-30):
            t = wp.clamp(-(ax * ex + ay * ey) / ee, zero, one)
        qx = ax + t * ex
        qy = ay + t * ey
        return qx * qx + qy * qy

    @wp.func
    def _tri_origin_dist_sq_2d_f64(
        ax: wp.float64,
        ay: wp.float64,
        bx: wp.float64,
        by: wp.float64,
        cx: wp.float64,
        cy: wp.float64,
    ) -> wp.float64:
        """Exact FP64 squared distance from 2D origin (0, 0) to projected triangle (a, b, c)."""
        zero = wp.float64(0.0)
        area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if wp.abs(area2) > wp.float64(1.0e-18):
            c0 = ax * by - ay * bx
            c1 = bx * cy - by * cx
            c2 = cx * ay - cy * ax
            if (c0 >= zero and c1 >= zero and c2 >= zero) or (c0 <= zero and c1 <= zero and c2 <= zero):
                return zero
        d0 = _seg_origin_dist_sq_2d_f64(ax, ay, bx, by)
        d1 = _seg_origin_dist_sq_2d_f64(bx, by, cx, cy)
        d2 = _seg_origin_dist_sq_2d_f64(cx, cy, ax, ay)
        return wp.min(d0, wp.min(d1, d2))

    # ------------------------------------------------------------------
    # Exact FP64 geometry primitives
    # ------------------------------------------------------------------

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
        zero = wp.float64(0.0)
        if aabb_overlap != wp.int32(0):
            i = wp.int32(0)
            while i < wp.int32(3):
                sa0 = a0
                sa1 = a1
                sb0 = b0
                sb1 = b1
                if i == wp.int32(1):
                    sa0 = a1
                    sa1 = a2
                    sb0 = b1
                    sb1 = b2
                elif i == wp.int32(2):
                    sa0 = a2
                    sa1 = a0
                    sb0 = b2
                    sb1 = b0
                if _seg_intersects_tri_f64(sa0, sa1, b0, b1, b2) != wp.int32(0):
                    return zero
                if _seg_intersects_tri_f64(sb0, sb1, a0, a1, a2) != wp.int32(0):
                    return zero
                i = i + wp.int32(1)

        best = wp.float64(1.0e30)
        i = wp.int32(0)
        while i < wp.int32(3):
            pa = a0
            pb = b0
            if i == wp.int32(1):
                pa = a1
                pb = b1
            elif i == wp.int32(2):
                pa = a2
                pb = b2
            best = wp.min(best, _point_tri_dist_sq_f64(pa, b0, b1, b2))
            best = wp.min(best, _point_tri_dist_sq_f64(pb, a0, a1, a2))
            i = i + wp.int32(1)

        i = wp.int32(0)
        while i < wp.int32(3):
            sa0 = a0
            sa1 = a1
            if i == wp.int32(1):
                sa0 = a1
                sa1 = a2
            elif i == wp.int32(2):
                sa0 = a2
                sa1 = a0
            j = wp.int32(0)
            while j < wp.int32(3):
                sb0 = b0
                sb1 = b1
                if j == wp.int32(1):
                    sb0 = b1
                    sb1 = b2
                elif j == wp.int32(2):
                    sb0 = b2
                    sb1 = b0
                best = wp.min(best, _seg_seg_dist_sq_f64(sa0, sa1, sb0, sb1))
                j = j + wp.int32(1)
            i = i + wp.int32(1)
        return wp.max(zero, best)

    @wp.func
    def _static_shifted_tri_tri_dist_sq_f64(
        a0: wp.vec3d,
        a1: wp.vec3d,
        a2: wp.vec3d,
        b0: wp.vec3d,
        b1: wp.vec3d,
        b2: wp.vec3d,
        u_dir: wp.vec3d,
        t_val: wp.float64,
        lo_b: wp.vec3d,
        hi_b: wp.vec3d,
    ) -> wp.float64:
        """Exact static FP64 squared distance `dist(Tri(a) + t_val*u_dir, Tri(b))^2`."""
        da = u_dir * t_val
        p0 = a0 + da
        p1 = a1 + da
        p2 = a2 + da
        lo_a = wp.vec3d(
            wp.min(p0[0], wp.min(p1[0], p2[0])),
            wp.min(p0[1], wp.min(p1[1], p2[1])),
            wp.min(p0[2], wp.min(p1[2], p2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(p0[0], wp.max(p1[0], p2[0])),
            wp.max(p0[1], wp.max(p1[1], p2[1])),
            wp.max(p0[2], wp.max(p1[2], p2[2])),
        )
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
        return _tri_tri_dist_sq_f64(p0, p1, p2, b0, b1, b2, ov)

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
    def _point_in_swept_tri_prism_2d_f64(
        px: wp.float64,
        py: wp.float64,
        pu: wp.float64,
        x0: wp.float64,
        y0: wp.float64,
        u0: wp.float64,
        x1: wp.float64,
        y1: wp.float64,
        u1: wp.float64,
        x2: wp.float64,
        y2: wp.float64,
        u2: wp.float64,
        t_lo: wp.float64,
        t_hi: wp.float64,
    ) -> wp.int32:
        """Exact, scale-invariant 2D-projected point-in-swept-prism test in FP64."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        ex0 = x1 - x0
        ey0 = y1 - y0
        ex2 = x2 - x0
        ey2 = y2 - y0
        area2 = ex0 * ey2 - ey0 * ex2
        e0_len = wp.sqrt(ex0 * ex0 + ey0 * ey0)
        e2_len = wp.sqrt(ex2 * ex2 + ey2 * ey2)
        if wp.abs(area2) <= wp.float64(1.0e-12) * wp.max(wp.float64(1.0e-12), e0_len * e2_len):
            return wp.int32(0)
        sgn = one if area2 > zero else -one
        a2_pos = area2 * sgn
        tol = wp.float64(1.0e-11)
        c0 = (ex0 * (py - y0) - ey0 * (px - x0)) * sgn
        if c0 < -tol * e0_len:
            return wp.int32(0)
        ex1 = x2 - x1
        ey1 = y2 - y1
        e1_len = wp.sqrt(ex1 * ex1 + ey1 * ey1)
        c1 = (ex1 * (py - y1) - ey1 * (px - x1)) * sgn
        if c1 < -tol * e1_len:
            return wp.int32(0)
        c2 = (-ex2 * (py - y2) + ey2 * (px - x2)) * sgn
        if c2 < -tol * e2_len:
            return wp.int32(0)
        inv_a = one / a2_pos
        wb = wp.clamp(c2 * inv_a, zero, one)
        wc = wp.clamp(c0 * inv_a, zero, one)
        wa = wp.max(zero, one - wb - wc)
        u_tri = wa * u0 + wb * u1 + wc * u2
        t_hit = pu - u_tri
        if t_hit >= t_lo - tol and t_hit <= t_hi + tol:
            return wp.int32(1)
        return wp.int32(0)

    # ------------------------------------------------------------------
    # Deduplicated Pure-FP32 Convex Swept-Prism vs Triangle primitives
    # ------------------------------------------------------------------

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
    def _point_tri_interior_dist_sq_f32(
        p: wp.vec3f,
        v0: wp.vec3f,
        v1: wp.vec3f,
        v2: wp.vec3f,
        n_raw: wp.vec3f,
        n_sq: wp.float32,
        best_sq: wp.float32,
    ) -> wp.float32:
        """Fast interior projection of point `p` onto triangle `(v0, v1, v2)` (boundary covered by seg-seg)."""
        zero = wp.float32(0.0)
        if n_sq <= wp.float32(1.0e-18):
            return best_sq
        ap = p - v0
        h = wp.dot(ap, n_raw)
        d2 = (h * h) / n_sq
        if d2 >= best_sq:
            return best_sq
        if wp.dot(wp.cross(v1 - v0, ap), n_raw) < zero:
            return best_sq
        if wp.dot(wp.cross(v2 - v1, p - v1), n_raw) < zero:
            return best_sq
        if wp.dot(wp.cross(v0 - v2, p - v2), n_raw) < zero:
            return best_sq
        return d2

    @wp.func
    def _point_quad_interior_dist_sq_f32(
        p: wp.vec3f,
        pA: wp.vec3f,
        edge: wp.vec3f,
        du: wp.vec3f,
        a: wp.float32,
        b: wp.float32,
        c: wp.float32,
        n_raw: wp.vec3f,
        n_sq: wp.float32,
        best_sq: wp.float32,
    ) -> wp.float32:
        """Fast interior projection of `p` onto parallelogram `{pA + s*edge + w*du : s,w in [0,1]}`."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        if n_sq <= wp.float32(1.0e-9) * a * c + wp.float32(1.0e-18):
            return best_sq
        r = p - pA
        h = wp.dot(r, n_raw)
        d2 = (h * h) / n_sq
        if d2 >= best_sq:
            return best_sq
        d1 = wp.dot(edge, r)
        d2_g = wp.dot(du, r)
        inv_n_sq = one / n_sq
        s = (c * d1 - b * d2_g) * inv_n_sq
        if s < zero or s > one:
            return best_sq
        w = (a * d2_g - b * d1) * inv_n_sq
        if w < zero or w > one:
            return best_sq
        return d2

    @wp.func
    def _seg_intersects_tri_f32_safe(
        p0: wp.vec3f,
        p1: wp.vec3f,
        v0: wp.vec3f,
        v1: wp.vec3f,
        v2: wp.vec3f,
        tol_m: wp.float32,
    ) -> wp.int32:
        """Coplanar-safe conservative FP32 plane-crossing segment-triangle test."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        e0 = v1 - v0
        e2_raw = v2 - v0
        n_raw = wp.cross(e0, e2_raw)
        n_sq = wp.dot(n_raw, n_raw)
        if n_sq <= wp.float32(1.0e-18):
            return wp.int32(0)
        n_unit = n_raw / wp.sqrt(n_sq)
        h0 = wp.dot(p0 - v0, n_unit)
        h1 = wp.dot(p1 - v0, n_unit)
        if (h0 > tol_m and h1 > tol_m) or (h0 < -tol_m and h1 < -tol_m):
            return wp.int32(0)
        dh = h0 - h1
        if wp.abs(dh) <= wp.float32(1.0e-7):
            return wp.int32(0)
        t = wp.clamp(h0 / dh, zero, one)
        hit = p0 + t * (p1 - p0)
        if wp.abs(wp.dot(hit - v0, n_unit)) > wp.float32(2.0) * tol_m:
            return wp.int32(0)
        tol_sq = tol_m * tol_m
        d0 = wp.dot(wp.cross(e0, hit - v0), n_unit)
        if d0 < zero and d0 * d0 > tol_sq * wp.dot(e0, e0):
            return wp.int32(0)
        e1 = v2 - v1
        d1 = wp.dot(wp.cross(e1, hit - v1), n_unit)
        if d1 < zero and d1 * d1 > tol_sq * wp.dot(e1, e1):
            return wp.int32(0)
        e2 = v0 - v2
        d2 = wp.dot(wp.cross(e2, hit - v2), n_unit)
        if d2 < zero and d2 * d2 > tol_sq * wp.dot(e2, e2):
            return wp.int32(0)
        return wp.int32(1)

    @wp.func
    def _seg_intersects_quad_f32_safe(
        s0: wp.vec3f,
        s1: wp.vec3f,
        pA: wp.vec3f,
        edge: wp.vec3f,
        du: wp.vec3f,
        a: wp.float32,
        b: wp.float32,
        c: wp.float32,
        n_raw: wp.vec3f,
        n_sq: wp.float32,
        tol_m: wp.float32,
    ) -> wp.int32:
        """Coplanar-safe conservative FP32 plane-crossing segment-parallelogram test."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        if n_sq <= wp.float32(1.0e-9) * a * c + wp.float32(1.0e-18):
            return wp.int32(0)
        inv_n = one / wp.sqrt(n_sq)
        n_unit = n_raw * inv_n
        h0 = wp.dot(s0 - pA, n_unit)
        h1 = wp.dot(s1 - pA, n_unit)
        if (h0 > tol_m and h1 > tol_m) or (h0 < -tol_m and h1 < -tol_m):
            return wp.int32(0)
        dh = h0 - h1
        if wp.abs(dh) <= wp.float32(1.0e-7):
            return wp.int32(0)
        t = wp.clamp(h0 / dh, zero, one)
        hit = s0 + t * (s1 - s0)
        if wp.abs(wp.dot(hit - pA, n_unit)) > wp.float32(2.0) * tol_m:
            return wp.int32(0)
        r = hit - pA
        d1 = wp.dot(edge, r)
        d2 = wp.dot(du, r)
        inv_n_sq = one / n_sq
        s = (c * d1 - b * d2) * inv_n_sq
        tol_s = tol_m * wp.sqrt(wp.max(zero, c * inv_n_sq))
        if s < -tol_s or s > one + tol_s:
            return wp.int32(0)
        w = (a * d2 - b * d1) * inv_n_sq
        tol_w = tol_m * wp.sqrt(wp.max(zero, a * inv_n_sq))
        if w < -tol_w or w > one + tol_w:
            return wp.int32(0)
        return wp.int32(1)

    @wp.func
    def _prism_tri_dist_sq_f32_dedup(
        p0: wp.vec3f,
        p1: wp.vec3f,
        p2: wp.vec3f,
        q0: wp.vec3f,
        q1: wp.vec3f,
        q2: wp.vec3f,
        du: wp.vec3f,
        na_raw: wp.vec3f,
        na_sq: wp.float32,
        b0: wp.vec3f,
        b1: wp.vec3f,
        b2: wp.vec3f,
        nb_raw: wp.vec3f,
        nb_sq: wp.float32,
        aabb_overlap: wp.int32,
        cut_sq: wp.float32,
        early_hit_mode: wp.int32,
        tol_seg: wp.float32,
    ) -> wp.float32:
        """Compact deduplicated convex swept-prism vs triangle squared distance in pure FP32."""
        neg1 = wp.float32(-1.0)
        e0 = p1 - p0
        e1 = p2 - p1
        e2 = p0 - p2
        c_du = wp.dot(du, du)

        if aabb_overlap != wp.int32(0):
            ei = wp.int32(0)
            while ei < wp.int32(9):
                s0 = p0
                s1 = p1
                if ei == wp.int32(1):
                    s0 = p1
                    s1 = p2
                elif ei == wp.int32(2):
                    s0 = p2
                    s1 = p0
                elif ei == wp.int32(3):
                    s0 = q0
                    s1 = q1
                elif ei == wp.int32(4):
                    s0 = q1
                    s1 = q2
                elif ei == wp.int32(5):
                    s0 = q2
                    s1 = q0
                elif ei == wp.int32(6):
                    s0 = p0
                    s1 = q0
                elif ei == wp.int32(7):
                    s0 = p1
                    s1 = q1
                elif ei == wp.int32(8):
                    s0 = p2
                    s1 = q2
                if _seg_intersects_tri_f32_safe(s0, s1, b0, b1, b2, tol_seg) != wp.int32(0):
                    return neg1
                ei = ei + wp.int32(1)

            bi = wp.int32(0)
            while bi < wp.int32(3):
                sb0 = b0
                sb1 = b1
                if bi == wp.int32(1):
                    sb0 = b1
                    sb1 = b2
                elif bi == wp.int32(2):
                    sb0 = b2
                    sb1 = b0
                if _seg_intersects_tri_f32_safe(sb0, sb1, p0, p1, p2, tol_seg) != wp.int32(0):
                    return neg1
                if _seg_intersects_tri_f32_safe(sb0, sb1, q0, q1, q2, tol_seg) != wp.int32(0):
                    return neg1
                qi = wp.int32(0)
                while qi < wp.int32(3):
                    pA = p0
                    ed = e0
                    if qi == wp.int32(1):
                        pA = p1
                        ed = e1
                    elif qi == wp.int32(2):
                        pA = p2
                        ed = e2
                    nq = wp.cross(ed, du)
                    nq_sq = wp.dot(nq, nq)
                    if _seg_intersects_quad_f32_safe(
                        sb0, sb1, pA, ed, du, wp.dot(ed, ed), wp.dot(ed, du), c_du, nq, nq_sq, tol_seg
                    ) != wp.int32(0):
                        return neg1
                    qi = qi + wp.int32(1)
                bi = bi + wp.int32(1)

        best = cut_sq + wp.float32(1.0)
        vi = wp.int32(0)
        while vi < wp.int32(6):
            pv = p0
            if vi == wp.int32(1):
                pv = p1
            elif vi == wp.int32(2):
                pv = p2
            elif vi == wp.int32(3):
                pv = q0
            elif vi == wp.int32(4):
                pv = q1
            elif vi == wp.int32(5):
                pv = q2
            best = _point_tri_interior_dist_sq_f32(pv, b0, b1, b2, nb_raw, nb_sq, best)
            vi = vi + wp.int32(1)
        if early_hit_mode != wp.int32(0) and best <= cut_sq:
            return best

        bi = wp.int32(0)
        while bi < wp.int32(3):
            bv = b0
            if bi == wp.int32(1):
                bv = b1
            elif bi == wp.int32(2):
                bv = b2
            best = _point_tri_interior_dist_sq_f32(bv, p0, p1, p2, na_raw, na_sq, best)
            best = _point_tri_interior_dist_sq_f32(bv, q0, q1, q2, na_raw, na_sq, best)
            qi = wp.int32(0)
            while qi < wp.int32(3):
                pA = p0
                ed = e0
                if qi == wp.int32(1):
                    pA = p1
                    ed = e1
                elif qi == wp.int32(2):
                    pA = p2
                    ed = e2
                nq = wp.cross(ed, du)
                nq_sq = wp.dot(nq, nq)
                best = _point_quad_interior_dist_sq_f32(
                    bv, pA, ed, du, wp.dot(ed, ed), wp.dot(ed, du), c_du, nq, nq_sq, best
                )
                qi = qi + wp.int32(1)
            bi = bi + wp.int32(1)
        if early_hit_mode != wp.int32(0) and best <= cut_sq:
            return best

        ei = wp.int32(0)
        while ei < wp.int32(9):
            s0 = p0
            s1 = p1
            if ei == wp.int32(1):
                s0 = p1
                s1 = p2
            elif ei == wp.int32(2):
                s0 = p2
                s1 = p0
            elif ei == wp.int32(3):
                s0 = q0
                s1 = q1
            elif ei == wp.int32(4):
                s0 = q1
                s1 = q2
            elif ei == wp.int32(5):
                s0 = q2
                s1 = q0
            elif ei == wp.int32(6):
                s0 = p0
                s1 = q0
            elif ei == wp.int32(7):
                s0 = p1
                s1 = q1
            elif ei == wp.int32(8):
                s0 = p2
                s1 = q2
            bi = wp.int32(0)
            while bi < wp.int32(3):
                sb0 = b0
                sb1 = b1
                if bi == wp.int32(1):
                    sb0 = b1
                    sb1 = b2
                elif bi == wp.int32(2):
                    sb0 = b2
                    sb1 = b0
                d_seg = _seg_seg_dist_sq_f32_checked(s0, s1, sb0, sb1, wp.min(best, cut_sq))
                if d_seg < wp.float32(0.0):
                    return neg1
                best = wp.min(best, d_seg)
                bi = bi + wp.int32(1)
            if early_hit_mode != wp.int32(0) and best <= cut_sq:
                return best
            ei = ei + wp.int32(1)
        return wp.max(wp.float32(0.0), best)

    @wp.func
    def _point_in_swept_tri_prism_2d_f32_safe(
        px: wp.float32,
        py: wp.float32,
        pu: wp.float32,
        x0: wp.float32,
        y0: wp.float32,
        u0: wp.float32,
        x1: wp.float32,
        y1: wp.float32,
        u1: wp.float32,
        x2: wp.float32,
        y2: wp.float32,
        u2: wp.float32,
        t_lo: wp.float32,
        t_hi: wp.float32,
        tol_m: wp.float32,
    ) -> wp.int32:
        """Conservative scale-invariant 2D-projected point-in-swept-prism test in FP32."""
        zero = wp.float32(0.0)
        one = wp.float32(1.0)
        ex0 = x1 - x0
        ey0 = y1 - y0
        ex2 = x2 - x0
        ey2 = y2 - y0
        area2 = ex0 * ey2 - ey0 * ex2
        e0_len = wp.sqrt(ex0 * ex0 + ey0 * ey0)
        e2_len = wp.sqrt(ex2 * ex2 + ey2 * ey2)
        if wp.abs(area2) <= wp.float32(1.0e-5) * wp.max(wp.float32(1.0e-6), e0_len * e2_len):
            return wp.int32(0)
        sgn = one if area2 > zero else -one
        a2_pos = area2 * sgn
        c0 = (ex0 * (py - y0) - ey0 * (px - x0)) * sgn
        if c0 < -tol_m * e0_len:
            return wp.int32(0)
        ex1 = x2 - x1
        ey1 = y2 - y1
        e1_len = wp.sqrt(ex1 * ex1 + ey1 * ey1)
        c1 = (ex1 * (py - y1) - ey1 * (px - x1)) * sgn
        if c1 < -tol_m * e1_len:
            return wp.int32(0)
        c2 = (-ex2 * (py - y2) + ey2 * (px - x2)) * sgn
        if c2 < -tol_m * e2_len:
            return wp.int32(0)
        inv_a = one / a2_pos
        wb = wp.clamp(c2 * inv_a, zero, one)
        wc = wp.clamp(c0 * inv_a, zero, one)
        wa = wp.max(zero, one - wb - wc)
        u_tri = wa * u0 + wb * u1 + wc * u2
        t_hit = pu - u_tri
        if t_hit >= t_lo - tol_m and t_hit <= t_hi + tol_m:
            return wp.int32(1)
        return wp.int32(0)

    # ------------------------------------------------------------------
    # Unified Single-Pair & Multi-Pair Batched Kernels
    # ------------------------------------------------------------------

    @wp.kernel
    def _swept_init_radial_f64_kernel(
        out_f64: wp.array(dtype=wp.float64),
    ) -> None:
        pid = wp.tid()
        base = pid * wp.int32(8)
        big = wp.float64(1.0e30)
        out_f64[base + wp.int32(0)] = big
        out_f64[base + wp.int32(1)] = -big
        out_f64[base + wp.int32(2)] = big
        out_f64[base + wp.int32(3)] = -big
        out_f64[base + wp.int32(4)] = big
        out_f64[base + wp.int32(5)] = -big
        out_f64[base + wp.int32(6)] = wp.float64(0.0)
        out_f64[base + wp.int32(7)] = big

    @wp.kernel
    def _swept_part_radial_bounds_f64_kernel(
        verts_f64: wp.array(dtype=wp.vec3d),
        tris_i32: wp.array(dtype=wp.vec3i),
        e1_dir: wp.vec3d,
        e2_dir: wp.vec3d,
        u_dir: wp.vec3d,
        cx: wp.float64,
        cy: wp.float64,
        compute_aabb: wp.int32,
        out_f64: wp.array(dtype=wp.float64),
        out_base: wp.int32,
    ) -> None:
        """Exact FP64 2D enclosing-disk (r_max) and inner-hole (r_min) bounds in (e1, e2) plane."""
        tid = wp.tid()
        t = tris_i32[tid]
        v0 = verts_f64[t[0]]
        v1 = verts_f64[t[1]]
        v2 = verts_f64[t[2]]

        x0 = _dot3d(v0, e1_dir)
        x1 = _dot3d(v1, e1_dir)
        x2 = _dot3d(v2, e1_dir)
        y0 = _dot3d(v0, e2_dir)
        y1 = _dot3d(v1, e2_dir)
        y2 = _dot3d(v2, e2_dir)

        if compute_aabb != wp.int32(0):
            s0 = _dot3d(v0, u_dir)
            s1 = _dot3d(v1, u_dir)
            s2 = _dot3d(v2, u_dir)
            xmin = wp.min(x0, wp.min(x1, x2))
            xmax = wp.max(x0, wp.max(x1, x2))
            ymin = wp.min(y0, wp.min(y1, y2))
            ymax = wp.max(y0, wp.max(y1, y2))
            smin = wp.min(s0, wp.min(s1, s2))
            smax = wp.max(s0, wp.max(s1, s2))
            if xmin < out_f64[out_base + wp.int32(0)]:
                wp.atomic_min(out_f64, out_base + wp.int32(0), xmin)
            if xmax > out_f64[out_base + wp.int32(1)]:
                wp.atomic_max(out_f64, out_base + wp.int32(1), xmax)
            if ymin < out_f64[out_base + wp.int32(2)]:
                wp.atomic_min(out_f64, out_base + wp.int32(2), ymin)
            if ymax > out_f64[out_base + wp.int32(3)]:
                wp.atomic_max(out_f64, out_base + wp.int32(3), ymax)
            if smin < out_f64[out_base + wp.int32(4)]:
                wp.atomic_min(out_f64, out_base + wp.int32(4), smin)
            if smax > out_f64[out_base + wp.int32(5)]:
                wp.atomic_max(out_f64, out_base + wp.int32(5), smax)

        ax = x0 - cx
        ay = y0 - cy
        bx = x1 - cx
        by = y1 - cy
        dx = x2 - cx
        dy = y2 - cy
        rmax2 = wp.max(ax * ax + ay * ay, wp.max(bx * bx + by * by, dx * dx + dy * dy))
        if rmax2 > out_f64[out_base + wp.int32(6)]:
            wp.atomic_max(out_f64, out_base + wp.int32(6), rmax2)

        cur_rmin2 = out_f64[out_base + wp.int32(7)]
        if cur_rmin2 <= wp.float64(0.0):
            return
        d2 = _tri_origin_dist_sq_2d_f64(ax, ay, bx, by, dx, dy)
        if d2 < cur_rmin2:
            wp.atomic_min(out_f64, out_base + wp.int32(7), d2)

    @wp.kernel
    def _swept_init_buffers_kernel(
        slot_lb_f32: wp.array(dtype=wp.float32),
        slot_d_f64: wp.array(dtype=wp.float64),
        global_ub_f32: wp.array(dtype=wp.float32),
        pair_cnt: wp.array(dtype=wp.int32),
        cand_cnt: wp.array(dtype=wp.int32),
        pair_best_k: wp.array(dtype=wp.int32),
        init_lb_f32: wp.float32,
        init_d_f64: wp.float64,
        init_ub_f32: wp.float32,
        reset_counters_only: wp.int32,
    ) -> None:
        k = wp.tid()
        if reset_counters_only == wp.int32(0):
            slot_lb_f32[k] = init_lb_f32
            slot_d_f64[k] = init_d_f64
            if k == wp.int32(0):
                global_ub_f32[0] = init_ub_f32
                pair_best_k[0] = wp.int32(-1)
        if k == wp.int32(0):
            pair_cnt[0] = wp.int32(0)
            cand_cnt[0] = wp.int32(0)

    @wp.kernel
    def _swept_init_batch_seed_kernel(
        seed_ub_f64: wp.array(dtype=wp.float64),
        init_caps_f64: wp.array(dtype=wp.float64),
        seed_stride: wp.int32,
    ) -> None:
        gid = wp.tid()
        p = gid // seed_stride
        seed_ub_f64[gid] = init_caps_f64[p]

    @wp.kernel
    def _swept_init_batch_buffers_kernel(
        slot_lb_f32: wp.array(dtype=wp.float32),
        slot_d_f64: wp.array(dtype=wp.float64),
        global_ub_f32: wp.array(dtype=wp.float32),
        pair_cnt: wp.array(dtype=wp.int32),
        cand_cnt: wp.array(dtype=wp.int32),
        pair_best_k: wp.array(dtype=wp.int32),
        init_rad_f32: wp.array(dtype=wp.float32),
        init_d_f64: wp.array(dtype=wp.float64),
        k_stride: wp.int32,
    ) -> None:
        gid = wp.tid()
        p = gid // k_stride
        k = gid - p * k_stride
        r = init_rad_f32[p]
        slot_lb_f32[gid] = r
        slot_d_f64[gid] = init_d_f64[p]
        if k == wp.int32(0):
            global_ub_f32[p] = r
            pair_cnt[p] = wp.int32(0)
            cand_cnt[p] = wp.int32(0)
            pair_best_k[p] = wp.int32(-1)

    @wp.kernel
    def _swept_filter_active_tris_kernel(
        points_a_f32: wp.array(dtype=wp.vec3f),
        tris_a: wp.array(dtype=wp.vec3i),
        shift_a_in_b: wp.vec3f,
        u_dir: wp.vec3f,
        e1_dir: wp.vec3f,
        e2_dir: wp.vec3f,
        t_min: wp.float32,
        t_max: wp.float32,
        b1_lo: wp.float32,
        b1_hi: wp.float32,
        b2_lo: wp.float32,
        b2_hi: wp.float32,
        bu_lo: wp.float32,
        bu_hi: wp.float32,
        rad_f: wp.float32,
        active_out: wp.array(dtype=wp.int32),
        active_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        """Filter out qa triangles whose 2D (e1, e2) or swept axial AABB cannot touch qb."""
        tid = wp.tid()
        ta = tris_a[tid]
        a0 = points_a_f32[ta[0]] + shift_a_in_b
        a1 = points_a_f32[ta[1]] + shift_a_in_b
        a2 = points_a_f32[ta[2]] + shift_a_in_b

        zero = wp.float32(0.0)
        x0 = wp.dot(a0, e1_dir)
        x1 = wp.dot(a1, e1_dir)
        x2 = wp.dot(a2, e1_dir)
        g1 = wp.max(zero, wp.max(wp.min(x0, wp.min(x1, x2)) - b1_hi, b1_lo - wp.max(x0, wp.max(x1, x2))))
        if g1 > rad_f:
            return

        y0 = wp.dot(a0, e2_dir)
        y1 = wp.dot(a1, e2_dir)
        y2 = wp.dot(a2, e2_dir)
        g2 = wp.max(zero, wp.max(wp.min(y0, wp.min(y1, y2)) - b2_hi, b2_lo - wp.max(y0, wp.max(y1, y2))))
        if g1 * g1 + g2 * g2 > rad_f * rad_f:
            return

        u0 = wp.dot(a0, u_dir)
        u1 = wp.dot(a1, u_dir)
        u2 = wp.dot(a2, u_dir)
        au_lo = wp.min(u0, wp.min(u1, u2)) + t_min
        au_hi = wp.max(u0, wp.max(u1, u2)) + t_max
        gu = wp.max(zero, wp.max(au_lo - bu_hi, bu_lo - au_hi))
        if g1 * g1 + g2 * g2 + gu * gu > rad_f * rad_f:
            return

        slot = wp.atomic_add(active_cnt, wp.int32(0), wp.int32(1))
        active_out[slot] = tid

    @wp.kernel
    def _swept_ub_seed_dual_batch_kernel(
        verts_a_f64: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        mesh_a_id: wp.uint64,
        n_verts_a: wp.int32,
        origin_a: wp.vec3d,
        a_lo: wp.vec3d,
        a_hi: wp.vec3d,
        verts_b_f64: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        mesh_b_id: wp.uint64,
        n_verts_b: wp.int32,
        origin_b: wp.vec3d,
        b_lo: wp.vec3d,
        b_hi: wp.vec3d,
        u_dir: wp.vec3d,
        t_lo: wp.float64,
        t_step: wp.float64,
        t_hi: wp.float64,
        n_poses: wp.int32,
        n_dense_a: wp.int32,
        n_dense_b: wp.int32,
        n_sweep_a: wp.int32,
        n_sweep_b: wp.int32,
        max_q_f32: wp.float32,
        seed_offset: wp.int32,
        seed_ub_f64: wp.array(dtype=wp.float64),
    ) -> None:
        """Fused dual-direction (A->B and B->A) + dense t=stop_mm FP64 UB seed into batched array."""
        gid = wp.tid()
        c1 = n_dense_a
        c2 = c1 + n_dense_b
        n_rem = wp.max(wp.int32(0), n_poses - wp.int32(1))
        c3 = c2 + n_rem * n_sweep_a

        if gid < c1:
            vid = wp.int32((wp.int64(gid) * wp.int64(n_verts_a)) // wp.int64(n_dense_a))
            p = verts_a_f64[vid] + u_dir * t_lo
            out_idx = seed_offset
            cur_ub = seed_ub_f64[out_idx]
            if cur_ub <= wp.float64(0.0):
                return
            if _aabb_gap_sq_f64(p, p, b_lo, b_hi) >= cur_ub * cur_ub:
                return
            rel = p - origin_b
            pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
            q_rad = wp.min(max_q_f32, wp.float32(cur_ub) + wp.float32(0.05))
            pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, q_rad)
            if pq.result:
                tb = tris_b[pq.face]
                d2 = _point_tri_dist_sq_f64(p, verts_b_f64[tb[0]], verts_b_f64[tb[1]], verts_b_f64[tb[2]])
                d_ex = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d_ex < cur_ub:
                    wp.atomic_min(seed_ub_f64, out_idx, d_ex)
            return

        if gid < c2:
            j = gid - c1
            vid = wp.int32((wp.int64(j) * wp.int64(n_verts_b)) // wp.int64(n_dense_b))
            p = verts_b_f64[vid] - u_dir * t_lo
            out_idx = seed_offset
            cur_ub = seed_ub_f64[out_idx]
            if cur_ub <= wp.float64(0.0):
                return
            if _aabb_gap_sq_f64(p, p, a_lo, a_hi) >= cur_ub * cur_ub:
                return
            rel = p - origin_a
            pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
            q_rad = wp.min(max_q_f32, wp.float32(cur_ub) + wp.float32(0.05))
            pq = wp.mesh_query_point_no_sign(mesh_a_id, pf, q_rad)
            if pq.result:
                ta = tris_a[pq.face]
                d2 = _point_tri_dist_sq_f64(p, verts_a_f64[ta[0]], verts_a_f64[ta[1]], verts_a_f64[ta[2]])
                d_ex = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d_ex < cur_ub:
                    wp.atomic_min(seed_ub_f64, out_idx, d_ex)
            return

        if gid < c3:
            loc = gid - c2
            s_off = loc // n_sweep_a
            j = loc - s_off * n_sweep_a
            s = s_off + wp.int32(1)
            vid = wp.int32((wp.int64(j) * wp.int64(n_verts_a)) // wp.int64(n_sweep_a))
            t_val = t_hi if (s + wp.int32(1) >= n_poses) else (t_lo + wp.float64(s) * t_step)
            p = verts_a_f64[vid] + u_dir * t_val
            out_idx = seed_offset + s
            cur_ub = seed_ub_f64[out_idx]
            if cur_ub <= wp.float64(0.0):
                return
            if _aabb_gap_sq_f64(p, p, b_lo, b_hi) >= cur_ub * cur_ub:
                return
            rel = p - origin_b
            pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
            q_rad = wp.min(max_q_f32, wp.float32(cur_ub) + wp.float32(0.05))
            pq = wp.mesh_query_point_no_sign(mesh_b_id, pf, q_rad)
            if pq.result:
                tb = tris_b[pq.face]
                d2 = _point_tri_dist_sq_f64(p, verts_b_f64[tb[0]], verts_b_f64[tb[1]], verts_b_f64[tb[2]])
                d_ex = wp.sqrt(wp.max(wp.float64(0.0), d2))
                if d_ex < cur_ub:
                    wp.atomic_min(seed_ub_f64, out_idx, d_ex)
            return

        loc = gid - c3
        s_off = loc // n_sweep_b
        j = loc - s_off * n_sweep_b
        s = s_off + wp.int32(1)
        if s >= n_poses:
            return
        vid = wp.int32((wp.int64(j) * wp.int64(n_verts_b)) // wp.int64(n_sweep_b))
        t_val = t_hi if (s + wp.int32(1) >= n_poses) else (t_lo + wp.float64(s) * t_step)
        p = verts_b_f64[vid] - u_dir * t_val
        out_idx = seed_offset + s
        cur_ub = seed_ub_f64[out_idx]
        if cur_ub <= wp.float64(0.0):
            return
        if _aabb_gap_sq_f64(p, p, a_lo, a_hi) >= cur_ub * cur_ub:
            return
        rel = p - origin_a
        pf = wp.vec3f(wp.float32(rel[0]), wp.float32(rel[1]), wp.float32(rel[2]))
        q_rad = wp.min(max_q_f32, wp.float32(cur_ub) + wp.float32(0.05))
        pq = wp.mesh_query_point_no_sign(mesh_a_id, pf, q_rad)
        if pq.result:
            ta = tris_a[pq.face]
            d2 = _point_tri_dist_sq_f64(p, verts_a_f64[ta[0]], verts_a_f64[ta[1]], verts_a_f64[ta[2]])
            d_ex = wp.sqrt(wp.max(wp.float64(0.0), d2))
            if d_ex < cur_ub:
                wp.atomic_min(seed_ub_f64, out_idx, d_ex)

    @wp.kernel
    def _swept_kary_f32_screen_batch_kernel(
        points_a_f32: wp.array(dtype=wp.vec3f),
        tris_a: wp.array(dtype=wp.vec3i),
        active_tris: wp.array(dtype=wp.int32),
        use_active: wp.int32,
        n_slots: wp.int32,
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
        b1_lo: wp.float32,
        b1_hi: wp.float32,
        b2_lo: wp.float32,
        b2_hi: wp.float32,
        bu_lo: wp.float32,
        bu_hi: wp.float32,
        f32_margin: wp.float32,
        floor_rad: wp.float32,
        mode: wp.int32,
        emit_all_close: wp.int32,
        pair_idx: wp.int32,
        slot_offset: wp.int32,
        pair_q_offset: wp.int32,
        max_pairs: wp.int32,
        cand_q_offset: wp.int32,
        max_cands: wp.int32,
        slot_lb_f32: wp.array(dtype=wp.float32),
        global_ub_f32: wp.array(dtype=wp.float32),
        pair_cnt: wp.array(dtype=wp.int32),
        pair_queue: wp.array(dtype=wp.vec3i),
        cand_cnt: wp.array(dtype=wp.int32),
        cand_out: wp.array(dtype=wp.vec2i),
    ) -> None:
        """Unified pure-FP32 K-interval swept-prism screen with fused AABB pre-filter & per-pair slices."""
        if max_cands == wp.int32(0) and pair_cnt[pair_idx] > max_pairs:
            return
        gid = wp.tid()
        n_a = use_active if use_active != wp.int32(0) else tris_a.shape[0]
        k_inv = gid // n_a
        aidx = gid - k_inv * n_a
        k = (n_slots - wp.int32(1)) - k_inv
        tid = active_tris[aidx] if use_active != wp.int32(0) else aidx

        t_lo = t_base + wp.float32(k) * t_step
        t_hi = t_end_max if (k + wp.int32(1) >= n_slots) else (t_lo + t_step)
        dt_span = t_hi - t_lo

        cur_ub = floor_rad if mode == wp.int32(0) else wp.max(floor_rad, global_ub_f32[pair_idx])
        thresh_f = cur_ub + f32_margin
        thresh_sq = thresh_f * thresh_f
        slot_k = slot_offset + k

        ta = tris_a[tid]
        a0f = points_a_f32[ta[0]] + shift_a_in_b
        a1f = points_a_f32[ta[1]] + shift_a_in_b
        a2f = points_a_f32[ta[2]] + shift_a_in_b

        zerof = wp.float32(0.0)
        a0_1f = wp.dot(a0f, e1_dir)
        a1_1f = wp.dot(a1f, e1_dir)
        a2_1f = wp.dot(a2f, e1_dir)
        a1_lo_f = wp.min(a0_1f, wp.min(a1_1f, a2_1f))
        a1_hi_f = wp.max(a0_1f, wp.max(a1_1f, a2_1f))
        g1_b = wp.max(zerof, wp.max(a1_lo_f - b1_hi, b1_lo - a1_hi_f))
        if g1_b > thresh_f:
            if mode != wp.int32(0) and cur_ub < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, cur_ub)
            return

        a0_2f = wp.dot(a0f, e2_dir)
        a1_2f = wp.dot(a1f, e2_dir)
        a2_2f = wp.dot(a2f, e2_dir)
        a2_lo_f = wp.min(a0_2f, wp.min(a1_2f, a2_2f))
        a2_hi_f = wp.max(a0_2f, wp.max(a1_2f, a2_2f))
        g2_b = wp.max(zerof, wp.max(a2_lo_f - b2_hi, b2_lo - a2_hi_f))
        if g1_b * g1_b + g2_b * g2_b > thresh_sq:
            if mode != wp.int32(0) and cur_ub < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, cur_ub)
            return

        a0_uf = wp.dot(a0f, u_dir)
        a1_uf = wp.dot(a1f, u_dir)
        a2_uf = wp.dot(a2f, u_dir)
        au_lo_f = wp.min(a0_uf, wp.min(a1_uf, a2_uf)) + t_lo
        au_hi_f = wp.max(a0_uf, wp.max(a1_uf, a2_uf)) + t_hi
        gu_b = wp.max(zerof, wp.max(au_lo_f - bu_hi, bu_lo - au_hi_f))
        if g1_b * g1_b + g2_b * g2_b + gu_b * gu_b > thresh_sq:
            if mode != wp.int32(0) and cur_ub < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, cur_ub)
            return

        da_lo = u_dir * t_lo
        du_vec = u_dir * dt_span
        p0f = a0f + da_lo
        p1f = a1f + da_lo
        p2f = a2f + da_lo
        q0f = p0f + du_vec
        q1f = p1f + du_vec
        q2f = p2f + du_vec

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
        if _aabb_gap_sq_f32(sw_lof, sw_hif, b_lof, b_hif) > thresh_sq:
            if mode != wp.int32(0) and cur_ub < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, cur_ub)
            return

        onef = wp.float32(1.0)
        ea0 = a1f - a0f
        ea1 = a2f - a1f
        ea2 = a0f - a2f
        ea0_sq = wp.dot(ea0, ea0)
        ea1_sq = wp.dot(ea1, ea1)
        ea2_sq = wp.dot(ea2, ea2)
        na_raw = wp.cross(ea0, a2f - a0f)
        na_sq = wp.dot(na_raw, na_raw)
        min_pa = wp.min(ea0_sq * ea1_sq, wp.min(ea0_sq * ea2_sq, ea1_sq * ea2_sq))
        has_na = wp.int32(0)
        na_unit = wp.vec3f(zerof, zerof, zerof)
        na_s_lo = zerof
        na_s_hi = zerof
        if na_sq > wp.float32(1.0e-4) * min_pa + wp.float32(1.0e-18):
            na_unit = na_raw / wp.sqrt(na_sq)
            has_na = wp.int32(1)
            na_du = wp.dot(u_dir, na_unit) * dt_span
            na_s_lo = wp.min(zerof, na_du)
            na_s_hi = wp.max(zerof, na_du)

        ex0 = a1_1f - a0_1f
        ey0 = a1_2f - a0_2f
        ex1 = a2_1f - a1_1f
        ey1 = a2_2f - a1_2f
        ex2 = a0_1f - a2_1f
        ey2 = a0_2f - a2_2f
        area2_2d = ex0 * (a2_2f - a0_2f) - ey0 * (a2_1f - a0_1f)
        has_side = wp.int32(0)
        sn0x = zerof
        sn0y = zerof
        sn1x = zerof
        sn1y = zerof
        sn2x = zerof
        sn2y = zerof
        if wp.abs(area2_2d) > wp.float32(1.0e-6):
            sgn_s = onef if area2_2d > zerof else -onef
            l0 = wp.sqrt(ex0 * ex0 + ey0 * ey0)
            l1 = wp.sqrt(ex1 * ex1 + ey1 * ey1)
            l2 = wp.sqrt(ex2 * ex2 + ey2 * ey2)
            if l0 > wp.float32(1.0e-5) and l1 > wp.float32(1.0e-5) and l2 > wp.float32(1.0e-5):
                has_side = wp.int32(1)
                sn0x = (ey0 / l0) * sgn_s
                sn0y = (-ex0 / l0) * sgn_s
                sn1x = (ey1 / l1) * sgn_s
                sn1y = (-ex1 / l1) * sgn_s
                sn2x = (ey2 / l2) * sgn_s
                sn2y = (-ex2 / l2) * sgn_s

        pad = thresh_f + wp.float32(1.0e-4)
        q_lo = sw_lof - wp.vec3f(pad, pad, pad)
        q_hi = sw_hif + wp.vec3f(pad, pad, pad)

        best_sq = thresh_sq
        cur_ub_local = cur_ub
        cur_thresh_f = thresh_f
        min_lb_tri = cur_ub + wp.float32(1.0)
        found_unemitted = wp.int32(0)
        tid_hit_floor = wp.int32(0)
        early_hit_mode = wp.int32(1) if mode == wp.int32(0) else wp.int32(0)
        tol_seg = wp.min(wp.float32(5.0e-4), wp.float32(0.25) * f32_margin)
        tol_ov = wp.float32(1.0e-3)

        q = wp.mesh_query_aabb(mesh_b_id, q_lo, q_hi)
        tb_idx = wp.int32(0)
        while wp.mesh_query_aabb_next(q, tb_idx):
            if max_cands == wp.int32(0) and pair_cnt[pair_idx] > max_pairs:
                return
            if mode != wp.int32(0):
                g_ub_val = wp.max(floor_rad, global_ub_f32[pair_idx])
                g_tf = g_ub_val + f32_margin
                g_sq = g_tf * g_tf
                if g_sq < best_sq:
                    best_sq = g_sq
                    cur_ub_local = g_ub_val
                    cur_thresh_f = g_tf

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

            if has_side != wp.int32(0):
                s0_min = wp.min(
                    (b0_1f - a0_1f) * sn0x + (b0_2f - a0_2f) * sn0y,
                    wp.min(
                        (b1_1f - a0_1f) * sn0x + (b1_2f - a0_2f) * sn0y,
                        (b2_1f - a0_1f) * sn0x + (b2_2f - a0_2f) * sn0y,
                    ),
                )
                if s0_min > cur_thresh_f:
                    continue
                s1_min = wp.min(
                    (b0_1f - a1_1f) * sn1x + (b0_2f - a1_2f) * sn1y,
                    wp.min(
                        (b1_1f - a1_1f) * sn1x + (b1_2f - a1_2f) * sn1y,
                        (b2_1f - a1_1f) * sn1x + (b2_2f - a1_2f) * sn1y,
                    ),
                )
                if s1_min > cur_thresh_f:
                    continue
                s2_min = wp.min(
                    (b0_1f - a2_1f) * sn2x + (b0_2f - a2_2f) * sn2y,
                    wp.min(
                        (b1_1f - a2_1f) * sn2x + (b1_2f - a2_2f) * sn2y,
                        (b2_1f - a2_1f) * sn2x + (b2_2f - a2_2f) * sn2y,
                    ),
                )
                if s2_min > cur_thresh_f:
                    continue

            if has_na != wp.int32(0):
                hb0 = wp.dot(b0f - p0f, na_unit)
                hb1 = wp.dot(b1f - p0f, na_unit)
                hb2 = wp.dot(b2f - p0f, na_unit)
                if wp.min(hb0, wp.min(hb1, hb2)) - na_s_hi > cur_thresh_f:
                    continue
                if na_s_lo - wp.max(hb0, wp.max(hb1, hb2)) > cur_thresh_f:
                    continue

            eb0 = b1f - b0f
            eb1 = b2f - b1f
            eb2 = b0f - b2f
            eb0_sq = wp.dot(eb0, eb0)
            eb1_sq = wp.dot(eb1, eb1)
            eb2_sq = wp.dot(eb2, eb2)
            nb_raw = wp.cross(eb0, b2f - b0f)
            nb_sq = wp.dot(nb_raw, nb_raw)
            min_pb = wp.min(eb0_sq * eb1_sq, wp.min(eb0_sq * eb2_sq, eb1_sq * eb2_sq))
            if nb_sq > wp.float32(1.0e-4) * min_pb + wp.float32(1.0e-18):
                nb_unit = nb_raw / wp.sqrt(nb_sq)
                dp0 = wp.dot(p0f - b0f, nb_unit)
                dp1 = wp.dot(p1f - b0f, nb_unit)
                dp2 = wp.dot(p2f - b0f, nb_unit)
                du_b = wp.dot(u_dir, nb_unit) * dt_span
                dp_lo = wp.min(dp0, wp.min(dp1, dp2))
                dp_hi = wp.max(dp0, wp.max(dp1, dp2))
                if wp.min(dp_lo, dp_lo + du_b) > cur_thresh_f:
                    continue
                if wp.max(dp_hi, dp_hi + du_b) < -cur_thresh_f:
                    continue

            pair_hit = wp.int32(0)
            pair_sq = best_sq + wp.float32(1.0)
            if (
                b0_1f >= a1_lo_f - f32_margin
                and b0_1f <= a1_hi_f + f32_margin
                and b0_2f >= a2_lo_f - f32_margin
                and b0_2f <= a2_hi_f + f32_margin
                and b0_uf >= au_lo_f - f32_margin
                and b0_uf <= au_hi_f + f32_margin
            ):
                if (
                    _point_in_swept_tri_prism_2d_f32_safe(
                        b0_1f, b0_2f, b0_uf, a0_1f, a0_2f, a0_uf,
                        a1_1f, a1_2f, a1_uf, a2_1f, a2_2f, a2_uf,
                        t_lo, t_hi, f32_margin,
                    )
                    != wp.int32(0)
                ):
                    pair_hit = wp.int32(1)

            if pair_hit == wp.int32(0):
                ov_p = wp.int32(1)
                if (
                    sw_hif[0] < lo_bf[0] - tol_ov
                    or hi_bf[0] < sw_lof[0] - tol_ov
                    or sw_hif[1] < lo_bf[1] - tol_ov
                    or hi_bf[1] < sw_lof[1] - tol_ov
                    or sw_hif[2] < lo_bf[2] - tol_ov
                    or hi_bf[2] < sw_lof[2] - tol_ov
                ):
                    ov_p = wp.int32(0)
                d2_p = _prism_tri_dist_sq_f32_dedup(
                    p0f, p1f, p2f, q0f, q1f, q2f, du_vec, na_raw, na_sq,
                    b0f, b1f, b2f, nb_raw, nb_sq, ov_p, best_sq, early_hit_mode, tol_seg,
                )
                if d2_p < zerof:
                    pair_hit = wp.int32(1)
                else:
                    pair_sq = d2_p

            if pair_hit != wp.int32(0):
                tid_hit_floor = wp.int32(1)
                pslot = wp.atomic_add(pair_cnt, pair_idx, wp.int32(1))
                if pslot < max_pairs:
                    pair_queue[pair_q_offset + pslot] = wp.vec3i(k, tid, tb_idx)
            elif pair_sq <= best_sq:
                d_f = wp.sqrt(wp.max(zerof, pair_sq))
                lb_f = wp.max(zerof, d_f - f32_margin)
                if mode != wp.int32(0):
                    ub_cand = wp.max(floor_rad, d_f + f32_margin)
                    if ub_cand < global_ub_f32[pair_idx]:
                        wp.atomic_min(global_ub_f32, pair_idx, ub_cand)
                    if ub_cand < cur_ub_local:
                        cur_ub_local = ub_cand
                        cur_thresh_f = ub_cand + f32_margin
                        best_sq = cur_thresh_f * cur_thresh_f
                if lb_f <= floor_rad + wp.float32(1.0e-5):
                    tid_hit_floor = wp.int32(1)
                    pslot = wp.atomic_add(pair_cnt, pair_idx, wp.int32(1))
                    if pslot < max_pairs:
                        pair_queue[pair_q_offset + pslot] = wp.vec3i(k, tid, tb_idx)
                elif emit_all_close != wp.int32(0) and lb_f <= cur_ub_local + wp.float32(1.0e-4):
                    pslot = wp.atomic_add(pair_cnt, pair_idx, wp.int32(1))
                    if pslot < max_pairs:
                        pair_queue[pair_q_offset + pslot] = wp.vec3i(k, tid, tb_idx)
                else:
                    found_unemitted = wp.int32(1)
                    if lb_f < min_lb_tri:
                        min_lb_tri = lb_f

        if found_unemitted != wp.int32(0):
            if min_lb_tri < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, min_lb_tri)
        elif mode != wp.int32(0):
            if cur_ub_local < slot_lb_f32[slot_k]:
                wp.atomic_min(slot_lb_f32, slot_k, cur_ub_local)

        if tid_hit_floor != wp.int32(0) and max_cands > wp.int32(0):
            cslot = wp.atomic_add(cand_cnt, pair_idx, wp.int32(1))
            if cslot < max_cands:
                cand_out[cand_q_offset + cslot] = wp.vec2i(k, tid)

    @wp.kernel
    def _swept_kary_f64_pair_refine_batch_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        n_slots: wp.int32,
        u_dir: wp.vec3d,
        e1_dir: wp.vec3d,
        e2_dir: wp.vec3d,
        t_base: wp.float64,
        t_step: wp.float64,
        t_end_max: wp.float64,
        early_stop_d: wp.float64,
        pair_q_offset: wp.int32,
        slot_offset: wp.int32,
        pair_idx: wp.int32,
        use_best_k: wp.int32,
        pair_queue: wp.array(dtype=wp.vec3i),
        slot_d_f64: wp.array(dtype=wp.float64),
        pair_best_k: wp.array(dtype=wp.int32),
    ) -> None:
        """Unified exact FP64 swept-prism vs triangle refinement on a pair's queue slice."""
        pid = wp.tid()
        rec = pair_queue[pair_q_offset + pid]
        k = rec[0]
        tid_a = rec[1]
        tb_idx = rec[2]
        slot_k = slot_offset + k

        zero = wp.float64(0.0)
        if use_best_k != wp.int32(0) and early_stop_d > zero and k < pair_best_k[pair_idx]:
            return
        cur_best = slot_d_f64[slot_k]
        if cur_best <= early_stop_d or cur_best <= zero:
            return

        t_lo = t_base + wp.float64(k) * t_step
        t_hi = t_end_max if (k + wp.int32(1) >= n_slots) else (t_lo + t_step)

        ta = tris_a[tid_a]
        a0 = verts_a[ta[0]]
        a1 = verts_a[ta[1]]
        a2 = verts_a[ta[2]]
        tb = tris_b[tb_idx]
        b0 = verts_b[tb[0]]
        b1 = verts_b[tb[1]]
        b2 = verts_b[tb[2]]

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

        best_d2 = cur_best * cur_best
        if _aabb_gap_sq_f64(sw_lo, sw_hi, lo_b, hi_b) >= best_d2:
            return

        eb0 = b1 - b0
        eb1 = b2 - b1
        eb2 = b0 - b2
        eb0_sq = _dot3d(eb0, eb0)
        eb1_sq = _dot3d(eb1, eb1)
        eb2_sq = _dot3d(eb2, eb2)
        nb_raw = _cross3d(eb0, b2 - b0)
        nb_sq = _dot3d(nb_raw, nb_raw)
        min_pb = wp.min(eb0_sq * eb1_sq, wp.min(eb0_sq * eb2_sq, eb1_sq * eb2_sq))
        if nb_sq > wp.float64(1.0e-8) * min_pb + wp.float64(1.0e-30):
            nb_unit = nb_raw / wp.sqrt(nb_sq)
            dp0 = _dot3d(p0 - b0, nb_unit)
            dp1 = _dot3d(p1 - b0, nb_unit)
            dp2 = _dot3d(p2 - b0, nb_unit)
            du_b = _dot3d(u_dir, nb_unit) * (t_hi - t_lo)
            dp_lo = wp.min(dp0, wp.min(dp1, dp2))
            dp_hi = wp.max(dp0, wp.max(dp1, dp2))
            pmin = wp.min(dp_lo, dp_lo + du_b)
            pmax = wp.max(dp_hi, dp_hi + du_b)
            if pmin > cur_best or pmax < -cur_best:
                return

        a0_1 = _dot3d(a0, e1_dir)
        a1_1 = _dot3d(a1, e1_dir)
        a2_1 = _dot3d(a2, e1_dir)
        a0_2 = _dot3d(a0, e2_dir)
        a1_2 = _dot3d(a1, e2_dir)
        a2_2 = _dot3d(a2, e2_dir)
        a0_u = _dot3d(a0, u_dir)
        a1_u = _dot3d(a1, u_dir)
        a2_u = _dot3d(a2, u_dir)

        b0_1 = _dot3d(b0, e1_dir)
        b0_2 = _dot3d(b0, e2_dir)
        b0_u = _dot3d(b0, u_dir)
        a1_lo = wp.min(a0_1, wp.min(a1_1, a2_1))
        a1_hi = wp.max(a0_1, wp.max(a1_1, a2_1))
        a2_lo = wp.min(a0_2, wp.min(a1_2, a2_2))
        a2_hi = wp.max(a0_2, wp.max(a1_2, a2_2))
        au_lo = wp.min(a0_u, wp.min(a1_u, a2_u)) + t_lo
        au_hi = wp.max(a0_u, wp.max(a1_u, a2_u)) + t_hi

        if (
            b0_1 >= a1_lo - wp.float64(1.0e-11)
            and b0_1 <= a1_hi + wp.float64(1.0e-11)
            and b0_2 >= a2_lo - wp.float64(1.0e-11)
            and b0_2 <= a2_hi + wp.float64(1.0e-11)
            and b0_u >= au_lo - wp.float64(1.0e-11)
            and b0_u <= au_hi + wp.float64(1.0e-11)
        ):
            if (
                _point_in_swept_tri_prism_2d_f64(
                    b0_1, b0_2, b0_u, a0_1, a0_2, a0_u, a1_1, a1_2, a1_u, a2_1, a2_2, a2_u, t_lo, t_hi
                )
                != wp.int32(0)
            ):
                wp.atomic_min(slot_d_f64, slot_k, zero)
                if use_best_k != wp.int32(0) and early_stop_d > zero and k > pair_best_k[pair_idx]:
                    wp.atomic_max(pair_best_k, pair_idx, k)
                return

        early_stop_d2 = early_stop_d * early_stop_d
        init_d2 = best_d2
        f = wp.int32(0)
        while f < wp.int32(8):
            if use_best_k != wp.int32(0) and early_stop_d > zero and k < pair_best_k[pair_idx]:
                return
            if slot_d_f64[slot_k] <= early_stop_d:
                return
            fa = p0
            fb = p1
            fc = p2
            if f == wp.int32(1):
                fa = q0
                fb = q1
                fc = q2
            elif f == wp.int32(2):
                fa = p0
                fb = p1
                fc = q1
            elif f == wp.int32(3):
                fa = p0
                fb = q1
                fc = q0
            elif f == wp.int32(4):
                fa = p1
                fb = p2
                fc = q2
            elif f == wp.int32(5):
                fa = p1
                fb = q2
                fc = q1
            elif f == wp.int32(6):
                fa = p2
                fb = p0
                fc = q0
            elif f == wp.int32(7):
                fa = p2
                fb = q0
                fc = q2
            best_d2 = _tri_tri_aabb_guarded_dist_sq_f64(
                fa, fb, fc, b0, b1, b2, lo_b, hi_b, best_d2
            )
            if best_d2 <= early_stop_d2:
                d_val = wp.sqrt(wp.max(zero, best_d2))
                wp.atomic_min(slot_d_f64, slot_k, d_val)
                if use_best_k != wp.int32(0) and d_val < early_stop_d and k > pair_best_k[pair_idx]:
                    wp.atomic_max(pair_best_k, pair_idx, k)
                return
            f = f + wp.int32(1)

        if best_d2 < init_d2:
            wp.atomic_min(slot_d_f64, slot_k, wp.sqrt(wp.max(zero, best_d2)))

    @wp.kernel
    def _swept_solve_pairs_max_t_batch_f64_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        u_dir: wp.vec3d,
        target_k: wp.int32,
        t_lo: wp.float64,
        t_hi: wp.float64,
        pass_margin: wp.float64,
        final_window: wp.float64,
        pair_q_offset: wp.int32,
        pair_queue: wp.array(dtype=wp.vec3i),
        out_max_t: wp.array(dtype=wp.float64),
    ) -> None:
        """One-shot exact FP64 max-t solver with analytic linear-slab t-clamping & 1-Lipschitz jump."""
        pid = wp.tid()
        rec = pair_queue[pair_q_offset + pid]
        if rec[0] != target_k:
            return

        cur_best_t = out_max_t[0]
        if cur_best_t >= t_hi:
            return

        ta = tris_a[rec[1]]
        a0 = verts_a[ta[0]]
        a1 = verts_a[ta[1]]
        a2 = verts_a[ta[2]]
        tb = tris_b[rec[2]]
        b0 = verts_b[tb[0]]
        b1 = verts_b[tb[1]]
        b2 = verts_b[tb[2]]

        lo_a0 = wp.vec3d(
            wp.min(a0[0], wp.min(a1[0], a2[0])),
            wp.min(a0[1], wp.min(a1[1], a2[1])),
            wp.min(a0[2], wp.min(a1[2], a2[2])),
        )
        hi_a0 = wp.vec3d(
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

        zero = wp.float64(0.0)
        pm_sl = pass_margin + wp.float64(1.0e-11)
        tc_lo = cur_best_t
        tc_hi = t_hi

        # Analytic Clamp 1: 3-axis AABB linear interval overlap along u_dir
        ux = u_dir[0]
        if ux > wp.float64(1.0e-12):
            tc_lo = wp.max(tc_lo, (lo_b[0] - pm_sl - hi_a0[0]) / ux)
            tc_hi = wp.min(tc_hi, (hi_b[0] + pm_sl - lo_a0[0]) / ux)
        elif ux < wp.float64(-1.0e-12):
            tc_lo = wp.max(tc_lo, (hi_b[0] + pm_sl - lo_a0[0]) / ux)
            tc_hi = wp.min(tc_hi, (lo_b[0] - pm_sl - hi_a0[0]) / ux)
        elif lo_a0[0] > hi_b[0] + pm_sl or hi_a0[0] < lo_b[0] - pm_sl:
            return

        uy = u_dir[1]
        if uy > wp.float64(1.0e-12):
            tc_lo = wp.max(tc_lo, (lo_b[1] - pm_sl - hi_a0[1]) / uy)
            tc_hi = wp.min(tc_hi, (hi_b[1] + pm_sl - lo_a0[1]) / uy)
        elif uy < wp.float64(-1.0e-12):
            tc_lo = wp.max(tc_lo, (hi_b[1] + pm_sl - lo_a0[1]) / uy)
            tc_hi = wp.min(tc_hi, (lo_b[1] - pm_sl - hi_a0[1]) / uy)
        elif lo_a0[1] > hi_b[1] + pm_sl or hi_a0[1] < lo_b[1] - pm_sl:
            return

        uz = u_dir[2]
        if uz > wp.float64(1.0e-12):
            tc_lo = wp.max(tc_lo, (lo_b[2] - pm_sl - hi_a0[2]) / uz)
            tc_hi = wp.min(tc_hi, (hi_b[2] + pm_sl - lo_a0[2]) / uz)
        elif uz < wp.float64(-1.0e-12):
            tc_lo = wp.max(tc_lo, (hi_b[2] + pm_sl - lo_a0[2]) / uz)
            tc_hi = wp.min(tc_hi, (lo_b[2] - pm_sl - hi_a0[2]) / uz)
        elif lo_a0[2] > hi_b[2] + pm_sl or hi_a0[2] < lo_b[2] - pm_sl:
            return

        if tc_lo > tc_hi or tc_hi <= out_max_t[0]:
            return

        # Analytic Clamp 2: u_dir 1D projection overlap
        au0 = _dot3d(a0, u_dir)
        au1 = _dot3d(a1, u_dir)
        au2 = _dot3d(a2, u_dir)
        bu0 = _dot3d(b0, u_dir)
        bu1 = _dot3d(b1, u_dir)
        bu2 = _dot3d(b2, u_dir)
        tc_lo = wp.max(tc_lo, wp.min(bu0, wp.min(bu1, bu2)) - wp.max(au0, wp.max(au1, au2)) - pm_sl)
        tc_hi = wp.min(tc_hi, wp.max(bu0, wp.max(bu1, bu2)) - wp.min(au0, wp.min(au1, au2)) + pm_sl)
        if tc_lo > tc_hi or tc_hi <= out_max_t[0]:
            return

        # Analytic Clamp 3: Plane of B linear slab |(A_i + t*u - b0) . n_b| <= pm_sl
        eb0 = b1 - b0
        eb1 = b2 - b1
        eb2 = b0 - b2
        nb_raw = _cross3d(eb0, b2 - b0)
        nb_sq = _dot3d(nb_raw, nb_raw)
        eb0_sq = _dot3d(eb0, eb0)
        eb1_sq = _dot3d(eb1, eb1)
        eb2_sq = _dot3d(eb2, eb2)
        min_pb = wp.min(eb0_sq * eb1_sq, wp.min(eb0_sq * eb2_sq, eb1_sq * eb2_sq))
        if nb_sq > wp.float64(1.0e-8) * min_pb + wp.float64(1.0e-30):
            nb_u = nb_raw / wp.sqrt(nb_sq)
            s0 = _dot3d(a0 - b0, nb_u)
            s1 = _dot3d(a1 - b0, nb_u)
            s2 = _dot3d(a2 - b0, nb_u)
            s_lo = wp.min(s0, wp.min(s1, s2))
            s_hi = wp.max(s0, wp.max(s1, s2))
            vb = _dot3d(u_dir, nb_u)
            if vb > wp.float64(1.0e-12):
                tc_lo = wp.max(tc_lo, (-pm_sl - s_hi) / vb)
                tc_hi = wp.min(tc_hi, (pm_sl - s_lo) / vb)
            elif vb < wp.float64(-1.0e-12):
                tc_lo = wp.max(tc_lo, (pm_sl - s_lo) / vb)
                tc_hi = wp.min(tc_hi, (-pm_sl - s_hi) / vb)
            elif s_lo > pm_sl or s_hi < -pm_sl:
                return
            if tc_lo > tc_hi or tc_hi <= out_max_t[0]:
                return

        # Analytic Clamp 4: Plane of A linear slab |(B_i - (a0 + t*u)) . n_a| <= pm_sl
        ea0 = a1 - a0
        ea1 = a2 - a1
        ea2 = a0 - a2
        na_raw = _cross3d(ea0, a2 - a0)
        na_sq = _dot3d(na_raw, na_raw)
        ea0_sq = _dot3d(ea0, ea0)
        ea1_sq = _dot3d(ea1, ea1)
        ea2_sq = _dot3d(ea2, ea2)
        min_pa = wp.min(ea0_sq * ea1_sq, wp.min(ea0_sq * ea2_sq, ea1_sq * ea2_sq))
        if na_sq > wp.float64(1.0e-8) * min_pa + wp.float64(1.0e-30):
            na_u = na_raw / wp.sqrt(na_sq)
            r0 = _dot3d(b0 - a0, na_u)
            r1 = _dot3d(b1 - a0, na_u)
            r2 = _dot3d(b2 - a0, na_u)
            r_lo = wp.min(r0, wp.min(r1, r2))
            r_hi = wp.max(r0, wp.max(r1, r2))
            va = _dot3d(u_dir, na_u)
            if va > wp.float64(1.0e-12):
                tc_lo = wp.max(tc_lo, (r_lo - pm_sl) / va)
                tc_hi = wp.min(tc_hi, (r_hi + pm_sl) / va)
            elif va < wp.float64(-1.0e-12):
                tc_lo = wp.max(tc_lo, (r_hi + pm_sl) / va)
                tc_hi = wp.min(tc_hi, (r_lo - pm_sl) / va)
            elif r_lo > pm_sl or r_hi < -pm_sl:
                return
            if tc_lo > tc_hi or tc_hi <= out_max_t[0]:
                return

        pm2 = pass_margin * pass_margin
        d2_hi = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, tc_hi, lo_b, hi_b)
        if d2_hi < pm2:
            wp.atomic_max(out_max_t, wp.int32(0), tc_hi)
            return

        # 1-Lipschitz upper shrink: d(t) >= d(tc_hi) - (tc_hi - t) >= pass_margin for t >= tc_hi - (d_hi - pass_margin)
        d_hi = wp.sqrt(wp.max(zero, d2_hi))
        tc_hi = tc_hi - wp.max(zero, d_hi - pass_margin)
        if tc_hi <= tc_lo or tc_hi <= out_max_t[0]:
            return

        t_in = tc_lo
        found_in = wp.int32(0)
        d2_lo = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, tc_lo, lo_b, hi_b)
        if d2_lo < pm2:
            found_in = wp.int32(1)
        else:
            # 1-Lipschitz lower shrink
            d_lo = wp.sqrt(wp.max(zero, d2_lo))
            tc_lo = tc_lo + wp.max(zero, d_lo - pass_margin)
            if tc_lo >= tc_hi or tc_hi <= out_max_t[0]:
                return

            g_a = tc_lo
            g_b = tc_hi
            phi = wp.float64(0.6180339887498949)
            c_t = g_b - phi * (g_b - g_a)
            d_t = g_a + phi * (g_b - g_a)
            fc = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, c_t, lo_b, hi_b)
            if fc < pm2:
                t_in = c_t
                found_in = wp.int32(1)
            else:
                fd = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, d_t, lo_b, hi_b)
                iters = wp.int32(0)
                while (g_b - g_a) > wp.float64(1.0e-7) and iters < wp.int32(48):
                    if fd < pm2:
                        t_in = d_t
                        found_in = wp.int32(1)
                        break
                    if fc < pm2:
                        t_in = c_t
                        found_in = wp.int32(1)
                        break
                    min_d_cd = wp.sqrt(wp.max(zero, wp.min(fc, fd)))
                    if min_d_cd >= pass_margin + wp.float64(0.382) * (g_b - g_a):
                        return
                    if g_b <= out_max_t[0]:
                        return
                    if fc <= fd:
                        # 1-Lipschitz tighter right bound from d_t
                        g_b = wp.min(d_t, d_t - wp.max(zero, wp.sqrt(wp.max(zero, fd)) - pass_margin))
                        if g_b <= g_a or g_b <= out_max_t[0]:
                            return
                        d_t = c_t
                        fd = fc
                        if d_t >= g_b:
                            d_t = g_a + phi * (g_b - g_a)
                            fd = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, d_t, lo_b, hi_b)
                        c_t = g_b - phi * (g_b - g_a)
                        fc = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, c_t, lo_b, hi_b)
                    else:
                        # 1-Lipschitz tighter left bound from c_t
                        g_a = wp.max(c_t, c_t + wp.max(zero, wp.sqrt(wp.max(zero, fc)) - pass_margin))
                        if g_a >= g_b or g_b <= out_max_t[0]:
                            return
                        c_t = d_t
                        fc = fd
                        if c_t <= g_a:
                            c_t = g_b - phi * (g_b - g_a)
                            fc = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, c_t, lo_b, hi_b)
                        d_t = g_a + phi * (g_b - g_a)
                        fd = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, d_t, lo_b, hi_b)
                    iters = iters + wp.int32(1)
                if found_in == wp.int32(0):
                    m_t = wp.float64(0.5) * (g_a + g_b)
                    fm = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, m_t, lo_b, hi_b)
                    if fm < pm2:
                        t_in = m_t
                        found_in = wp.int32(1)

        if found_in == wp.int32(0):
            return

        b_lo = t_in
        b_hi = tc_hi
        if b_lo > out_max_t[0]:
            wp.atomic_max(out_max_t, wp.int32(0), b_lo)

        live_best = out_max_t[0]
        if live_best > b_lo:
            if live_best >= b_hi:
                return
            d2_live = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, live_best, lo_b, hi_b)
            if d2_live >= pm2:
                return
            b_lo = live_best

        biters = wp.int32(0)
        while (b_hi - b_lo) > final_window and biters < wp.int32(48):
            if b_hi <= out_max_t[0]:
                return
            mid = wp.float64(0.5) * (b_lo + b_hi)
            d2_m = _static_shifted_tri_tri_dist_sq_f64(a0, a1, a2, b0, b1, b2, u_dir, mid, lo_b, hi_b)
            if d2_m < pm2:
                b_lo = mid
                if b_lo > out_max_t[0]:
                    wp.atomic_max(out_max_t, wp.int32(0), b_lo)
            else:
                b_hi = wp.min(mid, mid - wp.max(zero, wp.sqrt(wp.max(zero, d2_m)) - pass_margin))
            biters = biters + wp.int32(1)

        if b_lo > out_max_t[0]:
            wp.atomic_max(out_max_t, wp.int32(0), b_lo)

    @wp.kernel
    def _swept_eval_pairs_at_t_batch_f64_kernel(
        verts_a: wp.array(dtype=wp.vec3d),
        tris_a: wp.array(dtype=wp.vec3i),
        verts_b: wp.array(dtype=wp.vec3d),
        tris_b: wp.array(dtype=wp.vec3i),
        u_dir: wp.vec3d,
        target_k: wp.int32,
        pair_q_offset: wp.int32,
        pair_queue: wp.array(dtype=wp.vec3i),
        out_max_t: wp.array(dtype=wp.float64),
    ) -> None:
        """Compute exact FP64 min distance across `target_k` pairs in a pair_queue slice (AABB-guarded)."""
        pid = wp.tid()
        rec = pair_queue[pair_q_offset + pid]
        if rec[0] != target_k:
            return
        zero = wp.float64(0.0)
        cur_gap = out_max_t[1]
        if cur_gap <= zero:
            return
        t_val = out_max_t[0]
        ta = tris_a[rec[1]]
        da = u_dir * t_val
        p0 = verts_a[ta[0]] + da
        p1 = verts_a[ta[1]] + da
        p2 = verts_a[ta[2]] + da
        tb = tris_b[rec[2]]
        b0 = verts_b[tb[0]]
        b1 = verts_b[tb[1]]
        b2 = verts_b[tb[2]]
        lo_a = wp.vec3d(
            wp.min(p0[0], wp.min(p1[0], p2[0])),
            wp.min(p0[1], wp.min(p1[1], p2[1])),
            wp.min(p0[2], wp.min(p1[2], p2[2])),
        )
        hi_a = wp.vec3d(
            wp.max(p0[0], wp.max(p1[0], p2[0])),
            wp.max(p0[1], wp.max(p1[1], p2[1])),
            wp.max(p0[2], wp.max(p1[2], p2[2])),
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
        cur_gap_sq = cur_gap * cur_gap
        if _aabb_gap_sq_f64(lo_a, hi_a, lo_b, hi_b) >= cur_gap_sq:
            return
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
        d2 = _tri_tri_dist_sq_f64(p0, p1, p2, b0, b1, b2, ov)
        if d2 < cur_gap_sq:
            wp.atomic_min(out_max_t, wp.int32(1), wp.sqrt(wp.max(zero, d2)))

    @wp.kernel
    def _swept_init_max_t_kernel(
        out_max_t: wp.array(dtype=wp.float64),
        t_init: wp.float64,
        gap_init: wp.float64,
    ) -> None:
        out_max_t[0] = t_init
        out_max_t[1] = gap_init

    @wp.kernel
    def _swept_compact_slot_tris_kernel(
        cand_out: wp.array(dtype=wp.vec2i),
        target_k: wp.int32,
        next_active: wp.array(dtype=wp.int32),
        next_cnt: wp.array(dtype=wp.int32),
    ) -> None:
        i = wp.tid()
        rec = cand_out[i]
        if rec[0] == target_k:
            slot = wp.atomic_add(next_cnt, wp.int32(0), wp.int32(1))
            next_active[slot] = rec[1]

    _SWEPT_KERNELS = {
        "init_radial_f64": _swept_init_radial_f64_kernel,
        "part_radial_bounds_f64": _swept_part_radial_bounds_f64_kernel,
        "init_buffers": _swept_init_buffers_kernel,
        "init_batch_seed": _swept_init_batch_seed_kernel,
        "init_batch_buffers": _swept_init_batch_buffers_kernel,
        "init_max_t": _swept_init_max_t_kernel,
        "filter_active_tris": _swept_filter_active_tris_kernel,
        "ub_seed_dual_batch": _swept_ub_seed_dual_batch_kernel,
        "kary_f32_screen_batch": _swept_kary_f32_screen_batch_kernel,
        "kary_f64_pair_refine_batch": _swept_kary_f64_pair_refine_batch_kernel,
        "solve_pairs_max_t_batch": _swept_solve_pairs_max_t_batch_f64_kernel,
        "eval_pairs_at_t_batch": _swept_eval_pairs_at_t_batch_f64_kernel,
        "compact_slot_tris": _swept_compact_slot_tris_kernel,
    }
    return _SWEPT_KERNELS
