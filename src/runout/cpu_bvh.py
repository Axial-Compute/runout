"""Deterministic pure-NumPy/SciPy FP64 CPU BVH & exact geometry engine."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .mesh_utils import _aabb_gap_f64


@dataclass
class _CpuBvh:
    """Compact SAH+median binary AABB BVH with cached leaf-ordered geometry, SoA ray slabs & cKDTree."""

    bbox_lo: np.ndarray        # float64[N_nodes, 3]
    bbox_hi: np.ndarray        # float64[N_nodes, 3]
    box_center: np.ndarray     # float64[N_nodes, 3]
    box_half: np.ndarray       # float64[N_nodes, 3]
    box_ext: np.ndarray        # float64[N_nodes]
    orig_f64: np.ndarray       # float64[3] root center for conservative FP32 slab culling
    lo32_x: np.ndarray         # float32[N_nodes] conservative centered AABB min x
    lo32_y: np.ndarray         # float32[N_nodes] conservative centered AABB min y
    lo32_z: np.ndarray         # float32[N_nodes] conservative centered AABB min z
    hi32_x: np.ndarray         # float32[N_nodes] conservative centered AABB max x
    hi32_y: np.ndarray         # float32[N_nodes] conservative centered AABB max y
    hi32_z: np.ndarray         # float32[N_nodes] conservative centered AABB max z
    left: np.ndarray           # int32[N_nodes] (-1 for leaf)
    right: np.ndarray          # int32[N_nodes] (-1 for leaf)
    leaf_start: np.ndarray     # int32[N_nodes]
    leaf_count: np.ndarray     # int32[N_nodes]
    order: np.ndarray          # int32[N_tris] original tri index per leaf-ordered slot
    inv_order: np.ndarray      # int32[N_tris] leaf-ordered slot per original tri index
    tri_pts: np.ndarray        # float64[N_tris, 3, 3] original-order triangle vertices
    ord_tri: np.ndarray        # float64[N_tris, 3, 3] leaf-ordered triangle vertices
    ord_lo: np.ndarray         # float64[N_tris, 3] leaf-ordered triangle AABB min
    ord_hi: np.ndarray         # float64[N_tris, 3] leaf-ordered triangle AABB max
    ord_v0: np.ndarray         # float64[N_tris, 3] leaf-ordered v0
    ord_e1: np.ndarray         # float64[N_tris, 3] leaf-ordered v1 - v0
    ord_e2: np.ndarray         # float64[N_tris, 3] leaf-ordered v2 - v0
    v0x: np.ndarray            # float64[N_tris] contiguous SoA v0.x
    v0y: np.ndarray            # float64[N_tris] contiguous SoA v0.y
    v0z: np.ndarray            # float64[N_tris] contiguous SoA v0.z
    e1x: np.ndarray            # float64[N_tris] contiguous SoA e1.x
    e1y: np.ndarray            # float64[N_tris] contiguous SoA e1.y
    e1z: np.ndarray            # float64[N_tris] contiguous SoA e1.z
    e2x: np.ndarray            # float64[N_tris] contiguous SoA e2.x
    e2y: np.ndarray            # float64[N_tris] contiguous SoA e2.y
    e2z: np.ndarray            # float64[N_tris] contiguous SoA e2.z
    ord_n_unit: np.ndarray     # float64[N_tris, 3] leaf-ordered unit face normals
    ord_n_ok: np.ndarray       # bool[N_tris] non-degenerate face normal mask
    tri_cent: np.ndarray       # float64[N_tris, 3] original-order triangle centroids
    _kdtree: Any = field(default=None, repr=False)
    _kdtree_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _wn_dipole: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    def get_kdtree(self) -> Any:
        """Lazily build and cache a SciPy cKDTree over triangle centroids (thread-safe)."""
        tree = self._kdtree
        if tree is not None:
            return tree
        with self._kdtree_lock:
            tree = self._kdtree
            if tree is None:
                from scipy.spatial import cKDTree

                tree = cKDTree(self.tri_cent)
                self._kdtree = tree
            return tree

    def get_wn_dipole(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lazily build per-node Barnes-Hut winding-number dipole moments `(area_n, cent, rad)`."""
        cached = self._wn_dipole
        if cached is not None:
            return cached
        with self._kdtree_lock:
            cached = self._wn_dipole
            if cached is not None:
                return cached
            n_nodes = int(self.bbox_lo.shape[0])
            area_n = np.zeros((n_nodes, 3), dtype=np.float64)
            cent = np.zeros((n_nodes, 3), dtype=np.float64)
            rad = np.zeros(n_nodes, dtype=np.float64)
            if n_nodes > 0 and self.ord_tri.shape[0] > 0:
                tri_an = 0.5 * _cross3_np(self.ord_e1, self.ord_e2)
                tri_a = np.linalg.norm(tri_an, axis=1)
                tri_c = (self.ord_tri[:, 0] + self.ord_tri[:, 1] + self.ord_tri[:, 2]) * (1.0 / 3.0)
                node_a = np.zeros(n_nodes, dtype=np.float64)
                for ni in range(n_nodes - 1, -1, -1):
                    lc = int(self.leaf_count[ni])
                    if lc > 0:
                        s = int(self.leaf_start[ni])
                        e = s + lc
                        an_sum = np.sum(tri_an[s:e], axis=0)
                        a_sum = float(np.sum(tri_a[s:e]))
                        area_n[ni] = an_sum
                        node_a[ni] = a_sum
                        if a_sum > 1.0e-30:
                            c_n = np.sum(tri_c[s:e] * tri_a[s:e, None], axis=0) / a_sum
                        else:
                            c_n = self.box_center[ni]
                        cent[ni] = c_n
                        # Exact conservative radius bounding all vertices in this node
                        d_lo = np.abs(self.bbox_lo[ni] - c_n)
                        d_hi = np.abs(self.bbox_hi[ni] - c_n)
                        rad[ni] = float(np.linalg.norm(np.maximum(d_lo, d_hi)))
                    else:
                        li = int(self.left[ni])
                        ri = int(self.right[ni])
                        area_n[ni] = area_n[li] + area_n[ri]
                        a_sum = float(node_a[li] + node_a[ri])
                        node_a[ni] = a_sum
                        if a_sum > 1.0e-30:
                            c_n = (cent[li] * node_a[li] + cent[ri] * node_a[ri]) / a_sum
                        else:
                            c_n = self.box_center[ni]
                        cent[ni] = c_n
                        d_lo = np.abs(self.bbox_lo[ni] - c_n)
                        d_hi = np.abs(self.bbox_hi[ni] - c_n)
                        rad[ni] = float(np.linalg.norm(np.maximum(d_lo, d_hi)))
            cached = (area_n, cent, rad)
            self._wn_dipole = cached
            return cached


def _dot3_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _cross3_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _aabb_gap_sq_batch(
    alo: np.ndarray, ahi: np.ndarray, blo: np.ndarray, bhi: np.ndarray
) -> np.ndarray:
    """Fast vectorized FP64 squared gap between paired AABBs `[N, 3]`."""
    dx = np.maximum(0.0, np.maximum(alo[:, 0] - bhi[:, 0], blo[:, 0] - ahi[:, 0]))
    dy = np.maximum(0.0, np.maximum(alo[:, 1] - bhi[:, 1], blo[:, 1] - ahi[:, 1]))
    dz = np.maximum(0.0, np.maximum(alo[:, 2] - bhi[:, 2], blo[:, 2] - ahi[:, 2]))
    return dx * dx + dy * dy + dz * dz


def _build_cpu_bvh(tri_pts: np.ndarray, *, leaf_size: int = 8) -> _CpuBvh:
    tri_pts = np.ascontiguousarray(tri_pts, dtype=np.float64)
    n_t = int(tri_pts.shape[0])
    if n_t == 0:
        z3 = np.zeros((0, 3), dtype=np.float64)
        z33 = np.zeros((0, 3, 3), dtype=np.float64)
        z1 = np.zeros(0, dtype=np.float64)
        z1f = np.zeros(0, dtype=np.float32)
        zi = np.zeros(0, dtype=np.int32)
        return _CpuBvh(
            bbox_lo=z3,
            bbox_hi=z3,
            box_center=z3,
            box_half=z3,
            box_ext=z1,
            orig_f64=np.zeros(3, dtype=np.float64),
            lo32_x=z1f,
            lo32_y=z1f,
            lo32_z=z1f,
            hi32_x=z1f,
            hi32_y=z1f,
            hi32_z=z1f,
            left=zi,
            right=zi,
            leaf_start=zi,
            leaf_count=zi,
            order=zi,
            inv_order=zi,
            tri_pts=z33,
            ord_tri=z33,
            ord_lo=z3,
            ord_hi=z3,
            ord_v0=z3,
            ord_e1=z3,
            ord_e2=z3,
            v0x=z1,
            v0y=z1,
            v0z=z1,
            e1x=z1,
            e1y=z1,
            e1z=z1,
            e2x=z1,
            e2y=z1,
            e2z=z1,
            ord_n_unit=z3,
            ord_n_ok=np.zeros(0, dtype=bool),
            tri_cent=z3,
        )

    cent_orig = np.ascontiguousarray(
        (tri_pts[:, 0] + tri_pts[:, 1] + tri_pts[:, 2]) * (1.0 / 3.0),
        dtype=np.float64,
    )
    tri_lo_orig = np.minimum(np.minimum(tri_pts[:, 0], tri_pts[:, 1]), tri_pts[:, 2])
    tri_hi_orig = np.maximum(np.maximum(tri_pts[:, 0], tri_pts[:, 1]), tri_pts[:, 2])
    cent_work = cent_orig.copy()
    order = np.arange(n_t, dtype=np.int32)

    cap = max(2 * ((n_t + leaf_size - 1) // max(1, leaf_size)) + 64, 64)
    left = np.full(cap, -1, dtype=np.int32)
    right = np.full(cap, -1, dtype=np.int32)
    l_start = np.zeros(cap, dtype=np.int32)
    l_count = np.zeros(cap, dtype=np.int32)

    # Top-down subsampled 8-bin SAH (for cnt >= 128) + median split (for cnt < 128)
    node_count = 1
    leaf_nodes: list[int] = []
    level_internal: list[list[int]] = []
    stack: list[tuple[int, int, int, int]] = [(0, 0, n_t, 0)]
    nbins = 8
    while stack:
        nid, start, end, depth = stack.pop()
        cnt = end - start
        if cnt <= leaf_size:
            l_start[nid] = start
            l_count[nid] = cnt
            leaf_nodes.append(nid)
            continue
        c_sub = cent_work[start:end]
        c_min = c_sub.min(axis=0)
        c_max = c_sub.max(axis=0)
        ext0 = float(c_max[0] - c_min[0])
        ext1 = float(c_max[1] - c_min[1])
        ext2 = float(c_max[2] - c_min[2])
        if ext0 >= ext1 and ext0 >= ext2:
            axis, max_ext = 0, ext0
        elif ext1 >= ext2:
            axis, max_ext = 1, ext1
        else:
            axis, max_ext = 2, ext2
        if max_ext <= 1.0e-15:
            l_start[nid] = start
            l_count[nid] = cnt
            leaf_nodes.append(nid)
            continue

        n_left = 0
        if cnt >= 512:
            # Deterministic subsampled 8-bin SAH over 3 axes for top-level CAD spatial splits
            stride = max(1, cnt // 256)
            c_samp = c_sub[::stride]
            o_samp = order[start:end:stride]
            lo_samp = tri_lo_orig[o_samp]
            hi_samp = tri_hi_orig[o_samp]
            n_s = int(c_samp.shape[0])
            best_cost = 1.0e300
            best_ax = axis
            best_split = 4
            exts = (ext0, ext1, ext2)
            for ax in (0, 1, 2):
                ex = exts[ax]
                if ex <= 1.0e-15:
                    continue
                scale_b = nbins / ex
                b_idx = np.clip(
                    ((c_samp[:, ax] - c_min[ax]) * scale_b).astype(np.int32),
                    0,
                    nbins - 1,
                )
                counts = np.bincount(b_idx, minlength=nbins)
                blo = np.full((nbins, 3), np.inf, dtype=np.float64)
                bhi = np.full((nbins, 3), -np.inf, dtype=np.float64)
                for b_k in range(nbins):
                    if counts[b_k] > 0:
                        mb = b_idx == b_k
                        blo[b_k] = lo_samp[mb].min(axis=0)
                        bhi[b_k] = hi_samp[mb].max(axis=0)
                l_cnt = np.cumsum(counts)[:-1]
                r_cnt = n_s - l_cnt
                valid_s = (l_cnt > 0) & (r_cnt > 0)
                if not np.any(valid_s):
                    continue
                l_lo = np.minimum.accumulate(blo, axis=0)[:-1]
                l_hi = np.maximum.accumulate(bhi, axis=0)[:-1]
                r_lo = np.minimum.accumulate(blo[::-1], axis=0)[::-1][1:]
                r_hi = np.maximum.accumulate(bhi[::-1], axis=0)[::-1][1:]
                ld = np.maximum(0.0, l_hi - l_lo)
                rd = np.maximum(0.0, r_hi - r_lo)
                la = ld[:, 0] * ld[:, 1] + ld[:, 1] * ld[:, 2] + ld[:, 2] * ld[:, 0]
                ra = rd[:, 0] * rd[:, 1] + rd[:, 1] * rd[:, 2] + rd[:, 2] * rd[:, 0]
                costs = np.where(valid_s, l_cnt * la + r_cnt * ra, 1.0e300)
                si = int(np.argmin(costs))
                if costs[si] < best_cost:
                    best_cost = float(costs[si])
                    best_ax = ax
                    best_split = si + 1
            if best_cost < 1.0e299:
                thresh = c_min[best_ax] + (best_split / nbins) * exts[best_ax]
                lm = c_sub[:, best_ax] < thresh
                n_left = int(np.count_nonzero(lm))
                if 0 < n_left < cnt:
                    rm = ~lm
                    cent_work[start:end] = np.concatenate([c_sub[lm], c_sub[rm]], axis=0)
                    osub = order[start:end]
                    order[start:end] = np.concatenate([osub[lm], osub[rm]])
                else:
                    n_left = 0

        if n_left == 0:
            half = cnt >> 1
            part = np.argpartition(c_sub[:, axis], half)
            cent_work[start:end] = c_sub[part]
            order[start:end] = order[start:end][part]
            n_left = half

        mid = start + n_left
        lc = node_count
        rc = node_count + 1
        node_count += 2
        if node_count > left.shape[0]:
            grow = left.shape[0]
            left = np.concatenate([left, np.full(grow, -1, dtype=np.int32)])
            right = np.concatenate([right, np.full(grow, -1, dtype=np.int32)])
            l_start = np.concatenate([l_start, np.zeros(grow, dtype=np.int32)])
            l_count = np.concatenate([l_count, np.zeros(grow, dtype=np.int32)])
        left[nid] = lc
        right[nid] = rc
        if depth >= len(level_internal):
            level_internal.append([nid])
        else:
            level_internal[depth].append(nid)
        stack.append((rc, mid, end, depth + 1))
        stack.append((lc, start, mid, depth + 1))

    left = np.ascontiguousarray(left[:node_count])
    right = np.ascontiguousarray(right[:node_count])
    l_start = np.ascontiguousarray(l_start[:node_count])
    l_count = np.ascontiguousarray(l_count[:node_count])
    order = np.ascontiguousarray(order)
    inv_order = np.empty(n_t, dtype=np.int32)
    inv_order[order] = np.arange(n_t, dtype=np.int32)

    # Pre-reorder triangle geometry into contiguous BVH leaf order + SoA ray arrays
    ord_tri = np.ascontiguousarray(tri_pts[order], dtype=np.float64)
    ord_v0 = np.ascontiguousarray(ord_tri[:, 0], dtype=np.float64)
    ord_v1 = ord_tri[:, 1]
    ord_v2 = ord_tri[:, 2]
    ord_lo = np.ascontiguousarray(tri_lo_orig[order], dtype=np.float64)
    ord_hi = np.ascontiguousarray(tri_hi_orig[order], dtype=np.float64)
    ord_e1 = np.ascontiguousarray(ord_v1 - ord_v0, dtype=np.float64)
    ord_e2 = np.ascontiguousarray(ord_v2 - ord_v0, dtype=np.float64)
    n_raw = _cross3_np(ord_e1, ord_e2)
    n_sq = _dot3_np(n_raw, n_raw)
    ord_n_ok = n_sq > 1.0e-30
    inv_n = np.where(ord_n_ok, 1.0 / np.sqrt(np.where(ord_n_ok, n_sq, 1.0)), 0.0)
    ord_n_unit = np.ascontiguousarray(n_raw * inv_n[:, None], dtype=np.float64)

    # Vectorized bottom-up AABB construction (1 reduceat for all leaves + ~depth ops for internals)
    b_lo = np.empty((node_count, 3), dtype=np.float64)
    b_hi = np.empty((node_count, 3), dtype=np.float64)
    leaf_arr = np.asarray(leaf_nodes, dtype=np.int32)
    ls_arr = l_start[leaf_arr]
    ord_ls = np.argsort(ls_arr)
    leaf_sorted = leaf_arr[ord_ls]
    starts_sorted = ls_arr[ord_ls]
    b_lo[leaf_sorted] = np.minimum.reduceat(ord_lo, starts_sorted, axis=0)
    b_hi[leaf_sorted] = np.maximum.reduceat(ord_hi, starts_sorted, axis=0)
    for d in range(len(level_internal) - 1, -1, -1):
        idx = np.asarray(level_internal[d], dtype=np.int32)
        lc_i = left[idx]
        rc_i = right[idx]
        b_lo[idx] = np.minimum(b_lo[lc_i], b_lo[rc_i])
        b_hi[idx] = np.maximum(b_hi[lc_i], b_hi[rc_i])

    box_center = np.ascontiguousarray(0.5 * (b_lo + b_hi), dtype=np.float64)
    box_half = np.ascontiguousarray(0.5 * (b_hi - b_lo), dtype=np.float64)
    box_ext = np.ascontiguousarray((b_hi - b_lo).max(axis=1), dtype=np.float64)

    # Conservative centered FP32 SoA node bounds (100% sound culling; leaves stay strict FP64)
    orig_f64 = np.ascontiguousarray(box_center[0], dtype=np.float64)
    c_lo = b_lo - orig_f64[None, :]
    c_hi = b_hi - orig_f64[None, :]
    slab_pad = np.maximum(1.0e-4, 1.0e-4 * np.maximum(np.abs(c_lo), np.abs(c_hi)))
    lo32 = (c_lo - slab_pad).astype(np.float32)
    hi32 = (c_hi + slab_pad).astype(np.float32)

    return _CpuBvh(
        bbox_lo=np.ascontiguousarray(b_lo),
        bbox_hi=np.ascontiguousarray(b_hi),
        box_center=box_center,
        box_half=box_half,
        box_ext=box_ext,
        orig_f64=orig_f64,
        lo32_x=np.ascontiguousarray(lo32[:, 0]),
        lo32_y=np.ascontiguousarray(lo32[:, 1]),
        lo32_z=np.ascontiguousarray(lo32[:, 2]),
        hi32_x=np.ascontiguousarray(hi32[:, 0]),
        hi32_y=np.ascontiguousarray(hi32[:, 1]),
        hi32_z=np.ascontiguousarray(hi32[:, 2]),
        left=left,
        right=right,
        leaf_start=l_start,
        leaf_count=l_count,
        order=order,
        inv_order=inv_order,
        tri_pts=tri_pts,
        ord_tri=ord_tri,
        ord_lo=ord_lo,
        ord_hi=ord_hi,
        ord_v0=ord_v0,
        ord_e1=ord_e1,
        ord_e2=ord_e2,
        v0x=np.ascontiguousarray(ord_v0[:, 0]),
        v0y=np.ascontiguousarray(ord_v0[:, 1]),
        v0z=np.ascontiguousarray(ord_v0[:, 2]),
        e1x=np.ascontiguousarray(ord_e1[:, 0]),
        e1y=np.ascontiguousarray(ord_e1[:, 1]),
        e1z=np.ascontiguousarray(ord_e1[:, 2]),
        e2x=np.ascontiguousarray(ord_e2[:, 0]),
        e2y=np.ascontiguousarray(ord_e2[:, 1]),
        e2z=np.ascontiguousarray(ord_e2[:, 2]),
        ord_n_unit=ord_n_unit,
        ord_n_ok=ord_n_ok,
        tri_cent=cent_orig,
    )


def _pt_tri_dist_sq_np(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized exact FP64 squared distance from points `p [N, 3]` to triangles `t [N, 3, 3]`."""
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    a = t[:, 0]
    b = t[:, 1]
    c = t[:, 2]
    ab = b - a
    ac = c - a
    ap = p - a

    # 3 edges: (a,b), (b,c), (c,a)
    bc = c - b
    bp = p - b
    ca = a - c
    cp = p - c

    e0_sq = np.maximum(_dot3_np(ab, ab), 1.0e-30)
    t0 = np.clip(_dot3_np(ap, ab) / e0_sq, 0.0, 1.0)
    r0 = ap - t0[:, None] * ab
    best_d2 = _dot3_np(r0, r0)

    e1_sq = np.maximum(_dot3_np(bc, bc), 1.0e-30)
    t1 = np.clip(_dot3_np(bp, bc) / e1_sq, 0.0, 1.0)
    r1 = bp - t1[:, None] * bc
    best_d2 = np.minimum(best_d2, _dot3_np(r1, r1))

    e2_sq = np.maximum(_dot3_np(ca, ca), 1.0e-30)
    t2 = np.clip(_dot3_np(cp, ca) / e2_sq, 0.0, 1.0)
    r2 = cp - t2[:, None] * ca
    best_d2 = np.minimum(best_d2, _dot3_np(r2, r2))

    # Interior face projection
    d00 = _dot3_np(ab, ab)
    d01 = _dot3_np(ab, ac)
    d11 = _dot3_np(ac, ac)
    d20 = _dot3_np(ap, ab)
    d21 = _dot3_np(ap, ac)
    den = d00 * d11 - d01 * d01
    ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
    iv = 1.0 / np.where(ok, den, 1.0)
    u = (d11 * d20 - d01 * d21) * iv
    v = (d00 * d21 - d01 * d20) * iv
    in_f = ok & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
    if np.any(in_f):
        qf = a[in_f] + u[in_f, None] * ab[in_f] + v[in_f, None] * ac[in_f]
        df = p[in_f] - qf
        best_d2[in_f] = np.minimum(best_d2[in_f], _dot3_np(df, df))
    return np.maximum(0.0, best_d2)


def _dd_two_sum_np(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _dd_two_prod_np(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = a * b
    ca = 134217729.0 * a
    ahi = ca - (ca - a)
    alo = a - ahi
    cb = 134217729.0 * b
    bhi = cb - (cb - b)
    blo = b - bhi
    err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo
    return p, err


def _dd_add_np(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    sh, sl = _dd_two_sum_np(ah, bh)
    th, tl = _dd_two_sum_np(al, bl)
    c = sl + th
    vh, vl = _dd_two_sum_np(sh, c)
    w = tl + vl
    return _dd_two_sum_np(vh, w)


def _dd_sub_np(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return _dd_add_np(ah, al, -bh, -bl)


def _dd_mul_np(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ph, pl = _dd_two_prod_np(ah, bh)
    c = ah * bl + al * bh
    return _dd_two_sum_np(ph, pl + c)


def _dd_dot3_np(
    axh: np.ndarray, axl: np.ndarray, ayh: np.ndarray, ayl: np.ndarray, azh: np.ndarray, azl: np.ndarray,
    bxh: np.ndarray, bxl: np.ndarray, byh: np.ndarray, byl: np.ndarray, bzh: np.ndarray, bzl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pxh, pxl = _dd_mul_np(axh, axl, bxh, bxl)
    pyh, pyl = _dd_mul_np(ayh, ayl, byh, byl)
    pzh, pzl = _dd_mul_np(azh, azl, bzh, bzl)
    sxyh, sxyl = _dd_add_np(pxh, pxl, pyh, pyl)
    return _dd_add_np(sxyh, sxyl, pzh, pzl)


def _dd_cross3_np(
    axh: np.ndarray, axl: np.ndarray, ayh: np.ndarray, ayl: np.ndarray, azh: np.ndarray, azl: np.ndarray,
    bxh: np.ndarray, bxl: np.ndarray, byh: np.ndarray, byl: np.ndarray, bzh: np.ndarray, bzl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m1h, m1l = _dd_mul_np(ayh, ayl, bzh, bzl)
    m2h, m2l = _dd_mul_np(azh, azl, byh, byl)
    cxh, cxl = _dd_sub_np(m1h, m1l, m2h, m2l)

    m3h, m3l = _dd_mul_np(azh, azl, bxh, bxl)
    m4h, m4l = _dd_mul_np(axh, axl, bzh, bzl)
    cyh, cyl = _dd_sub_np(m3h, m3l, m4h, m4l)

    m5h, m5l = _dd_mul_np(axh, axl, byh, byl)
    m6h, m6l = _dd_mul_np(ayh, ayl, bxh, bxl)
    czh, czl = _dd_sub_np(m5h, m5l, m6h, m6l)
    return cxh, cxl, cyh, cyl, czh, czl


def _dd_pt_seg_dist_sq_np(
    p: np.ndarray,
    a: np.ndarray,
    dxh: np.ndarray, dxl: np.ndarray,
    dyh: np.ndarray, dyl: np.ndarray,
    dzh: np.ndarray, dzl: np.ndarray,
    len_sq_f: np.ndarray,
) -> np.ndarray:
    vxh, vxl = _dd_two_sum_np(p[:, 0], -a[:, 0])
    vyh, vyl = _dd_two_sum_np(p[:, 1], -a[:, 1])
    vzh, vzl = _dd_two_sum_np(p[:, 2], -a[:, 2])
    prh, prl = _dd_dot3_np(vxh, vxl, vyh, vyl, vzh, vzl, dxh, dxl, dyh, dyl, dzh, dzl)
    safe_l = np.where(len_sq_f > 0.0, len_sq_f, 1.0)
    t_f = np.where(len_sq_f > 0.0, np.clip((prh + prl) / safe_l, 0.0, 1.0), 0.0)
    z0 = np.zeros_like(t_f)
    txh, txl = _dd_mul_np(t_f, z0, dxh, dxl)
    tyh, tyl = _dd_mul_np(t_f, z0, dyh, dyl)
    tzh, tzl = _dd_mul_np(t_f, z0, dzh, dzl)
    rxh, rxl = _dd_sub_np(vxh, vxl, txh, txl)
    ryh, ryl = _dd_sub_np(vyh, vyl, tyh, tyl)
    rzh, rzl = _dd_sub_np(vzh, vzl, tzh, tzl)
    interior = (t_f > 0.0) & (t_f < 1.0) & (len_sq_f > 0.0)
    if np.any(interior):
        res_h, res_l = _dd_dot3_np(rxh, rxl, ryh, ryl, rzh, rzl, dxh, dxl, dyh, dyl, dzh, dzl)
        dt = np.where(interior, (res_h + res_l) / safe_l, 0.0)
        # Keep clamped inside [0, 1]
        t_new = np.clip(t_f + dt, 0.0, 1.0)
        dt = t_new - t_f
        dtxh, dtxl = _dd_mul_np(dt, z0, dxh, dxl)
        dtyh, dtyl = _dd_mul_np(dt, z0, dyh, dyl)
        dtzh, dtzl = _dd_mul_np(dt, z0, dzh, dzl)
        rxh, rxl = _dd_sub_np(rxh, rxl, dtxh, dtxl)
        ryh, ryl = _dd_sub_np(ryh, ryl, dtyh, dtyl)
        rzh, rzl = _dd_sub_np(rzh, rzl, dtzh, dtzl)
    d2h, d2l = _dd_dot3_np(rxh, rxl, ryh, ryl, rzh, rzl, rxh, rxl, ryh, ryl, rzh, rzl)
    return np.maximum(0.0, d2h + d2l)


def _seg_seg_dist_sq_dd_np(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """106-bit double-double exact segment-segment squared distance for ill-conditioned / nearly-parallel edges."""
    d1xh, d1xl = _dd_two_sum_np(q1[:, 0], -p1[:, 0])
    d1yh, d1yl = _dd_two_sum_np(q1[:, 1], -p1[:, 1])
    d1zh, d1zl = _dd_two_sum_np(q1[:, 2], -p1[:, 2])

    d2xh, d2xl = _dd_two_sum_np(q2[:, 0], -p2[:, 0])
    d2yh, d2yl = _dd_two_sum_np(q2[:, 1], -p2[:, 1])
    d2zh, d2zl = _dd_two_sum_np(q2[:, 2], -p2[:, 2])

    rxh, rxl = _dd_two_sum_np(p1[:, 0], -p2[:, 0])
    ryh, ryl = _dd_two_sum_np(p1[:, 1], -p2[:, 1])
    rzh, rzl = _dd_two_sum_np(p1[:, 2], -p2[:, 2])

    ah, al = _dd_dot3_np(d1xh, d1xl, d1yh, d1yl, d1zh, d1zl, d1xh, d1xl, d1yh, d1yl, d1zh, d1zl)
    eh, el = _dd_dot3_np(d2xh, d2xl, d2yh, d2yl, d2zh, d2zl, d2xh, d2xl, d2yh, d2yl, d2zh, d2zl)
    a_f = ah + al
    e_f = eh + el

    wxh, wxl, wyh, wyl, wzh, wzl = _dd_cross3_np(
        d1xh, d1xl, d1yh, d1yl, d1zh, d1zl, d2xh, d2xl, d2yh, d2yl, d2zh, d2zl
    )
    wsqh, wsql = _dd_dot3_np(wxh, wxl, wyh, wyl, wzh, wzl, wxh, wxl, wyh, wyl, wzh, wzl)
    wsq_f = wsqh + wsql

    # Shift r along d1 so ||r_s|| is O(perp gap) instead of O(L)
    rd1h, rd1l = _dd_dot3_np(rxh, rxl, ryh, ryl, rzh, rzl, d1xh, d1xl, d1yh, d1yl, d1zh, d1zl)
    safe_a = np.where(a_f > 0.0, a_f, 1.0)
    k = np.where(a_f > 0.0, (rd1h + rd1l) / safe_a, 0.0)
    z0 = np.zeros_like(k)
    kxh, kxl = _dd_mul_np(k, z0, d1xh, d1xl)
    kyh, kyl = _dd_mul_np(k, z0, d1yh, d1yl)
    kzh, kzl = _dd_mul_np(k, z0, d1zh, d1zl)
    rsxh, rsxl = _dd_sub_np(rxh, rxl, kxh, kxl)
    rsyh, rsyl = _dd_sub_np(ryh, ryl, kyh, kyl)
    rszh, rszl = _dd_sub_np(rzh, rzl, kzh, kzl)

    c2xh, c2xl, c2yh, c2yl, c2zh, c2zl = _dd_cross3_np(
        d2xh, d2xl, d2yh, d2yl, d2zh, d2zl, rsxh, rsxl, rsyh, rsyl, rszh, rszl
    )
    c1xh, c1xl, c1yh, c1yl, c1zh, c1zl = _dd_cross3_np(
        d1xh, d1xl, d1yh, d1yl, d1zh, d1zl, rsxh, rsxl, rsyh, rsyl, rszh, rszl
    )
    snumh, snuml = _dd_dot3_np(wxh, wxl, wyh, wyl, wzh, wzl, c2xh, c2xl, c2yh, c2yl, c2zh, c2zl)
    tnumh, tnuml = _dd_dot3_np(wxh, wxl, wyh, wyl, wzh, wzl, c1xh, c1xl, c1yh, c1yl, c1zh, c1zl)
    wrh, wrl = _dd_dot3_np(wxh, wxl, wyh, wyl, wzh, wzl, rsxh, rsxl, rsyh, rsyl, rszh, rszl)

    has_w = (a_f > 0.0) & (e_f > 0.0) & (wsq_f > 1.0e-300)
    safe_wsq = np.where(has_w, wsq_f, 1.0)
    s_raw = (snumh + snuml) / safe_wsq - k
    t_raw = (tnumh + tnuml) / safe_wsq
    interior = has_w & (s_raw >= 0.0) & (s_raw <= 1.0) & (t_raw >= 0.0) & (t_raw <= 1.0)

    wr_f = wrh + wrl
    d_int_sq = np.where(interior, (wr_f * wr_f) / safe_wsq, np.inf)

    if np.all(interior):
        return np.maximum(0.0, d_int_sq)

    d_b0 = _dd_pt_seg_dist_sq_np(p1, p2, d2xh, d2xl, d2yh, d2yl, d2zh, d2zl, e_f)
    d_b1 = _dd_pt_seg_dist_sq_np(q1, p2, d2xh, d2xl, d2yh, d2yl, d2zh, d2zl, e_f)
    d_b2 = _dd_pt_seg_dist_sq_np(p2, p1, d1xh, d1xl, d1yh, d1yl, d1zh, d1zl, a_f)
    d_b3 = _dd_pt_seg_dist_sq_np(q2, p1, d1xh, d1xl, d1yh, d1yl, d1zh, d1zl, a_f)
    d_bnd = np.minimum(np.minimum(d_b0, d_b1), np.minimum(d_b2, d_b3))
    return np.maximum(0.0, np.where(interior, d_int_sq, d_bnd))


def _pt_seg_dist_sq_np(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ap = p - a
    e = _dot3_np(ab, ab)
    eg = e > 1.0e-30
    t = np.where(eg, np.clip(_dot3_np(ap, ab) / np.where(eg, e, 1.0), 0.0, 1.0), 0.0)
    d = ap - t[:, None] * ab
    return np.maximum(0.0, _dot3_np(d, d))


def _seg_seg_dist_sq_np(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """Vectorized exact FP64 squared distance between segment pairs `(p1, q1)` and `(p2, q2)`."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = _dot3_np(d1, d1)
    e = _dot3_np(d2, d2)
    f = _dot3_np(d2, r)
    c = _dot3_np(d1, r)
    b = _dot3_np(d1, d2)
    ag = a > 1.0e-30
    eg = e > 1.0e-30
    ia = 1.0 / np.where(ag, a, 1.0)
    ie = 1.0 / np.where(eg, e, 1.0)

    l1 = np.sqrt(np.where(ag, a, 1.0))
    l2 = np.sqrt(np.where(eg, e, 1.0))
    u_hat = d1 / l1[:, None]
    v_hat = d2 / l2[:, None]
    w = _cross3_np(u_hat, v_hat)
    w_sq = _dot3_np(w, w)
    both_g = ag & eg
    scale_sq = np.maximum(np.maximum(a, e), _dot3_np(r, r))
    w_thresh = np.maximum(1.0e-16, 1.0e-13 * scale_sq)
    well_cond = both_g & (w_sq > w_thresh) & (scale_sq <= 1.0e8)
    near_par = both_g & (~well_cond)

    ru = _dot3_np(r, u_hat)
    rs = r - ru[:, None] * u_hat
    inv_w_sq = 1.0 / np.where(well_cond, w_sq, 1.0)
    s_raw = (_dot3_np(w, _cross3_np(v_hat, rs)) * inv_w_sq - ru) / np.where(well_cond, l1, 1.0)
    t_raw = _dot3_np(w, _cross3_np(u_hat, rs)) * inv_w_sq / np.where(well_cond, l2, 1.0)

    s_in = well_cond & (s_raw >= 0.0) & (s_raw <= 1.0)
    t_in = s_in & (t_raw >= 0.0) & (t_raw <= 1.0)
    s = np.where(well_cond, np.clip(s_raw, 0.0, 1.0), 0.0)
    t = np.where(s_in, t_raw, (b * s + f) * ie)

    s = np.where(
        t < 0.0,
        np.clip(-c * ia, 0.0, 1.0),
        np.where(t > 1.0, np.clip((b - c) * ia, 0.0, 1.0), s),
    )
    t = np.where(eg, np.clip(t, 0.0, 1.0), 0.0)
    s = np.where(~ag, 0.0, np.where(~eg, np.clip(-c * ia, 0.0, 1.0), s))
    dx = r[:, 0] + (s * d1[:, 0] - t * d2[:, 0])
    dy = r[:, 1] + (s * d1[:, 1] - t * d2[:, 1])
    dz = r[:, 2] + (s * d1[:, 2] - t * d2[:, 2])
    out = np.maximum(0.0, dx * dx + dy * dy + dz * dz)

    if np.any(t_in):
        rc = (
            rs[t_in]
            + (s_raw[t_in] * l1[t_in] + ru[t_in])[:, None] * u_hat[t_in]
            - t_raw[t_in, None] * d2[t_in]
        )
        wr = _dot3_np(w[t_in], rc)
        out[t_in] = np.maximum(0.0, (wr * wr) / w_sq[t_in])

    if np.any(near_par):
        np_idx = np.flatnonzero(near_par)
        sc_np = scale_sq[np_idx]
        small_sc = sc_np <= 1.0e6
        need_dd_mask = np.ones(np_idx.size, dtype=bool)
        if np.any(small_sc):
            sm_loc = np.flatnonzero(small_sc)
            sm_idx = np_idx[sm_loc]
            p1s, q1s, p2s, q2s = p1[sm_idx], q1[sm_idx], p2[sm_idx], q2[sm_idx]
            d_bnd = _pt_seg_dist_sq_np(p1s, p2s, q2s)
            d_bnd = np.minimum(d_bnd, _pt_seg_dist_sq_np(q1s, p2s, q2s))
            d_bnd = np.minimum(d_bnd, _pt_seg_dist_sq_np(p2s, p1s, q1s))
            d_bnd = np.minimum(d_bnd, _pt_seg_dist_sq_np(q2s, p1s, q1s))
            delta_sq = 2.0 * np.minimum(a[sm_idx], e[sm_idx]) * (w_sq[sm_idx] + 1.0e-29)
            cert_bnd = (delta_sq <= 1.0e-24) | (
                (delta_sq <= 0.5 * d_bnd) & (delta_sq * delta_sq <= 1.0e-24 * d_bnd)
            )
            if np.any(cert_bnd):
                ok_loc = sm_loc[cert_bnd]
                out[np_idx[ok_loc]] = d_bnd[cert_bnd]
                need_dd_mask[ok_loc] = False
        if np.any(need_dd_mask):
            ic = np_idx[need_dd_mask]
            out[ic] = _seg_seg_dist_sq_dd_np(p1[ic], q1[ic], p2[ic], q2[ic])

    return out


_II_9 = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.intp)
_II1_9 = np.array([1, 1, 1, 2, 2, 2, 0, 0, 0], dtype=np.intp)
_JJ_9 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.intp)
_JJ1_9 = np.array([1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.intp)


def _tri_tri_dist_batch_np(
    ta: np.ndarray,
    tb: np.ndarray,
    *,
    na_unit: np.ndarray | None = None,
    na_ok: np.ndarray | None = None,
    nb_unit: np.ndarray | None = None,
    nb_ok: np.ndarray | None = None,
    max_d_sq: float | None = None,
    return_min_only: bool = False,
) -> np.ndarray | float:
    """Vectorized exact FP64 Euclidean distance between paired triangles `ta, tb [N, 3, 3]`.

    When `max_d_sq` is supplied together with `return_min_only=True`, applies an exact
    100%-sound plane-separation lower-bound pre-filter and early-exits with `0.0` on
    coplanar/edge-face intersections.
    """
    n = ta.shape[0]
    if n == 0:
        return float("inf") if return_min_only else np.zeros(0, dtype=np.float64)

    # Sound exact FP64 plane-separation lower-bound cull when searching for min < sqrt(max_d_sq)
    if max_d_sq is not None and return_min_only and n >= 1:
        cut_lin = float(np.sqrt(max(0.0, max_d_sq))) + 1.0e-11
        if nb_unit is None or nb_ok is None:
            eb1 = tb[:, 1] - tb[:, 0]
            eb2 = tb[:, 2] - tb[:, 0]
            nb_r = _cross3_np(eb1, eb2)
            nb_s = _dot3_np(nb_r, nb_r)
            nb_ok = nb_s > 1.0e-30
            nb_unit = nb_r * np.where(nb_ok, 1.0 / np.sqrt(np.where(nb_ok, nb_s, 1.0)), 0.0)[:, None]
        b0 = tb[:, 0]
        h0 = _dot3_np(ta[:, 0] - b0, nb_unit)
        h1 = _dot3_np(ta[:, 1] - b0, nb_unit)
        h2 = _dot3_np(ta[:, 2] - b0, nb_unit)
        h_min = np.minimum(np.minimum(h0, h1), h2)
        h_max = np.maximum(np.maximum(h0, h1), h2)
        sep_b = nb_ok & ((h_min > cut_lin) | (h_max < -cut_lin))
        if np.any(sep_b):
            keep = ~sep_b
            if not np.any(keep):
                return float("inf")
            ta = ta[keep]
            tb = tb[keep]
            if na_unit is not None:
                na_unit = na_unit[keep]
            if na_ok is not None:
                na_ok = na_ok[keep]
            n = ta.shape[0]

        if na_unit is None or na_ok is None:
            ea1 = ta[:, 1] - ta[:, 0]
            ea2 = ta[:, 2] - ta[:, 0]
            na_r = _cross3_np(ea1, ea2)
            na_s = _dot3_np(na_r, na_r)
            na_ok = na_s > 1.0e-30
            na_unit = na_r * np.where(na_ok, 1.0 / np.sqrt(np.where(na_ok, na_s, 1.0)), 0.0)[:, None]
        a0 = ta[:, 0]
        g0 = _dot3_np(tb[:, 0] - a0, na_unit)
        g1 = _dot3_np(tb[:, 1] - a0, na_unit)
        g2 = _dot3_np(tb[:, 2] - a0, na_unit)
        g_min = np.minimum(np.minimum(g0, g1), g2)
        g_max = np.maximum(np.maximum(g0, g1), g2)
        sep_a = na_ok & ((g_min > cut_lin) | (g_max < -cut_lin))
        if np.any(sep_a):
            keep2 = ~sep_a
            if not np.any(keep2):
                return float("inf")
            ta = ta[keep2]
            tb = tb[keep2]
            n = ta.shape[0]

    # Check coplanar-safe exact FP64 edge-triangle intersection FIRST when return_min_only=True
    ta_lo = np.minimum(np.minimum(ta[:, 0], ta[:, 1]), ta[:, 2])
    ta_hi = np.maximum(np.maximum(ta[:, 0], ta[:, 1]), ta[:, 2])
    tb_lo = np.minimum(np.minimum(tb[:, 0], tb[:, 1]), tb[:, 2])
    tb_hi = np.maximum(np.maximum(tb[:, 0], tb[:, 1]), tb[:, 2])
    ov_aabb = (
        (ta_hi[:, 0] >= tb_lo[:, 0] - 1.0e-12)
        & (tb_hi[:, 0] >= ta_lo[:, 0] - 1.0e-12)
        & (ta_hi[:, 1] >= tb_lo[:, 1] - 1.0e-12)
        & (tb_hi[:, 1] >= ta_lo[:, 1] - 1.0e-12)
        & (ta_hi[:, 2] >= tb_lo[:, 2] - 1.0e-12)
        & (tb_hi[:, 2] >= ta_lo[:, 2] - 1.0e-12)
    )
    rem_ov = np.flatnonzero(ov_aabb)
    zero_hits: np.ndarray | None = None
    if rem_ov.size > 0:
        ra = ta[rem_ov]
        rb = tb[rem_ov]
        tr = np.concatenate([rb, rb, rb, ra, ra, ra], axis=0)
        oid = np.tile(rem_ov, 6)
        p0 = np.concatenate([ra[:, 0], ra[:, 1], ra[:, 2], rb[:, 0], rb[:, 1], rb[:, 2]], axis=0)
        p1 = np.concatenate([ra[:, 1], ra[:, 2], ra[:, 0], rb[:, 1], rb[:, 2], rb[:, 0]], axis=0)
        v0 = tr[:, 0]
        v1 = tr[:, 1]
        v2 = tr[:, 2]
        e0 = v1 - v0
        e2_raw = v2 - v0
        n_raw = _cross3_np(e0, e2_raw)
        n_sq = _dot3_np(n_raw, n_raw)
        ok_n = n_sq > 1.0e-30
        inv_n = np.where(ok_n, 1.0 / np.sqrt(np.where(ok_n, n_sq, 1.0)), 0.0)
        n_unit = n_raw * inv_n[:, None]
        h0 = _dot3_np(p0 - v0, n_unit)
        h1 = _dot3_np(p1 - v0, n_unit)
        tol = 1.0e-11
        dh = h0 - h1
        ok = (
            ok_n
            & ~((h0 > tol) & (h1 > tol))
            & ~((h0 < -tol) & (h1 < -tol))
            & (np.abs(dh) > 1.0e-20)
        )
        if np.any(ok):
            t = np.clip(h0[ok] / dh[ok], 0.0, 1.0)
            hit = p0[ok] + t[:, None] * (p1[ok] - p0[ok])
            nu = n_unit[ok]
            v0o = v0[ok]
            v1o = v1[ok]
            v2o = v2[ok]
            in_plane = np.abs(_dot3_np(hit - v0o, nu)) <= 1.0e-10
            tol_sq = tol * tol
            e0o = e0[ok]
            d0 = _dot3_np(_cross3_np(e0o, hit - v0o), nu)
            ok0 = (d0 >= 0.0) | (d0 * d0 <= tol_sq * _dot3_np(e0o, e0o))
            e1o = v2o - v1o
            d1 = _dot3_np(_cross3_np(e1o, hit - v1o), nu)
            ok1 = (d1 >= 0.0) | (d1 * d1 <= tol_sq * _dot3_np(e1o, e1o))
            e2o = v0o - v2o
            d2 = _dot3_np(_cross3_np(e2o, hit - v2o), nu)
            ok2 = (d2 >= 0.0) | (d2 * d2 <= tol_sq * _dot3_np(e2o, e2o))
            hit_mask = in_plane & ok0 & ok1 & ok2
            if np.any(hit_mask):
                if return_min_only:
                    return 0.0
                zero_hits = oid[ok][hit_mask]

    dsq9 = _seg_seg_dist_sq_np(
        ta[:, _II_9].reshape(-1, 3),
        ta[:, _II1_9].reshape(-1, 3),
        tb[:, _JJ_9].reshape(-1, 3),
        tb[:, _JJ1_9].reshape(-1, 3),
    ).reshape(n, 9)
    best = dsq9.min(axis=1)
    if zero_hits is not None:
        best[zero_hits] = 0.0

    for src, dst in ((ta, tb), (tb, ta)):
        a0 = dst[:, 0]
        ab = dst[:, 1] - a0
        ac = dst[:, 2] - a0
        d00 = _dot3_np(ab, ab)
        d01 = _dot3_np(ab, ac)
        d11 = _dot3_np(ac, ac)
        den = d00 * d11 - d01 * d01
        ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
        iv = 1.0 / np.where(ok, den, 1.0)
        ap = src - a0[:, None, :]
        d20 = (ap[:, :, 0] * ab[:, None, 0] + ap[:, :, 1] * ab[:, None, 1] + ap[:, :, 2] * ab[:, None, 2])
        d21 = (ap[:, :, 0] * ac[:, None, 0] + ap[:, :, 1] * ac[:, None, 1] + ap[:, :, 2] * ac[:, None, 2])
        u = (d11[:, None] * d20 - d01[:, None] * d21) * iv[:, None]
        v = (d00[:, None] * d21 - d01[:, None] * d20) * iv[:, None]
        in_f = ok[:, None] & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
        if np.any(in_f):
            kr, kc = np.nonzero(in_f)
            qf = a0[kr] + u[kr, kc, None] * ab[kr] + v[kr, kc, None] * ac[kr]
            df = src[kr, kc] - qf
            dsq = _dot3_np(df, df)
            np.minimum.at(best, kr, dsq)

    if return_min_only:
        return float(np.sqrt(max(0.0, float(np.min(best)))))
    return np.sqrt(np.maximum(0.0, best))


def _cpu_point_in_mesh_parity(
    pts: np.ndarray, tri_pts: np.ndarray, bvh: _CpuBvh
) -> np.ndarray:
    """Exact FP64 ray-parity inside test along a slightly tilted +X ray using `_CpuBvh`."""
    n_p = pts.shape[0]
    if n_p == 0 or bvh.bbox_lo.shape[0] == 0:
        return np.zeros(n_p, dtype=bool)

    d = np.array([1.0, 1.3180339887e-6, 2.7182818285e-6], dtype=np.float64)
    d = d / float(np.linalg.norm(d))
    dx_v, dy_v, dz_v = float(d[0]), float(d[1]), float(d[2])
    inv_dx, inv_dy, inv_dz = 1.0 / dx_v, 1.0 / dy_v, 1.0 / dz_v
    inv_dx32 = np.float32(inv_dx)
    inv_dy32 = np.float32(inv_dy)
    inv_dz32 = np.float32(inv_dz)

    b_lo, b_hi = bvh.bbox_lo, bvh.bbox_hi
    px_all = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    py_all = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    pz_all = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
    qi_all = np.flatnonzero(
        (px_all >= b_lo[0, 0] - 1.0e-9)
        & (px_all <= b_hi[0, 0] + 1.0e-9)
        & (py_all >= b_lo[0, 1] - 1.0e-9)
        & (py_all <= b_hi[0, 1] + 1.0e-9)
        & (pz_all >= b_lo[0, 2] - 1.0e-9)
        & (pz_all <= b_hi[0, 2] + 1.0e-9)
    ).astype(np.int32)
    if qi_all.size == 0:
        return np.zeros(n_p, dtype=bool)

    hits = np.zeros(n_p, dtype=np.int32)
    left_a = bvh.left
    right_a = bvh.right
    ls_a = bvh.leaf_start
    lc_a = bvh.leaf_count
    lo_x, lo_y, lo_z = bvh.lo32_x, bvh.lo32_y, bvh.lo32_z
    hi_x, hi_y, hi_z = bvh.hi32_x, bvh.hi32_y, bvh.hi32_z
    v0x, v0y, v0z = bvh.v0x, bvh.v0y, bvh.v0z
    e1x, e1y, e1z = bvh.e1x, bvh.e1y, bvh.e1z
    e2x, e2y, e2z = bvh.e2x, bvh.e2y, bvh.e2z

    orig = bvh.orig_f64
    p32_x = (px_all - orig[0]).astype(np.float32)
    p32_y = (py_all - orig[1]).astype(np.float32)
    p32_z = (pz_all - orig[2]).astype(np.float32)
    zero32 = np.float32(0.0)
    eps32 = np.float32(1.0e-3)

    chunk = 8192
    for c0 in range(0, qi_all.size, chunk):
        qi = qi_all[c0 : c0 + chunk]
        ni = np.zeros(qi.size, dtype=np.int32)
        while qi.size > 0:
            # Ray direction has strictly positive components -> no min/max swap per axis
            px_i = p32_x[qi]
            py_i = p32_y[qi]
            pz_i = p32_z[qi]
            tmin = np.maximum(zero32, (lo_x[ni] - px_i) * inv_dx32)
            tmax = (hi_x[ni] - px_i) * inv_dx32
            np.maximum(tmin, (lo_y[ni] - py_i) * inv_dy32, out=tmin)
            np.minimum(tmax, (hi_y[ni] - py_i) * inv_dy32, out=tmax)
            np.maximum(tmin, (lo_z[ni] - pz_i) * inv_dz32, out=tmin)
            np.minimum(tmax, (hi_z[ni] - pz_i) * inv_dz32, out=tmax)
            keep = tmax >= tmin - eps32
            qi = qi[keep]
            ni = ni[keep]
            if qi.size == 0:
                break
            lf = lc_a[ni] > 0
            if np.any(lf):
                q_lf = qi[lf]
                n_lf = ni[lf]
                cnt = lc_a[n_lf]
                rq = np.repeat(q_lf, cnt)
                offsets = np.arange(rq.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                slots = np.repeat(ls_a[n_lf], cnt) + offsets
                e1x_s = e1x[slots]
                e1y_s = e1y[slots]
                e1z_s = e1z[slots]
                e2x_s = e2x[slots]
                e2y_s = e2y[slots]
                e2z_s = e2z[slots]
                # h = d x e2
                hx = dy_v * e2z_s - dz_v * e2y_s
                hy = dz_v * e2x_s - dx_v * e2z_s
                hz = dx_v * e2y_s - dy_v * e2x_s
                det = e1x_s * hx + e1y_s * hy + e1z_s * hz
                ok = np.abs(det) > 1.0e-24
                iv = 1.0 / np.where(ok, det, 1.0)
                sx = px_all[rq] - v0x[slots]
                sy = py_all[rq] - v0y[slots]
                sz = pz_all[rq] - v0z[slots]
                u = iv * (sx * hx + sy * hy + sz * hz)
                ok_u = ok & (u >= 0.0) & (u <= 1.0)
                if np.any(ok_u):
                    rq = rq[ok_u]
                    u = u[ok_u]
                    iv = iv[ok_u]
                    sx = sx[ok_u]
                    sy = sy[ok_u]
                    sz = sz[ok_u]
                    e1x_s = e1x_s[ok_u]
                    e1y_s = e1y_s[ok_u]
                    e1z_s = e1z_s[ok_u]
                    e2x_s = e2x_s[ok_u]
                    e2y_s = e2y_s[ok_u]
                    e2z_s = e2z_s[ok_u]
                    # q = s x e1
                    qx = sy * e1z_s - sz * e1y_s
                    qy = sz * e1x_s - sx * e1z_s
                    qz = sx * e1y_s - sy * e1x_s
                    v = iv * (qx * dx_v + qy * dy_v + qz * dz_v)
                    t = iv * (e2x_s * qx + e2y_s * qy + e2z_s * qz)
                    hit = (v >= 0.0) & (u + v <= 1.0) & (t > 1.0e-11)
                    if np.any(hit):
                        np.add.at(hits, rq[hit], 1)
            if np.any(~lf):
                ni_in = ni[~lf]
                qi_in = qi[~lf]
                qi = np.concatenate([qi_in, qi_in])
                ni = np.concatenate([left_a[ni_in], right_a[ni_in]])
            else:
                break

    return (hits & 1) == 1


def _solid_angle_batch_fp64(
    pts: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> np.ndarray:
    """Exact Van Oosterom & Strackee signed solid angle of triangles `(v0,v1,v2)` at `pts`."""
    # pts: [P, 3], v0/v1/v2: [T, 3] -> returns [P] sum of solid angles
    a = v0[None, :, :] - pts[:, None, :]
    b = v1[None, :, :] - pts[:, None, :]
    c = v2[None, :, :] - pts[:, None, :]
    la = np.sqrt(np.einsum("ijk,ijk->ij", a, a))
    lb = np.sqrt(np.einsum("ijk,ijk->ij", b, b))
    lc = np.sqrt(np.einsum("ijk,ijk->ij", c, c))
    bc_x = b[:, :, 1] * c[:, :, 2] - b[:, :, 2] * c[:, :, 1]
    bc_y = b[:, :, 2] * c[:, :, 0] - b[:, :, 0] * c[:, :, 2]
    bc_z = b[:, :, 0] * c[:, :, 1] - b[:, :, 1] * c[:, :, 0]
    num = a[:, :, 0] * bc_x + a[:, :, 1] * bc_y + a[:, :, 2] * bc_z
    ab = np.einsum("ijk,ijk->ij", a, b)
    bc = np.einsum("ijk,ijk->ij", b, c)
    ca = np.einsum("ijk,ijk->ij", c, a)
    den = la * lb * lc + ab * lc + bc * la + ca * lb
    return np.sum(2.0 * np.arctan2(num, den), axis=1)


def _cpu_point_in_mesh_winding_number(
    pts: np.ndarray,
    tri_pts: np.ndarray,
    bvh: _CpuBvh,
    *,
    abs_threshold: float = 0.5,
    accuracy: float = 2.0,
) -> np.ndarray:
    """FP64 generalized winding number containment `|w(p)| > abs_threshold` for open/non-watertight meshes."""
    n_p = int(pts.shape[0])
    n_t = int(bvh.ord_tri.shape[0])
    if n_p == 0 or n_t == 0:
        return np.zeros(n_p, dtype=bool)

    pts_f64 = np.ascontiguousarray(pts, dtype=np.float64)
    inv_4pi = 1.0 / (4.0 * math.pi)

    # Exact chunked solid-angle evaluation for small/medium open meshes
    if n_t <= 1024 or (n_p * n_t) <= 1_500_000:
        v0 = np.ascontiguousarray(tri_pts[:, 0], dtype=np.float64)
        v1 = np.ascontiguousarray(tri_pts[:, 1], dtype=np.float64)
        v2 = np.ascontiguousarray(tri_pts[:, 2], dtype=np.float64)
        omega = np.zeros(n_p, dtype=np.float64)
        t_chunk = min(n_t, 512)
        p_chunk = max(1, min(n_p, 65536 // max(1, t_chunk)))
        for p0 in range(0, n_p, p_chunk):
            p1 = min(n_p, p0 + p_chunk)
            acc = np.zeros(p1 - p0, dtype=np.float64)
            ps = pts_f64[p0:p1]
            for t0 in range(0, n_t, t_chunk):
                t1 = min(n_t, t0 + t_chunk)
                acc += _solid_angle_batch_fp64(ps, v0[t0:t1], v1[t0:t1], v2[t0:t1])
            omega[p0:p1] = acc
        return np.abs(omega * inv_4pi) > float(abs_threshold)

    # Hierarchical Barnes-Hut dipole traversal on `_CpuBvh` for large open meshes
    area_n, cent, rad = bvh.get_wn_dipole()
    left_a = bvh.left
    right_a = bvh.right
    ls_a = bvh.leaf_start
    lc_a = bvh.leaf_count
    ord_v0 = bvh.ord_tri[:, 0]
    ord_v1 = bvh.ord_tri[:, 1]
    ord_v2 = bvh.ord_tri[:, 2]
    beta2 = float(accuracy) * float(accuracy)
    omega = np.zeros(n_p, dtype=np.float64)

    p_batch = 1024
    for p0 in range(0, n_p, p_batch):
        p1 = min(n_p, p0 + p_batch)
        qi = np.arange(p0, p1, dtype=np.int32)
        ni = np.zeros(qi.size, dtype=np.int32)
        while qi.size > 0:
            lf = lc_a[ni] > 0
            if np.any(lf):
                q_lf = qi[lf]
                n_lf = ni[lf]
                cnt = lc_a[n_lf]
                rq = np.repeat(q_lf, cnt)
                offsets = np.arange(rq.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                slots = np.repeat(ls_a[n_lf], cnt) + offsets
                pq = pts_f64[rq]
                a = ord_v0[slots] - pq
                b = ord_v1[slots] - pq
                c = ord_v2[slots] - pq
                la = np.sqrt(_dot3_np(a, a))
                lb = np.sqrt(_dot3_np(b, b))
                lc = np.sqrt(_dot3_np(c, c))
                num = _dot3_np(a, _cross3_np(b, c))
                den = la * lb * lc + _dot3_np(a, b) * lc + _dot3_np(b, c) * la + _dot3_np(c, a) * lb
                np.add.at(omega, rq, 2.0 * np.arctan2(num, den))
            if not np.any(~lf):
                break
            qi_in = qi[~lf]
            ni_in = ni[~lf]
            diff = cent[ni_in] - pts_f64[qi_in]
            dist2 = _dot3_np(diff, diff)
            r_n = rad[ni_in]
            far = dist2 > (beta2 * r_n * r_n + 1.0e-24)
            if np.any(far):
                qf = qi_in[far]
                nf = ni_in[far]
                df = diff[far]
                d2f = dist2[far]
                d3f = d2f * np.sqrt(d2f)
                contrib = _dot3_np(area_n[nf], df) / np.maximum(d3f, 1.0e-30)
                np.add.at(omega, qf, contrib)
            near = ~far
            if np.any(near):
                qi_n = qi_in[near]
                ni_n = ni_in[near]
                qi = np.concatenate([qi_n, qi_n])
                ni = np.concatenate([left_a[ni_n], right_a[ni_n]])
            else:
                break

    return np.abs(omega * inv_4pi) > float(abs_threshold)


def _tri_tri_strict_cross_np(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    na_unit: np.ndarray,
    nb_unit: np.ndarray,
    na_ok: np.ndarray,
    nb_ok: np.ndarray,
    plane_tol: float = 1.0e-5,
) -> bool:
    """Vectorized FP64 Möller transverse interior crossing test on paired triangles `[M, 3]`."""
    if a0.shape[0] == 0:
        return False
    ha0 = _dot3_np(a0 - b0, nb_unit)
    ha1 = _dot3_np(a1 - b0, nb_unit)
    ha2 = _dot3_np(a2 - b0, nb_unit)
    ha_min = np.minimum(ha0, np.minimum(ha1, ha2))
    ha_max = np.maximum(ha0, np.maximum(ha1, ha2))
    cand = na_ok & nb_ok & (ha_min < -plane_tol) & (ha_max > plane_tol)
    if not np.any(cand):
        return False

    idx0 = np.flatnonzero(cand)
    a0c, a1c, a2c = a0[idx0], a1[idx0], a2[idx0]
    b0c, b1c, b2c = b0[idx0], b1[idx0], b2[idx0]
    nac, nbc = na_unit[idx0], nb_unit[idx0]
    hb0 = _dot3_np(b0c - a0c, nac)
    hb1 = _dot3_np(b1c - a0c, nac)
    hb2 = _dot3_np(b2c - a0c, nac)
    hb_min = np.minimum(hb0, np.minimum(hb1, hb2))
    hb_max = np.maximum(hb0, np.maximum(hb1, hb2))
    both = (hb_min < -plane_tol) & (hb_max > plane_tol)
    if not np.any(both):
        return False

    bidx = np.flatnonzero(both)
    a0b, a1b, a2b = a0c[bidx], a1c[bidx], a2c[bidx]
    b0b, b1b, b2b = b0c[bidx], b1c[bidx], b2c[bidx]
    ha0b, ha1b, ha2b = ha0[idx0[bidx]], ha1[idx0[bidx]], ha2[idx0[bidx]]
    hb0b, hb1b, hb2b = hb0[bidx], hb1[bidx], hb2[bidx]
    d_line = _cross3_np(nac[bidx], nbc[bidx])
    d_len = np.sqrt(_dot3_np(d_line, d_line))
    d_ok = d_len > 1.0e-12
    if not np.any(d_ok):
        return False
    d_dir = d_line / np.where(d_ok, d_len, 1.0)[:, None]

    def _plane_interval(
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        h0: np.ndarray,
        h1: np.ndarray,
        h2: np.ndarray,
        ref_pt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_min = np.full(p0.shape[0], np.inf, dtype=np.float64)
        s_max = np.full(p0.shape[0], -np.inf, dtype=np.float64)
        for u0, u1, hu0, hu1 in (
            (p0, p1, h0, h1),
            (p1, p2, h1, h2),
            (p2, p0, h2, h0),
        ):
            dh = hu0 - hu1
            hit_e = (hu0 * hu1 <= 0.0) & (np.abs(dh) > 1.0e-15)
            if np.any(hit_e):
                t = np.where(hit_e, hu0 / np.where(hit_e, dh, 1.0), 0.0)
                t = np.clip(t, 0.0, 1.0)
                q = u0 + t[:, None] * (u1 - u0)
                s = _dot3_np(q - ref_pt, d_dir)
                s_min = np.where(hit_e, np.minimum(s_min, s), s_min)
                s_max = np.where(hit_e, np.maximum(s_max, s), s_max)
        return s_min, s_max

    sa_min, sa_max = _plane_interval(a0b, a1b, a2b, ha0b, ha1b, ha2b, b0b)
    sb_min, sb_max = _plane_interval(b0b, b1b, b2b, hb0b, hb1b, hb2b, b0b)
    ov_len = np.minimum(sa_max, sb_max) - np.maximum(sa_min, sb_min)
    return bool(np.any(d_ok & (ov_len > plane_tol)))


def _open_seam_alternating_cross_np(
    ta_u: np.ndarray,
    tb_u: np.ndarray,
    inv_ia: np.ndarray,
    inv_ib: np.ndarray,
    na_unit: np.ndarray,
    nb_unit: np.ndarray,
    na_ok: np.ndarray,
    nb_ok: np.ndarray,
    plane_tol: float = 1.0e-5,
) -> bool:
    """Detect transverse crossings along shared/coincident mesh seams via S^1 ray alternation.

    For each non-coplanar triangle pair ``(Ta, Tb)`` that shares a non-degenerate segment
    along ``L = plane(Ta) ∩ plane(Tb)``, projects all incident surface rays of mesh A and
    mesh B at the segment midpoint onto the normal plane ``d^perp`` and returns ``True`` iff
    two rays of A and two rays of B strictly alternate around ``S^1``.
    """
    if inv_ia.size == 0 or ta_u.shape[0] == 0 or tb_u.shape[0] == 0:
        return False

    a0 = ta_u[inv_ia, 0]
    a1 = ta_u[inv_ia, 1]
    a2 = ta_u[inv_ia, 2]
    b0 = tb_u[inv_ib, 0]
    b1 = tb_u[inv_ib, 1]
    b2 = tb_u[inv_ib, 2]
    na = na_unit[inv_ia]
    nb = nb_unit[inv_ib]

    d_line = _cross3_np(na, nb)
    d_len = np.sqrt(_dot3_np(d_line, d_line))
    non_cop = na_ok[inv_ia] & nb_ok[inv_ib] & (d_len > 1.0e-6)
    if not np.any(non_cop):
        return False

    touch_tol = max(1.0e-7, min(1.0e-5, float(plane_tol)))
    ha0 = _dot3_np(a0 - b0, nb)
    ha1 = _dot3_np(a1 - b0, nb)
    ha2 = _dot3_np(a2 - b0, nb)
    ha_min = np.minimum(ha0, np.minimum(ha1, ha2))
    ha_max = np.maximum(ha0, np.maximum(ha1, ha2))
    a_hits_b = (ha_min <= touch_tol) & (ha_max >= -touch_tol)

    hb0 = _dot3_np(b0 - a0, na)
    hb1 = _dot3_np(b1 - a0, na)
    hb2 = _dot3_np(b2 - a0, na)
    hb_min = np.minimum(hb0, np.minimum(hb1, hb2))
    hb_max = np.maximum(hb0, np.maximum(hb1, hb2))
    b_hits_a = (hb_min <= touch_tol) & (hb_max >= -touch_tol)

    cand = np.flatnonzero(non_cop & a_hits_b & b_hits_a)
    if cand.size == 0:
        return False

    ta_lo = np.minimum(np.minimum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
    ta_hi = np.maximum(np.maximum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
    tb_lo = np.minimum(np.minimum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2])
    tb_hi = np.maximum(np.maximum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2])
    touch_tol_sq = touch_tol * touch_tol
    pad = max(1.0e-5, 4.0 * touch_tol)
    perp_r2_min = max(1.0e-12, (10.0 * touch_tol) ** 2)
    two_pi = 2.0 * math.pi
    ang_tol = 1.0e-4

    def _tri_plane_line_pts(
        p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, h0: float, h1: float, h2: float
    ) -> list[np.ndarray]:
        pts: list[np.ndarray] = []
        verts_3 = (p0, p1, p2)
        hs_3 = (h0, h1, h2)
        for p, h in zip(verts_3, hs_3):
            if abs(h) <= touch_tol:
                pts.append(p)
        for (u0, hu0), (u1, hu1) in (
            ((p0, h0), (p1, h1)),
            ((p1, h1), (p2, h2)),
            ((p2, h2), (p0, h0)),
        ):
            if (hu0 < -touch_tol and hu1 > touch_tol) or (hu0 > touch_tol and hu1 < -touch_tol):
                t = hu0 / (hu0 - hu1)
                pts.append(u0 + t * (u1 - u0))
        return pts

    def _collect_angles(
        q_mid: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
        tris_u: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
    ) -> list[float]:
        near = (
            (t_lo[:, 0] <= q_mid[0] + pad)
            & (t_hi[:, 0] >= q_mid[0] - pad)
            & (t_lo[:, 1] <= q_mid[1] + pad)
            & (t_hi[:, 1] >= q_mid[1] - pad)
            & (t_lo[:, 2] <= q_mid[2] + pad)
            & (t_hi[:, 2] >= q_mid[2] - pad)
        )
        if not np.any(near):
            return []
        cand_t = tris_u[near]
        d2 = _pt_tri_dist_sq_np(np.broadcast_to(q_mid, (cand_t.shape[0], 3)), cand_t)
        touch = cand_t[d2 <= touch_tol_sq]
        if touch.shape[0] == 0:
            return []
        rel = touch.reshape(-1, 3) - q_mid[None, :]
        u_vals = rel @ e1
        w_vals = rel @ e2
        r2 = u_vals * u_vals + w_vals * w_vals
        keep = r2 > perp_r2_min
        if not np.any(keep):
            return []
        raw_angs = np.mod(np.arctan2(w_vals[keep], u_vals[keep]), two_pi)
        angs: list[float] = []
        for a in raw_angs:
            af = float(a)
            dup = False
            for ex in angs:
                diff = abs(af - ex)
                if diff < ang_tol or abs(two_pi - diff) < ang_tol:
                    dup = True
                    break
            if not dup:
                angs.append(af)
        return angs

    tested_keys: set[tuple[int, int, int]] = set()
    for k in cand:
        pts_a = _tri_plane_line_pts(a0[k], a1[k], a2[k], float(ha0[k]), float(ha1[k]), float(ha2[k]))
        if len(pts_a) < 2:
            continue
        pts_b = _tri_plane_line_pts(b0[k], b1[k], b2[k], float(hb0[k]), float(hb1[k]), float(hb2[k]))
        if len(pts_b) < 2:
            continue
        d_dir = d_line[k] / float(d_len[k])
        ref_pt = pts_a[0]
        sa_vals = [float(np.dot(p - ref_pt, d_dir)) for p in pts_a]
        sb_vals = [float(np.dot(p - ref_pt, d_dir)) for p in pts_b]
        s_lo = max(min(sa_vals), min(sb_vals))
        s_hi = min(max(sa_vals), max(sb_vals))
        if s_hi - s_lo <= plane_tol:
            continue

        q_mid = ref_pt + (0.5 * (s_lo + s_hi)) * d_dir
        key = (
            int(round(float(q_mid[0]) * 1.0e4)),
            int(round(float(q_mid[1]) * 1.0e4)),
            int(round(float(q_mid[2]) * 1.0e4)),
        )
        if key in tested_keys:
            continue
        tested_keys.add(key)

        e1 = na[k]
        e2 = np.cross(d_dir, e1)
        e2_len = float(np.linalg.norm(e2))
        if e2_len <= 1.0e-12:
            continue
        e2 = e2 / e2_len

        a_angs = _collect_angles(q_mid, e1, e2, ta_u, ta_lo, ta_hi)
        if len(a_angs) < 2:
            continue
        b_angs = _collect_angles(q_mid, e1, e2, tb_u, tb_lo, tb_hi)
        if len(b_angs) < 2:
            continue

        for i_a in range(len(a_angs)):
            ai = a_angs[i_a]
            for j_a in range(i_a + 1, len(a_angs)):
                aj = a_angs[j_a]
                span = (aj - ai) % two_pi
                if span <= 2.0 * ang_tol or span >= two_pi - 2.0 * ang_tol:
                    continue
                has_arc1 = False
                has_arc2 = False
                for bv in b_angs:
                    db = (bv - ai) % two_pi
                    if ang_tol < db < span - ang_tol:
                        has_arc1 = True
                    elif span + ang_tol < db < two_pi - ang_tol:
                        has_arc2 = True
                    if has_arc1 and has_arc2:
                        return True
    return False


def _cpu_points_to_mesh_dist(
    pts: np.ndarray, tri_pts: np.ndarray, bvh: _CpuBvh
) -> np.ndarray:
    """Exact FP64 distance from query points `pts [K, 3]` to mesh `(tri_pts, bvh)`."""
    n_p = pts.shape[0]
    if n_p == 0 or bvh.ord_tri.shape[0] == 0:
        return np.full(n_p, np.inf, dtype=np.float64)

    # Seed upper bound using cached SciPy cKDTree over triangle centroids
    tree = bvh.get_kdtree()
    _, nn = tree.query(pts, k=1)
    best_d2 = _pt_tri_dist_sq_np(pts, bvh.tri_pts[nn])

    b_lo, b_hi = bvh.bbox_lo, bvh.bbox_hi
    left_a = bvh.left
    right_a = bvh.right
    ls_a = bvh.leaf_start
    lc_a = bvh.leaf_count
    ord_tri = bvh.ord_tri

    # Single-wave level traversal (cKDTree already seeded near-exact best_d2 -> ~14 iterations total!)
    qi = np.arange(n_p, dtype=np.int32)
    ni = np.zeros(n_p, dtype=np.int32)
    while qi.size > 0:
        g_sq = _aabb_gap_sq_batch(pts[qi], pts[qi], b_lo[ni], b_hi[ni])
        bd = best_d2[qi]
        cut = bd + 2.0e-12 * np.sqrt(np.maximum(0.0, bd)) + 1.0e-24
        keep = g_sq <= cut
        if not np.any(keep):
            break
        qi = qi[keep]
        ni = ni[keep]
        lf = lc_a[ni] > 0
        if np.any(lf):
            q_lf = qi[lf]
            n_lf = ni[lf]
            cnt = lc_a[n_lf]
            rq = np.repeat(q_lf, cnt)
            offsets = np.arange(rq.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            slots = np.repeat(ls_a[n_lf], cnt) + offsets
            d2 = _pt_tri_dist_sq_np(pts[rq], ord_tri[slots])
            np.minimum.at(best_d2, rq, d2)
        if np.any(~lf):
            qi_in = qi[~lf]
            ni_in = ni[~lf]
            qi = np.concatenate([qi_in, qi_in])
            ni = np.concatenate([left_a[ni_in], right_a[ni_in]])
        else:
            break
    return np.sqrt(np.maximum(0.0, best_d2))


def _cpu_dual_bvh_distance(
    ta: np.ndarray,
    bvh_a: _CpuBvh,
    tb: np.ndarray,
    bvh_b: _CpuBvh,
    *,
    offset_a: np.ndarray,
    rot_a: np.ndarray | None = None,
    max_dist: float | None = None,
) -> tuple[float, int]:
    """Exact FP64 dual-BVH minimum Euclidean distance between `(rot_a @ ta + offset_a)` and `tb`.

    Never rebuilds BVHs for rigid rotations (`rot_a`), reuses cached `cKDTree` upper-bound
    seeds, and uses priority-batched best-first traversal + exact plane-separation culling.
    """
    n_ta = int(bvh_a.ord_tri.shape[0])
    n_tb = int(bvh_b.ord_tri.shape[0])
    if n_ta == 0 or n_tb == 0:
        return float("inf"), 0

    is_rot = rot_a is not None
    if is_rot:
        rot_T = np.ascontiguousarray(rot_a.T, dtype=np.float64)
        abs_rot_T = np.abs(rot_T)
        c_rot = bvh_a.box_center @ rot_T + offset_a[None, :]
        h_rot = bvh_a.box_half @ abs_rot_T
        alo = c_rot - h_rot
        ahi = c_rot + h_rot
        ext_a = (ahi - alo).max(axis=1)
    else:
        alo = bvh_a.bbox_lo + offset_a[None, :]
        ahi = bvh_a.bbox_hi + offset_a[None, :]
        ext_a = bvh_a.box_ext

    blo = bvh_b.bbox_lo
    bhi = bvh_b.bbox_hi
    ext_b = bvh_b.box_ext

    root_gap = _aabb_gap_f64(alo[0], ahi[0], blo[0], bhi[0])
    if max_dist is not None and root_gap > max_dist + 1.0e-12:
        return root_gap, 0

    # Fast exact upper-bound seed via cached cKDTree (A->B and B->A stratified centroids)
    tree_b = bvh_b.get_kdtree()
    ca_raw = bvh_a.tri_cent
    n_samp_a = min(n_ta, 1024 if n_ta <= 4096 else 2048)
    step_a = max(1, n_ta // n_samp_a)
    sa_idx = np.arange(0, n_ta, step_a, dtype=np.int32)
    ca_s = (ca_raw[sa_idx] @ rot_T + offset_a[None, :]) if is_rot else (ca_raw[sa_idx] + offset_a[None, :])
    dc, nn = tree_b.query(ca_s, k=1)
    k_top = min(32, sa_idx.size)
    if sa_idx.size > k_top:
        top = np.argpartition(dc, k_top - 1)[:k_top]
    else:
        top = np.arange(sa_idx.size, dtype=np.intp)
    ta_seed = bvh_a.tri_pts[sa_idx[top]]
    ta_seed_x = (ta_seed @ rot_T + offset_a[None, None, :]) if is_rot else (ta_seed + offset_a[None, None, :])
    best = float(_tri_tri_dist_batch_np(ta_seed_x, bvh_b.tri_pts[nn[top]], return_min_only=True))
    seed_evals = int(top.size)

    if best > 0.0 and n_tb > 64:
        # Reverse seed B->A (catches fine protrusions on B facing coarse faces of A)
        tree_a = bvh_a.get_kdtree()
        cb_raw = bvh_b.tri_cent
        n_samp_b = min(n_tb, 512)
        sb_idx = np.arange(0, n_tb, max(1, n_tb // n_samp_b), dtype=np.int32)
        if is_rot:
            cb_in_a = (cb_raw[sb_idx] - offset_a[None, :]) @ rot_a
        else:
            cb_in_a = cb_raw[sb_idx] - offset_a[None, :]
        dcb, nnb = tree_a.query(cb_in_a, k=1)
        k_top_b = min(16, sb_idx.size)
        top_b = np.argpartition(dcb, k_top_b - 1)[:k_top_b] if sb_idx.size > k_top_b else np.arange(sb_idx.size)
        ta_sb = bvh_a.tri_pts[nnb[top_b]]
        ta_sb_x = (ta_sb @ rot_T + offset_a[None, None, :]) if is_rot else (ta_sb + offset_a[None, None, :])
        d_rev = float(
            _tri_tri_dist_batch_np(
                ta_sb_x, bvh_b.tri_pts[sb_idx[top_b]], max_d_sq=best * best, return_min_only=True
            )
        )
        seed_evals += int(top_b.size)
        if d_rev < best:
            best = d_rev

    if best == 0.0:
        return 0.0, seed_evals
    if max_dist is not None:
        best = min(best, float(max_dist))

    la_cnt = bvh_a.leaf_count
    lb_cnt = bvh_b.leaf_count
    la_start = bvh_a.leaf_start
    lb_start = bvh_b.leaf_start
    left_a, right_a = bvh_a.left, bvh_a.right
    left_b, right_b = bvh_b.left, bvh_b.right
    ord_tri_a = bvh_a.ord_tri
    ord_tri_b = bvh_b.ord_tri
    ord_lo_a = bvh_a.ord_lo
    ord_hi_a = bvh_a.ord_hi
    ord_lo_b = bvh_b.ord_lo
    ord_hi_b = bvh_b.ord_hi
    ord_na_u = bvh_a.ord_n_unit
    ord_na_ok = bvh_a.ord_n_ok
    ord_nb_u = bvh_b.ord_n_unit
    ord_nb_ok = bvh_b.ord_n_ok

    active_evals = 0
    split_cap = 16_384

    # Coalesced level-wave traversal: stays 100% vectorized (~20 iterations total) while splitting
    # only if an unusually dense frontier exceeds `split_cap` so closest node pairs tighten `best` first.
    deferred: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        (np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32), np.array([root_gap * root_gap], dtype=np.float64))
    ]

    while deferred:
        na, nb, g_sq = deferred.pop()
        cut = best + 1.0e-12
        cut_sq = cut * cut
        keep = g_sq <= cut_sq
        if not np.any(keep):
            continue
        na = na[keep]
        nb = nb[keep]
        g_sq = g_sq[keep]

        while na.size > 0:
            if na.size > split_cap:
                k_split = split_cap >> 1
                part = np.argpartition(g_sq, k_split)
                far_p = part[k_split:]
                near_p = part[:k_split]
                deferred.append((na[far_p], nb[far_p], g_sq[far_p]))
                na = na[near_p]
                nb = nb[near_p]

            la = la_cnt[na] > 0
            lb = lb_cnt[nb] > 0
            both = la & lb
            if np.any(both):
                lna = na[both]
                lnb = nb[both]
                ca_n = la_cnt[lna]
                cb_n = lb_cnt[lnb]
                prod = ca_n * cb_n
                rep = np.repeat(np.arange(lna.size, dtype=np.int32), prod)
                loc = np.arange(rep.size, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
                ia = la_start[lna[rep]] + (loc // cb_n[rep])
                ib = lb_start[lnb[rep]] + (loc % cb_n[rep])

                if is_rot:
                    u_ia, inv_ia = np.unique(ia, return_inverse=True)
                    ta_u = ord_tri_a[u_ia] @ rot_T + offset_a[None, None, :]
                    ta_u_lo = np.minimum(np.minimum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                    ta_u_hi = np.maximum(np.maximum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                    tgap_sq = _aabb_gap_sq_batch(ta_u_lo[inv_ia], ta_u_hi[inv_ia], ord_lo_b[ib], ord_hi_b[ib])
                    kt = tgap_sq <= cut_sq
                    if np.any(kt):
                        inv_k = inv_ia[kt]
                        ib_k = ib[kt]
                        ia_k = ia[kt]
                        active_evals += int(ib_k.size)
                        na_u_rot = ord_na_u[ia_k] @ rot_T
                        dmin = float(
                            _tri_tri_dist_batch_np(
                                ta_u[inv_k],
                                ord_tri_b[ib_k],
                                na_unit=na_u_rot,
                                na_ok=ord_na_ok[ia_k],
                                nb_unit=ord_nb_u[ib_k],
                                nb_ok=ord_nb_ok[ib_k],
                                max_d_sq=cut_sq,
                                return_min_only=True,
                            )
                        )
                        if dmin < best:
                            best = dmin
                            if best == 0.0:
                                return 0.0, active_evals
                            cut = best + 1.0e-12
                            cut_sq = cut * cut
                else:
                    tgap_sq = _aabb_gap_sq_batch(
                        ord_lo_a[ia] + offset_a[None, :],
                        ord_hi_a[ia] + offset_a[None, :],
                        ord_lo_b[ib],
                        ord_hi_b[ib],
                    )
                    kt = tgap_sq <= cut_sq
                    if np.any(kt):
                        ia_k = ia[kt]
                        ib_k = ib[kt]
                        active_evals += int(ia_k.size)
                        dmin = float(
                            _tri_tri_dist_batch_np(
                                ord_tri_a[ia_k] + offset_a[None, None, :],
                                ord_tri_b[ib_k],
                                na_unit=ord_na_u[ia_k],
                                na_ok=ord_na_ok[ia_k],
                                nb_unit=ord_nb_u[ib_k],
                                nb_ok=ord_nb_ok[ib_k],
                                max_d_sq=cut_sq,
                                return_min_only=True,
                            )
                        )
                        if dmin < best:
                            best = dmin
                            if best == 0.0:
                                return 0.0, active_evals
                            cut = best + 1.0e-12
                            cut_sq = cut * cut

            if np.any(~both):
                rna, rnb = na[~both], nb[~both]
                rla, rlb = la[~both], lb[~both]
                sp = (~rla) & (rlb | (ext_a[rna] >= ext_b[rnb]))
                rna_sp, rnb_sp = rna[sp], rnb[sp]
                rna_ns, rnb_ns = rna[~sp], rnb[~sp]

                na_n = np.concatenate([left_a[rna_sp], right_a[rna_sp], rna_ns, rna_ns])
                nb_n = np.concatenate([rnb_sp, rnb_sp, left_b[rnb_ns], right_b[rnb_ns]])
                g_sq = _aabb_gap_sq_batch(alo[na_n], ahi[na_n], blo[nb_n], bhi[nb_n])
                keep_n = g_sq <= cut_sq
                if not np.any(keep_n):
                    break
                na = na_n[keep_n]
                nb = nb_n[keep_n]
                g_sq = g_sq[keep_n]
            else:
                break

    return best, active_evals


def _cpu_find_overlapping_tri_pairs(
    bvh_a: _CpuBvh,
    bvh_b: _CpuBvh,
    *,
    offset_a: np.ndarray,
    rot_a: np.ndarray | None = None,
    pad: float = 1.0e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return original triangle index pairs `(ia_orig, ib_orig)` whose AABBs overlap within `pad`."""
    if bvh_a.ord_tri.shape[0] == 0 or bvh_b.ord_tri.shape[0] == 0:
        z = np.zeros(0, dtype=np.int32)
        return z, z

    is_rot = rot_a is not None
    if is_rot:
        rot_T = np.ascontiguousarray(rot_a.T, dtype=np.float64)
        abs_rot_T = np.abs(rot_T)
        c_rot = bvh_a.box_center @ rot_T + offset_a[None, :]
        h_rot = bvh_a.box_half @ abs_rot_T
        alo = c_rot - h_rot
        ahi = c_rot + h_rot
        ext_a = (ahi - alo).max(axis=1)
    else:
        alo = bvh_a.bbox_lo + offset_a[None, :]
        ahi = bvh_a.bbox_hi + offset_a[None, :]
        ext_a = bvh_a.box_ext

    blo = bvh_b.bbox_lo
    bhi = bvh_b.bbox_hi
    ext_b = bvh_b.box_ext
    pad_sq = pad * pad

    if _aabb_gap_f64(alo[0], ahi[0], blo[0], bhi[0]) > pad:
        z = np.zeros(0, dtype=np.int32)
        return z, z

    la_cnt, lb_cnt = bvh_a.leaf_count, bvh_b.leaf_count
    la_start, lb_start = bvh_a.leaf_start, bvh_b.leaf_start
    left_a, right_a = bvh_a.left, bvh_a.right
    left_b, right_b = bvh_b.left, bvh_b.right
    ord_tri_a = bvh_a.ord_tri
    ord_lo_a, ord_hi_a = bvh_a.ord_lo, bvh_a.ord_hi
    ord_lo_b, ord_hi_b = bvh_b.ord_lo, bvh_b.ord_hi
    ord_a, ord_b = bvh_a.order, bvh_b.order

    out_a: list[np.ndarray] = []
    out_b: list[np.ndarray] = []
    na = np.zeros(1, dtype=np.int32)
    nb = np.zeros(1, dtype=np.int32)

    while na.size > 0:
        keep = _aabb_gap_sq_batch(alo[na], ahi[na], blo[nb], bhi[nb]) <= pad_sq
        na = na[keep]
        nb = nb[keep]
        if na.size == 0:
            break
        la = la_cnt[na] > 0
        lb = lb_cnt[nb] > 0
        both = la & lb
        if np.any(both):
            lna = na[both]
            lnb = nb[both]
            ca_n = la_cnt[lna]
            cb_n = lb_cnt[lnb]
            prod = ca_n * cb_n
            rep = np.repeat(np.arange(lna.size, dtype=np.int32), prod)
            loc = np.arange(rep.size, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
            ia = la_start[lna[rep]] + (loc // cb_n[rep])
            ib = lb_start[lnb[rep]] + (loc % cb_n[rep])
            if is_rot:
                u_ia, inv_ia = np.unique(ia, return_inverse=True)
                ta_u = ord_tri_a[u_ia] @ rot_T + offset_a[None, None, :]
                ta_u_lo = np.minimum(np.minimum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                ta_u_hi = np.maximum(np.maximum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                kt = _aabb_gap_sq_batch(ta_u_lo[inv_ia], ta_u_hi[inv_ia], ord_lo_b[ib], ord_hi_b[ib]) <= pad_sq
            else:
                kt = (
                    _aabb_gap_sq_batch(
                        ord_lo_a[ia] + offset_a[None, :],
                        ord_hi_a[ia] + offset_a[None, :],
                        ord_lo_b[ib],
                        ord_hi_b[ib],
                    )
                    <= pad_sq
                )
            if np.any(kt):
                out_a.append(ord_a[ia[kt]])
                out_b.append(ord_b[ib[kt]])
        if np.any(~both):
            rna, rnb = na[~both], nb[~both]
            rla, rlb = la[~both], lb[~both]
            sp = (~rla) & (rlb | (ext_a[rna] >= ext_b[rnb]))
            na = np.concatenate([left_a[rna[sp]], right_a[rna[sp]], rna[~sp], rna[~sp]])
            nb = np.concatenate([rnb[sp], rnb[sp], left_b[rnb[~sp]], right_b[rnb[~sp]]])
        else:
            break

    if not out_a:
        z = np.zeros(0, dtype=np.int32)
        return z, z
    return np.concatenate(out_a), np.concatenate(out_b)


def _points_in_swept_prism_2d_np(
    pts_b: np.ndarray,
    ta: np.ndarray,
    t_lo: float,
    t_hi: float,
) -> bool:
    """Vectorized exact FP64 2D-projected point-in-swept-prism test in `(e1, e2, u)` frame.

    Checks whether any vertex of `pts_b [N, 3, 3]` lies inside `Tri(ta[i]) + [t_lo, t_hi]*e_z`.
    """
    x0, y0, u0 = ta[:, 0, 0], ta[:, 0, 1], ta[:, 0, 2]
    x1, y1, u1 = ta[:, 1, 0], ta[:, 1, 1], ta[:, 1, 2]
    x2, y2, u2 = ta[:, 2, 0], ta[:, 2, 1], ta[:, 2, 2]

    ex0 = x1 - x0
    ey0 = y1 - y0
    ex1 = x2 - x1
    ey1 = y2 - y1
    ex2 = x2 - x0
    ey2 = y2 - y0
    area2 = ex0 * ey2 - ey0 * ex2
    e0_len = np.hypot(ex0, ey0)
    e1_len = np.hypot(ex1, ey1)
    e2_len = np.hypot(ex2, ey2)
    valid = np.abs(area2) > 1.0e-12 * np.maximum(1.0e-12, e0_len * e2_len)
    if not np.any(valid):
        return False

    sgn = np.where(area2 > 0.0, 1.0, -1.0)
    inv_a = 1.0 / np.where(valid, area2 * sgn, 1.0)
    tol = 1.0e-11
    t_lo_m = t_lo - tol
    t_hi_p = t_hi + tol

    for vi in range(3):
        px = pts_b[:, vi, 0]
        py = pts_b[:, vi, 1]
        pu = pts_b[:, vi, 2]
        c0 = (ex0 * (py - y0) - ey0 * (px - x0)) * sgn
        c1 = (ex1 * (py - y1) - ey1 * (px - x1)) * sgn
        c2 = (-ex2 * (py - y2) + ey2 * (px - x2)) * sgn
        in_2d = valid & (c0 >= -tol * e0_len) & (c1 >= -tol * e1_len) & (c2 >= -tol * e2_len)
        if np.any(in_2d):
            wb = np.clip(c2[in_2d] * inv_a[in_2d], 0.0, 1.0)
            wc = np.clip(c0[in_2d] * inv_a[in_2d], 0.0, 1.0)
            wa = np.maximum(0.0, 1.0 - wb - wc)
            u_tri = wa * u0[in_2d] + wb * u1[in_2d] + wc * u2[in_2d]
            t_hit = pu[in_2d] - u_tri
            if np.any((t_hit >= t_lo_m) & (t_hit <= t_hi_p)):
                return True
    return False


def _cpu_swept_interval_min_dist(
    bvh_a: _CpuBvh,
    bvh_b: _CpuBvh,
    outward: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_lo: float,
    t_hi: float,
    *,
    cull_rad_mm: float,
    early_stop_d_mm: float | None = None,
) -> float:
    """Exact FP64 continuous swept-prism minimum distance over `t in [t_lo, t_hi]` in pure NumPy.

    Computes `min_{t in [t_lo, t_hi]} dist(A + t * outward, B)` capped at `cull_rad_mm`
    with zero tunneling (exact convex prism boundary decomposition + interior vertex test).
    """
    if bvh_a.ord_tri.shape[0] == 0 or bvh_b.ord_tri.shape[0] == 0:
        return float(cull_rad_mm)

    R = np.ascontiguousarray(np.vstack([e1, e2, outward]), dtype=np.float64)
    RT = np.ascontiguousarray(R.T, dtype=np.float64)
    abs_RT = np.abs(RT)

    ca = bvh_a.box_center @ RT
    ha = bvh_a.box_half @ abs_RT
    alo = ca - ha
    ahi = ca + ha
    alo[:, 2] += float(t_lo)
    ahi[:, 2] += float(t_hi)
    ext_a = (ahi - alo).max(axis=1)

    cb = bvh_b.box_center @ RT
    hb = bvh_b.box_half @ abs_RT
    blo = cb - hb
    bhi = cb + hb
    ext_b = (bhi - blo).max(axis=1)

    best = float(cull_rad_mm)
    root_gap = _aabb_gap_f64(alo[0], ahi[0], blo[0], bhi[0])
    if root_gap > best + 1.0e-12:
        return root_gap

    la_cnt = bvh_a.leaf_count
    lb_cnt = bvh_b.leaf_count
    la_start = bvh_a.leaf_start
    lb_start = bvh_b.leaf_start
    left_a, right_a = bvh_a.left, bvh_a.right
    left_b, right_b = bvh_b.left, bvh_b.right
    ord_tri_a = bvh_a.ord_tri
    ord_tri_b = bvh_b.ord_tri

    split_cap = 8192
    deferred: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        (np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32), np.array([root_gap * root_gap], dtype=np.float64))
    ]
    z_lo = np.array([0.0, 0.0, float(t_lo)], dtype=np.float64)
    z_hi = np.array([0.0, 0.0, float(t_hi)], dtype=np.float64)

    while deferred:
        na, nb, g_sq = deferred.pop()
        cut = best + 1.0e-12
        cut_sq = cut * cut
        keep = g_sq <= cut_sq
        if not np.any(keep):
            continue
        na = na[keep]
        nb = nb[keep]
        g_sq = g_sq[keep]

        while na.size > 0:
            if na.size > split_cap:
                k_split = split_cap >> 1
                part = np.argpartition(g_sq, k_split)
                deferred.append((na[part[k_split:]], nb[part[k_split:]], g_sq[part[k_split:]]))
                na = na[part[:k_split]]
                nb = nb[part[:k_split]]

            la = la_cnt[na] > 0
            lb = lb_cnt[nb] > 0
            both = la & lb
            if np.any(both):
                lna = na[both]
                lnb = nb[both]
                ca_n = la_cnt[lna]
                cb_n = lb_cnt[lnb]
                prod = ca_n * cb_n
                rep = np.repeat(np.arange(lna.size, dtype=np.int32), prod)
                loc = np.arange(rep.size, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
                ia = la_start[lna[rep]] + (loc // cb_n[rep])
                ib = lb_start[lnb[rep]] + (loc % cb_n[rep])

                u_ia, inv_ia = np.unique(ia, return_inverse=True)
                u_ib, inv_ib = np.unique(ib, return_inverse=True)
                ta_u = ord_tri_a[u_ia] @ RT
                tb_u = ord_tri_b[u_ib] @ RT

                ta_u_lo = np.minimum(np.minimum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                ta_u_hi = np.maximum(np.maximum(ta_u[:, 0], ta_u[:, 1]), ta_u[:, 2])
                ta_u_lo[:, 2] += float(t_lo)
                ta_u_hi[:, 2] += float(t_hi)
                tb_u_lo = np.minimum(np.minimum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2])
                tb_u_hi = np.maximum(np.maximum(tb_u[:, 0], tb_u[:, 1]), tb_u[:, 2])

                tgap_sq = _aabb_gap_sq_batch(ta_u_lo[inv_ia], ta_u_hi[inv_ia], tb_u_lo[inv_ib], tb_u_hi[inv_ib])
                kt = tgap_sq <= cut_sq
                if np.any(kt):
                    ta_k = ta_u[inv_ia[kt]]
                    tb_k = tb_u[inv_ib[kt]]
                    tb_k_lo = tb_u_lo[inv_ib[kt]]
                    tb_k_hi = tb_u_hi[inv_ib[kt]]

                    # 1. Exact point-in-swept-prism check (catches strict interior containment)
                    if _points_in_swept_prism_2d_np(tb_k, ta_k, t_lo, t_hi):
                        return 0.0

                    # 2. Exact boundary decomposition: 8 triangles of convex prism (2 caps + 6 side tris)
                    p = ta_k + z_lo[None, None, :]
                    q = ta_k + z_hi[None, None, :]
                    p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
                    q0, q1, q2 = q[:, 0], q[:, 1], q[:, 2]
                    faces = (
                        (p0, p1, p2),
                        (q0, q1, q2),
                        (p0, p1, q1),
                        (p0, q1, q0),
                        (p1, p2, q2),
                        (p1, q2, q1),
                        (p2, p0, q0),
                        (p2, q0, q2),
                    )
                    for f0, f1, f2 in faces:
                        f_lo = np.minimum(np.minimum(f0, f1), f2)
                        f_hi = np.maximum(np.maximum(f0, f1), f2)
                        fg_sq = _aabb_gap_sq_batch(f_lo, f_hi, tb_k_lo, tb_k_hi)
                        kf = fg_sq <= cut_sq
                        if np.any(kf):
                            f_tri = np.stack([f0[kf], f1[kf], f2[kf]], axis=1)
                            d_f = float(
                                _tri_tri_dist_batch_np(
                                    f_tri, tb_k[kf], max_d_sq=cut_sq, return_min_only=True
                                )
                            )
                            if d_f < best:
                                best = d_f
                                if best == 0.0 or (early_stop_d_mm is not None and best < early_stop_d_mm):
                                    return best
                                cut = best + 1.0e-12
                                cut_sq = cut * cut

            if np.any(~both):
                rna, rnb = na[~both], nb[~both]
                rla, rlb = la[~both], lb[~both]
                sp = (~rla) & (rlb | (ext_a[rna] >= ext_b[rnb]))
                rna_sp, rnb_sp = rna[sp], rnb[sp]
                rna_ns, rnb_ns = rna[~sp], rnb[~sp]

                na_n = np.concatenate([left_a[rna_sp], right_a[rna_sp], rna_ns, rna_ns])
                nb_n = np.concatenate([rnb_sp, rnb_sp, left_b[rnb_ns], right_b[rnb_ns]])
                g_sq = _aabb_gap_sq_batch(alo[na_n], ahi[na_n], blo[nb_n], bhi[nb_n])
                keep_n = g_sq <= cut_sq
                if not np.any(keep_n):
                    break
                na = na_n[keep_n]
                nb = nb_n[keep_n]
                g_sq = g_sq[keep_n]
            else:
                break

    return best


def _cpu_raycast_wall_thickness(
    tri_pts: np.ndarray,
    tri_normals: np.ndarray,
    corner_smooth: np.ndarray,
    bvh: _CpuBvh,
    sample_tri: np.ndarray,
    sample_pts: np.ndarray,
    sample_dirs: np.ndarray,
    max_t: float,
    cos_opening: float,
    min_t: float,
    vol_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spatial-coherent, near-child-first exact FP64 BVH ray-casting for CPU fallback wall thickness.

    Uses conservative centered FP32 SoA FMA slabs for fast BVH traversal and strict IEEE-754 FP64
    SoA Möller-Trumbore intersection at every leaf triangle (bit-exact chord lengths).
    Returns `(chords [R], exit_pts [R, 3], valid_mask [R], exit_tri [R])`.
    """
    n_r = int(sample_pts.shape[0])
    chords = np.full(n_r, np.inf, dtype=np.float64)
    exit_pts = np.zeros((n_r, 3), dtype=np.float64)
    exit_tri = np.full(n_r, -1, dtype=np.int32)
    exit_uv = np.zeros((n_r, 2), dtype=np.float64)

    if n_r == 0 or bvh.ord_tri.shape[0] == 0:
        return chords, exit_pts, np.zeros(n_r, dtype=bool), exit_tri

    # Sort rays by BVH leaf order of their origin triangle for strong L1/L2 cache coherence
    r_ord = np.argsort(bvh.inv_order[sample_tri])
    s_tri = sample_tri[r_ord]
    s_pts = sample_pts[r_ord]
    s_dirs = sample_dirs[r_ord]

    p32 = (s_pts - bvh.orig_f64[None, :]).astype(np.float32)
    d32 = s_dirs.astype(np.float32)
    safe_d = np.abs(d32) > np.float32(1.0e-18)
    inv32 = np.where(
        safe_d,
        np.float32(1.0) / np.where(safe_d, d32, np.float32(1.0)),
        np.float32(1.0e18),
    )

    lo_x, lo_y, lo_z = bvh.lo32_x, bvh.lo32_y, bvh.lo32_z
    hi_x, hi_y, hi_z = bvh.hi32_x, bvh.hi32_y, bvh.hi32_z
    left_a, right_a = bvh.left, bvh.right
    ls_a, lc_a = bvh.leaf_start, bvh.leaf_count
    order_a = bvh.order
    v0x, v0y, v0z = bvh.v0x, bvh.v0y, bvh.v0z
    e1x, e1y, e1z = bvh.e1x, bvh.e1y, bvh.e1z
    e2x, e2y, e2z = bvh.e2x, bvh.e2y, bvh.e2z

    min_t32 = np.float32(max(0.0, min_t * 0.5))
    eps32 = np.float32(1.0e-4)
    init_t32 = np.float32(max_t * (1.0 + 1.0e-4) + 1.0e-4)
    chunk = 8192
    coalesce_min = 1536

    for c0 in range(0, n_r, chunk):
        c1 = min(n_r, c0 + chunk)
        m_c = c1 - c0
        px = np.ascontiguousarray(s_pts[c0:c1, 0])
        py = np.ascontiguousarray(s_pts[c0:c1, 1])
        pz = np.ascontiguousarray(s_pts[c0:c1, 2])
        dx = np.ascontiguousarray(s_dirs[c0:c1, 0])
        dy = np.ascontiguousarray(s_dirs[c0:c1, 1])
        dz = np.ascontiguousarray(s_dirs[c0:c1, 2])
        ix = np.ascontiguousarray(inv32[c0:c1, 0])
        iy = np.ascontiguousarray(inv32[c0:c1, 1])
        iz = np.ascontiguousarray(inv32[c0:c1, 2])
        ox = -np.ascontiguousarray(p32[c0:c1, 0]) * ix
        oy = -np.ascontiguousarray(p32[c0:c1, 1]) * iy
        oz = -np.ascontiguousarray(p32[c0:c1, 2]) * iz
        st_c = s_tri[c0:c1]

        best_t = np.full(m_c, max_t, dtype=np.float64)
        best_t32 = np.full(m_c, init_t32, dtype=np.float32)
        best_f = np.full(m_c, -1, dtype=np.int32)
        best_u = np.zeros(m_c, dtype=np.float64)
        best_v = np.zeros(m_c, dtype=np.float64)

        stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (
                np.arange(m_c, dtype=np.int32),
                np.zeros(m_c, dtype=np.int32),
                np.zeros(m_c, dtype=np.float32),
            )
        ]

        while stack:
            ri, ni, t_ent = stack.pop()
            keep = t_ent <= best_t32[ri]
            if not np.any(keep):
                continue
            ri = ri[keep]
            ni = ni[keep]
            if ri.size < coalesce_min and stack:
                ri_parts = [ri]
                ni_parts = [ni]
                tot = ri.size
                while stack and tot < coalesce_min:
                    ri2, ni2, te2 = stack.pop()
                    k2 = te2 <= best_t32[ri2]
                    if np.any(k2):
                        ri_k = ri2[k2]
                        ri_parts.append(ri_k)
                        ni_parts.append(ni2[k2])
                        tot += ri_k.size
                if len(ri_parts) > 1:
                    ri = np.concatenate(ri_parts)
                    ni = np.concatenate(ni_parts)

            while ri.size > 0:
                lf = lc_a[ni] > 0
                if np.any(lf):
                    r_lf = ri[lf]
                    n_lf = ni[lf]
                    cnt = lc_a[n_lf]
                    rr = np.repeat(r_lf, cnt)
                    offsets = np.arange(rr.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                    slots = np.repeat(ls_a[n_lf], cnt) + offsets
                    rt = order_a[slots]
                    not_self = rt != st_c[rr]
                    if np.any(not_self):
                        rr = rr[not_self]
                        slots = slots[not_self]
                        rt = rt[not_self]
                        e1x_s = e1x[slots]
                        e1y_s = e1y[slots]
                        e1z_s = e1z[slots]
                        e2x_s = e2x[slots]
                        e2y_s = e2y[slots]
                        e2z_s = e2z[slots]
                        dx_r = dx[rr]
                        dy_r = dy[rr]
                        dz_r = dz[rr]
                        hx = dy_r * e2z_s - dz_r * e2y_s
                        hy = dz_r * e2x_s - dx_r * e2z_s
                        hz = dx_r * e2y_s - dy_r * e2x_s
                        det = e1x_s * hx + e1y_s * hy + e1z_s * hz
                        ok = np.abs(det) > 1.0e-24
                        iv = 1.0 / np.where(ok, det, 1.0)
                        sx = px[rr] - v0x[slots]
                        sy = py[rr] - v0y[slots]
                        sz = pz[rr] - v0z[slots]
                        u = iv * (sx * hx + sy * hy + sz * hz)
                        ok_u = ok & (u >= -1.0e-9) & (u <= 1.0 + 1.0e-9)
                        if np.any(ok_u):
                            rr = rr[ok_u]
                            rt = rt[ok_u]
                            u = u[ok_u]
                            iv = iv[ok_u]
                            det_u = det[ok_u]
                            sx = sx[ok_u]
                            sy = sy[ok_u]
                            sz = sz[ok_u]
                            e1x_s = e1x_s[ok_u]
                            e1y_s = e1y_s[ok_u]
                            e1z_s = e1z_s[ok_u]
                            e2x_s = e2x_s[ok_u]
                            e2y_s = e2y_s[ok_u]
                            e2z_s = e2z_s[ok_u]
                            dx_r = dx_r[ok_u]
                            dy_r = dy_r[ok_u]
                            dz_r = dz_r[ok_u]
                            qx = sy * e1z_s - sz * e1y_s
                            qy = sz * e1x_s - sx * e1z_s
                            qz = sx * e1y_s - sy * e1x_s
                            v = iv * (dx_r * qx + dy_r * qy + dz_r * qz)
                            t = iv * (e2x_s * qx + e2y_s * qy + e2z_s * qz)
                            not_coplanar_self = ~((t <= 1.0e-12) & (det_u * vol_sign >= 0.0))
                            hit = (
                                (v >= -1.0e-9)
                                & (u + v <= 1.0 + 1.0e-9)
                                & (t > min_t)
                                & not_coplanar_self
                                & (t < best_t[rr])
                            )
                            if np.any(hit):
                                h_r = rr[hit]
                                h_t = t[hit]
                                h_f = rt[hit]
                                h_u = u[hit]
                                h_v = v[hit]
                                np.minimum.at(best_t, h_r, h_t)
                                won = h_t == best_t[h_r]
                                if np.any(won):
                                    wr = h_r[won]
                                    wt = h_t[won]
                                    best_f[wr] = h_f[won]
                                    best_u[wr] = h_u[won]
                                    best_v[wr] = h_v[won]
                                    best_t32[wr] = (wt * (1.0 + 1.0e-4) + 1.0e-4).astype(np.float32)

                if not np.any(~lf):
                    break
                r_in = ri[~lf]
                n_in = ni[~lf]
                ix_i = ix[r_in]
                iy_i = iy[r_in]
                iz_i = iz[r_in]
                ox_i = ox[r_in]
                oy_i = oy[r_in]
                oz_i = oz[r_in]
                bt_i = best_t32[r_in]
                lc = left_a[n_in]
                rc = right_a[n_in]

                t1 = lo_x[lc] * ix_i + ox_i
                t2 = hi_x[lc] * ix_i + ox_i
                tl_mn = np.maximum(min_t32, np.minimum(t1, t2))
                tl_mx = np.minimum(bt_i, np.maximum(t1, t2))
                t1 = lo_y[lc] * iy_i + oy_i
                t2 = hi_y[lc] * iy_i + oy_i
                np.maximum(tl_mn, np.minimum(t1, t2), out=tl_mn)
                np.minimum(tl_mx, np.maximum(t1, t2), out=tl_mx)
                t1 = lo_z[lc] * iz_i + oz_i
                t2 = hi_z[lc] * iz_i + oz_i
                np.maximum(tl_mn, np.minimum(t1, t2), out=tl_mn)
                np.minimum(tl_mx, np.maximum(t1, t2), out=tl_mx)
                hl = tl_mx >= tl_mn - eps32

                t1 = lo_x[rc] * ix_i + ox_i
                t2 = hi_x[rc] * ix_i + ox_i
                tr_mn = np.maximum(min_t32, np.minimum(t1, t2))
                tr_mx = np.minimum(bt_i, np.maximum(t1, t2))
                t1 = lo_y[rc] * iy_i + oy_i
                t2 = hi_y[rc] * iy_i + oy_i
                np.maximum(tr_mn, np.minimum(t1, t2), out=tr_mn)
                np.minimum(tr_mx, np.maximum(t1, t2), out=tr_mx)
                t1 = lo_z[rc] * iz_i + oz_i
                t2 = hi_z[rc] * iz_i + oz_i
                np.maximum(tr_mn, np.minimum(t1, t2), out=tr_mn)
                np.minimum(tr_mx, np.maximum(t1, t2), out=tr_mx)
                hr = tr_mx >= tr_mn - eps32

                both = hl & hr
                ol = hl & ~hr
                or_ = hr & ~hl

                if np.any(both):
                    rb = r_in[both]
                    lcb, rcb = lc[both], rc[both]
                    tlb, trb = tl_mn[both], tr_mn[both]
                    l_near = tlb <= trb
                    stack.append((rb, np.where(l_near, rcb, lcb), np.where(l_near, trb, tlb)))
                    nr_l = [rb]
                    nn_l = [np.where(l_near, lcb, rcb)]
                else:
                    nr_l, nn_l = [], []
                if np.any(ol):
                    nr_l.append(r_in[ol])
                    nn_l.append(lc[ol])
                if np.any(or_):
                    nr_l.append(r_in[or_])
                    nn_l.append(rc[or_])
                if not nr_l:
                    break
                if len(nr_l) == 1:
                    ri, ni = nr_l[0], nn_l[0]
                else:
                    ri = np.concatenate(nr_l)
                    ni = np.concatenate(nn_l)

        hit_mask = best_f >= 0
        if np.any(hit_mask):
            loc_h = np.flatnonzero(hit_mask)
            orig_g = r_ord[c0 + loc_h]
            bt_h = best_t[loc_h]
            chords[orig_g] = bt_h
            exit_tri[orig_g] = best_f[loc_h]
            exit_uv[orig_g, 0] = best_u[loc_h]
            exit_uv[orig_g, 1] = best_v[loc_h]
            exit_pts[orig_g] = sample_pts[orig_g] + bt_h[:, None] * sample_dirs[orig_g]

    valid = exit_tri >= 0
    if np.any(valid):
        vi = np.flatnonzero(valid)
        ef = exit_tri[vi]
        d_v = sample_dirs[vi]
        flat_align = _dot3_np(d_v, tri_normals[ef]) * vol_sign
        u = np.clip(exit_uv[vi, 0], 0.0, 1.0)
        v = np.clip(exit_uv[vi, 1], 0.0, 1.0)
        w = np.maximum(0.0, 1.0 - u - v)
        n_ex = (
            w[:, None] * corner_smooth[ef, 0]
            + u[:, None] * corner_smooth[ef, 1]
            + v[:, None] * corner_smooth[ef, 2]
        )
        n_len = np.sqrt(_dot3_np(n_ex, n_ex))
        n_ex = np.where((n_len > 1.0e-12)[:, None], n_ex / np.maximum(n_len, 1.0e-12)[:, None], tri_normals[ef])
        open_cos = _dot3_np(d_v, n_ex) * vol_sign
        ok = (flat_align > 1.0e-6) & (open_cos >= cos_opening)
        bad_vi = vi[~ok]
        valid[bad_vi] = False
        exit_tri[bad_vi] = -1

    return chords, exit_pts, valid, exit_tri
