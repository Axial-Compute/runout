"""Regression tests covering adversarial edge-case and merge correctness fixes."""
from __future__ import annotations

import math

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    check_removable_gpu,
    check_wall_thickness_gpu,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
    warp_available,
)
from runout.swept import _batched_sliding_screen


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device required")


def _make_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    subdiv: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = map(float, lo)
    x1, y1, z1 = map(float, hi)
    if subdiv <= 0:
        verts = np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=np.float64,
        )
        tris = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ],
            dtype=np.int32,
        )
        return verts, tris

    n = int(subdiv)
    xs = np.linspace(x0, x1, n + 1)
    ys = np.linspace(y0, y1, n + 1)
    zs = np.linspace(z0, z1, n + 1)
    verts_l: list[tuple[float, float, float]] = []
    vmap: dict[tuple[int, int, int], int] = {}

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vmap:
            vmap[key] = len(verts_l)
            verts_l.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return vmap[key]

    tris_l: list[tuple[int, int, int]] = []
    for a in range(n):
        for b in range(n):
            v00, v10, v11, v01 = vid(a, b, 0), vid(a + 1, b, 0), vid(a + 1, b + 1, 0), vid(a, b + 1, 0)
            tris_l += [(v00, v11, v10), (v00, v01, v11)]
            v00, v10, v11, v01 = vid(a, b, n), vid(a + 1, b, n), vid(a + 1, b + 1, n), vid(a, b + 1, n)
            tris_l += [(v00, v10, v11), (v00, v11, v01)]
            v00, v10, v11, v01 = vid(a, 0, b), vid(a + 1, 0, b), vid(a + 1, 0, b + 1), vid(a, 0, b + 1)
            tris_l += [(v00, v10, v11), (v00, v11, v01)]
            v00, v10, v11, v01 = vid(a, n, b), vid(a + 1, n, b), vid(a + 1, n, b + 1), vid(a, n, b + 1)
            tris_l += [(v00, v11, v10), (v00, v01, v11)]
            v00, v10, v11, v01 = vid(0, a, b), vid(0, a + 1, b), vid(0, a + 1, b + 1), vid(0, a, b + 1)
            tris_l += [(v00, v11, v10), (v00, v01, v11)]
            v00, v10, v11, v01 = vid(n, a, b), vid(n, a + 1, b), vid(n, a + 1, b + 1), vid(n, a, b + 1)
            tris_l += [(v00, v10, v11), (v00, v11, v01)]
    return np.asarray(verts_l, dtype=np.float64), np.asarray(tris_l, dtype=np.int32)


def _make_hollow_box(
    outer_lo: tuple[float, float, float],
    outer_hi: tuple[float, float, float],
    inner_lo: tuple[float, float, float],
    inner_hi: tuple[float, float, float],
    subdiv: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    vo, to = _make_box(outer_lo, outer_hi, subdiv=subdiv)
    vi, ti = _make_box(inner_lo, inner_hi, subdiv=subdiv)
    ti_inv = ti[:, [0, 2, 1]] + len(vo)
    return np.vstack([vo, vi]), np.vstack([to, ti_inv])


def _make_open_3face_corner(size: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Open +X/+Y/+Z 3-face corner of [0, size]^3 (positive signed volume, non-watertight)."""
    v, t = _make_box((0.0, 0.0, 0.0), (size, size, size))
    # Keep only +Z (tris 2,3), +Y (tris 6,7), +X (tris 10,11)
    open_t = np.ascontiguousarray(t[[2, 3, 6, 7, 10, 11]], dtype=np.int32)
    return v, open_t


def _make_cyl_tube(
    r_in: float, r_out: float, z0: float, z1: float, n_seg: int = 64, n_z: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    zs = np.linspace(z0, z1, n_z + 1)
    verts: list[tuple[float, float, float]] = []
    for z in zs:
        for a in angles:
            verts.append((r_out * math.cos(a), r_out * math.sin(a), float(z)))
    in_off = len(verts)
    for z in zs:
        for a in angles:
            verts.append((r_in * math.cos(a), r_in * math.sin(a), float(z)))

    def oid(iz: int, s: int) -> int:
        return iz * n_seg + (s % n_seg)

    def iid(iz: int, s: int) -> int:
        return in_off + iz * n_seg + (s % n_seg)

    tris: list[tuple[int, int, int]] = []
    for iz in range(n_z):
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            tris.append((oid(iz, s), oid(iz, s1), oid(iz + 1, s1)))
            tris.append((oid(iz, s), oid(iz + 1, s1), oid(iz + 1, s)))
            tris.append((iid(iz, s), iid(iz + 1, s1), iid(iz, s1)))
            tris.append((iid(iz, s), iid(iz + 1, s), iid(iz + 1, s1)))
    for s in range(n_seg):
        s1 = (s + 1) % n_seg
        tris.append((oid(0, s), iid(0, s1), oid(0, s1)))
        tris.append((oid(0, s), iid(0, s), iid(0, s1)))
        tris.append((oid(n_z, s), oid(n_z, s1), iid(n_z, s1)))
        tris.append((oid(n_z, s), iid(n_z, s1), iid(n_z, s)))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _make_cyl_pin(r: float, z0: float, z1: float, n_seg: int = 64, n_z: int = 8) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    zs = np.linspace(z0, z1, n_z + 1)
    verts: list[tuple[float, float, float]] = []
    for z in zs:
        for a in angles:
            verts.append((r * math.cos(a), r * math.sin(a), float(z)))
    bot_c = len(verts)
    verts.append((0.0, 0.0, float(z0)))
    top_c = len(verts)
    verts.append((0.0, 0.0, float(z1)))

    def vid(iz: int, s: int) -> int:
        return iz * n_seg + (s % n_seg)

    tris: list[tuple[int, int, int]] = []
    for iz in range(n_z):
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            tris.append((vid(iz, s), vid(iz, s1), vid(iz + 1, s1)))
            tris.append((vid(iz, s), vid(iz + 1, s1), vid(iz + 1, s)))
    for s in range(n_seg):
        s1 = (s + 1) % n_seg
        tris.append((bot_c, vid(0, s1), vid(0, s)))
        tris.append((top_c, vid(n_z, s), vid(n_z, s1)))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


@CUDA_ONLY
def test_open_corner_winding_upgrade_batch_and_sliding() -> None:
    """Open shells must upgrade winding numbers in batch, sliding screen, and watertight setter."""
    vc, tc = _make_open_3face_corner(10.0)
    vb, tb = _make_box((1.0, 1.0, 1.0), (10.0, 3.0, 3.0))

    # 1. pair_distance_batch_gpu on flush touching box vs unqueried open 3-face corner
    corner1 = GpuBvhPart.from_mesh("corner1", vc, tc, device="cuda:0")
    box1 = GpuBvhPart.from_mesh("box1", vb, tb, device="cuda:0")
    res_batch = pair_distance_batch_gpu([(box1, corner1)], check_penetration=True, exact=True)[0]
    assert bool(getattr(corner1._wp_mesh, "support_winding_number", False)) is True
    assert res_batch.max_penetration_mm == pytest.approx(0.0, abs=1.0e-6)
    assert res_batch.signed_clearance_mm == pytest.approx(0.0, abs=1.0e-6)

    # 2. _batched_sliding_screen on unqueried open 3-face corner
    corner2 = GpuBvhPart.from_mesh("corner2", vc, tc, device="cuda:0")
    mv_v, mv_t = _make_box((1.0, 1.0, 1.0), (3.0, 3.0, 3.0))
    mv = GpuBvhPart.from_mesh("mv", mv_v, mv_t, device="cuda:0")
    pens, _ = _batched_sliding_screen(
        [mv], corner2, np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 1.0, 2.0, 3.0])
    )
    assert bool(getattr(corner2._wp_mesh, "support_winding_number", False)) is True
    assert np.allclose(pens, 0.0, atol=1.0e-6)

    # 3. pair_distance_batch_gpu with two open meshes must not short-circuit qb.watertight
    open_a = GpuBvhPart.from_mesh("open_a", vc, tc, device="cuda:0")
    open_b = GpuBvhPart.from_mesh("open_b", vc + np.array([0.5, 0.0, 0.0]), tc, device="cuda:0")
    _ = pair_distance_batch_gpu([(open_a, open_b)], check_penetration=True, exact=True)
    assert bool(getattr(open_a._wp_mesh, "support_winding_number", False)) is True
    assert bool(getattr(open_b._wp_mesh, "support_winding_number", False)) is True

    # 4. watertight setter setting False must upgrade winding number immediately
    part_set = GpuBvhPart.from_mesh("set_wt", vb, tb, device="cuda:0")
    part_set.watertight = False
    assert bool(getattr(part_set._wp_mesh, "support_winding_number", False)) is True


@CUDA_ONLY
def test_update_rigid_transform_wall_thickness_and_orig_cubql_clone() -> None:
    """Rotated subdivided proxies invalidate all caches and build orig cuBQL on orig tris."""
    vp, tp = _make_box((-10.0, -5.0, -1.0), (10.0, 5.0, 1.0))
    base = GpuBvhPart.from_mesh("plate", vp, tp, max_bvh_edge_mm=3.0, device="cuda:0")
    assert base.n_tris == 12
    assert base.n_bvh_tris > base.n_tris

    # direct _ensure_orig_cubql_mesh on rigid clone must use original tris, not subdivided BVH tris
    clone_direct = GpuBvhPart.from_rigid_clone(base, name="plate_direct")
    cubql_orig = clone_direct._ensure_orig_cubql_mesh()
    assert cubql_orig is not None
    assert int(cubql_orig.indices.size // 3) == base.n_tris

    # rotating proxy via update_rigid_transform must refresh _wp_orig_mesh & _wt_cache
    T_rot = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    for use_cubql in (False, True):
        proxy = GpuBvhPart.from_rigid_clone(base, name=f"proxy_{use_cubql}")
        r0 = check_wall_thickness_gpu(proxy, min_wall_mm=1.5, n_samples=2000, use_cubql=use_cubql)
        assert r0.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-5)
        assert r0.n_valid_hits == 2000

        proxy.update_rigid_transform(base, T_rot)
        r1 = check_wall_thickness_gpu(proxy, min_wall_mm=1.5, n_samples=2000, use_cubql=use_cubql)
        assert r1.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-5)
        assert r1.n_valid_hits == 2000
        assert r1.worst_point_a is not None and r1.worst_point_b is not None
        assert abs(abs(r1.worst_point_a[1]) - 1.0) < 1.0e-4
        assert abs(abs(r1.worst_point_b[1]) - 1.0) < 1.0e-4


@CUDA_ONLY
def test_wall_thickness_mixed_orient_self_int_and_hollow_parity() -> None:
    """Mixed-orientation and self-intersecting shells match parity across use_cubql & min_wall_mm."""
    # Mixed-orientation watertight multi-shell: 1 large 10 mm outward box + 2 inverted 4 mm boxes separated by 0.3 mm air gap
    va, ta = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _make_box((20.0, 0.0, 0.0), (24.0, 4.0, 4.0))
    vc, tc = _make_box((24.3, 0.0, 0.0), (28.3, 4.0, 4.0))
    v_mix = np.vstack([va, vb, vc])
    t_mix = np.vstack([ta, tb[:, [0, 2, 1]] + 8, tc[:, [0, 2, 1]] + 16])

    # Default ensure_outward=True repairs the 2 disconnected inverted 4 mm shells outward on CUDA just like CPU/NumPy:
    # all 3 solids are measured (thinnest = 4.0 mm, n_valid_hits = 10000) while the 0.3 mm air gap is rejected!
    p_mix_repaired = GpuBvhPart.from_mesh("mixed_orient_repaired", v_mix, t_mix, device="cuda:0")
    assert p_mix_repaired.watertight and p_mix_repaired.signed_volume_mm3 == pytest.approx(1128.0, rel=1.0e-6)

    # With ensure_outward=False, the 2 inverted 4 mm boxes stay inward-wound so midpoint confirmation
    # rejects their outward air-gap rays and measures only the 10 mm outward box (7560 valid hits, thinnest = 10.0 mm).
    p_mix_raw = GpuBvhPart.from_mesh("mixed_orient_raw", v_mix, t_mix, ensure_outward=False, device="cuda:0")
    assert p_mix_raw.watertight and p_mix_raw.signed_volume_mm3 == pytest.approx(872.0, rel=1.0e-6)

    # Self-intersecting two outward boxes overlapping by 0.5 mm in [9.5, 10.0]
    vs1, ts1 = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vs2, ts2 = _make_box((9.5, 0.0, 0.0), (19.5, 10.0, 10.0))
    p_self = GpuBvhPart.from_mesh(
        "self_int",
        np.vstack([vs1, vs2]),
        np.vstack([ts1, ts2 + 8]),
        device="cuda:0",
    )
    assert p_self.watertight and p_self.signed_volume_mm3 > 0.0

    for part, expected_thin, expected_valid in (
        (p_mix_repaired, 4.0, 10_000),
        (p_mix_raw, 10.0, 7560),
        (p_self, 10.0, 6368),
    ):
        for min_wall in (1.0, None):
            r_t = check_wall_thickness_gpu(
                part, min_wall_mm=min_wall, n_samples=10_000, confirm_midpoints=True, use_cubql=True
            )
            r_f = check_wall_thickness_gpu(
                part, min_wall_mm=min_wall, n_samples=10_000, confirm_midpoints=True, use_cubql=False
            )
            expected_pass = True if min_wall is not None else None
            assert r_t.passed is expected_pass
            assert r_f.passed is expected_pass
            assert r_t.thinnest_measured_mm == pytest.approx(expected_thin, abs=1.0e-5)
            assert r_f.thinnest_measured_mm == pytest.approx(expected_thin, abs=1.0e-5)
            assert r_t.n_valid_hits == expected_valid
            assert r_f.n_valid_hits == expected_valid
            assert r_t.n_violations == 0
            assert r_f.n_violations == 0

    # Hollow solid with nested cavity: must stay certified for back_ray fast path & measure exact 2.0 mm wall
    vh, th = _make_hollow_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (2.0, 2.0, 2.0), (8.0, 8.0, 8.0))
    p_hol = GpuBvhPart.from_mesh("hollow", vh, th, device="cuda:0")
    r_hol = check_wall_thickness_gpu(p_hol, min_wall_mm=1.5, n_samples=4000, confirm_midpoints=True, use_cubql=True)
    assert r_hol.passed is True
    assert r_hol.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-5)
    norm_entries = [v for k, v in p_hol._wt_cache.items() if k[0] == -1]
    assert norm_entries and norm_entries[0].get("back_ray_ok") is True

    # use_cubql=False (confirm_mode=3) must upgrade _wp_orig_mesh to generalized winding numbers
    r_nocubql = check_wall_thickness_gpu(p_hol, min_wall_mm=1.5, n_samples=4000, confirm_midpoints=True, use_cubql=False)
    assert r_nocubql.passed is True
    assert bool(getattr(p_hol._wp_orig_mesh, "support_winding_number", False)) is True


@CUDA_ONLY
def test_wall_thickness_extreme_area_contrast_no_underflow() -> None:
    """Extreme >10^11 triangle-area contrast must not collapse median or zero violation_area_frac."""
    def _patch_pair(x0: float, y0: float, s: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
        v = np.array(
            [
                [x0, y0, z0], [x0 + s, y0, z0], [x0 + s, y0 + s, z0], [x0, y0 + s, z0],
                [x0, y0, z1], [x0 + s, y0, z1], [x0 + s, y0 + s, z1], [x0, y0 + s, z1],
            ],
            dtype=np.float64,
        )
        t = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        return v, t

    # Case A: open huge sheet + 1 tiny 1.0mm patch pair + 3 tiny 5.0mm patch pairs -> true median = 5.0 mm, vfrac = 8e-12
    vh = np.array([[0.0, 0.0, 0.0], [5000.0, 0.0, 0.0], [5000.0, 5000.0, 0.0], [0.0, 5000.0, 0.0]], dtype=np.float64)
    th = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    vs_list, ts_list, off = [vh], [th], 4
    for x0, thick in ((100.0, 1.0), (200.0, 5.0), (300.0, 5.0), (400.0, 5.0)):
        vp, tp = _patch_pair(x0, 100.0, 0.01, 100.0, 100.0 + thick)
        vs_list.append(vp)
        ts_list.append(tp + off)
        off += len(vp)
    p_zm = GpuBvhPart.from_mesh("zero_wt_med", np.vstack(vs_list), np.vstack(ts_list), ensure_outward=False, device="cuda:0")
    r_zm = check_wall_thickness_gpu(p_zm, min_wall_mm=2.0, n_samples=100, confirm_midpoints=False)
    assert r_zm.passed is False
    assert r_zm.n_valid_hits == 16
    assert r_zm.n_violations == 4
    assert r_zm.thinnest_measured_mm == pytest.approx(1.0, abs=1.0e-5)
    assert r_zm.median_mm == pytest.approx(5.0, abs=1.0e-5)
    assert r_zm.violation_area_frac == pytest.approx(8.0e-12, rel=1.0e-2)

    # Case B: watertight huge cube (1000^3) + tiny watertight thin plate (0.01 x 0.01 x 0.5 mm)
    v_big, t_big = _make_box((0.0, 0.0, 0.0), (1000.0, 1000.0, 1000.0))
    v_sml, t_sml = _make_box((2000.0, 0.0, 0.0), (2000.01, 0.01, 0.5))
    p_wt = GpuBvhPart.from_mesh("wt_underflow", np.vstack([v_big, v_sml]), np.vstack([t_big, t_sml + 8]), device="cuda:0")
    r_wt = check_wall_thickness_gpu(p_wt, min_wall_mm=1.0, n_samples=100, confirm_midpoints=True, use_cubql=True)
    assert r_wt.passed is False
    assert r_wt.n_violations > 0
    assert r_wt.violation_area_frac > 0.0
    assert r_wt.thinnest_measured_mm == pytest.approx(0.01, abs=1.0e-5)


@CUDA_ONLY
def test_nonfinite_defer_sync_and_26bit_ray_guard() -> None:
    """Large mesh with NaN/Inf raises ValueError cleanly; >67M ray count raises ValueError."""
    # >= 24,000 tris to exercise defer_sync path
    v_big, t_big = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), subdiv=46)
    assert len(t_big) >= 24_000
    v_bad = v_big.copy()
    v_bad[100, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        GpuBvhPart.from_mesh("nan_big", v_bad, t_big, device="cuda:0")

    # Verify CUDA remains completely healthy afterwards
    v_ok, t_ok = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 2.0))
    p_ok = GpuBvhPart.from_mesh("ok_box", v_ok, t_ok, device="cuda:0")
    assert p_ok.watertight is True

    # > 67,108,863 rays guard
    with pytest.raises(ValueError, match="67,108,863"):
        check_wall_thickness_gpu(p_ok, min_wall_mm=1.0, n_samples=67_108_864)


@CUDA_ONLY
def test_k4_update_rigid_transform_no_stale_cache_on_id_reuse() -> None:
    """Rotating a rigid clone after warming K4 caches must never return stale collision/gap results."""
    v_bar, t_bar = _make_box((-50.0, -0.5, -0.5), (50.0, 0.5, 0.5), subdiv=3)
    v_blk_col, t_blk_col = _make_box((45.0, -15.0, -15.0), (65.0, 15.0, 15.0), subdiv=3)
    v_blk_gap, t_blk_gap = _make_box((51.0, -15.0, -15.0), (71.0, 15.0, 15.0), subdiv=3)

    base = GpuBvhPart.from_mesh("needle_base", v_bar, t_bar, device="cuda:0")
    clone = GpuBvhPart.from_rigid_clone(base, name="needle_clone")
    blk_col = GpuBvhPart.from_mesh("blk_col", v_blk_col, t_blk_col, device="cuda:0")
    blk_gap = GpuBvhPart.from_mesh("blk_gap", v_blk_gap, t_blk_gap, device="cuda:0")

    T0 = np.eye(4, dtype=np.float64)
    T45 = np.eye(4, dtype=np.float64)
    c45 = math.sqrt(0.5)
    T45[:3, :3] = [[c45, -c45, 0.0], [c45, c45, 0.0], [0.0, 0.0, 1.0]]
    T90 = np.eye(4, dtype=np.float64)
    T90[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

    # Warm K4 tri & pen cluster caches at 90 deg (clear: +44.5 mm) via batched call (n_p >= 4)
    clone.update_rigid_transform(base, T90)
    id_before = id(clone.verts_mm)
    Ts_warm = np.broadcast_to(np.eye(4, dtype=np.float64), (8, 4, 4)).copy()
    r_clear_batch = pair_distance_poses_gpu(clone, blk_col, Ts_warm)
    assert clone._k4_tri_clusters_cache is not None
    assert r_clear_batch[0].signed_clearance_mm == pytest.approx(44.5, abs=1.0e-5)

    # Alternate transforms to trigger Python PyArrayObject id() ping-pong reuse, then rotate into -5.0 mm collision
    for _ in range(4):
        clone.update_rigid_transform(base, T45)
        clone.update_rigid_transform(base, T0)
        r_col = pair_distance_gpu(clone, blk_col)
        assert r_col.min_distance_mm == pytest.approx(0.0, abs=1.0e-6)
        assert r_col.max_penetration_mm == pytest.approx(5.0, abs=1.0e-5)
        assert r_col.signed_clearance_mm == pytest.approx(-5.0, abs=1.0e-5)

        r_gap = pair_distance_gpu(clone, blk_gap)
        assert r_gap.min_distance_mm == pytest.approx(1.0, abs=1.0e-5)
        assert r_gap.max_penetration_mm == pytest.approx(0.0, abs=1.0e-6)
        assert r_gap.signed_clearance_mm == pytest.approx(1.0, abs=1.0e-5)

        # Also check batched query after mutation
        r_col_b = pair_distance_poses_gpu(clone, blk_col, Ts_warm)[0]
        assert r_col_b.signed_clearance_mm == pytest.approx(-5.0, abs=1.0e-5)

        clone.update_rigid_transform(base, T90)
        if id(clone.verts_mm) == id_before:
            # Verify even on exact id() collision we still get fresh coordinates when rotated back to T0
            clone.update_rigid_transform(base, T0)
            assert pair_distance_gpu(clone, blk_col).signed_clearance_mm == pytest.approx(-5.0, abs=1.0e-5)


@CUDA_ONLY
def test_k3_nonconvex_bore_clear_path_min_gap_invariant() -> None:
    """Clear swept paths on >256-tri non-convex bores must satisfy min_gap_mm >= min_clearance_mm."""
    vt, tt = _make_cyl_tube(r_in=10.0, r_out=15.0, z0=0.0, z1=40.0, n_seg=64, n_z=8)
    assert len(tt) > 256
    tube = GpuBvhPart.from_mesh("tube", vt, tt, device="cuda:0")

    for gap_mm, min_clr in ((0.005, 0.0), (0.012, 0.010), (0.021, 0.020)):
        vp, tp = _make_cyl_pin(r=10.0 - gap_mm, z0=2.0, z1=38.0, n_seg=64, n_z=8)
        pin = GpuBvhPart.from_mesh(f"pin_{gap_mm}", vp, tp, device="cuda:0")
        res = check_removable_gpu(
            {"tube": tube, "pin": pin},
            moving="pin",
            outward=(0.0, 0.0, 1.0),
            travel_mm=45.0,
            min_clearance_mm=min_clr,
        )
        assert res.passed is True
        assert res.min_gap_mm >= min_clr - 1.0e-9
        assert res.min_gap_mm <= gap_mm + 1.0e-6
        assert res.min_gap_mm > 0.0


@CUDA_ONLY
def test_k4_cold_single_pose_skips_cpu_cluster_build() -> None:
    """Single-pose pair_distance_gpu bypasses CPU cluster build while batched n_p >= 4 caches them."""
    va, ta = _make_box((0.0, 0.0, 0.0), (20.0, 20.0, 20.0), subdiv=8)
    vb, tb = _make_box((20.1, 0.0, 0.0), (40.1, 20.0, 20.0), subdiv=8)
    pa = GpuBvhPart.from_mesh("a_cold", va, ta, device="cuda:0")
    pb = GpuBvhPart.from_mesh("b_cold", vb, tb, device="cuda:0")

    # 1. Single-pose gap
    r_gap = pair_distance_gpu(pa, pb)
    assert r_gap.signed_clearance_mm == pytest.approx(0.1, abs=1.0e-5)
    assert pa._k4_tri_clusters_cache is None
    assert pa._k4_pen_clusters_cache is None

    # 2. Single-pose deep penetration
    T_pen = np.eye(4, dtype=np.float64)
    T_pen[0, 3] = 2.6
    r_pen = pair_distance_gpu(pa, pb, transform_a=T_pen)
    assert r_pen.max_penetration_mm == pytest.approx(2.5, abs=1.0e-5)
    assert r_pen.signed_clearance_mm == pytest.approx(-2.5, abs=1.0e-5)
    assert pa._k4_tri_clusters_cache is None
    assert pa._k4_pen_clusters_cache is None

    # 3. Single-pose flush contact (triggers Wave D strict crossing)
    T_flush = np.eye(4, dtype=np.float64)
    T_flush[0, 3] = 0.1
    r_flush = pair_distance_gpu(pa, pb, transform_a=T_flush)
    assert r_flush.min_distance_mm == pytest.approx(0.0, abs=1.0e-6)
    assert r_flush.max_penetration_mm == pytest.approx(0.0, abs=1.0e-6)
    assert r_flush.has_strict_crossing is False
    assert pa._k4_tri_clusters_cache is None

    # 4. Batched n_p >= 4 builds and caches clusters
    Ts = np.broadcast_to(np.eye(4, dtype=np.float64), (8, 4, 4)).copy()
    Ts[0, 0, 3] = 2.6
    res_b = pair_distance_poses_gpu(pa, pb, Ts)
    assert res_b[0].signed_clearance_mm == pytest.approx(-2.5, abs=1.0e-5)
    assert res_b[1].signed_clearance_mm == pytest.approx(0.1, abs=1.0e-5)
    assert pa._k4_tri_clusters_cache is not None
    assert pa._k4_pen_clusters_cache is not None


@CUDA_ONLY
def test_k4_lazy_winding_number_upgrade_on_pen_fallback() -> None:
    """Watertight destination BVH lazily upgrades to support_winding_number=True when n_pen_fb > 0."""
    v_bw, t_bw = _make_hollow_box(
        (0.0, 0.0, 0.0), (1000.0, 1000.0, 1000.0),
        (0.022, 0.022, 0.022), (999.978, 999.978, 999.978),
        subdiv=2,
    )
    v_prb, t_prb = _make_box((0.0, 0.0, 0.0), (0.004, 0.004, 0.004))
    p_bw = GpuBvhPart.from_mesh("thin_hollow_wall", v_bw, t_bw, device="cuda:0")
    p_prb = GpuBvhPart.from_mesh("tiny_probe", v_prb, t_prb, device="cuda:0")
    assert bool(getattr(p_bw._wp_mesh, "support_winding_number", False)) is False

    Ts = np.broadcast_to(np.eye(4, dtype=np.float64), (5, 4, 4)).copy()
    Ts[0, :3, 3] = [0.009, 500.0, 500.0]
    Ts[1, :3, 3] = [0.009, 499.998, 499.998]
    Ts[2, :3, 3] = [0.009, 0.009, 0.009]
    Ts[3, :3, 3] = [0.009, 250.0, 250.0]
    Ts[4, :3, 3] = [500.0, 500.0, 500.0]
    timings: dict[str, float] = {}
    res = pair_distance_poses_gpu(p_prb, p_bw, Ts, _stage_timings=timings)

    assert timings.get("n_pen_fb", 0.0) > 0.0
    assert bool(getattr(p_bw._wp_mesh, "support_winding_number", False)) is True
    assert res[0].max_penetration_mm == pytest.approx(0.010333, abs=2.0e-4)
    assert res[4].max_penetration_mm == pytest.approx(0.0, abs=1.0e-6)
    assert res[4].signed_clearance_mm > 499.0


@pytest.mark.parametrize("device", ["numpy", "cuda:0"] if HAS_CUDA else ["numpy"])
def test_coplanar_rotated_faces_exact_separation(device: str) -> None:
    """Rotated coplanar shims separated by 0.05 mm and 0.50 mm never return false 0.000000 mm."""
    u = np.array([0.37, -0.61, 0.70], dtype=np.float64)
    u /= np.linalg.norm(u)
    e1 = np.cross(u, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    R = np.column_stack([e1, e2, u])

    v_mov, t_mov = _make_box((-5.0, -5.0, 0.0), (5.0, 5.0, 0.01))
    v_shm, t_shm = _make_box((-5.0, -5.0, 37.123), (5.0, 5.0, 37.133))
    pm = GpuBvhPart.from_mesh("mov_shim", v_mov @ R.T, t_mov, device=device)
    ps = GpuBvhPart.from_mesh("ref_shim", v_shm @ R.T, t_shm, device=device)

    for t_val, expected_gap in ((37.183, 0.05), (37.633, 0.50)):
        r_off = pair_distance_gpu(pm, ps, offset_a_mm=u * t_val, check_penetration=False)
        assert r_off.min_distance_mm == pytest.approx(expected_gap, abs=1.0e-6)

        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = u * t_val
        r_ta = pair_distance_gpu(pm, ps, transform_a=T, check_penetration=False)
        assert r_ta.min_distance_mm == pytest.approx(expected_gap, abs=1.0e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")
def test_k4_far_apart_unbounded_pair_queue_no_int32_overflow() -> None:
    """Far-apart batched exact poses with max_dist_mm=None never wrap int32 pair_cnt into CUDA error 700."""
    # Two ~10k-tri boxes separated by 350 mm across 64 poses would emit >2.147B raw AABB hits without early cap
    v_a, t_a = _make_cyl_pin(r=20.0, z0=0.0, z1=40.0, n_seg=128, n_z=36)
    v_b, t_b = _make_cyl_pin(r=20.0, z0=0.0, z1=40.0, n_seg=128, n_z=36)
    pa = GpuBvhPart.from_mesh("far_pin_a", v_a, t_a, device="cuda:0")
    pb = GpuBvhPart.from_mesh("far_pin_b", v_b, t_b, device="cuda:0")
    n_p = 64
    Ts = np.broadcast_to(np.eye(4, dtype=np.float64), (n_p, 4, 4)).copy()
    Ts[:, 0, 3] = 390.0 + np.linspace(0.0, 10.0, n_p)
    res = pair_distance_poses_gpu(pa, pb, Ts, max_dist_mm=None, check_penetration=True, exact=True)
    assert len(res) == n_p
    for i, r in enumerate(res):
        expected = 350.0 + float(np.linspace(0.0, 10.0, n_p)[i])
        assert r.min_distance_mm == pytest.approx(expected, abs=5.0e-3)
        assert not r.is_penetrating
