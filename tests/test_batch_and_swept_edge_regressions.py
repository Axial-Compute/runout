"""Permanent regression tests for batched distance and swept-axis edge cases."""
from __future__ import annotations

import math

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    SequenceStepSpec,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
    warp_available,
)
from runout.swept import _SweptPairTask, _cardinal_axis_proj, _run_batched_swept_pairs_gpu


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device required")
DEVICES = ["numpy", "cuda:0"] if HAS_CUDA else ["numpy"]


def _make_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    subdiv: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = map(float, lo)
    x1, y1, z1 = map(float, hi)
    if subdiv <= 0:
        v = np.array(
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
        t = np.array(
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
        return v, t

    n = int(subdiv)
    xs = np.linspace(x0, x1, n + 1)
    ys = np.linspace(y0, y1, n + 1)
    zs = np.linspace(z0, z1, n + 1)
    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        idx = vmap.get(k)
        if idx is None:
            idx = len(verts)
            vmap[k] = idx
            verts.append([float(xs[ix]), float(ys[iy]), float(zs[iz])])
        return idx

    tris: list[list[int]] = []
    for ix in range(n):
        for iy in range(n):
            a, b, c, d = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
            tris.extend([[a, c, b], [a, d, c]])
            a, b, c, d = vid(ix, iy, n), vid(ix + 1, iy, n), vid(ix + 1, iy + 1, n), vid(ix, iy + 1, n)
            tris.extend([[a, b, c], [a, c, d]])
    for ix in range(n):
        for iz in range(n):
            a, b, c, d = vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1)
            tris.extend([[a, b, c], [a, c, d]])
            a, b, c, d = vid(ix, n, iz), vid(ix + 1, n, iz), vid(ix + 1, n, iz + 1), vid(ix, n, iz + 1)
            tris.extend([[a, c, b], [a, d, c]])
    for iy in range(n):
        for iz in range(n):
            a, b, c, d = vid(0, iy, iz), vid(0, iy + 1, iz), vid(0, iy + 1, iz + 1), vid(0, iy, iz + 1)
            tris.extend([[a, c, b], [a, d, c]])
            a, b, c, d = vid(n, iy, iz), vid(n, iy + 1, iz), vid(n, iy + 1, iz + 1), vid(n, iy, iz + 1)
            tris.extend([[a, b, c], [a, c, d]])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _make_cyl(r: float, z0: float, z1: float, n_seg: int = 64) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    v = np.zeros((2 * n_seg + 2, 3), dtype=np.float64)
    v[:n_seg, 0] = r * np.cos(ang)
    v[:n_seg, 1] = r * np.sin(ang)
    v[:n_seg, 2] = z0
    v[n_seg : 2 * n_seg, 0] = r * np.cos(ang)
    v[n_seg : 2 * n_seg, 1] = r * np.sin(ang)
    v[n_seg : 2 * n_seg, 2] = z1
    v[2 * n_seg] = [0.0, 0.0, z0]
    v[2 * n_seg + 1] = [0.0, 0.0, z1]
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.extend(
            [
                (i, j, n_seg + j),
                (i, n_seg + j, n_seg + i),
                (2 * n_seg, j, i),
                (2 * n_seg + 1, n_seg + i, n_seg + j),
            ]
        )
    return v, np.asarray(tris, dtype=np.int32)


def _make_annulus(
    r_in: float, r_out: float, z0: float, z1: float, n_seg: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    v = np.zeros((4 * n_seg, 3), dtype=np.float64)
    for k, (rr, zz) in enumerate([(r_in, z0), (r_out, z0), (r_in, z1), (r_out, z1)]):
        v[k * n_seg : (k + 1) * n_seg, 0] = rr * ca
        v[k * n_seg : (k + 1) * n_seg, 1] = rr * sa
        v[k * n_seg : (k + 1) * n_seg, 2] = zz
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        ib0, ib1 = i, j
        ob0, ob1 = n_seg + i, n_seg + j
        it0, it1 = 2 * n_seg + i, 2 * n_seg + j
        ot0, ot1 = 3 * n_seg + i, 3 * n_seg + j
        tris.extend(
            [
                (ob0, ob1, ot1),
                (ob0, ot1, ot0),
                (ib0, it1, ib1),
                (ib0, it0, it1),
                (ib0, ob1, ob0),
                (ib0, ib1, ob1),
                (it0, ot0, ot1),
                (it0, ot1, it1),
            ]
        )
    return v, np.asarray(tris, dtype=np.int32)


def _make_uv_sphere(
    radius: float, n_lat: int, n_lon: int, *, drop_last_tri: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            verts.append([radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp])
    south_idx = len(verts)
    verts.append([0.0, 0.0, -radius])
    tris: list[tuple[int, int, int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append((0, 1 + j, 1 + jn))
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append((r0 + j, r1 + j, r1 + jn))
            tris.append((r0 + j, r1 + jn, r0 + jn))
    last_r = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append((last_r + j, south_idx, last_r + jn))
    if drop_last_tri:
        tris = tris[:-1]
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


# ---------------------------------------------------------------------------
# exact=False batch overlap must never return +1e30 false pass
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_exact_false_batch_overlap_and_nested_containment(device: str) -> None:
    vb1, tb1 = _make_box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
    vb2, tb2 = _make_box((4.9, -5.0, -5.0), (14.9, 5.0, 5.0))
    vb_far, tb_far = _make_box((15.0, -5.0, -5.0), (25.0, 5.0, 5.0))
    vb_big, tb_big = _make_box((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0))

    b1 = GpuBvhPart.from_mesh("b1", vb1, tb1, device=device)
    b2 = GpuBvhPart.from_mesh("b2", vb2, tb2, device=device)
    b_far = GpuBvhPart.from_mesh("b_far", vb_far, tb_far, device=device)
    b_big = GpuBvhPart.from_mesh("b_big", vb_big, tb_big, device=device)

    res = pair_distance_batch_gpu(
        [(b1, b2), (b1, b_far), (b1, b_big)],
        check_penetration=True,
        max_dist_mm=None,
        exact=False,
    )

    # Overlapping pair: -0.100 mm penetration, lower_bound_mm == 0.0
    r_ov = res[0]
    assert r_ov.lower_bound_mm == pytest.approx(0.0, abs=1e-9)
    assert r_ov.min_distance_mm == pytest.approx(0.0, abs=1e-9)
    assert r_ov.is_penetrating
    assert r_ov.signed_clearance_mm == pytest.approx(-0.100, abs=1e-6)
    assert r_ov.lower_bound_mm <= r_ov.upper_bound_mm + 1e-12

    # Separated pair: positive lower bound <= 10.0 mm
    r_sep = res[1]
    assert not r_sep.is_penetrating
    assert 0.0 < r_sep.lower_bound_mm <= 10.0 + 1e-6
    assert r_sep.signed_clearance_mm > 0.0

    # Nested containment (5 mm inside solid box): must still detect penetration
    r_nest = res[2]
    assert r_nest.is_penetrating
    assert r_nest.signed_clearance_mm < -14.0


# ---------------------------------------------------------------------------
# Multi-chunk lazy watertight upgrade must refresh part_mesh_id_wp
# ---------------------------------------------------------------------------
@CUDA_ONLY
def test_multi_chunk_lazy_watertight_upgrade_no_uaf() -> None:
    import warp as wp

    # ~39k-tri open UV spheres (missing 1 tri -> watertight=False -> lazy winding BVH upgrade)
    vs, ts = _make_uv_sphere(10.0, n_lat=140, n_lon=140, drop_last_tri=True)
    open_big = GpuBvhPart.from_mesh("open_big", vs, ts, ensure_outward=False, device="cuda:0")
    open_big2 = GpuBvhPart.from_mesh(
        "open_big2", vs + np.array([100.0, 0.0, 0.0]), ts, ensure_outward=False, device="cuda:0"
    )
    v_in1, t_in1 = _make_box((8.5, -1.0, -1.0), (10.5, 1.0, 1.0))
    v_in2, t_in2 = _make_box((108.5, -1.0, -1.0), (110.5, 1.0, 1.0))
    v_sep, t_sep = _make_box((11.5, -1.0, -1.0), (13.5, 1.0, 1.0))
    small_in = GpuBvhPart.from_mesh("small_in", v_in1, t_in1, device="cuda:0")
    small_in2 = GpuBvhPart.from_mesh("small_in2", v_in2, t_in2, device="cuda:0")
    sep_box = GpuBvhPart.from_mesh("sep_box", v_sep, t_sep, device="cuda:0")

    old_id = int(open_big._wp_mesh.id)
    # Force > 32M tris across pairs so _run_batch_device_group splits into 2 chunks
    n_half = int(16_500_000 // (open_big.n_bvh_tris + small_in.n_bvh_tris)) + 2
    pairs = (
        [(open_big, small_in)] * n_half
        + [(open_big2, small_in2)] * n_half
        + [(open_big, sep_box)] * 4
    )
    res = pair_distance_batch_gpu(pairs, check_penetration=True, max_dist_mm=None, exact=True)
    wp.synchronize()

    assert int(open_big._wp_mesh.id) != old_id
    ref = pair_distance_gpu(open_big, sep_box, check_penetration=True, max_dist_mm=None, exact=True)
    assert res[-1].min_distance_mm == pytest.approx(ref.min_distance_mm, abs=1e-7)
    assert res[-1].signed_clearance_mm == pytest.approx(1.5, abs=1e-3)
    assert not res[-1].is_penetrating


# ---------------------------------------------------------------------------
# _cardinal_axis_proj must never treat tilted axes as cardinal
# ---------------------------------------------------------------------------
def test_cardinal_axis_proj_rejects_micro_tilt() -> None:
    assert _cardinal_axis_proj(np.array([0.0, 0.0, 1.0], dtype=np.float64)) == (2, 1.0)
    assert _cardinal_axis_proj(np.array([-1.0, 0.0, 0.0], dtype=np.float64)) == (0, -1.0)
    for tilt in (1.4e-6, 1.0e-9, 1.0e-12):
        u = np.array([tilt, 0.0, 1.0], dtype=np.float64)
        u /= np.linalg.norm(u)
        assert _cardinal_axis_proj(u) is None


@pytest.mark.parametrize("device", DEVICES)
def test_near_cardinal_axis_catches_9um_collision(device: str) -> None:
    u_nc = np.array([1.4e-6, 0.0, 1.0], dtype=np.float64)
    vm, tm = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vo, to = _make_box((10.005, 0.0, 10000.0), (20.0, 10.0, 10010.0))
    bm = GpuBvhPart.from_mesh("mov", vm, tm, device=device)
    bo = GpuBvhPart.from_mesh("obs", vo, to, device=device)

    r_single = check_removable_gpu(
        {"obs": bo, "mov": bm}, "mov", u_nc, placed=["obs"], travel_mm=10050.0, device=device
    )
    assert not r_single.passed
    assert r_single.blocked_by == "obs"
    assert r_single.failure_t_mm == pytest.approx(10010.0, abs=1e-3)

    r_seq = check_assembly_sequence_gpu(
        {"obs": bo, "mov": bm},
        [SequenceStepSpec(parts=("mov",), direction=(-u_nc[0], -u_nc[1], -u_nc[2]), travel_mm=10050.0)],
        device=device,
    )
    assert not r_seq.passed
    assert r_seq.per_step[0].blocked_by == "obs"
    assert r_seq.per_step[0].failure_t_mm == pytest.approx(10010.0, abs=1e-3)


# ---------------------------------------------------------------------------
# max_dist_mm == 0.0 valid; negative/NaN raises ValueError
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_max_dist_zero_and_negative_single_batch_poses(device: str) -> None:
    # 1. Concentric separated shells (10 mm radial gap, aabb_gap == 0.0)
    vo, to = _make_annulus(20.0, 25.0, -10.0, 10.0, n_seg=64)
    vi, ti = _make_cyl(10.0, -10.0, 10.0, n_seg=64)
    outer = GpuBvhPart.from_mesh("outer", vo, to, device=device)
    inner = GpuBvhPart.from_mesh("inner", vi, ti, device=device)

    # 2. Overlapping cubes (-0.100 mm penetration)
    vb1, tb1 = _make_box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
    vb2, tb2 = _make_box((4.9, -5.0, -5.0), (14.9, 5.0, 5.0))
    vb_far, tb_far = _make_box((7.0, -5.0, -5.0), (17.0, 5.0, 5.0))
    b1 = GpuBvhPart.from_mesh("b1", vb1, tb1, device=device)
    b2 = GpuBvhPart.from_mesh("b2", vb2, tb2, device=device)
    b_far = GpuBvhPart.from_mesh("b_far", vb_far, tb_far, device=device)

    eye1 = np.eye(4, dtype=np.float64)[None, :, :]

    # Negative and NaN max_dist_mm must raise ValueError across single, batch, and poses
    for bad_md in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            pair_distance_gpu(outer, inner, check_penetration=True, max_dist_mm=bad_md, exact=True)
        with pytest.raises(ValueError):
            pair_distance_batch_gpu([(outer, inner)], check_penetration=True, max_dist_mm=bad_md, exact=True)
        with pytest.raises(ValueError):
            pair_distance_poses_gpu(outer, inner, eye1, check_penetration=True, max_dist_mm=bad_md, exact=True)

    max_dist_mm = 0.0
    rs_c = pair_distance_gpu(outer, inner, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)
    rb_all = pair_distance_batch_gpu(
        [(outer, inner), (b1, b2), (b1, b_far)],
        check_penetration=True,
        max_dist_mm=max_dist_mm,
        exact=True,
    )
    rp_c = pair_distance_poses_gpu(outer, inner, eye1, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)[0]
    rs_ov = pair_distance_gpu(b1, b2, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)
    rp_ov = pair_distance_poses_gpu(b1, b2, eye1, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)[0]
    rs_far = pair_distance_gpu(b1, b_far, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)
    rp_far = pair_distance_poses_gpu(b1, b_far, eye1, check_penetration=True, max_dist_mm=max_dist_mm, exact=True)[0]

    for r in (rs_c, rb_all[0], rp_c):
        assert not r.is_flush_contact
        assert not r.is_penetrating
        assert r.signed_clearance_mm > 0.0
        assert r.lower_bound_mm <= 10.0 <= r.upper_bound_mm

    for r in (rs_ov, rb_all[1], rp_ov):
        assert r.is_penetrating
        assert not r.is_flush_contact
        assert r.signed_clearance_mm == pytest.approx(-0.100, abs=1e-6)

    for r in (rs_far, rb_all[2], rp_far):
        assert not r.is_penetrating
        assert not r.is_flush_contact
        assert r.signed_clearance_mm == pytest.approx(2.0, abs=1e-6)


# ---------------------------------------------------------------------------
# step_ub + large f32_margin must not distort min_gap_mm
# ---------------------------------------------------------------------------
@CUDA_ONLY
def test_swept_no_step_ub_cross_contamination_and_large_diag_gap() -> None:
    th = math.radians(30.0)
    R = np.array(
        [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    vm, tm = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 20.0), subdiv=6)
    vc, tc = _make_box((10.05, 0.0, 0.0), (12.0, 10.0, 40.0), subdiv=0)
    vh200, th200 = _make_box((-20.0, 0.0, 0.0), (-0.20, 10.0, 2000.0), subdiv=6)
    vh060, th060 = _make_box((-20.0, 0.0, 0.0), (-0.06, 10.0, 2000.0), subdiv=6)

    pm = GpuBvhPart.from_mesh("pm", vm @ R.T, tm, device="cuda:0")
    p_cl = GpuBvhPart.from_mesh("p_cl", vc @ R.T, tc, device="cuda:0")
    p_hg200 = GpuBvhPart.from_mesh("p_hg200", vh200 @ R.T, th200, device="cuda:0")
    p_hg060 = GpuBvhPart.from_mesh("p_hg060", vh060 @ R.T, th060, device="cuda:0")

    r_only_hg = check_removable_gpu({"p_hg": p_hg200, "pm": pm}, "pm", (0, 0, 1), placed=["p_hg"], travel_mm=2100.0, device="cuda:0")
    assert r_only_hg.passed
    assert r_only_hg.min_gap_mm == pytest.approx(0.200, abs=1e-4)

    for label, p_hg in (("200um", p_hg200), ("60um", p_hg060)):
        r_both = check_removable_gpu(
            {"p_cl": p_cl, "p_hg": p_hg, "pm": pm},
            "pm",
            (0, 0, 1),
            placed=["p_cl", "p_hg"],
            travel_mm=2100.0,
            device="cuda:0",
        )
        r_seq = check_assembly_sequence_gpu(
            {"p_cl": p_cl, "p_hg": p_hg, "pm": pm},
            [SequenceStepSpec(parts=("pm",), direction=(0.0, 0.0, -1.0), travel_mm=2100.0)],
            device="cuda:0",
        )
        assert r_both.passed and r_seq.passed, label
        assert r_both.min_gap_mm == pytest.approx(0.050, abs=1e-4), label
        assert r_seq.min_gap_mm == pytest.approx(0.050, abs=1e-4), label

    # Single huge diag=5000 mm CAD pair at exact 0.040 mm gap (must NOT clamp to 0.001 mm)
    v1, t1 = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 5000.0), subdiv=6)
    v2, t2 = _make_box((10.04, 0.0, 0.0), (20.0, 10.0, 5000.0), subdiv=6)
    p_m5k = GpuBvhPart.from_mesh("m5k", v1 @ R.T, t1, device="cuda:0")
    p_h5k = GpuBvhPart.from_mesh("h5k", v2 @ R.T, t2, device="cuda:0")

    r_5k = check_removable_gpu({"h": p_h5k, "m": p_m5k}, "m", (0, 0, 1), placed=["h"], travel_mm=5100.0, device="cuda:0")
    assert r_5k.passed
    assert r_5k.min_gap_mm == pytest.approx(0.040, abs=1e-4)

    r_5k_pass = check_removable_gpu(
        {"h": p_h5k, "m": p_m5k}, "m", (0, 0, 1), placed=["h"], travel_mm=5100.0, min_clearance_mm=0.0398, device="cuda:0"
    )
    r_5k_fail = check_removable_gpu(
        {"h": p_h5k, "m": p_m5k}, "m", (0, 0, 1), placed=["h"], travel_mm=5100.0, min_clearance_mm=0.0402, device="cuda:0"
    )
    assert r_5k_pass.passed
    assert not r_5k_fail.passed


# ---------------------------------------------------------------------------
# seating-approach boundary seed must not prematurely skip siblings
# ---------------------------------------------------------------------------
@CUDA_ONLY
def test_swept_seating_approach_boundary_does_not_skip_sibling() -> None:
    # 1. Exact boundary test on _run_batched_swept_pairs_gpu:
    #    stop_mm=0.10, resolution_mm=0.09 -> thresh=0.10, stop+res=0.19.
    #    Task 0 ("seat") has t_enter_mm=0.19 exactly and d(0.19)=0.100000 < pass_margin (0.10+1e-12):
    #    Wave 1 flags known_blocked[0]=True at lo=0.19, then Stage 3 converts task 0 to "clear".
    #    Task 1 ("lip") has t_enter_mm=0.18 < 0.19 and solidly overlaps pm:
    #    task 0 MUST NOT set step_has_blocked/step_block_lo=0.19 and skip task 1!
    vm, tm = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), subdiv=5)
    v_seat, t_seat = _make_box((10.0, 0.0, -5.0), (12.0, 10.0, 0.09), subdiv=5)
    v_lip, t_lip = _make_box((2.0, 2.0, 0.02), (8.0, 8.0, 0.15), subdiv=5)

    pm = GpuBvhPart.from_mesh("pm", vm, tm, device="cuda:0")
    p_seat = GpuBvhPart.from_mesh("seat", v_seat, t_seat, device="cuda:0")
    p_lip = GpuBvhPart.from_mesh("lip", v_lip, t_lip, device="cuda:0")

    u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tasks = [
        _SweptPairTask(
            step_idx=0,
            order_rank=0,
            moving_part=pm,
            placed_part=p_seat,
            placed_name="seat",
            outward=u,
            e1=e1,
            e2=e2,
            t_enter_mm=0.19,
            stop_mm=0.10,
            resolution_mm=0.09,
            max_evaluations=1000,
        ),
        _SweptPairTask(
            step_idx=0,
            order_rank=1,
            moving_part=pm,
            placed_part=p_lip,
            placed_name="lip",
            outward=u,
            e1=e1,
            e2=e2,
            t_enter_mm=0.18,
            stop_mm=0.10,
            resolution_mm=0.09,
            max_evaluations=1000,
        ),
    ]
    outs = _run_batched_swept_pairs_gpu(tasks, "cuda:0")
    assert outs[0][0] == "clear"
    assert outs[1][0] == "stopped"

    # 2. End-to-end check_removable_gpu with a clearing side wall (0.15 mm > 0.10 mm) alongside overlapping lip
    v_seat2, t_seat2 = _make_box((10.15, 0.0, -5.0), (12.15, 10.0, 0.05), subdiv=5)
    p_seat2 = GpuBvhPart.from_mesh("seat2", v_seat2, t_seat2, device="cuda:0")
    r_seat_only = check_removable_gpu(
        {"seat2": p_seat2, "pm": pm},
        "pm",
        (0, 0, 1),
        placed=["seat2"],
        travel_mm=50.0,
        min_clearance_mm=0.10,
        device="cuda:0",
    )
    assert r_seat_only.passed

    r_both = check_removable_gpu(
        {"seat2": p_seat2, "lip": p_lip, "pm": pm},
        "pm",
        (0, 0, 1),
        placed=["seat2", "lip"],
        travel_mm=50.0,
        min_clearance_mm=0.10,
        device="cuda:0",
    )
    assert not r_both.passed
    assert r_both.blocked_by == "lip"
