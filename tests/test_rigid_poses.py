"""Tests for zero-refit rigid-transform GPU/CPU queries & batched `pair_distance_poses_gpu`."""
from __future__ import annotations

import math

import manifold3d
import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    pair_distance_gpu,
    pair_distance_poses_batch_gpu,
    pair_distance_poses_gpu,
    warp_available,
)


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
DEVICES = ["numpy", "cuda:0"] if HAS_CUDA else ["numpy"]


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float, t: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _mf_part(name: str, mf: manifold3d.Manifold, *, device: str, T: np.ndarray | None = None) -> GpuBvhPart:
    md = mf.to_mesh()
    return GpuBvhPart.from_mesh(
        name,
        np.ascontiguousarray(md.vert_properties[:, :3], dtype=np.float64),
        np.ascontiguousarray(md.tri_verts, dtype=np.int32),
        transform_4x4=T,
        device=device,
    )


@pytest.mark.parametrize("dev", DEVICES)
def test_rigid_transform_parity_vs_transformed_part_all_regimes(dev: str) -> None:
    box_a_mf = manifold3d.Manifold.cube([10.0, 8.0, 6.0], center=True)
    cyl_b_mf = manifold3d.Manifold.cylinder(12.0, 5.0, 5.0, circular_segments=48, center=True)
    part_a = _mf_part("box_a", box_a_mf, device=dev)
    part_b = _mf_part("cyl_b", cyl_b_mf, device=dev)

    # Separated, flush, shallow 30 um clash, deep tilted clash, nested, x=1000mm offset, and dual-moving
    cases = [
        ("separated_tilted", _rot_xyz(23.0, -37.0, 51.0, (14.5, 2.0, -1.0)), _rot_xyz(-15.0, 40.0, 10.0, (0.0, 0.0, 0.0))),
        ("flush_contact", _rot_xyz(0.0, 0.0, 0.0, (10.0, 0.0, 0.0)), _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 0.0))),
        ("pen_30um", _rot_xyz(0.0, 0.0, 0.0, (9.97, 0.0, 0.0)), _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 0.0))),
        ("deep_tilted_clash", _rot_xyz(35.0, 20.0, -45.0, (4.2, -1.5, 1.0)), _rot_xyz(-10.0, 25.0, 30.0, (0.5, 0.3, -0.2))),
        ("x1000_pen_20um", _rot_xyz(0.0, 0.0, 0.0, (1009.98, 0.0, 0.0)), _rot_xyz(0.0, 0.0, 0.0, (1000.0, 0.0, 0.0))),
        ("x1000_sep_tilted", _rot_xyz(17.0, 42.0, -63.0, (1016.0, -4.0, 3.0)), _rot_xyz(-28.0, 12.0, 77.0, (1000.0, 0.0, 0.0))),
    ]

    # Also verify part_a larger than part_b (exercises qa/qb swap!)
    for label, Ta, Tb in cases:
        pa_baked = _mf_part("a_baked", box_a_mf, device=dev, T=Ta)
        pb_baked = _mf_part("b_baked", cyl_b_mf, device=dev, T=Tb)
        ref = pair_distance_gpu(pa_baked, pb_baked, check_penetration=True, exact=True, compute_overlap_volume=True)

        got_ab = pair_distance_gpu(
            part_a, part_b, transform_a=Ta, transform_b=Tb, check_penetration=True, exact=True, compute_overlap_volume=True
        )
        got_ba = pair_distance_gpu(
            part_b, part_a, transform_a=Tb, transform_b=Ta, check_penetration=True, exact=True, compute_overlap_volume=True
        )

        for got in (got_ab, got_ba):
            assert got.min_distance_mm == pytest.approx(ref.min_distance_mm, abs=1.0e-7), label
            assert got.max_penetration_mm == pytest.approx(ref.max_penetration_mm, abs=1.0e-5), label
            assert got.signed_clearance_mm == pytest.approx(ref.signed_clearance_mm, abs=1.0e-5), label
            assert got.is_penetrating is ref.is_penetrating, label
            assert got.is_flush_contact is ref.is_flush_contact, label
            assert got.overlap_mm3 == pytest.approx(ref.overlap_mm3, rel=1.0e-3, abs=1.0e-5), label


@pytest.mark.parametrize("dev", DEVICES)
def test_rigid_nested_and_crossed_bars_and_hollow_cavity(dev: str) -> None:
    # Nested containment under rotation
    big = _mf_part("big", manifold3d.Manifold.cube([20.0, 20.0, 20.0], center=True), device=dev)
    small = _mf_part("small", manifold3d.Manifold.cube([6.0, 6.0, 6.0], center=True), device=dev)
    T_rot = _rot_xyz(25.0, 35.0, 45.0, (1.0, -1.0, 0.5))
    r_nest = pair_distance_gpu(small, big, transform_a=T_rot, check_penetration=True, exact=True)
    assert r_nest.is_penetrating is True
    assert r_nest.max_penetration_mm > 3.0

    # Hollow shell cavity: small cube strictly inside AIR cavity must NOT penetrate!
    hollow = _mf_part(
        "hollow",
        manifold3d.Manifold.cube([30.0, 30.0, 30.0], center=True)
        - manifold3d.Manifold.cube([20.0, 20.0, 20.0], center=True),
        device=dev,
    )
    r_cav = pair_distance_gpu(small, hollow, transform_a=T_rot, check_penetration=True, exact=True)
    assert r_cav.is_penetrating is False
    assert r_cav.min_distance_mm > 2.0

    # Crossed bars (zero vertex penetration, strict transverse edge crossing!)
    bar_x = _mf_part("bar_x", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    bar_y = _mf_part("bar_y", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    T_90 = _rot_xyz(0.0, 0.0, 90.0, (0.0, 0.0, 0.0))
    r_cross = pair_distance_gpu(bar_x, bar_y, transform_a=T_90, check_penetration=True, exact=True)
    assert r_cross.min_distance_mm == pytest.approx(0.0, abs=1.0e-9)
    assert r_cross.has_strict_crossing is True
    assert r_cross.is_penetrating is True


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_poses_gpu_parity_and_edge_cases(dev: str) -> None:
    part_a = _mf_part("a", manifold3d.Manifold.cylinder(10.0, 4.0, 4.0, circular_segments=32, center=True), device=dev)
    part_b = _mf_part("b", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device=dev)

    assert pair_distance_poses_gpu(part_a, part_b, []) == []

    Ts_a = [
        _rot_xyz(0.0, 0.0, 0.0, (25.0, 0.0, 0.0)),   # far separated (16 mm)
        _rot_xyz(15.0, 20.0, 30.0, (11.0, 0.0, 0.0)), # near separated
        _rot_xyz(0.0, 0.0, 0.0, (9.0, 0.0, 0.0)),     # flush (4 + 5 = 9)
        _rot_xyz(0.0, 0.0, 0.0, (8.95, 0.0, 0.0)),    # 50 um clash
        _rot_xyz(45.0, -30.0, 60.0, (2.0, 1.0, 0.0)), # deep clash
        _rot_xyz(10.0, 20.0, 30.0, (0.0, 0.0, 0.0)),  # nested/deep
    ]
    Ts_b = [_rot_xyz(-5.0 * i, 10.0 * i, 15.0 * i, (0.2 * i, -0.1 * i, 0.0)) for i in range(len(Ts_a))]

    for max_d in (None, 5.0):
        for exact_flag in (True, False):
            batch_res = pair_distance_poses_gpu(
                part_a,
                part_b,
                Ts_a,
                transforms_b=Ts_b,
                max_dist_mm=max_d,
                exact=exact_flag,
                check_penetration=True,
                compute_overlap_volume=exact_flag,
            )
            assert len(batch_res) == len(Ts_a)
            for idx, (Ta, Tb, rb) in enumerate(zip(Ts_a, Ts_b, batch_res)):
                rs = pair_distance_gpu(
                    part_a,
                    part_b,
                    transform_a=Ta,
                    transform_b=Tb,
                    max_dist_mm=max_d,
                    exact=exact_flag,
                    check_penetration=True,
                    compute_overlap_volume=exact_flag,
                )
                assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-7), (max_d, exact_flag, idx)
                assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-5), (max_d, exact_flag, idx)
                assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-5), (max_d, exact_flag, idx)
                assert rb.has_strict_crossing is rs.has_strict_crossing, (max_d, exact_flag, idx)
                if exact_flag:
                    assert rb.overlap_mm3 == pytest.approx(rs.overlap_mm3, rel=1.0e-3, abs=1.0e-5), (max_d, idx)

    # Validation checks: mirrored (det < 0) and scaled transforms must raise ValueError
    T_mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="proper"):
        pair_distance_gpu(part_a, part_b, transform_a=T_mirror)
    T_scale = np.diag([2.0, 2.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="orthonormal"):
        pair_distance_poses_gpu(part_a, part_b, [T_scale])


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_poses_batch_gpu_parity_all_regimes(dev: str) -> None:
    cyl = _mf_part("cyl", manifold3d.Manifold.cylinder(10.0, 4.0, 4.0, circular_segments=40, center=True), device=dev)
    box = _mf_part("box", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device=dev)
    big = _mf_part("big", manifold3d.Manifold.cube([24.0, 24.0, 24.0], center=True), device=dev)
    small = _mf_part("small", manifold3d.Manifold.cube([6.0, 6.0, 6.0], center=True), device=dev)
    hollow = _mf_part(
        "hollow",
        manifold3d.Manifold.cube([30.0, 30.0, 30.0], center=True)
        - manifold3d.Manifold.cube([20.0, 20.0, 20.0], center=True),
        device=dev,
    )
    bar_x = _mf_part("bar_x", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    bar_y = _mf_part("bar_y", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    open_quad = GpuBvhPart.from_mesh(
        "open_quad",
        np.array([[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]], dtype=np.float64),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        device=dev,
    )

    assert pair_distance_poses_batch_gpu([]) == []
    assert pair_distance_poses_batch_gpu([], return_arrays=True) == []

    T_cyl_box = np.stack([
        _rot_xyz(0.0, 0.0, 0.0, (25.0, 0.0, 0.0)),    # far separated
        _rot_xyz(25.0, 15.0, -20.0, (10.5, 0.0, 0.0)), # near separated (OBBs overlap, meshes separated!)
        _rot_xyz(0.0, 0.0, 0.0, (9.0, 0.0, 0.0)),      # flush
        _rot_xyz(0.0, 0.0, 0.0, (8.975, 0.0, 0.0)),    # 25 um clash
        _rot_xyz(40.0, -25.0, 55.0, (2.5, 1.0, -0.5)), # deep clash
    ])
    T_nest = np.stack([
        _rot_xyz(25.0, 35.0, 45.0, (1.0, -1.0, 0.5)),  # nested inside big OR inside hollow air cavity
        _rot_xyz(0.0, 0.0, 0.0, (30.0, 0.0, 0.0)),     # far outside
    ])
    T_bars = np.stack([
        _rot_xyz(0.0, 0.0, 90.0, (0.0, 0.0, 0.0)),     # crossed bars (strict transverse edge crossing!)
        _rot_xyz(0.0, 0.0, 90.0, (0.0, 0.0, 5.0)),     # separated above
    ])
    T_dual_b = np.stack([_rot_xyz(-5.0 * i, 8.0 * i, 12.0 * i, (0.2 * i, -0.1 * i, 0.0)) for i in range(len(T_cyl_box))])
    T_open = np.stack([
        _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),      # cuts through box
        _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 12.0)),     # separated above box
    ])
    T_empty = np.empty((0, 4, 4), dtype=np.float64)

    items = [
        (cyl, box, T_cyl_box),               # qa/qb swap (cyl has more tris than box!)
        (box, cyl, T_cyl_box, T_dual_b),     # dual-moving transforms_b != None
        (small, big, T_nest),                # nested containment (Wave-B -> exact depth)
        (small, hollow, T_nest),             # hollow cavity air (Wave-B -> zero penetration!)
        (bar_x, bar_y, T_bars),              # strict transverse edge crossing
        (open_quad, box, T_open),            # non-watertight open mesh
        (small, box, T_empty),               # 0-pose item
    ]

    for max_d in (0.0, 0.1):
        refs = [
            pair_distance_poses_gpu(
                it[0],
                it[1],
                it[2],
                transforms_b=it[3] if len(it) >= 4 else None,
                max_dist_mm=max_d,
                exact=True,
                check_penetration=True,
                compute_overlap_volume=(max_d == 0.0),
            )
            for it in items
        ]
        got_objs = pair_distance_poses_batch_gpu(
            items,
            max_dist_mm=max_d,
            exact=True,
            check_penetration=True,
            compute_overlap_volume=(max_d == 0.0),
            return_arrays=False,
        )
        got_arrs = pair_distance_poses_batch_gpu(
            items,
            max_dist_mm=max_d,
            exact=True,
            check_penetration=True,
            return_arrays=True,
        )
        assert len(got_objs) == len(items)
        assert len(got_arrs) == len(items)

        for i_idx, (ref_l, obj_l, arr_t) in enumerate(zip(refs, got_objs, got_arrs)):
            d_a, mp_a, sg_a, hc_a = arr_t
            assert len(obj_l) == len(ref_l) == int(d_a.size)
            for p_idx, (rr, oo) in enumerate(zip(ref_l, obj_l)):
                assert oo.min_distance_mm == pytest.approx(rr.min_distance_mm, abs=1.0e-7), (max_d, i_idx, p_idx)
                assert oo.max_penetration_mm == pytest.approx(rr.max_penetration_mm, abs=1.0e-5), (max_d, i_idx, p_idx)
                assert oo.signed_clearance_mm == pytest.approx(rr.signed_clearance_mm, abs=1.0e-5), (max_d, i_idx, p_idx)
                assert oo.has_strict_crossing is rr.has_strict_crossing, (max_d, i_idx, p_idx)
                if max_d == 0.0:
                    assert oo.overlap_mm3 == pytest.approx(rr.overlap_mm3, rel=1.0e-3, abs=1.0e-5, nan_ok=True), (i_idx, p_idx)
                assert float(d_a[p_idx]) == pytest.approx(rr.min_distance_mm, abs=1.0e-7), (max_d, i_idx, p_idx)
                assert float(mp_a[p_idx]) == pytest.approx(rr.max_penetration_mm, abs=1.0e-5), (max_d, i_idx, p_idx)
                assert float(sg_a[p_idx]) == pytest.approx(rr.signed_clearance_mm, abs=1.0e-5), (max_d, i_idx, p_idx)
                assert bool(hc_a[p_idx]) is rr.has_strict_crossing, (max_d, i_idx, p_idx)

    # Sanity-check specific semantic outcomes (nested, hollow cavity, crossed bars)
    assert got_objs[2][0].is_penetrating is True and got_objs[2][0].max_penetration_mm > 3.0
    assert got_objs[3][0].is_penetrating is False
    assert got_objs[4][0].has_strict_crossing is True and got_objs[4][0].is_penetrating is True
