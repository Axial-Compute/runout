"""Regression tests for batched vectorized broadphase, concentric-shell unbounded exactness,
and GPU-native Hilbert cluster building in runout.
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
    warp_available,
)


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device required")
DEVICES = ["numpy", "cuda:0"] if HAS_CUDA else ["numpy"]


def _mf_to_part(name: str, mf: manifold3d.Manifold, *, device: str) -> GpuBvhPart:
    m = mf.to_mesh()
    return GpuBvhPart.from_mesh(
        name,
        np.ascontiguousarray(m.vert_properties[:, :3], dtype=np.float64),
        np.ascontiguousarray(m.tri_verts, dtype=np.int32),
        device=device,
    )


def _hollow_cyl(r_out: float, r_in: float, height: float, segs: int = 96) -> manifold3d.Manifold:
    return (
        manifold3d.Manifold.cylinder(height, r_out, r_out, circular_segments=segs, center=True)
        - manifold3d.Manifold.cylinder(height + 2.0, r_in, r_in, circular_segments=segs, center=True)
    )


def _rot_z_4x4(angle_rad: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = (tx, ty, tz)
    return T


@pytest.mark.parametrize("dev", DEVICES)
def test_concentric_shells_containment_and_penetration_exact_parity(dev: str) -> None:
    """Exact (<1e-7 mm) parity between pair_distance_batch_gpu(max_dist=None) and pair_distance_gpu
    across concentric hollow shells, close gaps, touching, shallow/deep penetration, skewed edges,
    interior face piercing, and deep full containment.
    """
    # Concentric coaxial hollow cylinders (aabb_gap == 0, large surface gaps 10 mm and 25 mm)
    outer_shell = _mf_to_part("outer_shell", _hollow_cyl(55.0, 45.0, 40.0, segs=96), device=dev)
    mid_shell = _mf_to_part("mid_shell", _hollow_cyl(35.0, 30.0, 30.0, segs=96), device=dev)
    inner_core = _mf_to_part(
        "inner_core",
        manifold3d.Manifold.cylinder(20.0, 10.0, 10.0, circular_segments=64, center=True),
        device=dev,
    )
    # Close coaxial sleeve (+0.030 mm radial gap) -> exercises Bucket 2 masked BVH on close shells
    close_outer = _mf_to_part("close_outer", _hollow_cyl(25.0, 20.030, 20.0, segs=96), device=dev)
    close_inner = _mf_to_part("close_inner", _hollow_cyl(20.000, 15.0, 20.0, segs=96), device=dev)

    # Flush touching boxes
    box_a = _mf_to_part("box_a", manifold3d.Manifold.cube([10.0, 10.0, 10.0]), device=dev)
    box_flush = _mf_to_part(
        "box_flush", manifold3d.Manifold.cube([10.0, 10.0, 10.0]).translate([10.0, 0.0, 0.0]), device=dev
    )
    # Shallow 25 um penetration
    box_pen25um = _mf_to_part(
        "box_pen25um", manifold3d.Manifold.cube([10.0, 10.0, 10.0]).translate([9.975, 0.0, 0.0]), device=dev
    )
    # Deep partial penetration (3.5 mm)
    box_deep = _mf_to_part(
        "box_deep", manifold3d.Manifold.cube([10.0, 2.0, 2.0]).translate([6.5, 4.0, 4.0]), device=dev
    )

    # Deep full containment: solid sphere R=5 completely inside solid sphere R=20 (surfaces 15 mm apart)
    solid_big = _mf_to_part("solid_big", manifold3d.Manifold.sphere(20.0, circular_segments=48), device=dev)
    solid_small = _mf_to_part("solid_small", manifold3d.Manifold.sphere(5.0, circular_segments=48), device=dev)
    # Hollow spherical cavity (NOT penetrating, surfaces 10 mm apart)
    hollow_sph = _mf_to_part(
        "hollow_sph",
        manifold3d.Manifold.sphere(20.0, circular_segments=48)
        - manifold3d.Manifold.sphere(15.0, circular_segments=48),
        device=dev,
    )

    # Skewed bars whose closest pair is strictly interior edge-to-edge (no vertex achieves minimum)
    rod_x = _mf_to_part(
        "rod_x",
        manifold3d.Manifold.cube([30.0, 2.0, 2.0], center=True).rotate([45.0, 0.0, 0.0]),
        device=dev,
    )
    rod_y = _mf_to_part(
        "rod_y",
        manifold3d.Manifold.cube([2.0, 30.0, 2.0], center=True)
        .rotate([0.0, 45.0, 0.0])
        .translate([0.0, 0.0, 3.0]),
        device=dev,
    )

    # Thin needle piercing right through the interior of a large flat plate (d == 0)
    plate = _mf_to_part("plate", manifold3d.Manifold.cube([40.0, 40.0, 0.5], center=True), device=dev)
    needle = _mf_to_part("needle", manifold3d.Manifold.cube([0.4, 0.4, 20.0], center=True), device=dev)

    labeled_pairs = [
        ("concentric_10mm", (outer_shell, mid_shell)),
        ("concentric_35mm", (outer_shell, inner_core)),
        ("concentric_20mm", (mid_shell, inner_core)),
        ("close_30um", (close_outer, close_inner)),
        ("flush_touch", (box_a, box_flush)),
        ("shallow_pen_25um", (box_a, box_pen25um)),
        ("deep_pen_3p5mm", (box_a, box_deep)),
        ("full_containment_15mm", (solid_small, solid_big)),
        ("hollow_sphere_10mm", (solid_small, hollow_sph)),
        ("skewed_edge_edge", (rod_x, rod_y)),
        ("needle_pierce_plate", (plate, needle)),
        ("offset_pen_25um", (close_inner, close_outer, (0.055, 0.0, 0.0))),
    ]
    pairs_in = [p for _, p in labeled_pairs]

    for md in (None, 1.0, 0.25):
        batch_res = pair_distance_batch_gpu(
            pairs_in, check_penetration=True, max_dist_mm=md, exact=True
        )
        assert len(batch_res) == len(labeled_pairs)
        for (label, entry), rb in zip(labeled_pairs, batch_res):
            off = entry[2] if len(entry) == 3 else (0.0, 0.0, 0.0)
            rs = pair_distance_gpu(
                entry[0], entry[1], offset_a_mm=off, check_penetration=True, max_dist_mm=md, exact=True
            )
            assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-7), (label, md)
            assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-6), (label, md)
            assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-6), (label, md)
            assert rb.is_penetrating is rs.is_penetrating, (label, md)
            assert rb.is_flush_contact is rs.is_flush_contact, (label, md)
            assert rb.has_strict_crossing is rs.has_strict_crossing, (label, md)

    # Explicit sign checks for full containment and shallow penetration
    res_unb = pair_distance_batch_gpu(pairs_in, check_penetration=True, max_dist_mm=None, exact=True)
    by_label = {lbl: r for (lbl, _), r in zip(labeled_pairs, res_unb)}
    assert by_label["shallow_pen_25um"].signed_clearance_mm == pytest.approx(-0.025, abs=1.0e-6)
    assert by_label["deep_pen_3p5mm"].signed_clearance_mm == pytest.approx(-3.5, abs=1.0e-5)
    assert by_label["full_containment_15mm"].signed_clearance_mm < -14.0
    assert by_label["full_containment_15mm"].is_penetrating
    assert by_label["hollow_sphere_10mm"].signed_clearance_mm > 9.5
    assert not by_label["hollow_sphere_10mm"].is_penetrating
    assert by_label["offset_pen_25um"].signed_clearance_mm == pytest.approx(-0.025, abs=2.0e-4)

    # max_dist_mm=0.0 on separated concentric hollow shells must NOT report false flush contact
    res_zero = pair_distance_batch_gpu(
        [(outer_shell, mid_shell), (box_a, box_flush), (box_a, box_pen25um)],
        check_penetration=True,
        max_dist_mm=0.0,
        exact=True,
    )
    assert not res_zero[0].is_flush_contact and not res_zero[0].is_penetrating
    assert res_zero[0].signed_clearance_mm > 0.0
    assert res_zero[1].is_flush_contact
    assert res_zero[2].is_penetrating and res_zero[2].signed_clearance_mm == pytest.approx(-0.025, abs=1.0e-6)


@CUDA_ONLY
def test_vectorized_broadphase_and_rigid_transform_updates() -> None:
    """Vectorized broadphase matches single-pair across mixed thresholds, offsets, duplicates,
    and in-place update_rigid_transform / set_transform / from_rigid_clone mutations.
    """
    base_cyl = _mf_to_part(
        "base_cyl",
        manifold3d.Manifold.cylinder(10.0, 5.0, 5.0, circular_segments=32, center=True),
        device="cuda:0",
    )
    # Build a 16-part grid (120 unique pairs) with mixed gaps from 0.05 mm to 80 mm
    parts: list[GpuBvhPart] = []
    for i in range(16):
        gx, gy = divmod(i, 4)
        p = GpuBvhPart.from_rigid_clone(base_cyl, name=f"cyl_{i}")
        p.set_transform(_rot_z_4x4(0.15 * i, tx=gx * 10.5, ty=gy * 10.5, tz=0.0))
        parts.append(p)

    # Mix 2-tuples, 3-tuples with offsets, and duplicate pairs
    pairs: list[tuple] = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if (i + j) % 11 == 0:
                pairs.append((parts[i], parts[j], (0.6, 0.0, 0.0)))
            else:
                pairs.append((parts[i], parts[j]))
    pairs.append((parts[0], parts[1]))  # duplicate pair

    for md in (None, 1.0, 0.25):
        got = pair_distance_batch_gpu(pairs, check_penetration=True, max_dist_mm=md, exact=True)
        assert len(got) == len(pairs)
        # Spot-check all close/active pairs + sample of culled pairs against single-pair
        for idx, entry in enumerate(pairs):
            if got[idx].min_distance_mm <= 2.0 or idx % 17 == 0:
                off = entry[2] if len(entry) == 3 else (0.0, 0.0, 0.0)
                ref = pair_distance_gpu(
                    entry[0], entry[1], offset_a_mm=off, check_penetration=True, max_dist_mm=md, exact=True
                )
                assert got[idx].signed_clearance_mm == pytest.approx(ref.signed_clearance_mm, abs=1.0e-6), (idx, md)
                assert got[idx].is_penetrating is ref.is_penetrating, (idx, md)

    # Move parts[1] in-place via update_rigid_transform into a 1.0 mm overlap with parts[0]
    parts[1].update_rigid_transform(base_cyl, _rot_z_4x4(0.5, tx=9.0, ty=0.0, tz=0.0))
    assert parts[1]._vert_max_edge_f32_cache is None
    after = pair_distance_batch_gpu([(parts[0], parts[1])], check_penetration=True, max_dist_mm=1.0, exact=True)[0]
    ref_after = pair_distance_gpu(parts[0], parts[1], check_penetration=True, max_dist_mm=1.0, exact=True)
    assert after.is_penetrating
    assert after.signed_clearance_mm == pytest.approx(ref_after.signed_clearance_mm, abs=1.0e-6)
    assert after.signed_clearance_mm == pytest.approx(-1.0, abs=0.05)


@CUDA_ONLY
def test_gpu_hilbert_cluster_build_parity_rigid_clone_and_far_apart_safety() -> None:
    """GPU-native 3D Hilbert tri & pen clusters match single-pose exactly, stay lazy on single-pose,
    invalidate on update_rigid_transform/from_rigid_clone, and handle far-apart unbounded poses safely.
    """
    pa = _mf_to_part(
        "gear_like_a",
        manifold3d.Manifold.cylinder(12.0, 15.0, 15.0, circular_segments=96, center=True),
        device="cuda:0",
    )
    pb = _mf_to_part(
        "gear_like_b",
        _hollow_cyl(25.0, 15.2, 12.0, segs=96),
        device="cuda:0",
    )

    # 1. Single-pose MUST NOT build clusters eagerly
    r_single = pair_distance_gpu(pa, pb, check_penetration=True, exact=True)
    assert pa._k4_tri_clusters_cache is None
    assert pa._k4_pen_clusters_cache is None
    assert pb._k4_tri_clusters_cache is None
    assert r_single.signed_clearance_mm > 0.15

    # 2. Multi-pose batch covering clear, close, shallow pen, and deep pen triggers GPU Hilbert cluster build
    shifts = [-0.5, -0.25, -0.05, 0.0, 0.10, 0.22, 0.30, 5.0]
    Ts = np.stack([_rot_z_4x4(0.2 * i, tx=s) for i, s in enumerate(shifts)], axis=0)
    batch_res = pair_distance_poses_gpu(pa, pb, Ts, check_penetration=True, exact=True)
    assert pa._k4_tri_clusters_cache is not None
    assert pa._k4_pen_clusters_cache is not None
    for i, rb in enumerate(batch_res):
        rs = pair_distance_gpu(pa, pb, transform_a=Ts[i], check_penetration=True, exact=True)
        assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-6), i
        assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-5), i
        assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-5), i
        assert rb.is_penetrating is rs.is_penetrating, i

    # 3. Rigid clone & update_rigid_transform cleanly reset cluster caches and remain exact
    clone_a = GpuBvhPart.from_rigid_clone(pa, name="gear_clone_a")
    assert clone_a._k4_tri_clusters_cache is None
    assert clone_a._k4_pen_clusters_cache is None
    clone_a.update_rigid_transform(pa, _rot_z_4x4(0.3, tx=0.25))
    assert clone_a._k4_tri_clusters_cache is None
    Ts_id = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    clone_res = pair_distance_poses_gpu(clone_a, pb, Ts_id, check_penetration=True, exact=True)
    ref_clone = pair_distance_gpu(clone_a, pb, check_penetration=True, exact=True)
    assert clone_res[0].signed_clearance_mm == pytest.approx(ref_clone.signed_clearance_mm, abs=1.0e-5)
    assert clone_res[0].is_penetrating

    # 4. Far-apart unbounded poses (max_dist_mm=None) never overflow int32 pair counters
    Ts_far = np.broadcast_to(np.eye(4, dtype=np.float64), (64, 4, 4)).copy()
    Ts_far[:, 0, 3] = 500.0 + np.linspace(0.0, 20.0, 64)
    far_res = pair_distance_poses_gpu(pa, pb, Ts_far, max_dist_mm=None, check_penetration=True, exact=True)
    assert len(far_res) == 64
    for i, r in enumerate(far_res):
        expected = 500.0 + float(np.linspace(0.0, 20.0, 64)[i]) - 15.0 - 25.0
        assert r.signed_clearance_mm == pytest.approx(expected, abs=1.0e-2)
        assert not r.is_penetrating


def test_warp_cpu_device_batch_and_hilbert_fallback() -> None:
    """Verify non-CUDA Warp CPU device executes both mega-batched distance and NumPy Hilbert fallback."""
    if not warp_available():
        pytest.skip("Warp not available")
    pa = _mf_to_part("cpu_a", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device="cpu")
    pb = _mf_to_part("cpu_b", _hollow_cyl(15.0, 10.0, 12.0, segs=32), device="cpu")

    rb = pair_distance_batch_gpu([(pa, pb)], check_penetration=True, max_dist_mm=None, exact=True)[0]
    rs = pair_distance_gpu(pa, pb, check_penetration=True, max_dist_mm=None, exact=True)
    assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-6)

    Ts = np.stack([_rot_z_4x4(0.1 * i, tx=0.5 * i) for i in range(6)], axis=0)
    res_p = pair_distance_poses_gpu(pa, pb, Ts, check_penetration=True, exact=True)
    assert pa._k4_tri_clusters_cache is not None
    for i, rp in enumerate(res_p):
        rs_i = pair_distance_gpu(pa, pb, transform_a=Ts[i], check_penetration=True, exact=True)
        assert rp.signed_clearance_mm == pytest.approx(rs_i.signed_clearance_mm, abs=1.0e-5)
