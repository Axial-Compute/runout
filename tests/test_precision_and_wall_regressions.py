"""Permanent regression tests for high-precision geometry, swept certification, coaxiality, and wall thickness."""
from __future__ import annotations

import concurrent.futures
import itertools
import math
from threading import Barrier

import numpy as np
import pytest

from runout import (
    CoaxialBoreSpec,
    GpuBvhPart,
    KeepOutSpec,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
)
from runout.mesh_utils import _manifold3d_available, _orthonormal_basis_from_z
from runout.runtime import warp_available
from runout.swept import (
    _analyze_continuous_sliding_events_cpu,
    _find_continuous_sliding_events_cpu,
)

DEVICES = ["cpu", "numpy"] if warp_available() else ["numpy"]
HAS_M3D = _manifold3d_available()


#
# Pure-NumPy geometry helpers
#


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tx(R: np.ndarray | None = None, t: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    if reverse:
        tris = np.ascontiguousarray(tris[:, ::-1], dtype=np.int32)
    return verts, tris


def _combine_meshes(
    *meshes: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    vs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    offset = 0
    for v, t in meshes:
        va = np.asarray(v, dtype=np.float64)
        ta = np.asarray(t, dtype=np.int32)
        vs.append(va)
        ts.append(ta + offset)
        offset += va.shape[0]
    return np.vstack(vs), np.vstack(ts)


def _part_box(
    device: str,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    name: str = "box",
    transform_4x4: np.ndarray | None = None,
    max_bvh_edge_mm: float | None = None,
    ensure_outward: bool = True,
    reverse: bool = False,
) -> GpuBvhPart:
    v, t = _box_mesh(lo, hi, reverse=reverse)
    return GpuBvhPart.from_mesh(
        name,
        v,
        t,
        transform_4x4=transform_4x4,
        device=device,
        max_bvh_edge_mm=max_bvh_edge_mm,
        ensure_outward=ensure_outward,
    )


def _part_from_manifold(
    device: str,
    solid,
    *,
    name: str = "solid",
    transform_4x4: np.ndarray | None = None,
    max_bvh_edge_mm: float | None = None,
) -> GpuBvhPart:
    m64 = solid.to_mesh64()
    v = np.ascontiguousarray(m64.vert_properties[:, :3], dtype=np.float64)
    t = np.ascontiguousarray(m64.tri_verts, dtype=np.int32)
    return GpuBvhPart.from_mesh(
        name,
        v,
        t,
        transform_4x4=transform_4x4,
        device=device,
        max_bvh_edge_mm=max_bvh_edge_mm,
    )


#
# Rotated shallow interference escalation (assembly & keep-out)
#


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for boolean overlap volume")
@pytest.mark.parametrize("device", DEVICES)
def test_rotated_shallow_interference_assembly_and_keepout(device: str) -> None:
    T = _tx(_rot_z(31.0))

    # 31 deg rotated 10,000 mm boxes with 1e-8 mm local X overlap -> ~1.0 mm^3 interference
    a = _part_box(device, (0.0, 0.0, 0.0), (10.0, 1.0e4, 1.0e4), transform_4x4=T, max_bvh_edge_mm=1.0e9)
    b = _part_box(device, (10.0 - 1.0e-8, 0.0, 0.0), (20.0, 1.0e4, 1.0e4), transform_4x4=T, max_bvh_edge_mm=1.0e9)

    r_asm = check_assembly_geometry_gpu({"a": a, "b": b})
    assert not r_asm.passed
    p = r_asm.pairs[0]
    assert not p.passed
    assert p.decided_by.endswith("+manifold3d")
    assert p.overlap_mm3 is not None and p.overlap_mm3 > 0.5

    # Keep-out with rotated shallow face overlap (large world AABB overlap, 1e-8 mm local depth)
    a_ko = _part_box(device, (0.0, -5.0e3, -5.0e3), (10.0, 5.0e3, 5.0e3), transform_4x4=T, max_bvh_edge_mm=1.0e9)
    axis_rot = tuple(T[:3, 0].tolist())
    ko = KeepOutSpec(
        name="ko_rot",
        kind="cylinder",
        origin_mm=(0.0, 0.0, 0.0),
        axis=axis_rot,
        radius_mm=5.0e3,
        z_min_mm=10.0 - 1.0e-8,
        z_max_mm=20.0,
        min_clearance_mm=0.0,
    )
    r_ko = check_assembly_geometry_gpu({"a": a_ko}, keep_outs=[ko])
    assert not r_ko.passed
    assert not r_ko.keepout_clearances[0].passed
    assert r_ko.keepout_clearances[0].overlap_mm3 > 0.5

    # Genuinely flush rotated 10,000 mm boxes must still PASS cleanly
    b_flush = _part_box(device, (10.0, 0.0, 0.0), (20.0, 1.0e4, 1.0e4), transform_4x4=T, max_bvh_edge_mm=1.0e9)
    r_flush = check_assembly_geometry_gpu({"a": a, "b": b_flush})
    assert r_flush.passed


#
# Tapered flange & interior-peak sliding-lip tunneling prevention
#


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for CSG sliding fixtures")
@pytest.mark.parametrize("device", DEVICES)
def test_tapered_flange_and_interior_peak_sliding_lips(device: str) -> None:
    import manifold3d as mf

    cube = mf.Manifold.cube
    pyr = (
        mf.Manifold.hull_points([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 0.18]])
        + cube((0.2, 0.2, 7.83)).translate((-0.1, -0.1, -7.82))
    )
    sleeve = cube((4, 4, 5)).translate((-2, -2, 0)) - cube((2, 2, 7)).translate((-1, -1, -1))

    def _ring(z: float, th: float, bore: float):
        return cube((4, 4, th)).translate((-2, -2, z)) - cube((bore, bore, th + 2.0)).translate(
            (-bore / 2.0, -bore / 2.0, z - 1.0)
        )

    # 1. Exact lip10.py tapered flange across scales [0.18, 0.185, 0.19]
    z_lip = 2.375
    guide_10 = sleeve + _ring(z_lip, 0.01, 0.7)
    u_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1_z, e2_z, _ = _orthonormal_basis_from_z(u_z)
    for scale in (0.18, 0.185, 0.19):
        a = _part_from_manifold(device, pyr.scale((scale, scale, 1.0)))
        b = _part_from_manifold(device, guide_10.scale((scale, scale, 1.0)))
        ev = _find_continuous_sliding_events_cpu([a], b, u_z, e1_z, e2_z, 15.0)
        peak_probe = max(overlap_volume_mm3(a, b, offset_a_mm=u_z * t) for t in ev)
        assert peak_probe > 0.001
        res = check_removable_gpu({"a": a, "b": b}, "a", u_z, sliding=["b"], travel_mm=15.0)
        assert not res.passed
        assert res.certified_travel_mm == 0.0

    # 2. Ultra-thin 0.00035 mm lip on oblique 37 deg axis + clear sleeve control
    T_obl = _tx(_rot_y(37.0), (7.0e3, 3.0e3, 8.0e3))
    u_obl = T_obl[:3, 2]
    m_obl = _part_from_manifold(device, pyr, transform_4x4=T_obl)
    g_obl = _part_from_manifold(device, sleeve + _ring(z_lip, 0.00035, 0.7), transform_4x4=T_obl)
    r_obl = check_removable_gpu({"m": m_obl, "g": g_obl}, "m", u_obl, sliding=["g"], travel_mm=15.0)
    assert not r_obl.passed
    assert r_obl.certified_travel_mm == 0.0

    shaft = cube((1, 1, 8)).translate((-0.5, -0.5, -7.98)) + cube((2, 2, 0.02)).translate((-1, -1, 0))
    m_clr = _part_from_manifold(device, shaft, transform_4x4=T_obl)
    g_clr = _part_from_manifold(device, sleeve, transform_4x4=T_obl)
    r_clr = check_removable_gpu({"m": m_clr, "g": g_clr}, "m", u_obl, sliding=["g"], travel_mm=15.0)
    assert r_clr.passed

    # 3. Smooth interior-peak diamond lip (peak between event endpoints) -> branch-and-bound certifies
    diamond = mf.Manifold.hull_points(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.15], [0.0, 1.0, 0.15], [-1.0, 0.0, 0.15], [0.0, -1.0, 0.15], [0.0, 0.0, 0.3]]
    ) + cube((0.2, 0.2, 6.0)).translate((-0.1, -0.1, -5.9))
    g_dia = sleeve + _ring(2.5, 0.01, 0.6)
    a_d = _part_from_manifold(device, diamond)
    b_d = _part_from_manifold(device, g_dia)
    r_dia_fail = check_removable_gpu({"a": a_d, "b": b_d}, "a", u_z, sliding=["b"], travel_mm=10.0)
    assert not r_dia_fail.passed
    assert r_dia_fail.certified_travel_mm == 0.0
    r_dia_pass = check_removable_gpu(
        {"a": a_d, "b": b_d}, "a", u_z, sliding=["b"], travel_mm=10.0, overlap_tol_mm3=0.05
    )
    assert r_dia_pass.passed


#
# Concurrent crease-angle wall-thickness scans
#


@pytest.mark.parametrize("device", DEVICES)
def test_concurrent_crease_angle_wall_scans(device: str) -> None:
    part = _part_box(device, (0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
    angles = (20.0, 130.0, 20.0, 130.0)

    def _sig(angle: float, min_wall: float) -> tuple[bool, int, int, float]:
        r = check_wall_thickness_gpu(part, crease_angle_deg=angle, min_wall_mm=min_wall, n_samples=1000)
        return (r.passed, r.n_valid_hits, r.n_violations, round(r.thinnest_measured_mm, 8))

    for min_wall in (1.5, 1.00001):
        ref = [_sig(a, min_wall) for a in angles]
        assert ref[0] != ref[1]  # 20 deg and 130 deg produce distinct crease behavior
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for _ in range(10):
                barrier = Barrier(4)

                def _worker(idx: int) -> tuple[bool, int, int, float]:
                    barrier.wait()
                    return _sig(angles[idx], min_wall)

                got = list(pool.map(_worker, range(4)))
                assert got == ref


#
# Offset & rotated nearly-parallel skew edges (106-bit DD FP64)
#


@pytest.mark.parametrize("device", DEVICES)
def test_offset_rotated_skew_edges_exact_fp64(device: str) -> None:
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    for L, h, d, ang in (
        (1.0e6, 1.0e-3, 1.0e-5, 37.0),
        (1.0e6, 1.0e-3, 1.0e-5, 61.0),
        (1.0e9, 3.0e-7, 2.0e-8, 37.0),
    ):
        R = _rot_z(ang)
        vA = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, 0.0, -L / 10.0]], dtype=np.float64) @ R.T
        vB = np.array(
            [[0.2 * L, -h, d], [1.2 * L, h, d], [0.2 * L, -h, d + L / 10.0]], dtype=np.float64
        ) @ R.T
        a = GpuBvhPart.from_mesh("a", vA, tris, device=device, max_bvh_edge_mm=1.0e18)
        b = GpuBvhPart.from_mesh("b", vB, tris, device=device, max_bvh_edge_mm=1.0e18)

        res = pair_distance_gpu(a, b)
        assert math.isclose(res.min_distance_mm, d, rel_tol=1.0e-5, abs_tol=1.0e-12)

        if L == 1.0e6 and ang == 37.0:
            asm = check_assembly_geometry_gpu({"a": a, "b": b}, min_clearance_mm=0.0003)
            assert not asm.passed
            assert math.isclose(asm.pairs[0].min_distance_mm, d, rel_tol=1.0e-5)


@pytest.mark.skipif(not warp_available(), reason="Warp required for device-function check")
def test_warp_device_seg_seg_f64_direct() -> None:
    import warp as wp
    from runout import kernels, kernels_swept

    def _pick(build, suffix: str):
        funcs = next(iter(build().values())).module.functions
        return next(v for k, v in funcs.items() if k.endswith("_" + suffix))

    d64 = _pick(kernels._get_warp_kernels, "seg_seg_dist_sq_f64")
    s64 = _pick(kernels_swept._get_swept_kernels, "seg_seg_dist_sq_f64")

    @wp.kernel
    def _probe_seg_f64(v: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
        out[0] = wp.sqrt(d64(v[0], v[1], v[2], v[3]))
        out[1] = wp.sqrt(s64(v[0], v[1], v[2], v[3]))

    for L, h, d, ang in ((1.0e4, 1.0e-5, 1.0e-5, 37.0), (1.0e6, 1.0e-3, 1.0e-5, 0.0), (1.0e6, 1.0e-3, 1.0e-5, 37.0)):
        R = _rot_z(ang)
        pts = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.2 * L, -h, d], [1.2 * L, h, d]], dtype=np.float64) @ R.T
        out = wp.zeros(2, dtype=wp.float64, device="cpu")
        wp.launch(_probe_seg_f64, 1, inputs=[wp.array(pts, dtype=wp.vec3d, device="cpu"), out], device="cpu")
        got = out.numpy()
        assert math.isclose(float(got[0]), d, rel_tol=1.0e-6)
        assert math.isclose(float(got[1]), d, rel_tol=1.0e-6)


#
# Large-scale Mesh64 tolerance interference & flush controls
#


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for boolean overlap volume")
@pytest.mark.parametrize("device", DEVICES)
def test_large_scale_mesh64_tolerance_interference_and_flush(device: str) -> None:
    # Anisotropic & translated large-scale boxes whose overlap depth < raw Mesh64 tolerance
    for width, depth, tx_off, expected_vol in (
        (1.0e5, 2.0e-8, 0.0, 200.0),
        (1.0e6, 5.0e-8, 0.0, 50000.0),
        (3.0e4, 3.0e-9, 0.0, 2.7),
        (1.0e4, 5.0e-5, 1.0e7, 5000.0),
    ):
        a = _part_box(device, (tx_off, 0.0, 0.0), (tx_off + 10.0, width, width), max_bvh_edge_mm=1.0e9)
        b = _part_box(device, (tx_off + 10.0 - depth, 0.0, 0.0), (tx_off + 20.0, width, width), max_bvh_edge_mm=1.0e9)
        vol = overlap_volume_mm3(a, b)
        assert math.isfinite(vol) and math.isclose(vol, expected_vol, rel_tol=0.05)
        asm = check_assembly_geometry_gpu({"a": a, "b": b})
        assert not asm.passed

    # Isotropic 1e5^3 cube with tiny overlap -> MUST fail (either positive volume or NaN fail-closed)
    for ang in (0.0, 31.0):
        T = _tx(_rot_z(ang))
        a_iso = _part_box(device, (0.0, 0.0, 0.0), (1.0e5, 1.0e5, 1.0e5), transform_4x4=T, max_bvh_edge_mm=1.0e9)
        b_iso = _part_box(
            device, (1.0e5 - 2.0e-8, 0.0, 0.0), (2.0e5, 1.0e5, 1.0e5), transform_4x4=T, max_bvh_edge_mm=1.0e9
        )
        assert not check_assembly_geometry_gpu({"a": a_iso, "b": b_iso}).passed

        # Flush control (exact 0 overlap) at 0 deg and 31 deg MUST pass
        b_flush = _part_box(device, (1.0e5, 0.0, 0.0), (2.0e5, 1.0e5, 1.0e5), transform_4x4=T, max_bvh_edge_mm=1.0e9)
        assert check_assembly_geometry_gpu({"a": a_iso, "b": b_flush}).passed


#
# Failed swept checks report certified_travel_mm == 0.0
#


@pytest.mark.parametrize("device", DEVICES)
def test_failed_swept_certified_travel_is_zero(device: str) -> None:
    a = _part_box(device, (0.0, 0.0, -0.02), (2.0, 2.0, 0.0))
    b = _part_box(device, (-1.0, -1.0, 0.5), (3.0, 3.0, 0.51))
    r_free = check_removable_gpu({"a": a, "b": b}, "a", (0.0, 0.0, 1.0), travel_mm=10.0, min_clearance_mm=1.0)
    assert not r_free.passed
    assert r_free.certified_travel_mm == 0.0

    # Also verify a blocked sliding guide reports certified_travel_mm == 0.0
    if HAS_M3D:
        r_slide = check_removable_gpu(
            {"a": a, "b": b}, "a", (0.0, 0.0, 1.0), sliding=["b"], travel_mm=10.0
        )
        assert not r_slide.passed
        assert r_slide.certified_travel_mm == 0.0


#
# FP32 swept lower-bound soundness (global_ub_f32 not corrupted)
#


@pytest.mark.skipif(not warp_available(), reason="Warp required for swept FP32/FP64 BVH check")
def test_swept_fp32_lower_bound_not_upper_bound() -> None:
    from runout.swept import _get_swept_state, _swept_interval_min_dist_gpu

    u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1, e2, _ = _orthonormal_basis_from_z(u)
    A = np.array([[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    B = np.array([[149.0, 5.0, 0.0], [249.0, 0.0, 0.0], [249.0, 1.0, 0.0]], dtype=np.float64)
    C = np.array([[39.0, -0.3, 2.1], [40.0, -0.3, 2.1], [39.0, -0.2, 2.1]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int32)

    a = GpuBvhPart.from_mesh("a", A, f, device="cpu", max_bvh_edge_mm=1.0e3)
    expected_B = 4.95 / math.sqrt(1.0025)
    for label, parts, exp in (
        ("B", [B], expected_B),
        ("C", [C], 2.0),
        ("BC", [B, C], 2.0),
        ("CB", [C, B], 2.0),
    ):
        v_b, t_b = _combine_meshes(*[(p, f) for p in parts])
        b = GpuBvhPart.from_mesh(label, v_b, t_b, device="cpu", max_bvh_edge_mm=1.0e3)
        d = _swept_interval_min_dist_gpu([a], b, u, e1, e2, 0.0, 0.1, 10.0, require_exact_gap=True)
        ub = float(_get_swept_state("cpu").global_ub_f32.numpy()[0])
        assert math.isclose(d, exp, rel_tol=1.0e-6), f"{label}: got {d}, expected {exp}"
        assert ub >= exp - 1.0e-4, f"{label}: global_ub_f32={ub} < true gap {exp}"


#
# 3D coaxiality axis offset & tilt on parallel tilted shafts/bores
#


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for cylindrical bore CSG")
@pytest.mark.parametrize("device", DEVICES)
def test_coaxiality_parallel_tilted_common_vs_offset(device: str) -> None:
    import manifold3d as mf

    R = _rot_y(5.0)
    expected_offset = float(np.linalg.norm(np.cross(R[:, 2], np.array([0.0, 0.0, 2.0]))))
    assert math.isclose(expected_offset, 2.0 * math.sin(math.radians(5.0)), rel_tol=1.0e-12)

    for mode, h, r0, r1, expect_pass in (
        ("short", 0.05, 0.2, 0.2, False),
        ("cone", 0.5, 0.18, 0.22, False),
        ("bore", 0.5, 0.2, 0.2, False),
        ("common-shaft", 0.5, 0.2, 0.2, True),
        ("common-bore", 0.5, 0.2, 0.2, True),
        ("offset-shaft", 0.5, 0.2, 0.2, False),
        ("offset-bore", 0.5, 0.2, 0.2, False),
    ):
        is_bore = mode.endswith("bore")
        common = mode.startswith(("common", "offset"))
        cyl = mf.Manifold.cylinder(h + 1.0 if is_bore else h, r0, r1, 32, True)
        if is_bore:
            cyl = mf.Manifold.cube((2.0, 2.0, h), True) - cyl

        a = _part_from_manifold(device, cyl, transform_4x4=_tx(R if common else np.eye(3)))
        center = tuple((R @ np.array([0.0, 0.0, 2.0])).tolist()) if mode.startswith("common") else (0.0, 0.0, 2.0)
        b = _part_from_manifold(device, cyl, transform_4x4=_tx(R, center))
        spec = CoaxialBoreSpec(
            name=mode,
            part_a="a",
            part_b="b",
            axis_origin_mm=(0.0, 0.0, 0.0),
            axis_dir=(0.0, 0.0, 1.0),
            z_span_a_mm=(-0.5, 0.5),
            z_span_b_mm=(1.5, 2.5),
            nominal_radius_mm=0.2,
            radial_search_tol_mm=0.4,
            is_bore_a=is_bore,
            is_bore_b=is_bore,
            max_tilt_deg=0.5,
            max_axis_offset_mm=0.05,
        )
        q = check_assembly_geometry_gpu({"a": a, "b": b}, coaxial_bore_specs=[spec]).coaxial_results[0]
        assert q.passed is expect_pass, f"{mode}: got passed={q.passed}, tilt={q.tilt_deg}, off={q.axis_offset_mm}"
        if mode.startswith("common"):
            assert q.axis_offset_mm < 1.0e-6
            assert q.tilt_deg < 1.0e-6
        elif mode.startswith("offset"):
            assert math.isclose(q.axis_offset_mm, expected_offset, rel_tol=1.0e-4)
            assert q.tilt_deg < 1.0e-6
        else:
            assert math.isclose(q.tilt_deg, 5.0, abs_tol=1.0e-3)


#
# Ultra-thin closed-slab default wall-thickness floor
#


@pytest.mark.parametrize("device", DEVICES)
def test_ultra_thin_closed_slab_default_wall_floor(device: str) -> None:
    for thickness in (5.0e-7, 5.0e-8):
        slab = _part_box(device, (0.0, 0.0, 0.0), (10.0, 10.0, thickness))
        r = check_wall_thickness_gpu(slab, min_wall_mm=0.01, n_samples=1000, min_chord_mm=None)
        assert not r.passed
        assert r.n_valid_hits >= 900
        assert r.n_violations >= 900
        assert math.isclose(r.thinnest_measured_mm, thickness, rel_tol=1.0e-3)

    # Normal thick cube still passes with no self-hit false positives
    cube = _part_box(device, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    r_ok = check_wall_thickness_gpu(cube, min_wall_mm=1.0, n_samples=1000, min_chord_mm=None)
    assert r_ok.passed
    assert math.isclose(r_ok.thinnest_measured_mm, 2.0, rel_tol=1.0e-3)


#
# Inverted-solid winding-number midpoint filter
#


@pytest.mark.skipif(not warp_available(), reason="Warp required for wall winding filter kernel")
def test_inverted_solid_winding_midpoint_filter() -> None:
    import warp as wp
    from runout import kernels_wall

    wk = kernels_wall._get_wall_warp_kernels()
    for rev in (False, True):
        part = _part_box("cpu", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), ensure_outward=False, reverse=rev)
        part._ensure_orig_gpu_mesh(45.0)
        part._upgrade_bvh_winding_number()

        chords = wp.array(np.array([0.2, 0.2], dtype=np.float32), dtype=wp.float32, device="cpu")
        hits = wp.array(np.array([0, 0], dtype=np.int32), dtype=wp.int32, device="cpu")
        origins = wp.array(np.array([[-0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=np.float32), dtype=wp.vec3f, device="cpu")
        dirs = wp.array(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32), dtype=wp.vec3f, device="cpu")

        wp.launch(
            wk["filter_confirm_winding"],
            dim=2,
            inputs=[
                part._wp_orig_mesh.id,
                origins,
                dirs,
                wp.zeros(12, dtype=wp.vec3f, device="cpu"),
                wp.zeros((12, 3), dtype=wp.vec3f, device="cpu"),
                wp.zeros(2, dtype=wp.vec2f, device="cpu"),
                wp.float32(0.5),
                wp.int32(0),
                wp.float32(20.0),
                wp.float32(20.0),
                wp.float32(-1.0 if rev else 1.0),
                chords,
                hits,
            ],
            device="cpu",
        )
        got_c = chords.numpy()
        got_h = hits.numpy()
        assert math.isclose(float(got_c[0]), 0.2, rel_tol=1.0e-5)
        assert int(got_h[0]) == 0
        assert float(got_c[1]) < 0.0
        assert int(got_h[1]) == -1


#
# GPU-native shell orientation repair for disconnected reversed shells
#


@pytest.mark.skipif(not warp_available(), reason="Warp required for gpu_mesh_prep kernel test")
def test_gpu_repair_shell_orientations_disconnected_reversed_shells() -> None:
    from runout.gpu_mesh_prep import (
        gpu_prep_mesh_geometry,
        gpu_read_prep_scalars,
        gpu_repair_shell_orientations,
    )

    v1, t1 = _box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 4.0), reverse=False)   # 64 mm^3
    v2, t2 = _box_mesh((10.0, 0.0, 0.0), (12.0, 2.0, 2.0), reverse=True)  # 8 mm^3 (reversed)
    verts, tris = _combine_meshes((v1, t1), (v2, t2))

    prep = gpu_prep_mesh_geometry(verts, tris, "cpu")
    sc = gpu_read_prep_scalars("cpu")
    assert math.isclose(sc["signed_volume_mm3"], 56.0, rel_tol=1.0e-9)

    wt, repaired_t, sv, flipped, _ec, n_solids, _rv, _nrt = gpu_repair_shell_orientations(
        prep["wp_verts_f64"],
        prep["wp_tris_i32"],
        prep["wp_tri_normals"],
        tris,
        sc["mean_c_mm"],
        sc["signed_volume_mm3"],
        ensure_outward=True,
        device="cpu",
    )
    assert wt is True
    assert flipped is True
    assert n_solids == 2
    assert math.isclose(sv, 72.0, rel_tol=1.0e-9)
    assert np.array_equal(prep["wp_tris_i32"].numpy(), repaired_t)


#
# Scale-aware small-cavity body counting (8e-5 mm nested shells)
#


@pytest.mark.parametrize("device", DEVICES)
def test_small_scale_cavity_body_count(device: str) -> None:
    size = 8.0e-5

    def _cube(a: float, b: float, *, rev: bool = False):
        return _box_mesh((a * size, a * size, a * size), (b * size, b * size, b * size), reverse=rev)

    # Outer + inner cavity -> 1 connected solid body, PASSES single-component check
    v2, t2 = _combine_meshes(_cube(0.0, 1.0), _cube(0.15, 0.85, rev=True))
    p2 = GpuBvhPart.from_mesh("p2", v2, t2, device=device)
    assert p2.n_components == 1
    assert check_assembly_geometry_gpu({"p": p2}).passed

    # Outer + inner cavity + floating island inside cavity -> 2 bodies, FAILS single-component check
    v3, t3 = _combine_meshes(_cube(0.0, 1.0), _cube(0.15, 0.85, rev=True), _cube(0.3, 0.7))
    p3 = GpuBvhPart.from_mesh("p3", v3, t3, device=device)
    assert p3.n_components == 2
    assert not check_assembly_geometry_gpu({"p": p3}).passed

    # Two disjoint shells (one reversed) -> repaired to 2 bodies, FAILS single-component check
    vd, td = _combine_meshes(_cube(0.0, 1.0), _cube(2.0, 2.4, rev=True))
    pd = GpuBvhPart.from_mesh("pd", vd, td, device=device)
    assert pd.n_components == 2
    assert not check_assembly_geometry_gpu({"p": pd}).passed


#
# Near-tied AABB bound never sets assembly min_clearance_mm
#


@pytest.mark.parametrize("device", DEVICES)
def test_near_tied_aabb_bound_does_not_set_assembly_min(device: str) -> None:
    v = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 1], [5, 0, 1], [0, 5, 1]], dtype=np.float64)
    f = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]], dtype=np.int32)
    dd = (5.0 + math.sqrt(2.0)) / 2.0
    offsets = {
        "a": np.array([0.0, 0.0, 0.0]),
        "b": np.array([dd, dd, 0.0]),
        "c": np.array([100.0, 0.0, 0.0]),
        "d": np.array([100.0 + dd, dd, 2.0 - 5.0e-10]),
    }
    parts = {k: GpuBvhPart.from_mesh(k, v + off, f, device=device) for k, off in offsets.items()}
    asm = check_assembly_geometry_gpu(parts)
    exact_min = min(pair_distance_gpu(parts[x], parts[y]).signed_clearance_mm for x, y in itertools.combinations(parts, 2))
    assert math.isclose(asm.min_clearance_mm, exact_min, rel_tol=0.0, abs_tol=1.0e-12)
    pair_cd = next(p for p in asm.pairs if {p.part_a, p.part_b} == {"c", "d"})
    assert pair_cd.decided_by != "aabb_bound"
    assert math.isclose(pair_cd.signed_clearance_mm, math.sqrt(2.0), rel_tol=1.0e-9)


#
# Exact inclusive swept clearance gate
#


@pytest.mark.parametrize("device", DEVICES)
def test_swept_clearance_gate_exact_inclusive(device: str) -> None:
    a = _part_box(device, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    for gap, expect_pass in (
        (0.5 - 1.0e-8, False),
        (0.5 - 5.0e-10, False),
        (0.5, True),
        (0.5 + 5.0e-10, True),
    ):
        b = _part_box(device, (1.0 + gap, 0.0, 2.0), (2.0 + gap, 1.0, 3.0))
        r = check_removable_gpu({"a": a, "b": b}, "a", (0.0, 0.0, 1.0), travel_mm=6.0, min_clearance_mm=0.5)
        assert r.passed is expect_pass, f"gap={gap}: got passed={r.passed}, min_gap={r.min_gap_mm}"


#
# Exact SO(3) projection parity across single, pose, and batch at 1e11 mm
#


@pytest.mark.parametrize("device", DEVICES)
def test_pose_batched_so3_projection_parity_at_1e11(device: str) -> None:
    I = np.eye(4, dtype=np.float64)
    for x in (1.0e7, 1.0e11):
        a = _part_box(device, (x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))
        b = _part_box(device, (x + 2.0, 0.0, 0.0), (x + 3.0, 1.0, 1.0))
        T = I.copy()
        T[0, 0] = 1.0 + 4.0e-14
        vals = [
            pair_distance_gpu(a, b, transform_b=T).min_distance_mm,
            pair_distance_gpu(b, a, transform_a=T).min_distance_mm,
            pair_distance_poses_gpu(a, b, [I], transforms_b=[T])[0].min_distance_mm,
            pair_distance_poses_gpu(b, a, [T], transforms_b=[I])[0].min_distance_mm,
            pair_distance_batch_gpu([(a, GpuBvhPart.from_rigid_clone(b, T))])[0].min_distance_mm,
        ]
        for val in vals:
            assert math.isclose(val, 1.0, rel_tol=0.0, abs_tol=1.0e-9)

    # Distinct transforms sharing tiny scale error must still project identically
    x = 1.0e11
    a = _part_box(device, (x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))
    b = _part_box(device, (x + 2.0, 0.0, 0.0), (x + 3.0, 1.0, 1.0))
    A = I.copy()
    A[0, 0] = 1.0 + 4.0e-14
    B = A.copy()
    B[1, 1] = float(np.nextafter(1.0, 2.0))
    for val in (
        pair_distance_gpu(a, b, transform_a=A, transform_b=B).min_distance_mm,
        pair_distance_gpu(b, a, transform_a=B, transform_b=A).min_distance_mm,
        pair_distance_poses_gpu(a, b, [A], transforms_b=[B])[0].min_distance_mm,
        pair_distance_batch_gpu([(GpuBvhPart.from_rigid_clone(a, A), GpuBvhPart.from_rigid_clone(b, B))])[0].min_distance_mm,
    ):
        assert math.isclose(val, 1.0, rel_tol=0.0, abs_tol=1.0e-9)


#
# Scale-aware rejection of projective bottom rows
#


@pytest.mark.parametrize("device", DEVICES)
def test_projective_bottom_row_rejected(device: str) -> None:
    x = 1.0e7
    v, t = _box_mesh((x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))
    T_proj = np.eye(4, dtype=np.float64)
    T_proj[3, 0] = 1.0e-7

    with pytest.raises(ValueError, match="bottom row"):
        GpuBvhPart.from_mesh("p_proj", v, t, transform_4x4=T_proj, device=device)

    # Even tiny 1e-13 projective row at x=1e7 produces 1e-6 homogeneous distortion -> rejected
    T_tiny = np.eye(4, dtype=np.float64)
    T_tiny[3, 0] = 1.0e-13
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        GpuBvhPart.from_mesh("p_tiny", v, t, transform_4x4=T_tiny, device=device)

    a = _part_box(device, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    b = _part_box(device, (2.0, 0.0, 0.0), (3.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="bottom row"):
        pair_distance_gpu(a, b, transform_a=T_proj)
    with pytest.raises(ValueError, match="bottom row"):
        pair_distance_poses_gpu(a, b, [T_proj])


#
# Uncapped exact min_distance_mm for enclosed penetrating pairs
#


@pytest.mark.parametrize("device", DEVICES)
def test_assembly_check_uncapped_min_distance_for_penetrating_pair(device: str) -> None:
    outer = _part_box(device, (0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    inner = _part_box(device, (2.0, 2.0, 2.0), (8.0, 8.0, 9.5))

    direct = pair_distance_gpu(outer, inner, compute_overlap_volume=HAS_M3D)
    asm = check_assembly_geometry_gpu({"outer": outer, "inner": inner})
    assert not asm.passed
    p = asm.pairs[0]
    assert not p.passed
    assert math.isclose(direct.min_distance_mm, 0.5, rel_tol=1.0e-9)
    assert math.isclose(p.min_distance_mm, 0.5, rel_tol=1.0e-9)
    assert math.isclose(p.signed_clearance_mm, -2.0, rel_tol=1.0e-6)


#
# Sliding-boss CSG & wall-thickness precision regressions
#


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for CSG sliding boss fixture")
@pytest.mark.parametrize("device", DEVICES)
def test_sliding_opposing_far_side_boss_carrier(device: str) -> None:
    """Opposing far-side boss footprint at t=2.65 mm must never be truncated from active interval."""
    import manifold3d as mf

    C = mf.Manifold.cube
    a_mf = (
        C((0.30, 0.20, 0.01)).translate((0.0, 0.0, -0.01))
        + C((0.06, 0.06, 0.395)).translate((0.03, 0.13, -0.40))
        + C((0.04, 0.04, 7.995)).translate((0.24, 0.07, -8.0))
    )
    g_mf = (
        C((0.20, 0.20, 0.01)) + C((0.06, 0.06, 0.395)).translate((0.03, 0.13, 0.005))
    ).translate((0.0, 0.0, 2.25))
    a = _part_from_manifold(device, a_mf)
    g = _part_from_manifold(device, g_mf)
    u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1, e2, _ = _orthonormal_basis_from_z(u)

    _, active_ivs, _, _ = _analyze_continuous_sliding_events_cpu([a], g, u, e1, e2, 12.0)
    assert active_ivs and any(lo <= 2.25 + 1.0e-9 and hi >= 3.05 - 1.0e-9 for lo, hi in active_ivs), (
        f"Active interval missed boss footprint: {active_ivs}"
    )

    res = check_removable_gpu({"a": a, "g": g}, "a", u, sliding=["g"], travel_mm=12.0)
    assert not res.passed
    assert res.reason == "blocked"
    assert res.certified_travel_mm == 0.0
    assert res.failure_t_mm is not None and 2.5 <= res.failure_t_mm <= 2.9

    # Passing control: smaller boss peak 0.03 * 0.03 * 0.20 = 0.00018 mm^3 < 0.001 mm^3
    a_ok = _part_from_manifold(
        device,
        C((0.30, 0.20, 0.01)).translate((0.0, 0.0, -0.01))
        + C((0.03, 0.03, 0.195)).translate((0.03, 0.13, -0.20))
        + C((0.04, 0.04, 7.995)).translate((0.24, 0.07, -8.0)),
    )
    g_ok = _part_from_manifold(
        device,
        (C((0.20, 0.20, 0.01)) + C((0.03, 0.03, 0.195)).translate((0.03, 0.13, 0.005))).translate(
            (0.0, 0.0, 2.25)
        ),
    )
    res_ok = check_removable_gpu({"a": a_ok, "g": g_ok}, "a", u, sliding=["g"], travel_mm=12.0)
    assert res_ok.passed


@pytest.mark.parametrize("device", DEVICES)
def test_closed_screen_subdivided_fp32_escalates(device: str) -> None:
    """Subdividing a remote flat face must never turn an FP32 endpoint UB into a false LB pass."""
    from runout.swept import _swept_interval_min_dist_gpu

    def _solid(is_b: bool, rounds: int) -> tuple[np.ndarray, np.ndarray]:
        h = 0.005
        d = 0.0011
        x0 = 0.06 if is_b else 0.0
        yc = [-h, h] if is_b else [0.0, 0.0]
        sign = 1.0 if is_b else -1.0
        v = [
            [x0 + 0.3 * j, yc[j] + y, (d if is_b else 0.0) + sign * z]
            for j in range(2)
            for y, z in [(0.0, 0.0), (0.05, 0.06), (0.0, 0.12), (-0.05, 0.06)]
        ]
        f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
        for i in range(4):
            nxt = (i + 1) % 4
            f.extend([[i, nxt, nxt + 4], [i, nxt + 4, i + 4]])
        keep = f[:6] + f[8:]
        refine = f[6:8]
        for _ in range(rounds):
            nf = []
            for ia, ib, ic in refine:
                p = len(v)
                v.append(((np.asarray(v[ia]) + v[ib] + v[ic]) / 3.0).tolist())
                nf.extend([[ia, ib, p], [ib, ic, p], [ic, ia, p]])
            refine = nf
        return np.array(v, dtype=np.float64), np.array(keep + refine, dtype=np.int32)

    u = np.array([1.0, 0.0, -0.1], dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    e1, e2, _ = _orthonormal_basis_from_z(u)

    for depth in (0, 5):
        va, ta = _solid(False, depth)
        vb, tb = _solid(True, depth)
        a = GpuBvhPart.from_mesh("a", va, ta, device=device)
        b = GpuBvhPart.from_mesh("b", vb, tb, device=device)
        res = check_removable_gpu({"a": a, "b": b}, "a", u, travel_mm=0.5, min_clearance_mm=0.0015)
        assert not res.passed, f"depth={depth} dev={device} falsely passed: {res}"
        assert res.reason == "clearance"
        assert res.certified_travel_mm == 0.0
        assert res.min_gap_mm is not None and res.min_gap_mm < 0.0012
        # Witness distance at t=0.0016 mm matches analytic 0.001259206 mm
        witness = pair_distance_gpu(a, b, offset_a_mm=0.0016 * u).min_distance_mm
        assert math.isclose(witness, 0.0011 - 0.0016 * u[2], rel_tol=1.0e-9)
        if device == "cpu":
            exact_d = _swept_interval_min_dist_gpu([a], b, u, e1, e2, 0.0, 0.001, 0.01, require_exact_gap=True)
            assert math.isclose(exact_d, 0.0011, rel_tol=1.0e-6), f"depth={depth}: got {exact_d}"


def test_scale_aware_dd_accuracy_band_and_parallel_fastpath() -> None:
    """Scale-aware DD gate stays exact (< 1e-12 mm vs 80-digit Decimal) across w_sq in [1e-18..1e-2]."""
    from decimal import Decimal, localcontext
    from scipy.spatial.transform import Rotation
    from runout.cpu_bvh import _seg_seg_dist_sq_np

    def _decimal_seg_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
        with localcontext() as ctx:
            ctx.prec = 80
            D = lambda arr: [Decimal(float(x)) for x in arr]
            sub = lambda a, b: [a[i] - b[i] for i in range(3)]
            dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            crs = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

            def pt_seg_sq(p: list[Decimal], a: list[Decimal], b: list[Decimal]) -> Decimal:
                ab = sub(b, a)
                ap = sub(p, a)
                e = dot(ab, ab)
                t = max(Decimal(0), min(Decimal(1), dot(ap, ab) / e)) if e > 0 else Decimal(0)
                diff = [ap[i] - t * ab[i] for i in range(3)]
                return dot(diff, diff)

            P1, Q1, P2, Q2 = D(p1), D(q1), D(p2), D(q2)
            d1, d2, r = sub(Q1, P1), sub(Q2, P2), sub(P1, P2)
            w = crs(d1, d2)
            w2 = dot(w, w)
            if w2 > 0:
                s = dot(w, crs(d2, r)) / w2
                t = dot(w, crs(d1, r)) / w2
                if Decimal(0) <= s <= Decimal(1) and Decimal(0) <= t <= Decimal(1):
                    wr = dot(w, r)
                    return float((wr * wr / w2).sqrt())
            best = min(
                pt_seg_sq(P1, P2, Q2),
                pt_seg_sq(Q1, P2, Q2),
                pt_seg_sq(P2, P1, Q1),
                pt_seg_sq(Q2, P1, Q1),
            )
            return float(best.sqrt())

    R = Rotation.from_euler("xyz", [17.3, 37.1, 61.7], degrees=True).as_matrix()
    cases = [
        (10.0, 0.0, 0.25),          # strictly parallel CAD scale (fast 4-endpoint path)
        (100.0, 1.0e-4, 1.0e-5),    # moderate CAD scale near-parallel
        (1.0e4, 1.0e-3, 1.0e-5),    # long edge, w_sq ~ 4e-14
        (1.0e4, 1.0e-1, 1.0e-5),    # long edge, w_sq ~ 4e-10
        (1.0e5, 50.0, 1.0e-5),      # long edge in w_sq ~ 1e-6 band
        (1.0e6, 500.0, 1.0e-5),     # very long edge in w_sq ~ 1e-6 band
        (1.0e6, 5000.0, 1.0e-5),    # very long edge in w_sq ~ 1e-4 band
        (1.0e6, 1.0e-3, 1.0e-5),    # 04 extreme skew
    ]

    pts_p1, pts_q1, pts_p2, pts_q2, exact_ref = [], [], [], [], []
    for L, h, d in cases:
        raw = np.array(
            [[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.2 * L, -h, d], [1.2 * L, h, d]],
            dtype=np.float64,
        ) @ R.T
        pts_p1.append(raw[0])
        pts_q1.append(raw[1])
        pts_p2.append(raw[2])
        pts_q2.append(raw[3])
        exact_ref.append(_decimal_seg_dist(raw[0], raw[1], raw[2], raw[3]))

    got_np = np.sqrt(
        _seg_seg_dist_sq_np(
            np.asarray(pts_p1), np.asarray(pts_q1), np.asarray(pts_p2), np.asarray(pts_q2)
        )
    )
    for (L, h, d), ref_d, val in zip(cases, exact_ref, got_np.tolist()):
        assert abs(val - ref_d) < 1.0e-12, f"NumPy mismatch for (L={L}, h={h}, d={d}): got {val}, ref {ref_d}"

    if warp_available():
        import warp as wp
        from runout import kernels, kernels_swept

        def _pick(build, suffix: str):
            funcs = next(iter(build().values())).module.functions
            return next(v for k, v in funcs.items() if k.endswith("_" + suffix))

        d64 = _pick(kernels._get_warp_kernels, "seg_seg_dist_sq_f64")
        s64 = _pick(kernels_swept._get_swept_kernels, "seg_seg_dist_sq_f64")

        @wp.kernel
        def _probe_band(v: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
            out[0] = wp.sqrt(d64(v[0], v[1], v[2], v[3]))
            out[1] = wp.sqrt(s64(v[0], v[1], v[2], v[3]))

        for idx, (L, h, d) in enumerate(cases):
            ref_d = exact_ref[idx]
            seg_pts = np.asarray([pts_p1[idx], pts_q1[idx], pts_p2[idx], pts_q2[idx]], dtype=np.float64)
            out = wp.zeros(2, dtype=wp.float64, device="cpu")
            wp.launch(
                _probe_band,
                1,
                inputs=[wp.array(seg_pts, dtype=wp.vec3d, device="cpu"), out],
                device="cpu",
            )
            got = out.numpy()
            assert abs(float(got[0]) - ref_d) < 1.0e-12, f"kernels mismatch ({L}, {h}, {d}): {got[0]} vs {ref_d}"
            assert abs(float(got[1]) - ref_d) < 1.0e-12, f"kernels_swept mismatch ({L}, {h}, {d}): {got[1]} vs {ref_d}"


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for boolean overlap volume")
@pytest.mark.parametrize("device", DEVICES)
def test_rotated_2000mm_plates_small_raw_overlap_and_flush(device: str) -> None:
    """Small raw Mesh64 positive volume within solver tolerance must still normalize and fail."""
    from scipy.spatial.transform import Rotation

    for ang in (15.0, 31.0, 45.0, 60.0):
        T = _tx(Rotation.from_euler("xyz", [ang * 0.44, ang * 0.75, ang], degrees=True).as_matrix())
        a = _part_box(device, (0.0, 0.0, 0.0), (0.2, 2000.0, 2000.0), transform_4x4=T)
        b = _part_box(device, (0.2 - 4.0e-10, 0.0, 0.0), (0.4, 2000.0, 2000.0), transform_4x4=T)
        vol = overlap_volume_mm3(a, b)
        assert math.isfinite(vol) and math.isclose(vol, 0.0016, rel_tol=0.05), f"ang={ang}: vol={vol}"
        asm = check_assembly_geometry_gpu({"a": a, "b": b})
        assert not asm.passed, f"ang={ang} falsely passed: {asm.pairs[0]}"

        # Genuinely flush rotated 2,000 mm plates must still pass
        b_flush = _part_box(device, (0.2, 0.0, 0.0), (0.4, 2000.0, 2000.0), transform_4x4=T)
        asm_flush = check_assembly_geometry_gpu({"a": a, "b": b_flush})
        assert asm_flush.passed, f"flush ang={ang} falsely failed: {asm_flush.pairs[0]}"


@pytest.mark.parametrize("device", DEVICES)
def test_projective_row_rejected_all_public_entry_points(device: str) -> None:
    """1e-13 projective bottom row at x=1e7 mm must be rejected across ALL public transform entry points."""
    x = 1.0e7
    T = np.eye(4, dtype=np.float64)
    T[3, 0] = 1.0e-13

    a = _part_box(device, (x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))
    b = _part_box(device, (x - 10.0, 0.0, 0.0), (x - 9.0, 1.0, 1.0))
    v, t = _box_mesh((x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))

    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        GpuBvhPart.from_mesh("proj_ctor", v, t, transform_4x4=T, device=device)
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        pair_distance_gpu(a, b, transform_a=T)
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        pair_distance_poses_gpu(a, b, [T])
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        pair_distance_poses_gpu(b, a, [np.eye(4)], transforms_b=[T])
    if HAS_M3D:
        with pytest.raises(ValueError, match=r"bottom row|projective row"):
            overlap_volume_mm3(a, b, transform_a=T)
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        GpuBvhPart.from_rigid_clone(a, T)
    proxy = GpuBvhPart.from_rigid_clone(a)
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        proxy.update_rigid_transform(a, T)
    with pytest.raises(ValueError, match=r"bottom row|projective row"):
        proxy.set_transform(T)


@pytest.mark.parametrize("device", DEVICES)
def test_extreme_thin_wall_10000mm_cavity(device: str) -> None:
    """10,000 mm cube with 1e-6 mm wall (1e-10 wall-to-side ratio) must count as 1 solid (~600 mm^3)."""
    for L in (1.0, 1.0e4):
        th = L * 1.0e-10
        vo, to = _box_mesh((0.0, 0.0, 0.0), (L, L, L))
        vi, ti = _box_mesh((th, th, th), (L - th, L - th, L - th))
        v, tr = _combine_meshes((vo, to), (vi, ti[:, ::-1]))
        p = GpuBvhPart.from_mesh("thin_shell", v, tr, device=device)
        expected_vol = (L**3) * (-math.expm1(3.0 * math.log1p(-2.0 * th / L)))
        assert p.watertight
        assert p.n_components == 1
        assert math.isclose(p.volume_mm3, expected_vol, rel_tol=1.0e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_relative_pose_0ulp_parity_at_1e11(device: str) -> None:
    """Single vs batched pose distance must have exact 0-ULP parity for tiny relative rotation error at 1e11 mm."""
    from scipy.spatial.transform import Rotation
    from runout.distance import _as_rigid_transforms_batch, _relative_rigid_rt

    rng = np.random.default_rng(104)
    pairs_ab: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(260):
        base = Rotation.random(random_state=rng).as_matrix()
        rot = Rotation.from_rotvec(rng.normal(size=3) * 3.0e-12).as_matrix() @ base
        A = _tx(base)
        B = _tx(rot)
        Ra = _as_rigid_transforms_batch([A])[0, :3, :3]
        Rb = _as_rigid_transforms_batch([B])[0, :3, :3]
        pre = Rb.T @ Ra
        err = float(np.max(np.abs(pre.T @ pre - np.eye(3))))
        if 0.0 < err <= 1.0e-15:
            rel, _ = _relative_rigid_rt(A, B, np.zeros(3))
            if float(np.max(np.abs((rel - pre) @ np.array([1.0, 0.0, 0.0])))) > 0.0:
                pairs_ab.append((A, B))
                if len(pairs_ab) >= 6:
                    break
    assert len(pairs_ab) >= 3

    x = 1.0e11
    a = _part_box(device, (x, 0.0, 0.0), (x + 1.0, 1.0, 1.0))
    b = _part_box(device, (x + 2.0, 0.0, 0.0), (x + 3.0, 1.0, 1.0))
    for A, B in pairs_ab:
        d_single = pair_distance_gpu(a, b, transform_a=A, transform_b=B).min_distance_mm
        d_batch = pair_distance_poses_gpu(a, b, [A], transforms_b=[B])[0].min_distance_mm
        assert d_batch == d_single, f"Non-zero parity diff at 1e11 mm: single={d_single}, batch={d_batch}"


@pytest.mark.parametrize("device", DEVICES)
def test_split_weld_failure_certified_travel_zero(device: str) -> None:
    """Split-weld failure must report certified_travel_mm == 0.0 (not None) in single and sequence APIs."""
    a = _part_box(device, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    b = _part_box(device, (3.0, 0.0, 0.0), (4.0, 1.0, 1.0))
    r_single = check_removable_gpu({"a": a, "b": b}, "a", (1.0, 0.0, 0.0), travel_mm=5.0, welds=[["a", "b"]])
    assert not r_single.passed
    assert r_single.reason == "welded"
    assert r_single.certified_travel_mm == 0.0

    r_seq = check_assembly_sequence_gpu(
        {"a": a, "b": b},
        [{"moving": ["a"], "direction": [1.0, 0.0, 0.0], "travel_mm": 5.0}],
        welds=[["a", "b"]],
    )
    assert not r_seq.passed
    assert r_seq.per_step[0].reason == "welded"
    assert r_seq.per_step[0].certified_travel_mm == 0.0


@pytest.mark.skipif(not HAS_M3D, reason="manifold3d required for boolean overlap volume")
@pytest.mark.parametrize("device", DEVICES)
def test_sliding_sub_nanometer_plate_volume(device: str) -> None:
    """Sliding broadphase must not drop sub-nanometer lateral overlap whose volume exceeds overlap_tol_mm3."""
    a = _part_box(device, (0.0, 0.0, -2000.0), (0.2, 2000.0, 0.0))
    b_flush = _part_box(device, (0.2, 0.0, 100.0), (0.4, 2000.0, 2100.0))
    r_flush = check_removable_gpu(
        {"a": a, "g": b_flush}, "a", (0.0, 0.0, 1.0), sliding=["g"], travel_mm=5000.0
    )
    assert r_flush.passed

    b_ov = _part_box(device, (0.2 - 4.0e-10, 0.0, 100.0), (0.4, 2000.0, 2100.0))
    r_ov = check_removable_gpu(
        {"a": a, "g": b_ov}, "a", (0.0, 0.0, 1.0), sliding=["g"], travel_mm=5000.0
    )
    assert not r_ov.passed
    assert r_ov.reason == "blocked"
    assert r_ov.blocked_by == "g"
    assert r_ov.certified_travel_mm == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_3d_skew_edge_residual_precision(device: str) -> None:
    """Parallel-shifted residual projection keeps 3D rotated near-parallel skew edges accurate to < 1e-12 mm."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("xyz", (17.3, 37.1, 37.0), degrees=True).as_matrix()
    L = 10.0
    d = 1.0e-5
    ang = 1.02 * max(1.0e-8, math.sqrt(1.0e-13) * L)
    h = L * math.tan(ang) * 0.5
    raw = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.2 * L, -h, d], [1.2 * L, h, d]]) @ R.T
    va = np.vstack([raw[:2], np.array([0.0, 0.0, -L / 10.0]) @ R.T])
    vb = np.vstack([raw[2:], np.array([0.2 * L, -h, d + L / 10.0]) @ R.T])
    pa = GpuBvhPart.from_mesh("a", va, np.array([[0, 1, 2]], dtype=np.int32), max_bvh_edge_mm=1.0e18, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, np.array([[0, 1, 2]], dtype=np.int32), max_bvh_edge_mm=1.0e18, device=device)
    res = pair_distance_gpu(pa, pb)
    assert abs(res.min_distance_mm - d) < 1.0e-12
