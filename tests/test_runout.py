"""Comprehensive test suite for ``runout`` (GPU Warp BVH + IEEE-754 FP64 Spatial Engine).

Covers:
1. Import cleanliness (zero optional deps imported on ``import runout``), runtime & FP64 probe.
2. Exact FP64 triangle-triangle distance, catastrophic cancellation at 10,000 mm offset,
   skew edges, nested containment, mirror/inward-winding handling, and in-place GPU
   ``set_transform`` / ``translate`` + ``wp.Mesh.refit()``.
3. Continuous swept disassembly (``check_removable_gpu``, ``check_assembly_sequence_gpu``):
   U-bracket clearances, seating approach, anti-tunneling 0.5 mm tab in 50 mm slide,
   flush vs 0.01 mm interfering sliding guides, welds, and checker-error validation.
4. Static multi-part assembly geometry (``check_assembly_geometry_gpu``):
   ``precision="press_fit"`` catching 15 um interference, ``compute_overlap_volume=False``
   pure-GPU fast path, keep-outs, single-component detection, coaxial bores & bolt circles,
   and optional lazy STEP loading (``nanocct`` / ``OCP``).
5. Dense inward-normal ray-cast wall thickness scanner (``check_wall_thickness_gpu``):
   hollow box, 96-segment hollow cylinder, tapered wedge, U-channel air-gap rejection,
   thin rib on thick plate, L-bracket corner exclusion, and rigid-transform invariance.
6. Exact CUDA GPU vs deterministic NumPy CPU (``device="numpy"``) parity across every API.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import manifold3d
import numpy as np
import pytest

import runout
from runout import (
    AssemblyGeometryResult,
    BoltCircleSpec,
    CoaxialBoreSpec,
    GpuBvhPart,
    KeepOutSpec,
    PrecisionPreset,
    SequenceStepSpec,
    StepAssemblyGeometryResult,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_step_assembly_geometry_gpu,
    check_wall_thickness_gpu,
    fp64_precision_self_test,
    overlap_volume_mm3,
    pair_distance_gpu,
    resolve_precision_preset,
    warp_available,
)
from runout.step_io import _weld_and_orient_surface_mesh, step_backend_available

# ---------------------------------------------------------------------------
# Pure FP64 & manifold3d Mesh Builders
# ---------------------------------------------------------------------------


def _box_mesh_fp64(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build an exact FP64 outward-oriented axis-aligned box mesh (zero FP32 rounding)."""
    x0, y0, z0 = (float(lo[0]), float(lo[1]), float(lo[2]))
    x1, y1, z1 = (float(hi[0]), float(hi[1]), float(hi[2]))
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
    return verts, tris


def _box_part_fp64(
    name: str,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    device: str | None = None,
    transform_4x4: np.ndarray | None = None,
    chord_deflection_mm: float = 0.0,
) -> GpuBvhPart:
    verts, tris = _box_mesh_fp64(lo, hi)
    return GpuBvhPart.from_mesh(
        name,
        verts,
        tris,
        transform_4x4=transform_4x4,
        chord_deflection_mm=chord_deflection_mm,
        device=device,
    )


def _mf_to_mesh(mf: manifold3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    md = mf.to_mesh()
    verts = np.ascontiguousarray(md.vert_properties[:, :3], dtype=np.float64)
    tris = np.ascontiguousarray(md.tri_verts, dtype=np.int32)
    return verts, tris


def _mf_to_part(
    name: str,
    mf: manifold3d.Manifold,
    *,
    device: str | None = None,
    transform_4x4: np.ndarray | None = None,
    chord_deflection_mm: float = 0.0,
) -> GpuBvhPart:
    verts, tris = _mf_to_mesh(mf)
    return GpuBvhPart.from_mesh(
        name,
        verts,
        tris,
        transform_4x4=transform_4x4,
        chord_deflection_mm=chord_deflection_mm,
        device=device,
    )


def _rigid_transform(
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    cx, sx = math.cos(math.radians(rx_deg)), math.sin(math.radians(rx_deg))
    cy, sy = math.cos(math.radians(ry_deg)), math.sin(math.radians(ry_deg))
    cz, sz = math.cos(math.radians(rz_deg)), math.sin(math.radians(rz_deg))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


def _devices_to_test() -> list[str]:
    devs = ["numpy"]
    if _has_cuda():
        devs.append("cuda:0")
    return devs


DEVICES = _devices_to_test()
HAS_CUDA = _has_cuda()


# ---------------------------------------------------------------------------
# 1. Import Cleanliness, Runtime & FP64 Self-Test
# ---------------------------------------------------------------------------


def test_import_runout_clean_no_optional_deps() -> None:
    """`import runout` must NEVER eagerly import `manifold3d`, `OCP`, or `nanocct`."""
    code = (
        "import json, sys\n"
        "import runout\n"
        "forbidden = ('manifold3d', 'OCP', 'nanocct', 'cadquery', 'build123d')\n"
        "bad = [m for f in forbidden for m in sys.modules if m == f or m.startswith(f + '.')]\n"
        "print(json.dumps(sorted(bad)))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    bad = json.loads(proc.stdout.strip())
    assert not bad, f"import runout illegally loaded optional modules: {bad}"


def test_core_mesh_ops_never_import_occt() -> None:
    """Running core mesh distance and wall-thickness APIs must NEVER import OCCT."""
    code = (
        "import json, sys, numpy as np\n"
        "from runout import GpuBvhPart, pair_distance_gpu, check_wall_thickness_gpu\n"
        "v = np.array([[0,0,0],[10,0,0],[10,10,0],[0,10,0],[0,0,10],[10,0,10],[10,10,10],[0,10,10]], float)\n"
        "t = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[3,0,4],[3,4,7]], np.int32)\n"
        "p1 = GpuBvhPart.from_mesh('a', v, t, device='numpy')\n"
        "p2 = GpuBvhPart.from_mesh('b', v + np.array([15.0, 0.0, 0.0]), t, device='numpy')\n"
        "d = pair_distance_gpu(p1, p2)\n"
        "assert abs(d.min_distance_mm - 5.0) < 1e-12\n"
        "wt = check_wall_thickness_gpu(p1, min_wall_mm=5.0, n_samples=200)\n"
        "assert wt.passed and abs(wt.thinnest_measured_mm - 10.0) < 1e-9\n"
        "forbidden = ('OCP', 'nanocct', 'cadquery', 'build123d')\n"
        "bad = [m for f in forbidden for m in sys.modules if m == f or m.startswith(f + '.')]\n"
        "print(json.dumps(sorted(bad)))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    bad = json.loads(proc.stdout.strip())
    assert not bad, f"core runout operations illegally imported OCCT modules: {bad}"


@pytest.mark.parametrize("dev", DEVICES)
def test_runtime_fp64_precision_self_test(dev: str) -> None:
    res = fp64_precision_self_test(device=dev)
    assert res["passed"] is True
    assert res["device"] == dev
    assert res["abs_err"] < 1.0e-14


def test_runtime_disable_warp_env_var() -> None:
    env = dict(os.environ)
    env["RUNOUT_DISABLE_WARP"] = "1"
    code = (
        "import json\n"
        "from runout import warp_available, resolve_device\n"
        "print(json.dumps({'avail': warp_available(), 'dev': resolve_device()}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    out = json.loads(proc.stdout.strip())
    assert out["avail"] is False
    assert out["dev"] == "numpy"


def test_version_aliases_and_precision_presets() -> None:
    assert runout.__version__ == "0.1.0"
    assert StepAssemblyGeometryResult is AssemblyGeometryResult
    assert check_step_assembly_geometry_gpu is check_assembly_geometry_gpu

    std = resolve_precision_preset("standard")
    strict = resolve_precision_preset("strict")
    pf = resolve_precision_preset("press_fit")
    assert isinstance(std, PrecisionPreset)
    assert std.chord_penetration_guard is True
    assert std.linear_deflection_mm == pytest.approx(0.03)
    assert strict.chord_penetration_guard is False
    assert strict.linear_deflection_mm == pytest.approx(0.005)
    assert pf.chord_penetration_guard is False
    assert pf.linear_deflection_mm == pytest.approx(0.005)
    assert resolve_precision_preset(pf) is pf

    with pytest.raises(ValueError, match="Unknown precision"):
        resolve_precision_preset("ultra_bogus")


# ---------------------------------------------------------------------------
# 2. Exact FP64 Pairwise Distance, Cancellation, Transforms & Refit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_exact_distance_edge_crossing_and_large_offset_fp64(dev: str) -> None:
    bar_x = _mf_to_part("bar_x", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    bar_y = _mf_to_part("bar_y", manifold3d.Manifold.cube([2.0, 20.0, 2.0], center=True), device=dev)
    r_cross = pair_distance_gpu(bar_x, bar_y, check_penetration=True)
    assert r_cross.min_distance_mm == pytest.approx(0.0, abs=1.0e-12)
    assert r_cross.has_strict_crossing is True
    assert overlap_volume_mm3(bar_x, bar_y) == pytest.approx(8.0, rel=1.0e-5)

    big_shift = np.array([1.0e5, -2.0e5, 5.0e4], dtype=np.float64)
    T_a = np.eye(4, dtype=np.float64)
    T_a[:3, 3] = big_shift
    T_b = np.eye(4, dtype=np.float64)
    T_b[:3, 3] = big_shift + np.array([0.0, 0.0, 5.0], dtype=np.float64)
    far_x = _mf_to_part("far_x", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), transform_4x4=T_a, device=dev)
    far_y = _mf_to_part("far_y", manifold3d.Manifold.cube([2.0, 20.0, 2.0], center=True), transform_4x4=T_b, device=dev)
    r_far = pair_distance_gpu(far_x, far_y, check_penetration=True)
    assert r_far.min_distance_mm == pytest.approx(3.0, abs=1.0e-10)
    assert r_far.max_penetration_mm == 0.0
    assert r_far.signed_clearance_mm == pytest.approx(3.0, abs=1.0e-10)


@pytest.mark.parametrize("dev", DEVICES)
def test_fp64_catastrophic_cancellation_10000mm_offset(dev: str) -> None:
    """At 10,000 mm offset, flush (0.000 mm) vs 0.01 mm gap vs 0.01/0.02 mm penetration stay exact."""
    ox, oy, oz = 10_000.0, 10_000.0, 10_000.0
    a = _box_part_fp64("a", (ox, oy, oz), (ox + 20.0, oy + 20.0, oz + 10.0), device=dev)

    # Flush 0.000 mm
    b_flush = _box_part_fp64("b_flush", (ox, oy, oz + 10.0), (ox + 20.0, oy + 20.0, oz + 20.0), device=dev)
    r_flush = pair_distance_gpu(a, b_flush, check_penetration=True)
    assert r_flush.min_distance_mm == pytest.approx(0.0, abs=1.0e-10)
    assert r_flush.max_penetration_mm == 0.0
    assert r_flush.signed_clearance_mm == pytest.approx(0.0, abs=1.0e-10)
    assert r_flush.has_strict_crossing is False

    # 0.01 mm clearance gap
    b_gap = _box_part_fp64("b_gap", (ox, oy, oz + 10.01), (ox + 20.0, oy + 20.0, oz + 20.01), device=dev)
    r_gap = pair_distance_gpu(a, b_gap, check_penetration=True)
    assert r_gap.min_distance_mm == pytest.approx(0.01, abs=1.0e-9)
    assert r_gap.max_penetration_mm == 0.0
    assert r_gap.signed_clearance_mm == pytest.approx(0.01, abs=1.0e-9)

    # 0.01 mm penetration
    b_p01 = _box_part_fp64("b_p01", (ox, oy, oz + 9.99), (ox + 20.0, oy + 20.0, oz + 19.99), device=dev)
    r_p01 = pair_distance_gpu(a, b_p01, check_penetration=True)
    assert r_p01.max_penetration_mm == pytest.approx(0.01, abs=1.0e-6)
    assert r_p01.signed_clearance_mm == pytest.approx(-0.01, abs=1.0e-6)
    assert overlap_volume_mm3(a, b_p01) == pytest.approx(4.0, rel=1.0e-3)

    # 0.02 mm penetration
    b_p02 = _box_part_fp64("b_p02", (ox, oy, oz + 9.98), (ox + 20.0, oy + 20.0, oz + 19.98), device=dev)
    r_p02 = pair_distance_gpu(a, b_p02, check_penetration=True)
    assert r_p02.max_penetration_mm == pytest.approx(0.02, abs=1.0e-6)
    assert r_p02.signed_clearance_mm == pytest.approx(-0.02, abs=1.0e-6)
    assert overlap_volume_mm3(a, b_p02) == pytest.approx(8.0, rel=1.0e-3)


@pytest.mark.parametrize("dev", DEVICES)
def test_skew_edge_edge_minimum_distance(dev: str) -> None:
    """Closest points lie strictly interior to two skew edges (not at any vertex)."""
    v_a, t = _box_mesh_fp64((-10.0, -0.5, 0.0), (10.0, 0.5, 1.0))
    v_b, _ = _box_mesh_fp64((-0.5, -10.0, 2.25), (0.5, 10.0, 3.25))
    pa = GpuBvhPart.from_mesh("a", v_a, t, device=dev, max_bvh_edge_mm=100.0)
    pb = GpuBvhPart.from_mesh("b", v_b, t, device=dev, max_bvh_edge_mm=100.0)
    res = pair_distance_gpu(pa, pb, check_penetration=False)
    assert res.min_distance_mm == pytest.approx(1.25, abs=1.0e-12)


@pytest.mark.parametrize("dev", DEVICES)
def test_nested_containment_detection(dev: str) -> None:
    """Small solid strictly inside large solid (boundaries 5 mm apart) detects penetration."""
    big = _mf_to_part("big", manifold3d.Manifold.cube([20.0, 20.0, 20.0], center=True), device=dev)
    small = _mf_to_part("small", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device=dev)
    res = pair_distance_gpu(big, small, check_penetration=True)
    assert res.min_distance_mm == pytest.approx(5.0, abs=1.0e-9)
    assert res.max_penetration_mm == pytest.approx(5.0, abs=1.0e-9)
    assert res.signed_clearance_mm == pytest.approx(-5.0, abs=1.0e-9)
    assert overlap_volume_mm3(big, small) == pytest.approx(1000.0, rel=1.0e-5)


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_offset_and_max_dist_cull(dev: str) -> None:
    a = _box_part_fp64("a", (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), device=dev)
    b = _box_part_fp64("b", (20.0, 0.0, 0.0), (30.0, 10.0, 10.0), device=dev)

    r_shift = pair_distance_gpu(a, b, offset_a_mm=(7.5, 0.0, 0.0))
    assert r_shift.min_distance_mm == pytest.approx(2.5, abs=1.0e-11)

    r_cull = pair_distance_gpu(a, b, max_dist_mm=2.0)
    assert r_cull.n_bvh_active_tris == 0
    assert r_cull.min_distance_mm == pytest.approx(10.0, abs=1.0e-11)


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_compute_overlap_volume_toggle(dev: str) -> None:
    a = _box_part_fp64("a", (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), device=dev)
    b_sep = _box_part_fp64("b_sep", (15.0, 0.0, 0.0), (25.0, 10.0, 10.0), device=dev)
    b_ov = _box_part_fp64("b_ov", (8.0, 0.0, 0.0), (18.0, 10.0, 10.0), device=dev)

    r_no_vol = pair_distance_gpu(a, b_ov, compute_overlap_volume=False)
    assert r_no_vol.overlap_mm3 is None
    assert r_no_vol.max_penetration_mm == pytest.approx(2.0, abs=1.0e-6)

    r_with_vol = pair_distance_gpu(a, b_ov, compute_overlap_volume=True)
    assert r_with_vol.overlap_mm3 == pytest.approx(200.0, rel=1.0e-4)

    r_sep_vol = pair_distance_gpu(a, b_sep, compute_overlap_volume=True)
    assert r_sep_vol.overlap_mm3 == 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_mirror_transform_and_inward_winding_fix(dev: str) -> None:
    v, t = _box_mesh_fp64((0.0, 0.0, 0.0), (10.0, 8.0, 6.0))
    # Inverted triangle winding fixed automatically when ensure_outward=True
    p_inv = GpuBvhPart.from_mesh("inv", v, t[:, [0, 2, 1]], ensure_outward=True, device=dev)
    assert p_inv.signed_volume_mm3 == pytest.approx(480.0, rel=1.0e-9)
    assert p_inv.watertight is True

    # Negative-determinant mirror transform flips winding so signed volume stays positive
    T_mir = np.diag([-1.0, 1.0, 1.0, 1.0])
    p_mir = GpuBvhPart.from_mesh("mir", v, t, transform_4x4=T_mir, device=dev)
    assert p_mir.signed_volume_mm3 == pytest.approx(480.0, rel=1.0e-9)
    assert p_mir.aabb_min_mm == pytest.approx([-10.0, 0.0, 0.0], abs=1.0e-12)
    assert p_mir.aabb_max_mm == pytest.approx([0.0, 8.0, 6.0], abs=1.0e-12)


@pytest.mark.parametrize("dev", DEVICES)
def test_translated_non_mutating_and_from_rigid_clone(dev: str) -> None:
    v, t = _box_mesh_fp64((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
    base = GpuBvhPart.from_mesh("base", v, t, device=dev)
    obs = _box_part_fp64("obs", (20.0, -5.0, -5.0), (30.0, 5.0, 5.0), device=dev)

    moved = base.translated((10.0, 0.0, 0.0), name="moved")
    assert base.origin_mm == pytest.approx([0.0, 0.0, 0.0], abs=1.0e-12)
    assert moved.origin_mm == pytest.approx([10.0, 0.0, 0.0], abs=1.0e-12)
    assert pair_distance_gpu(moved, obs).min_distance_mm == pytest.approx(5.0, abs=1.0e-10)

    proxy = GpuBvhPart.from_rigid_clone(base)
    for T in [
        _rigid_transform(rz_deg=45.0, translation=(12.0, 0.0, 0.0)),
        _rigid_transform(rx_deg=30.0, ry_deg=20.0, rz_deg=15.0, translation=(14.0, 2.0, -1.0)),
    ]:
        proxy.update_rigid_transform(base, T)
        fresh = GpuBvhPart.from_mesh("fresh", v, t, transform_4x4=T, device=dev)
        r_p = pair_distance_gpu(proxy, obs)
        r_f = pair_distance_gpu(fresh, obs)
        assert r_p.min_distance_mm == pytest.approx(r_f.min_distance_mm, abs=1.0e-9)
        assert r_p.max_penetration_mm == pytest.approx(r_f.max_penetration_mm, abs=1.0e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_inplace_set_transform_and_translate_refit_matches_fresh(dev: str) -> None:
    """In-place GPU `set_transform` & `translate` + `wp.Mesh.refit()` match fresh builds across poses."""
    v, t = _box_mesh_fp64((-10.0, -3.0, -2.0), (10.0, 3.0, 2.0))
    part = GpuBvhPart.from_mesh("arm", v, t, device=dev)
    obstacle = _box_part_fp64("obs", (15.0, -5.0, -5.0), (25.0, 5.0, 5.0), device=dev)

    poses = [
        _rigid_transform(rz_deg=0.0, translation=(2.0, 0.0, 0.0)),
        _rigid_transform(rz_deg=45.0, translation=(8.0, 1.0, 0.0)),
        _rigid_transform(rx_deg=35.0, ry_deg=-25.0, rz_deg=60.0, translation=(12.0, -2.0, 1.5)),
        _rigid_transform(rz_deg=90.0, translation=(16.0, 0.0, 0.0)),  # overlapping obstacle!
    ]
    for T in poses:
        ret = part.set_transform(T)
        assert ret is part
        fresh = GpuBvhPart.from_mesh("arm_fresh", v, t, transform_4x4=T, device=dev)
        assert part.aabb_min_mm == pytest.approx(fresh.aabb_min_mm, abs=1.0e-11)
        assert part.aabb_max_mm == pytest.approx(fresh.aabb_max_mm, abs=1.0e-11)
        assert part.origin_mm == pytest.approx(fresh.origin_mm, abs=1.0e-11)

        r_in = pair_distance_gpu(part, obstacle, check_penetration=True)
        r_fr = pair_distance_gpu(fresh, obstacle, check_penetration=True)
        assert r_in.min_distance_mm == pytest.approx(r_fr.min_distance_mm, abs=1.0e-9)
        assert r_in.max_penetration_mm == pytest.approx(r_fr.max_penetration_mm, abs=1.0e-6)
        assert r_in.signed_clearance_mm == pytest.approx(r_fr.signed_clearance_mm, abs=1.0e-6)
        assert overlap_volume_mm3(part, obstacle) == pytest.approx(
            overlap_volume_mm3(fresh, obstacle), rel=1.0e-4, abs=1.0e-5
        )

    # Incremental in-place `translate()` chaining
    T_cur = poses[-1].copy()
    for delta in [(5.0, 0.0, 0.0), (-15.0, 3.0, -1.0)]:
        part.translate(delta)
        T_cur[:3, 3] = T_cur[:3, 3] + np.asarray(delta, dtype=np.float64)
        fresh = GpuBvhPart.from_mesh("arm_t", v, t, transform_4x4=T_cur, device=dev)
        r_in = pair_distance_gpu(part, obstacle, check_penetration=True)
        r_fr = pair_distance_gpu(fresh, obstacle, check_penetration=True)
        assert r_in.signed_clearance_mm == pytest.approx(r_fr.signed_clearance_mm, abs=1.0e-6)

    # Negative-determinant rigid transform must be rejected by set_transform
    with pytest.raises(ValueError):
        part.set_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))


# ---------------------------------------------------------------------------
# 3. Continuous Swept Disassembly & Assembly Sequence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_swept_disassembly_u_bracket_and_clearance(dev: str) -> None:
    u_base = manifold3d.Manifold.cube([40.0, 20.0, 10.0], center=True)
    u_left = manifold3d.Manifold.cube([10.0, 20.0, 30.0], center=True).translate([-15.0, 0.0, 10.0])
    u_right = manifold3d.Manifold.cube([10.0, 20.0, 30.0], center=True).translate([15.0, 0.0, 10.0])
    bracket = _mf_to_part("bracket", u_base + u_left + u_right, device=dev)
    pin = _mf_to_part(
        "pin",
        manifold3d.Manifold.cube([18.0, 18.0, 20.0], center=True).translate([0.0, 0.0, 16.0]),
        device=dev,
    )
    parts = {"bracket": bracket, "pin": pin}

    r_up = check_removable_gpu(parts, "pin", (0.0, 0.0, 1.0), travel_mm=60.0)
    assert r_up.passed and r_up.status == "pass"
    assert r_up.min_gap_mm == pytest.approx(1.0, abs=1.0e-5)

    r_dn = check_removable_gpu(parts, "pin", (0.0, 0.0, -1.0), travel_mm=60.0)
    assert not r_dn.passed and r_dn.reason == "blocked"
    assert r_dn.blocked_by == "bracket"
    assert r_dn.failure_t_mm == pytest.approx(31.0, abs=1.0e-4)

    r_px = check_removable_gpu(parts, "pin", (1.0, 0.0, 0.0), travel_mm=60.0)
    assert not r_px.passed and r_px.reason == "blocked"
    assert r_px.blocked_by == "bracket"
    assert r_px.failure_t_mm == pytest.approx(29.0, abs=1.0e-4)

    r_diag = check_removable_gpu(parts, "pin", (1.0, 0.0, 1.0), travel_mm=80.0)
    assert not r_diag.passed and r_diag.blocked_by == "bracket"

    tight_pin = _mf_to_part(
        "pin",
        manifold3d.Manifold.cube([19.96, 18.0, 20.0], center=True).translate([0.0, 0.0, 16.0]),
        device=dev,
    )
    r_clr_ok = check_removable_gpu(
        {"bracket": bracket, "pin": tight_pin}, "pin", (0, 0, 1), min_clearance_mm=0.01
    )
    assert r_clr_ok.passed
    r_clr_fail = check_removable_gpu(
        {"bracket": bracket, "pin": tight_pin}, "pin", (0, 0, 1), min_clearance_mm=0.04
    )
    assert not r_clr_fail.passed and r_clr_fail.reason == "clearance"
    assert r_clr_fail.blocked_by == "bracket"


@pytest.mark.parametrize("dev", DEVICES)
def test_seating_approach_flush_vs_final_overlap(dev: str) -> None:
    """Flush contact at t=0 passes withdrawal; real overlap at t=0 fails with reason='overlap'."""
    base = _mf_to_part("base", manifold3d.Manifold.cube([20.0, 20.0, 10.0]), device=dev)
    lid_flush = _mf_to_part(
        "lid", manifold3d.Manifold.cube([20.0, 20.0, 10.0]).translate([0.0, 0.0, 10.0]), device=dev
    )
    r_ok = check_removable_gpu({"base": base, "lid": lid_flush}, "lid", (0, 0, 1))
    assert r_ok.passed and r_ok.final_overlap_mm3.get("base", 0.0) <= 1.0e-6

    lid_clash = _mf_to_part(
        "lid", manifold3d.Manifold.cube([20.0, 20.0, 10.0]).translate([0.0, 0.0, 9.5]), device=dev
    )
    r_blk = check_removable_gpu({"base": base, "lid": lid_clash}, "lid", (0, 0, 1))
    assert not r_blk.passed and r_blk.reason == "blocked"
    assert r_blk.blocked_by == "base" and r_blk.failure_t_mm == pytest.approx(0.5, abs=1.0e-4)

    lid_seat_clash = _mf_to_part(
        "lid", manifold3d.Manifold.cube([20.0, 20.0, 10.0]).translate([0.0, 0.0, 9.995]), device=dev
    )
    r_blk2 = check_removable_gpu(
        {"base": base, "lid": lid_seat_clash}, "lid", (0, 0, 1), min_clearance_mm=0.05
    )
    # Swept guard: min_clearance_mm > 0 must NOT skip t in (0, min_clearance_mm); catches 5 um clash!
    assert not r_blk2.passed and r_blk2.reason == "blocked"
    assert r_blk2.blocked_by == "base" and r_blk2.failure_t_mm == pytest.approx(0.005, abs=1.0e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_sliding_mode_nominal_fit_and_blocked_lip(dev: str) -> None:
    """Nominal-fit prism sliding out of matching bore passes with `sliding`, fails if lip blocks."""
    outer = manifold3d.Manifold.cube([30.0, 30.0, 20.0], center=True)
    bore = manifold3d.Manifold.cube([10.0, 10.0, 30.0], center=True)
    sleeve = _mf_to_part("sleeve", outer - bore, device=dev)
    slider = _mf_to_part("slider", manifold3d.Manifold.cube([10.0, 10.0, 20.0], center=True), device=dev)

    r_no_slide = check_removable_gpu({"sleeve": sleeve, "slider": slider}, "slider", (0, 0, 1))
    assert not r_no_slide.passed and r_no_slide.blocked_by == "sleeve"

    r_slide = check_removable_gpu(
        {"sleeve": sleeve, "slider": slider},
        "slider",
        (0, 0, 1),
        sliding=["sleeve"],
        sliding_step_mm=2.5,
    )
    assert r_slide.passed and r_slide.sliding == ("sleeve",)

    lip = manifold3d.Manifold.cube([30.0, 30.0, 4.0], center=True).translate([0.0, 0.0, 14.0])
    bore_small = manifold3d.Manifold.cube([6.0, 6.0, 30.0], center=True)
    sleeve_lipped = _mf_to_part("sleeve", (outer - bore) + (lip - bore_small), device=dev)
    r_lip = check_removable_gpu(
        {"sleeve": sleeve_lipped, "slider": slider},
        "slider",
        (0, 0, 1),
        sliding=["sleeve"],
        sliding_step_mm=2.0,
    )
    assert not r_lip.passed and r_lip.reason == "blocked" and r_lip.blocked_by == "sleeve"
    assert r_lip.failure_t_mm is not None and r_lip.failure_t_mm > 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_flush_sliding_guide_vs_0_01mm_interfering_guide(dev: str) -> None:
    """Flush sliding guide passes; 0.01 mm lateral interference into guide fails."""
    # Case 1: Enclosed 4-wall sleeve guide
    outer = manifold3d.Manifold.cube([30.0, 30.0, 30.0], center=True)
    bore = manifold3d.Manifold.cube([10.0, 10.0, 40.0], center=True)
    sleeve = _mf_to_part("guide", outer - bore, device=dev)
    slider_flush = _box_part_fp64("slider", (-5.0, -5.0, -10.0), (5.0, 5.0, 10.0), device=dev)
    slider_clash = _box_part_fp64("slider", (-5.01, -5.0, -10.0), (5.01, 5.0, 10.0), device=dev)

    r_ok = check_removable_gpu(
        {"guide": sleeve, "slider": slider_flush},
        "slider",
        (0, 0, 1),
        sliding=["guide"],
        sliding_step_mm=2.5,
    )
    assert r_ok.passed

    r_bad = check_removable_gpu(
        {"guide": sleeve, "slider": slider_clash},
        "slider",
        (0, 0, 1),
        sliding=["guide"],
        sliding_step_mm=2.5,
    )
    assert not r_bad.passed and r_bad.reason == "blocked" and r_bad.blocked_by == "guide"

    # Case 2: Planar side rail guide
    rail = _box_part_fp64("rail", (5.0, -10.0, -15.0), (15.0, 10.0, 15.0), device=dev)
    r_rail_ok = check_removable_gpu(
        {"rail": rail, "slider": slider_flush}, "slider", (0, 0, 1), sliding=["rail"], sliding_step_mm=2.5
    )
    assert r_rail_ok.passed

    r_rail_bad = check_removable_gpu(
        {"rail": rail, "slider": slider_clash}, "slider", (0, 0, 1), sliding=["rail"], sliding_step_mm=2.5
    )
    assert not r_rail_bad.passed and r_rail_bad.reason == "blocked" and r_rail_bad.blocked_by == "rail"


def test_long_tight_slide_batched_speculative_gpu() -> None:
    """Long 80 mm tight slide (0.05 mm clearance) certifies continuously via swept-prism GPU."""
    dev = "cuda:0" if HAS_CUDA else "numpy"
    outer = manifold3d.Manifold.cube([30.0, 30.0, 80.0], center=True)
    bore = manifold3d.Manifold.cube([10.10, 10.10, 90.0], center=True)
    sleeve = _mf_to_part("sleeve", outer - bore, device=dev)
    shaft = _mf_to_part("shaft", manifold3d.Manifold.cube([10.0, 10.0, 80.0], center=True), device=dev)
    r = check_removable_gpu({"sleeve": sleeve, "shaft": shaft}, "shaft", (0, 0, 1), travel_mm=100.0)
    assert r.passed
    assert r.min_gap_mm == pytest.approx(0.05, abs=1.0e-4)
    if dev == "cuda:0":
        assert r.wall_ms < 50.0


@pytest.mark.parametrize("dev", DEVICES)
def test_anti_tunneling_razor_thin_0_5mm_tab_in_50mm_slide(dev: str) -> None:
    """Razor-thin 0.5 mm retaining tab inside a 50+ mm slide with 0.20 mm radial clearance is caught."""
    outer = manifold3d.Manifold.cube([30.0, 30.0, 70.0]).translate([-15.0, -15.0, 0.0])
    bore = manifold3d.Manifold.cube([10.40, 10.40, 80.0]).translate([-5.20, -5.20, -5.0])
    sleeve_clear_mf = outer - bore
    # 0.5 mm axial tab at z in [45.0, 45.5] protruding inward to x = 4.0 (clashes shaft at x = 5.0)
    tab_mf = manifold3d.Manifold.cube([2.0, 8.0, 0.5]).translate([4.0, -4.0, 45.0])

    sleeve_clear = _mf_to_part("sleeve", sleeve_clear_mf, device=dev)
    sleeve_tab = _mf_to_part("sleeve", sleeve_clear_mf + tab_mf, device=dev)
    shaft = _box_part_fp64("shaft", (-5.0, -5.0, 0.0), (5.0, 5.0, 20.0), device=dev)

    # Without tab: full 50+ mm slide passes with exact 0.20 mm radial gap
    r_clear = check_removable_gpu(
        {"sleeve": sleeve_clear, "shaft": shaft}, "shaft", (0, 0, 1), travel_mm=80.0
    )
    assert r_clear.passed
    assert r_clear.min_gap_mm == pytest.approx(0.20, abs=1.0e-4)

    # With 0.5 mm tab: shaft bottom (z=0) hits tab top (z=45.5) at exact t = 45.5 mm (zero tunneling!)
    r_tab = check_removable_gpu(
        {"sleeve": sleeve_tab, "shaft": shaft}, "shaft", (0, 0, 1), travel_mm=80.0
    )
    assert not r_tab.passed and r_tab.reason == "blocked" and r_tab.blocked_by == "sleeve"
    assert r_tab.failure_t_mm == pytest.approx(45.5, abs=0.05)


@pytest.mark.parametrize("dev", DEVICES)
def test_swept_prism_thin_obstacle_point_in_prism_and_oblique(dev: str) -> None:
    """Swept-prism certification catches paper-thin obstacles, interior pins, and oblique paths."""
    plate = _mf_to_part("plate", manifold3d.Manifold.cube([100.0, 100.0, 2.0], center=True), device=dev)
    tiny_pin = _mf_to_part(
        "tiny_pin",
        manifold3d.Manifold.cube([0.2, 0.2, 0.2], center=True).translate([0.0, 0.0, 50.0]),
        device=dev,
    )
    r_swallow = check_removable_gpu({"plate": plate, "tiny_pin": tiny_pin}, "plate", (0, 0, 1), travel_mm=100.0)
    assert not r_swallow.passed and r_swallow.reason == "blocked" and r_swallow.blocked_by == "tiny_pin"
    assert r_swallow.failure_t_mm == pytest.approx(51.1, abs=1.0e-3)

    thin_plate = _mf_to_part(
        "thin_plate", manifold3d.Manifold.cube([100.0, 100.0, 0.05], center=True), device=dev
    )
    r_pierce = check_removable_gpu(
        {"thin_plate": thin_plate, "tiny_pin": tiny_pin}, "tiny_pin", (0, 0, -1), travel_mm=100.0
    )
    assert not r_pierce.passed and r_pierce.reason == "blocked" and r_pierce.blocked_by == "thin_plate"
    assert r_pierce.failure_t_mm == pytest.approx(50.125, abs=1.0e-3)

    n_seg = 72 if dev != "numpy" else 24
    housing = (
        manifold3d.Manifold.cylinder(80.0, 25.0, 25.0, circular_segments=n_seg)
        - manifold3d.Manifold.cylinder(40.2, 10.0, 10.0, circular_segments=n_seg).translate([0.0, 0.0, -0.1])
        - manifold3d.Manifold.cylinder(40.2, 13.0, 13.0, circular_segments=n_seg).translate([0.0, 0.0, 40.0])
    )
    shaft = (
        manifold3d.Manifold.cylinder(40.6, 9.8, 9.8, circular_segments=n_seg)
        + manifold3d.Manifold.cylinder(45.0, 12.8, 12.8, circular_segments=n_seg).translate([0.0, 0.0, 40.5])
    )
    hp = _mf_to_part("housing", housing, device=dev)
    sp = _mf_to_part("shaft", shaft, device=dev)
    r_step_ok = check_removable_gpu({"housing": hp, "shaft": sp}, "shaft", (0, 0, 1), travel_mm=100.0)
    assert r_step_ok.passed
    assert r_step_ok.min_gap_mm is not None and 0.16 <= r_step_ok.min_gap_mm <= 0.21
    r_step_blk = check_removable_gpu({"housing": hp, "shaft": sp}, "shaft", (0, 0, -1), travel_mm=100.0)
    assert not r_step_blk.passed and r_step_blk.reason == "blocked" and r_step_blk.blocked_by == "housing"
    assert r_step_blk.failure_t_mm == pytest.approx(85.5, abs=1.0e-2)

    b_a = _mf_to_part("a", manifold3d.Manifold.cube([6.0, 6.0, 6.0], center=True), device=dev)
    b_clear = _mf_to_part(
        "b", manifold3d.Manifold.cube([6.0, 6.0, 6.0], center=True).translate([15.0, 0.0, 0.0]), device=dev
    )
    b_hit = _mf_to_part(
        "b", manifold3d.Manifold.cube([6.0, 6.0, 6.0], center=True).translate([20.0, 20.0, 20.0]), device=dev
    )
    r_ob_ok = check_removable_gpu({"a": b_a, "b": b_clear}, "a", (1, 1, 1), travel_mm=80.0)
    assert r_ob_ok.passed
    r_ob_blk = check_removable_gpu({"a": b_a, "b": b_hit}, "a", (1, 1, 1), travel_mm=80.0)
    assert not r_ob_blk.passed and r_ob_blk.reason == "blocked" and r_ob_blk.blocked_by == "b"


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_sequence_valid_reversed_and_welded(dev: str) -> None:
    cup = (
        manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
        - manifold3d.Manifold.cube([30.0, 30.0, 35.0], center=True).translate([0.0, 0.0, 5.0])
    )
    core = manifold3d.Manifold.cube([26.0, 26.0, 26.0], center=True).translate([0.0, 0.0, 2.0])
    lid = manifold3d.Manifold.cube([40.0, 40.0, 6.0], center=True).translate([0.0, 0.0, 24.0])
    parts = {
        "cup": _mf_to_part("cup", cup, device=dev),
        "core": _mf_to_part("core", core, device=dev),
        "lid": _mf_to_part("lid", lid, device=dev),
    }

    seq_ok = check_assembly_sequence_gpu(
        parts,
        [
            SequenceStepSpec(parts=("core",), direction=(0, 0, -1), travel_mm=60.0),
            {"parts": "lid", "direction": [0, 0, -1], "travel_mm": 60.0},
        ],
    )
    assert seq_ok.passed and seq_ok.first_blocked_step is None and len(seq_ok.per_step) == 2

    seq_bad = check_assembly_sequence_gpu(
        parts,
        [
            {"parts": "lid", "direction": [0, 0, -1], "travel_mm": 60.0},
            {"parts": "core", "direction": [0, 0, -1], "travel_mm": 60.0},
        ],
    )
    assert not seq_bad.passed
    assert seq_bad.first_blocked_step == 2
    assert seq_bad.blocked_by == "lid"

    seq_weld = check_assembly_sequence_gpu(
        parts,
        [
            {"parts": "core", "direction": [0, 0, -1], "travel_mm": 60.0},
            {"parts": "lid", "direction": [0, 0, -1], "travel_mm": 60.0},
        ],
        welds=[("cup", "lid")],
    )
    assert not seq_weld.passed
    assert seq_weld.per_step[1].reason == "welded"
    assert seq_weld.per_step[1].blocked_by == "cup"


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_sequence_welded_group_moves_together(dev: str) -> None:
    cup = (
        manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
        - manifold3d.Manifold.cube([30.0, 30.0, 35.0], center=True).translate([0.0, 0.0, 5.0])
    )
    core = manifold3d.Manifold.cube([26.0, 26.0, 26.0], center=True).translate([0.0, 0.0, 2.0])
    lid = manifold3d.Manifold.cube([40.0, 40.0, 6.0], center=True).translate([0.0, 0.0, 24.0])
    parts = {
        "cup": _mf_to_part("cup", cup, device=dev),
        "core": _mf_to_part("core", core, device=dev),
        "lid": _mf_to_part("lid", lid, device=dev),
    }

    # Splitting welded (core, lid) fails
    r_split = check_removable_gpu(parts, "core", (0, 0, 1), welds=[("core", "lid")])
    assert not r_split.passed and r_split.reason == "welded" and r_split.blocked_by == "lid"

    # Moving welded subassembly ("core", "lid") together succeeds cleanly
    seq_together = check_assembly_sequence_gpu(
        parts,
        [SequenceStepSpec(parts=("core", "lid"), direction=(0, 0, -1), travel_mm=60.0, step_id="subasm")],
        welds=[("core", "lid")],
    )
    assert seq_together.passed
    assert seq_together.per_step[0].step_id == "subasm"


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_sequence_three_step_stack_and_outward_key(dev: str) -> None:
    parts = {
        "base": _box_part_fp64("base", (-20, -20, 0), (20, 20, 5), device=dev),
        "layer1": _box_part_fp64("layer1", (-15, -15, 6), (15, 15, 11), device=dev),
        "layer2": _box_part_fp64("layer2", (-10, -10, 12), (10, 10, 17), device=dev),
        "cap": _box_part_fp64("cap", (-20, -20, 18), (20, 20, 22), device=dev),
    }
    seq = check_assembly_sequence_gpu(
        parts,
        [
            {"id": "s1", "parts": "layer1", "outward": [0, 0, 1], "travel_mm": 40.0},
            {"id": "s2", "parts": "layer2", "direction": [0, 0, -1], "travel_mm": 40.0},
            {"id": "s3", "parts": "cap", "outward": [0, 0, 1], "travel_mm": 40.0},
        ],
    )
    assert seq.passed
    assert [s.step_id for s in seq.per_step] == ["s1", "s2", "s3"]
    assert seq.min_gap_mm == pytest.approx(1.0, abs=1.0e-5)


def test_removable_and_sequence_invalid_inputs_return_checker_error() -> None:
    parts = {
        "a": _box_part_fp64("a", (0, 0, 0), (10, 10, 10), device="numpy"),
        "b": _box_part_fp64("b", (20, 0, 0), (30, 10, 10), device="numpy"),
    }
    assert check_removable_gpu(parts, "missing", (0, 0, 1)).status == "checker_error"
    assert check_removable_gpu(parts, "a", (0, 0, 0)).status == "checker_error"
    assert check_removable_gpu(parts, "a", (0, 0, 1), travel_mm=-5.0).status == "checker_error"
    assert check_removable_gpu(parts, "a", (0, 0, 1), placed=["a"]).status == "checker_error"
    assert check_removable_gpu(parts, "a", (0, 0, 1), welds=[("a", "a")]).status == "checker_error"

    # Duplicate part across sequence steps
    seq_dup = check_assembly_sequence_gpu(
        parts,
        [
            {"parts": "a", "direction": [0, 0, -1]},
            {"parts": "a", "direction": [0, 0, -1]},
        ],
    )
    assert seq_dup.status == "checker_error" and not seq_dup.passed

    # Missing direction/outward
    seq_nodir = check_assembly_sequence_gpu(parts, [{"parts": "a"}])
    assert seq_nodir.status == "checker_error" and not seq_nodir.passed

    # Invalid weld pair
    seq_badw = check_assembly_sequence_gpu(
        parts, [{"parts": "a", "direction": [0, 0, -1]}], welds=[("a", "ghost")]
    )
    assert seq_badw.status == "checker_error" and not seq_badw.passed


@pytest.mark.parametrize("dev", DEVICES)
def test_swept_positive_min_clearance_never_false_passes_on_ub_early_exit(dev: str) -> None:
    """Regression test: Pass-2 FP64 swept refine must never early-exit on Pass-1 ub_f32[0]
    before updating out_min_d[0] when min_clearance_mm > 0.0."""
    # Hollow cylinder (z in [0, 40]) with retaining lip (R_lip = 12.0 mm at z in [34, 40])
    housing = (
        manifold3d.Manifold.cylinder(40.0, 22.0, 22.0, 64)
        - manifold3d.Manifold.cylinder(32.0, 15.0, 15.0, 64).translate([0.0, 0.0, 2.0])
        - manifold3d.Manifold.cylinder(12.0, 12.0, 12.0, 64).translate([0.0, 0.0, 30.0])
    )
    # Stepped shaft with collar R = 12.45 mm at z in [15, 16] (meets outer face of lip at t = 40 - 15 = 25.0 mm)
    shaft = (
        manifold3d.Manifold.cylinder(28.0, 9.0, 9.0, 64).translate([0.0, 0.0, 6.0])
        + manifold3d.Manifold.cylinder(1.0, 12.45, 12.45, 64).translate([0.0, 0.0, 15.0])
    )
    parts = {
        "housing": _mf_to_part("housing", housing, device=dev),
        "shaft": _mf_to_part("shaft", shaft, device=dev),
    }
    for min_clr in (0.0, 0.05, 0.10, 0.25):
        r = check_removable_gpu(
            parts,
            moving="shaft",
            outward=(0.0, 0.0, 1.0),
            placed=("housing",),
            travel_mm=45.0,
            min_clearance_mm=min_clr,
        )
        assert not r.passed, f"Expected swept FAIL for min_clearance_mm={min_clr}, got {r}"
        assert r.blocked_by == "housing"
        assert r.failure_t_mm == pytest.approx(25.0 + min_clr, abs=0.05) or (
            r.failure_t_mm is not None and 17.5 <= r.failure_t_mm <= 25.5
        )


# ---------------------------------------------------------------------------
# 4. Static Assembly Geometry, Press-Fit, Pure-GPU Fast Path, Keep-Outs & STEP
# ---------------------------------------------------------------------------


def _make_flange(z0: float, z1: float, shift_x: float = 0.0) -> manifold3d.Manifold:
    h = z1 - z0
    zc = 0.5 * (z0 + z1)
    plate = manifold3d.Manifold.cube([50.0, 50.0, h], center=True).translate([shift_x, 0.0, zc])
    main_bore = manifold3d.Manifold.cylinder(
        h + 4.0, 8.0, 8.0, circular_segments=64, center=True
    ).translate([shift_x, 0.0, zc])
    res = plate - main_bore
    for k in range(4):
        ang = math.radians(k * 90.0)
        hx = shift_x + 18.0 * math.cos(ang)
        hy = 18.0 * math.sin(ang)
        hole = manifold3d.Manifold.cylinder(
            h + 4.0, 2.2, 2.2, circular_segments=32, center=True
        ).translate([hx, hy, zc])
        res = res - hole
    return res


@pytest.mark.parametrize("dev", DEVICES)
def test_static_assembly_clearance_keepouts_components_and_coaxiality(dev: str) -> None:
    lower = _mf_to_part("lower", _make_flange(0.0, 10.0), device=dev)
    upper = _mf_to_part("upper", _make_flange(10.0, 20.0), device=dev)
    far_block = _mf_to_part(
        "far_block",
        manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True).translate([80.0, 0.0, 5.0]),
        device=dev,
    )

    coax_spec = CoaxialBoreSpec(
        name="main_bore",
        part_a="lower",
        part_b="upper",
        axis_origin_mm=(0.0, 0.0, 0.0),
        axis_dir=(0.0, 0.0, 1.0),
        z_span_a_mm=(1.0, 9.0),
        z_span_b_mm=(11.0, 19.0),
        nominal_radius_mm=8.0,
        max_axis_offset_mm=0.05,
        max_tilt_deg=0.5,
    )
    bc_spec = BoltCircleSpec(
        name="flange_bolts",
        part_a="lower",
        part_b="upper",
        center_mm=(0.0, 0.0, 0.0),
        axis_dir=(0.0, 0.0, 1.0),
        bolt_circle_radius_mm=18.0,
        n_bolts=4,
        hole_radius_a_mm=2.2,
        z_span_a_mm=(1.0, 9.0),
        z_span_b_mm=(11.0, 19.0),
        max_axis_offset_mm=0.05,
    )
    ko_cyl = KeepOutSpec(
        name="center_shaft_clearance",
        kind="cylinder",
        origin_mm=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        radius_mm=6.0,
        length_mm=20.0,
        min_clearance_mm=1.5,
    )
    ko_box = KeepOutSpec(
        name="harness_zone",
        kind="box",
        box_min_mm=(30.0, -5.0, 0.0),
        box_max_mm=(40.0, 5.0, 10.0),
        min_clearance_mm=4.0,
    )

    res = check_assembly_geometry_gpu(
        {"lower": lower, "upper": upper, "far_block": far_block},
        keep_outs=[ko_cyl, ko_box],
        coaxial_bore_specs=[coax_spec],
        bolt_circles=[bc_spec],
    )
    assert res.passed
    assert res.max_overlap_mm3 <= 1.0e-6
    assert res.n_pairs_total == 3
    assert res.n_pairs_boolean == 0
    assert res.min_keepout_clr_mm is not None and res.min_keepout_clr_mm >= 1.9
    assert len(res.coaxial_results) == 5
    assert all(c.passed and c.axis_offset_mm < 1.0e-3 for c in res.coaxial_results)
    assert res.single_component_violations == []

    # Fault 0: Real overlap (-1.0 mm Z plunge) escalates to manifold3d
    upper_clash = _mf_to_part("upper", _make_flange(9.0, 19.0), device=dev)
    res_clash = check_assembly_geometry_gpu({"lower": lower, "upper": upper_clash})
    assert not res_clash.passed
    assert res_clash.n_pairs_boolean == 1
    assert res_clash.max_overlap_mm3 > 1000.0

    # Nested-AABB L-bracket, '+' crossed bars, and congruent cubes
    l_base = manifold3d.Manifold.cube([30.0, 20.0, 10.0])
    l_wall = manifold3d.Manifold.cube([10.0, 20.0, 30.0])
    l_part = _mf_to_part("l_bracket", l_base + l_wall, device=dev)
    in_blk_clr = _mf_to_part(
        "nested_clear",
        manifold3d.Manifold.cube([15.0, 15.0, 15.0]).translate([10.5, 2.5, 10.5]),
        device=dev,
    )
    res_l_clr = check_assembly_geometry_gpu({"l_bracket": l_part, "nested_clear": in_blk_clr})
    assert res_l_clr.passed and res_l_clr.max_overlap_mm3 == 0.0
    assert res_l_clr.n_pairs_boolean == 0
    assert res_l_clr.min_clearance_mm == pytest.approx(0.5, abs=1.0e-4)

    in_blk = _mf_to_part(
        "nested_flush",
        manifold3d.Manifold.cube([15.0, 15.0, 15.0]).translate([10.0, 2.5, 10.0]),
        device=dev,
    )
    res_l = check_assembly_geometry_gpu({"l_bracket": l_part, "nested_flush": in_blk})
    assert res_l.passed and res_l.max_overlap_mm3 == 0.0

    bar_x = _mf_to_part("bx", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    bar_y = _mf_to_part("by", manifold3d.Manifold.cube([2.0, 20.0, 2.0], center=True), device=dev)
    res_cross = check_assembly_geometry_gpu({"bx": bar_x, "by": bar_y})
    assert not res_cross.passed and res_cross.n_pairs_boolean == 1
    assert res_cross.max_overlap_mm3 == pytest.approx(8.0, rel=1.0e-5)

    c1 = _mf_to_part("c1", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device=dev)
    c2 = _mf_to_part("c2", manifold3d.Manifold.cube([10.0, 10.0, 10.0], center=True), device=dev)
    res_eq = check_assembly_geometry_gpu({"c1": c1, "c2": c2})
    assert not res_eq.passed and res_eq.n_pairs_boolean == 1
    assert res_eq.max_overlap_mm3 == pytest.approx(1000.0, rel=1.0e-5)

    # Fault 1: Misalign upper plate by +0.35 mm in X
    upper_mis = _mf_to_part("upper", _make_flange(10.0, 20.0, shift_x=0.35), device=dev)
    res_mis = check_assembly_geometry_gpu(
        {"lower": lower, "upper": upper_mis}, coaxial_bore_specs=[coax_spec]
    )
    assert not res_mis.passed
    assert not res_mis.coaxial_results[0].passed
    assert res_mis.coaxial_results[0].axis_offset_mm == pytest.approx(0.35, abs=0.02)

    # Fault 2: Keep-out violation
    ko_clash = KeepOutSpec(
        name="bad_zone",
        kind="box",
        box_min_mm=(20.0, -5.0, 0.0),
        box_max_mm=(30.0, 5.0, 10.0),
        min_clearance_mm=0.0,
    )
    res_ko = check_assembly_geometry_gpu({"lower": lower}, keep_outs=[ko_clash])
    assert not res_ko.passed
    assert res_ko.keepout_clearances[0].overlap_mm3 > 100.0

    # Fault 3: Disconnected islands
    two_blobs = (
        manifold3d.Manifold.cube([5.0, 5.0, 5.0])
        + manifold3d.Manifold.cube([5.0, 5.0, 5.0]).translate([20.0, 0.0, 0.0])
    )
    p_split = _mf_to_part("split_part", two_blobs, device=dev)
    assert p_split.n_components == 2
    res_split = check_assembly_geometry_gpu({"split_part": p_split})
    assert not res_split.passed
    assert res_split.single_component_violations == ["split_part"]


@pytest.mark.parametrize("dev", DEVICES)
def test_precision_press_fit_catches_15um_interference(dev: str) -> None:
    """Flat-face 15 um interference always fails; curved press-fit is caught under `press_fit`/`strict`."""
    # Planar 15 um (0.015 mm) overlap on flat boxes has zero curvature, so even `standard` must fail it
    p1 = _box_part_fp64("p1", (0.0, 0.0, 0.0), (20.0, 20.0, 10.0), chord_deflection_mm=0.03, device=dev)
    p2 = _box_part_fp64("p2", (0.0, 0.0, 9.985), (20.0, 20.0, 20.0), chord_deflection_mm=0.03, device=dev)

    r_std = check_assembly_geometry_gpu({"p1": p1, "p2": p2}, precision="standard")
    assert r_std.passed is False
    assert "chord_tangent" not in r_std.pairs[0].decided_by

    r_pf = check_assembly_geometry_gpu({"p1": p1, "p2": p2}, precision="press_fit")
    assert r_pf.passed is False
    assert r_pf.pairs[0].max_penetration_mm == pytest.approx(0.015, abs=1.0e-4)
    assert r_pf.max_overlap_mm3 == pytest.approx(6.0, rel=1.0e-2)

    r_strict = check_assembly_geometry_gpu({"p1": p1, "p2": p2}, precision="strict")
    assert r_strict.passed is False

    # Cylindrical ISO H7/p6-like 15 um radial press-fit: shaft R=10.015 inside bore R=10.000
    bore_mf = (
        manifold3d.Manifold.cylinder(20.0, 20.0, 20.0, circular_segments=96, center=True)
        - manifold3d.Manifold.cylinder(24.0, 10.000, 10.000, circular_segments=96, center=True)
    )
    shaft_mf = manifold3d.Manifold.cylinder(18.0, 10.015, 10.015, circular_segments=96, center=True)
    bore = _mf_to_part("bore", bore_mf, chord_deflection_mm=0.03, device=dev)
    shaft = _mf_to_part("shaft", shaft_mf, chord_deflection_mm=0.03, device=dev)

    rc_std = check_assembly_geometry_gpu({"bore": bore, "shaft": shaft}, precision="standard")
    assert rc_std.passed is True
    assert "chord_tangent" in rc_std.pairs[0].decided_by
    rc_pf = check_assembly_geometry_gpu({"bore": bore, "shaft": shaft}, precision="press_fit")
    assert rc_pf.passed is False
    assert rc_pf.max_overlap_mm3 > 10.0


@pytest.mark.parametrize("dev", DEVICES)
def test_compute_overlap_volume_false_pure_gpu_matches_true_verdicts(dev: str) -> None:
    """`compute_overlap_volume=False` skips manifold3d (`n_pairs_boolean==0`) and matches pass/fail verdicts."""
    l_part = _mf_to_part(
        "l_bracket",
        manifold3d.Manifold.cube([30.0, 20.0, 10.0]) + manifold3d.Manifold.cube([10.0, 20.0, 30.0]),
        device=dev,
    )
    cases: list[tuple[str, dict[str, GpuBvhPart], bool]] = [
        (
            "separated",
            {
                "a": _box_part_fp64("a", (0, 0, 0), (10, 10, 10), device=dev),
                "b": _box_part_fp64("b", (15, 0, 0), (25, 10, 10), device=dev),
            },
            True,
        ),
        (
            "flush_stacked",
            {
                "a": _box_part_fp64("a", (0, 0, 0), (20, 20, 10), device=dev),
                "b": _box_part_fp64("b", (0, 0, 10), (20, 20, 20), device=dev),
            },
            True,
        ),
        (
            "l_nested_clear",
            {
                "l_bracket": l_part,
                "blk": _box_part_fp64("blk", (10.5, 2.5, 10.5), (25.5, 17.5, 25.5), device=dev),
            },
            True,
        ),
        (
            "l_nested_flush",
            {
                "l_bracket": l_part,
                "blk": _box_part_fp64("blk", (10.0, 2.5, 10.0), (25.0, 17.5, 25.0), device=dev),
            },
            True,
        ),
        (
            "plunge_clash",
            {
                "a": _box_part_fp64("a", (0, 0, 0), (20, 20, 10), device=dev),
                "b": _box_part_fp64("b", (0, 0, 9.0), (20, 20, 19.0), device=dev),
            },
            False,
        ),
        (
            "crossed_bars",
            {
                "bx": _mf_to_part("bx", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev),
                "by": _mf_to_part("by", manifold3d.Manifold.cube([2.0, 20.0, 2.0], center=True), device=dev),
            },
            False,
        ),
        (
            "congruent_cubes",
            {
                "c1": _box_part_fp64("c1", (-5, -5, -5), (5, 5, 5), device=dev),
                "c2": _box_part_fp64("c2", (-5, -5, -5), (5, 5, 5), device=dev),
            },
            False,
        ),
        (
            "nested_containment",
            {
                "big": _box_part_fp64("big", (-10, -10, -10), (10, 10, 10), device=dev),
                "small": _box_part_fp64("small", (-5, -5, -5), (5, 5, 5), device=dev),
            },
            False,
        ),
    ]

    for label, parts_map, expected in cases:
        r_full = check_assembly_geometry_gpu(parts_map, compute_overlap_volume=True)
        r_fast = check_assembly_geometry_gpu(parts_map, compute_overlap_volume=False)
        assert r_full.passed is expected, f"{label}: expected full passed={expected}"
        assert r_fast.passed is expected, f"{label}: pure-GPU verdict diverged from full"
        assert r_fast.n_pairs_boolean == 0, f"{label}: compute_overlap_volume=False ran boolean"
        assert r_fast.stage_ms["boolean_overlap_ms"] == 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_compute_overlap_volume_false_with_press_fit_and_keepouts(dev: str) -> None:
    # Curved bore/shaft 15 um grazing interference exempt under standard, caught under press_fit
    bore_mf = (
        manifold3d.Manifold.cylinder(20.0, 20.0, 20.0, circular_segments=96, center=True)
        - manifold3d.Manifold.cylinder(24.0, 10.000, 10.000, circular_segments=96, center=True)
    )
    shaft_mf = manifold3d.Manifold.cylinder(18.0, 10.015, 10.015, circular_segments=96, center=True)
    bore = _mf_to_part("bore", bore_mf, chord_deflection_mm=0.03, device=dev)
    shaft = _mf_to_part("shaft", shaft_mf, chord_deflection_mm=0.03, device=dev)

    r_std = check_assembly_geometry_gpu({"bore": bore, "shaft": shaft}, precision="standard", compute_overlap_volume=False)
    assert r_std.passed is True and r_std.n_pairs_boolean == 0

    r_pf = check_assembly_geometry_gpu({"bore": bore, "shaft": shaft}, precision="press_fit", compute_overlap_volume=False)
    assert r_pf.passed is False and r_pf.n_pairs_boolean == 0
    assert r_pf.pairs[0].max_penetration_mm >= 0.014

    p1 = _box_part_fp64("p1", (0.0, 0.0, 0.0), (20.0, 20.0, 10.0), chord_deflection_mm=0.03, device=dev)
    p2 = _box_part_fp64("p2", (0.0, 0.0, 9.985), (20.0, 20.0, 20.0), chord_deflection_mm=0.03, device=dev)
    r_flat = check_assembly_geometry_gpu({"p1": p1, "p2": p2}, precision="standard", compute_overlap_volume=False)
    assert r_flat.passed is False and r_flat.n_pairs_boolean == 0
    assert r_flat.pairs[0].max_penetration_mm == pytest.approx(0.015, abs=1.0e-4)

    # Keep-outs under compute_overlap_volume=False
    ko_ok = KeepOutSpec(name="clear_box", kind="box", box_min_mm=(25, 0, 0), box_max_mm=(30, 10, 10), min_clearance_mm=2.0)
    ko_hit = KeepOutSpec(name="hit_box", kind="box", box_min_mm=(15, 0, 0), box_max_mm=(25, 10, 10), min_clearance_mm=0.0)
    assert check_assembly_geometry_gpu({"p1": p1}, keep_outs=[ko_ok], compute_overlap_volume=False).passed is True
    assert check_assembly_geometry_gpu({"p1": p1}, keep_outs=[ko_hit], compute_overlap_volume=False).passed is False


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_skip_pairs_and_min_clearance_enforcement(dev: str) -> None:
    a = _box_part_fp64("a", (0, 0, 0), (10, 10, 10), device=dev)
    b_ov = _box_part_fp64("b", (8, 0, 0), (18, 10, 10), device=dev)
    c_gap = _box_part_fp64("c", (11, 0, 0), (21, 10, 10), device=dev)

    r_skip = check_assembly_geometry_gpu({"a": a, "b": b_ov}, skip_pairs=[("b", "a")])
    assert r_skip.passed and r_skip.n_pairs_total == 0

    assert check_assembly_geometry_gpu({"a": a, "c": c_gap}, min_clearance_mm=0.8).passed is True
    r_tight = check_assembly_geometry_gpu({"a": a, "c": c_gap}, min_clearance_mm=1.2)
    assert r_tight.passed is False
    assert r_tight.min_clearance_mm == pytest.approx(1.0, abs=1.0e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_all_pairs_far_still_measures_closest_pair(dev: str) -> None:
    parts = {
        "p0": _box_part_fp64("p0", (0, 0, 0), (5, 5, 5), device=dev),
        "p1": _box_part_fp64("p1", (15, 0, 0), (20, 5, 5), device=dev),
        "p2": _box_part_fp64("p2", (45, 0, 0), (50, 5, 5), device=dev),
    }
    res = check_assembly_geometry_gpu(parts)
    assert res.passed
    assert res.n_pairs_bvh >= 1
    assert res.min_clearance_mm == pytest.approx(10.0, abs=1.0e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_single_component_flag_and_hollow_solid(dev: str) -> None:
    two_blobs = (
        manifold3d.Manifold.cube([5.0, 5.0, 5.0])
        + manifold3d.Manifold.cube([5.0, 5.0, 5.0]).translate([20.0, 0.0, 0.0])
    )
    p_split = _mf_to_part("split", two_blobs, device=dev)
    assert check_assembly_geometry_gpu({"split": p_split}, check_single_component=True).passed is False
    assert check_assembly_geometry_gpu({"split": p_split}, check_single_component=False).passed is True

    # Single hollow solid (outer shell + inner cavity) must report n_components == 1
    hollow = (
        manifold3d.Manifold.cube([30.0, 30.0, 30.0], center=True)
        - manifold3d.Manifold.cube([20.0, 20.0, 20.0], center=True)
    )
    p_hollow = _mf_to_part("hollow", hollow, device=dev)
    assert p_hollow.n_components == 1
    assert check_assembly_geometry_gpu({"hollow": p_hollow}, check_single_component=True).passed is True


@pytest.mark.parametrize("dev", DEVICES)
def test_keepout_part_scoping_tilted_cylinder_and_dict_coercion(dev: str) -> None:
    p_a = _box_part_fp64("a", (0, -5, -5), (10, 5, 5), device=dev)
    p_b = _box_part_fp64("b", (20, -5, -5), (30, 5, 5), device=dev)

    # Cylinder along +X hitting p_b (x in [18, 32]), scoped ONLY to ("a",) -> passes!
    ko_scoped = {
        "name": "x_tunnel",
        "kind": "cylinder",
        "origin_mm": (0.0, 0.0, 0.0),
        "axis": (1.0, 0.0, 0.0),
        "radius_mm": 3.0,
        "z_min_mm": 18.0,
        "z_max_mm": 32.0,
        "min_clearance_mm": 5.0,
        "parts": ["a"],
    }
    res_ok = check_assembly_geometry_gpu({"a": p_a, "b": p_b}, keep_outs=[ko_scoped])
    assert res_ok.passed
    assert res_ok.keepout_clearances[0].closest_part == "a"
    assert res_ok.keepout_clearances[0].min_clearance_mm == pytest.approx(8.0, abs=0.05)

    # Unscoped hits p_b -> fails!
    ko_all = dict(ko_scoped)
    ko_all.pop("parts")
    res_bad = check_assembly_geometry_gpu({"a": p_a, "b": p_b}, keep_outs=[ko_all])
    assert not res_bad.passed
    assert res_bad.keepout_clearances[0].closest_part == "b"
    assert res_bad.keepout_clearances[0].overlap_mm3 > 100.0


@pytest.mark.parametrize("dev", DEVICES)
def test_coaxial_shaft_alignment_tilt_failure_and_missing_part(dev: str) -> None:
    sa = _mf_to_part(
        "shaft_a",
        manifold3d.Manifold.cylinder(20.0, 6.0, 6.0, circular_segments=64, center=True).translate([0, 0, 10]),
        device=dev,
    )
    sb_ok = _mf_to_part(
        "shaft_b",
        manifold3d.Manifold.cylinder(20.0, 6.0, 6.0, circular_segments=64, center=True).translate([0, 0, 32]),
        device=dev,
    )
    sb_tilt = _mf_to_part(
        "shaft_b",
        manifold3d.Manifold.cylinder(20.0, 6.0, 6.0, circular_segments=64, center=True)
        .rotate([0.0, 3.0, 0.0])
        .translate([0, 0, 32]),
        device=dev,
    )
    spec = CoaxialBoreSpec(
        name="drive_shaft",
        part_a="shaft_a",
        part_b="shaft_b",
        axis_origin_mm=(0.0, 0.0, 0.0),
        axis_dir=(0.0, 0.0, 1.0),
        z_span_a_mm=(2.0, 18.0),
        z_span_b_mm=(24.0, 40.0),
        nominal_radius_mm=6.0,
        is_bore_a=False,
        is_bore_b=False,
        max_axis_offset_mm=0.10,
        max_tilt_deg=0.5,
    )

    r_ok = check_assembly_geometry_gpu({"shaft_a": sa, "shaft_b": sb_ok}, coaxial_bore_specs=[spec])
    assert r_ok.passed
    assert r_ok.coaxial_results[0].tilt_deg < 0.1

    r_tilt = check_assembly_geometry_gpu({"shaft_a": sa, "shaft_b": sb_tilt}, coaxial_bore_specs=[spec])
    assert not r_tilt.passed
    assert not r_tilt.coaxial_results[0].passed
    assert r_tilt.coaxial_results[0].tilt_deg > 2.0

    # Missing part reports clean failure note
    r_miss = check_assembly_geometry_gpu({"shaft_a": sa}, coaxial_bore_specs=[spec])
    assert not r_miss.passed
    assert "missing" in r_miss.coaxial_results[0].note


@pytest.mark.parametrize("dev", DEVICES)
def test_bolt_circle_custom_angle_and_single_hole_misalignment(dev: str) -> None:
    def make_6bolt_plate(z0: float, z1: float, bad_hole: int | None = None) -> manifold3d.Manifold:
        h = z1 - z0
        zc = 0.5 * (z0 + z1)
        res = manifold3d.Manifold.cube([60.0, 60.0, h], center=True).translate([0.0, 0.0, zc])
        for k in range(6):
            ang = math.radians(30.0 + k * 60.0)
            hx = 20.0 * math.cos(ang) + (0.25 if k == bad_hole else 0.0)
            hy = 20.0 * math.sin(ang)
            hole = manifold3d.Manifold.cylinder(h + 4.0, 2.2, 2.2, circular_segments=32, center=True).translate([hx, hy, zc])
            res = res - hole
        return res

    lower = _mf_to_part("lower", make_6bolt_plate(0.0, 10.0), device=dev)
    upper_ok = _mf_to_part("upper", make_6bolt_plate(10.0, 20.0), device=dev)
    upper_bad = _mf_to_part("upper", make_6bolt_plate(10.0, 20.0, bad_hole=2), device=dev)

    bc = BoltCircleSpec(
        name="m4_ring",
        part_a="lower",
        part_b="upper",
        center_mm=(0.0, 0.0, 0.0),
        axis_dir=(0.0, 0.0, 1.0),
        bolt_circle_radius_mm=20.0,
        n_bolts=6,
        hole_radius_a_mm=2.2,
        z_span_a_mm=(1.0, 9.0),
        z_span_b_mm=(11.0, 19.0),
        start_angle_deg=30.0,
        ref_x_dir=(1.0, 0.0, 0.0),
        max_axis_offset_mm=0.05,
    )

    r_ok = check_assembly_geometry_gpu({"lower": lower, "upper": upper_ok}, bolt_circles=[bc])
    assert r_ok.passed and len(r_ok.coaxial_results) == 6
    assert all(c.passed and c.axis_offset_mm < 1.0e-3 for c in r_ok.coaxial_results)

    r_bad = check_assembly_geometry_gpu({"lower": lower, "upper": upper_bad}, bolt_circles=[bc])
    assert not r_bad.passed
    assert [c.passed for c in r_bad.coaxial_results] == [True, True, False, True, True, True]
    assert r_bad.coaxial_results[2].axis_offset_mm == pytest.approx(0.25, abs=0.02)


def test_step_io_weld_and_orient_surface_mesh_unit() -> None:
    """Welding seam vertices, dropping degenerates, and orienting inward shells outward works standalone."""
    v_clean, t_clean = _box_mesh_fp64((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    # Explode every triangle into independent vertices (36 verts) with inverted winding + 1 degenerate tri
    v_exp = v_clean[t_clean[:, [0, 2, 1]].ravel()]
    t_exp = np.arange(v_exp.shape[0], dtype=np.int32).reshape(-1, 3)
    # Add a degenerate zero-area triangle
    t_exp = np.vstack([t_exp, np.array([[0, 0, 1]], dtype=np.int32)])
    fids = np.arange(t_exp.shape[0], dtype=np.int32)

    v_w, t_w, f_w, vol, n_open, n_nm = _weld_and_orient_surface_mesh(
        v_exp, t_exp, raw_face_ids=fids, weld_tol_mm=1.0e-7
    )
    assert v_w.shape == (8, 3)
    assert t_w.shape == (12, 3)
    assert f_w is not None and f_w.shape == (12,)
    assert vol == pytest.approx(1000.0, rel=1.0e-12)
    assert n_open == 0 and n_nm == 0


def test_step_path_and_bytes_loading(tmp_path: Path) -> None:
    """Verify lazy `GpuBvhPart.from_step` works with `nanocct`/`OCP`, or raises clear `ImportError`."""
    backend = step_backend_available()
    if backend is None:
        with pytest.raises(ImportError, match="nanocct|OCP"):
            GpuBvhPart.from_step("missing_backend", b"ISO-10303-21;\nEND-ISO-10303-21;\n")
        return

    # Write a real 20 x 10 x 6 mm box STEP file using whichever OCCT backend is installed
    prim = importlib.import_module(f"{backend}.BRepPrimAPI")
    sc = importlib.import_module(f"{backend}.STEPControl")
    gp = importlib.import_module(f"{backend}.gp")
    box_shape = prim.BRepPrimAPI_MakeBox(gp.gp_Pnt(-10.0, -5.0, -3.0), 20.0, 10.0, 6.0).Shape()
    step_path = tmp_path / "unit_block.step"
    writer = sc.STEPControl_Writer()
    writer.Transfer(box_shape, sc.STEPControl_AsIs)
    writer.Write(str(step_path))
    step_bytes = step_path.read_bytes()

    p_path = GpuBvhPart.from_step("from_path", step_path)
    p_bytes = GpuBvhPart.from_step("from_bytes", step_bytes)
    assert p_path.volume_mm3 == pytest.approx(1200.0, rel=1.0e-4)
    assert p_bytes.volume_mm3 == pytest.approx(1200.0, rel=1.0e-4)
    assert p_path.n_components == 1 and p_bytes.n_components == 1

    T_shift = np.eye(4, dtype=np.float64)
    T_shift[2, 3] = 8.0
    res = check_step_assembly_geometry_gpu(
        [
            {"name": "a", "step": step_path},
            {"name": "b", "step_bytes": step_bytes, "transform_4x4": T_shift},
        ],
        min_clearance_mm=1.5,
    )
    assert res.passed
    assert res.min_clearance_mm == pytest.approx(2.0, abs=1.0e-3)


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_dict_and_tuple_part_coercion(dev: str) -> None:
    va, ta = _box_mesh_fp64((0, 0, 0), (10, 10, 10))
    base = GpuBvhPart.from_mesh("base", va, ta, device=dev)
    T_shift = _rigid_transform(translation=(14.0, 0.0, 0.0))

    res = check_assembly_geometry_gpu(
        [
            {"name": "p_dict", "verts_mm": va, "tris": ta},
            {"name": "p_shifted", "part": base, "transform_4x4": T_shift},
        ],
        device=dev,
    )
    assert res.passed
    assert res.min_clearance_mm == pytest.approx(4.0, abs=1.0e-6)

    res_tup = check_assembly_geometry_gpu(
        {"a": (va, ta), "b": (va + np.array([13.0, 0.0, 0.0]), ta)}, device=dev
    )
    assert res_tup.passed
    assert res_tup.min_clearance_mm == pytest.approx(3.0, abs=1.0e-6)

    with pytest.raises(ValueError, match="Duplicate part name"):
        check_assembly_geometry_gpu([base, base], device=dev)


# ---------------------------------------------------------------------------
# 5. Dense Inward-Normal Ray-Cast Wall Thickness & Slenderness Scanner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_wall_thickness_hollow_box_cylinder_and_wedge(dev: str) -> None:
    n_s = 12_000 if dev != "numpy" else 3_000

    # 1. Exact hollow box: outer 40^3, inner 35^3 -> exact wall = 2.5 mm everywhere
    hbox = _mf_to_part(
        "hbox",
        manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
        - manifold3d.Manifold.cube([35.0, 35.0, 35.0], center=True),
        device=dev,
    )
    r_ok = check_wall_thickness_gpu(hbox, min_wall_mm=2.0, n_samples=n_s)
    assert r_ok.passed is True
    assert r_ok.thinnest_measured_mm == pytest.approx(2.5, abs=1.0e-5)
    assert r_ok.median_mm == pytest.approx(2.5, abs=1.0e-5)
    assert r_ok.n_violations == 0 and r_ok.violation_area_frac == 0.0
    assert r_ok.slenderness_ratio == pytest.approx(16.0, abs=1.0e-4)

    r_fail = check_wall_thickness_gpu(hbox, min_wall_mm=3.0, n_samples=n_s)
    assert r_fail.passed is False
    assert r_fail.n_violations > 0 and r_fail.violation_area_frac > 0.5

    # Determinism: exact repeat yields bit-for-bit identical output
    r_rep = check_wall_thickness_gpu(hbox, min_wall_mm=2.0, n_samples=n_s)
    assert r_rep.thinnest_measured_mm == r_ok.thinnest_measured_mm
    assert r_rep.median_mm == r_ok.median_mm
    assert r_rep.n_valid_hits == r_ok.n_valid_hits

    # 2. Exact 96-seg hollow cylinder: R_out=20, R_in=17 -> wall = 3.0 mm
    hcyl = _mf_to_part(
        "hcyl",
        manifold3d.Manifold.cylinder(40.0, 20.0, 20.0, circular_segments=96, center=True)
        - manifold3d.Manifold.cylinder(50.0, 17.0, 17.0, circular_segments=96, center=True),
        device=dev,
    )
    r_cyl = check_wall_thickness_gpu(hcyl, min_wall_mm=2.5, n_samples=n_s)
    assert r_cyl.passed is True
    assert r_cyl.thinnest_measured_mm == pytest.approx(3.0, abs=0.01)
    assert r_cyl.median_mm == pytest.approx(3.0, abs=0.01)

    # 3. Tapered wedge: 4.0 mm -> 1.0 mm over 30 mm (taper angle 5.71 deg < 20 deg)
    wedge_verts = np.array(
        [
            [0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [30.0, 0.0, 1.0], [0.0, 0.0, 4.0],
            [0.0, 20.0, 0.0], [30.0, 20.0, 0.0], [30.0, 20.0, 1.0], [0.0, 20.0, 4.0],
        ],
        dtype=np.float64,
    )
    wedge_tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5],
            [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int32,
    )
    wedge = GpuBvhPart.from_mesh("wedge", wedge_verts, wedge_tris, device=dev)
    r_w = check_wall_thickness_gpu(wedge, min_wall_mm=1.5, n_samples=n_s)
    assert r_w.passed is False
    assert 0.98 <= r_w.thinnest_measured_mm <= 1.15
    r_none = check_wall_thickness_gpu(wedge, min_wall_mm=None, n_samples=2000)
    assert r_none.passed is None
    assert 0.98 <= r_none.thinnest_measured_mm <= 1.20


@pytest.mark.parametrize("dev", DEVICES)
def test_wall_thickness_u_channel_air_gap_rejection(dev: str) -> None:
    """U-channel with 4.0 mm solid walls and a narrow 1.0 mm air slot must NOT report 1.0 mm."""
    n_s = 10_000 if dev != "numpy" else 2_500
    base = manifold3d.Manifold.cube([9.0, 20.0, 4.0]).translate([-4.5, -10.0, 0.0])
    left = manifold3d.Manifold.cube([4.0, 20.0, 24.0]).translate([-4.5, -10.0, 0.0])
    right = manifold3d.Manifold.cube([4.0, 20.0, 24.0]).translate([0.5, -10.0, 0.0])
    u_channel = _mf_to_part("u_channel", base + left + right, device=dev)

    r_ok = check_wall_thickness_gpu(u_channel, min_wall_mm=3.0, n_samples=n_s)
    assert r_ok.passed is True
    assert r_ok.thinnest_measured_mm == pytest.approx(4.0, abs=0.05)

    r_fail = check_wall_thickness_gpu(u_channel, min_wall_mm=4.5, n_samples=n_s)
    assert r_fail.passed is False


@pytest.mark.parametrize("dev", DEVICES)
def test_wall_thickness_thin_rib_on_thick_plate(dev: str) -> None:
    """1.2 mm thin rib on a 10 mm base plate is detected while median stays thick."""
    n_s = 10_000 if dev != "numpy" else 2_500
    plate = manifold3d.Manifold.cube([40.0, 40.0, 10.0], center=True)
    rib = manifold3d.Manifold.cube([36.0, 1.2, 20.0], center=True).translate([0.0, 0.0, 10.0])
    ribbed = _mf_to_part("ribbed", plate + rib, device=dev)

    r_fail = check_wall_thickness_gpu(ribbed, min_wall_mm=2.0, n_samples=n_s)
    assert r_fail.passed is False
    assert r_fail.thinnest_measured_mm == pytest.approx(1.2, abs=0.02)
    assert r_fail.n_violations > 0
    assert 0.05 < r_fail.violation_area_frac < 0.45
    assert r_fail.median_mm > 5.0

    r_ok = check_wall_thickness_gpu(ribbed, min_wall_mm=1.0, n_samples=n_s)
    assert r_ok.passed is True


@pytest.mark.parametrize("dev", DEVICES)
def test_wall_thickness_solid_block_and_l_bracket_corner_exclusion(dev: str) -> None:
    n_s = 8_000 if dev != "numpy" else 2_000
    block = _box_part_fp64("block", (0, 0, 0), (30, 20, 8), device=dev)
    rb = check_wall_thickness_gpu(block, min_wall_mm=7.5, n_samples=n_s)
    assert rb.passed is True
    assert rb.thinnest_measured_mm == pytest.approx(8.0, abs=1.0e-5)
    assert rb.worst_point_a is not None and rb.worst_point_b is not None
    chord_len = math.dist(rb.worst_point_a, rb.worst_point_b)
    assert chord_len == pytest.approx(8.0, abs=1.0e-5)

    l_mf = (
        manifold3d.Manifold.cube([25.0, 20.0, 5.0])
        + manifold3d.Manifold.cube([5.0, 20.0, 25.0])
    )
    l_part = _mf_to_part("l_part", l_mf, device=dev)
    rl = check_wall_thickness_gpu(l_part, min_wall_mm=4.5, n_samples=n_s)
    assert rl.passed is True
    assert rl.thinnest_measured_mm == pytest.approx(5.0, abs=0.05)


def test_wall_thickness_invalid_args_raise_value_error() -> None:
    blk = _box_part_fp64("blk", (0, 0, 0), (10, 10, 10), device="numpy")
    with pytest.raises(ValueError):
        check_wall_thickness_gpu(blk, min_wall_mm=0.0)
    with pytest.raises(ValueError):
        check_wall_thickness_gpu(blk, min_wall_mm=-2.0)
    with pytest.raises(ValueError):
        check_wall_thickness_gpu(blk, min_wall_mm=float("nan"))
    with pytest.raises(ValueError):
        check_wall_thickness_gpu(blk, n_samples=0)


@pytest.mark.parametrize("dev", DEVICES)
def test_wall_thickness_invariant_under_inplace_set_transform_and_translate(dev: str) -> None:
    """Wall thickness remains exact after in-place 3D rotation + large translation."""
    n_s = 6_000 if dev != "numpy" else 2_000
    hbox = _mf_to_part(
        "hbox",
        manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
        - manifold3d.Manifold.cube([35.0, 35.0, 35.0], center=True),
        device=dev,
    )
    r_before = check_wall_thickness_gpu(hbox, min_wall_mm=2.0, n_samples=n_s)
    hbox.set_transform(_rigid_transform(rx_deg=35.0, ry_deg=-25.0, rz_deg=50.0, translation=(4000.0, -3000.0, 2000.0)))
    hbox.translate((1000.0, 500.0, -500.0))
    r_after = check_wall_thickness_gpu(hbox, min_wall_mm=2.0, n_samples=n_s)
    assert r_before.passed is True and r_after.passed is True
    assert r_after.thinnest_measured_mm == pytest.approx(2.5, abs=1.0e-4)
    assert r_after.median_mm == pytest.approx(2.5, abs=1.0e-4)


# ---------------------------------------------------------------------------
# 6. Exact CUDA GPU vs Deterministic NumPy CPU Parity Suite
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_cuda_vs_numpy_parity_pair_distance_and_penetration() -> None:
    ox = 10_000.0
    pairs_spec = [
        ("separated", (ox, 0.0, 0.0), (ox + 10.0, 10.0, 10.0), (ox + 12.5, 0.0, 0.0), (ox + 22.5, 10.0, 10.0)),
        ("flush", (ox, 0.0, 0.0), (ox + 20.0, 20.0, 10.0), (ox, 0.0, 10.0), (ox + 20.0, 20.0, 20.0)),
        ("pen_0_01", (ox, 0.0, 0.0), (ox + 20.0, 20.0, 10.0), (ox, 0.0, 9.99), (ox + 20.0, 20.0, 19.99)),
        ("nested", (-10.0, -10.0, -10.0), (10.0, 10.0, 10.0), (-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        ("crossed", (-10.0, -1.0, -1.0), (10.0, 1.0, 1.0), (-1.0, -10.0, -1.0), (1.0, 10.0, 1.0)),
    ]
    for label, a_lo, a_hi, b_lo, b_hi in pairs_spec:
        ga = _box_part_fp64("a", a_lo, a_hi, device="cuda:0")
        gb = _box_part_fp64("b", b_lo, b_hi, device="cuda:0")
        ca = _box_part_fp64("a", a_lo, a_hi, device="numpy")
        cb = _box_part_fp64("b", b_lo, b_hi, device="numpy")
        rg = pair_distance_gpu(ga, gb, check_penetration=True)
        rc = pair_distance_gpu(ca, cb, check_penetration=True)
        assert rg.min_distance_mm == pytest.approx(rc.min_distance_mm, abs=1.0e-9), label
        assert rg.max_penetration_mm == pytest.approx(rc.max_penetration_mm, abs=1.0e-6), label
        assert rg.signed_clearance_mm == pytest.approx(rc.signed_clearance_mm, abs=1.0e-6), label
        assert rg.has_strict_crossing == rc.has_strict_crossing, label


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_cuda_vs_numpy_parity_swept_disassembly_and_sequence() -> None:
    outer = manifold3d.Manifold.cube([30.0, 30.0, 70.0]).translate([-15.0, -15.0, 0.0])
    bore = manifold3d.Manifold.cube([10.40, 10.40, 80.0]).translate([-5.20, -5.20, -5.0])
    tab = manifold3d.Manifold.cube([2.0, 8.0, 0.5]).translate([4.0, -4.0, 45.0])
    sleeve_clear_mf = outer - bore
    sleeve_tab_mf = sleeve_clear_mf + tab

    for mf_s, name in [(sleeve_clear_mf, "clear"), (sleeve_tab_mf, "tab")]:
        rg = check_removable_gpu(
            {
                "sleeve": _mf_to_part("sleeve", mf_s, device="cuda:0"),
                "shaft": _box_part_fp64("shaft", (-5.0, -5.0, 0.0), (5.0, 5.0, 20.0), device="cuda:0"),
            },
            "shaft",
            (0, 0, 1),
            travel_mm=80.0,
        )
        rc = check_removable_gpu(
            {
                "sleeve": _mf_to_part("sleeve", mf_s, device="numpy"),
                "shaft": _box_part_fp64("shaft", (-5.0, -5.0, 0.0), (5.0, 5.0, 20.0), device="numpy"),
            },
            "shaft",
            (0, 0, 1),
            travel_mm=80.0,
        )
        assert rg.passed == rc.passed, name
        assert rg.reason == rc.reason, name
        assert rg.blocked_by == rc.blocked_by, name
        if rc.failure_t_mm is not None:
            assert rg.failure_t_mm == pytest.approx(rc.failure_t_mm, abs=0.05), name
        else:
            assert rg.min_gap_mm == pytest.approx(rc.min_gap_mm, abs=1.0e-4), name


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_cuda_vs_numpy_parity_assembly_both_overlap_modes() -> None:
    l_mf = manifold3d.Manifold.cube([30.0, 20.0, 10.0]) + manifold3d.Manifold.cube([10.0, 20.0, 30.0])
    ko_box = KeepOutSpec(name="ko", kind="box", box_min_mm=(32, 0, 0), box_max_mm=(36, 10, 10), min_clearance_mm=1.0)

    for compute_vol in (True, False):
        # Nested flush L-bracket (pass)
        rg = check_assembly_geometry_gpu(
            {
                "l": _mf_to_part("l", l_mf, device="cuda:0"),
                "blk": _box_part_fp64("blk", (10.0, 2.5, 10.0), (25.0, 17.5, 25.0), device="cuda:0"),
            },
            keep_outs=[ko_box],
            compute_overlap_volume=compute_vol,
        )
        rc = check_assembly_geometry_gpu(
            {
                "l": _mf_to_part("l", l_mf, device="numpy"),
                "blk": _box_part_fp64("blk", (10.0, 2.5, 10.0), (25.0, 17.5, 25.0), device="numpy"),
            },
            keep_outs=[ko_box],
            compute_overlap_volume=compute_vol,
        )
        assert rg.passed == rc.passed is True
        assert rg.min_clearance_mm == pytest.approx(rc.min_clearance_mm, abs=1.0e-5)

        # 15 um press-fit interference (fail under press_fit)
        rg_pf = check_assembly_geometry_gpu(
            {
                "p1": _box_part_fp64("p1", (0, 0, 0), (20, 20, 10), chord_deflection_mm=0.03, device="cuda:0"),
                "p2": _box_part_fp64("p2", (0, 0, 9.985), (20, 20, 20), chord_deflection_mm=0.03, device="cuda:0"),
            },
            precision="press_fit",
            compute_overlap_volume=compute_vol,
        )
        rc_pf = check_assembly_geometry_gpu(
            {
                "p1": _box_part_fp64("p1", (0, 0, 0), (20, 20, 10), chord_deflection_mm=0.03, device="numpy"),
                "p2": _box_part_fp64("p2", (0, 0, 9.985), (20, 20, 20), chord_deflection_mm=0.03, device="numpy"),
            },
            precision="press_fit",
            compute_overlap_volume=compute_vol,
        )
        assert rg_pf.passed == rc_pf.passed is False
        assert rg_pf.pairs[0].max_penetration_mm == pytest.approx(
            rc_pf.pairs[0].max_penetration_mm, abs=1.0e-5
        )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_cuda_vs_numpy_parity_wall_thickness() -> None:
    hbox_mf = (
        manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
        - manifold3d.Manifold.cube([35.0, 35.0, 35.0], center=True)
    )
    hcyl_mf = (
        manifold3d.Manifold.cylinder(40.0, 20.0, 20.0, circular_segments=96, center=True)
        - manifold3d.Manifold.cylinder(50.0, 17.0, 17.0, circular_segments=96, center=True)
    )
    for label, mf, tol in [("hbox", hbox_mf, 1.0e-5), ("hcyl", hcyl_mf, 5.0e-3)]:
        rg = check_wall_thickness_gpu(_mf_to_part(label, mf, device="cuda:0"), min_wall_mm=2.0, n_samples=2_000)
        rc = check_wall_thickness_gpu(_mf_to_part(label, mf, device="numpy"), min_wall_mm=2.0, n_samples=2_000)
        assert rg.passed == rc.passed is True, label
        assert rg.thinnest_measured_mm == pytest.approx(rc.thinnest_measured_mm, abs=tol), label
        assert rg.median_mm == pytest.approx(rc.median_mm, abs=tol), label
        assert abs(rg.n_valid_hits - rc.n_valid_hits) <= 2, label


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_cuda_vs_numpy_parity_inplace_transforms() -> None:
    v, t = _box_mesh_fp64((-8.0, -4.0, -2.0), (8.0, 4.0, 2.0))
    pg = GpuBvhPart.from_mesh("p", v, t, device="cuda:0")
    pc = GpuBvhPart.from_mesh("p", v, t, device="numpy")
    og = _box_part_fp64("o", (12.0, -5.0, -5.0), (22.0, 5.0, 5.0), device="cuda:0")
    oc = _box_part_fp64("o", (12.0, -5.0, -5.0), (22.0, 5.0, 5.0), device="numpy")

    for T, delta in [
        (_rigid_transform(rz_deg=35.0, translation=(5.0, 1.0, 0.0)), (1.5, -0.5, 0.0)),
        (_rigid_transform(rx_deg=20.0, ry_deg=45.0, translation=(10.0, 0.0, 0.0)), (3.0, 0.0, 0.0)),
    ]:
        pg.set_transform(T).translate(delta)
        pc.set_transform(T).translate(delta)
        rg = pair_distance_gpu(pg, og, check_penetration=True)
        rc = pair_distance_gpu(pc, oc, check_penetration=True)
        assert rg.min_distance_mm == pytest.approx(rc.min_distance_mm, abs=1.0e-9)
        assert rg.max_penetration_mm == pytest.approx(rc.max_penetration_mm, abs=1.0e-6)
        assert rg.signed_clearance_mm == pytest.approx(rc.signed_clearance_mm, abs=1.0e-6)
