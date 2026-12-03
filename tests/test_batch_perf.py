"""Tests for batched async multi-stream GPU narrowphase and faster STEP loading."""
from __future__ import annotations

import importlib
from pathlib import Path

import manifold3d
import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    KeepOutSpec,
    check_step_assembly_geometry_gpu,
    pair_distance_gpu,
    warp_available,
)
from runout.distance import pair_distance_batch_gpu
from runout.step_io import _weld_and_orient_surface_mesh, step_backend_available


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
DEVICES = ["numpy", "cuda:0"] if HAS_CUDA else ["numpy"]


def _box_mesh_fp64(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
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


def _box_part(
    name: str,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    device: str,
) -> GpuBvhPart:
    v, t = _box_mesh_fp64(lo, hi)
    return GpuBvhPart.from_mesh(name, v, t, device=device)


def _mf_part(name: str, mf: manifold3d.Manifold, *, device: str) -> GpuBvhPart:
    md = mf.to_mesh()
    return GpuBvhPart.from_mesh(
        name,
        np.ascontiguousarray(md.vert_properties[:, :3], dtype=np.float64),
        np.ascontiguousarray(md.tri_verts, dtype=np.int32),
        device=device,
    )


def _build_mixed_regime_pairs(
    dev: str,
) -> list[tuple[str, tuple[GpuBvhPart, GpuBvhPart] | tuple[GpuBvhPart, GpuBvhPart, tuple[float, float, float]]]]:
    ox = 1_000.0
    l_mf = manifold3d.Manifold.cube([30.0, 20.0, 10.0]) + manifold3d.Manifold.cube([10.0, 20.0, 30.0])
    l_part = _mf_part("l_bracket", l_mf, device=dev)
    nested_clear = _box_part("nested_clear", (10.5, 2.5, 10.5), (25.5, 17.5, 25.5), device=dev)
    nested_flush = _box_part("nested_flush", (10.0, 2.5, 10.0), (25.0, 17.5, 25.0), device=dev)

    base_a = _box_part("base_a", (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), device=dev)
    sep_b = _box_part("sep_b", (12.5, 0.0, 0.0), (22.5, 10.0, 10.0), device=dev)
    far_b = _box_part("far_b", (40.0, 0.0, 0.0), (50.0, 10.0, 10.0), device=dev)
    flush_b = _box_part("flush_b", (0.0, 0.0, 10.0), (10.0, 10.0, 20.0), device=dev)

    x1k_a = _box_part("x1k_a", (ox, 0.0, 0.0), (ox + 20.0, 20.0, 10.0), device=dev)
    x1k_flush = _box_part("x1k_flush", (ox, 0.0, 10.0), (ox + 20.0, 20.0, 20.0), device=dev)
    x1k_pen20um = _box_part("x1k_pen20um", (ox, 0.0, 9.98), (ox + 20.0, 20.0, 19.98), device=dev)

    bar_x = _mf_part("bar_x", manifold3d.Manifold.cube([20.0, 2.0, 2.0], center=True), device=dev)
    bar_y = _mf_part("bar_y", manifold3d.Manifold.cube([2.0, 20.0, 2.0], center=True), device=dev)

    cong_a = _box_part("cong_a", (-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), device=dev)
    cong_b = _box_part("cong_b", (-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), device=dev)

    big = _box_part("big", (-10.0, -10.0, -10.0), (10.0, 10.0, 10.0), device=dev)
    small = _box_part("small", (-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), device=dev)

    return [
        ("separated", (base_a, sep_b)),
        ("far_aabb_cull", (base_a, far_b)),
        ("flush_stacked", (base_a, flush_b)),
        ("l_nested_clear", (l_part, nested_clear)),
        ("l_nested_flush", (l_part, nested_flush)),
        ("x1000_flush", (x1k_a, x1k_flush)),
        ("x1000_pen_20um", (x1k_a, x1k_pen20um)),
        ("crossed_bars", (bar_x, bar_y)),
        ("congruent_cubes", (cong_a, cong_b)),
        ("nested_containment", (big, small)),
        ("offset_into_gap", (base_a, sep_b, (1.5, 0.0, 0.0))),
        ("offset_into_clash", (base_a, sep_b, (4.0, 0.0, 0.0))),
    ]


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_batch_gpu_parity_all_regimes(dev: str) -> None:
    assert pair_distance_batch_gpu([]) == []

    labeled = _build_mixed_regime_pairs(dev)
    pairs_in = [p for _, p in labeled]

    one_batch = pair_distance_batch_gpu([pairs_in[6]], check_penetration=True, compute_overlap_volume=True)
    one_single = pair_distance_gpu(
        pairs_in[6][0], pairs_in[6][1], check_penetration=True, compute_overlap_volume=True
    )
    assert len(one_batch) == 1
    assert one_batch[0].min_distance_mm == pytest.approx(one_single.min_distance_mm, abs=1.0e-9)
    assert one_batch[0].max_penetration_mm == pytest.approx(one_single.max_penetration_mm, abs=1.0e-6)
    assert one_batch[0].overlap_mm3 == pytest.approx(one_single.overlap_mm3, rel=1.0e-4, abs=1.0e-6)

    for max_d in (None, 5.0):
        batch_res = pair_distance_batch_gpu(
            pairs_in,
            check_penetration=True,
            max_dist_mm=max_d,
            exact=True,
            compute_overlap_volume=True,
        )
        assert len(batch_res) == len(labeled)
        for (label, entry), rb in zip(labeled, batch_res):
            off = entry[2] if len(entry) == 3 else (0.0, 0.0, 0.0)
            rs = pair_distance_gpu(
                entry[0],
                entry[1],
                offset_a_mm=off,
                check_penetration=True,
                max_dist_mm=max_d,
                exact=True,
                compute_overlap_volume=True,
            )
            assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-9), (label, max_d)
            assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-6), (label, max_d)
            assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-6), (label, max_d)
            assert rb.has_strict_crossing is rs.has_strict_crossing, (label, max_d)
            assert rb.is_penetrating is rs.is_penetrating, (label, max_d)
            assert rb.is_flush_contact is rs.is_flush_contact, (label, max_d)
            assert rb.overlap_mm3 == pytest.approx(rs.overlap_mm3, rel=1.0e-4, abs=1.0e-6), (label, max_d)
            if label == "far_aabb_cull" and max_d == 5.0:
                assert rb.n_bvh_active_tris == 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device not available")
def test_pair_distance_batch_gpu_stream_count_parity_and_shared_parts() -> None:
    labeled = _build_mixed_regime_pairs("cuda:0")
    pairs_in = [p for _, p in labeled] * 2

    ref = [
        pair_distance_gpu(
            p[0],
            p[1],
            offset_a_mm=(p[2] if len(p) == 3 else (0.0, 0.0, 0.0)),
            check_penetration=True,
            max_dist_mm=5.0,
            exact=True,
        )
        for p in pairs_in
    ]

    for n_s in (1, 4, 8):
        got = pair_distance_batch_gpu(
            pairs_in,
            check_penetration=True,
            max_dist_mm=5.0,
            exact=True,
            n_streams=n_s,
        )
        assert len(got) == len(ref)
        for idx, (rb, rs) in enumerate(zip(got, ref)):
            assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-9), (n_s, idx)
            assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-6), (n_s, idx)
            assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-6), (n_s, idx)
            assert rb.has_strict_crossing is rs.has_strict_crossing, (n_s, idx)


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_batch_gpu_exact_false_parity(dev: str) -> None:
    a = _box_part("a", (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), device=dev)
    b_far = _box_part("b_far", (15.0, 0.0, 0.0), (25.0, 10.0, 10.0), device=dev)
    b_close = _box_part("b_close", (10.1, 0.0, 0.0), (20.1, 10.0, 10.0), device=dev)
    pairs_in = [(a, b_far), (a, b_close)]

    batch = pair_distance_batch_gpu(pairs_in, check_penetration=False, exact=False)
    for (pa, pb), rb in zip(pairs_in, batch):
        rs = pair_distance_gpu(pa, pb, check_penetration=False, exact=False)
        assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-7)
        assert rb.lower_bound_mm == pytest.approx(rs.lower_bound_mm, abs=1.0e-7)


@pytest.mark.parametrize("dev", DEVICES)
def test_assembly_batched_narrowphase_and_keepouts(dev: str) -> None:
    l_part = _mf_part(
        "l_bracket",
        manifold3d.Manifold.cube([30.0, 20.0, 10.0]) + manifold3d.Manifold.cube([10.0, 20.0, 30.0]),
        device=dev,
    )
    parts = {
        "l_bracket": l_part,
        "nested_flush": _box_part("nested_flush", (10.0, 2.5, 10.0), (25.0, 17.5, 25.0), device=dev),
        "side_gap": _box_part("side_gap", (30.2, 0.0, 0.0), (40.2, 20.0, 10.0), device=dev),
        "far_block": _box_part("far_block", (100.0, 0.0, 0.0), (110.0, 10.0, 10.0), device=dev),
    }
    ko_ok = KeepOutSpec(
        name="ko_clear",
        kind="box",
        box_min_mm=(60.0, 0.0, 0.0),
        box_max_mm=(70.0, 10.0, 10.0),
        min_clearance_mm=5.0,
    )
    ko_hit = KeepOutSpec(
        name="ko_clash",
        kind="box",
        box_min_mm=(35.0, 5.0, 2.0),
        box_max_mm=(45.0, 15.0, 8.0),
        min_clearance_mm=0.0,
    )

    r_ok = check_step_assembly_geometry_gpu(parts, keep_outs=[ko_ok], compute_overlap_volume=True)
    assert r_ok.passed is True
    assert r_ok.n_pairs_boolean == 0
    assert r_ok.keepout_clearances[0].passed is True

    r_ok_pure = check_step_assembly_geometry_gpu(parts, keep_outs=[ko_ok], compute_overlap_volume=False)
    assert r_ok_pure.passed is True
    assert r_ok_pure.n_pairs_boolean == 0

    r_ko_bad = check_step_assembly_geometry_gpu(parts, keep_outs=[ko_hit], compute_overlap_volume=True)
    assert r_ko_bad.passed is False
    assert r_ko_bad.keepout_clearances[0].closest_part == "side_gap"
    assert r_ko_bad.keepout_clearances[0].overlap_mm3 > 100.0


def test_step_io_lexsort_weld_edge_cases() -> None:
    v_clean, t_clean = _box_mesh_fp64((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_exp = v_clean[t_clean[:, [0, 2, 1]].ravel()]
    t_exp = np.arange(v_exp.shape[0], dtype=np.int32).reshape(-1, 3)

    v_w, t_w, f_w, vol, n_open, n_nm = _weld_and_orient_surface_mesh(
        v_exp, t_exp, raw_face_ids=None, weld_tol_mm=1.0e-7
    )
    assert v_w.shape == (8, 3)
    assert t_w.shape == (12, 3)
    assert f_w is None
    assert vol == pytest.approx(1000.0, rel=1.0e-12)
    assert n_open == 0 and n_nm == 0

    v0, t0, f0, vol0, _, _ = _weld_and_orient_surface_mesh(
        np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    )
    assert v0.shape == (0, 3) and t0.shape == (0, 3) and f0 is None and vol0 == 0.0


def test_parallel_step_loading_matches_serial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = step_backend_available()
    if backend is None:
        pytest.skip("No OCCT STEP backend (nanocct/OCP) installed")

    prim = importlib.import_module(f"{backend}.BRepPrimAPI")
    sc = importlib.import_module(f"{backend}.STEPControl")
    gp = importlib.import_module(f"{backend}.gp")

    step_map: dict[str, Path] = {}
    for idx in range(5):
        x0 = idx * 12.0
        shp = prim.BRepPrimAPI_MakeBox(gp.gp_Pnt(x0, 0.0, 0.0), 10.0, 10.0, 10.0).Shape()
        p = tmp_path / f"blk_{idx}.step"
        writer = sc.STEPControl_Writer()
        writer.Transfer(shp, sc.STEPControl_AsIs)
        writer.Write(str(p))
        step_map[f"blk_{idx}"] = p

    monkeypatch.setenv("RUNOUT_STEP_WORKERS", "1")
    r_ser = check_step_assembly_geometry_gpu(step_map, min_clearance_mm=1.0)

    monkeypatch.setenv("RUNOUT_STEP_WORKERS", "4")
    monkeypatch.setenv("RUNOUT_STEP_MIN_PARALLEL", "2")
    r_par = check_step_assembly_geometry_gpu(step_map, min_clearance_mm=1.0)

    assert r_ser.passed is True and r_par.passed is True
    assert r_par.min_clearance_mm == pytest.approx(r_ser.min_clearance_mm, abs=1.0e-5)
    assert r_par.min_clearance_mm == pytest.approx(2.0, abs=1.0e-3)
    assert r_par.part_components == r_ser.part_components
    assert r_par.n_pairs_total == r_ser.n_pairs_total == 10
