"""Permanent regression tests for core geometry, topology, wall-thickness, swept, and I/O invariants."""
from __future__ import annotations

import json
import math
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

import runout
from runout import (
    PRECISION_PRESETS,
    BoltCircleSpec,
    GpuBvhPart,
    KeepOutSpec,
    SequenceStepSpec,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    export_overlap_stl,
    fp64_precision_self_test,
    load_obj,
    load_stl,
    overlap_mesh_fp64,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
    resolve_precision_preset,
    warp_available,
    write_binary_stl,
)
from runout import mesh_utils as _mesh_utils
from runout import runtime as _runtime
from runout import step_io as _step_io


def _devices() -> list[str]:
    return ["cpu", "numpy"] if warp_available() else ["numpy"]


DEVICES = _devices()


def _make_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = map(float, lo)
    x1, y1, z1 = map(float, hi)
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


def _make_hollow_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    wall: float,
) -> tuple[np.ndarray, np.ndarray]:
    vo, to = _make_box_mesh(lo, hi)
    vi, ti = _make_box_mesh(
        (lo[0] + wall, lo[1] + wall, lo[2] + wall),
        (hi[0] - wall, hi[1] - wall, hi[2] - wall),
    )
    # Invert inner cavity so cavity normals face inward toward air.
    ti_in = ti[:, [0, 2, 1]] + np.int32(vo.shape[0])
    verts = np.vstack([vo, vi])
    tris = np.vstack([to, ti_in])
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(tris, dtype=np.int32)


def _make_open_5sided_cup(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    v, t = _make_box_mesh(lo, hi)
    # Drop top face (+Z, tris 2 & 3).
    return v, np.ascontiguousarray(np.vstack([t[:2], t[4:]]), dtype=np.int32)


def _make_tet_mesh() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _trans(dx: float, dy: float, dz: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [dx, dy, dz]
    return T


def _rot_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 2] = c, s
    T[2, 0], T[2, 2] = -s, c
    return T


def _block_manifold3d(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a clean base `pip install runout` without `manifold3d`."""
    monkeypatch.setitem(sys.modules, "manifold3d", None)
    monkeypatch.setattr(_mesh_utils, "_manifold3d_available", lambda: False)

    def _missing():
        raise ImportError(
            "manifold3d is required for exact boolean overlap volumes and clash STL export. "
            'Install it with: pip install "runout[boolean]"'
        )

    monkeypatch.setattr(_mesh_utils, "_lazy_manifold3d", _missing)


# ============================================================================
# Core regression cases
# ============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_swept_min_clearance_does_not_teleport_through_wall(device: str) -> None:
    """min_clearance_mm > 0 must never skip t in (0, min_clearance_mm)."""
    v_plate, t_plate = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 0.2))
    v_wall, t_wall = _make_box_mesh((-5.0, -5.0, 0.5), (15.0, 15.0, 0.8))
    plate = GpuBvhPart.from_mesh("plate", v_plate, t_plate, device=device)
    wall = GpuBvhPart.from_mesh("wall", v_wall, t_wall, device=device)

    res_0 = check_removable_gpu(
        {"plate": plate, "wall": wall},
        "plate",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=0.0,
        device=device,
    )
    assert not res_0.passed
    assert res_0.reason == "blocked"
    assert res_0.failure_t_mm is not None
    assert res_0.failure_t_mm == pytest.approx(0.8, abs=1e-3)

    # Raising min_clearance_mm to 1.0 MUST remain blocked (monotonicity), never teleport.
    res_1 = check_removable_gpu(
        {"plate": plate, "wall": wall},
        "plate",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=1.0,
        device=device,
    )
    assert not res_1.passed
    assert res_1.reason == "blocked"
    assert res_1.failure_t_mm is not None
    assert res_1.failure_t_mm == pytest.approx(0.8, abs=1e-3)

    # Side boss at x=10.2, z=[0.5, 0.7] has true min gap 0.2 mm << 1.0 mm -> clearance failure.
    v_boss, t_boss = _make_box_mesh((10.2, 2.0, 0.5), (12.0, 8.0, 0.7))
    boss = GpuBvhPart.from_mesh("boss", v_boss, t_boss, device=device)
    res_boss = check_removable_gpu(
        {"plate": plate, "boss": boss},
        "plate",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=1.0,
        device=device,
    )
    assert not res_boss.passed
    assert res_boss.reason == "clearance"
    assert res_boss.min_gap_mm == pytest.approx(0.2, abs=1e-2)

    # Behind-part within min_clearance_mm (z=[-0.5, -0.2] => gap=0.2 < 1.0) must not be culled.
    v_back, t_back = _make_box_mesh((0.0, 0.0, -0.5), (10.0, 10.0, -0.2))
    back = GpuBvhPart.from_mesh("back", v_back, t_back, device=device)
    res_back = check_removable_gpu(
        {"plate": plate, "back": back},
        "plate",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=1.0,
        device=device,
    )
    assert not res_back.passed
    assert res_back.reason == "clearance"
    assert res_back.min_gap_mm == pytest.approx(0.2, abs=1e-2)

    # Assembly sequence (insertion direction=-Z => outward=+Z through wall) catches solid wall.
    seq = check_assembly_sequence_gpu(
        {"plate": plate, "wall": wall},
        [SequenceStepSpec(parts=("plate",), direction=(0.0, 0.0, -1.0), travel_mm=10.0)],
        min_clearance_mm=1.0,
        device=device,
    )
    assert not seq.passed
    assert seq.per_step[0].reason == "blocked"

    # Non-finite min_clearance_mm=inf must fail cleanly with checker_error.
    res_inf = check_removable_gpu(
        {"plate": plate, "wall": wall},
        "plate",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=float("inf"),
        device=device,
    )
    assert not res_inf.passed
    assert res_inf.status == "checker_error"


@pytest.mark.parametrize("device", DEVICES)
def test_oob_negative_and_float_tris_rejected(device: str) -> None:
    """Invalid triangle indices must raise ValueError before GPU upload."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))

    t_high = t.copy()
    t_high[0, 0] = 99_999_999
    with pytest.raises(ValueError, match="out of bounds"):
        GpuBvhPart.from_mesh("oob_high", v, t_high, device=device)

    t_neg = t.copy()
    t_neg[0, 0] = -1
    with pytest.raises(ValueError, match="out of bounds"):
        GpuBvhPart.from_mesh("oob_neg", v, t_neg, device=device)

    t_float = t.astype(np.float64)
    with pytest.raises(ValueError, match="integer"):
        GpuBvhPart.from_mesh("float_tris", v, t_float, device=device)

    with pytest.raises(ValueError, match="shape"):
        GpuBvhPart.from_mesh("bad_shape", v, t.reshape(-1), device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_transform_bookkeeping_from_mesh_and_rigid_clone(device: str) -> None:
    """translate/set_transform compose cleanly with from_mesh(T) and from_rigid_clone(T)."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    T10 = _trans(10.0, 0.0, 0.0)

    p = GpuBvhPart.from_mesh("box", v, t, transform_4x4=T10, device=device)
    np.testing.assert_allclose(p.aabb_min_mm, [10.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p.transform_4x4, T10, atol=1e-12)

    p.translate((5.0, 0.0, 0.0))
    np.testing.assert_allclose(p.aabb_min_mm, [15.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p.transform_4x4[:3, 3], [15.0, 0.0, 0.0], atol=1e-12)

    p.set_transform(np.eye(4))
    np.testing.assert_allclose(p.aabb_min_mm, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p.transform_4x4, np.eye(4), atol=1e-12)

    base = GpuBvhPart.from_mesh("base", v, t, device=device)
    cl = GpuBvhPart.from_rigid_clone(base, name="clone", transform_4x4=T10)
    assert hasattr(cl, "transform_4x4")
    np.testing.assert_allclose(cl.aabb_min_mm, [10.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(cl.transform_4x4, T10, atol=1e-12)

    cl.translate((5.0, 0.0, 0.0))
    np.testing.assert_allclose(cl.aabb_min_mm, [15.0, 0.0, 0.0], atol=1e-12)

    cl.set_transform(np.eye(4))
    np.testing.assert_allclose(cl.aabb_min_mm, [0.0, 0.0, 0.0], atol=1e-12)

    # Initial mirror transform baked cleanly into rest geometry so subsequent translate works.
    T_mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    pm = GpuBvhPart.from_mesh("mirror", v, t, transform_4x4=T_mirror, device=device)
    np.testing.assert_allclose(pm.aabb_min_mm, [-10.0, 0.0, 0.0], atol=1e-12)
    pm.translate((5.0, 0.0, 0.0))
    np.testing.assert_allclose(pm.aabb_min_mm, [-5.0, 0.0, 0.0], atol=1e-12)


# ============================================================================
# Core regression cases
# ============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_no_manifold3d_base_install_works_and_boolean_apis_message(
    device: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Base install without manifold3d works on default checks; explicit boolean APIs give install hint."""
    v_a, t_a = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_b_clear, t_b_clear = _make_box_mesh((12.0, 0.0, 0.0), (22.0, 10.0, 10.0))
    v_b_clash, t_b_clash = _make_box_mesh((5.0, -5.0, -5.0), (15.0, 15.0, 15.0))
    v_wall, t_wall = _make_box_mesh((0.0, 0.0, 15.0), (10.0, 10.0, 20.0))

    a = GpuBvhPart.from_mesh("a", v_a, t_a, device=device)
    b_clear = GpuBvhPart.from_mesh("b_clear", v_b_clear, t_b_clear, device=device)
    b_clash = GpuBvhPart.from_mesh("b_clash", v_b_clash, t_b_clash, device=device)
    wall = GpuBvhPart.from_mesh("wall", v_wall, t_wall, device=device)

    _block_manifold3d(monkeypatch)

    # Default check_assembly_geometry_gpu (compute_overlap_volume=True) auto-degrades cleanly.
    res_clear = check_assembly_geometry_gpu({"a": a, "b": b_clear}, device=device)
    assert res_clear.passed
    assert res_clear.min_clearance_mm == pytest.approx(2.0, abs=1e-6)

    res_clash = check_assembly_geometry_gpu({"a": a, "b": b_clash}, device=device)
    assert not res_clash.passed
    assert res_clash.pairs[0].max_penetration_mm == pytest.approx(5.0, abs=1e-4)

    # Free & sliding check_removable_gpu work cleanly without manifold3d.
    rem_free_clash = check_removable_gpu(
        {"a": a, "b": b_clash}, "a", (0.0, 0.0, 1.0), travel_mm=20.0, device=device
    )
    assert not rem_free_clash.passed

    rem_slide_clear = check_removable_gpu(
        {"a": a, "b": b_clear},
        "a",
        (0.0, 0.0, 1.0),
        travel_mm=20.0,
        sliding=("b",),
        device=device,
    )
    assert rem_slide_clear.passed

    rem_slide_clash = check_removable_gpu(
        {"a": a, "b": b_clash},
        "a",
        (0.0, 0.0, 1.0),
        travel_mm=20.0,
        sliding=("b",),
        device=device,
    )
    assert not rem_slide_clash.passed

    seq = check_assembly_sequence_gpu(
        {"a": a, "wall": wall},
        [SequenceStepSpec(parts=("a",), direction=(0.0, 0.0, -1.0), travel_mm=20.0)],
        device=device,
    )
    assert not seq.passed

    # Explicit boolean APIs raise actionable ImportError mentioning runout[boolean].
    with pytest.raises(ImportError, match=r"runout\[boolean\]"):
        overlap_volume_mm3(a, b_clash)
    with pytest.raises(ImportError, match=r"runout\[boolean\]"):
        overlap_mesh_fp64(a, b_clash)
    with pytest.raises(ImportError, match=r"runout\[boolean\]"):
        export_overlap_stl(a, b_clash, tmp_path / "clash.stl")


@pytest.mark.parametrize("device", DEVICES)
def test_inverted_watertight_mesh_penetration_and_crossing(device: str) -> None:
    """Inverted watertight meshes (ensure_outward=False) detect penetration identically on GPU & CPU."""
    v1, t1 = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    t1_inv = np.ascontiguousarray(t1[:, [0, 2, 1]], dtype=np.int32)
    v2, t2 = _make_box_mesh((5.0, -5.0, -5.0), (15.0, 15.0, 15.0))
    t2_inv = np.ascontiguousarray(t2[:, [0, 2, 1]], dtype=np.int32)

    a_inv = GpuBvhPart.from_mesh("a_inv", v1, t1_inv, ensure_outward=False, device=device)
    b_inv = GpuBvhPart.from_mesh("b_inv", v2, t2_inv, ensure_outward=False, device=device)
    assert a_inv.watertight and a_inv.signed_volume_mm3 < 0.0
    assert b_inv.watertight and b_inv.signed_volume_mm3 < 0.0

    # Single, batch, and poses all detect penetration = 5.0 mm (deepest vertices at x=10 inside [5,15]).
    r_single = pair_distance_gpu(a_inv, b_inv)
    assert r_single.is_penetrating
    assert r_single.max_penetration_mm == pytest.approx(5.0, abs=1e-4)
    assert r_single.signed_clearance_mm == pytest.approx(-5.0, abs=1e-4)

    r_batch = pair_distance_batch_gpu([(a_inv, b_inv)])[0]
    assert r_batch.is_penetrating
    assert r_batch.max_penetration_mm == pytest.approx(5.0, abs=1e-4)

    r_poses = pair_distance_poses_gpu(a_inv, b_inv, [_trans(0.0, 0.0, 0.0)])[0]
    assert r_poses.is_penetrating
    assert r_poses.max_penetration_mm == pytest.approx(5.0, abs=1e-4)

    # Congruent inverted boxes (same-side coplanar overlap) also caught via crossing.
    a_inv2 = GpuBvhPart.from_mesh("a_inv2", v1, t1_inv, ensure_outward=False, device=device)
    r_cong = pair_distance_gpu(a_inv, a_inv2)
    assert r_cong.is_penetrating

    # Normal small cube nested inside inverted large cube.
    v_big, t_big = _make_box_mesh((0.0, 0.0, 0.0), (20.0, 20.0, 20.0))
    v_sm, t_sm = _make_box_mesh((6.0, 6.0, 6.0), (14.0, 14.0, 14.0))
    big_inv = GpuBvhPart.from_mesh(
        "big_inv",
        v_big,
        np.ascontiguousarray(t_big[:, [0, 2, 1]], dtype=np.int32),
        ensure_outward=False,
        device=device,
    )
    sm = GpuBvhPart.from_mesh("sm", v_sm, t_sm, device=device)

    for res in (
        pair_distance_gpu(sm, big_inv),
        pair_distance_batch_gpu([(sm, big_inv)])[0],
        pair_distance_poses_gpu(sm, big_inv, [np.eye(4)])[0],
    ):
        assert res.is_penetrating
        assert res.max_penetration_mm == pytest.approx(6.0, abs=1e-4)
        assert res.signed_clearance_mm == pytest.approx(-6.0, abs=1e-4)

    # Inverted sliding check detects overlap.
    rem = check_removable_gpu(
        {"a_inv": a_inv, "b_inv": b_inv},
        "a_inv",
        (0.0, 0.0, 1.0),
        travel_mm=10.0,
        sliding=("b_inv",),
        device=device,
    )
    assert not rem.passed


@pytest.mark.parametrize("device", DEVICES)
def test_wall_thickness_large_thin_plate_axis_and_tilted(device: str) -> None:
    """10,000 x 10,000 x 0.05 mm plate must measure ~0.05 mm wall, never skip to 10,000 mm."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10_000.0, 10_000.0, 0.05))
    plate = GpuBvhPart.from_mesh("plate_10m", v, t, device=device)

    res = check_wall_thickness_gpu(plate, min_wall_mm=0.1, n_samples=2000, device=device)
    assert res.passed is False
    assert res.n_valid_hits >= 1500
    assert res.thinnest_measured_mm == pytest.approx(0.05, abs=1e-3)

    # 45-degree tilted plate verifies directional FP32 ULP backoff handles oblique rays.
    plate_tilt = GpuBvhPart.from_mesh("plate_tilt", v, t, transform_4x4=_rot_y(45.0), device=device)
    res_tilt = check_wall_thickness_gpu(plate_tilt, min_wall_mm=0.1, n_samples=2000, device=device)
    assert res_tilt.passed is False
    assert res_tilt.n_valid_hits >= 1500
    assert res_tilt.thinnest_measured_mm == pytest.approx(0.05, abs=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_deferred_far_pairs_not_capped_at_025mm(device: str) -> None:
    """All deferred far pairs with overlapping AABBs report exact distance, not 0.25 mm cap."""
    vo, to = _make_hollow_box_mesh((0.0, 0.0, 0.0), (50.0, 50.0, 50.0), wall=10.0)
    vm, tm = _make_hollow_box_mesh((15.0, 15.0, 15.0), (35.0, 35.0, 35.0), wall=2.0)
    vi, ti = _make_box_mesh((18.5, 18.5, 18.5), (31.5, 31.5, 31.5))

    parts = {
        "outer": GpuBvhPart.from_mesh("outer", vo, to, device=device),
        "mid": GpuBvhPart.from_mesh("mid", vm, tm, device=device),
        "inner": GpuBvhPart.from_mesh("inner", vi, ti, device=device),
    }
    res = check_assembly_geometry_gpu(parts, min_clearance_mm=0.0, device=device)
    assert res.passed
    assert res.min_clearance_mm == pytest.approx(1.5, abs=1e-4)

    by_pair = {frozenset((p.part_a, p.part_b)): p.signed_clearance_mm for p in res.pairs}
    assert by_pair[frozenset(("outer", "mid"))] == pytest.approx(5.0, abs=1e-4)
    assert by_pair[frozenset(("mid", "inner"))] == pytest.approx(1.5, abs=1e-4)
    assert by_pair[frozenset(("outer", "inner"))] == pytest.approx(8.5, abs=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_keepout_edge_only_crossing_fails_without_overlap_volume(device: str) -> None:
    """KeepOutSpec catches edge-only crossing even when compute_overlap_volume=False."""
    v_rod, t_rod = _make_box_mesh((-50.0, -1.0, -1.0), (50.0, 1.0, 1.0))
    rod = GpuBvhPart.from_mesh("rod", v_rod, t_rod, device=device)
    ko = KeepOutSpec(
        name="ko_cross",
        kind="box",
        box_min_mm=(-1.0, -50.0, -1.0),
        box_max_mm=(1.0, 50.0, 1.0),
        min_clearance_mm=0.0,
    )
    res = check_assembly_geometry_gpu(
        {"rod": rod},
        keep_outs=[ko],
        compute_overlap_volume=False,
        device=device,
    )
    assert not res.passed
    assert len(res.keepout_clearances) == 1
    assert not res.keepout_clearances[0].passed


@pytest.mark.parametrize("device", DEVICES)
def test_strict_se3_validation_in_set_update_and_clone(device: str) -> None:
    """set_transform, update_rigid_transform, and from_rigid_clone reject non-SE(3) matrices."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    base = GpuBvhPart.from_mesh("cube_base", v, t, device=device)
    part = GpuBvhPart.from_rigid_clone(base, name="cube")

    scale2 = np.diag([2.0, 2.0, 2.0, 1.0])
    reflect = np.diag([-1.0, 1.0, 1.0, 1.0])
    nan_mat = np.eye(4)
    nan_mat[0, 3] = float("nan")
    bad_bottom = np.eye(4)
    bad_bottom[3, 0] = 1.0

    for bad in (scale2, reflect, nan_mat, bad_bottom):
        with pytest.raises(ValueError):
            part.set_transform(bad)
        with pytest.raises(ValueError):
            part.update_rigid_transform(base, bad)
        with pytest.raises(ValueError):
            GpuBvhPart.from_rigid_clone(base, transform_4x4=bad)


def test_precision_presets_include_draft_fine_metrology() -> None:
    """Documented presets draft, standard, fine, strict, press_fit, metrology all resolve."""
    expected = ("draft", "standard", "fine", "strict", "press_fit", "metrology")
    for name in expected:
        assert name in PRECISION_PRESETS
        p = resolve_precision_preset(name)
        assert p.name == name
        assert p.linear_deflection_mm > 0.0
    assert resolve_precision_preset("metrology").linear_deflection_mm == pytest.approx(0.002)
    assert (
        resolve_precision_preset("draft").linear_deflection_mm
        > resolve_precision_preset("standard").linear_deflection_mm
    )
    assert (
        resolve_precision_preset("fine").linear_deflection_mm
        < resolve_precision_preset("standard").linear_deflection_mm
    )


@pytest.mark.parametrize("device", DEVICES)
def test_wall_thickness_fails_closed_on_zero_hits_or_zero_rays(device: str) -> None:
    """Zero valid hits or zero rays must fail closed (passed=False) when min_wall_mm is set."""
    # 1. Open flat sheet (n_valid_hits == 0).
    v_sheet = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    t_sheet = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    sheet = GpuBvhPart.from_mesh("sheet", v_sheet, t_sheet, device=device)

    r_sheet = check_wall_thickness_gpu(sheet, min_wall_mm=1.0, n_samples=500, device=device)
    assert r_sheet.n_valid_hits == 0
    assert r_sheet.passed is False
    assert check_wall_thickness_gpu(sheet, min_wall_mm=None, n_samples=500, device=device).passed is None

    # 2. Double-sided coincident zero-thickness sheet (zero interior thickness -> n_valid_hits == 0).
    t_dbl = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], dtype=np.int32)
    dbl_sheet = GpuBvhPart.from_mesh("dbl_sheet", v_sheet, t_dbl, ensure_outward=False, device=device)
    r_dbl = check_wall_thickness_gpu(dbl_sheet, min_wall_mm=1.0, n_samples=500, device=device)
    assert r_dbl.n_valid_hits == 0
    assert r_dbl.passed is False

    # 2b. Inward-wound closed cube (ensure_outward=False) still measures true 10 mm wall.
    vc, tc = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    inv_cube = GpuBvhPart.from_mesh(
        "inv_cube",
        vc,
        np.ascontiguousarray(tc[:, [0, 2, 1]], dtype=np.int32),
        ensure_outward=False,
        device=device,
    )
    r_inv = check_wall_thickness_gpu(inv_cube, min_wall_mm=1.0, n_samples=500, device=device)
    assert r_inv.n_valid_hits > 0
    assert abs(r_inv.thinnest_measured_mm - 10.0) < 1.0e-3
    assert r_inv.passed is True

    # 3. Micro 1e-7 mm cube (areas < 1e-12 -> n_rays == 0).
    vm, tm = _make_box_mesh((0.0, 0.0, 0.0), (1e-7, 1e-7, 1e-7))
    micro = GpuBvhPart.from_mesh("micro", vm, tm, device=device)
    r_micro = check_wall_thickness_gpu(micro, min_wall_mm=1e-4, n_samples=500, device=device)
    assert r_micro.n_valid_hits == 0
    assert r_micro.passed is False
    assert check_wall_thickness_gpu(micro, min_wall_mm=None, n_samples=500, device=device).passed is None


@pytest.mark.parametrize("device", DEVICES)
def test_max_dist_validation_and_valid_upper_bound(device: str) -> None:
    """Reject negative/NaN/Inf max_dist_mm and keep upper_bound_mm=inf when capped."""
    vo, to = _make_hollow_box_mesh((0.0, 0.0, 0.0), (50.0, 50.0, 50.0), wall=10.0)
    vi, ti = _make_box_mesh((15.0, 15.0, 15.0), (35.0, 35.0, 35.0))
    outer = GpuBvhPart.from_mesh("outer", vo, to, device=device)
    inner = GpuBvhPart.from_mesh("inner", vi, ti, device=device) # true_dist = 5.0, aabb_gap = 0

    for bad in (-1.0, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="max_dist_mm"):
            pair_distance_gpu(outer, inner, max_dist_mm=bad)
        with pytest.raises(ValueError, match="max_dist_mm"):
            pair_distance_batch_gpu([(outer, inner)], max_dist_mm=bad)
        with pytest.raises(ValueError, match="max_dist_mm"):
            pair_distance_poses_gpu(outer, inner, [np.eye(4)], max_dist_mm=bad)

    for res in (
        pair_distance_gpu(outer, inner, max_dist_mm=1.0),
        pair_distance_batch_gpu([(outer, inner)], max_dist_mm=1.0)[0],
        pair_distance_poses_gpu(outer, inner, [np.eye(4)], max_dist_mm=1.0)[0],
    ):
        assert res.lower_bound_mm <= 5.0 + 1e-6
        assert math.isinf(res.upper_bound_mm) and res.upper_bound_mm > 0.0
        assert res.lower_bound_mm <= 5.0 <= res.upper_bound_mm


# ============================================================================
# Core regression cases
# ============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_watertight_requires_opposing_half_edges_and_at_least_4_tris(device: str) -> None:
    """2-tri zero-vol sheet & 1-flipped-tri cube must report watertight=False."""
    # 2-triangle back-to-back zero-volume sheet.
    v_2 = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)
    t_2 = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    p_2 = GpuBvhPart.from_mesh("sheet2", v_2, t_2, device=device)
    assert p_2.watertight is False

    # Cube with 1 flipped face (same-direction half-edges).
    vc, tc = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    tc_flip = tc.copy()
    tc_flip[0] = tc_flip[0, [0, 2, 1]]
    p_flip = GpuBvhPart.from_mesh("cube_flip", vc, tc_flip, ensure_outward=False, device=device)
    assert p_flip.watertight is False

    # Valid tetrahedron (4 tris) and cube (12 tris) are watertight.
    vt, tt = _make_tet_mesh()
    assert GpuBvhPart.from_mesh("tet", vt, tt, device=device).watertight is True
    assert GpuBvhPart.from_mesh("cube", vc, tc, device=device).watertight is True

    # Also verify Warp GPU half-edge radix-sort watertightness kernel directly on CPU when available.
    if device == "cpu" and warp_available():
        import warp as wp
        from runout.gpu_mesh_prep import gpu_crease_and_smooth_normals, gpu_sort_half_edges_and_watertight

        for verts_case, tris_case, expected_wt in [
            (v_2, t_2, False),
            (vc, tc_flip, False),
            (vt, tt, True),
            (vc, tc, True),
        ]:
            wp_tris = wp.array(tris_case, dtype=wp.vec3i, device="cpu")
            wt, sk, sv = gpu_sort_half_edges_and_watertight(wp_tris, int(verts_case.shape[0]), "cpu")
            assert wt is expected_wt
            if expected_wt and tris_case.shape[0] == 12:
                # Confirm smooth/crease bit-unpacking stays coherent with new dir_bit packing.
                v0 = verts_case[tris_case[:, 0]]
                v1 = verts_case[tris_case[:, 1]]
                v2 = verts_case[tris_case[:, 2]]
                cr = np.cross(v1 - v0, v2 - v0)
                lens = np.linalg.norm(cr, axis=1)
                normals = np.ascontiguousarray(cr / lens[:, None], dtype=np.float64)
                areas = np.ascontiguousarray(0.5 * lens, dtype=np.float64)
                wp_n = wp.array(normals, dtype=wp.vec3d, device="cpu")
                wp_a = wp.array(areas, dtype=wp.float64, device="cpu")
                creases, *_ = gpu_crease_and_smooth_normals(
                    wp_tris, wp_n, wp_a, int(verts_case.shape[0]), 40.0, "cpu", sorted_edges=(sk, sv)
                )
                assert creases.shape == (12, 3)
                # Every face of a cube is 2 coplanar tris: 1 smooth diagonal + 2 sharp outer edges per tri.
                assert int(np.sum(creases)) == 24


@pytest.mark.parametrize("device", DEVICES)
def test_open_shell_gwn_containment_outside_clear_and_parity(device: str) -> None:
    """Open shells detect buried solids fail-closed via GWN |w|>0.5 while staying clear outside."""
    v_cup, t_cup = _make_open_5sided_cup((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_in, t_in = _make_box_mesh((3.0, 3.0, 2.0), (7.0, 7.0, 6.0))
    v_out, t_out = _make_box_mesh((3.0, 3.0, 12.0), (7.0, 7.0, 16.0))
    cup = GpuBvhPart.from_mesh("cup", v_cup, t_cup, device=device)
    inner = GpuBvhPart.from_mesh("inner", v_in, t_in, device=device)
    outer = GpuBvhPart.from_mesh("outer", v_out, t_out, device=device)
    assert cup.watertight is False

    # 1. Solid buried inside open shell (|GWN| > 0.5) fails closed symmetrically across all entry points
    for res in (
        pair_distance_gpu(inner, cup),
        pair_distance_gpu(cup, inner),
        pair_distance_batch_gpu([(inner, cup)])[0],
        pair_distance_poses_gpu(inner, cup, [np.eye(4)])[0],
    ):
        assert res.min_distance_mm == pytest.approx(2.0, abs=1e-4)
        assert res.is_penetrating is True
        assert res.max_penetration_mm > 2.0
        assert res.signed_clearance_mm == pytest.approx(-res.max_penetration_mm, abs=1e-9)

    # 2. Solid sitting cleanly outside the open top face has |GWN| < 0.5 -> zero false positives
    for res_o in (
        pair_distance_gpu(outer, cup),
        pair_distance_gpu(cup, outer),
        pair_distance_batch_gpu([(outer, cup)])[0],
        pair_distance_poses_gpu(outer, cup, [np.eye(4)])[0],
    ):
        assert res_o.is_penetrating is False
        assert res_o.max_penetration_mm == 0.0
        assert res_o.signed_clearance_mm == pytest.approx(math.hypot(3.0, 2.0), abs=1e-4)

    # 3. Transverse piercing of the open cup wall IS caught symmetrically with negative clearance
    v_pierce, t_pierce = _make_box_mesh((4.0, 4.0, -2.0), (6.0, 6.0, 2.0))
    pierce = GpuBvhPart.from_mesh("pierce", v_pierce, t_pierce, device=device)
    for res_p in (
        pair_distance_gpu(pierce, cup),
        pair_distance_gpu(cup, pierce),
        pair_distance_batch_gpu([(pierce, cup)])[0],
        pair_distance_poses_gpu(pierce, cup, [np.eye(4)])[0],
    ):
        assert res_p.is_penetrating is True
        assert res_p.max_penetration_mm == pytest.approx(2.0, abs=1e-4)
        assert res_p.signed_clearance_mm == pytest.approx(-2.0, abs=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_set_transform_no_reference_cycle_immediate_dealloc(device: str) -> None:
    """set_transform/translate must not create a reference cycle keeping parts alive."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    p = GpuBvhPart.from_mesh("cycle_test", v, t, device=device)
    p.translate((1.0, 2.0, 3.0))
    p.set_transform(_trans(4.0, 5.0, 6.0))
    assert p._base_clone_src is not None
    assert p._base_clone_src._base_clone_src is None

    ref = weakref.ref(p)
    del p
    # Refcounting frees immediately WITHOUT gc.collect.
    assert ref() is None


@pytest.mark.parametrize("device", DEVICES)
def test_keepout_and_bolt_circle_fixes(device: str) -> None:
    """KeepOutSpec unknown parts, circumscribed cyl, max overlap, partial z, BoltCircle n_bolts."""
    v_a, t_a = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    a = GpuBvhPart.from_mesh("a", v_a, t_a, device=device)

    # Unknown part name in KeepOutSpec.parts raises ValueError.
    with pytest.raises(ValueError, match="ghost_part"):
        check_assembly_geometry_gpu(
            {"a": a},
            keep_outs=[
                KeepOutSpec(
                    name="ko_ghost",
                    kind="box",
                    box_min_mm=(20.0, 20.0, 20.0),
                    box_max_mm=(30.0, 30.0, 30.0),
                    parts=("ghost_part",),
                )
            ],
            device=device,
        )

    # Large radius cylinder (R=100mm) catches pin at r=99.95mm (midpoint of old 64-gon sag).
    ang = math.pi / 64.0
    cx, cy = 99.95 * math.cos(ang), 99.95 * math.sin(ang)
    v_pin, t_pin = _make_box_mesh((cx - 0.01, cy - 0.01, 2.0), (cx + 0.01, cy + 0.01, 8.0))
    pin = GpuBvhPart.from_mesh("pin", v_pin, t_pin, device=device)
    ko_cyl = KeepOutSpec(
        name="ko_cyl",
        kind="cylinder",
        origin_mm=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        radius_mm=100.0,
        length_mm=10.0,
        min_clearance_mm=0.0,
    )
    res_cyl = check_assembly_geometry_gpu(
        {"pin": pin}, keep_outs=[ko_cyl], compute_overlap_volume=False, device=device
    )
    assert not res_cyl.passed
    assert not res_cyl.keepout_clearances[0].passed

    # Larger overlap_mm3 from shallower part is preserved alongside deeper penetration.
    v_deep, t_deep = _make_box_mesh((3.0, 4.9, 4.9), (6.0, 5.1, 5.1)) # 0.12 mm^3, pen ~3mm
    v_wide, t_wide = _make_box_mesh((9.5, 0.0, 0.0), (10.5, 10.0, 10.0)) # 50.0 mm^3, pen 0.5mm
    deep = GpuBvhPart.from_mesh("deep_thin", v_deep, t_deep, device=device)
    wide = GpuBvhPart.from_mesh("shallow_wide", v_wide, t_wide, device=device)
    ko_box = KeepOutSpec(
        name="ko_box",
        kind="box",
        box_min_mm=(0.0, 0.0, 0.0),
        box_max_mm=(10.0, 10.0, 10.0),
    )
    res_ov = check_assembly_geometry_gpu(
        {"deep_thin": deep, "shallow_wide": wide},
        keep_outs=[ko_box],
        compute_overlap_volume=True,
        device=device,
    )
    assert not res_ov.passed
    assert not res_ov.keepout_clearances[0].passed
    if runout.mesh_utils._manifold3d_available():
        assert res_ov.keepout_clearances[0].overlap_mm3 >= 49.0

    # Half-specified z_min_mm without z_max_mm (and vice versa) raises ValueError.
    with pytest.raises(ValueError, match="z_min_mm"):
        check_assembly_geometry_gpu(
            {"a": a},
            keep_outs=[
                KeepOutSpec(
                    name="ko_half_z",
                    kind="cylinder",
                    origin_mm=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                    radius_mm=5.0,
                    length_mm=10.0,
                    z_min_mm=50.0,
                )
            ],
            device=device,
        )
    with pytest.raises(ValueError, match="z_max_mm"):
        check_assembly_geometry_gpu(
            {"a": a},
            keep_outs=[
                KeepOutSpec(
                    name="ko_half_z2",
                    kind="cylinder",
                    origin_mm=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                    radius_mm=5.0,
                    length_mm=10.0,
                    z_max_mm=50.0,
                )
            ],
            device=device,
        )

    # BoltCircleSpec with n_bolts < 1 raises ValueError.
    for bad_n in (0, -2):
        with pytest.raises(ValueError, match="n_bolts"):
            check_assembly_geometry_gpu(
                {"a": a},
                bolt_circles=[
                    BoltCircleSpec(
                        name="bc_bad",
                        part_a="a",
                        part_b="a",
                        center_mm=(0.0, 0.0, 0.0),
                        axis_dir=(0.0, 0.0, 1.0),
                        bolt_circle_radius_mm=5.0,
                        n_bolts=bad_n,
                        hole_radius_a_mm=1.0,
                        z_span_a_mm=(0.0, 10.0),
                        z_span_b_mm=(0.0, 10.0),
                    )
                ],
                device=device,
            )


@pytest.mark.parametrize("device", DEVICES)
def test_micro_scale_skew_edges_scale_invariant_distance(device: str) -> None:
    """Scale-invariant _seg_seg_dist_sq measures micro 1e-7 mm skew edges exactly."""
    va = np.array(
        [[-1e-7, 0.0, 0.0], [1e-7, 0.0, 0.0], [0.0, 0.0, -1e-7]],
        dtype=np.float64,
    )
    vb = np.array(
        [[0.0, -1e-7, 5e-8], [0.0, 1e-7, 5e-8], [0.0, 0.0, 1.5e-7]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    pa = GpuBvhPart.from_mesh("edge_a", va, tris, device=device)
    pb = GpuBvhPart.from_mesh("edge_b", vb, tris, device=device)

    res = pair_distance_gpu(pa, pb)
    assert res.min_distance_mm == pytest.approx(5.0e-8, rel=1e-4)

    res_b = pair_distance_batch_gpu([(pa, pb)])[0]
    assert res_b.min_distance_mm == pytest.approx(5.0e-8, rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_swept_parameter_validation_returns_checker_error(device: str) -> None:
    """Invalid sliding_step_mm, travel_mm, and steps=[] min_clearance_mm return checker_error."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v2, t2 = _make_box_mesh((20.0, 0.0, 0.0), (30.0, 10.0, 10.0))
    a = GpuBvhPart.from_mesh("a", v, t, device=device)
    b = GpuBvhPart.from_mesh("b", v2, t2, device=device)

    for bad_step in (float("nan"), -1.0, 0.0, float("inf")):
        r = check_removable_gpu(
            {"a": a, "b": b},
            "a",
            (0.0, 0.0, 1.0),
            travel_mm=10.0,
            sliding=("b",),
            sliding_step_mm=bad_step,
            device=device,
        )
        assert not r.passed
        assert r.status == "checker_error"

    for bad_travel in (float("inf"), float("nan"), -5.0, 0.0):
        r = check_removable_gpu(
            {"a": a, "b": b}, "a", (0.0, 0.0, 1.0), travel_mm=bad_travel, device=device
        )
        assert not r.passed
        assert r.status == "checker_error"

    seq = check_assembly_sequence_gpu(
        {"a": a, "b": b}, steps=[], min_clearance_mm=-5.0, device=device
    )
    assert not seq.passed
    assert seq.status == "checker_error"


@pytest.mark.parametrize("device", DEVICES)
def test_wall_thickness_validates_all_numeric_parameters(device: str) -> None:
    """NaN or out-of-domain min_chord_mm, crease_inset_mm, max_opening_deg, crease_angle_deg raise ValueError."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    cube = GpuBvhPart.from_mesh("cube", v, t, device=device)

    bad_kwargs = [
        {"min_chord_mm": float("nan")},
        {"min_chord_mm": -1.0},
        {"crease_inset_mm": float("nan")},
        {"crease_inset_mm": -1.0},
        {"max_opening_deg": float("nan")},
        {"max_opening_deg": 0.0},
        {"max_opening_deg": 180.0},
        {"max_opening_deg": -10.0},
        {"max_opening_deg": 200.0},
        {"crease_angle_deg": float("nan")},
        {"crease_angle_deg": -1.0},
        {"crease_angle_deg": 181.0},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            check_wall_thickness_gpu(cube, n_samples=100, device=device, **kw)


def test_obj_parser_concave_ngon_trailing_backslash_and_default_weld(tmp_path: Path) -> None:
    """OBJ ear-clipping for concave n-gons, trailing backslash flush, and default welding."""
    # 1. Trailing backslash on final line must still be parsed.
    p_bs = tmp_path / "trailing_bs.obj"
    p_bs.write_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 \\\n3 \\\n", encoding="utf-8")
    v_bs, t_bs = load_obj(p_bs)
    assert v_bs.shape == (3, 3)
    assert t_bs.shape == (1, 3)

    # 2. Concave L-shaped 6-gon (true area = 10*10 - 8*8 = 36.0 mm^2): no inverted triangles!
    p_lgon = tmp_path / "concave_l.obj"
    p_lgon.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 10 0 0",
                "v 10 2 0",
                "v 2 2 0",
                "v 2 10 0",
                "v 0 10 0",
                "f 1 2 3 4 5 6",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    v_l, t_l = load_obj(p_lgon)
    assert t_l.shape == (4, 3)
    cross_z = np.cross(v_l[t_l[:, 1]] - v_l[t_l[:, 0]], v_l[t_l[:, 2]] - v_l[t_l[:, 0]])[:, 2]
    signed_areas = 0.5 * cross_z
    assert np.all(signed_areas > 0.0), f"Inverted triangle in concave L-gon: {signed_areas}"
    assert float(np.sum(np.abs(signed_areas))) == pytest.approx(36.0, abs=1e-9)

    # 3. Unwelded duplicate-vertex OBJ cube loads watertight by default (weld_tol_mm=1e-7),
    # and non-watertight when weld_tol_mm=0.0 is explicitly requested.
    vc, tc = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    lines = []
    idx = 1
    for tri in tc:
        for vi in tri:
            x, y, z = vc[vi]
            lines.append(f"v {x} {y} {z}")
        lines.append(f"f {idx} {idx + 1} {idx + 2}")
        idx += 3
    p_cube = tmp_path / "unwelded_cube.obj"
    p_cube.write_text("\n".join(lines) + "\n", encoding="utf-8")

    part_welded = GpuBvhPart.from_obj("cube_w", p_cube, device="numpy")
    assert part_welded.watertight is True
    assert part_welded.verts_mm.shape[0] == 8

    part_raw = GpuBvhPart.from_obj("cube_raw", p_cube, weld_tol_mm=0.0, device="numpy")
    assert part_raw.watertight is False
    assert part_raw.verts_mm.shape[0] == 36


def test_step_io_nonmanifold_watertight_and_invalid_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """step_io marks non-manifold meshes non-watertight and ignores invalid worker env vars."""
    # Two cubes sharing an edge (x=10, y=0, z in [0,10]) -> 0 open edges, >=1 non-manifold edge.
    v1, t1 = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v2, t2 = _make_box_mesh((10.0, -10.0, 0.0), (20.0, 0.0, 10.0))
    v_all = np.vstack([v1, v2])
    t_all = np.vstack([t1, t2 + np.int32(v1.shape[0])])
    vw, tw, _fids, _vol, n_open, n_nm = _step_io._weld_and_orient_surface_mesh(
        v_all, t_all, weld_tol_mm=1e-7
    )
    assert n_open == 0
    assert n_nm > 0
    # Verify exact formula used by step_io metadata["watertight"] matches GpuBvhPart.watertight.
    meta_wt = bool(n_open == 0 and n_nm == 0 and int(tw.shape[0]) >= 4)
    part = GpuBvhPart.from_mesh("nm_cubes", vw, tw, device="numpy")
    assert meta_wt is False
    assert part.watertight is False

    # Invalid RUNOUT_STEP_WORKERS / RUNOUT_STEP_MIN_PARALLEL must not crash with ValueError.
    monkeypatch.setenv("RUNOUT_STEP_WORKERS", "invalid_int")
    monkeypatch.setenv("RUNOUT_STEP_MIN_PARALLEL", "not_a_number")
    assert _step_io._get_step_pool(2) is None
    assert _step_io._get_step_pool(100) is None


# ============================================================================
# Core regression cases
# ============================================================================


def test_vertex_welding_no_half_grid_boundary_split(tmp_path: Path) -> None:
    """Vertices 2e-12 mm apart straddling half-integer grid boundary weld into one vertex."""
    boundary = 0.5 * 1.0e-7 # 5e-8 mm
    verts = np.array(
        [
            [boundary - 1.0e-12, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [boundary + 1.0e-12, 0.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [3, 2, 4]], dtype=np.int32)

    p_stl = tmp_path / "half_grid.stl"
    write_binary_stl(p_stl, verts, tris)
    vw, tw = load_stl(p_stl, weld_tol_mm=1.0e-7)
    assert vw.shape[0] == 4
    assert tw.shape == (2, 3)

    # Also test _weld_points_tol_fp64 directly.
    uv, inv = _mesh_utils._weld_points_tol_fp64(verts, 1.0e-7)
    assert uv.shape[0] == 4
    assert inv[0] == inv[3]


def test_ascii_stl_nested_outer_loop_and_obj_homogeneous_w(tmp_path: Path) -> None:
    """Nested unclosed ASCII STL outer loop raises ValueError; OBJ v x y z w divides by w."""
    p_bad_stl = tmp_path / "nested_loop.stl"
    p_bad_stl.write_text(
        "\n".join(
            [
                "solid bad",
                "  facet normal 0 0 1",
                "    outer loop",
                "      vertex 0 0 0",
                "      vertex 1 0 0",
                "    outer loop",
                "      vertex 0 0 0",
                "      vertex 1 0 0",
                "      vertex 0 1 0",
                "    endloop",
                "  endfacet",
                "endsolid bad",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nested 'outer loop'"):
        load_stl(p_bad_stl)

    # OBJ homogeneous w (5 tokens) divides (x,y,z) by w; 6-token vertex color (x y z r g b) is untouched.
    p_obj = tmp_path / "homog_and_rgb.obj"
    p_obj.write_text(
        "\n".join(
            [
                "v 20 4 6 2",
                "v 10 0 0 1 0 0",
                "v 0 10 0",
                "f 1 2 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    vo, to = load_obj(p_obj, weld_tol_mm=0.0)
    assert to.shape == (1, 3)
    np.testing.assert_allclose(vo[0], [10.0, 2.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(vo[1], [10.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(vo[2], [0.0, 10.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_extreme_finite_coordinates_rejected(device: str) -> None:
    """Extreme 1e200 vertex coordinates raise ValueError instead of overflowing to NaN."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (1e200, 1e200, 1e200))
    with pytest.raises(ValueError, match="1e12"):
        GpuBvhPart.from_mesh("huge", v, t, device=device)

    # Also rejected when moving an ordinary part past 1e12 via update_rigid_transform.
    v_ok, t_ok = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    base = GpuBvhPart.from_mesh("ok_base", v_ok, t_ok, device=device)
    p = GpuBvhPart.from_rigid_clone(base, name="ok")
    with pytest.raises(ValueError, match="1e12"):
        p.update_rigid_transform(base, _trans(2.0e12, 0.0, 0.0))


@pytest.mark.parametrize("device", DEVICES)
def test_result_dataclasses_to_dict_json_serializable(device: str) -> None:
    """.to_dict produces JSON-serializable dicts even for WallThicknessResult(return_samples=True)."""
    v1, t1 = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v2, t2 = _make_box_mesh((12.0, 0.0, 0.0), (22.0, 10.0, 10.0))
    a = GpuBvhPart.from_mesh("a", v1, t1, device=device)
    b = GpuBvhPart.from_mesh("b", v2, t2, device=device)

    wt = check_wall_thickness_gpu(a, min_wall_mm=2.0, n_samples=200, return_samples=True, device=device)
    pd = pair_distance_gpu(a, b)
    ag = check_assembly_geometry_gpu({"a": a, "b": b}, device=device)
    sr = check_removable_gpu({"a": a, "b": b}, "a", (0.0, 0.0, 1.0), travel_mm=10.0, device=device)
    seq = check_assembly_sequence_gpu(
        {"a": a, "b": b},
        [SequenceStepSpec(parts=("a",), direction=(0.0, 0.0, 1.0), travel_mm=10.0)],
        device=device,
    )

    for res in (wt, pd, ag, sr, seq):
        d = res.to_dict()
        payload = json.dumps(d)
        assert isinstance(payload, str) and len(payload) > 2


def test_fp64_self_test_reuses_cached_kernel() -> None:
    """fp64_precision_self_test caches its Warp kernel as a module singleton."""
    if not warp_available():
        res = fp64_precision_self_test("numpy")
        assert res["passed"] is True
        return

    k1 = _runtime._get_fp64_probe_kernel()
    r1 = fp64_precision_self_test("cpu")
    k2 = _runtime._get_fp64_probe_kernel()
    r2 = fp64_precision_self_test("cpu")
    assert r1["passed"] is True and r2["passed"] is True
    assert k1 is not None and k1 is k2
