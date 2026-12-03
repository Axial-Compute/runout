"""Permanent regression tests for core kernels, booleans, swept verification, concurrency, and NumPy isolation."""
from __future__ import annotations

import concurrent.futures
import inspect
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from runout import (
    CoaxialBoreSpec,
    GpuBvhPart,
    KeepOutSpec,
    SequenceStepSpec,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
)
from runout.distance import _BatchGpuState, _PoseBatchGpuState
from runout.kernels_swept import _SweptGpuState
from runout.mesh_utils import _manifold3d_available
from runout.runtime import warp_available

DEVICES = ["cpu", "numpy"] if warp_available() else ["numpy"]
HAS_M3D = _manifold3d_available()


#
# Deterministic mesh builders
#


def _make_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    subdiv: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an outward-oriented watertight axis-aligned box mesh with `12 * subdiv^2` triangles."""
    x0, y0, z0 = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
    if subdiv <= 1:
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

    n = int(subdiv)
    v_map: dict[tuple[int, int, int], int] = {}
    verts_l: list[tuple[float, float, float]] = []
    tris_l: list[tuple[int, int, int]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = v_map.get(key)
        if vid is None:
            vid = len(verts_l)
            v_map[key] = vid
            verts_l.append(
                (
                    x0 + (x1 - x0) * (ix / n),
                    y0 + (y1 - y0) * (iy / n),
                    z0 + (z1 - z0) * (iz / n),
                )
            )
        return vid

    def _add_face(pt_fn, flip: bool) -> None:
        for i in range(n):
            for j in range(n):
                a = _vid(*pt_fn(i, j))
                b = _vid(*pt_fn(i + 1, j))
                c = _vid(*pt_fn(i + 1, j + 1))
                d = _vid(*pt_fn(i, j + 1))
                if flip:
                    tris_l.append((a, c, b))
                    tris_l.append((a, d, c))
                else:
                    tris_l.append((a, b, c))
                    tris_l.append((a, c, d))

    _add_face(lambda i, j: (i, j, 0), True)
    _add_face(lambda i, j: (i, j, n), False)
    _add_face(lambda i, j: (i, 0, j), False)
    _add_face(lambda i, j: (i, n, j), True)
    _add_face(lambda i, j: (n, i, j), False)
    _add_face(lambda i, j: (0, i, j), True)
    return np.asarray(verts_l, dtype=np.float64), np.asarray(tris_l, dtype=np.int32)


def _make_cylinder_mesh(
    radius: float,
    z0: float,
    z1: float,
    *,
    n_seg: int = 48,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    xs = cx + radius * np.cos(ang)
    ys = cy + radius * np.sin(ang)
    v_bot = np.column_stack([xs, ys, np.full(n_seg, z0)])
    v_top = np.column_stack([xs, ys, np.full(n_seg, z1)])
    verts = np.vstack([v_bot, v_top, [[cx, cy, z0], [cx, cy, z1]]])
    ib, it = 2 * n_seg, 2 * n_seg + 1
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((i, j, n_seg + j))
        tris.append((i, n_seg + j, n_seg + i))
        tris.append((ib, j, i))
        tris.append((it, n_seg + i, n_seg + j))
    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(tris, dtype=np.int32)


def _make_hollow_square_tube_mesh(
    outer_half: float,
    inner_half: float,
    z0: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight square bore tube spanning `[z0, z1]` with square opening `[-inner_half, +inner_half]^2`."""
    oh, ih = float(outer_half), float(inner_half)
    # 4 outer corners + 4 inner corners at z0 (0..7) and z1 (8..15)
    ring_o = [(-oh, -oh), (oh, -oh), (oh, oh), (-oh, oh)]
    ring_i = [(-ih, -ih), (ih, -ih), (ih, ih), (-ih, ih)]
    verts = np.array(
        [[x, y, z0] for x, y in ring_o]
        + [[x, y, z0] for x, y in ring_i]
        + [[x, y, z1] for x, y in ring_o]
        + [[x, y, z1] for x, y in ring_i],
        dtype=np.float64,
    )
    tris: list[tuple[int, int, int]] = []
    for k in range(4):
        kn = (k + 1) % 4
        # Outer side wall (outward)
        tris.append((k, kn, 8 + kn))
        tris.append((k, 8 + kn, 8 + k))
        # Inner bore wall (normals pointing INWARD toward axis)
        ik, ikn = 4 + k, 4 + kn
        tris.append((ik, 8 + ikn, ikn))
        tris.append((ik, 8 + ik, 8 + ikn))
        # Bottom ring cap (normal -Z)
        tris.append((k, ik, ikn))
        tris.append((k, ikn, kn))
        # Top ring cap (normal +Z)
        tris.append((8 + k, 8 + kn, 8 + ikn))
        tris.append((8 + k, 8 + ikn, 8 + ik))
    return verts, np.asarray(tris, dtype=np.int32)


def _merge_meshes(
    meshes: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    vs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    off = 0
    for v, t in meshes:
        vs.append(np.asarray(v, dtype=np.float64))
        ts.append(np.asarray(t, dtype=np.int32) + off)
        off += v.shape[0]
    return np.vstack(vs), np.vstack(ts)


def _rot_x(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[1, 1], T[1, 2] = c, -s
    T[2, 1], T[2, 2] = s, c
    return T


def _rot_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    return T


#
# Mesh64 precision, status checking & fail-closed booleans
#


@pytest.mark.parametrize("device", DEVICES)
def test_large_coord_mesh64_boolean_and_assembly(device: str) -> None:
    """5,000 mm^3 interference at 10,000 mm coordinates must NOT be erased by FP32."""
    va, ta = _make_box_mesh((10_000.0, 0.0, 0.0), (10_010.0, 10_000.0, 1_000.0))
    vb, tb = _make_box_mesh((10_009.9995, 0.0, 0.0), (10_020.0, 10_000.0, 1_000.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)

    if HAS_M3D:
        ov = overlap_volume_mm3(pa, pb)
        assert math.isfinite(ov)
        assert abs(ov - 5_000.0) < 1.0, f"Expected ~5000 mm^3 overlap, got {ov}"

    res = check_assembly_geometry_gpu(
        {"a": pa, "b": pb}, compute_overlap_volume=True, device=device
    )
    assert res.passed is False
    if HAS_M3D:
        assert abs(res.max_overlap_mm3 - 5_000.0) < 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_non_manifold_and_open_shell_fail_closed(device: str) -> None:
    """Open shells and flipped-triangle non-manifold meshes must fail closed, never pass as 0 mm^3."""
    vb, tb = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    solid = GpuBvhPart.from_mesh("solid", vb, tb, device=device)

    # 1. Truncated open shell (missing far x=19 face, keeping x=9 face inside solid!) overlapping solid by 1 mm
    vo, to = _make_box_mesh((9.0, 0.0, 0.0), (19.0, 10.0, 10.0))
    to_open = np.vstack([to[:8], to[10:]])  # drops x=19 face, retains x=9 face strictly inside solid
    open_shell = GpuBvhPart.from_mesh("open_shell", vo, to_open, device=device)
    assert open_shell.watertight is False

    # 2. Closed topology with 1 flipped triangle (non-orientable / Error.NotManifold)
    tf = to.copy()
    tf[0] = tf[0, [0, 2, 1]]
    flipped = GpuBvhPart.from_mesh("flipped", vo, tf, ensure_outward=False, device=device)

    for bad_part in (open_shell, flipped):
        if HAS_M3D:
            ov = overlap_volume_mm3(solid, bad_part)
            assert math.isnan(ov), f"Expected NaN for non-manifold {bad_part.name}, got {ov}"

        asm = check_assembly_geometry_gpu(
            {"solid": solid, bad_part.name: bad_part},
            check_single_component=False,
            compute_overlap_volume=True,
            device=device,
        )
        assert asm.passed is False
        assert asm.min_clearance_mm < 0.0
        assert math.isfinite(asm.max_overlap_mm3)
        assert all(math.isfinite(p.overlap_mm3) for p in asm.pairs)

        # Keep-out check must also fail closed with finite overlap_mm3
        ko = KeepOutSpec(
            name="ko",
            kind="box",
            box_min_mm=(0.0, 0.0, 0.0),
            box_max_mm=(10.0, 10.0, 10.0),
        )
        asm_ko = check_assembly_geometry_gpu(
            {bad_part.name: bad_part},
            keep_outs=[ko],
            check_single_component=False,
            compute_overlap_volume=True,
            device=device,
        )
        assert asm_ko.passed is False
        assert asm_ko.keepout_clearances[0].passed is False
        assert math.isfinite(asm_ko.keepout_clearances[0].overlap_mm3)

        # Swept withdrawal of penetrating non-manifold mesh must fail closed
        rem = check_removable_gpu(
            {"solid": solid, bad_part.name: bad_part},
            moving=bad_part.name,
            outward=(1.0, 0.0, 0.0),
            travel_mm=20.0,
            device=device,
        )
        assert rem.passed is False
        assert rem.reason in ("blocked", "overlap")
        assert rem.certified_travel_mm is not None and rem.certified_travel_mm < 20.0

    # Specifically exercise the t=0 overlap path (penetration < 1e-5 so sweep reaches t=0,
    # where flipped-triangle non-manifold overlap_volume_mm3 returns NaN -> fail closed!)
    v_sh, t_sh = _make_box_mesh((9.999995, 0.0, 0.0), (19.999995, 10.0, 10.0))
    t_sh_flip = t_sh.copy()
    t_sh_flip[0] = t_sh_flip[0, [0, 2, 1]]
    flipped_t0 = GpuBvhPart.from_mesh("flipped_t0", v_sh, t_sh_flip, ensure_outward=False, device=device)
    rem_t0 = check_removable_gpu(
        {"solid": solid, "flipped_t0": flipped_t0},
        moving="flipped_t0",
        outward=(1.0, 0.0, 0.0),
        travel_mm=20.0,
        device=device,
    )
    assert rem_t0.passed is False
    assert rem_t0.reason == "overlap"
    assert rem_t0.certified_travel_mm == 0.0


#
# Continuous sliding-guide certification (no retaining-lip tunneling)
#


@pytest.mark.parametrize("device", DEVICES)
def test_sliding_guide_retaining_lip_caught_by_default(device: str) -> None:
    """Default sliding-guide check must catch a 0.01 mm retaining lip without tunneling."""
    # Shaft [0, 8] mm carrying a 2x2x0.02 mm flange at z in [0, 0.02] inside a flush 2x2 mm square bore
    v_shaft, t_shaft = _make_box_mesh((-0.5, -0.5, 0.02), (0.5, 0.5, 8.0))
    v_flange, t_flange = _make_box_mesh((-1.0, -1.0, 0.0), (1.0, 1.0, 0.02))
    if HAS_M3D:
        import manifold3d as m3d

        m_shaft = m3d.Manifold(
            m3d.Mesh64(vert_properties=v_shaft, tri_verts=t_shaft.astype(np.uint64))
        ) + m3d.Manifold(
            m3d.Mesh64(vert_properties=v_flange, tri_verts=t_flange.astype(np.uint64))
        )
        sm = m_shaft.to_mesh64()
        mover = GpuBvhPart.from_mesh(
            "shaft",
            np.asarray(sm.vert_properties[:, :3], dtype=np.float64),
            np.asarray(sm.tri_verts, dtype=np.int32),
            device=device,
        )
    else:
        # Still test merged multi-box watertight components cleanly
        vm, tm = _merge_meshes([(v_shaft, t_shaft), (v_flange, t_flange)])
        mover = GpuBvhPart.from_mesh("shaft", vm, tm, device=device)

    # Flush bore (2x2 mm inner opening, outer 4x4 mm, z in [0, 10])
    v_bore, t_bore = _make_hollow_square_tube_mesh(2.0, 1.0, 0.0, 10.0)
    bore_clear = GpuBvhPart.from_mesh("bore", v_bore, t_bore, device=device)

    # Control: smooth flush bore without lip MUST pass!
    r_pass = check_removable_gpu(
        {"shaft": mover, "bore": bore_clear},
        moving="shaft",
        outward=(0.0, 0.0, 1.0),
        sliding=("bore",),
        travel_mm=15.0,
        device=device,
    )
    assert r_pass.passed is True

    # Bore with 0.01 mm retaining lip at z in [2.25, 2.26] narrowing opening to 1.8x1.8 mm (half=0.9)
    v_lip, t_lip = _make_hollow_square_tube_mesh(1.0, 0.9, 2.25, 2.26)
    if HAS_M3D:
        import manifold3d as m3d

        m_bore = m3d.Manifold(
            m3d.Mesh64(vert_properties=v_bore, tri_verts=t_bore.astype(np.uint64))
        ) + m3d.Manifold(
            m3d.Mesh64(vert_properties=v_lip, tri_verts=t_lip.astype(np.uint64))
        )
        bm = m_bore.to_mesh64()
        bore_lip = GpuBvhPart.from_mesh(
            "bore",
            np.asarray(bm.vert_properties[:, :3], dtype=np.float64),
            np.asarray(bm.tri_verts, dtype=np.int32),
            device=device,
        )
    else:
        vbl, tbl = _merge_meshes([(v_bore, t_bore), (v_lip, t_lip)])
        bore_lip = GpuBvhPart.from_mesh("bore", vbl, tbl, device=device)

    # Default sliding_step_mm=None (~1 mm spacing) MUST catch the 0.01 mm retaining lip!
    r_fail = check_removable_gpu(
        {"shaft": mover, "bore": bore_lip},
        moving="shaft",
        outward=(0.0, 0.0, 1.0),
        sliding=("bore",),
        travel_mm=15.0,
        device=device,
    )
    assert r_fail.passed is False
    assert r_fail.reason == "blocked"
    assert r_fail.blocked_by == "bore"
    assert r_fail.failure_t_mm is not None
    assert 2.22 <= r_fail.failure_t_mm <= 2.27
    # certified_travel_mm must NOT report the full attempted travel!
    assert r_fail.certified_travel_mm is not None
    assert r_fail.certified_travel_mm < 14.0


#
# Swept batch queue overflow fallback forwards seating_window_mm
#


@pytest.mark.parametrize("device", DEVICES)
def test_swept_overflow_fallback_preserves_seating_window(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High-tri queue overflow fallback must keep seating_window_mm=0 for min_clearance_mm > 0."""
    # Force single-threaded Warp CPU batch path to hit the exact slice_cap overflow branch!
    monkeypatch.setenv("RUNOUT_CPU_THREADS", "1")
    v_m, t_m = _make_box_mesh((-1.0, -1.0, 0.6), (1.0, 1.0, 1.6), subdiv=9)  # 972 tris
    v_b1, t_b1 = _make_box_mesh((-3.0, -1.0, -1.0), (-0.1, 1.0, 0.0), subdiv=9)  # 972 tris
    v_b2, t_b2 = _make_box_mesh((0.1, -1.0, -1.0), (3.0, 1.0, 0.0), subdiv=9)  # 972 tris
    mover = GpuBvhPart.from_mesh("mover", v_m, t_m, device=device)
    blk1 = GpuBvhPart.from_mesh("blk1", v_b1, t_b1, device=device)
    blk2 = GpuBvhPart.from_mesh("blk2", v_b2, t_b2, device=device)

    res = check_removable_gpu(
        {"mover": mover, "blk1": blk1, "blk2": blk2},
        moving="mover",
        outward=(0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=1.0,
        device=device,
    )
    assert res.passed is False
    assert res.reason == "clearance"
    assert res.min_gap_mm is not None
    assert 0.59 <= res.min_gap_mm <= 0.6 + 1.0e-4


#
# Wall-thickness concurrency & owned sample arrays
#


@pytest.mark.parametrize("device", DEVICES)
def test_concurrent_wall_thickness_shared_part_isolation(device: str) -> None:
    """Independent threads calling check_wall_thickness_gpu on one part must never mix results."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 20.0, 20.0))
    plate = GpuBvhPart.from_mesh("plate", v, t, device=device)

    def _worker(idx: int) -> tuple[int, bool, float, int]:
        mw = 1.0 if (idx % 2 == 0) else 3.0
        r = check_wall_thickness_gpu(
            plate, min_wall_mm=mw, n_samples=1500, return_samples=True, device=device
        )
        assert r.sample_chords_mm is not None
        assert r.sample_valid is not None
        assert np.all(r.sample_chords_mm[r.sample_valid] > 1.9)
        return idx, bool(r.passed), float(r.thinnest_measured_mm), int(r.n_violations)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(_worker, range(16)))

    for idx, passed, thin, n_viol in outs:
        assert abs(thin - 2.0) < 1.0e-3
        if idx % 2 == 0:
            assert passed is True
            assert n_viol == 0
        else:
            assert passed is False
            assert n_viol > 0


@pytest.mark.parametrize("device", DEVICES)
def test_wall_thickness_returned_samples_are_owned_copies(device: str) -> None:
    """Later wall queries or caller mutation must not overwrite earlier returned arrays."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 10.0, 10.0))
    plate = GpuBvhPart.from_mesh("plate", v, t, device=device)

    r1 = check_wall_thickness_gpu(plate, min_wall_mm=1.0, n_samples=600, return_samples=True, device=device)
    assert r1.sample_points_mm is not None and r1.sample_chords_mm is not None
    pts1_snap = r1.sample_points_mm.copy()
    ch1_snap = r1.sample_chords_mm.copy()

    r2 = check_wall_thickness_gpu(plate, min_wall_mm=5.0, n_samples=600, return_samples=True, device=device)
    assert r2.sample_points_mm is not None and r2.sample_chords_mm is not None
    # Mutate r2 in place; must NOT corrupt r1 OR internal cache!
    r2.sample_points_mm[:] = -9999.0
    r2.sample_chords_mm[:] = -9999.0

    np.testing.assert_array_equal(r1.sample_points_mm, pts1_snap)
    np.testing.assert_array_equal(r1.sample_chords_mm, ch1_snap)

    r3 = check_wall_thickness_gpu(plate, min_wall_mm=1.0, n_samples=600, return_samples=True, device=device)
    assert r3.sample_points_mm is not None and r3.sample_chords_mm is not None
    np.testing.assert_array_equal(r3.sample_points_mm, pts1_snap)
    np.testing.assert_allclose(r3.sample_chords_mm, ch1_snap, atol=1e-12)


#
# Shallow overlap detected and escalated across all APIs
#


@pytest.mark.parametrize("device", DEVICES)
def test_shallow_overlap_single_batch_poses_and_assembly(device: str) -> None:
    """5e-6 mm overlap (0.0045 mm^3) must be detected on all APIs and fail default assembly."""
    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 30.0, 30.0))
    vb, tb = _make_box_mesh((9.999995, 0.0, 0.0), (20.0, 30.0, 30.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)

    # Boolean-free classification must already flag penetration
    r_single = pair_distance_gpu(pa, pb, compute_overlap_volume=False)
    assert r_single.is_penetrating is True
    assert r_single.max_penetration_mm == pytest.approx(5.0e-6, rel=1.0e-2)

    # With overlap volume requested, all 3 APIs must compute ~0.0045 mm^3
    if HAS_M3D:
        r_vol = pair_distance_gpu(pa, pb, compute_overlap_volume=True)
        assert r_vol.is_penetrating is True
        assert r_vol.overlap_mm3 == pytest.approx(0.0045, rel=1.0e-2)

        r_batch = pair_distance_batch_gpu([(pa, pb)], compute_overlap_volume=True)[0]
        assert r_batch.is_penetrating is True
        assert r_batch.overlap_mm3 == pytest.approx(0.0045, rel=1.0e-2)

        r_pose = pair_distance_poses_gpu(
            pa, pb, [np.eye(4, dtype=np.float64)], compute_overlap_volume=True
        )[0]
        assert r_pose.is_penetrating is True
        assert r_pose.overlap_mm3 == pytest.approx(0.0045, rel=1.0e-2)

    asm = check_assembly_geometry_gpu({"a": pa, "b": pb}, device=device)
    assert asm.passed is False
    if HAS_M3D:
        assert asm.max_overlap_mm3 == pytest.approx(0.0045, rel=1.0e-2)


#
# Inward-wound closed solids (ensure_outward=False)
#


@pytest.mark.parametrize("device", DEVICES)
def test_inward_wound_closed_solid_boolean_and_wall(device: str) -> None:
    """Inward-wound closed solids produce exact overlap volume and valid wall thickness."""
    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _make_box_mesh((9.0, 0.0, 0.0), (12.0, 2.0, 3.0))  # 1 x 2 x 3 = 6.0 mm^3 overlap
    pa = GpuBvhPart.from_mesh("a_inv", va, ta[:, [0, 2, 1]], ensure_outward=False, device=device)
    pb = GpuBvhPart.from_mesh("b_inv", vb, tb[:, [0, 2, 1]], ensure_outward=False, device=device)
    assert pa.signed_volume_mm3 < 0.0
    assert pb.signed_volume_mm3 < 0.0

    if HAS_M3D:
        ov = overlap_volume_mm3(pa, pb)
        assert ov == pytest.approx(6.0, rel=1.0e-4)

    asm = check_assembly_geometry_gpu({"a": pa, "b": pb}, device=device)
    assert asm.passed is False
    if HAS_M3D:
        assert asm.max_overlap_mm3 == pytest.approx(6.0, rel=1.0e-4)

    for use_cubql in (True, False):
        wt_ok = check_wall_thickness_gpu(
            pa, min_wall_mm=1.0, n_samples=500, use_cubql=use_cubql, device=device
        )
        assert wt_ok.n_valid_hits > 0
        assert wt_ok.thinnest_measured_mm == pytest.approx(10.0, abs=1.0e-3)
        assert wt_ok.passed is True

        wt_fail = check_wall_thickness_gpu(
            pa, min_wall_mm=12.0, n_samples=500, use_cubql=use_cubql, device=device
        )
        assert wt_fail.passed is False


#
# Submicron wall thickness
#


@pytest.mark.parametrize("device", DEVICES)
def test_submicron_wall_thickness_detected(device: str) -> None:
    """A 0.0005 mm (0.5 um) plate must report ~0.0005 mm, not 10 mm."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 0.0005))
    plate = GpuBvhPart.from_mesh("submicron", v, t, device=device)

    r_fail = check_wall_thickness_gpu(plate, min_wall_mm=0.001, n_samples=2000, device=device)
    assert r_fail.n_valid_hits > 0
    assert r_fail.thinnest_measured_mm == pytest.approx(0.0005, rel=1.0e-2)
    assert r_fail.passed is False

    r_pass = check_wall_thickness_gpu(plate, min_wall_mm=0.0002, n_samples=2000, device=device)
    assert r_pass.passed is True


#
# Nearly parallel skew segments exact clearance
#


@pytest.mark.parametrize("device", DEVICES)
def test_nearly_parallel_skew_edges_exact_clearance(device: str) -> None:
    """Nearly parallel skew edges (~1e-7 rad) must not overestimate exact clearance."""
    eps = 1.0e-7
    va = np.array(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [50.0, -10.0, 0.0]],
        dtype=np.float64,
    )
    ta = np.array([[0, 1, 2]], dtype=np.int32)
    # Closest edge is y = eps*x + 0.01 (starts at y=0.01 at x=0, tilts by 1e-7 rad, z=0.02)
    # True min distance is at x=0: hypot(0.01, 0.02) = sqrt(0.0005)
    vb = np.array(
        [[0.0, 0.01, 0.02], [100.0, 0.01 + 100.0 * eps, 0.02], [50.0, 10.0, 0.02]],
        dtype=np.float64,
    )
    tb = np.array([[0, 1, 2]], dtype=np.int32)
    pa = GpuBvhPart.from_mesh("tri_a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("tri_b", vb, tb, device=device)
    expected = math.hypot(0.01, 0.02)

    r_s = pair_distance_gpu(pa, pb, check_penetration=False)
    r_b = pair_distance_batch_gpu([(pa, pb)], check_penetration=False)[0]
    r_p = pair_distance_poses_gpu(pa, pb, [np.eye(4, dtype=np.float64)], check_penetration=False)[0]
    assert r_s.min_distance_mm == pytest.approx(expected, abs=1.0e-9)
    assert r_b.min_distance_mm == pytest.approx(expected, abs=1.0e-9)
    assert r_p.min_distance_mm == pytest.approx(expected, abs=1.0e-9)

    # Also test pure 1e-7 rad skew segment crossing mid-span (exact separation = 0.05 mm at x=50)
    va2 = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [50.0, 0.0, -5.0]], dtype=np.float64)
    vb2 = np.array(
        [[0.0, -50.0 * eps, 0.05], [100.0, 50.0 * eps, 0.05], [50.0, 0.0, 5.05]],
        dtype=np.float64,
    )
    pa2 = GpuBvhPart.from_mesh("skew_a", va2, ta, device=device)
    pb2 = GpuBvhPart.from_mesh("skew_b", vb2, tb, device=device)
    r_skew = pair_distance_gpu(pa2, pb2, check_penetration=False)
    assert r_skew.min_distance_mm == pytest.approx(0.05, abs=1.0e-9)


#
# Sheet piercing solid rotation invariance
#


@pytest.mark.parametrize("device", DEVICES)
def test_sheet_piercing_solid_rotation_invariant(device: str) -> None:
    """Axis-aligned open triangle piercing a box must match its 15-deg rotated result."""
    v_box, t_box = _make_box_mesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v_tri = np.array([[-3.0, -2.0, 0.0], [3.0, -2.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    t_tri = np.array([[0, 1, 2]], dtype=np.int32)

    for deg in (0.0, 15.0):
        T = _rot_x(deg)
        box = GpuBvhPart.from_mesh("box", v_box, t_box, transform_4x4=T, device=device)
        tri = GpuBvhPart.from_mesh("tri", v_tri, t_tri, transform_4x4=T, device=device)

        r_s = pair_distance_gpu(tri, box)
        r_b = pair_distance_batch_gpu([(tri, box)])[0]
        r_p = pair_distance_poses_gpu(tri, box, [np.eye(4, dtype=np.float64)])[0]
        for r in (r_s, r_b, r_p):
            assert r.is_penetrating is True
            assert r.max_penetration_mm == pytest.approx(2.0 / 3.0, abs=1.0e-5)

        asm = check_assembly_geometry_gpu(
            {"box": box, "tri": tri},
            check_single_component=False,
            compute_overlap_volume=False,
            device=device,
        )
        assert asm.passed is False

    # Control: open sheet resting FLUSH on top of box (z = 1.0) must NOT falsely flag penetration!
    v_top = np.array([[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.0, 0.5, 1.0]], dtype=np.float64)
    box0 = GpuBvhPart.from_mesh("box0", v_box, t_box, device=device)
    tri_top = GpuBvhPart.from_mesh("tri_top", v_top, t_tri, device=device)
    r_flush = pair_distance_gpu(tri_top, box0)
    assert r_flush.is_penetrating is False
    assert r_flush.min_distance_mm <= 1.0e-9


#
# Short cylinder coaxiality tilt detection
#


@pytest.mark.parametrize("device", DEVICES)
def test_short_cylinder_coaxiality_tilt(device: str) -> None:
    """A 5-deg tilted 0.5 mm short cylinder must report tilt_deg ~ 5.0 deg, not 0 deg."""
    v_ref, t_ref = _make_cylinder_mesh(5.0, -5.0, 5.0, n_seg=64)
    v_short, t_short = _make_cylinder_mesh(5.0, -0.25, 0.25, n_seg=64)
    ref_part = GpuBvhPart.from_mesh("ref", v_ref, t_ref, device=device)
    tilted_part = GpuBvhPart.from_mesh(
        "tilted", v_short, t_short, transform_4x4=_rot_x(5.0), device=device
    )

    spec = CoaxialBoreSpec(
        name="short_tilt",
        part_a="ref",
        part_b="tilted",
        axis_origin_mm=(0.0, 0.0, 0.0),
        axis_dir=(0.0, 0.0, 1.0),
        z_span_a_mm=(-5.0, 5.0),
        z_span_b_mm=(-1.0, 1.0),
        nominal_radius_mm=5.0,
        radial_search_tol_mm=1.0,
        is_bore_a=False,
        is_bore_b=False,
        max_axis_offset_mm=1.0,
        max_tilt_deg=1.0,
    )
    asm = check_assembly_geometry_gpu(
        {"ref": ref_part, "tilted": tilted_part},
        skip_pairs=[("ref", "tilted")],
        coaxial_bore_specs=[spec],
        device=device,
    )
    assert asm.passed is False
    assert len(asm.coaxial_results) == 1
    assert asm.coaxial_results[0].passed is False
    assert asm.coaxial_results[0].tilt_deg == pytest.approx(5.0, abs=1.0e-3)


#
# Near-rigid float32 rotation projection & scale matrix rejection
#


@pytest.mark.parametrize("device", DEVICES)
def test_f32_rotation_projection_and_scale_rejection(device: str) -> None:
    """Identical float32 rotations at x=1e7 must keep exact 1 mm gap; diag(1.00004) rejected."""
    va, ta = _make_box_mesh((1.0e7, 0.0, 0.0), (1.0e7 + 1.0, 1.0, 1.0))
    vb, tb = _make_box_mesh((1.0e7 + 2.0, 0.0, 0.0), (1.0e7 + 3.0, 1.0, 1.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)

    T_f32 = _rot_z(37.0).astype(np.float32).astype(np.float64)
    r_single = pair_distance_gpu(pa, pb, transform_a=T_f32, transform_b=T_f32)
    r_pose = pair_distance_poses_gpu(pa, pb, [T_f32], transforms_b=[T_f32])[0]
    assert r_single.min_distance_mm == pytest.approx(1.0, abs=1.0e-6)
    assert r_pose.min_distance_mm == pytest.approx(1.0, abs=1.0e-6)

    T_scale = np.diag([1.00004, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="orthonormal"):
        pair_distance_gpu(pa, pb, transform_a=T_scale, transform_b=T_scale)
    with pytest.raises(ValueError, match="orthonormal"):
        pair_distance_poses_gpu(pa, pb, [T_scale], transforms_b=[T_scale])
    with pytest.raises(ValueError, match="orthonormal"):
        GpuBvhPart.from_rigid_clone(pa, transform_4x4=T_scale)


#
# Shared state locks & int64 vertex indexing
#


@pytest.mark.parametrize("device", DEVICES)
def test_shared_state_locks_and_concurrent_queries(device: str) -> None:
    """Shared device state carries locks and concurrent distance/swept calls isolate cleanly."""
    assert hasattr(_PoseBatchGpuState("cpu"), "lock")
    assert hasattr(_BatchGpuState("cpu"), "lock")
    assert hasattr(_SweptGpuState("cpu"), "lock")

    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    vb, tb = _make_box_mesh((3.0, 0.0, 0.0), (5.0, 2.0, 2.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)

    def _run_mixed(i: int) -> None:
        r_d = pair_distance_gpu(pa, pb, offset_a_mm=(0.0, 0.0, 0.0))
        assert r_d.min_distance_mm == pytest.approx(1.0, abs=1.0e-6)
        r_p = pair_distance_poses_gpu(
            pa, pb, [np.eye(4, dtype=np.float64), _rot_z(0.0)]
        )
        assert all(abs(x.min_distance_mm - 1.0) < 1.0e-6 for x in r_p)
        r_s = check_removable_gpu(
            {"a": pa, "b": pb},
            moving="a",
            outward=(-1.0, 0.0, 0.0),
            travel_mm=5.0,
            device=device,
        )
        assert r_s.passed is True

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_run_mixed, range(12)))


def test_int64_vertex_index_arithmetic() -> None:
    """Vertex index stride scaling in Warp kernels uses wp.int64 before division."""
    from runout import kernels, kernels_swept

    src_k = inspect.getsource(kernels)
    src_s = inspect.getsource(kernels_swept)
    assert "(wp.int64(kl) * wp.int64(n_v)) // wp.int64(32)" in src_k
    assert "(wp.int64(gid) * wp.int64(n_verts_a)) // wp.int64(n_dense_a)" in src_s
    assert "(wp.int64(j) * wp.int64(n_verts_b)) // wp.int64(n_dense_b)" in src_s
    assert "(wp.int64(j) * wp.int64(n_verts_a)) // wp.int64(n_sweep_a)" in src_s
    assert "(wp.int64(j) * wp.int64(n_verts_b)) // wp.int64(n_sweep_b)" in src_s


#
# Rigid clone isolation & update_rigid_transform validation
#


@pytest.mark.parametrize("device", DEVICES)
def test_clone_translate_unaffected_by_later_base_edit(device: str) -> None:
    """Mutating base after from_rigid_clone must not corrupt clone.translate()."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    base = GpuBvhPart.from_mesh("base", v, t, device=device)
    clone = GpuBvhPart.from_rigid_clone(base, name="clone")

    base.translate((100.0, 0.0, 0.0))
    clone.translate((1.0, 0.0, 0.0))

    np.testing.assert_allclose(base.aabb_min_mm, [100.0, 0.0, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(clone.aabb_min_mm, [1.0, 0.0, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(clone.aabb_max_mm, [3.0, 2.0, 2.0], atol=1.0e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_update_rigid_transform_rejects_incompatible_base(device: str) -> None:
    """update_rigid_transform must validate topology and never leave proxy half-mutated."""
    v1, t1 = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    v2, t2 = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), subdiv=2)
    base1 = GpuBvhPart.from_mesh("b1", v1, t1, device=device)
    base2 = GpuBvhPart.from_mesh("b2", v2, t2, device=device)
    proxy = GpuBvhPart.from_rigid_clone(base1, name="proxy")

    verts_before = proxy.verts_mm.copy()
    tris_before = proxy.tris.copy()
    with pytest.raises(ValueError, match="topology mismatch"):
        proxy.update_rigid_transform(base2, np.eye(4, dtype=np.float64))
    np.testing.assert_array_equal(proxy.verts_mm, verts_before)
    np.testing.assert_array_equal(proxy.tris, tris_before)

    # Same vertex/tri counts but different triangle connectivity must also be rejected!
    t1_diff = t1.copy()
    t1_diff[0] = [0, 3, 1]
    base_diff_conn = GpuBvhPart.from_mesh(
        "b_diff", v1, t1_diff, ensure_outward=False, device=device
    )
    with pytest.raises(ValueError, match="connectivity"):
        proxy.update_rigid_transform(base_diff_conn, np.eye(4, dtype=np.float64))
    np.testing.assert_array_equal(proxy.verts_mm, verts_before)


#
# Containment-aware component counting
#


@pytest.mark.parametrize("device", DEVICES)
def test_oppositely_wound_disconnected_bodies_and_voids(device: str) -> None:
    """Disjoint oppositely wound boxes count as 2 bodies; true internal void counts as 1."""
    v1, t1 = _make_box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 4.0))
    v2, t2 = _make_box_mesh((10.0, 0.0, 0.0), (14.0, 4.0, 4.0))
    # Box 2 inverted, disjoint from Box 1
    vm, tm = _merge_meshes([(v1, t1), (v2, t2[:, [0, 2, 1]])])
    disjoint_opp = GpuBvhPart.from_mesh("opp", vm, tm, ensure_outward=False, device=device)
    assert disjoint_opp.watertight is True
    assert disjoint_opp.n_components == 2

    asm = check_assembly_geometry_gpu(
        {"opp": disjoint_opp}, check_single_component=True, device=device
    )
    assert asm.passed is False
    assert "opp" in asm.single_component_violations

    # True hollow solid (outer outward + inner inward void) -> n_components == 1
    vo, to = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vi, ti = _make_box_mesh((3.0, 3.0, 3.0), (7.0, 7.0, 7.0))
    vh, th = _merge_meshes([(vo, to), (vi, ti[:, [0, 2, 1]])])
    hollow = GpuBvhPart.from_mesh("hollow", vh, th, device=device)
    assert hollow.watertight is True
    assert hollow.n_components == 1

    # Hollow solid containing a third floating solid cube inside the void (depth 2) -> 2 bodies!
    vc, tc = _make_box_mesh((4.0, 4.0, 4.0), (6.0, 6.0, 6.0))
    vn, tn = _merge_meshes([(vo, to), (vi, ti[:, [0, 2, 1]]), (vc, tc)])
    nested = GpuBvhPart.from_mesh("nested", vn, tn, device=device)
    assert nested.n_components == 2


#
# Exact global min_clearance_mm incumbent in assembly check
#


@pytest.mark.parametrize("device", DEVICES)
def test_assembly_global_min_clearance_exact_incumbent(device: str) -> None:
    """Loose aabb_bound of a rotated far pair must not corrupt global min_clearance_mm."""
    # Pair AB: exact surface gap = 2.0 mm
    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    vb, tb = _make_box_mesh((4.0, 0.0, 0.0), (6.0, 2.0, 2.0))
    # Part C: long thin rod rotated 45 deg in XY so its AABB comes within ~0.42 mm of A,
    # while its true surface distance to A and B is > 5 mm!
    vc, tc = _make_box_mesh((-10.0, -0.5, 0.0), (10.0, 0.5, 2.0))
    T_c = _rot_z(45.0)
    T_c[:3, 3] = [-4.0, 10.0, 0.0]

    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)
    pc = GpuBvhPart.from_mesh("c", vc, tc, transform_4x4=T_c, device=device)

    d_ac = pair_distance_gpu(pa, pc).min_distance_mm
    d_bc = pair_distance_gpu(pb, pc).min_distance_mm
    expected_min = min(2.0, d_ac, d_bc)

    asm = check_assembly_geometry_gpu({"a": pa, "b": pb, "c": pc}, device=device)
    assert asm.passed is True
    assert asm.min_clearance_mm == pytest.approx(expected_min, abs=1.0e-6)


#
# Cold concurrent Warp initialization & module compilation
#


@pytest.mark.skipif(not warp_available(), reason="Warp CPU backend disabled")
def test_cold_concurrent_warp_module_loading() -> None:
    """Cold concurrent threads must safely init Warp and load all kernel modules."""
    script = r"""
import concurrent.futures
import numpy as np
from runout import GpuBvhPart, pair_distance_gpu, check_wall_thickness_gpu, check_removable_gpu

v0 = np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0],[0,0,2],[2,0,2],[2,2,2],[0,2,2]], dtype=np.float64)
t0 = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[3,0,4],[3,4,7]], dtype=np.int32)
v1 = v0 + np.array([3.0, 0.0, 0.0])

def worker(i: int) -> float:
    pa = GpuBvhPart.from_mesh(f"a{i}", v0, t0, device="cpu")
    pb = GpuBvhPart.from_mesh(f"b{i}", v1, t0, device="cpu")
    d = pair_distance_gpu(pa, pb).min_distance_mm
    wt = check_wall_thickness_gpu(pa, min_wall_mm=1.0, n_samples=200, device="cpu")
    rem = check_removable_gpu({"a": pa, "b": pb}, moving="a", outward=(-1, 0, 0), travel_mm=5.0, device="cpu")
    assert abs(d - 1.0) < 1e-6, d
    assert wt.passed is True
    assert rem.passed is True
    return d

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    vals = list(ex.map(worker, range(8)))
assert len(vals) == 8
"""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"Cold concurrent Warp failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


#
# certified_travel_mm on blocked sweeps
#


@pytest.mark.parametrize("device", DEVICES)
def test_certified_travel_on_blocked_withdrawal(device: str) -> None:
    """Blocked path must not report the full attempted travel as certified."""
    vm, tm = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    # Shim placed at z in [3.0, 3.5]: for min_clearance_mm=0.5, clearance fails around t=0.5 mm
    vs, ts = _make_box_mesh((0.0, 0.0, 3.0), (2.0, 2.0, 3.5))
    mover = GpuBvhPart.from_mesh("mover", vm, tm, device=device)
    shim = GpuBvhPart.from_mesh("shim", vs, ts, device=device)

    res = check_removable_gpu(
        {"mover": mover, "shim": shim},
        moving="mover",
        outward=(0.0, 0.0, 1.0),
        travel_mm=10.0,
        min_clearance_mm=0.5,
        device=device,
    )
    assert res.passed is False
    assert res.failure_t_mm is not None
    assert res.certified_travel_mm is not None
    assert 0.0 <= res.certified_travel_mm < 10.0


#
# Mutable mesh input arrays copied on construction
#


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_inputs_copied_on_construction(device: str) -> None:
    """Mutating caller verts/tris arrays after from_mesh must not corrupt the part."""
    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    vb, tb = _make_box_mesh((5.0, 0.0, 0.0), (7.0, 2.0, 2.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device=device)
    pb = GpuBvhPart.from_mesh("b", vb, tb, device=device)

    va[:] = 9999.0
    ta[:] = 0
    assert pair_distance_gpu(pa, pb).min_distance_mm == pytest.approx(3.0, abs=1.0e-9)
    np.testing.assert_allclose(pa.verts_mm.min(axis=0), [0.0, 0.0, 0.0], atol=1.0e-12)


#
# Swept clearance equality acceptance
#


@pytest.mark.parametrize("device", DEVICES)
def test_swept_clearance_accepts_exact_equality(device: str) -> None:
    """Exact representable clearance equality (0.5 mm & 0.1 mm) must PASS swept clearance."""
    for gap_val in (0.5, 0.1):
        vm, tm = _make_box_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        vf, tf = _make_box_mesh((1.0 + gap_val, 0.0, 0.0), (2.0 + gap_val, 1.0, 3.0))
        mover = GpuBvhPart.from_mesh("m", vm, tm, device=device)
        fixed = GpuBvhPart.from_mesh("f", vf, tf, device=device)

        r_eq = check_removable_gpu(
            {"m": mover, "f": fixed},
            moving="m",
            outward=(0.0, 0.0, 1.0),
            travel_mm=5.0,
            min_clearance_mm=gap_val,
            device=device,
        )
        assert r_eq.passed is True
        assert r_eq.min_gap_mm == pytest.approx(gap_val, abs=1.0e-9)

        r_tight = check_removable_gpu(
            {"m": mover, "f": fixed},
            moving="m",
            outward=(0.0, 0.0, 1.0),
            travel_mm=5.0,
            min_clearance_mm=gap_val + 1.0e-5,
            device=device,
        )
        assert r_tight.passed is False
        assert r_tight.reason == "clearance"

        r_loose = check_removable_gpu(
            {"m": mover, "f": fixed},
            moving="m",
            outward=(0.0, 0.0, 1.0),
            travel_mm=5.0,
            min_clearance_mm=gap_val - 1.0e-5,
            device=device,
        )
        assert r_loose.passed is True


#
# Unrounded wall-thickness cache / graph keys
#


def test_unrounded_wall_cache_and_graph_keys() -> None:
    """Wall-thickness cache and CUDA graph keys must use exact float values, not round()."""
    from runout import wall_thickness

    src = inspect.getsource(wall_thickness)
    assert "round(float(min_wall_mm)" not in src
    assert "round(float(crease_angle_deg)" not in src
    assert "round(float(crease_inset_mm)" not in src
    assert "round(float(max_opening_deg)" not in src
    assert "round(float(min_t)" not in src


#
# Nonfinite offsets rejected at every public boundary
#


@pytest.mark.parametrize("device", DEVICES)
def test_nonfinite_and_malformed_offsets_rejected(device: str) -> None:
    """NaN/Inf/wrong-length offsets must raise ValueError across single/batch/boolean APIs."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    pa = GpuBvhPart.from_mesh("a", v, t, device=device)
    pb = GpuBvhPart.from_mesh("b", v, t, device=device)

    for bad_off in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, -float("inf")),
        (1.0, 2.0),
    ):
        with pytest.raises(ValueError):
            pair_distance_gpu(pa, pb, offset_a_mm=bad_off)
        with pytest.raises(ValueError):
            pair_distance_batch_gpu([(pa, pb, bad_off)])
        if HAS_M3D:
            with pytest.raises(ValueError):
                overlap_volume_mm3(pa, pb, offset_a_mm=bad_off)
        with pytest.raises(ValueError):
            pa.translated(bad_off)


#
# Projective bottom row rejected
#


@pytest.mark.parametrize("device", DEVICES)
def test_projective_bottom_row_rejected(device: str) -> None:
    """Projective 4x4 matrices (non-[0,0,0,1] bottom row) must raise ValueError."""
    v, t = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    for bad_row in ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 2.0]):
        T_proj = np.eye(4, dtype=np.float64)
        T_proj[3, :] = bad_row
        with pytest.raises(ValueError, match="bottom row"):
            GpuBvhPart.from_mesh("p", v, t, transform_4x4=T_proj, device=device)

    # Non-projective affine uniform scale must still be accepted by from_mesh
    T_scale = np.diag([2.0, 2.0, 2.0, 1.0])
    scaled = GpuBvhPart.from_mesh("scaled", v, t, transform_4x4=T_scale, device=device)
    np.testing.assert_allclose(scaled.aabb_max_mm, [4.0, 4.0, 4.0], atol=1.0e-12)


#
# Atomic flag writes in Warp kernels
#


def test_atomic_flag_writes_in_warp_kernels() -> None:
    """Shared topology/cavity flag writes in Warp kernels must use atomic operations."""
    from runout import gpu_mesh_prep, kernels_wall

    src_prep = inspect.getsource(gpu_mesh_prep)
    src_wall = inspect.getsource(kernels_wall)
    assert "out_not_wt[0] = " not in src_prep
    assert "v_used[i0] = " not in src_prep
    assert "out_ok[0] = " not in src_wall
    assert "wp.atomic_max(out_not_wt" in src_prep
    assert "wp.atomic_min(out_ok" in src_wall


#
# Pure device="numpy" paths must not invoke warp_available()
#


def test_pure_numpy_paths_do_not_call_warp_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure device='numpy' batch/swept/sequence calls must not trigger warp_available()."""
    from runout import distance, swept

    def _forbid_warp() -> bool:
        raise AssertionError("warp_available() must not be called on pure device='numpy' path")

    va, ta = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    vb, tb = _make_box_mesh((4.0, 0.0, 0.0), (6.0, 2.0, 2.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device="numpy")
    pb = GpuBvhPart.from_mesh("b", vb, tb, device="numpy")

    monkeypatch.setattr(distance, "warp_available", _forbid_warp)
    monkeypatch.setattr(swept, "warp_available", _forbid_warp)

    r_batch = pair_distance_batch_gpu([(pa, pb)])
    assert len(r_batch) == 1
    assert r_batch[0].min_distance_mm == pytest.approx(2.0, abs=1.0e-9)

    r_rem = check_removable_gpu(
        {"a": pa, "b": pb}, moving="a", outward=(-1.0, 0.0, 0.0), travel_mm=5.0, device="numpy"
    )
    assert r_rem.passed is True

    r_seq = check_assembly_sequence_gpu(
        {"a": pa, "b": pb},
        steps=[SequenceStepSpec(parts=("a",), direction=(1.0, 0.0, 0.0), travel_mm=5.0)],
        device="numpy",
    )
    assert r_seq.passed is True
