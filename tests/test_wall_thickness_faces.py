"""CPU-only zero-warp contract & wall-thickness triangle/face attribution tests (V1.1 Contract A)."""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import runout
from runout import (
    GpuBvhPart,
    SequenceStepSpec,
    WallThicknessResult,
    check_assembly_sequence_gpu,
    check_pair_distance,
    check_step_assembly,
    check_step_assembly_geometry_gpu,
    check_wall_thickness,
    check_wall_thickness_gpu,
    fp64_precision_self_test,
    pair_distance_gpu,
    resolve_device,
    verify_sequence,
    warp_available,
)
from runout.kernels_wall import WALL_SUMMARY_LEN

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    inward: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(verts_mm, tris, face_ids)`` for an axis-aligned box.

    Face IDs:
      0 = -Z, 1 = +Z, 2 = -Y, 3 = +Y, 4 = +X, 5 = -X.
    """
    x0, y0, z0 = (float(lo[0]), float(lo[1]), float(lo[2]))
    x1, y1, z1 = (float(hi[0]), float(hi[1]), float(hi[2]))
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
            [0, 2, 1], [0, 3, 2],  # face 0: -Z
            [4, 5, 6], [4, 6, 7],  # face 1: +Z
            [0, 1, 5], [0, 5, 4],  # face 2: -Y
            [2, 3, 7], [2, 7, 6],  # face 3: +Y
            [1, 2, 6], [1, 6, 5],  # face 4: +X
            [3, 0, 4], [3, 4, 7],  # face 5: -X
        ],
        dtype=np.int32,
    )
    if inward:
        tris = np.ascontiguousarray(tris[:, [0, 2, 1]], dtype=np.int32)
    face_ids = np.repeat(np.arange(6, dtype=np.int32), 2)
    return verts, tris, face_ids


def _make_hollow_box_mesh(
    outer_lo: tuple[float, float, float],
    outer_hi: tuple[float, float, float],
    inner_lo: tuple[float, float, float],
    inner_hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a watertight hollow box ``(verts_mm, tris, face_ids)``.

    Outer shell uses face IDs 0..5 (``-Z, +Z, -Y, +Y, +X, -X``);
    inner cavity shell uses face IDs 6..11 (``-Z, +Z, -Y, +Y, +X, -X``).
    """
    vo, to, fo = _make_box_mesh(outer_lo, outer_hi, inward=False)
    vi, ti, fi = _make_box_mesh(inner_lo, inner_hi, inward=True)
    verts = np.ascontiguousarray(np.vstack([vo, vi]), dtype=np.float64)
    tris = np.ascontiguousarray(np.vstack([to, ti + vo.shape[0]]), dtype=np.int32)
    face_ids = np.ascontiguousarray(np.concatenate([fo, fi + 6]), dtype=np.int32)
    return verts, tris, face_ids


def _make_u_channel_mesh(
    *,
    length_x: float = 20.0,
    wall_t: float = 4.0,
    gap_y: float = 1.0,
    base_h: float = 4.0,
    leg_h: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight extruded U-channel along X with 4.0 mm thick walls and a 1.0 mm air gap."""
    y0 = 0.0
    y1 = wall_t
    y2 = wall_t + gap_y
    y3 = 2.0 * wall_t + gap_y
    z0 = 0.0
    z1 = base_h
    z2 = base_h + leg_h

    # 8-vertex CCW 2D profile in (y, z) plane (outward normal of +X cap is +X)
    profile_yz = np.array(
        [
            [y0, z0],  # 0
            [y3, z0],  # 1
            [y3, z2],  # 2
            [y2, z2],  # 3
            [y2, z1],  # 4
            [y1, z1],  # 5
            [y1, z2],  # 6
            [y0, z2],  # 7
        ],
        dtype=np.float64,
    )
    n_p = profile_yz.shape[0]
    v_neg = np.column_stack([np.zeros(n_p), profile_yz])
    v_pos = np.column_stack([np.full(n_p, length_x), profile_yz])
    verts = np.ascontiguousarray(np.vstack([v_neg, v_pos]), dtype=np.float64)

    # Exact decomposition of the U-polygon into 6 triangles (CCW in (y, z))
    cap_tris = [
        (0, 1, 4),
        (0, 4, 5),
        (1, 2, 3),
        (1, 3, 4),
        (0, 5, 6),
        (0, 6, 7),
    ]
    tris_l: list[tuple[int, int, int]] = []
    # +X cap: CCW in (y, z) gives +X normal
    for a, b, c in cap_tris:
        tris_l.append((n_p + a, n_p + b, n_p + c))
    # -X cap: reversed gives -X normal
    for a, b, c in cap_tris:
        tris_l.append((a, c, b))
    # Extruded side quads
    for i in range(n_p):
        j = (i + 1) % n_p
        tris_l.append((i, j, n_p + j))
        tris_l.append((i, n_p + j, n_p + i))
    return verts, np.asarray(tris_l, dtype=np.int32)


def _point_to_triangle_dist(p: np.ndarray, tri_v: np.ndarray) -> float:
    """Exact distance from 3D point ``p`` to triangle ``tri_v (3, 3)``."""
    a, b, c = tri_v[0], tri_v[1], tri_v[2]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(p - a))
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(p - b))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return float(np.linalg.norm(p - (a + v * ab)))
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(p - c))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return float(np.linalg.norm(p - (a + w * ac)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + w * (c - b))))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return float(np.linalg.norm(p - (a + ab * v + ac * w)))


def test_lean_pyproject_and_zero_warp_import() -> None:
    """Core install has zero warp-lang dependency; warp moves to [gpu] and [cuda] extras."""
    pyproject_path = _REPO_ROOT / "pyproject.toml"
    raw = pyproject_path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        meta = tomllib.loads(raw)
        core_deps = meta["project"]["dependencies"]
        extras = meta["project"]["optional-dependencies"]
    else:  # pragma: no cover
        pytest.skip("Python < 3.11")

    assert any(d.startswith("numpy") for d in core_deps)
    assert any(d.startswith("scipy") for d in core_deps)
    assert not any("warp-lang" in d for d in core_deps)
    assert "gpu" in extras and any("warp-lang" in d for d in extras["gpu"])
    assert "cuda" in extras and any("warp-lang" in d for d in extras["cuda"])

    # In the lean CPU-only environment, warp is absent and runout resolves cleanly to numpy
    if "warp" not in sys.modules:
        assert warp_available() is False
        assert resolve_device("auto") == "numpy"
        assert resolve_device("cpu") == "numpy"
        assert resolve_device("numpy") == "numpy"
        with pytest.raises(ValueError, match="Warp/CUDA is unavailable"):
            resolve_device("cuda:0")

    fp64 = fp64_precision_self_test(device="auto")
    assert fp64["passed"] is True
    assert fp64["abs_err"] < 1.0e-14

    # Public aliases exported cleanly
    assert runout.check_wall_thickness is check_wall_thickness_gpu
    assert runout.check_pair_distance is pair_distance_gpu
    assert runout.check_step_assembly is check_step_assembly_geometry_gpu
    assert runout.verify_sequence is check_assembly_sequence_gpu


def test_from_arrays_constructor_variants() -> None:
    """GpuBvhPart.from_arrays accepts (name, verts, tris), (verts, tris), and keyword forms."""
    verts, tris, _ = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 2.0))

    p1 = GpuBvhPart.from_arrays("plate", verts, tris, device="auto")
    p2 = GpuBvhPart.from_arrays(verts, tris, name="plate2", device="cpu")
    p3 = GpuBvhPart.from_arrays(verts, tris, device="auto")
    p4 = GpuBvhPart.from_arrays(verts_mm=verts, tris=tris, name="plate4", device="numpy")
    p5 = GpuBvhPart.from_arrays(vertices=verts, triangles=tris, device="auto")

    for p in (p1, p2, p3, p4, p5):
        assert p.n_verts == 8
        assert p.n_tris == 12
        assert p.watertight is True
        assert p.volume_mm3 == pytest.approx(200.0, abs=1.0e-9)
    assert p1.name == "plate"
    assert p2.name == "plate2"
    assert p3.name == "part"
    assert p4.name == "plate4"
    assert p5.name == "part"


@pytest.mark.parametrize("device", ["auto", "cpu", "numpy"])
def test_thin_plate_wall_thickness_triangle_and_face_attribution(device: str) -> None:
    """40x40x2 mm plate: thinnest ~= 2.0 mm, origin & hit tris belong to opposing -Z/+Z faces."""
    verts, tris, face_ids = _make_box_mesh((0.0, 0.0, 0.0), (40.0, 40.0, 2.0))
    part = GpuBvhPart.from_arrays("thin_plate", verts, tris, device=device)
    # Confirm internal BVH subdivision occurred while wall thickness still attributes original tris
    assert part.n_tris == 12
    assert part.n_bvh_tris > part.n_tris

    res = check_wall_thickness(
        part,
        min_wall_mm=3.0,
        n_samples=2000,
        device=device,
        return_samples=True,
    )
    assert isinstance(res, WallThicknessResult)
    assert res.passed is False
    assert res.n_rays >= 2000
    assert res.n_valid_hits > 0
    assert res.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-6)

    # New sample arrays: exact int32 dtype & length
    assert res.sample_valid is not None
    assert res.sample_origin_tri is not None
    assert res.sample_hit_tri is not None
    assert res.sample_origin_tri.dtype == np.int32
    assert res.sample_hit_tri.dtype == np.int32
    assert res.sample_origin_tri.shape == (res.n_rays,)
    assert res.sample_hit_tri.shape == (res.n_rays,)

    valid = res.sample_valid
    assert int(np.count_nonzero(valid)) == res.n_valid_hits
    assert np.all(res.sample_origin_tri[valid] >= 0)
    assert np.all(res.sample_origin_tri[valid] < part.n_tris)
    assert np.all(res.sample_hit_tri[valid] >= 0)
    assert np.all(res.sample_hit_tri[valid] < part.n_tris)
    assert np.all(res.sample_origin_tri[valid] != res.sample_hit_tri[valid])
    assert np.all(res.sample_hit_tri[~valid] == -1)

    # Worst origin & hit triangles belong to opposing thin-wall faces (-Z=0 and +Z=1)
    assert isinstance(res.worst_origin_tri, int)
    assert isinstance(res.worst_hit_tri, int)
    assert 0 <= res.worst_origin_tri < part.n_tris
    assert 0 <= res.worst_hit_tri < part.n_tris
    assert res.worst_origin_tri != res.worst_hit_tri
    assert {int(face_ids[res.worst_origin_tri]), int(face_ids[res.worst_hit_tri])} == {0, 1}

    # Geometric verification: worst_point_a lies on worst_origin_tri & worst_point_b on worst_hit_tri
    assert res.worst_point_a is not None and res.worst_point_b is not None
    da = _point_to_triangle_dist(
        np.asarray(res.worst_point_a, dtype=np.float64),
        part.verts_mm[part.tris[res.worst_origin_tri]],
    )
    db = _point_to_triangle_dist(
        np.asarray(res.worst_point_b, dtype=np.float64),
        part.verts_mm[part.tris[res.worst_hit_tri]],
    )
    assert da < 1.0e-9
    assert db < 1.0e-9

    # Every thin valid ray (< 5 mm) connects the opposing -Z/+Z faces {0, 1}
    assert res.sample_chords_mm is not None
    thin_mask = valid & (res.sample_chords_mm < 5.0)
    assert int(np.count_nonzero(thin_mask)) > 100
    orig_f = face_ids[res.sample_origin_tri[thin_mask]]
    hit_f = face_ids[res.sample_hit_tri[thin_mask]]
    assert np.all(((orig_f == 0) & (hit_f == 1)) | ((orig_f == 1) & (hit_f == 0)))


def test_hollow_box_thin_2mm_vs_thick_10mm_face_attribution() -> None:
    """Hollow box with 2.0 mm roof wall (+Z) and 10.0 mm thick walls on all other 5 sides."""
    verts, tris, face_ids = _make_hollow_box_mesh(
        outer_lo=(0.0, 0.0, 0.0),
        outer_hi=(60.0, 60.0, 40.0),
        inner_lo=(10.0, 10.0, 10.0),
        inner_hi=(50.0, 50.0, 38.0),  # +Z wall = 40 - 38 = 2.0 mm; all other 5 walls = 10.0 mm
    )
    part = GpuBvhPart.from_arrays("hollow_box", verts, tris, device="auto")
    assert part.watertight is True
    assert part.n_components == 1

    res = check_wall_thickness(
        part,
        min_wall_mm=3.0,
        n_samples=4000,
        device="auto",
        return_samples=True,
    )
    assert res.passed is False
    assert res.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-6)
    assert res.median_mm == pytest.approx(10.0, abs=0.05)

    assert res.sample_valid is not None
    assert res.sample_chords_mm is not None
    assert res.sample_origin_tri is not None
    assert res.sample_hit_tri is not None
    valid = res.sample_valid

    # Strict invariants across all rays
    assert res.sample_origin_tri.dtype == np.int32
    assert res.sample_hit_tri.dtype == np.int32
    assert np.all(res.sample_origin_tri[valid] >= 0)
    assert np.all(res.sample_hit_tri[valid] >= 0)
    assert np.all(res.sample_hit_tri[~valid] == -1)

    # Worst ray must connect outer +Z (face 1) <-> inner cavity +Z (face 7)
    assert isinstance(res.worst_origin_tri, int)
    assert isinstance(res.worst_hit_tri, int)
    assert {int(face_ids[res.worst_origin_tri]), int(face_ids[res.worst_hit_tri])} == {1, 7}

    # All thin-wall rays (< 5.0 mm) map exclusively to outer +Z (1) <-> inner +Z (7)
    thin_idx = np.flatnonzero(valid & (res.sample_chords_mm < 5.0))
    assert thin_idx.size > 100
    for r_i in thin_idx:
        pair = {int(face_ids[res.sample_origin_tri[r_i]]), int(face_ids[res.sample_hit_tri[r_i]])}
        assert pair == {1, 7}

    # Thick-wall rays (~10.0 mm) connect opposing outer/inner pairs on the 5 thick faces
    thick_idx = np.flatnonzero(valid & (np.abs(res.sample_chords_mm - 10.0) < 0.05))
    assert thick_idx.size > 500
    expected_thick_pairs = {(0, 6), (2, 8), (3, 9), (4, 10), (5, 11)}
    seen_thick_pairs = {
        (
            min(int(face_ids[res.sample_origin_tri[r_i]]), int(face_ids[res.sample_hit_tri[r_i]])),
            max(int(face_ids[res.sample_origin_tri[r_i]]), int(face_ids[res.sample_hit_tri[r_i]])),
        )
        for r_i in thick_idx
    }
    assert seen_thick_pairs == expected_thick_pairs


def test_return_samples_false_still_populates_worst_tris_and_json_dict() -> None:
    """return_samples=False populates worst_origin_tri & worst_hit_tri and serializes cleanly."""
    verts, tris, face_ids = _make_hollow_box_mesh(
        outer_lo=(0.0, 0.0, 0.0),
        outer_hi=(60.0, 60.0, 40.0),
        inner_lo=(10.0, 10.0, 10.0),
        inner_hi=(50.0, 50.0, 38.0),
    )
    part = GpuBvhPart.from_arrays("hollow_box", verts, tris, device="auto")

    res_no_samples = check_wall_thickness(
        part,
        min_wall_mm=3.0,
        n_samples=2000,
        device="auto",
        return_samples=False,
    )
    res_with_samples = check_wall_thickness(
        part,
        min_wall_mm=3.0,
        n_samples=2000,
        device="auto",
        return_samples=True,
    )

    # Sample arrays absent when return_samples=False
    assert res_no_samples.sample_points_mm is None
    assert res_no_samples.sample_chords_mm is None
    assert res_no_samples.sample_valid is None
    assert res_no_samples.sample_origin_tri is None
    assert res_no_samples.sample_hit_tri is None

    # worst_origin_tri and worst_hit_tri MUST still be populated and match return_samples=True
    assert isinstance(res_no_samples.worst_origin_tri, int)
    assert isinstance(res_no_samples.worst_hit_tri, int)
    assert res_no_samples.worst_origin_tri == res_with_samples.worst_origin_tri
    assert res_no_samples.worst_hit_tri == res_with_samples.worst_hit_tri
    assert {int(face_ids[res_no_samples.worst_origin_tri]), int(face_ids[res_no_samples.worst_hit_tri])} == {1, 7}

    # Both results serialize to strict JSON (allow_nan=False)
    for res in (res_no_samples, res_with_samples):
        d = res.to_dict()
        for key in ("sample_origin_tri", "sample_hit_tri", "worst_origin_tri", "worst_hit_tri"):
            assert key in d
        encoded = json.dumps(d, allow_nan=False)
        decoded = json.loads(encoded)
        assert decoded["worst_origin_tri"] == res.worst_origin_tri
        assert decoded["worst_hit_tri"] == res.worst_hit_tri

    # Mutating returned sample arrays must not corrupt cached ray tables on subsequent calls
    assert res_with_samples.sample_origin_tri is not None
    assert res_with_samples.sample_hit_tri is not None
    orig_snap = res_with_samples.sample_origin_tri.copy()
    hit_snap = res_with_samples.sample_hit_tri.copy()
    res_with_samples.sample_origin_tri[:] = -999
    res_with_samples.sample_hit_tri[:] = -999

    res_again = check_wall_thickness(
        part,
        min_wall_mm=3.0,
        n_samples=2000,
        device="auto",
        return_samples=True,
    )
    assert res_again.sample_origin_tri is not None and res_again.sample_hit_tri is not None
    np.testing.assert_array_equal(res_again.sample_origin_tri, orig_snap)
    np.testing.assert_array_equal(res_again.sample_hit_tri, hit_snap)


def test_invalid_and_missed_rays_have_minus_one_hit_tri() -> None:
    """Air-gap-rejected rays and single-sheet all-miss rays set sample_hit_tri == -1."""
    # 1. Single open sheet -> zero valid hits, worst tris None, all sample_hit_tri == -1
    sheet_v = np.array(
        [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 20.0, 0.0], [0.0, 20.0, 0.0]],
        dtype=np.float64,
    )
    sheet_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    sheet = GpuBvhPart.from_arrays("sheet", sheet_v, sheet_t, ensure_outward=False, device="auto")
    r_sheet = check_wall_thickness(sheet, min_wall_mm=1.0, n_samples=200, device="auto", return_samples=True)
    assert r_sheet.n_valid_hits == 0
    assert r_sheet.passed is False
    assert r_sheet.worst_origin_tri is None
    assert r_sheet.worst_hit_tri is None
    assert r_sheet.sample_valid is not None and not np.any(r_sheet.sample_valid)
    assert r_sheet.sample_origin_tri is not None
    assert r_sheet.sample_hit_tri is not None
    assert r_sheet.sample_origin_tri.dtype == np.int32
    assert r_sheet.sample_hit_tri.dtype == np.int32
    assert r_sheet.sample_origin_tri.shape == (r_sheet.n_rays,)
    assert r_sheet.sample_hit_tri.shape == (r_sheet.n_rays,)
    assert np.all(r_sheet.sample_hit_tri == -1)

    # 2. U-channel with 4.0 mm legs & 1.0 mm exterior air gap -> midpoint rejection clears hit_tri to -1
    uv, ut = _make_u_channel_mesh(length_x=20.0, wall_t=4.0, gap_y=1.0, base_h=4.0, leg_h=16.0)
    uch = GpuBvhPart.from_arrays("u_channel", uv, ut, device="auto")
    assert uch.watertight is True
    r_u = check_wall_thickness(uch, min_wall_mm=2.0, n_samples=3000, device="auto", return_samples=True)
    assert r_u.passed is True
    assert r_u.thinnest_measured_mm == pytest.approx(4.0, abs=0.05)
    assert r_u.sample_valid is not None
    assert r_u.sample_origin_tri is not None
    assert r_u.sample_hit_tri is not None
    assert np.all(r_u.sample_hit_tri[r_u.sample_valid] >= 0)
    assert np.all(r_u.sample_origin_tri[r_u.sample_valid] >= 0)
    assert np.all(r_u.sample_hit_tri[~r_u.sample_valid] == -1)
    assert isinstance(r_u.worst_origin_tri, int) and r_u.worst_origin_tri >= 0
    assert isinstance(r_u.worst_hit_tri, int) and r_u.worst_hit_tri >= 0

    # 3. Open-top box (missing +Z face -> -Z rays miss while +/-X and +/-Y rays hit validly)
    bv, bt, bf = _make_box_mesh((0.0, 0.0, 0.0), (20.0, 2.0, 20.0))
    keep_mask = bf != 1  # remove +Z face
    open_box = GpuBvhPart.from_arrays(
        "open_box", bv, bt[keep_mask], ensure_outward=False, device="auto"
    )
    open_fids = bf[keep_mask]
    assert open_box.watertight is False
    r_open = check_wall_thickness(
        open_box, min_wall_mm=3.0, n_samples=1000, device="auto", return_samples=True
    )
    assert r_open.passed is False
    assert r_open.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-6)
    assert r_open.sample_valid is not None
    assert r_open.sample_origin_tri is not None
    assert r_open.sample_hit_tri is not None
    # Mix of valid hits and missed rays (rays from -Z face shoot into open +Z sky)
    assert int(np.count_nonzero(r_open.sample_valid)) > 0
    assert int(np.count_nonzero(~r_open.sample_valid)) > 0
    assert np.all(r_open.sample_origin_tri[r_open.sample_valid] >= 0)
    assert np.all(r_open.sample_hit_tri[r_open.sample_valid] >= 0)
    assert np.all(r_open.sample_hit_tri[~r_open.sample_valid] == -1)
    assert isinstance(r_open.worst_origin_tri, int) and isinstance(r_open.worst_hit_tri, int)
    assert {int(open_fids[r_open.worst_origin_tri]), int(open_fids[r_open.worst_hit_tri])} == {2, 3}


def test_inverted_winding_and_rotated_part_face_attribution() -> None:
    """Inverted-winding (ensure_outward=False) & rigidly rotated parts attribute thin faces accurately."""
    # Inverted-winding thin plate (2.0 mm in Z)
    vi, ti, fi = _make_box_mesh((0.0, 0.0, 0.0), (30.0, 30.0, 2.0), inward=True)
    p_inv = GpuBvhPart.from_arrays("inv_plate", vi, ti, ensure_outward=False, device="auto")
    assert p_inv.watertight is True
    assert p_inv.signed_volume_mm3 < 0.0

    r_inv = check_wall_thickness(p_inv, min_wall_mm=3.0, n_samples=1500, device="auto", return_samples=True)
    assert r_inv.passed is False
    assert r_inv.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-6)
    assert isinstance(r_inv.worst_origin_tri, int) and isinstance(r_inv.worst_hit_tri, int)
    assert {int(fi[r_inv.worst_origin_tri]), int(fi[r_inv.worst_hit_tri])} == {0, 1}
    assert r_inv.sample_valid is not None and r_inv.sample_hit_tri is not None
    assert np.all(r_inv.sample_hit_tri[r_inv.sample_valid] >= 0)
    assert np.all(r_inv.sample_hit_tri[~r_inv.sample_valid] == -1)

    # Rigidly rotated + translated hollow box preserves exact opposing thin-wall face pair {1, 7}
    vh, th, fh = _make_hollow_box_mesh(
        outer_lo=(0.0, 0.0, 0.0),
        outer_hi=(60.0, 60.0, 40.0),
        inner_lo=(10.0, 10.0, 10.0),
        inner_hi=(50.0, 50.0, 38.0),
    )
    p_h = GpuBvhPart.from_arrays("rot_hollow", vh, th, device="auto")
    ang = math.radians(37.0)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        dtype=np.float64,
    )
    T[:3, 3] = [125.0, -40.0, 75.0]
    p_h.set_transform(T)

    r_rot = check_wall_thickness(p_h, min_wall_mm=3.0, n_samples=2000, device="auto", return_samples=False)
    assert r_rot.passed is False
    assert r_rot.thinnest_measured_mm == pytest.approx(2.0, abs=1.0e-5)
    assert isinstance(r_rot.worst_origin_tri, int) and isinstance(r_rot.worst_hit_tri, int)
    assert {int(fh[r_rot.worst_origin_tri]), int(fh[r_rot.worst_hit_tri])} == {1, 7}


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_cpu_only_pair_distance_assembly_and_sequence_without_warp(device: str) -> None:
    """check_pair_distance, check_step_assembly, and verify_sequence work cleanly with zero warp-lang."""
    va, ta, _ = _make_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb_sep, tb_sep, _ = _make_box_mesh((12.5, 0.0, 0.0), (22.5, 10.0, 10.0))
    vb_pen, tb_pen, _ = _make_box_mesh((8.0, 1.0, 1.0), (18.0, 9.0, 9.0))

    pa = GpuBvhPart.from_arrays("a", va, ta, device=device)
    pb_sep = GpuBvhPart.from_arrays("b_sep", vb_sep, tb_sep, device=device)
    pb_pen = GpuBvhPart.from_arrays("b_pen", vb_pen, tb_pen, device=device)

    # check_pair_distance (separated & penetrating)
    r_sep = check_pair_distance(pa, pb_sep, device=device)
    assert r_sep.min_distance_mm == pytest.approx(2.5, abs=1.0e-9)
    assert r_sep.max_penetration_mm == 0.0
    assert r_sep.signed_clearance_mm == pytest.approx(2.5, abs=1.0e-9)

    r_pen = check_pair_distance(pa, pb_pen, device=device)
    assert r_pen.is_penetrating is True
    assert r_pen.max_penetration_mm == pytest.approx(2.0, abs=1.0e-9)
    assert r_pen.signed_clearance_mm == pytest.approx(-2.0, abs=1.0e-9)

    # check_step_assembly (clear vs clashing)
    asm_ok = check_step_assembly(
        {"a": pa, "b": pb_sep},
        min_clearance_mm=1.0,
        compute_overlap_volume=False,
        device=device,
    )
    assert asm_ok.passed is True
    assert asm_ok.min_clearance_mm == pytest.approx(2.5, abs=1.0e-9)

    asm_fail = check_step_assembly(
        {"a": pa, "b": pb_pen},
        min_clearance_mm=0.0,
        compute_overlap_volume=False,
        device=device,
    )
    assert asm_fail.passed is False
    assert asm_fail.min_clearance_mm == pytest.approx(-2.0, abs=1.0e-9)

    # verify_sequence (clear withdrawal vs blocked withdrawal)
    seq_clear = verify_sequence(
        {"a": pa, "b": pb_sep},
        [SequenceStepSpec(parts=("b",), direction=(-1.0, 0.0, 0.0), travel_mm=30.0)],
        device=device,
    )
    assert seq_clear.passed is True

    seq_blocked = verify_sequence(
        {"a": pa, "b": pb_sep},
        [SequenceStepSpec(parts=("b",), direction=(1.0, 0.0, 0.0), travel_mm=30.0)],
        device=device,
    )
    assert seq_blocked.passed is False
    assert seq_blocked.blocked_by == "a"


def test_gpu_wall_kernel_source_syntax_and_summary_contract() -> None:
    """Ensure GPU Warp kernel module & wall_thickness module parse cleanly with valid summary layout."""
    assert WALL_SUMMARY_LEN >= 17
    for rel in ("src/runout/kernels_wall.py", "src/runout/wall_thickness.py"):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        assert tree is not None
