"""Permanent regression tests for geometry, assembly, swept, CLI, I/O, runtime, and MuJoCo edge cases.

Covers:
1. Open-shell containment via generalized winding number (buried solids fail closed; exterior solids pass).
2. Chord-deflection tangency exemption (rejects through-penetrations and flat-face overlaps; passes curved chordal grazing).
3. Open surfaces crossing along shared edges/diagonals (symmetric detection; T-junctions and hinges stay clear).
4. Unreferenced vertex and degenerate triangle compaction in GpuBvhPart.
5. CLI ``pair``, ``poses``, and ``verify`` validation for ``--max-dist < --min-clearance`` and lower-bound flags.
6. Swept ``min_clearance_mm > 0`` flush-seat lift-off handling (flush seats pass; overhead/side/hovering/overlapping parts fail).
7. Crossing-only interference reports strictly positive penetration depth and strictly negative signed clearance.
8. Shared CPU thread pool retirement without shutting down pools referenced by other threads.
9. Swept clearance failure ``failure_t_mm`` matches exact gap ``min_gap_mm`` at that position.
10. Sub-micron overlap depth exact parity across NumPy, Warp CPU, and CUDA backends.
11. CLI ``check`` forwards ``--max-dist`` and avoids redundant per-pair witnesses on distant pairs.
12. ASCII STL loader tolerates non-UTF-8 bytes in solid names/comments.
13. Binary STL loader accepts trailing padding bytes and still rejects truncated files.
14. ``ContactPairSpec.max_contacts=32`` (explicit override) is preserved when bridge ``max_contacts_per_pair`` differs.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    SequenceStepSpec,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
)
from runout.cli import main as cli_main
from runout.mesh_io import load_stl, write_binary_stl
from runout.mesh_utils import _manifold3d_available
from runout.mujoco import ContactPairSpec, DEFAULT_MAX_CONTACTS_PER_PAIR, RunoutMjWarpBridge
from runout.runtime import _get_cpu_pool, warp_available


def _detect_devices() -> list[str]:
    devs: list[str] = ["numpy"]
    if warp_available():
        devs.insert(0, "cpu")
        try:
            import warp as wp

            if wp.is_cuda_available():
                devs.append("cuda:0")
        except Exception:
            pass
    return devs


DEVICES = _detect_devices()
HAS_M3D = _manifold3d_available()


# ---------------------------------------------------------------------------
# Geometry fixture builders
# ---------------------------------------------------------------------------


def _box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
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
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _cylinder_mesh(
    radius: float,
    z0: float,
    z1: float,
    n_seg: int = 64,
    angle_offset: float = 0.0,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False) + angle_offset
    bot_ring = np.stack(
        [cx + radius * np.cos(angles), cy + radius * np.sin(angles), np.full(n_seg, z0)],
        axis=1,
    )
    top_ring = np.stack(
        [cx + radius * np.cos(angles), cy + radius * np.sin(angles), np.full(n_seg, z1)],
        axis=1,
    )
    bot_c = np.array([[cx, cy, z0]], dtype=np.float64)
    top_c = np.array([[cx, cy, z1]], dtype=np.float64)
    verts = np.vstack([bot_ring, top_ring, bot_c, top_c]).astype(np.float64)
    idx_bc = 2 * n_seg
    idx_tc = 2 * n_seg + 1
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((i, j, n_seg + j))
        tris.append((i, n_seg + j, n_seg + i))
        tris.append((idx_bc, j, i))
        tris.append((idx_tc, n_seg + i, n_seg + j))
    return verts, np.asarray(tris, dtype=np.int32)


def _hollow_cylinder_bore_mesh(
    r_inner: float,
    r_outer: float,
    z0: float,
    z1: float,
    n_seg: int = 64,
    angle_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False) + angle_offset
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    bi = np.stack([r_inner * cos_a, r_inner * sin_a, np.full(n_seg, z0)], axis=1)
    ti = np.stack([r_inner * cos_a, r_inner * sin_a, np.full(n_seg, z1)], axis=1)
    bo = np.stack([r_outer * cos_a, r_outer * sin_a, np.full(n_seg, z0)], axis=1)
    to = np.stack([r_outer * cos_a, r_outer * sin_a, np.full(n_seg, z1)], axis=1)
    verts = np.vstack([bi, ti, bo, to]).astype(np.float64)
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        o_bi, o_ti, o_bo, o_to = 0, n_seg, 2 * n_seg, 3 * n_seg
        # Outer cylindrical wall (outward)
        tris.append((o_bo + i, o_bo + j, o_to + j))
        tris.append((o_bo + i, o_to + j, o_to + i))
        # Inner bore wall (inward toward axis)
        tris.append((o_bi + i, o_ti + j, o_bi + j))
        tris.append((o_bi + i, o_ti + i, o_ti + j))
        # Bottom annulus (-Z)
        tris.append((o_bi + i, o_bo + j, o_bo + i))
        tris.append((o_bi + i, o_bi + j, o_bo + j))
        # Top annulus (+Z)
        tris.append((o_ti + i, o_to + i, o_to + j))
        tris.append((o_ti + i, o_to + j, o_ti + j))
    return verts, np.asarray(tris, dtype=np.int32)


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _run_cli_json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    capsys.readouterr()
    code = cli_main(argv)
    out = capsys.readouterr().out
    return code, json.loads(out)


# ---------------------------------------------------------------------------
# 1. Buried solid inside a non-watertight shell fails closed (and exterior passes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_buried_solid_inside_open_shell_fails_and_exterior_passes(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 4 mm cube inside a 20 mm block missing one triangle must fail across all entry points."""
    v_outer, t_outer = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    # Drop one triangle on the +Z face to make a non-watertight 11-triangle open shell
    t_open = t_outer[:-1].copy()
    v_inner, t_inner = _box_mesh((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
    v_ext_top, t_ext_top = _box_mesh((-2.0, -2.0, 14.0), (2.0, 2.0, 18.0))
    v_ext_side, t_ext_side = _box_mesh((14.0, -2.0, -2.0), (18.0, 2.0, 2.0))

    open_block = GpuBvhPart.from_mesh("open_block", v_outer, t_open, device=device)
    open_block_inv = GpuBvhPart.from_mesh(
        "open_block_inv", v_outer, t_open[:, [0, 2, 1]].copy(), device=device, ensure_outward=False
    )
    inner = GpuBvhPart.from_mesh("inner", v_inner, t_inner, device=device)
    ext_top = GpuBvhPart.from_mesh("ext_top", v_ext_top, t_ext_top, device=device)
    ext_side = GpuBvhPart.from_mesh("ext_side", v_ext_side, t_ext_side, device=device)

    assert open_block.watertight is False
    assert open_block_inv.watertight is False

    # Buried cube fails closed for both outward and inverted open shells
    for shell in (open_block, open_block_inv):
        for res in (
            pair_distance_gpu(inner, shell),
            pair_distance_gpu(shell, inner),
            pair_distance_batch_gpu([(inner, shell)])[0],
            pair_distance_poses_gpu(inner, shell, [np.eye(4)])[0],
        ):
            assert res.is_penetrating is True
            assert res.min_distance_mm == pytest.approx(8.0, abs=1e-4)
            assert res.max_penetration_mm >= 8.0 - 1e-4
            assert res.signed_clearance_mm == pytest.approx(-res.max_penetration_mm, abs=1e-9)

        asm = check_assembly_geometry_gpu([shell, inner])
        assert asm.passed is False
        assert asm.min_clearance_mm < 0.0

    # Exterior cubes (outside open face and outside solid face) must NOT false-positive
    for ext in (ext_top, ext_side):
        for res in (
            pair_distance_gpu(ext, open_block),
            pair_distance_gpu(open_block, ext),
            pair_distance_batch_gpu([(ext, open_block)])[0],
            pair_distance_poses_gpu(ext, open_block, [np.eye(4)])[0],
        ):
            assert res.is_penetrating is False
            assert res.max_penetration_mm == 0.0
            assert res.signed_clearance_mm == pytest.approx(4.0, abs=1e-4)
        asm_ok = check_assembly_geometry_gpu([open_block, ext])
        assert asm_ok.passed is True

    # CLI check matches Python API
    asm_dir = tmp_path / f"open_buried_{device.replace(':', '_')}"
    asm_dir.mkdir()
    write_binary_stl(asm_dir / "open_block.stl", v_outer, t_open)
    write_binary_stl(asm_dir / "inner.stl", v_inner, t_inner)
    code, payload = _run_cli_json(["check", str(asm_dir), "--device", device, "--json"], capsys)
    assert code == 1
    assert payload["passed"] is False
    assert payload["min_clearance_mm"] <= -8.0 + 1e-3


# ---------------------------------------------------------------------------
# 2. Tessellation-tolerance guard rejects through-pins & flat overlaps, passes curved grazing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_vol", [True, False] if HAS_M3D else [False])
def test_chord_tangent_rejects_through_pin_and_flat_overlap_passes_curved_grazing(
    device: str,
    use_vol: bool,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """chord_deflection_mm=0.03 must reject through-pins & flat overlaps while passing curved tangency."""
    # (a) 1x1x40 box pin straight through 2 mm plate (centroid ~0.01 mm inside plate surface)
    v_plate, t_plate = _box_mesh((-10.0, -10.0, 0.0), (10.0, 10.0, 2.0))
    v_pin, t_pin = _box_mesh((-0.5, -0.5, -19.01), (0.5, 0.5, 20.99))
    plate = GpuBvhPart.from_mesh("plate", v_plate, t_plate, chord_deflection_mm=0.03, device=device)
    pin = GpuBvhPart.from_mesh("pin", v_pin, t_pin, chord_deflection_mm=0.03, device=device)

    asm_pin = check_assembly_geometry_gpu(
        [plate, pin], chord_penetration_guard=True, compute_overlap_volume=use_vol
    )
    assert asm_pin.passed is False
    assert asm_pin.pairs[0].passed is False

    # (b) Curved cylindrical pin (R=0.5, L=40) passing straight through 2 mm flat plate
    v_cpin, t_cpin = _cylinder_mesh(0.5, -19.01, 20.99, n_seg=48)
    cpin = GpuBvhPart.from_mesh("cpin", v_cpin, t_cpin, chord_deflection_mm=0.03, device=device)
    asm_cpin = check_assembly_geometry_gpu(
        [plate, cpin], chord_penetration_guard=True, compute_overlap_volume=use_vol
    )
    assert asm_cpin.passed is False
    assert asm_cpin.pairs[0].passed is False

    # (c) Flat 25 um face interference (10x10 contact => 2.5 mm^3 overlap)
    v_fa, t_fa = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_fb, t_fb = _box_mesh((9.975, 0.0, 0.0), (19.975, 10.0, 10.0))
    fa = GpuBvhPart.from_mesh("flat_a", v_fa, t_fa, chord_deflection_mm=0.03, device=device)
    fb = GpuBvhPart.from_mesh("flat_b", v_fb, t_fb, chord_deflection_mm=0.03, device=device)
    asm_flat = check_assembly_geometry_gpu(
        [fa, fb], chord_penetration_guard=True, compute_overlap_volume=use_vol
    )
    assert asm_flat.passed is False
    assert asm_flat.pairs[0].passed is False

    # Swept t=0 check also rejects the flat 25 um interference and through-pin under chord_deflection_mm=0.03
    sw_flat = check_removable_gpu(
        [fa, fb], "flat_b", (1.0, 0.0, 0.0), travel_mm=15.0, chord_penetration_guard=True
    )
    assert sw_flat.passed is False
    sw_pin = check_removable_gpu(
        [plate, pin], "pin", (0.0, 0.0, 1.0), travel_mm=30.0, chord_penetration_guard=True
    )
    assert sw_pin.passed is False

    # (d) Genuine curved shaft nominally tangent to a half-facet-rotated bore (chordal overlap ~0.012 mm < 0.03 mm)
    n_seg = 64
    v_shaft, t_shaft = _cylinder_mesh(10.0, 0.0, 12.0, n_seg=n_seg, angle_offset=0.0)
    v_bore, t_bore = _hollow_cylinder_bore_mesh(
        10.0, 16.0, 0.0, 12.0, n_seg=n_seg, angle_offset=math.pi / n_seg
    )
    shaft = GpuBvhPart.from_mesh("shaft", v_shaft, t_shaft, chord_deflection_mm=0.03, device=device)
    bore = GpuBvhPart.from_mesh("bore", v_bore, t_bore, chord_deflection_mm=0.03, device=device)

    asm_curved = check_assembly_geometry_gpu(
        [shaft, bore], chord_penetration_guard=True, compute_overlap_volume=use_vol
    )
    assert asm_curved.passed is True
    assert "chord_tangent" in asm_curved.pairs[0].decided_by

    # Under strict / chord_penetration_guard=False, the same curved overlap fails
    asm_strict = check_assembly_geometry_gpu(
        [shaft, bore], chord_penetration_guard=False, compute_overlap_volume=use_vol
    )
    assert asm_strict.passed is False

    # CLI pair rejects the flat 25 um overlap under --precision standard
    if not use_vol:
        p_fa = write_binary_stl(tmp_path / f"fa_{device.replace(':', '_')}.stl", v_fa, t_fa)
        p_fb = write_binary_stl(tmp_path / f"fb_{device.replace(':', '_')}.stl", v_fb, t_fb)
        code, payload = _run_cli_json(
            [
                "pair",
                str(p_fa),
                str(p_fb),
                "--precision",
                "standard",
                "--device",
                device,
                "--json",
            ],
            capsys,
        )
        assert code == 1
        assert payload["passed"] is False


# ---------------------------------------------------------------------------
# 3. Open surfaces crossing along shared edges (and non-crossing controls)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_open_surfaces_crossing_along_shared_edges_and_non_crossing_controls(device: str) -> None:
    """Crossed open quads along shared diagonals/seams must fail; T-junctions & hinges must pass."""
    # (a) Centered 10x10 quads in z=0 and y=0 with default diagonal splits intersecting at (0,0,0)
    v_z = np.array(
        [[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]], dtype=np.float64
    )
    t_q = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    v_y = np.array(
        [[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [5.0, 0.0, 5.0], [-5.0, 0.0, 5.0]], dtype=np.float64
    )

    qz = GpuBvhPart.from_mesh("quad_z", v_z, t_q, device=device)
    qy = GpuBvhPart.from_mesh("quad_y", v_y, t_q, device=device)

    for res in (
        pair_distance_gpu(qz, qy),
        pair_distance_gpu(qy, qz),
        pair_distance_batch_gpu([(qz, qy), (qy, qz)])[0],
        pair_distance_batch_gpu([(qz, qy), (qy, qz)])[1],
        pair_distance_poses_gpu(qz, qy, [np.eye(4)])[0],
        pair_distance_poses_gpu(qy, qz, [np.eye(4)])[0],
    ):
        assert res.has_strict_crossing is True
        assert res.is_penetrating is True
        assert res.signed_clearance_mm < 0.0

    assert check_assembly_geometry_gpu([qz, qy]).passed is False

    # (b) Horizontal quad split directly along the crossing seam y=0
    v_z_mid = np.array(
        [
            [-5.0, -5.0, 0.0],
            [5.0, -5.0, 0.0],
            [5.0, 0.0, 0.0],
            [-5.0, 0.0, 0.0],
            [5.0, 5.0, 0.0],
            [-5.0, 5.0, 0.0],
        ],
        dtype=np.float64,
    )
    t_z_mid = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]], dtype=np.int32)
    qz_mid = GpuBvhPart.from_mesh("quad_z_mid", v_z_mid, t_z_mid, device=device)
    for res in (pair_distance_gpu(qz_mid, qy), pair_distance_gpu(qy, qz_mid)):
        assert res.has_strict_crossing is True
        assert res.is_penetrating is True
        assert res.signed_clearance_mm < 0.0

    # (c) Shifted off-center crossing
    v_y_shift = v_y + np.array([0.75, 0.0, 0.25], dtype=np.float64)
    qy_shift = GpuBvhPart.from_mesh("quad_y_shift", v_y_shift, t_q, device=device)
    assert pair_distance_gpu(qz, qy_shift).has_strict_crossing is True
    assert check_assembly_geometry_gpu([qz, qy_shift]).passed is False

    # (d) Negative control: non-crossing T-junction (vertical quad stops at z=0, never enters z<0)
    v_t = np.array(
        [[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 10.0], [-5.0, 0.0, 10.0]], dtype=np.float64
    )
    qt = GpuBvhPart.from_mesh("quad_t", v_t, t_q, device=device)
    for res_t in (
        pair_distance_gpu(qz, qt),
        pair_distance_gpu(qt, qz),
        pair_distance_gpu(qz_mid, qt),
        pair_distance_gpu(qt, qz_mid),
    ):
        assert res_t.has_strict_crossing is False
        assert res_t.is_penetrating is False
    assert check_assembly_geometry_gpu([qz, qt]).passed is True

    # (e) Negative control: edge-touching 90-degree hinge along x=0, z=0
    v_h1 = np.array(
        [[0.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float64
    )
    v_h2 = np.array(
        [[0.0, -5.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, 5.0], [0.0, -5.0, 5.0]], dtype=np.float64
    )
    qh1 = GpuBvhPart.from_mesh("hinge_1", v_h1, t_q, device=device)
    qh2 = GpuBvhPart.from_mesh("hinge_2", v_h2, t_q, device=device)
    assert pair_distance_gpu(qh1, qh2).has_strict_crossing is False
    assert check_assembly_geometry_gpu([qh1, qh2]).passed is True


# ---------------------------------------------------------------------------
# 4. Unreferenced vertices & degenerate triangles compacted out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_unreferenced_vertices_and_degenerate_triangles_compacted(device: str) -> None:
    """Unused vertices and zero-area triangles must not pollute AABB, distances, or penetration."""
    v_a, t_a = _box_mesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    # Append stray unreferenced vertex at (100, 100, 100) + collinear triangle vertices
    v_a_dirty = np.vstack(
        [
            v_a,
            np.array(
                [
                    [100.0, 100.0, 100.0],  # unreferenced stray vertex
                    [50.0, 50.0, 50.0],  # collinear degenerate triangle
                    [51.0, 51.0, 51.0],
                    [52.0, 52.0, 52.0],
                ],
                dtype=np.float64,
            ),
        ]
    )
    t_a_dirty = np.vstack(
        [
            t_a,
            np.array(
                [
                    [0, 0, 1],  # repeated vertex index
                    [9, 10, 11],  # zero-area collinear triangle
                ],
                dtype=np.int32,
            ),
        ]
    )
    v_b, t_b = _box_mesh((99.0, 99.0, 99.0), (101.0, 101.0, 101.0))

    part_a = GpuBvhPart.from_mesh("cube_dirty", v_a_dirty, t_a_dirty, device=device)
    part_b = GpuBvhPart.from_mesh("cube_far", v_b, t_b, device=device)

    assert part_a.n_verts == 8
    assert part_a.n_tris == 12
    np.testing.assert_allclose(part_a.aabb_min_mm, [-1.0, -1.0, -1.0], atol=1e-9)
    np.testing.assert_allclose(part_a.aabb_max_mm, [1.0, 1.0, 1.0], atol=1e-9)

    expected_dist = 98.0 * math.sqrt(3.0)  # ~169.74098 mm
    for res in (
        pair_distance_gpu(part_a, part_b),
        pair_distance_gpu(part_b, part_a),
        pair_distance_batch_gpu([(part_a, part_b)])[0],
        pair_distance_poses_gpu(part_a, part_b, [np.eye(4)])[0],
    ):
        assert res.is_penetrating is False
        assert res.min_distance_mm == pytest.approx(expected_dist, abs=1e-3)
        assert res.signed_clearance_mm == pytest.approx(expected_dist, abs=1e-3)

    # All-degenerate mesh must raise ValueError cleanly
    v_deg = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    t_deg = np.array([[0, 1, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="no valid non-degenerate triangles"):
        GpuBvhPart.from_mesh("all_deg", v_deg, t_deg, device=device)


# ---------------------------------------------------------------------------
# 5. CLI pair / poses / verify validate --max-dist >= --min-clearance & lower-bound flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_cli_pair_poses_verify_max_dist_validation_and_lower_bound_flag(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--max-dist < --min-clearance must exit 2; valid culling passes and reports lower-bound flag."""
    v_a, t_a = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_b, t_b = _box_mesh((15.0, 0.0, 0.0), (25.0, 10.0, 10.0))  # 5 mm gap
    pa = write_binary_stl(tmp_path / f"a_{device.replace(':', '_')}.stl", v_a, t_a)
    pb = write_binary_stl(tmp_path / f"b_{device.replace(':', '_')}.stl", v_b, t_b)
    poses_path = tmp_path / f"poses_{device.replace(':', '_')}.json"
    poses_path.write_text(json.dumps([np.eye(4).tolist()]), encoding="utf-8")

    # pair: --max-dist 0.1 < --min-clearance 0.5 -> exit 2
    code_pair_bad = cli_main(
        ["pair", str(pa), str(pb), "--max-dist", "0.1", "--min-clearance", "0.5", "--device", device]
    )
    capsys.readouterr()
    assert code_pair_bad == 2

    # poses: --max-dist 0.1 < --min-clearance 0.5 -> exit 2
    code_poses_bad = cli_main(
        [
            "poses",
            str(pa),
            str(pb),
            "--transforms",
            str(poses_path),
            "--max-dist",
            "0.1",
            "--min-clearance",
            "0.5",
            "--device",
            device,
        ]
    )
    capsys.readouterr()
    assert code_poses_bad == 2

    # verify with poses gate violating max_dist < min_clearance -> exit 2
    cfg_path = tmp_path / f"verify_{device.replace(':', '_')}.json"
    cfg_path.write_text(
        json.dumps(
            {
                "gates": [
                    {
                        "name": "bad_poses_gate",
                        "type": "poses",
                        "file_a": str(pa),
                        "file_b": str(pb),
                        "transforms": str(poses_path),
                        "max_dist_mm": 0.1,
                        "min_clearance_mm": 0.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    code_verify_bad = cli_main(["verify", "--config", str(cfg_path), "--device", device])
    capsys.readouterr()
    assert code_verify_bad == 2

    # Valid --max-dist 1.0 >= --min-clearance 0.5 passes and flags lower bound
    code_p, pay_p = _run_cli_json(
        [
            "pair",
            str(pa),
            str(pb),
            "--max-dist",
            "1.0",
            "--min-clearance",
            "0.5",
            "--device",
            device,
            "--json",
        ],
        capsys,
    )
    assert code_p == 0
    assert pay_p["passed"] is True
    assert pay_p["distance_is_lower_bound"] is True

    code_ps, pay_ps = _run_cli_json(
        [
            "poses",
            str(pa),
            str(pb),
            "--transforms",
            str(poses_path),
            "--max-dist",
            "1.0",
            "--min-clearance",
            "0.5",
            "--device",
            device,
            "--json",
        ],
        capsys,
    )
    assert code_ps == 0
    assert pay_ps["passed"] is True
    assert pay_ps["worst_distance_is_lower_bound"] is True


# ---------------------------------------------------------------------------
# 6. Swept min_clearance_mm > 0 passes flush seats while catching real clearance/block faults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_swept_min_clearance_passes_flush_seat_and_catches_faults(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two flush 10 mm boxes lift cleanly with min_clearance=0.05; obstacles/non-flush gaps fail."""
    v_seat, t_seat = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_lid, t_lid = _box_mesh((0.0, 0.0, 10.0), (10.0, 10.0, 20.0))
    seat = GpuBvhPart.from_mesh("seat", v_seat, t_seat, device=device)
    lid = GpuBvhPart.from_mesh("lid", v_lid, t_lid, device=device)

    # Flush lift-off passes in check_removable_gpu, check_assembly_sequence_gpu, and CLI swept
    res = check_removable_gpu(
        [seat, lid], "lid", (0.0, 0.0, 1.0), travel_mm=20.0, min_clearance_mm=0.05
    )
    assert res.passed is True
    assert res.min_gap_mm is not None and res.min_gap_mm >= 0.05 - 1e-6

    seq = check_assembly_sequence_gpu(
        [seat, lid],
        [SequenceStepSpec(parts=("lid",), direction=(0.0, 0.0, -1.0), travel_mm=20.0)],
        min_clearance_mm=0.05,
    )
    assert seq.passed is True

    sw_dir = tmp_path / f"flush_{device.replace(':', '_')}"
    sw_dir.mkdir()
    write_binary_stl(sw_dir / "seat.stl", v_seat, t_seat)
    write_binary_stl(sw_dir / "lid.stl", v_lid, t_lid)
    code, pay = _run_cli_json(
        [
            "swept",
            str(sw_dir),
            "--part",
            "lid",
            "--dir",
            "0,0,1",
            "--min-clearance",
            "0.05",
            "--device",
            device,
            "--json",
        ],
        capsys,
    )
    assert code == 0
    assert pay["passed"] is True

    # Guardrail 1: overhead clip at z=20.02 blocks lift inside (0, 0.05]
    v_clip, t_clip = _box_mesh((0.0, 0.0, 20.02), (10.0, 10.0, 25.0))
    clip = GpuBvhPart.from_mesh("clip", v_clip, t_clip, device=device)
    res_clip = check_removable_gpu(
        [seat, lid, clip], "lid", (0.0, 0.0, 1.0), travel_mm=20.0, min_clearance_mm=0.05
    )
    assert res_clip.passed is False
    assert res_clip.reason == "blocked"
    assert res_clip.blocked_by == "clip"

    # Guardrail 2: parallel side wall with 0.02 mm gap (< 0.05 mm) fails clearance
    v_wall, t_wall = _box_mesh((10.02, 0.0, 0.0), (14.0, 10.0, 30.0))
    wall = GpuBvhPart.from_mesh("side_wall", v_wall, t_wall, device=device)
    res_wall = check_removable_gpu(
        [seat, lid, wall], "lid", (0.0, 0.0, 1.0), travel_mm=20.0, min_clearance_mm=0.05
    )
    assert res_wall.passed is False
    assert res_wall.reason == "clearance"

    # Guardrail 3: hovering non-flush lid (0.02 mm gap at t=0) fails clearance
    v_hover, t_hover = _box_mesh((0.0, 0.0, 10.02), (10.0, 10.0, 20.02))
    hover = GpuBvhPart.from_mesh("hover", v_hover, t_hover, device=device)
    res_hover = check_removable_gpu(
        [seat, hover], "hover", (0.0, 0.0, 1.0), travel_mm=20.0, min_clearance_mm=0.05
    )
    assert res_hover.passed is False
    assert res_hover.reason == "clearance"

    # Guardrail 4: interfering lid at t=0 (10 um overlap) fails
    v_ov, t_ov = _box_mesh((0.0, 0.0, 9.99), (10.0, 10.0, 19.99))
    ov = GpuBvhPart.from_mesh("ov", v_ov, t_ov, device=device)
    res_ov = check_removable_gpu(
        [seat, ov], "ov", (0.0, 0.0, 1.0), travel_mm=20.0, min_clearance_mm=0.05
    )
    assert res_ov.passed is False


# ---------------------------------------------------------------------------
# 7. Crossing-only interference reports strictly negative signed clearance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_crossing_only_interference_reports_strictly_negative_clearance(device: str) -> None:
    """Crossed bars with zero vertices inside the other solid must report signed_clearance_mm < 0."""
    v_x, t_x = _box_mesh((-50.0, -1.0, -1.0), (50.0, 1.0, 1.0))
    v_y, t_y = _box_mesh((-1.0, -50.0, -1.0), (1.0, 50.0, 1.0))
    v_y_shift, t_y_shift = _box_mesh((-0.7, -50.0, -0.7), (1.3, 50.0, 1.3))

    bar_x = GpuBvhPart.from_mesh("bar_x", v_x, t_x, device=device)
    bar_y = GpuBvhPart.from_mesh("bar_y", v_y, t_y, device=device)
    bar_y_shift = GpuBvhPart.from_mesh("bar_y_shift", v_y_shift, t_y_shift, device=device)

    for b in (bar_y, bar_y_shift):
        for res in (
            pair_distance_gpu(bar_x, b),
            pair_distance_gpu(b, bar_x),
            pair_distance_batch_gpu([(bar_x, b)])[0],
            pair_distance_poses_gpu(bar_x, b, [np.eye(4)])[0],
        ):
            assert res.is_penetrating is True
            assert res.max_penetration_mm > 0.0
            assert res.signed_clearance_mm < 0.0
            assert res.signed_clearance_mm == pytest.approx(-res.max_penetration_mm, abs=1e-9)

        asm = check_assembly_geometry_gpu([bar_x, b])
        assert asm.passed is False
        assert asm.min_clearance_mm < 0.0
        assert asm.pairs[0].signed_clearance_mm < 0.0


# ---------------------------------------------------------------------------
# 8. Shared CPU thread pool is never shut down while another thread holds it
# ---------------------------------------------------------------------------


def test_shared_cpu_pool_never_shut_down_while_referenced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Increasing requested workers or RUNOUT_CPU_THREADS must never shut down active pools."""
    pool_small = _get_cpu_pool(2, max_workers=2)
    pool_large = _get_cpu_pool(8)
    assert pool_small.submit(lambda: 42).result() == 42
    assert pool_large.submit(lambda: 99).result() == 99

    monkeypatch.setenv("RUNOUT_CPU_THREADS", "2")
    p_env_2 = _get_cpu_pool(2)
    monkeypatch.setenv("RUNOUT_CPU_THREADS", "4")
    p_env_4 = _get_cpu_pool(4)

    # Concurrent submissions to both old and new pool references must all succeed
    results: list[int] = []
    lock = threading.Lock()

    def _worker(pool: Any, val: int) -> None:
        r = pool.submit(lambda v=val: v * 2).result()
        with lock:
            results.append(r)

    threads = [
        threading.Thread(target=_worker, args=(p_env_2, i)) for i in range(4)
    ] + [
        threading.Thread(target=_worker, args=(p_env_4, i + 10)) for i in range(4)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert sorted(results) == [0, 2, 4, 6, 20, 22, 24, 26]


# ---------------------------------------------------------------------------
# 9. Swept clearance failure reports gap consistent with failure_t_mm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_swept_clearance_failure_position_matches_reported_gap(device: str) -> None:
    """Reported min_gap_mm on a clearance failure must match the exact distance at failure_t_mm."""
    u = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Case A: side boss 0.2 mm away mid-stroke with min_clearance=0.5 mm
    v_mov, t_mov = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    v_boss, t_boss = _box_mesh((10.2, 2.0, 12.0), (14.0, 8.0, 16.0))
    mov = GpuBvhPart.from_mesh("mov", v_mov, t_mov, device=device)
    boss = GpuBvhPart.from_mesh("boss", v_boss, t_boss, device=device)

    res_a = check_removable_gpu([mov, boss], "mov", u, travel_mm=20.0, min_clearance_mm=0.5)
    assert res_a.passed is False
    assert res_a.reason == "clearance"
    assert res_a.failure_t_mm is not None
    exact_a = pair_distance_gpu(mov, boss, offset_a_mm=u * res_a.failure_t_mm)
    assert exact_a.min_distance_mm == pytest.approx(res_a.min_gap_mm, abs=1e-4)

    # Case B: non-flush seat hovering at 0.02 mm with min_clearance=0.05 mm
    v_seat, t_seat = _box_mesh((0.0, 0.0, -10.02), (10.0, 10.0, -0.02))
    seat = GpuBvhPart.from_mesh("seat", v_seat, t_seat, device=device)
    res_b = check_removable_gpu([mov, seat], "mov", u, travel_mm=20.0, min_clearance_mm=0.05)
    assert res_b.passed is False
    assert res_b.reason == "clearance"
    assert res_b.failure_t_mm is not None
    exact_b = pair_distance_gpu(mov, seat, offset_a_mm=u * res_b.failure_t_mm)
    assert exact_b.min_distance_mm == pytest.approx(res_b.min_gap_mm, abs=1e-4)

    # Case C: angled wedge whose closest approach lies strictly in the interior of (0, travel)
    v_small, t_small = _box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    R = _rot_xyz(0.0, 35.0, 0.0)
    v_obs_raw, t_obs = _box_mesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    v_obs = (v_obs_raw @ R.T) + np.array([3.65, 1.0, 9.0], dtype=np.float64)
    small = GpuBvhPart.from_mesh("small", v_small, t_small, device=device)
    obs = GpuBvhPart.from_mesh("wedge_obs", v_obs, t_obs, device=device)

    res_c = check_removable_gpu([small, obs], "small", u, travel_mm=20.0, min_clearance_mm=0.5)
    assert res_c.passed is False
    assert res_c.reason == "clearance"
    assert res_c.failure_t_mm is not None
    exact_c = pair_distance_gpu(small, obs, offset_a_mm=u * res_c.failure_t_mm)
    assert exact_c.min_distance_mm == pytest.approx(res_c.min_gap_mm, abs=1e-4)


# ---------------------------------------------------------------------------
# 10. Sub-micron overlap depth exact parity across NumPy, Warp CPU, and CUDA
# ---------------------------------------------------------------------------


def test_submicron_overlap_depth_backend_parity() -> None:
    """Two 0.01 mm cubes overlapping by 0.3 um must agree across all available backends."""
    v_a, t_a = _box_mesh((0.0, 0.0, 0.0), (0.01, 0.01, 0.01))
    v_b, t_b = _box_mesh((0.0097, 0.0, 0.0), (0.0197, 0.01, 0.01))
    R = _rot_xyz(17.0, 29.0, 41.0)
    v_a_rot = v_a @ R.T
    v_b_rot = v_b @ R.T

    seen_axis: dict[str, float] = {}
    seen_rot: dict[str, float] = {}

    for dev in DEVICES:
        pa = GpuBvhPart.from_mesh("tiny_a", v_a, t_a, device=dev)
        pb = GpuBvhPart.from_mesh("tiny_b", v_b, t_b, device=dev)
        for res in (
            pair_distance_gpu(pa, pb),
            pair_distance_batch_gpu([(pa, pb)])[0],
            pair_distance_poses_gpu(pa, pb, [np.eye(4)])[0],
        ):
            assert res.is_penetrating is True
            assert res.max_penetration_mm == pytest.approx(0.0003, abs=1e-8)
            assert res.signed_clearance_mm == pytest.approx(-0.0003, abs=1e-8)
        seen_axis[dev] = pair_distance_gpu(pa, pb).signed_clearance_mm

        par = GpuBvhPart.from_mesh("tiny_a_rot", v_a_rot, t_a, device=dev)
        pbr = GpuBvhPart.from_mesh("tiny_b_rot", v_b_rot, t_b, device=dev)
        res_r = pair_distance_gpu(par, pbr)
        assert res_r.is_penetrating is True
        assert res_r.max_penetration_mm == pytest.approx(0.0003, abs=1e-8)
        assert res_r.signed_clearance_mm == pytest.approx(-0.0003, abs=1e-8)
        seen_rot[dev] = res_r.signed_clearance_mm

    ref_a = seen_axis["numpy"]
    ref_r = seen_rot["numpy"]
    for dev in DEVICES:
        assert abs(seen_axis[dev] - ref_a) < 1e-8
        assert abs(seen_rot[dev] - ref_r) < 1e-8


# ---------------------------------------------------------------------------
# 11. CLI check forwards --max-dist and avoids redundant witnesses on distant pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_cli_check_forwards_max_dist_and_caps_witnesses(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """runout check must honor --max-dist and only compute detailed witnesses for failing + top-10 pairs."""
    grid_dir = tmp_path / f"grid25_{device.replace(':', '_')}"
    grid_dir.mkdir()
    for i in range(5):
        for j in range(5):
            lo = (i * 20.0, j * 20.0, 0.0)
            hi = (i * 20.0 + 4.0, j * 20.0 + 4.0, 4.0)
            v, t = _box_mesh(lo, hi)
            write_binary_stl(grid_dir / f"p_{i}_{j}.stl", v, t)

    # Default check: 25 parts -> 300 pairs; at most 10 pairs should carry detailed witnesses
    code, pay = _run_cli_json(["check", str(grid_dir), "--device", device, "--json"], capsys)
    assert code == 0
    assert pay["passed"] is True
    assert pay["n_pairs_total"] == 300
    n_wit = sum(1 for pr in pay["pairs"] if pr.get("point_a_mm") is not None)
    assert 1 <= n_wit <= 10

    # --all-witnesses computes witnesses for every shown pair
    code_all, pay_all = _run_cli_json(
        ["check", str(grid_dir), "--all-witnesses", "--device", device, "--json"],
        capsys,
    )
    assert code_all == 0
    assert sum(1 for pr in pay_all["pairs"] if pr.get("point_a_mm") is not None) == 300

    # --max-dist 1.0 --min-clearance 0.5 culls all distant pairs (min gap is 16 mm)
    code_md, pay_md = _run_cli_json(
        [
            "check",
            str(grid_dir),
            "--max-dist",
            "1.0",
            "--min-clearance",
            "0.5",
            "--device",
            device,
            "--json",
        ],
        capsys,
    )
    assert code_md == 0
    assert pay_md["passed"] is True
    assert sum(1 for pr in pay_md["pairs"] if pr.get("point_a_mm") is not None) == 0

    # Add an interfering pair and ensure its witness IS included in default check
    v_ov, t_ov = _box_mesh((1.0, 1.0, 1.0), (5.0, 5.0, 5.0))
    write_binary_stl(grid_dir / "z_clash.stl", v_ov, t_ov)
    code_f, pay_f = _run_cli_json(["check", str(grid_dir), "--device", device, "--json"], capsys)
    assert code_f == 1
    assert pay_f["passed"] is False
    failing_pairs = [pr for pr in pay_f["pairs"] if not pr["passed"]]
    assert len(failing_pairs) >= 1
    assert all(pr.get("point_a_mm") is not None for pr in failing_pairs)


# ---------------------------------------------------------------------------
# 12. ASCII STL with non-UTF-8 byte in solid name loads cleanly
# ---------------------------------------------------------------------------


def test_ascii_stl_non_utf8_solid_name_loads_cleanly(tmp_path: Path) -> None:
    """ASCII STL containing Latin-1 / invalid UTF-8 bytes in solid name must not crash."""
    v, t = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    chunks: list[bytes] = [b"solid housing_\xff\xfe_rev1\n"]
    for i0, i1, i2 in t:
        v0, v1, v2 = v[i0], v[i1], v[i2]
        n = np.cross(v1 - v0, v2 - v0)
        ln = float(np.linalg.norm(n))
        if ln > 0.0:
            n = n / ln
        chunks.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n".encode("ascii"))
        chunks.append(b"    outer loop\n")
        for pt in (v0, v1, v2):
            chunks.append(f"      vertex {pt[0]:.6e} {pt[1]:.6e} {pt[2]:.6e}\n".encode("ascii"))
        chunks.append(b"    endloop\n  endfacet\n")
    chunks.append(b"endsolid housing_\xff\xfe_rev1\n")

    stl_path = tmp_path / "non_utf8.stl"
    stl_path.write_bytes(b"".join(chunks))

    verts_out, tris_out = load_stl(stl_path)
    assert tris_out.shape == (12, 3)
    assert verts_out.shape[0] == 8
    assert np.all(np.isfinite(verts_out))


# ---------------------------------------------------------------------------
# 13. Binary STL with trailing padding bytes loads cleanly; truncated fails
# ---------------------------------------------------------------------------


def test_binary_stl_trailing_bytes_accepted_and_truncated_rejected(tmp_path: Path) -> None:
    """Binary STL with trailing padding bytes (even with 'solid' header) loads; truncated fails."""
    v, t = _box_mesh((0.0, 0.0, 0.0), (5.0, 6.0, 7.0))
    base_path = write_binary_stl(tmp_path / "base.stl", v, t)
    raw = base_path.read_bytes()

    # Case A: standard binary header + 24 trailing padding bytes
    padded_path = tmp_path / "padded.stl"
    padded_path.write_bytes(raw + b"CAD_TRAILING_METADATA_24")
    vp, tp = load_stl(padded_path)
    assert tp.shape == (12, 3)
    np.testing.assert_allclose(vp.min(axis=0), [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(vp.max(axis=0), [5.0, 6.0, 7.0], atol=1e-5)

    # Case B: binary STL whose 80-byte header starts with "solid " + trailing padding bytes
    solid_hdr = b"solid exported_binary_mesh".ljust(80, b"\x00")
    solid_padded = tmp_path / "solid_hdr_padded.stl"
    solid_padded.write_bytes(solid_hdr + raw[80:] + b"\x00\x01\x02\x03EXTRA")
    vs, ts = load_stl(solid_padded)
    assert ts.shape == (12, 3)
    np.testing.assert_allclose(vs.max(axis=0), [5.0, 6.0, 7.0], atol=1e-5)

    # Case C: truncated binary STL (< 84 + 50 * n_tris) must raise ValueError
    trunc_path = tmp_path / "truncated.stl"
    trunc_path.write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        load_stl(trunc_path)


# ---------------------------------------------------------------------------
# 14. Explicit ContactPairSpec(max_contacts=32) preserved over bridge default
# ---------------------------------------------------------------------------


def test_contact_pair_spec_explicit_max_contacts_not_overridden() -> None:
    """Explicit ContactPairSpec(max_contacts=32) must stay 32 even if bridge default is 8."""
    assert DEFAULT_MAX_CONTACTS_PER_PAIR == 32

    spec_explicit = ContactPairSpec(geom_a=0, geom_b=1, max_contacts=32)
    spec_default = ContactPairSpec(geom_a=0, geom_b=2)
    assert spec_explicit.max_contacts == 32
    assert spec_default.max_contacts is None

    with pytest.raises(ValueError, match="max_contacts"):
        ContactPairSpec(geom_a=0, geom_b=1, max_contacts=0)

    if not warp_available():
        return

    import warp as wp

    wp.init()
    v, t = _box_mesh((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
    pa = GpuBvhPart.from_mesh("g0", v, t, device="cpu")
    pb = GpuBvhPart.from_mesh("g1", v, t, device="cpu")
    pc = GpuBvhPart.from_mesh("g2", v, t, device="cpu")

    mjw_mock = SimpleNamespace(
        ngeom=3,
        nv=6,
        geom_type=wp.array(np.array([7, 7, 7], dtype=np.int32), dtype=wp.int32, device="cpu"),
        geom_bodyid=wp.array(np.array([0, 1, 1], dtype=np.int32), dtype=wp.int32, device="cpu"),
    )
    bridge = RunoutMjWarpBridge(
        mjw_model=mjw_mock,
        parts={0: pa, 1: pb, 2: pc},
        pairs=[
            ContactPairSpec(geom_a=0, geom_b=1, max_contacts=32),
            ContactPairSpec(geom_a=0, geom_b=2),
        ],
        nworld=1,
        max_contacts_per_pair=8,
        use_geom_frame=False,
    )
    assert bridge._pairs[0].max_contacts == 32
    assert bridge._pairs[1].max_contacts == 8
    assert bridge._max_slots == 32
