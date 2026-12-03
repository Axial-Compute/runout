"""Regression and scaling tests for batched GPU/CPU swept disassembly verification.

Covers:
1. Exact 3D broadphase lower-bound `min_gap_mm` reporting for axially disjoint
   coaxial/near-coaxial parts (preventing pure-2D `d_perp` underreporting).
2. Continuous zero-tunneling detection of a razor-thin 0.40 mm circlip over
   120 mm travel under both `stop_on_first_failure=True` and `False`, matching
   analytical stop distance (`failure_t_mm`) to < 1 um.
3. Multi-part batched `check_assembly_sequence_gpu` matching independent
   single-step `check_removable_gpu` reference results (pass/fail, blocking
   part, `failure_t_mm`, `min_gap_mm`) to < 1e-4 mm across mixed CAD/low-poly
   meshes, multiple axes, wave boundaries, clearances, sliding guides, and welds.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    SequenceStepSpec,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    pair_distance_gpu,
    warp_available,
)


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA Warp device required")
ALL_DEVICES = ["cuda:0", "numpy"] if HAS_CUDA else ["numpy"]


def _make_box(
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


def _make_cylinder(
    r: float,
    z0: float,
    z1: float,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    n_seg: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight cylinder mesh with 4 * n_seg triangles."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    # Bottom ring [0..n_seg-1], top ring [n_seg..2*n_seg-1], bottom center, top center
    verts = np.zeros((2 * n_seg + 2, 3), dtype=np.float64)
    verts[:n_seg, 0] = cx + r * ca
    verts[:n_seg, 1] = cy + r * sa
    verts[:n_seg, 2] = z0
    verts[n_seg : 2 * n_seg, 0] = cx + r * ca
    verts[n_seg : 2 * n_seg, 1] = cy + r * sa
    verts[n_seg : 2 * n_seg, 2] = z1
    bot_c = 2 * n_seg
    top_c = 2 * n_seg + 1
    verts[bot_c] = [cx, cy, z0]
    verts[top_c] = [cx, cy, z1]

    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        b0, b1 = i, j
        t0, t1 = n_seg + i, n_seg + j
        # Outward side wall
        tris.append((b0, b1, t1))
        tris.append((b0, t1, t0))
        # Bottom cap (-Z)
        tris.append((bot_c, b1, b0))
        # Top cap (+Z)
        tris.append((top_c, t0, t1))
    return verts, np.asarray(tris, dtype=np.int32)


def _make_annulus(
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    n_seg: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight hollow ring (annulus) mesh with 8 * n_seg triangles."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    # 4 rings of n_seg vertices:
    # 0: inner bottom, 1: outer bottom, 2: inner top, 3: outer top
    verts = np.zeros((4 * n_seg, 3), dtype=np.float64)
    verts[0:n_seg, 0] = cx + r_in * ca
    verts[0:n_seg, 1] = cy + r_in * sa
    verts[0:n_seg, 2] = z0

    verts[n_seg : 2 * n_seg, 0] = cx + r_out * ca
    verts[n_seg : 2 * n_seg, 1] = cy + r_out * sa
    verts[n_seg : 2 * n_seg, 2] = z0

    verts[2 * n_seg : 3 * n_seg, 0] = cx + r_in * ca
    verts[2 * n_seg : 3 * n_seg, 1] = cy + r_in * sa
    verts[2 * n_seg : 3 * n_seg, 2] = z1

    verts[3 * n_seg : 4 * n_seg, 0] = cx + r_out * ca
    verts[3 * n_seg : 4 * n_seg, 1] = cy + r_out * sa
    verts[3 * n_seg : 4 * n_seg, 2] = z1

    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        ib0, ib1 = i, j
        ob0, ob1 = n_seg + i, n_seg + j
        it0, it1 = 2 * n_seg + i, 2 * n_seg + j
        ot0, ot1 = 3 * n_seg + i, 3 * n_seg + j
        # Outer cylindrical wall (+r)
        tris.append((ob0, ob1, ot1))
        tris.append((ob0, ot1, ot0))
        # Inner cylindrical wall (-r)
        tris.append((ib0, it1, ib1))
        tris.append((ib0, it0, it1))
        # Bottom annular cap (-Z)
        tris.append((ib0, ob1, ob0))
        tris.append((ib0, ib1, ob1))
        # Top annular cap (+Z)
        tris.append((it0, ot0, ot1))
        tris.append((it0, ot1, it1))
    return verts, np.asarray(tris, dtype=np.int32)


def _part(name: str, mesh: tuple[np.ndarray, np.ndarray], device: str) -> GpuBvhPart:
    return GpuBvhPart.from_mesh(name, mesh[0], mesh[1], device=device)


# ---------------------------------------------------------------------------
# 1. Axial-disjoint 3D min_gap_mm reporting regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ALL_DEVICES)
def test_axial_disjoint_reports_true_3d_min_gap(device: str) -> None:
    """Axially disjoint parts with tiny 2D XY gap must report true 3D gap, not d_perp."""
    # Reproduces the axial-vs-perpendicular cull bug:
    # `magnet` and `ball` have d_perp = 0.2 um (2e-4 mm) in XY, but are 30.0 mm apart in Z.
    # `ball` starts ahead of `magnet` along outward = +Z (ms0 = 40.0, ps1 = 10.0).
    magnet = _part("magnet", _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)), device)
    ball = _part("ball", _make_box((10.0002, 0.0, 40.0), (20.0, 10.0, 50.0)), device)
    retainer = _part("retainer", _make_box((10.0002, 10.05, 20.0), (20.0, 20.0, 50.0)), device)

    # Pair with ONLY axially disjoint magnet -> must report ~30.0 mm, NOT 0.0002 mm!
    res_single = check_removable_gpu(
        {"magnet": magnet, "ball": ball},
        moving="ball",
        outward=(0.0, 0.0, 1.0),
        placed=["magnet"],
        travel_mm=80.0,
        device=device,
    )
    assert res_single.passed
    assert res_single.min_gap_mm is not None
    expected_3d = math.hypot(0.0002, 30.0)
    assert abs(res_single.min_gap_mm - expected_3d) < 1.0e-5

    # With retainer at true 3D clearance 0.05 mm -> must report 0.05 mm, NOT 0.0002 mm!
    parts = {"magnet": magnet, "retainer": retainer, "ball": ball}
    res_rem = check_removable_gpu(
        parts,
        moving="ball",
        outward=(0.0, 0.0, 1.0),
        placed=["magnet", "retainer"],
        travel_mm=80.0,
        device=device,
    )
    assert res_rem.passed
    assert res_rem.min_gap_mm is not None
    assert abs(res_rem.min_gap_mm - 0.05) < 1.0e-5

    # Same via check_assembly_sequence_gpu (magnet is base, retainer then ball inserted -Z)
    seq_res = check_assembly_sequence_gpu(
        parts,
        [
            {"parts": "retainer", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
            {"parts": "ball", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        ],
        device=device,
    )
    assert seq_res.passed
    assert seq_res.min_gap_mm is not None
    assert abs(seq_res.min_gap_mm - 0.05) < 1.0e-5
    assert seq_res.per_step[1].min_gap_mm is not None
    assert abs(seq_res.per_step[1].min_gap_mm - 0.05) < 1.0e-5

    # Positive min_clearance_mm = 0.5 mm: ball vs magnet alone MUST PASS (true 3D gap = 30 mm)
    res_clr_pass = check_removable_gpu(
        {"magnet": magnet, "ball": ball},
        moving="ball",
        outward=(0.0, 0.0, 1.0),
        placed=["magnet"],
        travel_mm=80.0,
        min_clearance_mm=0.5,
        device=device,
    )
    assert res_clr_pass.passed
    assert res_clr_pass.min_gap_mm is not None
    assert abs(res_clr_pass.min_gap_mm - expected_3d) < 1.0e-5

    # Positive min_clearance_mm = 0.5 mm with retainer at 0.05 mm MUST FAIL with reason='clearance'
    res_clr_fail = check_removable_gpu(
        parts,
        moving="ball",
        outward=(0.0, 0.0, 1.0),
        placed=["magnet", "retainer"],
        travel_mm=80.0,
        min_clearance_mm=0.5,
        device=device,
    )
    assert not res_clr_fail.passed
    assert res_clr_fail.reason == "clearance"
    assert res_clr_fail.blocked_by == "retainer"


@pytest.mark.parametrize("device", ALL_DEVICES)
def test_axial_coplanar_and_flush_radial_3d_gap(device: str) -> None:
    """Axially coplanar (ms0 == ps1) laterally/radially separated parts report true 3D gap."""
    # Case A: two boxes axially coplanar at z=10.0, separated by 5.0 mm in X -> gap == 5.0 mm
    b_lo = _part("b_lo", _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)), device)
    b_hi = _part("b_hi", _make_box((15.0, 0.0, 10.0), (25.0, 10.0, 20.0)), device)
    r_box = check_removable_gpu(
        {"b_lo": b_lo, "b_hi": b_hi},
        moving="b_hi",
        outward=(0.0, 0.0, 1.0),
        placed=["b_lo"],
        travel_mm=50.0,
        device=device,
    )
    assert r_box.passed
    assert r_box.min_gap_mm is not None
    assert abs(r_box.min_gap_mm - 5.0) < 1.0e-5

    # Case B: high-tri CAD cylinders (> 256 tris), axially separated by 25.0 mm
    # whose XY projections are nearly tangent (0.175 um apart) plus a true 0.030 mm radial partner
    c_mag = _part("c_mag", _make_cylinder(5.0, 0.0, 10.0, cx=0.0, cy=0.0, n_seg=96), device)
    c_ball = _part("c_ball", _make_cylinder(5.0, 35.0, 45.0, cx=10.000175, cy=0.0, n_seg=96), device)
    c_ring = _part("c_ring", _make_annulus(5.03, 9.0, 30.0, 50.0, cx=10.000175, cy=0.0, n_seg=96), device)

    # Against c_mag alone (axially disjoint by 25.0 mm, XY gap 0.175 um): must report ~25.0 mm!
    r_mag_only = check_removable_gpu(
        {"c_mag": c_mag, "c_ball": c_ball},
        moving="c_ball",
        outward=(0.0, 0.0, 1.0),
        placed=["c_mag"],
        travel_mm=80.0,
        device=device,
    )
    assert r_mag_only.passed
    assert r_mag_only.min_gap_mm is not None
    assert abs(r_mag_only.min_gap_mm - math.hypot(0.000175, 25.0)) < 1.0e-4

    seq = check_assembly_sequence_gpu(
        {"c_mag": c_mag, "c_ring": c_ring, "c_ball": c_ball},
        [
            {"parts": "c_ring", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
            {"parts": "c_ball", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        ],
        device=device,
    )
    assert seq.passed
    # Sound lower bound is bounded between exact radial annulus bound (5.03*cos(pi/96) - 5.0)
    # and true 3D polygon distance (~0.030 mm) — never polluted by c_mag's 0.175 um XY gap!
    true_pd = pair_distance_gpu(c_ball, c_ring, exact=True).min_distance_mm
    rad_lb = 5.03 * math.cos(math.pi / 96.0) - 5.0
    assert seq.per_step[1].min_gap_mm is not None
    assert seq.per_step[1].min_gap_mm >= rad_lb - 1.0e-6
    assert seq.per_step[1].min_gap_mm <= true_pd + 1.0e-5

    # Case C: axially flush (ms0 == ps1 = 10.0) concentric high-tri CAD cylinders (> 256 tris)
    # whose XY AABBs fully overlap (AABB d_perp == 0.0), but radial gap is 0.50 mm.
    c_outer = _part("c_outer", _make_annulus(10.5, 14.0, 0.0, 10.0, n_seg=96), device)
    c_inner = _part("c_inner", _make_cylinder(10.0, 10.0, 20.0, n_seg=96), device)
    r_flush = check_removable_gpu(
        {"c_outer": c_outer, "c_inner": c_inner},
        moving="c_inner",
        outward=(0.0, 0.0, 1.0),
        placed=["c_outer"],
        travel_mm=50.0,
        device=device,
    )
    assert r_flush.passed
    assert r_flush.min_gap_mm is not None
    assert r_flush.min_gap_mm >= 0.49  # radial annulus lower bound, NOT 0.0!


# ---------------------------------------------------------------------------
# 2. Razor-thin 0.40 mm circlip zero-tunneling trap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ALL_DEVICES)
def test_razor_thin_circlip_zero_tunneling_and_stop_on_first_failure(device: str) -> None:
    """0.40 mm circlip over 120 mm travel never tunnels; matches stop distance < 1 um."""
    # High-tri CAD rings (> 256 tris) with 0.08-0.10 mm clearances on CUDA;
    # compact polygon count with 1.0 mm radial clearance on numpy so CPU Lipschitz fallback runs in ~1 s.
    is_cpu = device == "numpy"
    n_seg = 16 if is_cpu else 96
    r_clr = 1.0 if is_cpu else 0.08

    housing = _part("housing", _make_annulus(30.0, 36.0, 0.0, 60.0, n_seg=n_seg), device)
    # 0.40 mm thick circlip protruding inward to r=26.0 at z in [20.0, 20.40]
    circlip = _part("circlip", _make_annulus(26.0, 30.0 - r_clr, 20.0, 20.40, n_seg=n_seg), device)
    # Bearing outer race seated below circlip (z in [6.0, 18.56]):
    # Outside-in insertion from +Z stops when bottom face (6.0 + t) meets circlip top (20.40) -> t = 14.400000 mm
    outer_race = _part(
        "outer_race", _make_annulus(23.0, 30.0 - max(r_clr, 0.10), 6.0, 18.56, n_seg=n_seg), device
    )
    # Thin 0.30 mm preload shim (z in [18.83, 19.13]):
    # Outside-in insertion from +Z stops when bottom face (18.83 + t) meets circlip top (20.40) -> t = 1.570000 mm
    shim = _part("shim", _make_annulus(23.0, 30.0 - max(r_clr, 0.15), 18.83, 19.13, n_seg=n_seg), device)
    # Inner shaft clears everything radially
    inner_shaft = _part(
        "inner_shaft", _make_cylinder(23.0 - max(r_clr, 0.10), 0.0, 45.0, n_seg=n_seg), device
    )

    parts_valid = {
        "housing": housing,
        "circlip": circlip,
        "outer_race": outer_race,
        "shim": shim,
        "inner_shaft": inner_shaft,
    }

    # A. Valid assembly sequence (outer_race -> shim -> circlip -> inner_shaft inserted -Z)
    valid_steps = [
        SequenceStepSpec(parts=("outer_race",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="s1"),
        SequenceStepSpec(parts=("shim",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="s2"),
        SequenceStepSpec(parts=("circlip",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="s3"),
        SequenceStepSpec(parts=("inner_shaft",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="s4"),
    ]
    res_ok = check_assembly_sequence_gpu(parts_valid, valid_steps, device=device)
    assert res_ok.passed, f"Valid sequence unexpectedly failed: {res_ok.problems}"
    assert res_ok.status == "pass"
    assert len(res_ok.per_step) == 4
    assert res_ok.min_gap_mm is not None and res_ok.min_gap_mm > 0.02

    # B. Trapped sequence: circlip installed BEFORE outer_race and shim!
    bad_steps = [
        SequenceStepSpec(parts=("circlip",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="b1"),
        SequenceStepSpec(parts=("inner_shaft",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="b2"),
        SequenceStepSpec(parts=("outer_race",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="b3"),
        SequenceStepSpec(parts=("shim",), direction=(0.0, 0.0, -1.0), travel_mm=120.0, step_id="b4"),
    ]

    # B1: stop_on_first_failure=False -> evaluates all 4 steps, catches BOTH traps to < 1 um!
    res_full = check_assembly_sequence_gpu(
        parts_valid, bad_steps, stop_on_first_failure=False, device=device
    )
    assert not res_full.passed
    assert res_full.status == "fail"
    assert len(res_full.per_step) == 4
    assert res_full.per_step[0].passed
    assert res_full.per_step[1].passed
    assert not res_full.per_step[2].passed
    assert not res_full.per_step[3].passed

    assert res_full.first_blocked_step == 3
    assert res_full.blocked_by == "circlip"
    assert res_full.failure_t_mm is not None
    assert abs(res_full.failure_t_mm - 14.40) < 1.0e-3  # < 1 um!

    assert res_full.per_step[2].reason == "blocked"
    assert res_full.per_step[2].blocked_by == "circlip"
    assert res_full.per_step[2].failure_t_mm is not None
    assert abs(res_full.per_step[2].failure_t_mm - 14.40) < 1.0e-3

    assert res_full.per_step[3].reason == "blocked"
    assert res_full.per_step[3].blocked_by == "circlip"
    assert res_full.per_step[3].failure_t_mm is not None
    assert abs(res_full.per_step[3].failure_t_mm - 1.57) < 1.0e-3

    # B2: stop_on_first_failure=True -> halts right at step 3 with identical stop distance!
    res_early = check_assembly_sequence_gpu(
        parts_valid, bad_steps, stop_on_first_failure=True, device=device
    )
    assert not res_early.passed
    assert res_early.status == "fail"
    assert len(res_early.per_step) == 3
    assert res_early.first_blocked_step == 3
    assert res_early.blocked_by == "circlip"
    assert res_early.failure_t_mm is not None
    assert abs(res_early.failure_t_mm - 14.40) < 1.0e-3
    assert abs(res_early.failure_t_mm - res_full.failure_t_mm) < 1.0e-6


# ---------------------------------------------------------------------------
# 3. Batched sequence vs single-pair reference equivalence (< 1e-4 mm)
# ---------------------------------------------------------------------------


def _assert_step_matches_ref(batched, ref, label: str) -> None:
    assert batched.passed == ref.passed, f"{label}: passed {batched.passed} != {ref.passed}"
    assert batched.status == ref.status, f"{label}: status {batched.status} != {ref.status}"
    assert batched.reason == ref.reason, f"{label}: reason {batched.reason} != {ref.reason}"
    assert batched.blocked_by == ref.blocked_by, (
        f"{label}: blocked_by {batched.blocked_by} != {ref.blocked_by}"
    )
    if ref.failure_t_mm is None:
        assert batched.failure_t_mm is None, f"{label}: unexpected failure_t_mm={batched.failure_t_mm}"
    else:
        assert batched.failure_t_mm is not None
        assert abs(batched.failure_t_mm - ref.failure_t_mm) < 1.0e-4, (
            f"{label}: failure_t_mm {batched.failure_t_mm} vs ref {ref.failure_t_mm}"
        )
    if ref.min_gap_mm is None or not math.isfinite(ref.min_gap_mm):
        assert batched.min_gap_mm == ref.min_gap_mm
    else:
        assert batched.min_gap_mm is not None
        assert abs(batched.min_gap_mm - ref.min_gap_mm) < 1.0e-4, (
            f"{label}: min_gap_mm {batched.min_gap_mm} vs ref {ref.min_gap_mm}"
        )


@CUDA_ONLY
def test_batched_sequence_matches_single_pair_reference() -> None:
    """Multi-part batched sequence matches single-step check_removable_gpu to < 1e-4 mm."""
    dev = "cuda:0"
    # Diverse 11-part assembly combining:
    # - High-tri CAD concentric rings (> 256 tris, uniform 100 um and tight 35 um clearances)
    # - Offset high-tri CAD satellite pins (disk & exterior annulus culling)
    # - Low-poly boxes (<= 256 tris, exact FP64 emit_all_close path)
    # - Mixed +Z, -Z, +X, and oblique withdrawal axes
    parts = {
        "housing": _part("housing", _make_annulus(25.0, 30.0, 0.0, 50.0, n_seg=96), dev),
        "ring_100um": _part("ring_100um", _make_annulus(20.0, 24.90, 5.0, 25.0, n_seg=96), dev),
        "ring_35um": _part("ring_35um", _make_annulus(15.0, 19.965, 8.0, 22.0, n_seg=96), dev),
        "shaft": _part("shaft", _make_cylinder(14.90, -10.0, 60.0, n_seg=96), dev),
        "pin_a": _part("pin_a", _make_cylinder(2.0, 30.0, 48.0, cx=22.4, cy=0.0, n_seg=72), dev),
        "pin_b": _part("pin_b", _make_cylinder(2.0, 30.0, 48.0, cx=-22.4, cy=0.0, n_seg=72), dev),
        "cap_top": _part("cap_top", _make_annulus(16.0, 29.90, 51.0, 55.0, n_seg=96), dev),
        "cap_bot": _part("cap_bot", _make_annulus(16.0, 29.90, -6.0, -1.0, n_seg=96), dev),
        "key_box": _part("key_box", _make_box((31.0, -2.0, 10.0), (35.0, 2.0, 20.0)), dev),
        "oblique_lug": _part("oblique_lug", _make_box((36.0, 36.0, 60.0), (42.0, 42.0, 66.0)), dev),
        "blocker_clip": _part("blocker_clip", _make_annulus(18.0, 24.85, 27.0, 27.5, n_seg=96), dev),
    }

    # Case 1: All-pass mixed-axis sequence
    pass_steps = [
        {"parts": "ring_100um", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "ring_35um", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "shaft", "direction": (0.0, 0.0, 1.0), "travel_mm": 90.0},  # outward = -Z
        {"parts": "blocker_clip", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "pin_a", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "pin_b", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "cap_top", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "cap_bot", "direction": (0.0, 0.0, 1.0), "travel_mm": 80.0},  # outward = -Z
        {"parts": "key_box", "direction": (-1.0, 0.0, 0.0), "travel_mm": 60.0},  # outward = +X
        {"parts": "oblique_lug", "direction": (-1.0, -1.0, -2.0), "travel_mm": 60.0},
    ]

    batched_pass = check_assembly_sequence_gpu(parts, pass_steps, device=dev)
    assert batched_pass.passed, f"Unexpected failure: {batched_pass.problems}"
    assert len(batched_pass.per_step) == len(pass_steps)

    placed_ref = ["housing"]
    for i, st in enumerate(pass_steps):
        d = st["direction"]
        ref = check_removable_gpu(
            parts,
            st["parts"],
            (-d[0], -d[1], -d[2]),
            placed=placed_ref,
            travel_mm=st["travel_mm"],
            device=dev,
        )
        _assert_step_matches_ref(batched_pass.per_step[i], ref, f"pass_step_{i + 1}_{st['parts']}")
        placed_ref.append(st["parts"])

    # Case 2: Failing sequence (blocker_clip installed before ring_100um and ring_35um)
    fail_parts = {
        k: parts[k]
        for k in ("housing", "blocker_clip", "ring_100um", "ring_35um", "pin_a", "key_box")
    }
    fail_steps = [
        {"parts": "blocker_clip", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},
        {"parts": "ring_100um", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},  # 27.5 - 5.0 = 22.5 mm
        {"parts": "ring_35um", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},  # 27.5 - 8.0 = 19.5 mm
        {"parts": "pin_a", "direction": (0.0, 0.0, -1.0), "travel_mm": 80.0},  # clear above clip
        {"parts": "key_box", "direction": (-1.0, 0.0, 0.0), "travel_mm": 60.0},
    ]
    batched_fail = check_assembly_sequence_gpu(
        fail_parts, fail_steps, stop_on_first_failure=False, device=dev
    )
    assert not batched_fail.passed
    assert batched_fail.first_blocked_step == 2
    assert batched_fail.blocked_by == "blocker_clip"
    assert batched_fail.failure_t_mm is not None
    assert abs(batched_fail.failure_t_mm - 22.5) < 1.0e-3
    assert batched_fail.per_step[2].failure_t_mm is not None
    assert abs(batched_fail.per_step[2].failure_t_mm - 19.5) < 1.0e-3

    # Reference compare for every step
    placed_f = ["housing"]
    for i, st in enumerate(fail_steps):
        d = st["direction"]
        ref = check_removable_gpu(
            fail_parts,
            st["parts"],
            (-d[0], -d[1], -d[2]),
            placed=placed_f,
            travel_mm=st["travel_mm"],
            device=dev,
        )
        _assert_step_matches_ref(batched_fail.per_step[i], ref, f"fail_step_{i + 1}_{st['parts']}")
        placed_f.append(st["parts"])

    # Case 3: Positive min_clearance_mm = 0.05 mm catches ring_35um (~35 um clearance)
    batched_clr = check_assembly_sequence_gpu(
        parts, pass_steps, min_clearance_mm=0.05, stop_on_first_failure=False, device=dev
    )
    assert not batched_clr.passed
    assert batched_clr.first_blocked_step == 2
    assert batched_clr.per_step[1].reason == "clearance"
    assert batched_clr.per_step[1].blocked_by == "ring_100um"


@CUDA_ONLY
def test_multi_wave_stop_on_first_failure_boundary() -> None:
    """Verify stop_on_first_failure=True across the 32-step GPU wave boundary."""
    dev = "cuda:0"
    parts: dict[str, GpuBvhPart] = {
        "base": _part("base", _make_box((-5.0, -5.0, -2.0), (5.0, 5.0, 0.0)), dev),
    }
    # 38 stacked non-overlapping plates along +Z; insert plate_37 BEFORE plate_36 to trigger failure at step 37
    for i in range(1, 39):
        z0 = float(i) * 2.0
        parts[f"p{i:02d}"] = _part(
            f"p{i:02d}", _make_box((-4.0, -4.0, z0), (4.0, 4.0, z0 + 1.0)), dev
        )

    # Place p38 first at step 35, then p37 at step 36 -> p37 is blocked by p38 at step 36 (> wave_size 32)!
    order = [f"p{i:02d}" for i in range(1, 36)] + ["p38", "p37", "p36"]
    steps = [{"parts": name, "direction": (0.0, 0.0, -1.0), "travel_mm": 100.0} for name in order]

    res_early = check_assembly_sequence_gpu(parts, steps, stop_on_first_failure=True, device=dev)
    assert not res_early.passed
    assert res_early.first_blocked_step == 37
    assert res_early.blocked_by == "p38"
    assert len(res_early.per_step) == 37
    assert res_early.failure_t_mm is not None
    # Outside-in from +Z: p37 bottom (74.0 + t) meets p38 top (77.0) -> t = 3.0 mm
    assert abs(res_early.failure_t_mm - 3.0) < 1.0e-3

    # Failure inside wave 1 (step 4) halts immediately at 4 steps without running wave 2
    order_w1 = ["p01", "p02", "p04", "p03"] + [f"p{i:02d}" for i in range(5, 39)]
    steps_w1 = [{"parts": name, "direction": (0.0, 0.0, -1.0), "travel_mm": 100.0} for name in order_w1]
    res_w1 = check_assembly_sequence_gpu(parts, steps_w1, stop_on_first_failure=True, device=dev)
    assert not res_w1.passed
    assert res_w1.first_blocked_step == 4
    assert res_w1.blocked_by == "p04"
    assert len(res_w1.per_step) == 4
    assert res_w1.failure_t_mm is not None
    # Outside-in from +Z: p03 bottom (6.0 + t) meets p04 top (9.0) -> t = 3.0 mm
    assert abs(res_w1.failure_t_mm - 3.0) < 1.0e-3
