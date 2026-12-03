"""Comprehensive lossless FP64 parity & edge-case regression tests for GPU/CPU optimizations."""
from __future__ import annotations

import math

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    check_assembly_geometry_gpu,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_batch_gpu,
    pair_distance_poses_gpu,
    warp_available,
)
from runout.assembly import _sap_aabb_pairs_f64
from runout.mesh_utils import (
    _exact_dedup_f32,
    _exact_dedup_f64,
    _manifold3d_available,
    _mesh_metrics_fp64,
    _weld_points_tol_f32_exact,
)
from runout.wall_thickness import _compute_tri_allocation

HAS_M3D = _manifold3d_available()


def _has_cuda() -> bool:
    if not warp_available():
        return False
    import warp as wp

    return bool(wp.is_cuda_available())


HAS_CUDA = _has_cuda()
DEVICES = ["numpy", "cuda:0"] if HAS_CUDA else (["numpy", "cpu"] if warp_available() else ["numpy"])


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


def _box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = (float(v) for v in lo)
    x1, y1, z1 = (float(v) for v in hi)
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


def _tube_mesh(
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    *,
    n_seg: int = 32,
    n_z: int = 8,
    open_top: bool = False,
    open_bottom: bool = False,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy watertight (or intentionally open) hollow cylinder / sleeve mesh."""
    theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    zs = np.linspace(z0, z1, n_z + 1)
    ct, st = np.cos(theta), np.sin(theta)
    verts = []
    for r in (r_out, r_in):
        for z in zs:
            verts.append(np.column_stack([r * ct, r * st, np.full(n_seg, z)]))
    V = np.ascontiguousarray(np.vstack(verts), dtype=np.float64)
    n_ring = n_z + 1
    out_off = 0
    in_off = n_ring * n_seg
    j = np.arange(n_seg, dtype=np.int32)
    jn = (j + 1) % n_seg
    tris = []
    for iz in range(n_z):
        r0 = out_off + iz * n_seg
        r1 = out_off + (iz + 1) * n_seg
        tris.append(np.column_stack([r0 + j, r0 + jn, r1 + jn]))
        tris.append(np.column_stack([r0 + j, r1 + jn, r1 + j]))
        ir0 = in_off + iz * n_seg
        ir1 = in_off + (iz + 1) * n_seg
        tris.append(np.column_stack([ir0 + j, ir1 + jn, ir0 + jn]))
        tris.append(np.column_stack([ir0 + j, ir1 + j, ir1 + jn]))
    if not open_bottom:
        tris.append(np.column_stack([out_off + j, in_off + jn, out_off + jn]))
        tris.append(np.column_stack([out_off + j, in_off + j, in_off + jn]))
    if not open_top:
        o1 = out_off + n_z * n_seg
        i1 = in_off + n_z * n_seg
        tris.append(np.column_stack([o1 + j, o1 + jn, i1 + jn]))
        tris.append(np.column_stack([o1 + j, i1 + jn, i1 + j]))
    T = np.ascontiguousarray(np.vstack(tris), dtype=np.int32)
    if reverse:
        T = np.ascontiguousarray(T[:, ::-1], dtype=np.int32)
    return V, T


def _combine_meshes(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    vs, ts = [], []
    off = 0
    for v, t in meshes:
        vs.append(np.asarray(v, dtype=np.float64))
        ts.append(np.asarray(t, dtype=np.int32) + off)
        off += int(v.shape[0])
    return np.ascontiguousarray(np.vstack(vs), dtype=np.float64), np.ascontiguousarray(np.vstack(ts), dtype=np.int32)


# ---------------------------------------------------------------------------
# Track 1: 3D SAP, SIMD Hash Dedup, Bit-0 Watertight Metrics, Fused GPU Prep
# ---------------------------------------------------------------------------


def test_sap_aabb_pairs_f64_exact_parity_vs_bruteforce() -> None:
    rng = np.random.default_rng(20261203)
    n = 110
    centers = rng.uniform(-30.0, 30.0, size=(n, 3))
    halves = rng.uniform(0.5, 4.5, size=(n, 3))
    los = centers - halves
    his = centers + halves
    # Force exact boundary contacts: touching (gap=0.0) and exact max_gap=1.25
    los[1] = [his[0, 0], los[0, 1], los[0, 2]]
    his[1] = los[1] + 2.0
    los[2] = [his[0, 0] + 1.25, los[0, 1], los[0, 2]]
    his[2] = los[2] + 2.0

    for max_gap in (0.0, 1.25, 4.0):
        ii, jj, gaps = _sap_aabb_pairs_f64(los, his, max_gap)
        sap_map = {(int(a), int(b)): float(g) for a, b, g in zip(ii, jj, gaps)}
        # Brute-force reference
        ref_map: dict[tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                dx = np.maximum(0.0, np.maximum(los[i] - his[j], los[j] - his[i]))
                g = float(math.sqrt(float(np.dot(dx, dx))))
                if g <= max_gap + 1.0e-12:
                    ref_map[(i, j)] = g
        assert set(sap_map.keys()) == set(ref_map.keys()), f"mismatch at max_gap={max_gap}"
        for k, g_ref in ref_map.items():
            assert sap_map[k] == pytest.approx(g_ref, abs=1.0e-12)


def test_assembly_geometry_sap_skip_pairs_and_totals() -> None:
    parts = {}
    for idx in range(18):
        v, t = _box_mesh((idx * 2.5, 0.0, 0.0), (idx * 2.5 + 2.0, 2.0, 2.0))
        parts[f"b{idx:02d}"] = GpuBvhPart.from_mesh(f"b{idx:02d}", v, t, device="numpy")
    res_full = check_assembly_geometry_gpu(parts, max_dist_mm=1.0)
    assert res_full.n_pairs_total == 18 * 17 // 2
    assert res_full.min_clearance_mm == pytest.approx(0.5, abs=1.0e-9)

    skip = {("b00", "b01"), ("b05", "b06")}
    res_skip = check_assembly_geometry_gpu(parts, max_dist_mm=1.0, skip_pairs=skip)
    assert res_skip.n_pairs_total == 18 * 17 // 2 - len(skip)
    pair_names = {(p.part_a, p.part_b) for p in res_skip.pairs}
    assert ("b00", "b01") not in pair_names and ("b01", "b00") not in pair_names
    assert ("b05", "b06") not in pair_names and ("b06", "b05") not in pair_names


def test_simd_hash_dedup_and_bit0_watertight_metrics_parity() -> None:
    rng = np.random.default_rng(77)
    base = rng.uniform(-50.0, 50.0, size=(200, 3))
    # Include exact duplicates, -0.0 vs +0.0, and 1-ULP near-neighbors
    pts64 = np.vstack([base, base[:60], np.array([[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]])])
    pts64_norm = pts64 + 0.0  # canonicalize -0.0 -> +0.0 as callers do
    first64, inv64 = _exact_dedup_f64(pts64_norm)
    u64 = pts64_norm[first64]
    assert np.array_equal(u64[inv64], pts64_norm)
    assert u64.shape[0] == np.unique(pts64_norm, axis=0).shape[0]

    pts32 = np.ascontiguousarray(pts64_norm, dtype=np.float32) + np.float32(0.0)
    first32, inv32 = _exact_dedup_f32(pts32)
    u32 = pts32[first32]
    assert np.array_equal(u32[inv32], pts32)
    assert u32.shape[0] == np.unique(pts32, axis=0).shape[0]

    # Exact tolerance welding in f32
    pts32_jit = pts32.copy()
    pts32_jit[200:220] += np.float32(1.0e-6)
    uw, invw = _weld_points_tol_f32_exact(pts32_jit, 1.0e-5)
    assert uw.shape[0] <= u32.shape[0]
    assert np.max(np.linalg.norm(uw[invw].astype(np.float64) - pts32_jit.astype(np.float64), axis=1)) <= 2.0e-5

    # Bit-0 watertight & single-cross volume identity across topological edge cases
    vc, tc = _box_mesh((0.0, 0.0, 0.0), (4.0, 5.0, 6.0))
    vol, area, _, _, wt = _mesh_metrics_fp64(vc, tc)
    assert wt is True
    assert area == pytest.approx(2.0 * (20.0 + 24.0 + 30.0), abs=1.0e-12)
    assert vol == pytest.approx(120.0, abs=1.0e-12)

    # Inverted cube -> watertight True, negative volume
    vol_inv, _, _, _, wt_inv = _mesh_metrics_fp64(vc, tc[:, ::-1].copy())
    assert wt_inv is True
    assert vol_inv == pytest.approx(-120.0, abs=1.0e-12)

    # Open shell (drop 1 triangle -> odd triangle count & open boundary)
    _, _, _, _, wt_open = _mesh_metrics_fp64(vc, tc[:-1].copy())
    assert wt_open is False

    # Degenerate zero-area triangle (lo == hi on repeated vertex)
    tc_deg = np.vstack([tc, np.array([[0, 0, 1], [1, 1, 2]], dtype=np.int32)])
    _, _, _, _, wt_deg = _mesh_metrics_fp64(vc, tc_deg)
    assert wt_deg is False

    # Non-manifold 4-face shared edge (two cubes sharing an edge twice)
    v2, t2 = _combine_meshes((vc, tc), (vc + [4.0, 0.0, 0.0], tc))
    f_v, inv_v = _exact_dedup_f64(v2 + 0.0)
    _, _, _, _, wt_nm = _mesh_metrics_fp64(v2[f_v], inv_v[t2].astype(np.int32))
    assert wt_nm is False


@pytest.mark.parametrize("dev", DEVICES)
def test_gpu_prep_part_fused_single_and_multi_shell_cavity_parity(dev: str) -> None:
    # Single-shell > 600 tris (exercises gpu_prep_part_fused on CUDA)
    v_tube, t_tube = _tube_mesh(8.0, 12.0, 0.0, 30.0, n_seg=48, n_z=8)
    assert t_tube.shape[0] >= 600
    p_ref = GpuBvhPart.from_mesh("tube_ref", v_tube, t_tube, device="numpy")
    p_dev = GpuBvhPart.from_mesh("tube_dev", v_tube, t_tube, device=dev)
    assert p_dev.watertight == p_ref.watertight is True
    assert p_dev.n_components == p_ref.n_components == 1
    assert p_dev.signed_volume_mm3 == pytest.approx(p_ref.signed_volume_mm3, rel=1.0e-9, abs=1.0e-7)
    assert p_dev.surface_area_mm2 == pytest.approx(p_ref.surface_area_mm2, rel=1.0e-9, abs=1.0e-7)

    # Multi-shell hollow cavity (> 600 tris, n_components == 2, inner shell inverted)
    v_out, t_out = _tube_mesh(15.0, 20.0, 0.0, 30.0, n_seg=32, n_z=6)
    v_in, t_in = _tube_mesh(5.0, 10.0, 5.0, 25.0, n_seg=24, n_z=4, reverse=True)
    v_cav, t_cav = _combine_meshes((v_out, t_out), (v_in, t_in))
    assert t_cav.shape[0] >= 600
    c_ref = GpuBvhPart.from_mesh("cav_ref", v_cav, t_cav, device="numpy")
    c_dev = GpuBvhPart.from_mesh("cav_dev", v_cav, t_cav, device=dev)
    assert c_dev.watertight == c_ref.watertight is True
    assert c_dev.n_components == c_ref.n_components == 2
    assert c_dev.signed_volume_mm3 == pytest.approx(c_ref.signed_volume_mm3, rel=1.0e-9, abs=1.0e-7)


# ---------------------------------------------------------------------------
# Track 2: Monotonic t_start, Bucket-Major Reverse-k, Pilot Waves & Circlip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_swept_pilot_waves_bucket_major_and_thin_circlip_parity(dev: str) -> None:
    # Moving shaft at x in [0, 10], y,z in [-2, 2], withdrawing along +X for 80 mm
    vm, tm = _box_mesh((0.0, -2.0, -2.0), (10.0, 2.0, 2.0))
    # 10 staggered obstacles (>= 6 triggers outermost-first pilot_sizes=(4, 8, inf)):
    # - 7 clear side-walls nearby in Y/Z (in broadphase tube, must NOT false-block)
    # - 1 inner blocker at x=[20, 22] (behind the outermost blocker)
    # - 1 thin 0.05 mm circlip trap at x=[55.0, 55.05] (outermost definite blocker -> t* = 45.0)
    # - 1 far blocker at x=[65, 67] shifted clear in Y (gap=0.25 mm)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {"shaft": (vm, tm)}
    for k in range(7):
        x0 = 12.0 + k * 6.0
        meshes[f"guide_{k}"] = _box_mesh((x0, 2.35, -3.0), (x0 + 4.0, 5.0, 3.0))
    meshes["inner_blk"] = _box_mesh((20.0, -2.0, -2.0), (22.0, 2.0, 2.0))
    meshes["circlip_trap"] = _box_mesh((55.0, -2.0, -2.0), (55.05, 2.0, 2.0))
    meshes["far_near_miss"] = _box_mesh((65.0, 2.25, -3.0), (67.0, 5.0, 3.0))

    parts_dev = {k: GpuBvhPart.from_mesh(k, v, t, device=dev) for k, (v, t) in meshes.items()}
    parts_ref = {k: GpuBvhPart.from_mesh(k, v, t, device="numpy") for k, (v, t) in meshes.items()}

    r_dev = check_removable_gpu(
        parts_dev, "shaft", outward=(1.0, 0.0, 0.0), travel_mm=80.0, chord_penetration_guard=False, device=dev
    )
    r_ref = check_removable_gpu(
        parts_ref, "shaft", outward=(1.0, 0.0, 0.0), travel_mm=80.0, chord_penetration_guard=False, device="numpy"
    )
    assert r_dev.passed is False and r_ref.passed is False
    assert r_dev.blocked_by == "circlip_trap" == r_ref.blocked_by
    assert r_dev.failure_t_mm == pytest.approx(r_ref.failure_t_mm, abs=1.0e-3)
    assert r_dev.failure_t_mm == pytest.approx(55.05, abs=1.0e-3)

    # Remove the two blockers -> all 8 remaining near-miss obstacles must PASS with exact min_gap = 0.25 mm
    placed_clear = [k for k in meshes if k not in ("shaft", "circlip_trap", "inner_blk")]
    rc_dev = check_removable_gpu(
        parts_dev,
        "shaft",
        placed=placed_clear,
        outward=(1.0, 0.0, 0.0),
        travel_mm=80.0,
        chord_penetration_guard=False,
        device=dev,
    )
    rc_ref = check_removable_gpu(
        parts_ref,
        "shaft",
        placed=placed_clear,
        outward=(1.0, 0.0, 0.0),
        travel_mm=80.0,
        chord_penetration_guard=False,
        device="numpy",
    )
    assert rc_dev.passed is True and rc_ref.passed is True
    assert rc_dev.min_gap_mm == pytest.approx(0.25, abs=1.0e-4)

    # Sequence check across multiple steps (insert guides first -> shaft -> blockers from -Y clear side)
    seq_ok = check_assembly_sequence_gpu(
        parts_dev,
        [
            {"parts": ["shaft"], "outward": (1.0, 0.0, 0.0), "travel_mm": 80.0},
            {"parts": ["inner_blk"], "outward": (0.0, -1.0, 0.0), "travel_mm": 20.0},
            {"parts": ["circlip_trap"], "outward": (0.0, -1.0, 0.0), "travel_mm": 20.0},
        ],
        chord_penetration_guard=False,
        device=dev,
    )
    assert seq_ok.passed is True
    assert len(seq_ok.per_step) == 3


# ---------------------------------------------------------------------------
# Track 3: Mega-Batched Unbounded/Wide-Cutoff Poses + 2-Level SDF + Interior Face
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_pair_distance_poses_batch_unbounded_and_wide_cutoff_parity(dev: str) -> None:
    va, ta = _tube_mesh(3.0, 6.0, -5.0, 5.0, n_seg=24, n_z=4)
    vb, tb = _box_mesh((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
    pa = GpuBvhPart.from_mesh("tube_a", va, ta, device=dev)
    pb = GpuBvhPart.from_mesh("box_b", vb, tb, device=dev)

    Ts_a = np.stack(
        [
            _rot_xyz(0.0, 0.0, 0.0, (18.0, 0.0, 0.0)),    # far (gap = 7 mm)
            _rot_xyz(20.0, -15.0, 35.0, (12.0, 0.5, 0.0)), # mid separated
            _rot_xyz(0.0, 0.0, 0.0, (11.0, 0.0, 0.0)),    # flush (6 + 5 = 11)
            _rot_xyz(0.0, 0.0, 0.0, (10.97, 0.0, 0.0)),   # 30 um clash
            _rot_xyz(30.0, 45.0, -25.0, (4.0, 1.0, 0.5)), # deep clash
        ],
        axis=0,
    )
    Ts_b = np.stack([_rot_xyz(-5.0 * i, 8.0 * i, 0.0, (0.0, 0.2 * i, 0.0)) for i in range(len(Ts_a))], axis=0)

    items = [
        (pa, pb, Ts_a),
        (pb, pa, Ts_a, Ts_b),
    ]
    for max_d in (None, 5.0, 0.0):
        batch_arrs = pair_distance_poses_batch_gpu(
            items, max_dist_mm=max_d, exact=True, check_penetration=True, return_arrays=True
        )
        batch_objs = pair_distance_poses_batch_gpu(
            items, max_dist_mm=max_d, exact=True, check_penetration=True, return_arrays=False
        )
        for item_i, entry in enumerate(items):
            ref = pair_distance_poses_gpu(
                entry[0],
                entry[1],
                entry[2],
                transforms_b=entry[3] if len(entry) == 4 else None,
                max_dist_mm=max_d,
                exact=True,
                check_penetration=True,
            )
            d_a, pen_a, sgn_a, crs_a = batch_arrs[item_i]
            objs_i = batch_objs[item_i]
            assert len(objs_i) == len(ref) == int(d_a.size)
            for p_i, r_ref in enumerate(ref):
                assert d_a[p_i] == pytest.approx(r_ref.min_distance_mm, abs=1.0e-7), (max_d, item_i, p_i)
                assert pen_a[p_i] == pytest.approx(r_ref.max_penetration_mm, abs=1.0e-5), (max_d, item_i, p_i)
                assert sgn_a[p_i] == pytest.approx(r_ref.signed_clearance_mm, abs=1.0e-5), (max_d, item_i, p_i)
                assert bool(crs_a[p_i]) is bool(r_ref.has_strict_crossing), (max_d, item_i, p_i)
                assert objs_i[p_i].signed_clearance_mm == pytest.approx(r_ref.signed_clearance_mm, abs=1.0e-5)


@pytest.mark.parametrize("dev", DEVICES)
def test_penetration_sdf_and_transform_invalidation_parity(dev: str) -> None:
    # Hollow housing with cavity + solid pin; verify cavity air is NOT penetrating and .transform() invalidates SDF
    v_h, t_h = _tube_mesh(6.0, 12.0, -8.0, 8.0, n_seg=40, n_z=8)
    v_p, t_p = _box_mesh((-2.5, -2.5, -2.5), (2.5, 2.5, 2.5))
    h_dev = GpuBvhPart.from_mesh("housing", v_h, t_h, device=dev)
    p_dev = GpuBvhPart.from_mesh("pin", v_p, t_p, device=dev)
    h_ref = GpuBvhPart.from_mesh("housing_r", v_h, t_h, device="numpy")
    p_ref = GpuBvhPart.from_mesh("pin_r", v_p, t_p, device="numpy")

    Ts = np.stack(
        [
            _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),    # inside hollow bore (AIR -> clear!)
            _rot_xyz(15.0, 25.0, 10.0, (8.5, 0.0, 0.0)), # deep inside solid wall (penetrating!)
            _rot_xyz(0.0, 0.0, 0.0, (14.48, 0.0, 0.0)),  # 20 um grazing outer clash
            _rot_xyz(0.0, 0.0, 0.0, (15.5, 0.0, 0.0)),   # 1.0 mm clear outside
        ],
        axis=0,
    )
    # Prime SDF cache on CUDA explicitly if available to verify both split-kernel & transform invalidation
    if dev.startswith("cuda"):
        from runout.distance import _get_part_tri_frames_f32, _get_pen_sdf_grid_f32, _get_warp_kernels

        k = _get_warp_kernels()
        tri_n, _, _ = _get_part_tri_frames_f32(h_dev)
        _get_pen_sdf_grid_f32(h_dev, h_dev._ensure_bvh_cubql_mesh(), tri_n, k, res_f=64)
        assert getattr(h_dev, "_pen_sdf_cache", None) is not None

    res_dev = pair_distance_poses_gpu(p_dev, h_dev, Ts, exact=True, check_penetration=True)
    res_ref = pair_distance_poses_gpu(p_ref, h_ref, Ts, exact=True, check_penetration=True)
    assert res_dev[0].is_penetrating is False
    assert res_dev[1].is_penetrating is True
    assert res_dev[2].is_penetrating is True
    assert res_dev[3].is_penetrating is False
    for r_d, r_r in zip(res_dev, res_ref):
        assert r_d.min_distance_mm == pytest.approx(r_r.min_distance_mm, abs=1.0e-7)
        assert r_d.max_penetration_mm == pytest.approx(r_r.max_penetration_mm, abs=1.0e-5)
        assert r_d.signed_clearance_mm == pytest.approx(r_r.signed_clearance_mm, abs=1.0e-5)

    # Shift housing by +50 mm in X -> old cache must NOT cause stale penetration at x=8.5
    T_shift = _rot_xyz(0.0, 0.0, 0.0, (50.0, 0.0, 0.0))
    h_dev_s = h_dev.set_transform(T_shift)
    h_ref_s = h_ref.set_transform(T_shift)
    res_dev_s = pair_distance_poses_gpu(p_dev, h_dev_s, Ts, exact=True, check_penetration=True)
    res_ref_s = pair_distance_poses_gpu(p_ref, h_ref_s, Ts, exact=True, check_penetration=True)
    assert all(not r.is_penetrating for r in res_dev_s)
    for r_d, r_r in zip(res_dev_s, res_ref_s):
        assert r_d.min_distance_mm == pytest.approx(r_r.min_distance_mm, abs=1.0e-7)


# ---------------------------------------------------------------------------
# Track 6: Open-Shell Biot-Savart Boundary Buckets & Winding + Lazy Manifold Cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev", DEVICES)
def test_open_shell_biot_savart_and_winding_parity(dev: str) -> None:
    # Open hollow cylinder missing BOTH top & bottom caps -> 2 open boundary loops!
    v_open, t_open = _tube_mesh(8.0, 12.0, -6.0, 6.0, n_seg=32, n_z=6, open_top=True, open_bottom=True)
    v_probe, t_probe = _box_mesh((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))

    p_open_d = GpuBvhPart.from_mesh("open_d", v_open, t_open, device=dev)
    p_prb_d = GpuBvhPart.from_mesh("prb_d", v_probe, t_probe, device=dev)
    p_open_r = GpuBvhPart.from_mesh("open_r", v_open, t_open, device="numpy")
    p_prb_r = GpuBvhPart.from_mesh("prb_r", v_probe, t_probe, device="numpy")
    assert p_open_d.watertight is False

    Ts = np.stack(
        [
            _rot_xyz(0.0, 0.0, 0.0, (20.0, 0.0, 0.0)),   # outside
            _rot_xyz(10.0, 20.0, 0.0, (10.0, 0.0, 0.0)), # inside open wall volume
            _rot_xyz(0.0, 0.0, 0.0, (10.0, 0.0, 6.0)),   # rim-grazing boundary loop
            _rot_xyz(0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),    # inside bore
        ],
        axis=0,
    )
    res_d = pair_distance_poses_gpu(p_prb_d, p_open_d, Ts, exact=True, check_penetration=True)
    res_r = pair_distance_poses_gpu(p_prb_r, p_open_r, Ts, exact=True, check_penetration=True)
    for idx, (rd, rr) in enumerate(zip(res_d, res_r)):
        assert rd.min_distance_mm == pytest.approx(rr.min_distance_mm, abs=1.0e-7), idx
        assert rd.max_penetration_mm == pytest.approx(rr.max_penetration_mm, abs=1.0e-4), idx
        assert rd.signed_clearance_mm == pytest.approx(rr.signed_clearance_mm, abs=1.0e-4), idx


@pytest.mark.skipif(not HAS_M3D, reason="Requires manifold3d")
def test_overlap_volume_lazy_second_use_cache_and_transform() -> None:
    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _box_mesh((8.0, 0.0, 0.0), (18.0, 10.0, 10.0))
    pa = GpuBvhPart.from_mesh("ov_a", va, ta, device="numpy")
    pb = GpuBvhPart.from_mesh("ov_b", vb, tb, device="numpy")

    # 1st use: exact 2 * 10 * 10 = 200 mm^3, lazy cache not yet materialized
    v1 = overlap_volume_mm3(pa, pb)
    assert v1 == pytest.approx(200.0, rel=1.0e-4)
    # 2nd & 3rd use: exercises cached _manifold_centered path with different offsets
    v2 = overlap_volume_mm3(pa, pb, offset_a_mm=(1.0, 0.0, 0.0))
    assert v2 == pytest.approx(300.0, rel=1.0e-4)
    v3 = overlap_volume_mm3(pa, pb, offset_a_mm=(-2.5, 0.0, 0.0))
    assert v3 == pytest.approx(0.0, abs=1.0e-9)

    # Transformed part must not reuse stale manifold
    pa_s = pa.set_transform(_rot_xyz(0.0, 0.0, 0.0, (1.5, 0.0, 0.0)))
    v4 = overlap_volume_mm3(pa_s, pb)
    assert v4 == pytest.approx(350.0, rel=1.0e-4)


# ---------------------------------------------------------------------------
# Track 4: CPU O(N) & GPU Deterministic Triangle Sample Allocation Bit-Parity
# ---------------------------------------------------------------------------


def _ref_compute_tri_allocation_mergesort(areas: np.ndarray, n_samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid_t = np.flatnonzero(areas > 1.0e-12).astype(np.int32)
    if valid_t.size == 0:
        return valid_t, np.zeros(0, dtype=np.int32), np.zeros(1, dtype=np.int32)
    a_valid = areas[valid_t]
    n_valid = int(valid_t.size)
    n_target = max(n_valid, int(n_samples))
    n_extra = n_target - n_valid
    total_area = float(a_valid.sum())
    exact_extra = n_extra * (a_valid / total_area)
    extra = np.floor(exact_extra).astype(np.int32)
    rem = int(n_extra - int(extra.sum()))
    if rem > 0:
        frac = exact_extra - extra
        order = np.argsort(-frac, kind="mergesort")
        extra[order[:rem]] += 1
    counts = np.ones(n_valid, dtype=np.int32) + extra
    offsets = np.zeros(n_valid + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    return valid_t, counts, offsets


def test_wall_thickness_allocation_bit_exact_cpu_and_gpu() -> None:
    rng = np.random.default_rng(12345)
    # Include zero-area degenerates, exact area ties (equal fractional parts!), and varying magnitudes
    areas_cases = [
        np.array([0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 1.0, 3.0, 1.0, 1.0], dtype=np.float64),
        np.concatenate([np.zeros(5), np.ones(50), rng.uniform(0.1, 10.0, size=500)]),
    ]
    for areas in areas_cases:
        for n_samp in (3, int(np.count_nonzero(areas > 1.0e-12)), 25, 137, 2000):
            vt_r, cnt_r, off_r = _ref_compute_tri_allocation_mergesort(areas, n_samp)
            vt_c, cnt_c, off_c, _ = _compute_tri_allocation(areas, n_samp, compute_sample_area=False)
            assert np.array_equal(vt_c, vt_r)
            assert np.array_equal(cnt_c, cnt_r)
            assert np.array_equal(off_c, off_r)

    if HAS_CUDA:
        import warp as wp
        from runout.wall_thickness import _compute_tri_allocation_gpu, _get_wall_warp_kernels

        wk = _get_wall_warp_kernels()
        for areas in areas_cases:
            wp_a = wp.array(areas, dtype=wp.float64, device="cuda:0")
            s_area = float(areas[areas > 1.0e-12].sum())
            for n_samp in (3, int(np.count_nonzero(areas > 1.0e-12)), 25, 137, 2000):
                vt_r, _, off_r = _ref_compute_tri_allocation_mergesort(areas, n_samp)
                n_val, n_tot, wp_vt, wp_off = _compute_tri_allocation_gpu(
                    wp_a, int(areas.size), s_area, n_samp, wk, "cuda:0"
                )
                assert n_val == int(vt_r.size)
                assert n_tot == int(off_r[-1])
                assert np.array_equal(wp_vt.numpy(), vt_r)
                assert np.array_equal(wp_off.numpy(), off_r)

        # Also exercise live check_wall_thickness_gpu with >= 65,536 tris (GPU alloc path)
        vn, tn = _tube_mesh(20.0, 23.0, 0.0, 80.0, n_seg=192, n_z=86)
        assert tn.shape[0] >= 65_536
        noz = GpuBvhPart.from_mesh("noz_65k", vn, tn, device="cuda:0")
        rw = check_wall_thickness_gpu(noz, min_wall_mm=1.0, n_samples=100_000)
        assert rw.passed is True
        assert rw.thinnest_measured_mm == pytest.approx(3.0, abs=0.05)


# ---------------------------------------------------------------------------
# Track 5: runout.mujoco ContactPairSpec & Adjacency / Edge-Cone Invariants
# ---------------------------------------------------------------------------


def test_mujoco_contact_pair_spec_and_manifold_adjacency() -> None:
    from runout.mujoco import ContactPairSpec

    spec = ContactPairSpec("a", "b")
    assert spec.max_contacts is None
    if warp_available():
        from types import SimpleNamespace
        import runout.mujoco as rm

        # Verify _prepare_part builds valid manifold triangle adjacency (all 3 neighbors >= 0 on watertight box)
        vb, tb = _box_mesh((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
        dev = "cuda:0" if HAS_CUDA else "cpu"
        part = GpuBvhPart.from_mesh("mj_box", vb, tb, device=dev)
        stub = SimpleNamespace(prefer_sah_bvh=True)
        prep = rm.RunoutMjWarpBridge._prepare_part(stub, part, {})  # type: ignore[arg-type]
        adj = prep.tri_adj_i32.numpy()
        n_bt = int(part.n_bvh_tris)
        assert adj.shape == (n_bt, 3)
        assert int(np.min(adj)) >= 0
        assert int(np.max(adj)) < n_bt
        for tid in range(n_bt):
            assert tid not in adj[tid]


@pytest.mark.parametrize("dev", DEVICES)
def test_mega_pose_batch_gpu_prep_wave_b_nested_cavity_and_validation(dev: str) -> None:
    """Exercise >=2048-pose GPU rigid validation, batched cluster/plane slab build,
    non-contiguous chunk gather, GPU Wave-B nested containment vs air cavity, and error fallback."""
    v_big, t_big = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    v_sm, t_sm = _box_mesh((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
    v_hol, t_hol = _tube_mesh(6.0, 12.0, -8.0, 8.0, n_seg=32, n_z=4)

    p_big = GpuBvhPart.from_mesh("mp_big", v_big, t_big, device=dev)
    p_sm = GpuBvhPart.from_mesh("mp_sm", v_sm, t_sm, device=dev)
    p_hol = GpuBvhPart.from_mesh("mp_hol", v_hol, t_hol, device=dev)

    # 1,100 poses per item = 2,200 poses total (>= 2048 -> triggers GPU prep + batched slabs on CUDA!)
    n_p = 1100
    T_item1 = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n_p, axis=0)
    # Mostly far-separated so non-contiguous gather triggers when max_dist_mm=1.0
    T_item1[:, 0, 3] = 40.0
    # Special test poses interleaved non-contiguously:
    T_item1[5] = _rot_xyz(20.0, 35.0, -15.0, (1.0, -1.0, 0.5))      # strictly nested inside big cube!
    T_item1[300] = _rot_xyz(0.0, 0.0, 0.0, (11.98, 0.0, 0.0))       # 20 um clash
    T_item1[700] = _rot_xyz(0.0, 0.0, 0.0, (12.3, 0.0, 0.0))        # 0.3 mm clear
    T_item1[1050] = _rot_xyz(10.0, -25.0, 40.0, (0.0, 0.0, 0.0))    # strictly nested at origin

    T_item2 = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n_p, axis=0)
    T_item2[:, 0, 3] = 50.0
    T_item2[12] = _rot_xyz(15.0, 20.0, 25.0, (0.0, 0.0, 0.0))       # inside hollow tube AIR bore (must NOT pen!)
    T_item2[600] = _rot_xyz(10.0, 10.0, 10.0, (9.0, 0.0, 0.0))      # inside hollow tube solid wall (pen!)

    res_arr = pair_distance_poses_batch_gpu(
        [(p_sm, p_big, T_item1), (p_sm, p_hol, T_item2)],
        max_dist_mm=1.0,
        exact=True,
        check_penetration=True,
        return_arrays=True,
    )
    d1, pen1, sgn1, _ = res_arr[0]
    d2, pen2, sgn2, _ = res_arr[1]

    # Item 1 checks: nested catches via Wave B, 20 um clash, 0.3 mm clear, far poses
    assert pen1[5] > 5.0 and sgn1[5] < -5.0
    assert pen1[1050] > 6.0 and sgn1[1050] < -6.0
    assert pen1[300] == pytest.approx(0.02, abs=1.0e-4)
    assert d1[700] == pytest.approx(0.3, abs=1.0e-6) and pen1[700] == 0.0
    assert d1[0] > 20.0 and pen1[0] == 0.0

    # Item 2 checks: hollow tube air bore must NOT penetrate (capped at max_dist_mm=1.0), solid wall MUST penetrate
    assert pen2[12] == 0.0 and sgn2[12] >= 1.0 - 1.0e-9
    assert pen2[600] > 1.0 and sgn2[600] < -1.0

    # Invalid mirrored transform inside >=2048 batch must cleanly fall back and raise ValueError
    T_bad = T_item1.copy()
    T_bad[512, 0, 0] = -1.0
    with pytest.raises(ValueError, match="proper"):
        pair_distance_poses_batch_gpu(
            [(p_sm, p_big, T_bad), (p_sm, p_hol, T_item2)],
            max_dist_mm=1.0,
            exact=True,
            check_penetration=True,
            return_arrays=True,
        )


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_vectorized_wave_b_containment_and_offsets_parity(dev: str) -> None:
    """Exercise vectorized Wave-B AABB containment (both has_offsets=False and True),
    both pair orders, hollow-bore non-containment, and 2-component hollow-shell cavity."""
    v_big, t_big = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    v_sm, t_sm = _box_mesh((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
    v_wall, t_wall = _box_mesh((8.0, -1.0, -1.0), (10.0, 1.0, 1.0))
    v_hol, t_hol = _tube_mesh(6.0, 12.0, -8.0, 8.0, n_seg=32, n_z=4)

    # 2-component hollow cube: outer [-10, 10]^3 + inward cavity [-6, 6]^3
    v_out, t_out = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    v_cav, t_cav = _box_mesh((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0))
    v_2c = np.vstack([v_out, v_cav])
    t_2c = np.vstack([t_out, t_cav[:, [0, 2, 1]] + v_out.shape[0]])

    p_big = GpuBvhPart.from_mesh("wb_big", v_big, t_big, device=dev)
    p_sm = GpuBvhPart.from_mesh("wb_sm", v_sm, t_sm, device=dev)
    p_wall = GpuBvhPart.from_mesh("wb_wall", v_wall, t_wall, device=dev)
    p_hol = GpuBvhPart.from_mesh("wb_hol", v_hol, t_hol, device=dev)
    p_2c = GpuBvhPart.from_mesh("wb_2c", v_2c, t_2c, device=dev)

    # 1) Zero-offset batch (has_offsets=False fast path)
    pairs_zero = [
        (p_sm, p_big),    # strictly nested A inside B
        (p_big, p_sm),    # strictly nested B inside A
        (p_sm, p_hol),    # strictly inside air bore -> clear!
        (p_wall, p_hol),  # strictly inside hollow wall -> pen!
        (p_sm, p_2c),     # strictly inside 2-component cavity -> clear!
        (p_wall, p_2c),   # inside 2-component solid shell wall -> pen!
    ]
    res_z = pair_distance_batch_gpu(pairs_zero, check_penetration=True, exact=True)
    for (pa, pb), rb in zip(pairs_zero, res_z):
        rs = pair_distance_gpu(pa, pb, check_penetration=True, exact=True)
        assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-7)
        assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-5)
        assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-5)
    assert res_z[0].max_penetration_mm > 5.0
    assert res_z[1].max_penetration_mm > 5.0
    assert res_z[2].max_penetration_mm == 0.0 and res_z[2].min_distance_mm > 3.0
    assert res_z[3].max_penetration_mm > 1.0
    assert res_z[4].max_penetration_mm == 0.0 and res_z[4].min_distance_mm == pytest.approx(4.0, abs=1.0e-6)
    assert res_z[5].max_penetration_mm > 1.0

    # 2) Non-zero offset batch (has_offsets=True path)
    pairs_off = [
        (p_sm, p_big, (25.0, 0.0, 0.0)),   # shifted outside -> clear
        (p_sm, p_hol, (9.0, 0.0, 0.0)),    # shifted from air bore into solid wall -> pen!
        (p_sm, p_2c, (8.0, 0.0, 0.0)),     # shifted from cavity into 2-component wall -> pen!
        (p_wall, p_2c, (-9.0, 0.0, 0.0)),  # shifted from wall into air cavity -> clear!
    ]
    res_o = pair_distance_batch_gpu(pairs_off, check_penetration=True, exact=True)
    for (pa, pb, off), rb in zip(pairs_off, res_o):
        rs = pair_distance_gpu(pa, pb, offset_a_mm=off, check_penetration=True, exact=True)
        assert rb.min_distance_mm == pytest.approx(rs.min_distance_mm, abs=1.0e-7)
        assert rb.max_penetration_mm == pytest.approx(rs.max_penetration_mm, abs=1.0e-5)
        assert rb.signed_clearance_mm == pytest.approx(rs.signed_clearance_mm, abs=1.0e-5)
    assert res_o[0].max_penetration_mm == 0.0
    assert res_o[1].max_penetration_mm > 1.0
    assert res_o[2].max_penetration_mm > 1.0
    assert res_o[3].max_penetration_mm == 0.0 and res_o[3].min_distance_mm > 3.0


