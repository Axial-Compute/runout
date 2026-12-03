"""Comprehensive CPU fallback (`device="cpu"` Warp CPU & `device="numpy"` pure-NumPy) test suite.

Covers exact FP64 distance, batch queries, multi-pose rigid sweeps, swept zero-tunneling,
assembly sequences, wall thickness (including hollow-solid back-ray confirmation and air-gap
rejection), BVH constructors, transform/refit cache invalidation, thread determinism, and
cross-backend parity (`cuda:0` vs `cpu` vs `numpy`).
"""
from __future__ import annotations

import math

import manifold3d
import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    SequenceStepSpec,
    check_assembly_sequence_gpu,
    check_removable_gpu,
    check_wall_thickness_gpu,
    fp64_precision_self_test,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
    resolve_device,
    warp_available,
)


def _cpu_devices() -> list[str]:
    devs = ["numpy"]
    if warp_available():
        devs.insert(0, "cpu")
    return devs


def _all_available_devices() -> list[str]:
    devs = _cpu_devices()
    if warp_available():
        import warp as wp

        if wp.is_cuda_available():
            devs.insert(0, "cuda:0")
    return devs


def _to_mesh(m: manifold3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    md = m.to_mesh()
    verts = np.ascontiguousarray(md.vert_properties[:, :3], dtype=np.float64)
    tris = np.ascontiguousarray(md.tri_verts, dtype=np.int32)
    return verts, tris


def _box(dx: float, dy: float, dz: float, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    m = manifold3d.Manifold.cube([dx, dy, dz], center=True).translate(list(center))
    return _to_mesh(m)


def _cyl(h: float, r: float, segs: int = 64, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    m = manifold3d.Manifold.cylinder(h, r, r, segs, center=True).translate(list(center))
    return _to_mesh(m)


def _ring(h: float, r_in: float, r_out: float, segs: int = 64, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    outer = manifold3d.Manifold.cylinder(h, r_out, r_out, segs, center=True)
    inner = manifold3d.Manifold.cylinder(h + 2.0, r_in, r_in, segs, center=True)
    return _to_mesh((outer - inner).translate(list(center)))


def _hollow_box_with_thin_pocket() -> tuple[np.ndarray, np.ndarray]:
    """Hollow watertight 40x40x40 mm cube with 4.0 mm walls and a 1.2 mm thin pocket on +Z."""
    outer = manifold3d.Manifold.cube([40.0, 40.0, 40.0], center=True)
    cavity = manifold3d.Manifold.cube([32.0, 32.0, 32.0], center=True)
    # Pocket on +Z exterior face: outer z=+20, cavity z=+16 -> 4 mm wall; recess 2.8 mm -> 1.2 mm wall
    pocket = manifold3d.Manifold.cube([12.0, 12.0, 5.6], center=True).translate([0.0, 0.0, 20.0])
    return _to_mesh(outer - cavity - pocket)


def _u_channel_airgap() -> tuple[np.ndarray, np.ndarray]:
    """U-channel with 4.0 mm thick walls separated by a 1.0 mm interior air gap."""
    base = manifold3d.Manifold.cube([20.0, 9.0, 4.0], center=True).translate([0.0, 0.0, -8.0])
    leg_l = manifold3d.Manifold.cube([20.0, 4.0, 20.0], center=True).translate([0.0, -2.5, 0.0])
    leg_r = manifold3d.Manifold.cube([20.0, 4.0, 20.0], center=True).translate([0.0, 2.5, 0.0])
    return _to_mesh(base + leg_l + leg_r)


@pytest.mark.parametrize("dev", _cpu_devices())
def test_cpu_fp64_precision_self_test(dev: str) -> None:
    res = fp64_precision_self_test(device=dev)
    assert res["device"] == dev
    assert res["passed"] is True
    assert res["abs_err"] < 1.0e-14


@pytest.mark.parametrize("dev", _cpu_devices())
def test_cpu_large_offset_catastrophic_cancellation(dev: str) -> None:
    """Strict IEEE-754 FP64 distance near x = +10,000 mm (FP32 loses ~1 mm precision here)."""
    v0, t0 = _box(10.0, 10.0, 10.0)
    va = v0 + np.array([10_000.0, 0.0, 0.0], dtype=np.float64)
    vb = v0 + np.array([10_010.001, 0.0, 0.0], dtype=np.float64)
    pa = GpuBvhPart("box_a", va, t0, device=dev)
    pb = GpuBvhPart("box_b", vb, t0, device=dev)

    r_sep = pair_distance_gpu(pa, pb)
    assert abs(r_sep.min_distance_mm - 0.001) < 1.0e-9
    assert r_sep.max_penetration_mm == 0.0
    assert abs(r_sep.signed_clearance_mm - 0.001) < 1.0e-9

    # Shift +0.051 mm in +X -> exact 0.050 mm penetration
    r_pen = pair_distance_gpu(pa, pb, offset_a_mm=(0.051, 0.0, 0.0))
    assert r_pen.min_distance_mm < 1.0e-9
    assert abs(r_pen.max_penetration_mm - 0.050) < 1.0e-9
    assert abs(r_pen.signed_clearance_mm - (-0.050)) < 1.0e-9


def test_cpu_pair_distance_states_and_cross_backend_parity() -> None:
    """Verify separated, close, flush, crossed, penetrating, contained & concentric parity (< 1e-9 mm)."""
    devs = _all_available_devices()
    v10, t10 = _box(10.0, 10.0, 10.0)
    v_small, t_small = _box(4.0, 4.0, 4.0)
    v_bar_a, t_bar_a = _box(20.0, 2.0, 2.0)
    v_bar_b, t_bar_b = _box(2.0, 20.0, 2.0)
    v_sh_in, t_sh_in = _ring(30.0, 16.0, 20.0, segs=96)
    v_sh_out, t_sh_out = _ring(30.0, 20.5, 25.0, segs=96)

    cases: list[tuple[str, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[float, float, float]]] = [
        ("separated", (v10, t10), (v10, t10), (11.25, 0.0, 0.0)),
        ("close", (v10, t10), (v10, t10), (10.002, 0.0, 0.0)),
        ("flush", (v10, t10), (v10, t10), (10.0, 0.0, 0.0)),
        ("penetrating", (v10, t10), (v10, t10), (7.5, 0.0, 0.0)),
        ("contained", (v_small, t_small), (v10, t10), (0.0, 0.0, 0.0)),
        ("crossed_bars", (v_bar_a, t_bar_a), (v_bar_b, t_bar_b), (0.0, 0.0, 0.0)),
        ("concentric_shells", (v_sh_in, t_sh_in), (v_sh_out, t_sh_out), (0.0, 0.0, 0.0)),
    ]

    results_by_dev: dict[str, dict[str, object]] = {}
    for dev in devs:
        out: dict[str, object] = {}
        for cname, (va, ta), (vb, tb), off in cases:
            pa = GpuBvhPart(f"{cname}_a", va, ta, device=dev)
            pb = GpuBvhPart(f"{cname}_b", vb, tb, device=dev)
            out[cname] = pair_distance_gpu(pa, pb, offset_a_mm=off)
        results_by_dev[dev] = out

    # Sanity checks on each backend
    for dev, out in results_by_dev.items():
        assert abs(out["separated"].signed_clearance_mm - 1.25) < 1.0e-9, dev
        assert abs(out["close"].signed_clearance_mm - 0.002) < 1.0e-9, dev
        assert out["flush"].min_distance_mm < 1.0e-9, dev
        assert out["flush"].max_penetration_mm == 0.0, dev
        assert out["flush"].has_strict_crossing is False, dev
        assert abs(out["penetrating"].signed_clearance_mm - (-2.5)) < 1.0e-9, dev
        assert out["contained"].signed_clearance_mm < -2.9, dev
        assert out["crossed_bars"].min_distance_mm < 1.0e-9, dev
        assert out["crossed_bars"].max_penetration_mm > 0.5 or out["crossed_bars"].has_strict_crossing, dev
        assert abs(out["concentric_shells"].signed_clearance_mm - 0.5) < 0.02, dev

    # Cross-backend strict parity (< 1e-9 mm)
    ref_dev = devs[0]
    for other_dev in devs[1:]:
        for cname, _, _, _ in cases:
            r0 = results_by_dev[ref_dev][cname]
            r1 = results_by_dev[other_dev][cname]
            assert abs(r0.min_distance_mm - r1.min_distance_mm) < 1.0e-9, (cname, ref_dev, other_dev)
            assert abs(r0.max_penetration_mm - r1.max_penetration_mm) < 1.0e-9, (cname, ref_dev, other_dev)
            assert abs(r0.signed_clearance_mm - r1.signed_clearance_mm) < 1.0e-9, (cname, ref_dev, other_dev)
            assert r0.has_strict_crossing == r1.has_strict_crossing, (cname, ref_dev, other_dev)


def test_cpu_pair_distance_batch_and_poses_parity() -> None:
    """Verify multi-pair batch & 16-pose rigid sweep exact parity (< 1e-9 mm) across all backends."""
    devs = _all_available_devices()
    mesh_specs = [
        ("base", _box(20.0, 20.0, 10.0, (0.0, 0.0, 0.0))),
        ("flush_top", _box(12.0, 12.0, 8.0, (0.0, 0.0, 9.0))),
        ("sep_side", _cyl(14.0, 4.0, 48, (15.5, 0.0, 0.0))),
        ("pen_pin", _cyl(12.0, 3.0, 48, (0.0, 0.0, 3.0))),
        ("shell_in", _ring(16.0, 6.0, 8.0, 64, (40.0, 0.0, 0.0))),
        ("shell_out", _ring(16.0, 8.4, 11.0, 64, (40.0, 0.0, 0.0))),
    ]

    # 16 rigid rotated+translated poses of cyl vs ring
    v_pin, t_pin = _cyl(20.0, 4.5, 48)
    v_bore, t_bore = _ring(20.0, 5.5, 10.0, 64)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    Ts = np.zeros((16, 4, 4), dtype=np.float64)
    for i, a in enumerate(angles):
        c, s = math.cos(a), math.sin(a)
        rad = 0.4 + 0.1 * (i % 4)  # mixes separated (rad<1.0) & penetrating/close poses
        tilt = 0.08 * math.sin(2.0 * a)
        ct, st = math.cos(tilt), math.sin(tilt)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
            [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]]
        )
        Ts[i, :3, :3] = R
        Ts[i, :3, 3] = [rad * c, rad * s, 0.5 * math.cos(a)]
        Ts[i, 3, 3] = 1.0

    batch_by_dev: dict[str, list[object]] = {}
    poses_by_dev: dict[str, list[object]] = {}
    for dev in devs:
        parts = [GpuBvhPart(n, v, t, device=dev) for n, (v, t) in mesh_specs]
        pairs = [(parts[i], parts[j]) for i in range(len(parts)) for j in range(i + 1, len(parts))]
        batch_by_dev[dev] = pair_distance_batch_gpu(pairs)

        p_pin = GpuBvhPart("pin", v_pin, t_pin, device=dev)
        p_bore = GpuBvhPart("bore", v_bore, t_bore, device=dev)
        poses_by_dev[dev] = pair_distance_poses_gpu(p_pin, p_bore, Ts)

    ref = devs[0]
    for other in devs[1:]:
        for k, (r0, r1) in enumerate(zip(batch_by_dev[ref], batch_by_dev[other])):
            assert abs(r0.min_distance_mm - r1.min_distance_mm) < 1.0e-9, (k, ref, other)
            assert abs(r0.max_penetration_mm - r1.max_penetration_mm) < 1.0e-9, (k, ref, other)
            assert abs(r0.signed_clearance_mm - r1.signed_clearance_mm) < 1.0e-9, (k, ref, other)
            assert r0.has_strict_crossing == r1.has_strict_crossing, (k, ref, other)
        for k, (r0, r1) in enumerate(zip(poses_by_dev[ref], poses_by_dev[other])):
            assert abs(r0.min_distance_mm - r1.min_distance_mm) < 1.0e-9, (k, ref, other)
            assert abs(r0.max_penetration_mm - r1.max_penetration_mm) < 1.0e-9, (k, ref, other)
            assert abs(r0.signed_clearance_mm - r1.signed_clearance_mm) < 1.0e-9, (k, ref, other)


@pytest.mark.parametrize("dev", _cpu_devices())
def test_cpu_set_transform_and_translate(dev: str) -> None:
    va, ta = _box(10.0, 10.0, 10.0)
    vb, tb = _box(10.0, 10.0, 10.0, center=(15.0, 0.0, 0.0))
    pa = GpuBvhPart("a", va, ta, device=dev)
    pb = GpuBvhPart("b", vb, tb, device=dev)

    assert abs(pair_distance_gpu(pa, pb).signed_clearance_mm - 5.0) < 1.0e-9

    T = np.eye(4, dtype=np.float64)
    T[0, 3] = 3.0
    pa.set_transform(T)
    assert abs(pair_distance_gpu(pa, pb).signed_clearance_mm - 2.0) < 1.0e-9

    pa.translate((3.0, 0.0, 0.0))
    assert abs(pair_distance_gpu(pa, pb).signed_clearance_mm - (-1.0)) < 1.0e-9


@pytest.mark.skipif(not warp_available(), reason="warp-lang not available")
def test_cpu_bvh_constructors_safe() -> None:
    """Verify sah, cubql, and lbvh (auto-fallback) all build and query cleanly on device='cpu'."""
    va, ta = _box(10.0, 10.0, 10.0)
    vb, tb = _box(10.0, 10.0, 10.0, center=(11.5, 0.0, 0.0))
    vh, th = _hollow_box_with_thin_pocket()

    for ctor in ("sah", "cubql", "lbvh"):
        pa = GpuBvhPart("a", va, ta, device="cpu", bvh_constructor=ctor)
        pb = GpuBvhPart("b", vb, tb, device="cpu", bvh_constructor=ctor)
        r = pair_distance_gpu(pa, pb)
        assert abs(r.signed_clearance_mm - 1.5) < 1.0e-9, ctor

        ph = GpuBvhPart("h", vh, th, device="cpu", bvh_constructor=ctor)
        wt = check_wall_thickness_gpu(ph, n_samples=4000, min_wall_mm=2.0)
        assert wt.passed is False, ctor
        assert 1.15 <= wt.thinnest_measured_mm <= 1.25, (ctor, wt.thinnest_measured_mm)


def test_cpu_swept_circlip_zero_tunneling_and_sequence_parity() -> None:
    """0.40 mm thin circlip zero-tunneling trap + multi-step sequence across all backends."""
    devs = _all_available_devices()
    # Shaft (r=10, z=[0, 60]) pulling +Z past 0.40 mm circlip (r_in=8, r_out=15, z=[75.0, 75.4])
    v_shaft, t_shaft = _cyl(60.0, 10.0, 48, center=(0.0, 0.0, 30.0))
    v_clip, t_clip = _ring(0.40, 8.0, 15.0, 64, center=(0.0, 0.0, 75.2))

    # 3-part stacked sequence: base housing -> inner sleeve -> top cap
    v_base, t_base = _ring(30.0, 12.0, 20.0, 48, center=(0.0, 0.0, 0.0))
    v_sleeve, t_sleeve = _cyl(24.0, 11.0, 48, center=(0.0, 0.0, 0.0))
    v_cap, t_cap = _cyl(6.0, 18.0, 48, center=(0.0, 0.0, 18.5))

    clip_t_by_dev: dict[str, float] = {}
    for dev in devs:
        p_shaft = GpuBvhPart("shaft", v_shaft, t_shaft, device=dev)
        p_clip = GpuBvhPart("circlip", v_clip, t_clip, device=dev)
        rem = check_removable_gpu({"shaft": p_shaft, "circlip": p_clip}, "shaft", (0.0, 0.0, 1.0), travel_mm=120.0)
        assert rem.passed is False, dev
        assert rem.status in ("fail", "blocked"), dev
        assert rem.blocked_by == "circlip", dev
        assert rem.failure_t_mm is not None and abs(rem.failure_t_mm - 75.4) < 0.05, (dev, rem.failure_t_mm)
        clip_t_by_dev[dev] = float(rem.failure_t_mm)

        seq_parts = {
            "base": GpuBvhPart("base", v_base, t_base, device=dev),
            "sleeve": GpuBvhPart("sleeve", v_sleeve, t_sleeve, device=dev),
            "cap": GpuBvhPart("cap", v_cap, t_cap, device=dev),
        }
        good_steps = [
            SequenceStepSpec(parts=("sleeve",), direction=(0.0, 0.0, -1.0), travel_mm=50.0),
            SequenceStepSpec(parts=("cap",), direction=(0.0, 0.0, -1.0), travel_mm=50.0),
        ]
        sq_good = check_assembly_sequence_gpu(seq_parts, good_steps)
        assert sq_good.passed is True, dev

        bad_steps = [
            SequenceStepSpec(parts=("cap",), direction=(0.0, 0.0, -1.0), travel_mm=50.0),
            SequenceStepSpec(parts=("sleeve",), direction=(0.0, 0.0, -1.0), travel_mm=50.0),
        ]
        sq_bad = check_assembly_sequence_gpu(seq_parts, bad_steps)
        assert sq_bad.passed is False, dev

    ref = devs[0]
    for other in devs[1:]:
        assert abs(clip_t_by_dev[ref] - clip_t_by_dev[other]) < 0.02, (ref, other, clip_t_by_dev)


def test_cpu_wall_thickness_hollow_back_ray_and_airgap_parity() -> None:
    """Verify hollow-solid thin pocket, Warp CPU back_ray_ok=True, and U-channel air-gap rejection."""
    devs = _all_available_devices()
    vh, th = _hollow_box_with_thin_pocket()
    vu, tu = _u_channel_airgap()

    thin_by_dev: dict[str, float] = {}
    for dev in devs:
        ph = GpuBvhPart("hollow", vh, th, device=dev)
        wt = check_wall_thickness_gpu(ph, n_samples=8000, min_wall_mm=2.0)
        assert wt.passed is False, dev
        assert 1.15 <= wt.thinnest_measured_mm <= 1.25, (dev, wt.thinnest_measured_mm)
        thin_by_dev[dev] = wt.thinnest_measured_mm

        if dev == "cpu":
            # Regression check: hollow watertight single-body solid must enable back_ray_ok on Warp CPU!
            norm_caches = [v for k, v in ph._wt_cache.items() if isinstance(k, tuple) and k[0] == -1]
            assert norm_caches and norm_caches[0].get("back_ray_ok") is True

        pu = GpuBvhPart("uchannel", vu, tu, device=dev)
        wt_u = check_wall_thickness_gpu(pu, n_samples=8000, min_wall_mm=2.0)
        assert wt_u.passed is True, (dev, wt_u.thinnest_measured_mm)
        assert wt_u.thinnest_measured_mm >= 3.8, (dev, wt_u.thinnest_measured_mm)

    ref = devs[0]
    for other in devs[1:]:
        assert abs(thin_by_dev[ref] - thin_by_dev[other]) < 1.0e-4, (ref, other, thin_by_dev)


@pytest.mark.parametrize("dev", _cpu_devices())
def test_cpu_threads_env_override_and_determinism(dev: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RUNOUT_CPU_THREADS=1 vs 4 produces exact deterministic results on batch, poses & wall thickness."""
    vh, th = _hollow_box_with_thin_pocket()
    va, ta = _cyl(20.0, 4.5, 48)
    vb, tb = _ring(20.0, 5.5, 10.0, 64)
    angles = np.linspace(0.0, math.pi, 12, endpoint=False)
    Ts = np.zeros((12, 4, 4), dtype=np.float64)
    for i, a in enumerate(angles):
        c, s = math.cos(a), math.sin(a)
        Ts[i] = [[c, -s, 0.0, 0.5 * c], [s, c, 0.0, 0.5 * s], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    outs = {}
    for nt in ("1", "4"):
        monkeypatch.setenv("RUNOUT_CPU_THREADS", nt)
        pa = GpuBvhPart("a", va, ta, device=dev)
        pb = GpuBvhPart("b", vb, tb, device=dev)
        ph = GpuBvhPart("h", vh, th, device=dev)
        pr = pair_distance_poses_gpu(pa, pb, Ts)
        wr = check_wall_thickness_gpu(ph, n_samples=6000, min_wall_mm=2.0)
        outs[nt] = ([r.signed_clearance_mm for r in pr], wr.thinnest_measured_mm, wr.n_valid_hits)

    for d1, d4 in zip(outs["1"][0], outs["4"][0]):
        assert abs(d1 - d4) < 1.0e-12
    assert abs(outs["1"][1] - outs["4"][1]) < 1.0e-12
    assert outs["1"][2] == outs["4"][2]


def test_warp_disable_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNOUT_DISABLE_WARP", "1")
    assert warp_available() is False
    assert resolve_device() == "numpy"
    va, ta = _box(10.0, 10.0, 10.0)
    vb, tb = _box(10.0, 10.0, 10.0, center=(12.0, 0.0, 0.0))
    pa = GpuBvhPart("a", va, ta)
    pb = GpuBvhPart("b", vb, tb)
    assert pa.device == "numpy"
    assert abs(pair_distance_gpu(pa, pb).signed_clearance_mm - 2.0) < 1.0e-9
