"""Unit, CPU Warp-kernel, and gated GPU integration tests for ``runout.mujoco``."""
from __future__ import annotations

import importlib.util
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import runout
import runout.mujoco as rm
from runout.mujoco import (
    DEFAULT_CAND_CAP_PER_WORLD,
    DEFAULT_MAX_CONTACTS_PER_PAIR,
    UNIT_TO_METERS,
    ContactFilterStats,
    ContactPairSpec,
    PairContactSummary,
    RunoutMjWarpBridge,
    attach_mujoco_warp,
    inspect_contacts,
    mujoco_available,
    mujoco_warp_available,
    normalize_friction_5,
    resolve_unit_scale_to_m,
)

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]


def _load_insertion_example_module() -> ModuleType:
    """Load examples/mujoco_warp_insertion.py standalone without relying on CWD or test order."""
    mod_name = "_runout_test_mujoco_warp_insertion"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "mujoco_warp_insertion.py"
    if not ex_path.is_file():
        raise FileNotFoundError(f"Insertion example not found at {ex_path}")
    spec = importlib.util.spec_from_file_location(mod_name, ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gpu_mjwarp_ready() -> bool:
    if not (mujoco_available() and mujoco_warp_available() and runout.warp_available()):
        return False
    if wp is None:
        return False
    try:
        wp.init()
        return bool(wp.is_cuda_available())
    except Exception:
        return False


def _cpu_mjwarp_ready() -> bool:
    if not (mujoco_available() and mujoco_warp_available() and runout.warp_available()):
        return False
    if wp is None:
        return False
    try:
        wp.init()
        return True
    except Exception:
        return False


_SKIP_GPU_MJWARP = pytest.mark.skipif(
    not _gpu_mjwarp_ready(),
    reason="Requires CUDA GPU + optional `mujoco` and `mujoco_warp` packages",
)
_SKIP_CPU_MJWARP = pytest.mark.skipif(
    not _cpu_mjwarp_ready(),
    reason="Requires NVIDIA Warp + optional `mujoco` and `mujoco_warp` packages",
)
_SKIP_NO_WARP = pytest.mark.skipif(
    wp is None or not runout.warp_available(),
    reason="Requires NVIDIA Warp (`warp-lang`)",
)


# =============================================================================
# Procedural Pure-NumPy Watertight Concave & Convex Test Meshes
# =============================================================================


def _make_subdivided_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented axis-aligned box with subdivided faces."""
    x0, y0, z0 = (float(v) for v in lo)
    x1, y1, z1 = (float(v) for v in hi)
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    zs = np.linspace(z0, z1, nz + 1)

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vert_map:
            vert_map[key] = len(verts)
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return vert_map[key]

    tris: list[tuple[int, int, int]] = []
    # -Z and +Z faces
    for ix in range(nx):
        for iy in range(ny):
            a, b, c, d = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
            tris.append((a, c, b))
            tris.append((a, d, c))
            a, b, c, d = vid(ix, iy, nz), vid(ix + 1, iy, nz), vid(ix + 1, iy + 1, nz), vid(ix, iy + 1, nz)
            tris.append((a, b, c))
            tris.append((a, c, d))
    # -Y and +Y faces
    for ix in range(nx):
        for iz in range(nz):
            a, b, c, d = vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
            a, b, c, d = vid(ix, ny, iz), vid(ix + 1, ny, iz), vid(ix + 1, ny, iz + 1), vid(ix, ny, iz + 1)
            tris.append((a, c, b))
            tris.append((a, d, c))
    # -X and +X faces
    for iy in range(ny):
        for iz in range(nz):
            a, b, c, d = vid(0, iy, iz), vid(0, iy + 1, iz), vid(0, iy + 1, iz + 1), vid(0, iy, iz + 1)
            tris.append((a, c, b))
            tris.append((a, d, c))
            a, b, c, d = vid(nx, iy, iz), vid(nx, iy + 1, iz), vid(nx, iy + 1, iz + 1), vid(nx, iy, iz + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))

    v_arr = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    t_arr = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))
    return v_arr, t_arr


def _make_concave_uchannel(
    *,
    outer_w: float = 40.0,
    depth_y: float = 40.0,
    total_h: float = 30.0,
    wall_t: float = 8.0,
    floor_h: float = 10.0,
    ny: int = 4,
    n_seg_x: int = 2,
    n_seg_z: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight concave U-channel extruded along Y.

    Cross-section in XZ:
      - Outer X in [-outer_w/2, +outer_w/2], Z in [0, total_h]
      - Open top cavity: X in [-(outer_w/2 - wall_t), +(outer_w/2 - wall_t)], Z in [floor_h, total_h]
      - Extruded in Y in [-depth_y/2, +depth_y/2]
    """
    hw = 0.5 * outer_w
    ci = hw - wall_t
    xs = sorted(
        set(
            list(np.linspace(-hw, -ci, n_seg_x + 1))
            + list(np.linspace(-ci, ci, n_seg_x * 2 + 1))
            + list(np.linspace(ci, hw, n_seg_x + 1))
        )
    )
    zs = sorted(
        set(
            list(np.linspace(0.0, floor_h, n_seg_z + 1))
            + list(np.linspace(floor_h, total_h, n_seg_z * 2 + 1))
        )
    )
    ys = list(np.linspace(-0.5 * depth_y, 0.5 * depth_y, ny + 1))

    nx_c = len(xs) - 1
    nz_c = len(zs) - 1

    # Occupy voxels: solid if z < floor_h or |x| > ci
    occ = np.zeros((nx_c, ny, nz_c), dtype=bool)
    for ix in range(nx_c):
        xm = 0.5 * (xs[ix] + xs[ix + 1])
        for iz in range(nz_c):
            zm = 0.5 * (zs[iz] + zs[iz + 1])
            if zm < floor_h or abs(xm) > ci:
                occ[ix, :, iz] = True

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        if k not in vert_map:
            vert_map[k] = len(verts)
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return vert_map[k]

    tris: list[tuple[int, int, int]] = []
    for ix in range(nx_c):
        for iy in range(ny):
            for iz in range(nz_c):
                if not occ[ix, iy, iz]:
                    continue
                # -X face
                if ix == 0 or not occ[ix - 1, iy, iz]:
                    a, b, c, d = vid(ix, iy, iz), vid(ix, iy + 1, iz), vid(ix, iy + 1, iz + 1), vid(ix, iy, iz + 1)
                    tris.extend([(a, c, b), (a, d, c)])
                # +X face
                if ix == nx_c - 1 or not occ[ix + 1, iy, iz]:
                    a, b, c, d = vid(ix + 1, iy, iz), vid(ix + 1, iy + 1, iz), vid(ix + 1, iy + 1, iz + 1), vid(ix + 1, iy, iz + 1)
                    tris.extend([(a, b, c), (a, c, d)])
                # -Y face
                if iy == 0 or not occ[ix, iy - 1, iz]:
                    a, b, c, d = vid(ix, iy, iz), vid(ix + 1, iy, iz), vid(ix + 1, iy, iz + 1), vid(ix, iy, iz + 1)
                    tris.extend([(a, b, c), (a, c, d)])
                # +Y face
                if iy == ny - 1 or not occ[ix, iy + 1, iz]:
                    a, b, c, d = vid(ix, iy + 1, iz), vid(ix + 1, iy + 1, iz), vid(ix + 1, iy + 1, iz + 1), vid(ix, iy + 1, iz + 1)
                    tris.extend([(a, c, b), (a, d, c)])
                # -Z face
                if iz == 0 or not occ[ix, iy, iz - 1]:
                    a, b, c, d = vid(ix, iy, iz), vid(ix + 1, iy, iz), vid(ix + 1, iy + 1, iz), vid(ix, iy + 1, iz)
                    tris.extend([(a, c, b), (a, d, c)])
                # +Z face
                if iz == nz_c - 1 or not occ[ix, iy, iz + 1]:
                    a, b, c, d = vid(ix, iy, iz + 1), vid(ix + 1, iy, iz + 1), vid(ix + 1, iy + 1, iz + 1), vid(ix, iy + 1, iz + 1)
                    tris.extend([(a, b, c), (a, c, d)])

    v_arr = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    t_arr = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))
    return v_arr, t_arr


def _make_mock_mjw_data(
    *,
    nworld: int,
    ngeom: int,
    nbody: int,
    naconmax: int,
    device: str = "cpu",
    use_xmat_only: bool = False,
) -> SimpleNamespace:
    """Create a synthetic duck-typed ``mujoco_warp.Data`` namespace backed by real Warp arrays.

    When ``use_xmat_only=True``, mirrors PyPI ``mujoco-warp`` 4.0.0 / 4.0.1 which expose
    ``geom_xmat: wp.array2d(dtype=wp.mat33f)`` and do NOT have a ``geom_xquat`` attribute.
    """
    _vec5 = rm._vec5
    ident_q = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (nworld, ngeom, 1))
    ident_m = np.tile(np.eye(3, dtype=np.float32), (nworld, ngeom, 1, 1))
    ident_qb = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (nworld, nbody, 1))
    contact = SimpleNamespace(
        dist=wp.zeros(naconmax, dtype=wp.float32, device=device),
        pos=wp.zeros(naconmax, dtype=wp.vec3f, device=device),
        frame=wp.zeros(naconmax, dtype=wp.mat33f, device=device),
        includemargin=wp.zeros(naconmax, dtype=wp.float32, device=device),
        friction=wp.zeros(naconmax, dtype=_vec5, device=device),
        solref=wp.zeros(naconmax, dtype=wp.vec2f, device=device),
        solreffriction=wp.zeros(naconmax, dtype=wp.vec2f, device=device),
        solimp=wp.zeros(naconmax, dtype=_vec5, device=device),
        dim=wp.zeros(naconmax, dtype=wp.int32, device=device),
        geom=wp.zeros(naconmax, dtype=wp.vec2i, device=device),
        efc_address=wp.full((naconmax, 6), -1, dtype=wp.int32, device=device),
        worldid=wp.zeros(naconmax, dtype=wp.int32, device=device),
        type=wp.zeros(naconmax, dtype=wp.int32, device=device),
        geomcollisionid=wp.zeros(naconmax, dtype=wp.int32, device=device),
        adhesion=wp.zeros(naconmax, dtype=wp.float32, device=device),
    )
    fields: dict[str, Any] = {
        "nworld": nworld,
        "naconmax": naconmax,
        "nacon": wp.zeros(1, dtype=wp.int32, device=device),
        "geom_xpos": wp.zeros((nworld, ngeom), dtype=wp.vec3f, device=device),
        "xpos": wp.zeros((nworld, nbody), dtype=wp.vec3f, device=device),
        "xquat": wp.array(ident_qb, dtype=wp.quatf, device=device),
        "contact": contact,
    }
    if use_xmat_only:
        fields["geom_xmat"] = wp.array(ident_m, dtype=wp.mat33f, device=device)
    else:
        fields["geom_xquat"] = wp.array(ident_q, dtype=wp.quatf, device=device)
    return SimpleNamespace(**fields)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _axis_angle_quat_wxyz(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    half = 0.5 * math.radians(deg)
    return np.array([math.cos(half), *(a * math.sin(half))], dtype=np.float64)


# =============================================================================
# 1. Pure-CPU Unit Tests (Always Run Without mujoco / mujoco_warp / CUDA)
# =============================================================================


def test_unit_resolution_and_constants() -> None:
    assert DEFAULT_MAX_CONTACTS_PER_PAIR == 32
    assert DEFAULT_CAND_CAP_PER_WORLD == 2048
    assert UNIT_TO_METERS["mm"] == pytest.approx(1.0e-3)
    assert UNIT_TO_METERS["m"] == pytest.approx(1.0)
    assert UNIT_TO_METERS["in"] == pytest.approx(0.0254)

    assert resolve_unit_scale_to_m("mm") == pytest.approx(1.0e-3)
    assert resolve_unit_scale_to_m("  MM ") == pytest.approx(1.0e-3)
    assert resolve_unit_scale_to_m("meters") == pytest.approx(1.0)
    assert resolve_unit_scale_to_m("um") == pytest.approx(1.0e-6)
    assert resolve_unit_scale_to_m("µm") == pytest.approx(1.0e-6)
    assert resolve_unit_scale_to_m("inch") == pytest.approx(0.0254)
    assert resolve_unit_scale_to_m(0.01) == pytest.approx(0.01)
    assert resolve_unit_scale_to_m(1) == pytest.approx(1.0)

    for bad in ("parsec", "", -1.0, 0.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            resolve_unit_scale_to_m(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_unit_scale_to_m(None)  # type: ignore[arg-type]


def test_normalize_friction_5() -> None:
    assert normalize_friction_5((0.2,)) == pytest.approx((0.2, 0.2, 1.0e-5, 1.0e-5, 1.0e-5))
    assert normalize_friction_5((0.15, 0.005, 0.0001)) == pytest.approx(
        (0.15, 0.15, 0.005, 0.0001, 0.0001)
    )
    assert normalize_friction_5((0.3, 0.2, 0.01, 0.002, 0.003)) == pytest.approx(
        (0.3, 0.2, 0.01, 0.002, 0.003)
    )
    # Floor clamping at min_mu
    assert normalize_friction_5((0.0, 0.0, 0.0), min_mu=2.0e-5) == pytest.approx(
        (2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5)
    )

    for bad in ([], [0.1, 0.2], [0.1, 0.2, 0.3, 0.4], [-0.1, 0.0, 0.0], [float("nan"), 0.0, 0.0]):
        with pytest.raises(ValueError):
            normalize_friction_5(bad)


def test_contact_pair_spec_and_summary_dataclasses() -> None:
    spec = ContactPairSpec(
        "housing_geom",
        "shaft_geom",
        margin_mm=1.5,
        gap_mm=0.25,
        condim=3,
        friction=(0.2, 0.005, 0.0001),
        solref=(0.004, 1.0),
        solimp=(0.92, 0.98, 0.0005, 0.5, 2.0),
    )
    assert spec.resolve_margin_m() == pytest.approx(0.0015)
    assert spec.resolve_gap_m() == pytest.approx(0.00025)
    with pytest.raises((AttributeError, TypeError)):  # frozen dataclass
        spec.max_contacts = 16  # type: ignore[misc]

    spec_def = ContactPairSpec("a", "b")
    assert spec_def.resolve_margin_m(default_m=0.002) == pytest.approx(0.002)
    assert spec_def.resolve_gap_m(default_m=0.0005) == pytest.approx(0.0005)

    # Validation checks
    with pytest.raises(ValueError):
        ContactPairSpec("a", "a")
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", margin_m=0.001, margin_mm=1.0)
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", gap_m=0.001, gap_mm=1.0)
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", max_query_m=0.01, max_query_mm=10.0)
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", max_contacts=0)
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", condim=2)
    with pytest.raises(ValueError):
        ContactPairSpec("a", "b", margin_mm=-0.1)

    ps = PairContactSummary(
        pair_key=("housing", "shaft"),
        geom_a=0,
        geom_b=1,
        total_contacts=3,
        contacts_per_world=np.array([2, 1], dtype=np.int32),
        max_penetration_m=np.array([1.2e-5, 0.0], dtype=np.float64),
        min_dist_m=np.array([-1.2e-5, np.inf], dtype=np.float64),
        mean_normal=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        cand_overflow=0,
        winding_fallback_calls=1,
    )
    assert ps.max_penetration_mm == pytest.approx([0.012, 0.0])
    pd = ps.to_dict()
    assert pd["min_dist_m"][1] is None
    json.dumps(pd, allow_nan=False)

    stats = ContactFilterStats(
        nworld=2,
        total_contacts=4,
        managed_contacts=3,
        unmanaged_contacts=1,
        nacon_overflow=False,
        contacts_per_world=np.array([3, 1], dtype=np.int32),
        max_penetration_m=np.array([1.2e-5, 3.0e-6], dtype=np.float64),
        min_dist_m=np.array([-1.2e-5, -3.0e-6], dtype=np.float64),
        mean_normal=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        per_pair={("housing", "shaft"): ps},
        cand_overflow_total=0,
        winding_fallback_total=1,
    )
    assert stats.max_penetration_mm == pytest.approx([0.012, 0.003])
    sd = stats.to_dict()
    assert sd["managed_contacts"] == 3
    assert sd["unmanaged_contacts"] == 1
    assert "housing:shaft" in sd["per_pair"]
    json.dumps(sd, allow_nan=False)


def test_availability_and_actionable_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(mujoco_available(), bool)
    assert isinstance(mujoco_warp_available(), bool)

    # Verify exact public API signatures exist
    sig_init = inspect.signature(RunoutMjWarpBridge.__init__)
    for param in (
        "pairs",
        "nworld",
        "part_unit",
        "max_contacts_per_pair",
        "max_query_mm",
        "cand_cap_per_world",
        "use_geom_frame",
        "prefer_sah_bvh",
        "mj_model",
        "mjw_model",
        "suppress_native_pairs",
        "parts",
    ):
        assert param in sig_init.parameters

    # Force missing mujoco_warp and verify actionable ImportError mentioning pip install "runout[mujoco]"
    monkeypatch.setitem(sys.modules, "mujoco_warp", None)
    assert mujoco_warp_available() is False
    with pytest.raises(ImportError, match=r'pip install "runout\[mujoco\]"'):
        attach_mujoco_warp(None, None, {}, [("a", "b")], nworld=1)
    with pytest.raises(ImportError, match=r'pip install "runout\[mujoco\]"'):
        RunoutMjWarpBridge.from_model(None, None, {}, [("a", "b")], nworld=1)

    monkeypatch.setitem(sys.modules, "mujoco", None)
    assert mujoco_available() is False
    with pytest.raises(ImportError, match=r'pip install "runout\[mujoco\]"'):
        rm._require_mujoco()


def test_mesh_frame_inverse_fp64_exactness() -> None:
    """Verify exact FP64 recovery of raw CAD world pose from MuJoCo compiled geom pose."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        # Arbitrary raw CAD point (meters)
        v_raw = rng.uniform(-5.0, 5.0, size=(3,))
        # MuJoCo compiled mesh inertial frame (mesh_pos, mesh_quat)
        mesh_pos = rng.uniform(-2.0, 2.0, size=(3,))
        q_mesh = rng.normal(size=(4,))
        q_mesh /= np.linalg.norm(q_mesh)
        R_mesh = rm._quat_wxyz_to_mat_f64(q_mesh)

        # MuJoCo compiles vertices as v_mj = R_mesh^T (v_raw - mesh_pos)
        v_mj = R_mesh.T @ (v_raw - mesh_pos)

        # Arbitrary runtime body*xml_geom pose (R_raw, p_raw)
        p_raw = rng.uniform(-3.0, 3.0, size=(3,))
        q_raw = rng.normal(size=(4,))
        q_raw /= np.linalg.norm(q_raw)
        R_raw = rm._quat_wxyz_to_mat_f64(q_raw)

        # MuJoCo folds (mesh_pos, mesh_quat) into geom pose: T_g = T_raw * T_mesh
        p_geom = p_raw + R_raw @ mesh_pos
        q_geom = _quat_mul_wxyz(q_raw, q_mesh)
        R_geom = rm._quat_wxyz_to_mat_f64(q_geom)

        # True world position of the CAD point
        x_world_true = R_geom @ v_mj + p_geom
        x_world_from_raw = R_raw @ v_raw + p_raw
        assert np.allclose(x_world_true, x_world_from_raw, atol=1.0e-13)

        # Undo via _mesh_frame_inverse_f64
        R_inv, t_inv = rm._mesh_frame_inverse_f64(mesh_pos, q_mesh)
        R_rec = R_geom @ R_inv
        p_rec = p_geom + R_geom @ t_inv
        x_world_rec = R_rec @ v_raw + p_rec
        assert np.linalg.norm(R_rec - R_raw) < 1.0e-13
        assert np.linalg.norm(p_rec - p_raw) < 1.0e-13
        assert np.linalg.norm(x_world_rec - x_world_true) < 1.0e-13


@_SKIP_NO_WARP
def test_warp_module_compiles_cleanly_on_cpu() -> None:
    """Verify every @wp.kernel and @wp.func in runout.mujoco compiles cleanly under Warp."""
    wp.init()
    mod = wp.get_module(rm.__name__)
    wp.load_module(module=mod, device="cpu")
    expected = {
        "_prep_rel_xforms_kernel",
        "_prep_rel_xforms_xmat_kernel",
        "_suppress_duplicate_sleep_worlds_kernel",
        "_batched_screen_kernel",
        "_batched_screen_margin_kernel",
        "_batched_witness_kernel",
        "_batched_emit_slots_kernel",
    }
    assert expected.issubset(set(mod.kernels.keys()))


@_SKIP_NO_WARP
def test_attach_detach_selective_pair_suppression_and_rownnz() -> None:
    """Mock-model unit test verifying Safeguard #2 (selective suppression, rownnz, chaining, detach)."""
    wp.init()
    v0, t0 = _make_subdivided_box((-10, -10, -10), (10, 10, 10), 2, 2, 2)
    p_a = runout.GpuBvhPart.from_mesh("box_a", v0, t0, device="cpu")
    p_b = runout.GpuBvhPart.from_mesh("box_b", v0, t0, device="cpu")

    # 3 geoms: 0=plane(type 0, body 0 static), 1=mesh_a(type 7, body 0 static), 2=mesh_b(type 7, body 1 free 6-DOF)
    n_gtypes = 10
    n_bins = n_gtypes * (n_gtypes + 1) // 2
    geom_type = wp.array(np.array([0, 7, 7], dtype=np.int32), dtype=wp.int32, device="cpu")
    geom_bodyid = wp.array(np.array([0, 0, 1], dtype=np.int32), dtype=wp.int32, device="cpu")
    body_weldid = wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device="cpu")
    body_isdofancestor = wp.array(
        np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int32),
        dtype=wp.int32,
        device="cpu",
    )
    # Upper-tri pairs for 3 geoms: (0,1), (0,2), (1,2)
    nxn_gp = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    # (0,1) both static -> -2; (0,2) plane-mesh active -> -1; (1,2) mesh-mesh active -> -1
    nxn_pid = np.array([[-2, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    filt_gp = np.array([[0, 2], [1, 2]], dtype=np.int32)
    filt_pid = np.array([[-1, -1], [-1, -1]], dtype=np.int32)

    orig_counts = [0] * n_bins
    orig_counts[rm._geom_trid_index(n_gtypes, 0, 7)] = 1  # plane-mesh (0,2)
    orig_counts[rm._geom_trid_index(n_gtypes, 7, 7)] = 1  # mesh-mesh (1,2)

    calls: list[str] = []

    def prev_cb(m: Any, d: Any) -> None:
        calls.append("prev")

    mjw_mock = SimpleNamespace(
        ngeom=3,
        nv=6,
        geom_type=geom_type,
        geom_bodyid=geom_bodyid,
        body_weldid=body_weldid,
        body_isdofancestor=body_isdofancestor,
        nxn_geom_pair=wp.array(nxn_gp, dtype=wp.vec2i, device="cpu"),
        nxn_pairid=wp.array(nxn_pid, dtype=wp.vec2i, device="cpu"),
        nxn_geom_pair_filtered=wp.array(filt_gp, dtype=wp.vec2i, device="cpu"),
        nxn_pairid_filtered=wp.array(filt_pid, dtype=wp.vec2i, device="cpu"),
        geom_pair_type_count=tuple(orig_counts),
        max_efc_J_rownnz=1,  # Artificially low (as when native collisions were disabled)
        callback=SimpleNamespace(contactfilter=prev_cb),
    )

    bridge = RunoutMjWarpBridge.from_ids(p_a, p_b, 1, 2, nworld=2, mjw_model=mjw_mock)
    bridge.attach(mjw_mock, chain_existing=True)

    # Managed pair (1,2) suppressed, native floor pair (0,2) preserved!
    pid_after = mjw_mock.nxn_pairid.numpy()
    assert pid_after[1, 0] == -1  # (0,2) plane-mesh STILL ACTIVE
    assert pid_after[2, 0] == -2  # (1,2) mesh-mesh SUPPRESSED

    filt_gp_after = mjw_mock.nxn_geom_pair_filtered.numpy()
    assert filt_gp_after.shape == (1, 2)
    assert tuple(filt_gp_after[0]) == (0, 2)
    assert mjw_mock.geom_pair_type_count[rm._geom_trid_index(n_gtypes, 0, 7)] == 1
    assert mjw_mock.geom_pair_type_count[rm._geom_trid_index(n_gtypes, 7, 7)] == 0
    # max_efc_J_rownnz raised from 1 -> 6 to cover 6-DOF managed pair!
    assert mjw_mock.max_efc_J_rownnz == 6

    # Chained callback invokes prev_cb first
    d_mock = _make_mock_mjw_data(nworld=2, ngeom=3, nbody=2, naconmax=64, device="cpu")
    # Put parts far apart so contactfilter exits cleanly after prev_cb
    gx = d_mock.geom_xpos.numpy()
    gx[:, 2, 2] = 5.0
    d_mock.geom_xpos.assign(gx)
    mjw_mock.callback.contactfilter(mjw_mock, d_mock)
    assert calls == ["prev"]

    # Detach restores EVERY table & callback cleanly
    bridge.detach(mjw_mock)
    assert mjw_mock.callback.contactfilter is prev_cb
    assert mjw_mock.nxn_geom_pair_filtered.numpy().shape == (2, 2)
    assert mjw_mock.nxn_pairid.numpy()[2, 0] == -1
    assert mjw_mock.geom_pair_type_count == tuple(orig_counts)
    assert mjw_mock.max_efc_J_rownnz == 1


@_SKIP_NO_WARP
def test_cpu_narrowphase_concave_uchannel_unit_parity_and_symmetry() -> None:
    """End-to-end CPU Warp execution: concave cavity, penetration, mm/m parity, reversed pair order."""
    wp.init()
    uv_mm, ut = _make_concave_uchannel()  # cavity x in [-12, 12], z in [10, 30] mm
    pv_mm, pt = _make_subdivided_box((-6.0, -6.0, 0.0), (6.0, 6.0, 12.0), 4, 4, 4)

    u_mm = runout.GpuBvhPart.from_mesh("u_mm", uv_mm, ut, device="cpu")
    p_mm = runout.GpuBvhPart.from_mesh("p_mm", pv_mm, pt, device="cpu")
    assert u_mm.watertight and p_mm.watertight

    u_m = runout.GpuBvhPart.from_mesh("u_m", uv_mm * 1.0e-3, ut, device="cpu")
    p_m = runout.GpuBvhPart.from_mesh("p_m", pv_mm * 1.0e-3, pt, device="cpu")

    # 3 worlds:
    #   w=0: peg floating cleanly INSIDE concave U-channel cavity (z = 14 mm -> 4 mm above floor) -> 0 contacts!
    #   w=1: peg penetrating cavity floor by exactly 0.5 mm (z = 9.5 mm) -> normal +Z (from U-channel -> peg)
    #   w=2: peg penetrating right inner wall (x = +6.5 mm -> peg right face at +12.5 mm vs wall at +12.0 mm, 0.5 mm pen) -> normal -X
    def _run_case(pa: runout.GpuBvhPart, pb: runout.GpuBvhPart, unit_a: str, unit_b: str, reversed_order: bool) -> ContactFilterStats:
        spec = ContactPairSpec(
            0,
            1,
            part_a=pa,
            part_b=pb,
            part_unit_a=unit_a,
            part_unit_b=unit_b,
        )
        br = RunoutMjWarpBridge([spec], nworld=3, part_unit="mm", use_geom_frame=True)
        d = _make_mock_mjw_data(nworld=3, ngeom=2, nbody=2, naconmax=256, device="cpu")
        gx = np.zeros((3, 2, 3), dtype=np.float32)
        peg_idx = 0 if reversed_order else 1
        gx[0, peg_idx] = [0.0, 0.0, 0.014]     # inside concave hollow slot -> ZERO contacts
        gx[1, peg_idx] = [0.0, 0.0, 0.0095]    # 0.5 mm into floor at z=10 mm
        gx[2, peg_idx] = [0.0065, 0.0, 0.015]  # 0.5 mm into +X wall at x=12 mm
        d.geom_xpos.assign(gx)
        br.contactfilter(None, d)
        return br.inspect_contacts(d, managed_only=True)

    st_mm = _run_case(u_mm, p_mm, "mm", "mm", reversed_order=False)
    st_m = _run_case(u_m, p_m, "m", "m", reversed_order=False)
    st_mix = _run_case(u_mm, p_m, "mm", "m", reversed_order=False)
    st_rev = _run_case(p_mm, u_mm, "mm", "mm", reversed_order=True)

    # World 0: inside concave slot -> MUST produce 0 contacts (convex hull would falsely block!)
    assert st_mm.contacts_per_world[0] == 0
    assert st_m.contacts_per_world[0] == 0
    assert st_mix.contacts_per_world[0] == 0
    assert st_rev.contacts_per_world[0] == 0

    # World 1: 0.5 mm floor penetration, normal +Z (from U-channel -> peg)
    assert st_mm.contacts_per_world[1] > 0
    assert st_mm.max_penetration_mm[1] == pytest.approx(0.5, abs=1.0e-3)
    assert st_mm.mean_normal[1, 2] > 0.99

    # World 2: 0.5 mm +X wall penetration, normal -X (pushing peg back into cavity)
    assert st_mm.contacts_per_world[2] > 0
    assert st_mm.max_penetration_mm[2] == pytest.approx(0.5, abs=1.0e-3)
    assert st_mm.mean_normal[2, 0] < -0.99

    # Exact mm vs m vs mixed unit parity!
    assert np.array_equal(st_mm.contacts_per_world, st_m.contacts_per_world)
    assert np.array_equal(st_mm.contacts_per_world, st_mix.contacts_per_world)
    assert np.allclose(st_mm.max_penetration_m, st_m.max_penetration_m, atol=1.0e-6)
    assert np.allclose(st_mm.max_penetration_m, st_mix.max_penetration_m, atol=1.0e-6)
    assert np.allclose(st_mm.mean_normal, st_m.mean_normal, atol=1.0e-4)

    # Reversed pair order ("peg", "u") -> IDENTICAL counts & penetration, EXACT OPPOSITE normal!
    assert np.array_equal(st_mm.contacts_per_world, st_rev.contacts_per_world)
    assert np.allclose(st_mm.max_penetration_m, st_rev.max_penetration_m, atol=1.0e-6)
    assert np.allclose(st_mm.mean_normal, -st_rev.mean_normal, atol=1.0e-4)


@_SKIP_NO_WARP
def test_cpu_narrowphase_positive_margin_and_mesh_pose_recovery() -> None:
    """Verify positive-margin non-penetrating contacts AND FP64 mesh_pos/mesh_quat undo on CPU."""
    wp.init()
    # Off-origin asymmetric box (floor slab at z in [20, 30] mm, x in [10, 50] mm)
    fv_mm, ft = _make_subdivided_box((10.0, -20.0, 20.0), (50.0, 20.0, 30.0), 4, 4, 2)
    bv_mm, bt = _make_subdivided_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0), 4, 4, 4)

    floor_p = runout.GpuBvhPart.from_mesh("floor", fv_mm, ft, device="cpu")
    box_p = runout.GpuBvhPart.from_mesh("box", bv_mm, bt, device="cpu")

    # Simulate MuJoCo mesh inertial frame shift/rotation on geom 0 (floor)
    mesh_pos_0 = np.array([0.030, 0.0, 0.025], dtype=np.float64)
    mesh_quat_0 = _axis_angle_quat_wxyz((0.0, 0.0, 1.0), 37.0)
    mesh_pos_1 = np.array([0.0, 0.0, 0.005], dtype=np.float64)
    mesh_quat_1 = _axis_angle_quat_wxyz((1.0, 1.0, 0.0), 23.0)

    mj_mock = SimpleNamespace(
        ngeom=2,
        geom_type=np.array([7, 7], dtype=np.int32),
        geom_dataid=np.array([0, 1], dtype=np.int32),
        geom_bodyid=np.array([0, 1], dtype=np.int32),
        mesh_pos=np.stack([mesh_pos_0, mesh_pos_1], axis=0),
        mesh_quat=np.stack([mesh_quat_0, mesh_quat_1], axis=0),
        geom_name_to_id={"floor_g": 0, "box_g": 1},
    )

    spec = ContactPairSpec(
        "floor_g",
        "box_g",
        part_a=floor_p,
        part_b=box_p,
        margin_mm=2.0,
    )
    bridge = RunoutMjWarpBridge([spec], nworld=3, part_unit="mm", mj_model=mj_mock, use_geom_frame=True)
    d = _make_mock_mjw_data(nworld=3, ngeom=2, nbody=2, naconmax=256, device="cpu")

    # Raw frame poses:
    #   floor at identity (top surface sits at x in [10,50] mm, z = 30 mm)
    #   w=0: box bottom at (x=30 mm, y=0, z=30.8 mm) -> hovering +0.8 mm above floor (< 2.0 mm margin -> ACTIVE!)
    #   w=1: box bottom at (x=30 mm, y=0, z=33.0 mm) -> hovering +3.0 mm above floor (> 2.0 mm margin -> 0 contacts)
    #   w=2: box bottom at (x=30 mm, y=0, z=29.6 mm) -> penetrating -0.4 mm into floor
    raw_pos_1 = np.array([[0.030, 0.0, 0.0308], [0.030, 0.0, 0.0330], [0.030, 0.0, 0.0296]], dtype=np.float64)
    gx = np.zeros((3, 2, 3), dtype=np.float32)
    gq = np.zeros((3, 2, 4), dtype=np.float32)
    for w in range(3):
        # geom_xpos = p_raw + R_raw @ mesh_pos (here R_raw = I)
        gx[w, 0] = mesh_pos_0.astype(np.float32)
        gq[w, 0] = mesh_quat_0.astype(np.float32)
        gx[w, 1] = (raw_pos_1[w] + mesh_pos_1).astype(np.float32)
        gq[w, 1] = mesh_quat_1.astype(np.float32)
    d.geom_xpos.assign(gx)
    d.geom_xquat.assign(gq)

    bridge.contactfilter(None, d)
    stats = bridge.inspect_contacts(d, managed_only=True)

    # w=0: hovering +0.8 mm within 2.0 mm margin -> detected with dist ≈ +0.0008 m, normal +Z
    assert stats.contacts_per_world[0] > 0
    assert stats.min_dist_m[0] == pytest.approx(0.0008, abs=2.0e-5)
    assert stats.max_penetration_m[0] == pytest.approx(0.0)
    assert stats.mean_normal[0, 2] > 0.99

    # w=1: hovering +3.0 mm outside 2.0 mm margin -> 0 contacts
    assert stats.contacts_per_world[1] == 0

    # w=2: penetrating -0.4 mm -> min_dist ≈ -0.0004 m, max_pen ≈ 0.4 mm, normal +Z
    assert stats.contacts_per_world[2] > 0
    assert stats.min_dist_m[2] == pytest.approx(-0.0004, abs=2.0e-5)
    assert stats.max_penetration_mm[2] == pytest.approx(0.4, abs=0.02)
    assert stats.mean_normal[2, 2] > 0.99

    # Verify includemargin was written as 0.002 m
    n_c = int(d.nacon.numpy()[0])
    assert np.allclose(d.contact.includemargin.numpy()[:n_c], 0.002, atol=1.0e-6)


@_SKIP_NO_WARP
def test_cpu_multi_pair_o1_scratch_unmanaged_preservation_and_from_ids() -> None:
    """Verify multi-pair O(1) shared scratch VRAM, unmanaged contact preservation, and body-frame from_ids."""
    wp.init()
    bv, bt = _make_subdivided_box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0), 3, 3, 3)
    p0 = runout.GpuBvhPart.from_mesh("p0", bv, bt, device="cpu")
    p1 = runout.GpuBvhPart.from_mesh("p1", bv, bt, device="cpu")
    p2 = runout.GpuBvhPart.from_mesh("p2", bv, bt, device="cpu")

    br_one = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p0, part_b=p1)],
        nworld=2,
        part_unit="mm",
        cand_cap_per_world=128,
    )
    br_two = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p0, part_b=p1), ContactPairSpec(0, 2, part_a=p0, part_b=p2)],
        nworld=2,
        part_unit="mm",
        cand_cap_per_world=128,
    )
    # O(1) shared scratch VRAM across multiple pairs
    assert br_one.vram_breakdown_mb()["batch_scratch_mb"] == pytest.approx(
        br_two.vram_breakdown_mb()["batch_scratch_mb"], abs=0.01
    )

    d = _make_mock_mjw_data(nworld=2, ngeom=4, nbody=4, naconmax=256, device="cpu")
    # Pre-seed 1 native unmanaged contact between geom (3, 1) in world 0
    d.nacon.assign(np.array([1], dtype=np.int32))
    g_arr = d.contact.geom.numpy()
    g_arr[0] = [3, 1]
    d.contact.geom.assign(g_arr)
    dist_arr = d.contact.dist.numpy()
    dist_arr[0] = -0.0002
    d.contact.dist.assign(dist_arr)
    fr_arr = d.contact.frame.numpy()
    fr_arr[0] = np.eye(3, dtype=np.float32)
    d.contact.frame.assign(fr_arr)

    # Set poses: pair (0,1) penetrates in world 0; pair (0,2) penetrates in world 1
    gx = np.zeros((2, 4, 3), dtype=np.float32)
    gx[0, 1] = [0.0, 0.0, 0.0195]  # 0.5 mm overlap with box 0
    gx[0, 2] = [0.0, 0.0, 0.100]   # separated
    gx[1, 1] = [0.0, 0.0, 0.100]   # separated
    gx[1, 2] = [0.0, 0.0, 0.0192]  # 0.8 mm overlap with box 0
    d.geom_xpos.assign(gx)

    br_two.contactfilter(None, d)
    st_all = inspect_contacts(d, br_two, managed_only=False)
    st_mgr = br_two.inspect_contacts(d, managed_only=True)

    assert st_all.unmanaged_contacts == 1
    assert st_all.managed_contacts > 0
    assert st_all.total_contacts == st_all.managed_contacts + 1
    assert st_mgr.managed_contacts == st_all.managed_contacts
    assert st_mgr.per_pair[(0, 1)].contacts_per_world[0] > 0
    assert st_mgr.per_pair[(0, 1)].contacts_per_world[1] == 0
    assert st_mgr.per_pair[(0, 2)].contacts_per_world[0] == 0
    assert st_mgr.per_pair[(0, 2)].contacts_per_world[1] > 0
    assert st_mgr.per_pair[(0, 1)].max_penetration_mm[0] == pytest.approx(0.5, abs=0.02)
    assert st_mgr.per_pair[(0, 2)].max_penetration_mm[1] == pytest.approx(0.8, abs=0.02)

    br_two.reset_diagnostics()
    assert br_two.inspect_contacts(d).cand_overflow_total == 0

    # Body-frame from_ids constructor (use_geom_frame defaults to False when body_a/body_b given without mj_model)
    br_body = RunoutMjWarpBridge.from_ids(p0, p1, 0, 1, body_a=0, body_b=1, nworld=1, part_unit="mm")
    assert br_body.use_geom_frame is False
    d2 = _make_mock_mjw_data(nworld=1, ngeom=2, nbody=2, naconmax=64, device="cpu")
    bx = np.zeros((1, 2, 3), dtype=np.float32)
    bx[0, 1] = [0.0, 0.0, 0.0196]  # 0.4 mm overlap via d.xpos!
    d2.xpos.assign(bx)
    br_body.contactfilter(None, d2)
    st_b = br_body.inspect_contacts(d2)
    assert st_b.managed_contacts > 0
    assert st_b.max_penetration_mm[0] == pytest.approx(0.4, abs=0.02)


@_SKIP_NO_WARP
def test_cpu_rotated_3d_pose_recovery_nonwatertight_winding_and_overflow() -> None:
    """Test arbitrary 3D rotated poses + mesh_pos/quat undo, non-watertight winding fallback, slot caps & nacon_overflow."""
    wp.init()
    # 1. Rotated 3D assembly: rotate BOTH base slab and probe box by R_world = R_x(45 deg) * R_z(30 deg)
    #    with non-zero compiled mesh_pos & mesh_quat on both geoms!
    fv, ft = _make_subdivided_box((-20.0, -20.0, 0.0), (20.0, 20.0, 10.0), 4, 4, 2)
    bv, bt = _make_subdivided_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0), 4, 4, 4)
    p_floor = runout.GpuBvhPart.from_mesh("rot_floor", fv, ft, device="cpu")
    p_box = runout.GpuBvhPart.from_mesh("rot_box", bv, bt, device="cpu")

    q_world = _quat_mul_wxyz(_axis_angle_quat_wxyz((1.0, 0.0, 0.0), 45.0), _axis_angle_quat_wxyz((0.0, 0.0, 1.0), 30.0))
    R_world = rm._quat_wxyz_to_mat_f64(q_world)
    p_origin = np.array([0.25, -0.15, 0.40], dtype=np.float64)

    mesh_pos_0 = np.array([0.003, -0.002, 0.005], dtype=np.float64)
    mesh_quat_0 = _axis_angle_quat_wxyz((0.0, 1.0, 1.0), 52.0)
    mesh_pos_1 = np.array([-0.001, 0.002, 0.005], dtype=np.float64)
    mesh_quat_1 = _axis_angle_quat_wxyz((1.0, -1.0, 0.5), 71.0)

    mj_mock = SimpleNamespace(
        ngeom=2,
        geom_type=np.array([7, 7], dtype=np.int32),
        geom_dataid=np.array([0, 1], dtype=np.int32),
        geom_bodyid=np.array([0, 1], dtype=np.int32),
        mesh_pos=np.stack([mesh_pos_0, mesh_pos_1], axis=0),
        mesh_quat=np.stack([mesh_quat_0, mesh_quat_1], axis=0),
    )

    # Box shifted by local +9.4 mm along rotated +Z -> penetrates 10.0 mm floor by exactly 0.6 mm
    p_raw_0 = p_origin
    p_raw_1 = p_origin + R_world @ np.array([0.0, 0.0, 0.0094], dtype=np.float64)
    q_geom_0 = _quat_mul_wxyz(q_world, mesh_quat_0)
    q_geom_1 = _quat_mul_wxyz(q_world, mesh_quat_1)
    p_geom_0 = p_raw_0 + R_world @ mesh_pos_0
    p_geom_1 = p_raw_1 + R_world @ mesh_pos_1

    br = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p_floor, part_b=p_box, max_contacts=8)],
        nworld=1,
        part_unit="mm",
        mj_model=mj_mock,
    )
    d = _make_mock_mjw_data(nworld=1, ngeom=2, nbody=2, naconmax=64, device="cpu")
    d.geom_xpos.assign(np.array([[p_geom_0, p_geom_1]], dtype=np.float32))
    d.geom_xquat.assign(np.array([[q_geom_0, q_geom_1]], dtype=np.float32))
    br.contactfilter(None, d)
    st = br.inspect_contacts(d)
    assert 0 < st.managed_contacts <= 8
    assert st.max_penetration_mm[0] == pytest.approx(0.6, abs=0.02)
    expected_normal = R_world @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert float(np.dot(st.mean_normal[0], expected_normal)) > 0.999

    # 2. Non-watertight mesh (remove 1 triangle on the far bottom face) triggers winding fallback cleanly
    ft_open = np.ascontiguousarray(ft[1:], dtype=np.int32)
    p_open = runout.GpuBvhPart.from_mesh("open_floor", fv, ft_open, device="cpu")
    assert p_open.watertight is False
    br_open = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p_open, part_b=p_box, max_contacts=16)],
        nworld=1,
        part_unit="mm",
    )
    d_open = _make_mock_mjw_data(nworld=1, ngeom=2, nbody=2, naconmax=64, device="cpu")
    gx_o = np.zeros((1, 2, 3), dtype=np.float32)
    gx_o[0, 1] = [0.0, 0.0, 0.0095]  # 0.5 mm penetration into top face of open box
    d_open.geom_xpos.assign(gx_o)
    br_open.contactfilter(None, d_open)
    st_open = br_open.inspect_contacts(d_open)
    assert st_open.managed_contacts > 0
    assert st_open.winding_fallback_total > 0
    assert st_open.max_penetration_mm[0] == pytest.approx(0.5, abs=0.02)

    # 3. Small naconmax triggers nacon_overflow=True cleanly without crashing
    d_tiny = _make_mock_mjw_data(nworld=1, ngeom=2, nbody=2, naconmax=2, device="cpu")
    d_tiny.geom_xpos.assign(gx_o)
    br_open.contactfilter(None, d_tiny)
    st_tiny = br_open.inspect_contacts(d_tiny)
    assert st_tiny.nacon_overflow is True
    assert st_tiny.total_contacts == 2


def test_material_mixing_and_example_mesh_validity() -> None:
    """Verify MuJoCo pair/geom material priority mixing and pure-NumPy example mesh watertightness."""
    mj_geom = SimpleNamespace(
        npair=0,
        geom_margin=np.array([0.001, 0.0005], dtype=np.float64),
        geom_gap=np.array([0.0002, 0.0003], dtype=np.float64),
        geom_priority=np.array([0, 0], dtype=np.int32),
        geom_condim=np.array([3, 4], dtype=np.int32),
        geom_friction=np.array([[0.2, 0.01, 0.001], [0.5, 0.005, 0.002]], dtype=np.float64),
        geom_solref=np.array([[0.01, 1.0], [0.03, 1.0]], dtype=np.float64),
        geom_solimp=np.array([[0.9, 0.95, 0.001, 0.5, 2.0], [0.94, 0.99, 0.001, 0.5, 2.0]], dtype=np.float64),
        geom_adhesion=np.array([0.0, 0.0], dtype=np.float64),
    )
    margin, gap, condim, fric, solref, srf, solimp, adh = rm._resolve_pair_material(
        ContactPairSpec(0, 1), 0, 1, mj_geom, None
    )
    assert margin == pytest.approx(0.0015)
    assert gap == pytest.approx(0.0005)
    assert condim == 4
    assert fric == pytest.approx((0.5, 0.5, 0.01, 0.002, 0.002))
    assert solref == pytest.approx((0.02, 1.0))
    assert solimp == pytest.approx((0.92, 0.97, 0.001, 0.5, 2.0))
    assert srf == (0.0, 0.0)
    assert adh == 0.0

    # Explicit <pair> overrides geom mixing, and ContactPairSpec overrides <pair>
    mj_pair = SimpleNamespace(
        npair=1,
        pair_geom1=np.array([0], dtype=np.int32),
        pair_geom2=np.array([1], dtype=np.int32),
        pair_margin=np.array([0.003], dtype=np.float64),
        pair_gap=np.array([0.0004], dtype=np.float64),
        pair_dim=np.array([6], dtype=np.int32),
        pair_friction=np.array([[0.4, 0.3, 0.02, 0.004, 0.005]], dtype=np.float64),
        pair_solref=np.array([[0.005, 0.9]], dtype=np.float64),
        pair_solreffriction=np.array([[0.008, 1.0]], dtype=np.float64),
        pair_solimp=np.array([[0.91, 0.96, 0.0005, 0.5, 2.0]], dtype=np.float64),
    )
    margin2, gap2, condim2, fric2, solref2, srf2, _, _ = rm._resolve_pair_material(
        ContactPairSpec(0, 1, margin_mm=1.0), 0, 1, mj_pair, None
    )
    assert margin2 == pytest.approx(0.001)  # Spec override wins
    assert gap2 == pytest.approx(0.0004)
    assert condim2 == 6
    assert fric2 == pytest.approx((0.4, 0.3, 0.02, 0.004, 0.005))
    assert solref2 == pytest.approx((0.005, 0.9))
    assert srf2 == pytest.approx((0.008, 1.0))

    # Batched 3D/2D mujoco_warp.Model arrays (nworld_batch=1, npair=1, k) also resolve cleanly
    mjw_pair = SimpleNamespace(
        npair=1,
        pair_geom=np.array([[0, 1]], dtype=np.int32),
        pair_margin=np.array([[0.0025]], dtype=np.float32),
        pair_gap=np.array([[0.0005]], dtype=np.float32),
        pair_dim=np.array([4], dtype=np.int32),
        pair_friction=np.array([[[0.25, 0.25, 0.01, 0.002, 0.002]]], dtype=np.float32),
        pair_solref=np.array([[[0.006, 1.0]]], dtype=np.float32),
        pair_solreffriction=np.array([[[0.0, 0.0]]], dtype=np.float32),
        pair_solimp=np.array([[[0.9, 0.95, 0.001, 0.5, 2.0]]], dtype=np.float32),
    )
    m3, g3, cd3, fr3, sr3, _, _, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, None, mjw_pair)
    assert m3 == pytest.approx(0.0025, abs=1.0e-6)
    assert g3 == pytest.approx(0.0005, abs=1.0e-6)
    assert cd3 == 4
    assert fr3 == pytest.approx((0.25, 0.25, 0.01, 0.002, 0.002), abs=1.0e-6)
    assert sr3 == pytest.approx((0.006, 1.0), abs=1.0e-6)

    # Example CAD generators produce watertight positive-volume meshes
    ex_file = Path(__file__).resolve().parents[1] / "examples" / "mujoco_warp_insertion.py"
    if ex_file.is_file():
        ex_mod = _load_insertion_example_module()
        hv, ht = ex_mod.build_chamfered_housing_mesh(32)
        sv, st = ex_mod.build_chamfered_shaft_mesh(32)
        ph = runout.GpuBvhPart.from_mesh("ex_h", hv, ht, device="numpy")
        ps = runout.GpuBvhPart.from_mesh("ex_s", sv, st, device="numpy")
        assert ph.watertight and ph.signed_volume_mm3 > 0.0
        assert ps.watertight and ps.signed_volume_mm3 > 0.0
        assert ex_mod.Z_STOP_MM > 0.0


@_SKIP_NO_WARP
def test_cpu_geom_xmat_40x_vs_geom_xquat_41x_parity() -> None:
    """Verify mujoco-warp 4.0.0/4.0.1 (geom_xmat-only, no geom_xquat) matches 4.1.0+."""
    wp.init()
    fv, ft = _make_subdivided_box((-20.0, -20.0, 0.0), (20.0, 20.0, 10.0), 4, 4, 2)
    bv, bt = _make_subdivided_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0), 4, 4, 4)
    p_floor = runout.GpuBvhPart.from_mesh("xm_floor", fv, ft, device="cpu")
    p_box = runout.GpuBvhPart.from_mesh("xm_box", bv, bt, device="cpu")

    # 2 worlds:
    #   w=0: exact 90-deg Z rotation with non-zero mesh_pos & exact 90-deg mesh_quat -> < 1e-10 m parity
    #   w=1: arbitrary 3D compound rotation with non-zero mesh_pos & mesh_quat
    q_world_0 = _axis_angle_quat_wxyz((0.0, 0.0, 1.0), 90.0)
    q_world_1 = _quat_mul_wxyz(
        _axis_angle_quat_wxyz((1.0, 0.0, 0.0), 45.0),
        _axis_angle_quat_wxyz((0.0, 0.0, 1.0), 30.0),
    )
    mesh_pos_0 = np.array([0.004, -0.002, 0.005], dtype=np.float64)
    mesh_quat_0 = _axis_angle_quat_wxyz((0.0, 0.0, 1.0), 90.0)
    mesh_pos_1 = np.array([-0.002, 0.003, 0.005], dtype=np.float64)
    mesh_quat_1 = _axis_angle_quat_wxyz((1.0, 0.0, 0.0), 90.0)

    mj_mock = SimpleNamespace(
        ngeom=2,
        geom_type=np.array([7, 7], dtype=np.int32),
        geom_dataid=np.array([0, 1], dtype=np.int32),
        geom_bodyid=np.array([0, 1], dtype=np.int32),
        mesh_pos=np.stack([mesh_pos_0, mesh_pos_1], axis=0),
        mesh_quat=np.stack([mesh_quat_0, mesh_quat_1], axis=0),
    )

    p_orig = np.array([0.25, -0.15, 0.40], dtype=np.float64)
    gx = np.zeros((2, 2, 3), dtype=np.float32)
    gq = np.zeros((2, 2, 4), dtype=np.float32)
    gm = np.zeros((2, 2, 3, 3), dtype=np.float32)

    for w, qw in enumerate((q_world_0, q_world_1)):
        Rw = rm._quat_wxyz_to_mat_f64(qw)
        p_raw_0 = p_orig
        p_raw_1 = p_orig + Rw @ np.array([0.0, 0.0, 0.0094], dtype=np.float64)  # 0.6 mm pen
        qg0 = _quat_mul_wxyz(qw, mesh_quat_0).astype(np.float32)
        qg1 = _quat_mul_wxyz(qw, mesh_quat_1).astype(np.float32)
        gx[w, 0] = (p_raw_0 + Rw @ mesh_pos_0).astype(np.float32)
        gx[w, 1] = (p_raw_1 + Rw @ mesh_pos_1).astype(np.float32)
        gq[w, 0] = qg0
        gq[w, 1] = qg1
        gm[w, 0] = rm._quat_wxyz_to_mat_f64(qg0).astype(np.float32)
        gm[w, 1] = rm._quat_wxyz_to_mat_f64(qg1).astype(np.float32)

    br_quat = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p_floor, part_b=p_box, max_contacts=16)],
        nworld=2,
        part_unit="mm",
        mj_model=mj_mock,
    )
    br_xmat = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p_floor, part_b=p_box, max_contacts=16)],
        nworld=2,
        part_unit="mm",
        mj_model=mj_mock,
    )

    d_quat = _make_mock_mjw_data(nworld=2, ngeom=2, nbody=2, naconmax=128, device="cpu", use_xmat_only=False)
    d_xmat = _make_mock_mjw_data(nworld=2, ngeom=2, nbody=2, naconmax=128, device="cpu", use_xmat_only=True)
    assert hasattr(d_quat, "geom_xquat") and not hasattr(d_quat, "geom_xmat")
    assert hasattr(d_xmat, "geom_xmat") and not hasattr(d_xmat, "geom_xquat")

    d_quat.geom_xpos.assign(gx)
    d_quat.geom_xquat.assign(gq)
    d_xmat.geom_xpos.assign(gx)
    d_xmat.geom_xmat.assign(gm)

    br_quat.contactfilter(None, d_quat)
    br_xmat.contactfilter(None, d_xmat)

    st_q = br_quat.inspect_contacts(d_quat, managed_only=True)
    st_m = br_xmat.inspect_contacts(d_xmat, managed_only=True)

    # Identical contact counts and penetration across both worlds
    assert st_q.managed_contacts > 0
    assert st_m.managed_contacts == st_q.managed_contacts
    assert np.array_equal(st_q.contacts_per_world, st_m.contacts_per_world)
    assert st_m.max_penetration_mm[0] == pytest.approx(0.6, abs=0.02)
    assert st_m.max_penetration_mm[1] == pytest.approx(0.6, abs=0.02)

    # World 0 (exact 90-deg rotations) has < 1e-10 m exact pose & contact parity!
    xf_q = br_quat.xforms_d.numpy()
    xf_m = br_xmat.xforms_d.numpy()
    assert float(np.max(np.abs(xf_q[:16] - xf_m[:16]))) < 1.0e-10
    assert abs(float(st_q.max_penetration_m[0]) - float(st_m.max_penetration_m[0])) < 1.0e-10
    # World 1 (arbitrary 3D float32 mat33 rounding) matches within float32 rotation precision
    assert abs(float(st_q.max_penetration_m[1]) - float(st_m.max_penetration_m[1])) < 1.0e-7
    assert np.allclose(st_q.mean_normal, st_m.mean_normal, atol=1.0e-5)

    # Compare per-contact positions & distances in world 0
    n_c = int(d_quat.nacon.numpy()[0])
    w_q = d_quat.contact.worldid.numpy()[:n_c]
    w_m = d_xmat.contact.worldid.numpy()[:n_c]
    pos_q = d_quat.contact.pos.numpy()[:n_c][w_q == 0]
    pos_m = d_xmat.contact.pos.numpy()[:n_c][w_m == 0]
    dist_q = d_quat.contact.dist.numpy()[:n_c][w_q == 0]
    dist_m = d_xmat.contact.dist.numpy()[:n_c][w_m == 0]
    assert np.max(np.abs(pos_q - pos_m)) < 1.0e-10
    assert np.max(np.abs(dist_q - dist_m)) < 1.0e-10


@_SKIP_NO_WARP
def test_cpu_sleep_double_contactfilter_no_duplicate_contacts() -> None:
    """With sleep enabled, pass 2 appends to d.contact without zeroing nacon; zero duplicates."""
    wp.init()
    bv, bt = _make_subdivided_box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0), 3, 3, 3)
    p0 = runout.GpuBvhPart.from_mesh("sl_a", bv, bt, device="cpu")
    p1 = runout.GpuBvhPart.from_mesh("sl_b", bv, bt, device="cpu")

    br = RunoutMjWarpBridge(
        [ContactPairSpec(0, 1, part_a=p0, part_b=p1, max_contacts=16)],
        nworld=2,
        part_unit="mm",
    )
    m_sleep = SimpleNamespace(opt=SimpleNamespace(enableflags=rm._sleep_enable_bit()))
    d = _make_mock_mjw_data(nworld=2, ngeom=3, nbody=3, naconmax=256, device="cpu")

    gx = np.zeros((2, 3, 3), dtype=np.float32)
    gx[0, 1] = [0.0, 0.0, 0.0195]  # w=0: 0.5 mm penetration
    gx[1, 1] = [0.0, 0.0, 0.100]   # w=1: separated
    d.geom_xpos.assign(gx)

    # Step 1, Pass 1: d.nacon starts with 1 native unmanaged contact (2, 1)
    d.nacon.assign(np.array([1], dtype=np.int32))
    g_arr = d.contact.geom.numpy()
    g_arr[0] = [2, 1]
    d.contact.geom.assign(g_arr)
    t_arr = d.contact.type.numpy()
    t_arr[0] = 1
    d.contact.type.assign(t_arr)

    br.contactfilter(m_sleep, d)
    st_pass1 = br.inspect_contacts(d, managed_only=False)
    assert st_pass1.managed_contacts > 0
    assert st_pass1.unmanaged_contacts == 1
    assert st_pass1.contacts_per_world[1] == 0

    # Step 1, Pass 2 (incremental wake pass): nacon is NOT zeroed!
    br.contactfilter(m_sleep, d)
    st_pass2 = br.inspect_contacts(d, managed_only=False)
    assert st_pass2.managed_contacts == st_pass1.managed_contacts
    assert st_pass2.total_contacts == st_pass1.total_contacts
    assert st_pass2.unmanaged_contacts == 1

    # Step 2, Pass 1 (after collision() zeroes d.nacon): emits fresh contacts cleanly
    d.nacon.zero_()
    br.contactfilter(m_sleep, d)
    st_step2 = br.inspect_contacts(d, managed_only=True)
    assert st_step2.managed_contacts == st_pass1.managed_contacts

    # Step 3, Pass 1 (simulating 4.1.0 eager capture_if where Pass 2 was skipped because woke==0)
    d.nacon.zero_()
    br.contactfilter(m_sleep, d)
    st_step3 = br.inspect_contacts(d, managed_only=True)
    assert st_step3.managed_contacts == st_pass1.managed_contacts


def test_material_solmix_priority_solref_and_from_ids_warning() -> None:
    """Verify geom_solmix weighting, priority direct solref min rule, and from_ids warning."""
    # 1. Equal priority with asymmetric geom_solmix (0.2 vs 1.0 -> mix = 0.2 / 1.2 = 1/6)
    mj_mix = SimpleNamespace(
        npair=0,
        geom_priority=np.array([0, 0], dtype=np.int32),
        geom_condim=np.array([3, 3], dtype=np.int32),
        geom_solmix=np.array([0.2, 1.0], dtype=np.float64),
        geom_friction=np.array([[0.2, 0.01, 0.001], [0.4, 0.005, 0.002]], dtype=np.float64),
        geom_solref=np.array([[0.01, 1.0], [0.07, 1.6]], dtype=np.float64),
        geom_solimp=np.array([[0.80, 0.90, 0.001, 0.5, 2.0], [0.92, 0.96, 0.001, 0.5, 2.0]], dtype=np.float64),
    )
    _, _, _, _, sr, _, si, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, mj_mix, None)
    w = 0.2 / 1.2
    assert sr == pytest.approx((w * 0.01 + (1.0 - w) * 0.07, w * 1.0 + (1.0 - w) * 1.6))
    assert si[0] == pytest.approx(w * 0.80 + (1.0 - w) * 0.92)

    # 2. solmix below MJ_MINVAL fallbacks (0 vs positive -> 0.0; positive vs 0 -> 1.0; 0 vs 0 -> 0.5)
    mj_mix.geom_solmix = np.array([0.0, 1.0], dtype=np.float64)
    _, _, _, _, sr_01, _, _, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, mj_mix, None)
    assert sr_01 == pytest.approx((0.07, 1.6))
    mj_mix.geom_solmix = np.array([1.0, 0.0], dtype=np.float64)
    _, _, _, _, sr_10, _, _, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, mj_mix, None)
    assert sr_10 == pytest.approx((0.01, 1.0))
    mj_mix.geom_solmix = np.array([0.0, 0.0], dtype=np.float64)
    _, _, _, _, sr_00, _, _, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, mj_mix, None)
    assert sr_00 == pytest.approx((0.04, 1.3))

    # 3. Priority path with direct-mode negative solref[0] <= 0 MUST still apply elementwise min!
    mj_prio = SimpleNamespace(
        npair=0,
        geom_priority=np.array([5, 0], dtype=np.int32),  # geom 0 wins priority
        geom_condim=np.array([3, 4], dtype=np.int32),
        geom_solmix=np.array([1.0, 1.0], dtype=np.float64),
        geom_friction=np.array([[0.2, 0.01, 0.001], [0.9, 0.05, 0.005]], dtype=np.float64),
        geom_solref=np.array([[0.02, 1.0], [-1000.0, -50.0]], dtype=np.float64),
        geom_solimp=np.array([[0.85, 0.95, 0.001, 0.5, 2.0], [0.99, 0.99, 0.002, 0.5, 2.0]], dtype=np.float64),
    )
    _, _, cd_p, fr_p, sr_p, _, si_p, _ = rm._resolve_pair_material(ContactPairSpec(0, 1), 0, 1, mj_prio, None)
    assert cd_p == 3
    assert fr_p[0] == pytest.approx(0.2)
    assert si_p[0] == pytest.approx(0.85)
    assert sr_p == pytest.approx((-1000.0, -50.0))  # min(sr1, sr2), NOT winner's (0.02, 1.0)!

    # 4. from_ids with use_geom_frame=True and mj_model=None emits UserWarning
    if wp is not None and runout.warp_available():
        wp.init()
        v0, t0 = _make_subdivided_box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), 2, 2, 2)
        pa = runout.GpuBvhPart.from_mesh("w_a", v0, t0, device="cpu")
        pb = runout.GpuBvhPart.from_mesh("w_b", v0, t0, device="cpu")
        with pytest.warns(UserWarning, match="mesh_pos/mesh_quat"):
            RunoutMjWarpBridge.from_ids(pa, pb, 0, 1, nworld=1)


# =============================================================================
# 2. Gated Full GPU `mujoco_warp` Integration Tests (Run on CUDA + mujoco_warp)
# =============================================================================


@_SKIP_GPU_MJWARP
def test_gpu_concave_uchannel_mm_m_parity_and_reversed_order() -> None:
    """Drop a peg into a concave U-channel on GPU: mm vs m parity AND reversed pair order."""
    import mujoco
    import mujoco_warp as mjw

    uv_mm, ut = _make_concave_uchannel()
    pv_mm, pt = _make_subdivided_box((-5.0, -5.0, 0.0), (5.0, 5.0, 10.0), 4, 4, 4)

    def _simulate(unit: str, reverse_pair: bool) -> tuple[float, int]:
        scale = 1.0e-3 if unit == "mm" else 1.0
        xml_scale = "0.001 0.001 0.001" if unit == "mm" else "1 1 1"
        with tempfile.TemporaryDirectory() as tmp:
            u_stl = Path(tmp) / "u.stl"
            p_stl = Path(tmp) / "p.stl"
            runout.write_binary_stl(u_stl, uv_mm * (1.0 if unit == "mm" else 1.0e-3), ut)
            runout.write_binary_stl(p_stl, pv_mm * (1.0 if unit == "mm" else 1.0e-3), pt)
            xml = f"""<mujoco>
              <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
              <asset>
                <mesh name="u_m" file="{u_stl}" scale="{xml_scale}" inertia="exact"/>
                <mesh name="p_m" file="{p_stl}" scale="{xml_scale}" inertia="exact"/>
              </asset>
              <worldbody>
                <body name="u"><geom name="g_u" type="mesh" mesh="u_m" solref="0.004 1.0" solimp="0.92 0.98 0.0005 0.5 2.0"/></body>
                <body name="p" pos="0 0 0.020"><freejoint/><geom name="g_p" type="mesh" mesh="p_m" density="2700" solref="0.004 1.0" solimp="0.92 0.98 0.0005 0.5 2.0"/></body>
              </worldbody>
            </mujoco>"""
            mjm = mujoco.MjModel.from_xml_string(xml)
            m = mjw.put_model(mjm)
            d = mjw.make_data(mjm, nworld=2, nconmax=32, njmax=128)
            pu = runout.GpuBvhPart.from_mesh("u", uv_mm * (1.0 if unit == "mm" else 1.0e-3), ut, bvh_constructor="sah", device="cuda:0")
            pp = runout.GpuBvhPart.from_mesh("p", pv_mm * (1.0 if unit == "mm" else 1.0e-3), pt, bvh_constructor="sah", device="cuda:0")
            pair = ("g_p", "g_u") if reverse_pair else ("g_u", "g_p")
            br = attach_mujoco_warp(
                mjm, m, parts={"g_u": pu, "g_p": pp}, pairs=[pair], nworld=2, part_unit=unit
            )
            bid_p = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "p"))
            for _ in range(300):
                mjw.step(m, d)
            wp.synchronize()
            z_final_mm = float(d.xpos.numpy()[0, bid_p, 2]) * 1.0e3
            st = inspect_contacts(d, br, managed_only=True)
            assert scale > 0.0
            return z_final_mm, st.managed_contacts

    z_mm, c_mm = _simulate("mm", False)
    z_m, c_m = _simulate("m", False)
    z_rev, c_rev = _simulate("mm", True)

    # Seated inside concave cavity on z = 10.0 mm floor (NOT blocked at top rim z = 30.0 mm!)
    assert abs(z_mm - 10.0) < 0.15
    assert c_mm > 0 and c_m > 0 and c_rev > 0
    assert abs(z_mm - z_m) < 0.05
    assert abs(z_mm - z_rev) < 0.05


@_SKIP_GPU_MJWARP
def test_gpu_native_floor_preservation_and_detach() -> None:
    """Verify native plane floor keeps colliding while managed CAD pair is active, and detach restores."""
    import mujoco
    import mujoco_warp as mjw

    bv, bt = _make_subdivided_box((-10.0, -10.0, 0.0), (10.0, 10.0, 20.0), 3, 3, 3)
    with tempfile.TemporaryDirectory() as tmp:
        b_stl = Path(tmp) / "b.stl"
        runout.write_binary_stl(b_stl, bv, bt)
        xml = f"""<mujoco>
          <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
          <asset><mesh name="bm" file="{b_stl}" scale="0.001 0.001 0.001" inertia="exact"/></asset>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.01"/>
            <body name="b1" pos="0 0 0.005"><freejoint/><geom name="g1" type="mesh" mesh="bm" density="2700"/></body>
            <body name="b2" pos="0 0 0.040"><freejoint/><geom name="g2" type="mesh" mesh="bm" density="2700"/></body>
          </worldbody>
        </mujoco>"""
        mjm = mujoco.MjModel.from_xml_string(xml)
        m = mjw.put_model(mjm)
        d = mjw.make_data(mjm, nworld=2, nconmax=64, njmax=256)
        p1 = runout.GpuBvhPart.from_mesh("p1", bv, bt, bvh_constructor="sah", device="cuda:0")
        p2 = runout.GpuBvhPart.from_mesh("p2", bv, bt, bvh_constructor="sah", device="cuda:0")
        br = attach_mujoco_warp(mjm, m, parts={"g1": p1, "g2": p2}, pairs=[("g1", "g2")], nworld=2, part_unit="mm")

        for _ in range(300):
            mjw.step(m, d)
        wp.synchronize()
        st = inspect_contacts(d, br, managed_only=False)
        assert st.unmanaged_contacts > 0  # Native floor still holds b1!
        assert st.managed_contacts > 0    # Managed CAD contact holds b2 on top of b1!

        bid1 = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "b1"))
        bid2 = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "b2"))
        assert float(d.xpos.numpy()[0, bid1, 2]) > -0.002
        assert float(d.xpos.numpy()[0, bid2, 2]) > 0.018

        br.detach(m)
        assert m.callback.contactfilter is None


@_SKIP_GPU_MJWARP
def test_gpu_positive_margin() -> None:
    """Verify positive margin_mm creates repulsive clearance before geometric touch."""
    import mujoco
    import mujoco_warp as mjw

    bv, bt = _make_subdivided_box((-15.0, -15.0, 0.0), (15.0, 15.0, 10.0), 4, 4, 2)
    with tempfile.TemporaryDirectory() as tmp:
        b_stl = Path(tmp) / "slab.stl"
        runout.write_binary_stl(b_stl, bv, bt)
        xml = f"""<mujoco>
          <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
          <asset><mesh name="sm" file="{b_stl}" scale="0.001 0.001 0.001" inertia="exact"/></asset>
          <worldbody>
            <body name="base"><geom name="g_base" type="mesh" mesh="sm" solref="0.005 1.0"/></body>
            <body name="top" pos="0 0 0.015"><freejoint/><geom name="g_top" type="mesh" mesh="sm" density="2700" solref="0.005 1.0"/></body>
          </worldbody>
        </mujoco>"""
        mjm = mujoco.MjModel.from_xml_string(xml)
        m = mjw.put_model(mjm)
        d = mjw.make_data(mjm, nworld=2, nconmax=32, njmax=128)
        pa = runout.GpuBvhPart.from_mesh("base", bv, bt, bvh_constructor="sah", device="cuda:0")
        pb = runout.GpuBvhPart.from_mesh("top", bv, bt, bvh_constructor="sah", device="cuda:0")
        attach_mujoco_warp(
            mjm,
            m,
            parts={"g_base": pa, "g_top": pb},
            pairs=[ContactPairSpec("g_base", "g_top", margin_mm=2.0)],
            nworld=2,
            part_unit="mm",
        )
        for _ in range(300):
            mjw.step(m, d)
        wp.synchronize()
        bid_top = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "top"))
        z_mm = float(d.xpos.numpy()[0, bid_top, 2]) * 1.0e3
        # Settles near 10.0 + 2.0 = 12.0 mm (hovering 2 mm above base!)
        assert abs(z_mm - 12.0) < 0.35


@_SKIP_GPU_MJWARP
def test_gpu_multi_pair_nonzero_geom_pose_and_cuda_graph() -> None:
    """Verify multi-pair O(1) scratch, off-origin mesh + geom_pos/quat offset, and 64-world CUDA Graph."""
    import mujoco
    import mujoco_warp as mjw

    # Off-origin mesh so MuJoCo compiles non-zero mesh_pos/mesh_quat
    uv, ut = _make_concave_uchannel()
    uv_shifted = uv + np.array([15.0, -7.0, 5.0], dtype=np.float64)
    pv, pt = _make_subdivided_box((-4.0, -4.0, 0.0), (4.0, 4.0, 10.0), 3, 3, 3)

    with tempfile.TemporaryDirectory() as tmp:
        u_stl = Path(tmp) / "u_off.stl"
        p_stl = Path(tmp) / "peg.stl"
        runout.write_binary_stl(u_stl, uv_shifted, ut)
        runout.write_binary_stl(p_stl, pv, pt)
        xml = f"""<mujoco>
          <compiler angle="degree"/>
          <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
          <asset>
            <mesh name="u_m" file="{u_stl}" scale="0.001 0.001 0.001" inertia="exact"/>
            <mesh name="p_m" file="{p_stl}" scale="0.001 0.001 0.001" inertia="exact"/>
          </asset>
          <worldbody>
            <body name="u1" pos="0 0 0"><geom name="gu1" type="mesh" mesh="u_m" pos="-0.015 0.007 -0.005" euler="0 0 0"/></body>
            <body name="p1" pos="0 0 0.016"><freejoint/><geom name="gp1" type="mesh" mesh="p_m" density="2700"/></body>
            <body name="u2" pos="0.1 0 0"><geom name="gu2" type="mesh" mesh="u_m" pos="-0.015 0.007 -0.005" euler="0 0 0"/></body>
            <body name="p2" pos="0.1 0 0.016"><freejoint/><geom name="gp2" type="mesh" mesh="p_m" density="2700"/></body>
          </worldbody>
        </mujoco>"""
        mjm = mujoco.MjModel.from_xml_string(xml)
        m = mjw.put_model(mjm)
        nworld = 64
        d = mjw.make_data(mjm, nworld=nworld, nconmax=64, njmax=256)
        pu = runout.GpuBvhPart.from_mesh("u", uv_shifted, ut, bvh_constructor="sah", device="cuda:0")
        pp = runout.GpuBvhPart.from_mesh("p", pv, pt, bvh_constructor="sah", device="cuda:0")

        br = attach_mujoco_warp(
            mjm,
            m,
            parts={"gu1": pu, "gp1": pp, "gu2": pu, "gp2": pp},
            pairs=[ContactPairSpec("gu1", "gp1"), ContactPairSpec("gu2", "gp2")],
            nworld=nworld,
            part_unit="mm",
        )
        mjw.forward(m, d)
        for _ in range(2):
            mjw.step(m, d)
        wp.synchronize()

        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
        graph = cap.graph
        for _ in range(200):
            wp.capture_launch(graph)
        wp.synchronize()

        st = inspect_contacts(d, br, managed_only=True)
        assert st.cand_overflow_total == 0
        assert st.per_pair[("gu1", "gp1")].total_contacts > 0
        assert st.per_pair[("gu2", "gp2")].total_contacts > 0

        bid_p1 = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "p1"))
        bid_p2 = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "p2"))
        z1_mm = float(np.median(d.xpos.numpy()[:, bid_p1, 2])) * 1.0e3
        z2_mm = float(np.median(d.xpos.numpy()[:, bid_p2, 2])) * 1.0e3
        assert abs(z1_mm - 10.0) < 0.2
        assert abs(z2_mm - 10.0) < 0.2


@_SKIP_GPU_MJWARP
def test_gpu_from_ids_and_example_smoke() -> None:
    """Verify RunoutMjWarpBridge.from_ids on GPU + runnable insertion example."""
    import mujoco
    import mujoco_warp as mjw

    run_insertion_demo = _load_insertion_example_module().run_insertion_demo

    bv, bt = _make_subdivided_box((-10.0, -10.0, 0.0), (10.0, 10.0, 10.0), 3, 3, 3)
    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "b.stl"
        runout.write_binary_stl(stl, bv, bt)
        xml = f"""<mujoco>
          <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
          <asset><mesh name="bm" file="{stl}" scale="0.001 0.001 0.001" inertia="exact"/></asset>
          <worldbody>
            <body name="a"><geom name="ga" type="mesh" mesh="bm"/></body>
            <body name="b" pos="0 0 0.014"><freejoint/><geom name="gb" type="mesh" mesh="bm" density="2700"/></body>
          </worldbody>
        </mujoco>"""
        mjm = mujoco.MjModel.from_xml_string(xml)
        m = mjw.put_model(mjm)
        d = mjw.make_data(mjm, nworld=2, nconmax=32, njmax=128)
        pa = runout.GpuBvhPart.from_mesh("a", bv, bt, bvh_constructor="sah", device="cuda:0")
        pb = runout.GpuBvhPart.from_mesh("b", bv, bt, bvh_constructor="sah", device="cuda:0")
        ga = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ga"))
        gb = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "gb"))
        br = RunoutMjWarpBridge.from_ids(pa, pb, ga, gb, nworld=2, mj_model=mjm, mjw_model=m)
        br.attach(m)
        for _ in range(200):
            mjw.step(m, d)
        wp.synchronize()
        assert br.inspect_contacts(d).managed_contacts > 0

    res = run_insertion_demo(nworld=8, steps=1200)
    assert res["status"] == "ok"
    assert res["n_seated"] == 8
    assert res["cand_overflow_total"] == 0


# =============================================================================
# Real PyPI mujoco_warp End-to-End Tests (CPU or CUDA — no CUDA required!)
# =============================================================================


@_SKIP_CPU_MJWARP
def test_real_mjwarp_box_on_box_contact_and_pose_layout() -> None:
    """Real mjw.step() 2-world box-on-box contact parity on both 4.0.x (geom_xmat) and 4.1.0+ (geom_xquat)."""
    import mujoco
    import mujoco_warp as mjw

    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    bv, bt = _make_subdivided_box((-10.0, -10.0, 0.0), (10.0, 10.0, 10.0), 4, 4, 4)

    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "box.stl"
        runout.write_binary_stl(stl, bv, bt)
        xml = f"""<mujoco>
          <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
          <asset><mesh name="bm" file="{stl}" scale="0.001 0.001 0.001" inertia="exact"/></asset>
          <worldbody>
            <body name="a"><geom name="ga" type="mesh" mesh="bm"/></body>
            <body name="b" pos="0.002 0.001 0.0105"><freejoint/><geom name="gb" type="mesh" mesh="bm" density="2700"/></body>
          </worldbody>
        </mujoco>"""
        mjm = mujoco.MjModel.from_xml_string(xml)
        m = mjw.put_model(mjm)
        nworld = 2
        d = mjw.make_data(mjm, nworld=nworld, nconmax=64, njmax=256)
        assert hasattr(d, "geom_xquat") or hasattr(d, "geom_xmat")

        pa = runout.GpuBvhPart.from_mesh("a", bv, bt, bvh_constructor="sah", device=dev)
        pb = runout.GpuBvhPart.from_mesh("b", bv, bt, bvh_constructor="sah", device=dev)
        br = attach_mujoco_warp(
            mjm,
            m,
            parts={"ga": pa, "gb": pb},
            pairs=[ContactPairSpec("ga", "gb")],
            nworld=nworld,
            part_unit="mm",
        )
        for _ in range(200):
            mjw.step(m, d)
        wp.synchronize()

        st = inspect_contacts(d, br, managed_only=True)
        assert st.managed_contacts > 0
        assert st.cand_overflow_total == 0
        bid_b = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "b"))
        z_mm = np.asarray(d.xpos.numpy()[:, bid_b, 2], dtype=np.float64) * 1.0e3
        assert np.all(np.isfinite(z_mm))
        assert np.all(np.abs(z_mm - 10.0) < 0.35), f"Unexpected resting z_mm={z_mm}"


@_SKIP_CPU_MJWARP
@pytest.mark.parametrize("suppress_native_pairs", [True, False])
def test_real_mjwarp_sleep_dedup_suppress_true_and_false(suppress_native_pairs: bool) -> None:
    """Real mjw.step() with sleep ON must emit exact runout contacts on pass 1 and 0 duplicates on pass 2."""
    import mujoco
    import mujoco_warp as mjw

    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    bv, bt = _make_subdivided_box((-10.0, -10.0, 0.0), (10.0, 10.0, 10.0), 4, 4, 4)

    def _run_scene(
        sleep_enabled: bool,
        *,
        force_graph_conditional_off: bool = False,
    ) -> tuple[list[tuple[int, list[int], list[int], int]], int]:
        with tempfile.TemporaryDirectory() as tmp:
            stl = Path(tmp) / "box.stl"
            runout.write_binary_stl(stl, bv, bt)
            flag = '<flag sleep="enable"/>' if sleep_enabled else ""
            xml = f"""<mujoco>
              <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast">{flag}</option>
              <asset><mesh name="bm" file="{stl}" scale="0.001 0.001 0.001" inertia="exact"/></asset>
              <worldbody>
                <geom name="floor" type="plane" size="1 1 0.1" pos="0 0 -0.05"/>
                <body name="a"><geom name="ga" type="mesh" mesh="bm"/></body>
                <body name="b" pos="0.002 0.001 0.0105"><freejoint/><geom name="gb" type="mesh" mesh="bm" density="2700"/></body>
                <body name="s" pos="0.1 0 0"><freejoint/><geom name="gs" type="sphere" size="0.01"/></body>
              </worldbody>
            </mujoco>"""
            mjm = mujoco.MjModel.from_xml_string(xml)
            m = mjw.put_model(mjm)
            if force_graph_conditional_off and hasattr(m.opt, "graph_conditional"):
                m.opt.graph_conditional = False
            nworld = 2
            d = mjw.make_data(mjm, nworld=nworld, nconmax=64, njmax=256)
            pa = runout.GpuBvhPart.from_mesh("a", bv, bt, bvh_constructor="sah", device=dev)
            pb = runout.GpuBvhPart.from_mesh("b", bv, bt, bvh_constructor="sah", device=dev)
            ga = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ga"))
            gb = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "gb"))
            br = RunoutMjWarpBridge.from_ids(
                pa,
                pb,
                ga,
                gb,
                nworld=nworld,
                mj_model=mjm,
                mjw_model=m,
                suppress_native_pairs=suppress_native_pairs,
            )
            br.attach(m)

            # Instrument callback invocation count per step to verify pass 2 actually executes
            inner_cb = m.callback.contactfilter
            step_calls = [0]

            def _counting_cb(m_: Any, d_: Any) -> None:
                step_calls[0] += 1
                inner_cb(m_, d_)

            m.callback.contactfilter = _counting_cb

            samples: list[tuple[int, list[int], list[int], int]] = []
            pass2_steps = 0
            sample_steps = {10, 20, 50, 100, 150}
            for step in range(151):
                step_calls[0] = 0
                mjw.step(m, d)
                if step_calls[0] >= 2:
                    pass2_steps += 1
                if step in sample_steps:
                    wp.synchronize()
                    na = min(int(d.nacon.numpy()[0]), int(d.naconmax))
                    geom = d.contact.geom.numpy()[:na]
                    wid = d.contact.worldid.numpy()[:na]
                    pos = d.contact.pos.numpy()[:na]
                    gcid = d.contact.geomcollisionid.numpy()[:na]
                    pair_mask = ((geom[:, 0] == ga) & (geom[:, 1] == gb)) | (
                        (geom[:, 0] == gb) & (geom[:, 1] == ga)
                    )
                    runout_mask = (
                        pair_mask
                        & (gcid >= rm._RUNOUT_GEOMCOLLISIONID_BASE)
                        & (gcid < rm._RUNOUT_GEOMCOLLISIONID_LIMIT)
                    )
                    native_mask = pair_mask & (~runout_mask)
                    rn_per_w = [int(np.sum(runout_mask & (wid == w))) for w in range(nworld)]
                    nat_per_w = [int(np.sum(native_mask & (wid == w))) for w in range(nworld)]
                    dups = 0
                    for w in range(nworld):
                        pw = np.round(pos[runout_mask & (wid == w)], 9)
                        dups += len(pw) - len({tuple(row) for row in pw})
                    samples.append((step, rn_per_w, nat_per_w, dups))
            return samples, pass2_steps

    # Probe whether this mujoco-warp version exposes opt.graph_conditional (4.1.0+)
    probe_m = mjw.put_model(
        mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>')
    )
    has_gc = hasattr(probe_m.opt, "graph_conditional")
    gc_modes = (False, True) if has_gc else (False,)

    off_samples, _ = _run_scene(sleep_enabled=False)
    for force_gc_off in gc_modes:
        on_samples, pass2_steps = _run_scene(
            sleep_enabled=True,
            force_graph_conditional_off=force_gc_off,
        )
        assert len(off_samples) == len(on_samples)
        if force_gc_off or not has_gc:
            assert pass2_steps > 0, (
                f"Expected sleep pass-2 collision callback to run (has_gc={has_gc}, force_gc_off={force_gc_off})"
            )

        for (st_off, rn_off, nat_off, dup_off), (st_on, rn_on, nat_on, dup_on) in zip(off_samples, on_samples):
            assert st_off == st_on
            assert dup_off == 0
            assert dup_on == 0, f"Duplicate runout contacts with sleep ON at step {st_on}: {rn_on}"
            # Zero dropped runout contacts on pass 1 and zero duplicates on pass 2!
            assert all(c > 0 for c in rn_on), f"Dropped runout contacts at step {st_on}: {rn_on}"
            assert rn_on == rn_off, f"Runout count mismatch sleep ON vs OFF at step {st_on}: {rn_on} vs {rn_off}"
            if suppress_native_pairs:
                assert nat_off == [0, 0] and nat_on == [0, 0]
            else:
                # Native contacts are still present while awake (at early steps)
                if st_on <= 20:
                    assert all(c > 0 for c in nat_on), f"Expected native contacts at step {st_on}: {nat_on}"


@_SKIP_CPU_MJWARP
def test_real_mjwarp_material_mixing_parity() -> None:
    """Real mjw.forward() material mixing (solref/solimp/friction) matches native d.contact on 4.0.x & 4.1.0+."""
    import mujoco
    import mujoco_warp as mjw

    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    bv, bt = _make_subdivided_box((-10.0, -10.0, 0.0), (10.0, 10.0, 10.0), 3, 3, 3)

    probe = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>'
    )
    has_solmix = hasattr(probe, "geom_solmix")

    cases: list[tuple[str, str, str]] = [
        (
            "prio_A_gt_B_A_direct",
            'priority="1" solref="-2000 -40" solimp="0.8 0.9 0.001 0.5 2" friction="0.3 0.01 0.001"',
            'priority="0" solref="0.05 0.5" solimp="0.95 0.99 0.002 0.5 2" friction="0.7 0.02 0.002"',
        ),
        (
            "prio_A_gt_B_B_direct",
            'priority="1" solref="0.02 1" solimp="0.8 0.9 0.001 0.5 2" friction="0.3 0.01 0.001"',
            'priority="0" solref="-3000 -50" solimp="0.95 0.99 0.002 0.5 2" friction="0.7 0.02 0.002"',
        ),
        (
            "equal_prio_mixed_direct",
            'solref="0.02 1" solimp="0.85 0.95 0.001 0.5 2"',
            'solref="-3000 -50" solimp="0.95 0.99 0.002 0.5 2"',
        ),
    ]
    if has_solmix:
        cases.append(
            (
                "equal_prio_solmix_0p2_vs_1",
                'solmix="0.2" solref="0.02 1" solimp="0.8 0.9 0.001 0.5 2"',
                'solmix="1" solref="0.05 0.5" solimp="0.95 0.99 0.002 0.5 2"',
            )
        )

    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "box.stl"
        runout.write_binary_stl(stl, bv, bt)
        pa = runout.GpuBvhPart.from_mesh("a", bv, bt, bvh_constructor="sah", device=dev)
        pb = runout.GpuBvhPart.from_mesh("b", bv, bt, bvh_constructor="sah", device=dev)

        for label, attrs_a, attrs_b in cases:
            xml = f"""<mujoco>
              <option timestep="0.001" gravity="0 0 -9.81"/>
              <asset><mesh name="bm" file="{stl}" scale="0.001 0.001 0.001"/></asset>
              <worldbody>
                <body name="a"><geom name="ga" type="mesh" mesh="bm" {attrs_a}/></body>
                <body name="b" pos="0.002 0.001 0.0099"><freejoint/><geom name="gb" type="mesh" mesh="bm" {attrs_b}/></body>
              </worldbody>
            </mujoco>"""
            mjm = mujoco.MjModel.from_xml_string(xml)

            # Native MuJoCo Warp reference
            m_nat = mjw.put_model(mjm)
            d_nat = mjw.make_data(mjm, nworld=1, nconmax=64, njmax=256)
            mjw.forward(m_nat, d_nat)
            wp.synchronize()
            assert int(d_nat.nacon.numpy()[0]) > 0, f"Native produced 0 contacts for {label}"
            nat_sr = np.asarray(d_nat.contact.solref.numpy()[0], dtype=np.float64)
            nat_si = np.asarray(d_nat.contact.solimp.numpy()[0], dtype=np.float64)
            nat_fr = np.asarray(d_nat.contact.friction.numpy()[0], dtype=np.float64)

            # Runout bridge
            m_rn = mjw.put_model(mjm)
            d_rn = mjw.make_data(mjm, nworld=1, nconmax=64, njmax=256)
            br = RunoutMjWarpBridge.from_ids(pa, pb, 0, 1, nworld=1, mj_model=mjm, mjw_model=m_rn)
            br.attach(m_rn)
            mjw.forward(m_rn, d_rn)
            wp.synchronize()
            assert int(d_rn.nacon.numpy()[0]) > 0, f"Runout produced 0 contacts for {label}"
            rn_sr = np.asarray(d_rn.contact.solref.numpy()[0], dtype=np.float64)
            rn_si = np.asarray(d_rn.contact.solimp.numpy()[0], dtype=np.float64)
            rn_fr = np.asarray(d_rn.contact.friction.numpy()[0], dtype=np.float64)

            np.testing.assert_allclose(rn_sr, nat_sr, rtol=1.0e-5, atol=1.0e-5, err_msg=f"solref mismatch in {label}")
            np.testing.assert_allclose(rn_si, nat_si, rtol=1.0e-5, atol=1.0e-5, err_msg=f"solimp mismatch in {label}")
            np.testing.assert_allclose(rn_fr, nat_fr, rtol=1.0e-5, atol=1.0e-5, err_msg=f"friction mismatch in {label}")


@_SKIP_CPU_MJWARP
def test_real_mjwarp_insertion_example_cpu_smoke() -> None:
    """Short CPU smoke of examples/mujoco_warp_insertion.py: 0 NaN and smooth bore descent."""
    run_insertion_demo = _load_insertion_example_module().run_insertion_demo

    res = run_insertion_demo(nworld=2, steps=250, allow_cpu=True)
    assert res["status"] == "ok"
    assert res["nworld"] == 2
    assert res["cand_overflow_total"] == 0
    assert math.isfinite(res["median_z_err_um"])
    assert math.isfinite(res["max_z_err_um"])
    assert math.isfinite(res["median_max_pen_um"])
    # Shaft starts above z=50.8 mm (z_err >= 38,800 um) and native convex hull jams at z=50.0 mm
    # (z_err = 38,000 um). With exact CAD contact it smoothly enters the bore (< 47 mm -> z_err < 35,000 um).
    assert res["median_z_err_um"] < 35_000.0, f"Shaft did not descend into concave bore: {res}"
    assert res["median_max_pen_um"] < 250.0, f"Excessive penetration during descent: {res}"
