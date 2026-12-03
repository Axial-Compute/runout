"""Permanent regression tests for CLI, mesh I/O, MuJoCo bridge, and packaging invariants."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import runout.cli as cli_mod
import runout.mujoco as rm
from runout import GpuBvhPart
from runout.cli import main
from runout.mesh_io import export_overlap_stl, load_stl, overlap_mesh_fp64, write_binary_stl
from runout.runtime import warp_available
from runout.types import PRECISION_PRESETS, PairDistanceResult

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEVICES = ["cpu", "numpy"] if warp_available() else ["numpy"]
_HAS_MANIFOLD3D = importlib.util.find_spec("manifold3d") is not None


def _manifold3d_available() -> bool:
    if "manifold3d" in sys.modules:
        return sys.modules["manifold3d"] is not None
    try:
        return importlib.util.find_spec("manifold3d") is not None
    except (ImportError, ValueError):
        return False


def _box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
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


def _cylinder_mesh(
    cx: float,
    cy: float,
    radius: float,
    z0: float,
    z1: float,
    n_seg: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    v_bot = np.column_stack([cx + radius * ca, cy + radius * sa, np.full(n_seg, z0)])
    v_top = np.column_stack([cx + radius * ca, cy + radius * sa, np.full(n_seg, z1)])
    centers = np.array([[cx, cy, z0], [cx, cy, z1]], dtype=np.float64)
    verts = np.ascontiguousarray(np.vstack([v_bot, v_top, centers]), dtype=np.float64)
    cb, ct = 2 * n_seg, 2 * n_seg + 1
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((i, j, n_seg + j))
        tris.append((i, n_seg + j, n_seg + i))
        tris.append((cb, j, i))
        tris.append((ct, n_seg + i, n_seg + j))
    return verts, np.array(tris, dtype=np.int32)


def _ascii_stl_lines(verts: np.ndarray, tris: np.ndarray, solid_name: str = "box") -> list[str]:
    lines = [f"solid {solid_name}"]
    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        n = np.cross(v1 - v0, v2 - v0)
        ln = float(np.linalg.norm(n))
        if ln > 0.0:
            n = n / ln
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.10e} {v0[1]:.10e} {v0[2]:.10e}")
        lines.append(f"      vertex {v1[0]:.10e} {v1[1]:.10e} {v1[2]:.10e}")
        lines.append(f"      vertex {v2[0]:.10e} {v2[1]:.10e} {v2[2]:.10e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}")
    return lines


def _parse_json(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return parsed


# =============================================================================
# overlap_mesh_fp64 + CLI pair/check/verify non-manifold safety
# =============================================================================


@pytest.mark.skipif(not _HAS_MANIFOLD3D, reason="manifold3d not installed")
def test_overlap_mesh_fp64_rejects_nonmanifold_and_handles_inverted(tmp_path: Path) -> None:
    if not _manifold3d_available():
        pytest.skip("manifold3d blocked in current run")

    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _box_mesh((9.0, 0.0, 0.0), (19.0, 10.0, 10.0))
    pa = GpuBvhPart.from_mesh("box_a", va, ta, device="numpy")

    # 1. Open shell (1 face = 2 tris removed)
    p_open = GpuBvhPart.from_mesh("open_b", vb, tb[:-2], device="numpy")
    assert p_open.watertight is False
    with pytest.raises(ValueError, match="non-manifold/open mesh"):
        overlap_mesh_fp64(pa, p_open)

    # 2. Single flipped triangle
    tb_flip = tb.copy()
    tb_flip[0] = tb_flip[0, [0, 2, 1]]
    p_flip = GpuBvhPart.from_mesh("flip_b", vb, tb_flip, device="numpy")
    with pytest.raises(ValueError, match="non-manifold/open mesh"):
        overlap_mesh_fp64(pa, p_flip)

    # 3. Valid box + far stray open triangle patch
    vb_stray = np.vstack([vb, [[50.0, 0.0, 0.0], [51.0, 0.0, 0.0], [50.0, 1.0, 0.0]]])
    tb_stray = np.vstack([tb, [[8, 9, 10]]])
    p_stray = GpuBvhPart.from_mesh("stray_b", vb_stray, tb_stray, device="numpy")
    with pytest.raises(ValueError, match="non-manifold/open mesh"):
        overlap_mesh_fp64(pa, p_stray)

    # 4. Negative-volume closed solid (ensure_outward=False) is outward-oriented cleanly!
    tb_inv = np.ascontiguousarray(tb[:, [0, 2, 1]], dtype=np.int32)
    p_inv = GpuBvhPart.from_mesh("inv_b", vb, tb_inv, ensure_outward=False, device="numpy")
    assert p_inv.watertight is True
    assert p_inv.signed_volume_mm3 < 0.0
    v_cl, t_cl, vol_cl = overlap_mesh_fp64(pa, p_inv)
    assert vol_cl == pytest.approx(100.0, rel=1.0e-5)
    assert v_cl.dtype == np.float64 and t_cl.shape[0] >= 12

    # 5. Sub-micron FP64 precision at 10,000 mm offset (10x10x0.002 mm = 0.2 mm^3)
    v_big_a, t_big_a = _box_mesh((10000.0, 0.0, 0.0), (10010.0, 10.0, 10.0))
    v_big_b, t_big_b = _box_mesh((10009.998, 0.0, 0.0), (10020.0, 10.0, 10.0))
    p_big_a = GpuBvhPart.from_mesh("big_a", v_big_a, t_big_a, device="numpy")
    p_big_b = GpuBvhPart.from_mesh("big_b", v_big_b, t_big_b, device="numpy")
    v_hi, t_hi, vol_hi = overlap_mesh_fp64(p_big_a, p_big_b)
    assert vol_hi == pytest.approx(0.2, rel=1.0e-5)
    assert float(v_hi[:, 0].min()) == pytest.approx(10009.998, abs=1.0e-6)
    assert float(v_hi[:, 0].max()) == pytest.approx(10010.000, abs=1.0e-6)

    # export_overlap_stl also raises on non-manifold mesh instead of writing empty/silent pass
    with pytest.raises(ValueError, match="non-manifold/open mesh"):
        export_overlap_stl(pa, p_open, tmp_path / "open_clash.stl")


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_pair_check_verify_never_false_pass_nonmanifold(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    fa = write_binary_stl(tmp_path / "box_a.stl", va, ta)

    # Slightly narrower in Y/Z so penetrating vertices at x=9 lie strictly inside box_a (exact 1.0 mm pen)
    vb_1mm, tb = _box_mesh((9.0, 1.0, 1.0), (19.0, 9.0, 9.0))
    vb_inside, _ = _box_mesh((2.0, 2.0, 2.0), (8.0, 8.0, 8.0))
    tb_flip = tb.copy()
    tb_flip[0] = tb_flip[0, [0, 2, 1]]
    vb_stray = np.vstack([vb_1mm, [[50.0, 0.0, 0.0], [51.0, 0.0, 0.0], [50.0, 1.0, 0.0]]])
    tb_stray = np.vstack([tb, [[8, 9, 10]]])

    # Remove the far +X face (indices 8, 9) so the penetrating -X face stays intact for depth=1.0 mm
    tb_open = np.vstack([tb[:8], tb[10:]])

    defects = {
        "open_1mm": (vb_1mm, tb_open),
        "open_inside": (vb_inside, tb_open),
        "flipped_tri": (vb_1mm, tb_flip),
        "stray_patch": (vb_stray, tb_stray),
    }

    for label, (vd, td) in defects.items():
        fb = write_binary_stl(tmp_path / f"{label}.stl", vd, td)

        # pair MUST FAIL (rc == 1), NEVER return exit 0, and emit overlap_mm3: null
        rc_p = main(["pair", str(fa), str(fb), "--device", device, "--json"])
        assert rc_p == 1, f"fail-closed regression in pair for {label}"
        dp = _parse_json(capsys.readouterr().out)
        assert dp["passed"] is False
        assert dp["is_penetrating"] is True
        assert dp["signed_clearance_mm"] < -0.5
        assert dp["overlap_mm3"] is None

        # check MUST FAIL (rc == 1) and emit overlap_mm3: null for non-watertight penetrating pair
        rc_c = main(["check", str(fa), str(fb), "--device", device, "--json"])
        assert rc_c == 1, f"fail-closed regression in check for {label}"
        dc = _parse_json(capsys.readouterr().out)
        assert dc["passed"] is False
        assert dc["min_clearance_mm"] < -0.5
        assert dc["pairs"][0]["passed"] is False
        assert dc["pairs"][0]["overlap_mm3"] is None
        assert dc["max_overlap_mm3"] is None

    # Strict-crossing-only open shell (0 vertices inside box_a, walls slice 1 mm through interior) must ALSO FAIL (rc == 1)
    vb_cross, tb_cross = _box_mesh((9.0, 1.0, -2.0), (19.0, 9.0, 12.0))
    fb_cross = write_binary_stl(tmp_path / "open_cross.stl", vb_cross, tb_cross[:-2])
    rc_cx = main(["check", str(fa), str(fb_cross), "--device", device, "--json"])
    assert rc_cx == 1
    dcx = _parse_json(capsys.readouterr().out)
    assert dcx["passed"] is False
    assert dcx["pairs"][0]["overlap_mm3"] is None

    # verify static gate MUST FAIL on open shell penetrating box
    ver_path = tmp_path / "verify_open.json"
    ver_path.write_text(
        json.dumps(
            {
                "name": "open_shell_gate",
                "parts": [str(fa), str(tmp_path / "open_1mm.stl")],
                "gates": [{"name": "static_open", "type": "static"}],
            }
        ),
        encoding="utf-8",
    )
    rc_v = main(["verify", str(ver_path), "--device", device, "--json"])
    assert rc_v == 1
    dv = _parse_json(capsys.readouterr().out)
    assert dv["passed"] is False
    assert dv["gates"][0]["passed"] is False

    # pair --export-clash on penetrating open shell:
    # without manifold3d -> exit 2 with runout[boolean] hint
    # with manifold3d -> exit 1 (skip non-manifold pair cleanly, preserve JSON report, no STL written)
    open_clash_path = tmp_path / "open_clash.stl"
    rc_exp = main(
        [
            "pair", str(fa), str(tmp_path / "open_1mm.stl"),
            "--export-clash", str(open_clash_path),
            "--device", device,
            "--json",
        ]
    )
    cap_exp = capsys.readouterr()
    if _manifold3d_available():
        assert rc_exp == 1
        d_exp = _parse_json(cap_exp.out)
        assert d_exp["passed"] is False
        assert d_exp["clash_export"] is not None
        assert d_exp["clash_export"]["path"] is None
        assert d_exp["clash_export"]["n_pairs"] == 0
        assert len(d_exp["clash_export"]["skipped"]) == 1
        assert not open_clash_path.exists()
    else:
        assert rc_exp == 2
        assert "Error:" in cap_exp.err

    # Simulated NaN overlap from boolean failure on watertight parts MUST still FAIL with overlap_mm3=None
    fb_wt = write_binary_stl(tmp_path / "wt_1mm.stl", vb_1mm, tb)
    orig_pdg = cli_mod.pair_distance_gpu

    def _nan_overlap_pdg(*args: Any, **kwargs: Any) -> PairDistanceResult:
        r = orig_pdg(*args, **kwargs)
        return PairDistanceResult(
            min_distance_mm=r.min_distance_mm,
            max_penetration_mm=r.max_penetration_mm,
            signed_clearance_mm=r.signed_clearance_mm,
            lower_bound_mm=r.lower_bound_mm,
            upper_bound_mm=r.upper_bound_mm,
            n_bvh_active_tris=r.n_bvh_active_tris,
            wall_ms=r.wall_ms,
            has_strict_crossing=r.has_strict_crossing,
            overlap_mm3=float("nan"),
        )

    monkeypatch.setattr(cli_mod, "pair_distance_gpu", _nan_overlap_pdg)
    rc_nan = main(["pair", str(fa), str(fb_wt), "--device", device, "--json"])
    assert rc_nan == 1
    d_nan = _parse_json(capsys.readouterr().out)
    assert d_nan["passed"] is False
    assert d_nan["signed_clearance_mm"] < -0.9
    assert d_nan["overlap_mm3"] is None


# =============================================================================
# runout.mujoco surface fixes
# =============================================================================


@pytest.mark.skipif(not warp_available(), reason="Warp unavailable")
def test_mujoco_xmat_sleep_and_warning() -> None:
    import warp as wp

    wp.init()
    va, ta = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    vb, tb = _box_mesh((-6.0, -6.0, -10.0), (6.0, 6.0, 10.0))
    pa = GpuBvhPart.from_mesh("mj_a", va, ta, device="cpu")
    pb = GpuBvhPart.from_mesh("mj_b", vb, tb, device="cpu")

    # warning when use_geom_frame=True and mj_model is None; no warning with body_a/body_b
    with pytest.warns(UserWarning, match="mesh_pos/mesh_quat"):
        br_warn = rm.RunoutMjWarpBridge.from_ids(pa, pb, 0, 1, nworld=1)
    assert br_warn.use_geom_frame is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        br_body = rm.RunoutMjWarpBridge.from_ids(pa, pb, 0, 1, body_a=0, body_b=1, nworld=1)
    assert br_body.use_geom_frame is False
    assert not any(issubclass(w.category, UserWarning) for w in caught)

    # Missing both geom_xquat and geom_xmat raises clear AttributeError
    d_bad = SimpleNamespace(
        nworld=1,
        naconmax=16,
        nacon=wp.zeros(1, dtype=wp.int32, device="cpu"),
        geom_xpos=wp.zeros((1, 2), dtype=wp.vec3f, device="cpu"),
        contact=SimpleNamespace(),
    )
    with pytest.raises(AttributeError, match="geom_xmat"):
        br_warn.contactfilter(None, d_bad)

    # combined: geom_xmat-only (4.0.1 layout) WITH sleep enabled!
    _vec5 = rm._vec5
    naconmax = 128
    contact = SimpleNamespace(
        dist=wp.zeros(naconmax, dtype=wp.float32, device="cpu"),
        pos=wp.zeros(naconmax, dtype=wp.vec3f, device="cpu"),
        frame=wp.zeros(naconmax, dtype=wp.mat33f, device="cpu"),
        includemargin=wp.zeros(naconmax, dtype=wp.float32, device="cpu"),
        friction=wp.zeros(naconmax, dtype=_vec5, device="cpu"),
        solref=wp.zeros(naconmax, dtype=wp.vec2f, device="cpu"),
        solreffriction=wp.zeros(naconmax, dtype=wp.vec2f, device="cpu"),
        solimp=wp.zeros(naconmax, dtype=_vec5, device="cpu"),
        dim=wp.zeros(naconmax, dtype=wp.int32, device="cpu"),
        geom=wp.zeros(naconmax, dtype=wp.vec2i, device="cpu"),
        efc_address=wp.full((naconmax, 6), -1, dtype=wp.int32, device="cpu"),
        worldid=wp.zeros(naconmax, dtype=wp.int32, device="cpu"),
        type=wp.zeros(naconmax, dtype=wp.int32, device="cpu"),
        geomcollisionid=wp.zeros(naconmax, dtype=wp.int32, device="cpu"),
        adhesion=wp.zeros(naconmax, dtype=wp.float32, device="cpu"),
    )
    d_401 = SimpleNamespace(
        nworld=1,
        naconmax=naconmax,
        nacon=wp.zeros(1, dtype=wp.int32, device="cpu"),
        geom_xpos=wp.array(np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.019]]], dtype=np.float32), dtype=wp.vec3f, device="cpu"),
        geom_xmat=wp.array(np.tile(np.eye(3, dtype=np.float32), (1, 2, 1, 1)), dtype=wp.mat33f, device="cpu"),
        contact=contact,
    )
    assert not hasattr(d_401, "geom_xquat")

    m_sleep = SimpleNamespace(opt=SimpleNamespace(enableflags=rm._sleep_enable_bit()))
    br_warn.contactfilter(m_sleep, d_401)
    n_pass1 = int(d_401.nacon.numpy()[0])
    assert n_pass1 > 0
    # Pass 2 (incremental wake pass without zeroing nacon) MUST NOT duplicate contacts
    br_warn.contactfilter(m_sleep, d_401)
    n_pass2 = int(d_401.nacon.numpy()[0])
    assert n_pass2 == n_pass1


def test_material_solmix_and_priority_direct_solref() -> None:
    mj = SimpleNamespace(
        npair=0,
        geom_priority=np.array([0, 0], dtype=np.int32),
        geom_condim=np.array([3, 3], dtype=np.int32),
        geom_solmix=np.array([0.25, 0.75], dtype=np.float64),
        geom_friction=np.array([[0.1, 0.01, 0.001], [0.5, 0.02, 0.002]], dtype=np.float64),
        geom_solref=np.array([[0.01, 1.0], [0.05, 2.0]], dtype=np.float64),
        geom_solimp=np.array([[0.8, 0.9, 0.001, 0.5, 2.0], [0.92, 0.98, 0.001, 0.5, 2.0]], dtype=np.float64),
    )
    _, _, _, _, sr, _, si, _ = rm._resolve_pair_material(rm.ContactPairSpec(0, 1), 0, 1, mj, None)
    assert sr == pytest.approx((0.25 * 0.01 + 0.75 * 0.05, 0.25 * 1.0 + 0.75 * 2.0))
    assert si[0] == pytest.approx(0.25 * 0.8 + 0.75 * 0.92)

    # Different priority with direct negative solref[0] still takes elementwise min
    mj.geom_priority = np.array([0, 10], dtype=np.int32)
    mj.geom_solref = np.array([[-500.0, -20.0], [0.02, 1.0]], dtype=np.float64)
    _, _, _, fr, sr_dir, _, si_dir, _ = rm._resolve_pair_material(rm.ContactPairSpec(0, 1), 0, 1, mj, None)
    assert fr[0] == pytest.approx(0.5)
    assert si_dir[0] == pytest.approx(0.92)
    assert sr_dir == pytest.approx((-500.0, -20.0))


# =============================================================================
# CLI exit-code contract (0/1/2), strict manifest types, & OOM guards
# =============================================================================


def test_malformed_manifests_exit_2_and_oom_guards(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _box_mesh((12.0, 0.0, 0.0), (22.0, 10.0, 10.0))
    fa = write_binary_stl(tmp_path / "a.stl", va, ta)
    fb = write_binary_stl(tmp_path / "b.stl", vb, tb)

    bad_verify_manifests: list[tuple[str, dict[str, Any]]] = [
        (
            "null_min_clr",
            {"parts": [str(fa), str(fb)], "gates": [{"type": "static", "min_clearance_mm": None}]},
        ),
        (
            "bad_skip_pairs",
            {"parts": [str(fa), str(fb)], "gates": [{"type": "static", "skip_pairs": [1, 2]}]},
        ),
        (
            "null_samples",
            {"parts": [str(fa), str(fb)], "gates": [{"type": "wall", "part": "a", "samples": None}]},
        ),
        (
            "string_enabled_false",
            {"parts": [str(fa), str(fb)], "gates": [{"type": "static", "enabled": "false"}]},
        ),
        (
            "string_no_volume",
            {"parts": [str(fa), str(fb)], "gates": [{"type": "static", "no_volume": "false"}]},
        ),
        (
            "bad_welds_int",
            {
                "parts": [str(fa), str(fb)],
                "gates": [
                    {
                        "type": "sequence",
                        "welds": 5,
                        "steps": [{"parts": ["a"], "outward": [0, 0, 1], "travel_mm": 10}],
                    }
                ],
            },
        ),
    ]

    for name, doc in bad_verify_manifests:
        mp = tmp_path / f"ver_{name}.json"
        mp.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["verify", str(mp), "--device", "numpy", "--json"])
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit 2 for {name}, got {rc} (out={captured.out!r}, err={captured.err!r})"
        assert "Error:" in captured.err
        assert "Traceback" not in captured.err

    # Malformed sequence manifests
    for name, doc in [
        ("seq_null_clr", {"min_clearance_mm": None, "steps": [{"parts": ["a"], "outward": [0, 0, 1], "travel_mm": 10}]}),
        ("seq_bad_welds", {"welds": 5, "steps": [{"parts": ["a"], "outward": [0, 0, 1], "travel_mm": 10}]}),
        ("seq_str_stop", {"stop_on_first_failure": "false", "steps": [{"parts": ["a"], "outward": [0, 0, 1], "travel_mm": 10}]}),
    ]:
        sp = tmp_path / f"{name}.json"
        sp.write_text(json.dumps(doc), encoding="utf-8")
        rc = main(["sequence", str(fa), str(fb), "--manifest", str(sp), "--device", "numpy"])
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit 2 for {name}, got {rc}"
        assert "Error:" in captured.err

    # OOM guards: huge counts rejected immediately with exit 2 (no allocation / SIGKILL)
    oom_cmds = [
        ["poses", str(fa), str(fb), "--translate", "1,0,0", "--steps", "10000000000", "--device", "numpy"],
        ["poses", str(fa), str(fb), "--rotate-axis", "z", "--angles", "0,360,10000000000", "--device", "numpy"],
        ["wall", str(fa), "--samples", "10000000000", "--device", "numpy"],
    ]
    for cmd in oom_cmds:
        rc = main(cmd)
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit 2 for OOM guard {cmd}, got {rc}"
        assert "Error:" in captured.err

    # Unexpected internal TypeError/KeyError in a handler still exits 2 (never 1 + raw traceback)
    def _boom(_args: Any, _out: Any) -> int:
        raise TypeError("simulated unexpected type mismatch")

    monkeypatch.setattr(cli_mod, "_cmd_doctor", _boom)
    rc_boom = main(["doctor", "--device", "numpy"])
    captured = capsys.readouterr()
    assert rc_boom == 2
    assert "Error: TypeError: simulated unexpected type mismatch" in captured.err


# =============================================================================
# Truncated ASCII STL rejected
# =============================================================================


def test_truncated_ascii_stl_rejected_and_valid_variants_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    full_lines = _ascii_stl_lines(va, ta, "box")

    # 1. Cut cleanly after 10 of 12 facets (missing endsolid) -> ValueError & CLI exit 2
    # Each facet is 7 lines + 1 solid header = 1 + 10*7 = 71 lines
    trunc_between = "\n".join(full_lines[: 1 + 10 * 7]) + "\n"
    with pytest.raises(ValueError, match="endsolid"):
        load_stl(trunc_between.encode("utf-8"))

    trunc_path = tmp_path / "trunc.stl"
    trunc_path.write_text(trunc_between, encoding="utf-8")
    rc = main(["info", str(trunc_path), "--device", "numpy"])
    assert rc == 2
    assert "Error:" in capsys.readouterr().err

    # 2. Cut after endloop before endfacet -> ValueError
    trunc_facet = "\n".join(full_lines[: 1 + 6]) + "\n"
    with pytest.raises(ValueError, match="endfacet"):
        load_stl(trunc_facet.encode("utf-8"))

    # 3. Valid uppercase SOLID + CRLF + BOM + Unicode name still loads cleanly
    upper_crlf = "\ufeff" + "\r\n".join(
        line.upper() if not line.startswith("solid ") else "SOLID boîte_α"
        for line in full_lines
    ) + "\r\n"
    v_u, t_u = load_stl(upper_crlf.encode("utf-8"))
    assert v_u.shape == (8, 3) and t_u.shape == (12, 3)

    # 4. Valid ASCII STL without `outer loop`/`endloop` but with `endsolid` still loads
    no_loop_lines = [ln for ln in full_lines if "loop" not in ln.lower()]
    v_nl, t_nl = load_stl(("\n".join(no_loop_lines) + "\n").encode("utf-8"))
    assert v_nl.shape == (8, 3) and t_nl.shape == (12, 3)


# =============================================================================
# Far-pair `aabb_bound` min_distance_mm matches exact witness points
# =============================================================================


@pytest.mark.parametrize("device", _DEVICES)
def test_check_far_aabb_bound_distance_matches_witness(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Box at [0, 10]^3 and two cylinders far along diagonals so AABB gap < true Euclidean distance!
    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    vb, tb = _cylinder_mesh(cx=25.0, cy=25.0, radius=5.0, z0=0.0, z1=10.0, n_seg=32)
    vc, tc = _cylinder_mesh(cx=60.0, cy=60.0, radius=5.0, z0=0.0, z1=10.0, n_seg=32)

    fa = write_binary_stl(tmp_path / "a_box.stl", va, ta)
    fb = write_binary_stl(tmp_path / "b_cyl.stl", vb, tb)
    fc = write_binary_stl(tmp_path / "c_cyl.stl", vc, tc)

    rc = main(["check", str(fa), str(fb), str(fc), "--no-volume", "--device", device, "--json"])
    assert rc == 0
    data = _parse_json(capsys.readouterr().out)
    assert data["passed"] is True
    assert any(p["decided_by"] == "aabb_bound" for p in data["pairs"])

    for pair in data["pairs"]:
        pa = np.asarray(pair["point_a_mm"], dtype=np.float64)
        pb = np.asarray(pair["point_b_mm"], dtype=np.float64)
        dist_w = float(np.linalg.norm(pa - pb))
        assert pair["min_distance_mm"] == pytest.approx(dist_w, abs=1.0e-9)
        assert pair["signed_clearance_mm"] == pytest.approx(dist_w, abs=1.0e-9)


# =============================================================================
# Swept dead fallback removed & precision presets synced
# =============================================================================


def test_swept_no_false_pass_and_precision_sync(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No drifted fallback table; CLI choices & presets match types.PRECISION_PRESETS verbatim
    assert not hasattr(cli_mod, "_CLI_PRECISION_FALLBACKS")
    assert set(cli_mod._precision_choices()) == set(PRECISION_PRESETS.keys())
    for key, expected in PRECISION_PRESETS.items():
        resolved = cli_mod._resolve_cli_precision(key)
        assert resolved == expected

    # If check_removable_gpu raises ModuleNotFoundError for manifold3d, CLI returns exit 2
    # with install hint and NEVER certifies full travel from a t=0 check!
    va, ta = _box_mesh((0.0, 0.0, 0.0), (5.0, 5.0, 10.0))
    vb, tb = _box_mesh((0.0, 0.0, 20.0), (5.0, 5.0, 20.5))
    fa = write_binary_stl(tmp_path / "shaft.stl", va, ta)
    fb = write_binary_stl(tmp_path / "clip.stl", vb, tb)

    def _raise_m3d(*_args: Any, **_kwargs: Any) -> Any:
        raise ModuleNotFoundError("No module named 'manifold3d'")

    monkeypatch.setattr(cli_mod, "check_removable_gpu", _raise_m3d)
    rc = main(
        [
            "swept", str(fa), str(fb),
            "--part", "shaft",
            "--dir", "0,0,1",
            "--travel", "40",
            "--device", "numpy",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "runout[boolean]" in captured.err


# =============================================================================
# Packaging, CI workflow, hygiene, & absolute PyPI README links
# =============================================================================


def test_manifest_hygiene_readme_links_and_ci() -> None:
    # MANIFEST.in exists and ships required sdist trees
    manifest_in = _REPO_ROOT / "MANIFEST.in"
    assert manifest_in.is_file(), "MANIFEST.in missing"
    m_txt = manifest_in.read_text(encoding="utf-8")
    for tok in ("LICENSE", "README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md", "examples", "__pycache__", ".DS_Store"):
        assert tok in m_txt

    # Zero relative Markdown links in README.md (PyPI METADATA safety)
    readme_path = _REPO_ROOT / "README.md"
    assert readme_path.is_file()
    readme_txt = readme_path.read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_txt)
    assert links, "Expected Markdown links in README.md"
    for target in links:
        assert target.startswith(("https://", "http://", "#")), (
            f"Relative Markdown link in README.md will 404 on PyPI: {target!r}"
        )

    # CI workflow uses AST inspection instead of fragile substring grep
    ci_path = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if ci_path.is_file():
        ci_txt = ci_path.read_text(encoding="utf-8")
        assert '"import manifold3d" not in path.read_text' not in ci_txt
        assert "requires_top_level_manifold3d" in ci_txt
