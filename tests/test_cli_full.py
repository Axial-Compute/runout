"""Comprehensive end-to-end tests for all 10 subcommands of the zero-dependency `runout` CLI."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from runout.cli import main
from runout.mesh_io import load_stl, write_binary_stl
from runout.runtime import warp_available

_DEVICES = ["cpu", "numpy"] if warp_available() else ["numpy"]
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
_HAS_MANIFOLD3D = importlib.util.find_spec("manifold3d") is not None


def _manifold3d_available() -> bool:
    if "manifold3d" in sys.modules:
        return sys.modules["manifold3d"] is not None
    try:
        return importlib.util.find_spec("manifold3d") is not None
    except (ImportError, ValueError):
        return False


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


def _write_box_stl(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Path:
    v, t = _box_mesh(lo, hi)
    return write_binary_stl(path, v, t)


def _write_box_ascii_stl(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Path:
    v, t = _box_mesh(lo, hi)
    lines = ["solid box"]
    for i0, i1, i2 in t:
        v0, v1, v2 = v[i0], v[i1], v[i2]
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
    lines.append("endsolid box")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_box_obj(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Path:
    v, _ = _box_mesh(lo, hi)
    lines = ["# Box OBJ"]
    for vx, vy, vz in v:
        lines.append(f"v {vx:.10f} {vy:.10f} {vz:.10f}")
    lines.extend(
        [
            "f 1 4 3 2",
            "f 5 6 7 8",
            "f 1 2 6 5",
            "f 3 4 8 7",
            "f 2 3 7 6",
            "f 4 1 5 8",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_hollow_tube_stl(
    path: Path,
    r_inner: float,
    r_outer: float,
    z0: float,
    z1: float,
    n_seg: int = 48,
) -> Path:
    """Watertight annular cylinder along Z (for coaxial runout / pose sweeps)."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    vo_bot = np.column_stack([r_outer * ca, r_outer * sa, np.full(n_seg, z0)])
    vo_top = np.column_stack([r_outer * ca, r_outer * sa, np.full(n_seg, z1)])
    vi_bot = np.column_stack([r_inner * ca, r_inner * sa, np.full(n_seg, z0)])
    vi_top = np.column_stack([r_inner * ca, r_inner * sa, np.full(n_seg, z1)])
    verts = np.ascontiguousarray(np.vstack([vo_bot, vo_top, vi_bot, vi_top]), dtype=np.float64)

    tris: list[tuple[int, int, int]] = []
    ob, ot, ib, it = 0, n_seg, 2 * n_seg, 3 * n_seg
    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Outer cylindrical wall (outward normal)
        tris.append((ob + i, ob + j, ot + j))
        tris.append((ob + i, ot + j, ot + i))
        # Inner bore wall (inward toward axis)
        tris.append((ib + i, it + j, ib + j))
        tris.append((ib + i, it + i, it + j))
        # Bottom annular ring (-Z normal)
        tris.append((ob + i, ib + i, ib + j))
        tris.append((ob + i, ib + j, ob + j))
        # Top annular ring (+Z normal)
        tris.append((ot + i, it + j, it + i))
        tris.append((ot + i, ot + j, it + j))
    return write_binary_stl(path, verts, np.array(tris, dtype=np.int32))


def _write_cylinder_stl(
    path: Path,
    radius: float,
    z0: float,
    z1: float,
    n_seg: int = 48,
) -> Path:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    v_bot = np.column_stack([radius * ca, radius * sa, np.full(n_seg, z0)])
    v_top = np.column_stack([radius * ca, radius * sa, np.full(n_seg, z1)])
    centers = np.array([[0.0, 0.0, z0], [0.0, 0.0, z1]], dtype=np.float64)
    verts = np.ascontiguousarray(np.vstack([v_bot, v_top, centers]), dtype=np.float64)
    cb, ct = 2 * n_seg, 2 * n_seg + 1
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((i, j, n_seg + j))
        tris.append((i, n_seg + j, n_seg + i))
        tris.append((cb, j, i))
        tris.append((ct, n_seg + i, n_seg + j))
    return write_binary_stl(path, verts, np.array(tris, dtype=np.int32))


def _rot_z_4x4(deg: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array(
        [
            [c, -s, 0.0, tx],
            [s, c, 0.0, ty],
            [0.0, 0.0, 1.0, tz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _run_subprocess_cli(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else _SRC_DIR
    return subprocess.run(
        [sys.executable, "-m", "runout", *args],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_strict_json(raw_stdout: str) -> dict[str, Any]:
    assert raw_stdout.startswith("{"), f"Non-JSON prefix leaked on stdout: {raw_stdout[:160]!r}"
    assert raw_stdout.rstrip().endswith("}"), f"Non-JSON suffix leaked on stdout: {raw_stdout[-160:]!r}"
    parsed = json.loads(raw_stdout)
    assert isinstance(parsed, dict)
    return parsed


# ---------------------------------------------------------------------------
# 1. doctor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", [*_DEVICES, "auto"])
def test_cold_start_subprocess_doctor_pure_json(device: str) -> None:
    proc = _run_subprocess_cli(["doctor", "--device", device, "--json"])
    assert proc.returncode == 0, proc.stderr
    data = _parse_strict_json(proc.stdout)
    assert data["command"] == "doctor"
    assert data["passed"] is True
    assert data["fp64_self_test"]["passed"] is True
    assert data["fp64_self_test"]["abs_err"] < 1.0e-14
    assert "manifold3d_available" in data
    assert "nanocct_available" in data
    assert "mujoco_warp_available" in data
    assert "optional_deps" in data
    if device != "auto":
        assert data["device"] == device


def test_cli_doctor_quiet_human_and_bad_device(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--device", "numpy", "-q"]) == 0
    assert capsys.readouterr().out == ""

    assert main(["doctor", "--device", "numpy"]) == 0
    human = capsys.readouterr().out
    assert "FP64 self-test: PASS" in human

    assert main(["doctor", "--device", "nonexistent_gpu_99", "--json"]) == 2
    err = capsys.readouterr().err
    assert "Error:" in err


# ---------------------------------------------------------------------------
# 2. info
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_info_multi_format_and_precision_presets(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = tmp_path / "parts"
    _write_box_stl(d / "block_a.stl", (0, 0, 0), (10, 10, 10))
    _write_box_obj(d / "block_b.obj", (12, 0, 0), (22, 5, 4))
    _write_box_ascii_stl(d / "block_c.stl", (25, 0, 0), (30, 2, 2))

    rc = main(["info", str(d), "--device", device, "--json"])
    assert rc == 0
    data = _parse_strict_json(capsys.readouterr().out)
    assert data["command"] == "info"
    assert data["device"] == device
    assert data["n_parts"] == 3
    assert data["all_watertight"] is True
    assert data["total_triangles"] == 36
    assert data["total_volume_mm3"] == pytest.approx(1000.0 + 200.0 + 20.0, rel=1.0e-5)
    assert data["assembly_aabb_min_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1.0e-6)
    assert data["assembly_aabb_max_mm"] == pytest.approx([30.0, 10.0, 10.0], abs=1.0e-6)

    # All documented & legacy precision presets must be accepted
    for preset in ("draft", "standard", "fine", "metrology", "strict", "press_fit"):
        rc_p = main(["info", str(d / "block_a.stl"), "--precision", preset, "--device", device, "--json"])
        assert rc_p == 0
        dp = _parse_strict_json(capsys.readouterr().out)
        assert dp["precision"] == preset

    # Quiet mode suppresses stdout; missing path exits 2
    assert main(["info", str(d / "block_a.stl"), "--device", device, "-q"]) == 0
    assert capsys.readouterr().out == ""
    assert main(["info", str(tmp_path / "missing.stl"), "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 3. check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_check_filters_witness_points_and_clash_export(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asm = tmp_path / "asm"
    _write_box_stl(asm / "a.stl", (0, 0, 0), (10, 10, 10))
    _write_box_stl(asm / "b.stl", (8, 0, 0), (18, 10, 10))       # clashes with a (200 mm^3)
    _write_box_stl(asm / "c.stl", (18.5, 0, 0), (28.5, 10, 10))  # 0.5 mm clear from b

    clash_stl = tmp_path / f"clash_{device}.stl"
    if _manifold3d_available():
        rc = main(
            [
                "check", str(asm),
                "--device", device,
                "--export-clash", str(clash_stl),
                "--json",
            ]
        )
        assert rc == 1
        data = _parse_strict_json(capsys.readouterr().out)
        assert clash_stl.is_file()
        assert data["clash_export"]["n_pairs"] == 1
        assert data["clash_export"]["volume_mm3"] == pytest.approx(200.0, rel=1.0e-4)
    else:
        rc_exp = main(
            [
                "check", str(asm),
                "--device", device,
                "--export-clash", str(clash_stl),
                "--json",
            ]
        )
        assert rc_exp == 2
        assert "runout[boolean]" in capsys.readouterr().err
        assert not clash_stl.exists()

        rc = main(["check", str(asm), "--device", device, "--json"])
        assert rc == 1
        data = _parse_strict_json(capsys.readouterr().out)
        assert data["clash_export"] is None

    assert data["command"] == "check"
    assert data["passed"] is False
    assert data["n_pairs_total"] == 3
    assert data["n_pairs_failed"] == 1
    assert data["n_pairs_shown"] == 3

    # Every emitted pair includes exact FP64 world-space witness points
    for pair in data["pairs"]:
        pa = np.asarray(pair["point_a_mm"], dtype=np.float64)
        pb = np.asarray(pair["point_b_mm"], dtype=np.float64)
        assert pa.shape == (3,) and pb.shape == (3,)
        dist_w = float(np.linalg.norm(pa - pb))
        if pair["passed"]:
            assert dist_w == pytest.approx(pair["min_distance_mm"], abs=1.0e-5)
        else:
            assert dist_w == pytest.approx(pair["max_penetration_mm"], abs=1.0e-5)

    # --only-failures returns only the failing pair while preserving totals
    rc_of = main(["check", str(asm), "--only-failures", "--no-volume", "--device", device, "--json"])
    assert rc_of == 1
    d_of = _parse_strict_json(capsys.readouterr().out)
    assert d_of["n_pairs_total"] == 3
    assert d_of["n_pairs_shown"] == 1
    assert d_of["pairs"][0]["passed"] is False

    # --top 2 limits pairs to the 2 tightest pairs
    rc_top = main(["check", str(asm), "--top", "2", "--no-volume", "--device", device, "--json"])
    assert rc_top == 1
    d_top = _parse_strict_json(capsys.readouterr().out)
    assert d_top["n_pairs_shown"] == 2
    assert d_top["pairs"][0]["signed_clearance_mm"] <= d_top["pairs"][1]["signed_clearance_mm"]

    # --max-dist valid & invalid
    rc_md = main(["check", str(asm / "b.stl"), str(asm / "c.stl"), "--max-dist", "2.0", "--min-clearance", "0.4", "--device", device, "--json"])
    assert rc_md == 0
    d_md = _parse_strict_json(capsys.readouterr().out)
    assert d_md["min_clearance_mm"] == pytest.approx(0.5, abs=1.0e-5)

    assert main(["check", str(asm), "--max-dist", "-1.0", "--device", device]) == 2
    assert main(["check", str(asm), "--top", "0", "--device", device]) == 2
    capsys.readouterr()


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_check_overlapping_aabb_deferred_pairs_exact(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify multiple overlapping-AABB separated pairs are NOT falsely capped at 0.25 mm."""
    # Three diagonal bars whose AABBs all overlap at the origin region, yet true distances are > 2.0 mm
    # Bar A at z=[0,1], Bar B at z=[4,5], Bar C at z=[9,10], all sharing X=[0,10], Y=[0,10]
    # Add small diagonal tabs in XY so AABBs overlap in Z too? Simpler: nested concentric hollow frames
    # or two diagonal prisms in XY. Use concentric hollow tubes: inner cyl r=2, mid tube r=[7,8], outer tube r=[15,16].
    _write_cylinder_stl(tmp_path / "core.stl", radius=2.0, z0=0.0, z1=10.0, n_seg=48)
    _write_hollow_tube_stl(tmp_path / "mid.stl", r_inner=7.0, r_outer=8.0, z0=0.0, z1=10.0, n_seg=48)
    _write_hollow_tube_stl(tmp_path / "outer.stl", r_inner=15.0, r_outer=16.0, z0=0.0, z1=10.0, n_seg=48)

    rc = main(
        [
            "check",
            str(tmp_path / "core.stl"),
            str(tmp_path / "mid.stl"),
            str(tmp_path / "outer.stl"),
            "--no-volume",
            "--device", device,
            "--json",
        ]
    )
    assert rc == 0
    data = _parse_strict_json(capsys.readouterr().out)
    # True radial clearances are ~5.0 mm (core-mid), ~7.0 mm (mid-outer), ~13.0 mm (core-outer)
    assert data["min_clearance_mm"] > 4.9
    for p in data["pairs"]:
        assert p["min_distance_mm"] > 4.9


# ---------------------------------------------------------------------------
# 4. pair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_pair_regimes_offsets_transforms_and_witness_points(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Separated at large coordinate offset (x = 10,000 mm -> tests FP64 witness accuracy)
    fa = _write_box_stl(tmp_path / "a_far.stl", (10000.0, 0.0, 0.0), (10010.0, 10.0, 10.0))
    fb = _write_box_stl(tmp_path / "b_far.stl", (10012.5, 0.0, 0.0), (10022.5, 10.0, 10.0))

    rc_sep = main(["pair", str(fa), str(fb), "--min-clearance", "2.0", "--device", device, "--json"])
    assert rc_sep == 0
    d_sep = _parse_strict_json(capsys.readouterr().out)
    assert d_sep["command"] == "pair"
    assert d_sep["passed"] is True
    assert d_sep["signed_clearance_mm"] == pytest.approx(2.5, abs=1.0e-6)
    pa = np.asarray(d_sep["point_a_mm"], dtype=np.float64)
    pb = np.asarray(d_sep["point_b_mm"], dtype=np.float64)
    assert pa[0] == pytest.approx(10010.0, abs=1.0e-6)
    assert pb[0] == pytest.approx(10012.5, abs=1.0e-6)
    assert float(np.linalg.norm(pa - pb)) == pytest.approx(2.5, abs=1.0e-6)

    # 2. Flush contact via negative --offset-b WITHOUT '='
    rc_flush = main(["pair", str(fa), str(fb), "--offset-b", "-2.5,0,0", "--device", device, "--json"])
    assert rc_flush == 0
    d_fl = _parse_strict_json(capsys.readouterr().out)
    assert d_fl["is_flush_contact"] is True
    assert d_fl["min_distance_mm"] == pytest.approx(0.0, abs=1.0e-6)
    assert np.linalg.norm(np.array(d_fl["point_a_mm"]) - np.array(d_fl["point_b_mm"])) == pytest.approx(0.0, abs=1.0e-6)

    # 3. Deep penetration via negative --offset-b WITHOUT '=' + --export-clash
    clash_out = tmp_path / f"pair_clash_{device}.stl"
    if _manifold3d_available():
        rc_pen = main(
            [
                "pair", str(fa), str(fb),
                "--offset-b", "-4.5,0,0",
                "--export-clash", str(clash_out),
                "--device", device,
                "--json",
            ]
        )
        assert rc_pen == 1
        d_pen = _parse_strict_json(capsys.readouterr().out)
        assert d_pen["is_penetrating"] is True
        assert d_pen["overlap_mm3"] == pytest.approx(200.0, rel=1.0e-4)
        assert clash_out.is_file()
        assert d_pen["clash_export"]["volume_mm3"] == pytest.approx(200.0, rel=1.0e-4)
    else:
        rc_pen_exp = main(
            [
                "pair", str(fa), str(fb),
                "--offset-b", "-4.5,0,0",
                "--export-clash", str(clash_out),
                "--device", device,
                "--json",
            ]
        )
        assert rc_pen_exp == 2
        assert "runout[boolean]" in capsys.readouterr().err
        assert not clash_out.exists()

        rc_pen = main(
            [
                "pair", str(fa), str(fb),
                "--offset-b", "-4.5,0,0",
                "--device", device,
                "--json",
            ]
        )
        assert rc_pen == 1
        d_pen = _parse_strict_json(capsys.readouterr().out)
        assert d_pen["is_penetrating"] is True
        assert d_pen["overlap_mm3"] is None
        assert d_pen["clash_export"] is None
    pen_dist = float(np.linalg.norm(np.array(d_pen["point_a_mm"]) - np.array(d_pen["point_b_mm"])))
    assert pen_dist == pytest.approx(d_pen["max_penetration_mm"], abs=1.0e-5)

    # 4. Strict edge-only crossing via --transform-a (90 deg Z rotation, zero vertex containment)
    bar_a = _write_box_stl(tmp_path / "bar_a.stl", (-10.0, -1.0, -1.0), (10.0, 1.0, 1.0))
    bar_b = _write_box_stl(tmp_path / "bar_b.stl", (-10.0, -0.5, -2.0), (10.0, 0.5, 2.0))
    t90_json = json.dumps(_rot_z_4x4(90.0).tolist())
    rc_cross = main(
        [
            "pair", str(bar_a), str(bar_b),
            "--transform-a", t90_json,
            "--no-volume",
            "--device", device,
            "--json",
        ]
    )
    assert rc_cross == 1
    d_cr = _parse_strict_json(capsys.readouterr().out)
    assert d_cr["has_strict_crossing"] is True
    assert d_cr["is_penetrating"] is True
    assert d_cr["point_a_mm"] is not None and d_cr["point_b_mm"] is not None
    assert float(np.linalg.norm(np.array(d_cr["point_a_mm"]) - np.array(d_cr["point_b_mm"]))) == pytest.approx(0.0, abs=1.0e-5)

    # 5. Non-rigid transform (reflection / scaling) rejected with exit 2
    bad_t = json.dumps(np.diag([-1.0, 1.0, 1.0, 1.0]).tolist())
    assert main(["pair", str(bar_a), str(bar_b), "--transform-a", bad_t, "--device", device]) == 2
    assert main(["pair", str(bar_a), str(bar_b), "--max-dist", "-0.5", "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 5. swept
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_swept_negative_dir_thin_clip_and_b01_immunity(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shaft = _write_box_stl(tmp_path / "shaft.stl", (0, 0, 0), (5, 5, 10))
    clip = _write_box_stl(tmp_path / "clip.stl", (0, 0, 20.0), (5, 5, 20.4))  # thin 0.40 mm clip

    # Blocked going +Z
    rc_blk = main(
        [
            "swept", str(shaft), str(clip),
            "--part", "shaft",
            "--dir", "0,0,1",
            "--travel", "40",
            "--resolution", "0.5",
            "--device", device,
            "--json",
        ]
    )
    assert rc_blk == 1
    d_blk = _parse_strict_json(capsys.readouterr().out)
    assert d_blk["passed"] is False
    assert d_blk["blocked_by"] == "clip"

    # Negative vector WITHOUT '=' (--dir 0,0,-1 and --dir -1,0,0) works cleanly!
    rc_neg = main(
        [
            "swept", str(shaft), str(clip),
            "--part", "shaft",
            "--dir", "0,0,-1",
            "--travel", "40",
            "--device", device,
            "--json",
        ]
    )
    assert rc_neg == 0
    assert _parse_strict_json(capsys.readouterr().out)["passed"] is True

    rc_neg_x = main(
        [
            "swept", str(shaft), str(clip),
            "--part", "shaft",
            "--dir", "-1,0,0",
            "--travel", "40",
            "--device", device,
            "--json",
        ]
    )
    assert rc_neg_x == 0
    assert _parse_strict_json(capsys.readouterr().out)["passed"] is True

    # Guard: solid wall inside (0, min_clearance) MUST NOT be teleported through!
    plate = _write_box_stl(tmp_path / "plate.stl", (0, 0, 0), (10, 10, 0.2))
    wall = _write_box_stl(tmp_path / "wall.stl", (-5, -5, 0.5), (15, 15, 0.8))
    rc_b01 = main(
        [
            "swept", str(plate), str(wall),
            "--part", "plate",
            "--dir", "0,0,1",
            "--travel", "10",
            "--min-clearance", "1.0",
            "--device", device,
            "--json",
        ]
    )
    assert rc_b01 == 1
    d_b01 = _parse_strict_json(capsys.readouterr().out)
    assert d_b01["passed"] is False
    assert d_b01["blocked_by"] == "wall"

    # Invalid args exit 2
    assert main(["swept", str(shaft), str(clip), "--part", "missing", "--dir", "0,0,1", "--device", device]) == 2
    assert main(["swept", str(shaft), str(clip), "--part", "shaft", "--dir", "0,0,0", "--device", device]) == 2
    assert main(["swept", str(shaft), str(clip), "--part", "shaft", "--dir", "0,0,1", "--travel", "0", "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 6. sequence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_sequence_init_manifest_and_verify_build_order(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asm = tmp_path / "stack"
    _write_box_stl(asm / "base.stl", (0, 0, 0), (10, 10, 10))
    _write_box_stl(asm / "mid.stl", (0, 0, 12), (10, 10, 22))
    _write_box_stl(asm / "cap.stl", (0, 0, 24), (10, 10, 34))

    manifest_path = tmp_path / f"build_{device}.json"
    rc_init = main(
        [
            "sequence", str(asm),
            "--init-manifest", str(manifest_path),
            "--dir", "0,0,1",
            "--travel", "50",
            "--device", device,
            "--json",
        ]
    )
    assert rc_init == 0
    d_init = _parse_strict_json(capsys.readouterr().out)
    assert d_init["action"] == "init_manifest"
    assert d_init["base"] == ["base"]
    assert d_init["n_steps"] == 2
    assert manifest_path.is_file()

    # Run the scaffolded manifest -> PASS!
    rc_ok = main(["sequence", str(asm), "--manifest", str(manifest_path), "--device", device, "--json"])
    assert rc_ok == 0
    d_ok = _parse_strict_json(capsys.readouterr().out)
    assert d_ok["command"] == "sequence"
    assert d_ok["passed"] is True
    assert d_ok["n_steps"] == 2
    assert d_ok["n_passed"] == 2

    # Wrong build order: install cap first, then mid along +Z (cap blocks mid!)
    bad_manifest = tmp_path / f"bad_build_{device}.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "steps": [
                    {"id": "001", "parts": ["cap"], "outward": [0, 0, 1], "travel_mm": 50},
                    {"id": "002", "parts": ["mid"], "outward": [0, 0, 1], "travel_mm": 50},
                ]
            }
        ),
        encoding="utf-8",
    )
    rc_bad = main(
        [
            "sequence", str(asm),
            "--manifest", str(bad_manifest),
            "--stop-on-first-failure",
            "--device", device,
            "--json",
        ]
    )
    assert rc_bad == 1
    d_bad = _parse_strict_json(capsys.readouterr().out)
    assert d_bad["passed"] is False
    assert d_bad["first_blocked_step"] == 2
    assert d_bad["blocked_by"] == "cap"

    # Negative --dir without '=' on --init-manifest
    neg_manifest = tmp_path / f"neg_build_{device}.json"
    rc_neg = main(["sequence", str(asm), "--init-manifest", str(neg_manifest), "--dir", "0,0,-1", "--device", device, "-q"])
    assert rc_neg == 0
    assert capsys.readouterr().out == ""

    # Usage errors exit 2
    assert main(["sequence", str(asm), "--device", device]) == 2
    assert main(["sequence", str(asm), "--manifest", str(manifest_path), "--init-manifest", str(neg_manifest), "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 7. poses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_poses_rotate_translate_and_transform_files(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rotor = _write_box_stl(tmp_path / "rotor.stl", (4.0, -1.0, 0.0), (8.0, 1.0, 4.0))
    stator = _write_hollow_tube_stl(tmp_path / "stator.stl", r_inner=9.0, r_outer=11.0, z0=0.0, z1=4.0, n_seg=48)

    # 1. Rotation sweep (full 360 deg, 36 poses) -> clears inner bore by ~0.94 mm
    rc_rot = main(
        [
            "poses", str(rotor), str(stator),
            "--rotate-axis", "z",
            "--angles", "0,360,36",
            "--pivot", "0,0,0",
            "--min-clearance", "0.5",
            "--device", device,
            "--json",
        ]
    )
    assert rc_rot == 0
    d_rot = _parse_strict_json(capsys.readouterr().out)
    assert d_rot["command"] == "poses"
    assert d_rot["passed"] is True
    assert d_rot["n_poses"] == 36
    assert d_rot["n_failed"] == 0
    assert 0 <= d_rot["worst_pose_index"] < 36
    assert d_rot["worst_clearance_mm"] > 0.8
    wa = np.asarray(d_rot["worst_point_a_mm"], dtype=np.float64)
    wb = np.asarray(d_rot["worst_point_b_mm"], dtype=np.float64)
    assert float(np.linalg.norm(wa - wb)) == pytest.approx(d_rot["worst_clearance_mm"], abs=1.0e-4)

    # 2. Translation sweep with negative vector WITHOUT '=' colliding with stator
    rc_tr = main(
        [
            "poses", str(rotor), str(stator),
            "--translate", "-15,0,0",
            "--steps", "16",
            "--device", device,
            "--json",
        ]
    )
    assert rc_tr == 1
    d_tr = _parse_strict_json(capsys.readouterr().out)
    assert d_tr["passed"] is False
    assert d_tr["n_poses"] == 16
    assert d_tr["n_failed"] > 0
    assert d_tr["worst_clearance_mm"] < 0.0
    assert d_tr["worst_point_a_mm"] is not None and d_tr["worst_point_b_mm"] is not None

    # 3. File-based --transforms (.npz) + --transforms-b (.npy)
    ta = np.stack([_rot_z_4x4(0.0, tx=0.0), _rot_z_4x4(45.0, tx=0.0)], axis=0)
    tb = np.stack([np.eye(4, dtype=np.float64), _rot_z_4x4(-45.0, tx=0.0)], axis=0)
    ta_path = tmp_path / "ta.npz"
    tb_path = tmp_path / "tb.npy"
    np.savez(ta_path, transforms_a=ta)
    np.save(tb_path, tb)

    rc_f = main(
        [
            "poses", str(rotor), str(stator),
            "--transforms", str(ta_path),
            "--transforms-b", str(tb_path),
            "--min-clearance", "0.5",
            "--device", device,
            "--json",
        ]
    )
    assert rc_f == 0
    d_f = _parse_strict_json(capsys.readouterr().out)
    assert d_f["n_poses"] == 2
    assert d_f["passed"] is True

    # Invalid pose args exit 2
    assert main(["poses", str(rotor), str(stator), "--device", device]) == 2
    assert main(["poses", str(rotor), str(stator), "--translate", "1,0,0", "--steps", "0", "--device", device]) == 2
    assert main(["poses", str(rotor), str(stator), "--rotate-axis", "z", "--angles", "0,90,4", "--translate", "1,0,0", "--steps", "2", "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 8. wall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_wall_pass_fail_opening_deg_and_open_sheet_fail_closed(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cube = _write_box_stl(tmp_path / "cube.stl", (0, 0, 0), (10, 10, 10))
    rc_ok = main(
        [
            "wall", str(cube),
            "--min-wall", "2.0",
            "--samples", "200",
            "--max-opening-deg", "25.0",
            "--precision", "fine",
            "--device", device,
            "--json",
        ]
    )
    assert rc_ok == 0
    d_ok = _parse_strict_json(capsys.readouterr().out)
    assert d_ok["command"] == "wall"
    assert d_ok["passed"] is True
    assert d_ok["thinnest_measured_mm"] == pytest.approx(10.0, abs=0.05)
    assert d_ok["max_opening_deg"] == pytest.approx(25.0)
    assert d_ok["precision"] == "fine"

    rc_fail = main(["wall", str(cube), "--min-wall", "12.0", "--samples", "200", "--device", device, "--json"])
    assert rc_fail == 1
    assert _parse_strict_json(capsys.readouterr().out)["passed"] is False

    # Fail-closed check: open flat sheet with 0 valid hits MUST fail (exit 1)
    sheet_v = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=np.float64)
    sheet_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    sheet = write_binary_stl(tmp_path / "open_sheet.stl", sheet_v, sheet_t)
    rc_sheet = main(["wall", str(sheet), "--min-wall", "1.0", "--samples", "200", "--device", device, "--json"])
    assert rc_sheet == 1
    d_sh = _parse_strict_json(capsys.readouterr().out)
    assert d_sh["n_valid_hits"] == 0
    assert d_sh["passed"] is False

    # Invalid parameters exit 2
    assert main(["wall", str(cube), "--max-opening-deg", "0", "--device", device]) == 2
    assert main(["wall", str(cube), "--max-opening-deg", "180", "--device", device]) == 2
    assert main(["wall", str(cube), "--samples", "0", "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 10. verify (multi-gate suite with relative paths + --fail-fast)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_verify_multi_gate_suite_and_fail_fast(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite_dir = tmp_path / "suite_root"
    mesh_dir = suite_dir / "meshes"
    _write_hollow_tube_stl(mesh_dir / "housing.stl", r_inner=5.0, r_outer=8.0, z0=0.0, z1=10.0, n_seg=48)
    _write_cylinder_stl(mesh_dir / "shaft.stl", radius=4.6, z0=0.0, z1=10.0, n_seg=48)
    _write_box_stl(mesh_dir / "cap.stl", (-6.0, -6.0, 11.0), (6.0, 6.0, 14.0))

    manifest_ok = {
        "name": "actuator_gate",
        "precision": "standard",
        "parts": ["meshes/housing.stl", "meshes/shaft.stl", "meshes/cap.stl"],
        "gates": [
            {"name": "static_all", "type": "static", "min_clearance_mm": 0.1, "no_volume": True},
            {
                "name": "build_seq",
                "type": "sequence",
                "steps": [
                    {"id": "001", "parts": ["shaft"], "outward": [0, 0, 1], "travel_mm": 30},
                    {"id": "002", "parts": ["cap"], "outward": [0, 0, 1], "travel_mm": 30},
                ],
            },
            {
                "name": "spin_360",
                "type": "poses",
                "part_a": "shaft",
                "part_b": "housing",
                "rotate_axis": "z",
                "angles": [0, 360, 18],
                "min_clearance_mm": 0.2,
            },
            {
                "name": "housing_wall",
                "type": "wall",
                "part": "housing",
                "min_wall_mm": 2.0,
                "samples": 300,
            },
            {
                "name": "disabled_gate",
                "type": "wall",
                "part": "housing",
                "enabled": False,
                "min_wall_mm": 999.0,
            },
        ],
    }
    m_ok_path = suite_dir / "runout_pass.json"
    m_ok_path.write_text(json.dumps(manifest_ok, indent=2), encoding="utf-8")

    # Run via main() from an unrelated CWD to verify relative paths resolve from manifest dir
    rc_ok = main(["verify", str(m_ok_path), "--device", device, "--json"])
    assert rc_ok == 0
    d_ok = _parse_strict_json(capsys.readouterr().out)
    assert d_ok["command"] == "verify"
    assert d_ok["suite"] == "actuator_gate"
    assert d_ok["passed"] is True
    assert d_ok["n_passed"] == 4
    assert d_ok["n_failed"] == 0
    assert d_ok["n_skipped"] == 1

    # Human table output renders cleanly
    rc_hum = main(["verify", str(m_ok_path), "--device", device])
    assert rc_hum == 0
    hum = capsys.readouterr().out
    assert "Suite:  actuator_gate" in hum
    assert "static_all" in hum and "housing_wall" in hum

    # Failing manifest: gate #1 fails (static min_clearance=5.0) and gate #4 fails (wall min=5.0)
    manifest_fail = json.loads(json.dumps(manifest_ok))
    manifest_fail["gates"][0]["min_clearance_mm"] = 5.0
    manifest_fail["gates"][3]["min_wall_mm"] = 5.0
    m_fail_path = suite_dir / "runout_fail.json"
    m_fail_path.write_text(json.dumps(manifest_fail, indent=2), encoding="utf-8")

    rc_f = main(["verify", str(m_fail_path), "--device", device, "--json"])
    assert rc_f == 1
    d_f = _parse_strict_json(capsys.readouterr().out)
    assert d_f["passed"] is False
    assert d_f["n_failed"] == 2
    assert d_f["n_passed"] == 2
    assert d_f["n_skipped"] == 1

    # With --fail-fast: halts right after gate #1 fails, remaining gates skipped!
    rc_ff = main(["verify", str(m_fail_path), "--fail-fast", "--device", device, "--json"])
    assert rc_ff == 1
    d_ff = _parse_strict_json(capsys.readouterr().out)
    assert d_ff["passed"] is False
    assert d_ff["n_failed"] == 1
    assert d_ff["n_passed"] == 0
    assert d_ff["n_skipped"] == 4

    # Invalid manifest -> exit 2
    bad_m = suite_dir / "bad.json"
    bad_m.write_text(json.dumps({"gates": [{"type": "bogus"}]}), encoding="utf-8")
    assert main(["verify", str(bad_m), "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 11. convert
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_cli_convert_obj_and_ascii_stl_to_binary_stl(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    obj_in = _write_box_obj(tmp_path / "part.obj", (0, 0, 0), (4, 5, 6))
    stl_out = tmp_path / f"from_obj_{device}.stl"

    rc1 = main(["convert", str(obj_in), str(stl_out), "--precision", "metrology", "--device", device, "--json"])
    assert rc1 == 0
    d1 = _parse_strict_json(capsys.readouterr().out)
    assert d1["command"] == "convert"
    assert d1["precision"] == "metrology"
    assert d1["n_triangles"] == 12
    assert d1["watertight"] is True
    assert d1["volume_mm3"] == pytest.approx(120.0, rel=1.0e-5)
    assert d1["output_bytes"] == 84 + 50 * 12
    v_back, t_back = load_stl(stl_out)
    assert v_back.shape == (8, 3) and t_back.shape == (12, 3)

    asc_in = _write_box_ascii_stl(tmp_path / "ascii.stl", (1, 2, 3), (5, 7, 9))
    bin_out = tmp_path / f"from_ascii_{device}.stl"
    rc2 = main(["convert", str(asc_in), str(bin_out), "--device", device, "-q"])
    assert rc2 == 0
    assert capsys.readouterr().out == ""
    assert bin_out.stat().st_size == 84 + 50 * 12

    # Non-.stl output or missing input -> exit 2
    assert main(["convert", str(obj_in), str(tmp_path / "bad.obj"), "--device", device]) == 2
    assert main(["convert", str(tmp_path / "nope.obj"), str(tmp_path / "x.stl"), "--device", device]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Missing optional dependency behavior & actionable install hints
# ---------------------------------------------------------------------------


def test_cli_missing_optional_deps_graceful_and_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fa = _write_box_stl(tmp_path / "a.stl", (0, 0, 0), (10, 10, 10))
    fb = _write_box_stl(tmp_path / "b.stl", (8, 0, 0), (18, 10, 10))

    # Simulate base install without manifold3d
    monkeypatch.setitem(sys.modules, "manifold3d", None)

    rc_doc = main(["doctor", "--device", "numpy", "--json"])
    assert rc_doc == 0
    assert _parse_strict_json(capsys.readouterr().out)["manifold3d_available"] is False

    # Guard: `check` without --export-clash gracefully returns exit 1 (FAIL), NOT exit 2!
    rc_chk = main(["check", str(fa), str(fb), "--device", "numpy", "--json"])
    assert rc_chk == 1
    d_chk = _parse_strict_json(capsys.readouterr().out)
    assert d_chk["passed"] is False
    assert d_chk["manifold3d_available"] is False

    # `check --export-clash` without manifold3d exits 2 with actionable hint
    rc_chk_exp = main(["check", str(fa), str(fb), "--export-clash", str(tmp_path / "c.stl"), "--device", "numpy"])
    assert rc_chk_exp == 2
    assert 'pip install "runout[boolean]"' in capsys.readouterr().err

    # `pair` without --export-clash gracefully returns exit 1; with --export-clash exits 2 + hint
    rc_pair = main(["pair", str(fa), str(fb), "--device", "numpy", "--json"])
    assert rc_pair == 1
    d_pair = _parse_strict_json(capsys.readouterr().out)
    assert d_pair["passed"] is False
    assert d_pair["overlap_mm3"] is None

    rc_pair_exp = main(["pair", str(fa), str(fb), "--export-clash", str(tmp_path / "c2.stl"), "--device", "numpy"])
    assert rc_pair_exp == 2
    assert 'pip install "runout[boolean]"' in capsys.readouterr().err

    # Simulate missing STEP backend (nanocct / OCP)
    monkeypatch.setitem(sys.modules, "nanocct", None)
    monkeypatch.setitem(sys.modules, "OCP", None)
    fake_step = tmp_path / "part.step"
    fake_step.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    rc_step_info = main(["info", str(fake_step), "--device", "numpy"])
    assert rc_step_info == 2
    assert 'pip install "runout[step]"' in capsys.readouterr().err

    rc_step_conv = main(["convert", str(fake_step), str(tmp_path / "out.stl"), "--device", "numpy"])
    assert rc_step_conv == 2
    assert 'pip install "runout[step]"' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Subprocess end-to-end smoke across ALL 10 commands (cold start, pure JSON)
# ---------------------------------------------------------------------------


def test_subprocess_all_10_subcommands_pure_json(tmp_path: Path) -> None:
    dev = "cpu" if warp_available() else "numpy"
    asm = tmp_path / "sub_asm"
    p_base = _write_box_stl(asm / "base.stl", (0, 0, 0), (10, 10, 10))
    p_top = _write_box_stl(asm / "top.stl", (0, 0, 12), (10, 10, 22))
    p_obj = _write_box_obj(tmp_path / "solo.obj", (0, 0, 0), (6, 6, 6))

    seq_manifest = tmp_path / "seq.json"
    ver_manifest = tmp_path / "verify_dir" / "runout.json"
    ver_manifest.parent.mkdir(parents=True, exist_ok=True)
    ver_manifest.write_text(
        json.dumps(
            {
                "name": "subproc_suite",
                "parts": ["../sub_asm/base.stl", "../sub_asm/top.stl"],
                "gates": [
                    {"name": "static", "type": "static", "min_clearance_mm": 1.0, "no_volume": True},
                    {"name": "wall", "type": "wall", "part": "base", "min_wall_mm": 2.0, "samples": 150},
                ],
            }
        ),
        encoding="utf-8",
    )
    conv_out = tmp_path / "converted.stl"

    commands: list[tuple[str, list[str]]] = [
        ("doctor", ["doctor", "--device", dev, "--json"]),
        ("info", ["info", str(asm), "--device", dev, "--json"]),
        ("check", ["check", str(asm), "--min-clearance", "1.0", "--device", dev, "--json"]),
        ("pair", ["pair", str(p_base), str(p_top), "--min-clearance", "1.0", "--device", dev, "--json"]),
        ("swept", ["swept", str(asm), "--part", "top", "--dir", "0,0,1", "--travel", "30", "--device", dev, "--json"]),
        ("sequence_init", ["sequence", str(asm), "--init-manifest", str(seq_manifest), "--dir", "0,0,1", "--device", dev, "--json"]),
        ("sequence_run", ["sequence", str(asm), "--manifest", str(seq_manifest), "--device", dev, "--json"]),
        ("poses", ["poses", str(p_top), str(p_base), "--translate", "0,0,5", "--steps", "5", "--device", dev, "--json"]),
        ("wall", ["wall", str(p_base), "--min-wall", "2.0", "--samples", "150", "--device", dev, "--json"]),
        ("verify", ["verify", str(ver_manifest), "--device", dev, "--json"]),
        ("convert", ["convert", str(p_obj), str(conv_out), "--device", dev, "--json"]),
    ]

    for label, cli_args in commands:
        proc = _run_subprocess_cli(cli_args, cwd=tmp_path)
        assert proc.returncode == 0, f"{label} failed (rc={proc.returncode}): stderr={proc.stderr!r} stdout={proc.stdout!r}"
        payload = _parse_strict_json(proc.stdout)
        expected_cmd = label.split("_", 1)[0]
        assert payload["command"] == expected_cmd, f"{label}: unexpected payload command {payload['command']!r}"
