"""Unit tests for zero-dependency mesh I/O (STL/OBJ), exact 3D clash export, and CLI."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from runout import GpuBvhPart
from runout.cli import main
from runout.mesh_io import (
    export_overlap_stl,
    load_obj,
    load_part_from_file,
    load_stl,
    overlap_mesh_fp64,
    write_binary_stl,
)

_HAS_MANIFOLD3D = importlib.util.find_spec("manifold3d") is not None


def _box_mesh_fp64(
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


def _ascii_stl_from_mesh(verts: np.ndarray, tris: np.ndarray, solid_name: str = "cube") -> str:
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
    return "\n".join(lines) + "\n"


def _write_box_stl(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Path:
    v, t = _box_mesh_fp64(lo, hi)
    return write_binary_stl(path, v, t)


def _write_box_obj(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Path:
    v, _ = _box_mesh_fp64(lo, hi)
    lines = ["# Box OBJ (quad faces)"]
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


def test_binary_stl_write_and_load_roundtrip(tmp_path: Path) -> None:
    verts_in, tris_in = _box_mesh_fp64((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    stl_path = write_binary_stl(tmp_path / "cube.stl", verts_in, tris_in)
    assert stl_path.stat().st_size == 84 + 50 * 12

    for src in (stl_path, stl_path.read_bytes(), memoryview(stl_path.read_bytes())):
        v_out, t_out = load_stl(src)
        assert v_out.dtype == np.float64
        assert t_out.dtype == np.int32
        assert v_out.shape == (8, 3)
        assert t_out.shape == (12, 3)
        part = GpuBvhPart.from_mesh("cube", v_out, t_out, device="numpy")
        assert part.watertight
        assert part.n_components == 1
        assert part.volume_mm3 == pytest.approx(1000.0, rel=1.0e-6)


def test_stl_drops_degenerates_and_compacts_unused_vertices(tmp_path: Path) -> None:
    verts, tris = _box_mesh_fp64((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    verts_ext = np.vstack([verts, [[5.0, 0.0, 0.0], [99.0, 99.0, 99.0]]])
    degen_tris = np.array([[0, 0, 1], [0, 8, 1], [9, 9, 9]], dtype=np.int32)
    stl_path = write_binary_stl(tmp_path / "with_degen.stl", verts_ext, np.vstack([tris, degen_tris]))
    v_out, t_out = load_stl(stl_path)
    assert v_out.shape == (8, 3)
    assert t_out.shape == (12, 3)
    assert float(v_out.max()) == pytest.approx(10.0)


def test_ascii_stl_and_binary_stl_starting_with_solid_header(tmp_path: Path) -> None:
    verts, tris = _box_mesh_fp64((1.0, 2.0, 3.0), (11.0, 7.0, 9.0))
    expected_vol = 10.0 * 5.0 * 6.0

    ascii_text = _ascii_stl_from_mesh(verts, tris, solid_name="ascii_box")
    ascii_path = tmp_path / "ascii_box.stl"
    ascii_path.write_text(ascii_text, encoding="utf-8")

    for src in (ascii_path, ascii_text.encode("utf-8")):
        v_a, t_a = load_stl(src)
        assert v_a.dtype == np.float64
        assert t_a.dtype == np.int32
        assert v_a.shape == (8, 3)
        assert t_a.shape == (12, 3)
        p_a = GpuBvhPart.from_mesh("ascii_box", v_a, t_a, device="numpy")
        assert p_a.watertight
        assert p_a.volume_mm3 == pytest.approx(expected_vol, rel=1.0e-6)

    tricky_path = write_binary_stl(
        tmp_path / "binary_solid_header.stl",
        verts,
        tris,
        header="solid binary_file_with_solid_prefix",
    )
    raw = tricky_path.read_bytes()
    assert raw.startswith(b"solid ")
    assert len(raw) == 84 + 50 * 12

    v_b, t_b = load_stl(tricky_path)
    assert v_b.shape == (8, 3)
    assert t_b.shape == (12, 3)
    p_b = GpuBvhPart.from_mesh("tricky", v_b, t_b, device="numpy")
    assert p_b.watertight
    assert p_b.volume_mm3 == pytest.approx(expected_vol, rel=1.0e-5)

    with pytest.raises(ValueError, match="Truncated|malformed|Invalid"):
        load_stl(raw[:-10])


def test_load_obj_triangles_quads_formats_and_negative_indices(tmp_path: Path) -> None:
    obj_text = """
    # Watertight 4x5x6 box mixing v, v/vt, v//vn, v/vt/vn, triangles, quads, and negative indices
    vt 0.0 0.0
    vt 1.0 1.0
    vn 0.0 0.0 1.0
    v 0 0 0 # corner 0
    v 4 0 0
    v 4 5 0
    v 0 5 0
    v 0 0 6
    v 4 0 6
    v 4 5 6
    v 0 5 6
    v 99 99 99  # unused stray vertex

    f 1 3 2
    f 1/1 4/2 3/1
    f 5//1 6//1 7//1 8//1
    f 1/1/1 2/2/1 6/2/1 5/1/1
    f -7/1/1 -6/1/1 -2/1/1 -3/1/1
    f 2//1 3//1 7//1 6//1
    f -6 -9 -5 -2
    """
    obj_path = tmp_path / "box.obj"
    obj_path.write_text(obj_text, encoding="utf-8")

    for src in (obj_path, obj_text.encode("utf-8")):
        v_o, t_o = load_obj(src)
        assert v_o.dtype == np.float64
        assert t_o.dtype == np.int32
        assert v_o.shape == (8, 3)
        assert t_o.shape == (12, 3)
        p_o = GpuBvhPart.from_mesh("box", v_o, t_o, device="numpy")
        assert p_o.watertight
        assert p_o.volume_mm3 == pytest.approx(120.0, rel=1.0e-6)


def test_load_part_from_file_stl_and_obj(tmp_path: Path) -> None:
    stl_p = _write_box_stl(tmp_path / "block_a.stl", (0, 0, 0), (10, 10, 10))
    obj_p = _write_box_obj(tmp_path / "block_b.obj", (12, 0, 0), (22, 10, 10))

    pa = load_part_from_file(stl_p, device="numpy")
    pb = load_part_from_file(obj_p, device="numpy")
    assert pa.name == "block_a"
    assert pb.name == "block_b"
    assert pa.watertight and pb.watertight
    assert pa.volume_mm3 == pytest.approx(1000.0, rel=1.0e-6)
    assert pb.volume_mm3 == pytest.approx(1000.0, rel=1.0e-6)

    bad = tmp_path / "bad.xyz"
    bad.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_part_from_file(bad, device="numpy")


@pytest.mark.skipif(not _HAS_MANIFOLD3D, reason="manifold3d not installed")
def test_overlap_mesh_fp64_and_export_overlap_stl_at_1m(tmp_path: Path) -> None:
    # 40 x 40 x 20 mm boxes at x = 1,000 mm overlapping by 0.020 mm -> 40 * 40 * 0.020 = 32.0 mm^3
    va, ta = _box_mesh_fp64((1000.0, 0.0, 0.0), (1020.0, 40.0, 40.0))
    vb, tb = _box_mesh_fp64((1019.980, 0.0, 0.0), (1040.0, 40.0, 40.0))
    pa = GpuBvhPart.from_mesh("a", va, ta, device="numpy")
    pb = GpuBvhPart.from_mesh("b", vb, tb, device="numpy")

    v_cl, t_cl, vol = overlap_mesh_fp64(pa, pb)
    assert vol == pytest.approx(32.0, rel=1.0e-4)
    assert v_cl.dtype == np.float64
    assert t_cl.dtype == np.int32
    assert t_cl.shape[0] >= 12
    assert float(v_cl[:, 0].min()) == pytest.approx(1019.980, abs=1.0e-4)
    assert float(v_cl[:, 0].max()) == pytest.approx(1020.000, abs=1.0e-4)

    clash_stl = tmp_path / "clash_20um.stl"
    vol_exp = export_overlap_stl(pa, pb, clash_stl)
    assert vol_exp == pytest.approx(32.0, rel=1.0e-4)
    assert clash_stl.is_file()
    v_read, t_read = load_stl(clash_stl)
    assert t_read.shape[0] == t_cl.shape[0]
    assert v_read.shape[0] >= 8

    # Disjoint case returns empty and does not write STL
    vc, tc = _box_mesh_fp64((1050.0, 0.0, 0.0), (1070.0, 40.0, 40.0))
    pc = GpuBvhPart.from_mesh("c", vc, tc, device="numpy")
    v0, t0, vol0 = overlap_mesh_fp64(pa, pc)
    assert vol0 == 0.0
    assert v0.shape == (0, 3) and t0.shape == (0, 3)
    empty_stl = tmp_path / "should_not_exist.stl"
    assert export_overlap_stl(pa, pc, empty_stl) == 0.0
    assert not empty_stl.exists()


def test_cli_doctor_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["doctor", "--device", "numpy", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "doctor"
    assert out["device"] == "numpy"
    assert out["passed"] is True
    assert out["fp64_self_test"]["passed"] is True


def test_cli_check_pass_fail_and_clash_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asm_ok = tmp_path / "asm_ok"
    _write_box_stl(asm_ok / "housing.stl", (0, 0, 0), (10, 10, 10))
    _write_box_obj(asm_ok / "cover.obj", (12, 0, 0), (22, 10, 10))

    rc_ok = main(["check", str(asm_ok), "--device", "numpy", "--json"])
    assert rc_ok == 0
    data_ok = json.loads(capsys.readouterr().out)
    assert data_ok["passed"] is True
    assert data_ok["n_parts"] == 2
    assert data_ok["min_clearance_mm"] == pytest.approx(2.0, abs=1.0e-5)

    # Colliding assembly
    a_col = _write_box_stl(tmp_path / "part_a.stl", (0, 0, 0), (10, 10, 10))
    b_col = _write_box_stl(tmp_path / "part_b.stl", (8, 0, 0), (18, 10, 10))
    clash_out = tmp_path / "clash.stl"

    args = ["check", str(a_col), str(b_col), "--device", "numpy", "--json"]
    if _HAS_MANIFOLD3D:
        args.extend(["--export-clash", str(clash_out)])
    else:
        args.append("--no-volume")
    rc_fail = main(args)
    assert rc_fail == 1
    data_fail = json.loads(capsys.readouterr().out)
    assert data_fail["passed"] is False
    if _HAS_MANIFOLD3D:
        assert data_fail["max_overlap_mm3"] == pytest.approx(200.0, rel=1.0e-4)
        assert clash_out.is_file()
        assert data_fail["clash_export"]["n_pairs"] == 1
        assert data_fail["clash_export"]["volume_mm3"] == pytest.approx(200.0, rel=1.0e-4)


def test_cli_wall_and_swept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Solid 10x10x10 cube has 10.0 mm wall thickness -> passes 2.0 mm, fails 12.0 mm
    cube = _write_box_stl(tmp_path / "cube.stl", (0, 0, 0), (10, 10, 10))
    rc_w_ok = main(["wall", str(cube), "--min-wall", "2.0", "--samples", "200", "--device", "numpy", "--json"])
    assert rc_w_ok == 0
    dw = json.loads(capsys.readouterr().out)
    assert dw["passed"] is True
    assert dw["thinnest_measured_mm"] == pytest.approx(10.0, abs=0.05)

    rc_w_bad = main(["wall", str(cube), "--min-wall", "12.0", "--samples", "200", "--device", "numpy", "--json"])
    assert rc_w_bad == 1
    capsys.readouterr()

    # Swept: blocker at z in [20, 22] blocks moving part going +Z, clear going -Z
    moving = _write_box_stl(tmp_path / "shaft.stl", (0, 0, 0), (5, 5, 10))
    blocker = _write_box_stl(tmp_path / "clip.stl", (0, 0, 20), (5, 5, 22))

    rc_sw_fail = main(
        ["swept", str(moving), str(blocker), "--part", "shaft", "--dir", "0,0,1", "--travel", "40", "--device", "numpy", "--json"]
    )
    assert rc_sw_fail == 1
    d_fail = json.loads(capsys.readouterr().out)
    assert d_fail["passed"] is False
    assert d_fail["blocked_by"] == "clip"
    assert 10.0 - 1.0e-3 <= d_fail["failure_t_mm"] <= 22.0 + 1.0e-3

    rc_sw_ok = main(
        ["swept", str(moving), str(blocker), "--part", "shaft", "--dir=0,0,-1", "--travel", "40", "--device", "numpy", "--json"]
    )
    assert rc_sw_ok == 0
    d_ok = json.loads(capsys.readouterr().out)
    assert d_ok["passed"] is True
