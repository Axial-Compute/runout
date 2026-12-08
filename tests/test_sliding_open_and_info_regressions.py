"""Regression tests for Issue #2: open/non-manifold/inverted sliding checks, edge diagnostics, F2/F3/F4 caches, and F1 notes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from runout import GpuBvhPart, check_removable_gpu, warp_available
from runout.cli import main as cli_main
from runout.mesh_utils import _manifold3d_available, mesh_edge_diagnostics
from runout.swept import _batched_sliding_screen, _eval_axial_neighbor_z_batch

HAS_M3D = _manifold3d_available()


def _available_devices() -> list[str]:
    devs = ["numpy"]
    if warp_available():
        devs.append("cpu")
        import warp as wp

        if wp.is_cuda_available():
            devs.append("cuda:0")
    return devs


DEVICES = _available_devices()
WARP_DEVICES = [d for d in DEVICES if d != "numpy"]


def _make_box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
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


def _make_nonmanifold_4way_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    boss_z_extra: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Two closed outward-oriented boxes sharing the entire top-face perimeter of the lower box.

    Every edge of the shared rectangle (4,5,6,7) belongs to 4 triangles:
      lower side + lower top cap + upper side + upper bottom cap ->
      watertight=False, open_edges=0, nonmanifold_edges=4, flipped_edges=0.
    """
    v_lo, t_lo = _make_box(lo, hi)
    x0, y0, _ = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
    z2 = z1 + float(boss_z_extra)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    extra_verts = np.array(
        [
            [x0, y0, z2],          # 8
            [x1, y0, z2],          # 9
            [x1, y1, z2],          # 10
            [x0, y1, z2],          # 11
            [cx, cy, z1 - 1.0e-4], # 12: slightly inset bottom center so bottom tris don't duplicate top tris
        ],
        dtype=np.float64,
    )
    verts = np.vstack([v_lo, extra_verts])
    extra_tris = np.array(
        [
            # sides (outward)
            [4, 5, 9],
            [4, 9, 8],
            [5, 6, 10],
            [5, 10, 9],
            [6, 7, 11],
            [6, 11, 10],
            [7, 4, 8],
            [7, 8, 11],
            # top (+Z)
            [8, 9, 10],
            [8, 10, 11],
            # bottom (-Z, shares perimeter edges (4,5), (5,6), (6,7), (7,4) with lower box)
            [12, 5, 4],
            [12, 6, 5],
            [12, 7, 6],
            [12, 4, 7],
        ],
        dtype=np.int32,
    )
    tris = np.vstack([t_lo, extra_tris])
    return verts, tris


def _write_obj(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = [f"v {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}" for v in verts]
    lines.extend(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}" for t in tris)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Edge diagnostics & `runout info`
# ---------------------------------------------------------------------------


def test_mesh_edge_diagnostics_all_categories() -> None:
    """Verify exact open, non-manifold, and flipped edge counts on canonical meshes."""
    v_box, t_box = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))

    # Empty mesh
    assert mesh_edge_diagnostics(0, np.zeros((0, 3), dtype=np.int32)) == {
        "open_edges": 0,
        "nonmanifold_edges": 0,
        "flipped_edges": 0,
    }

    # Watertight box: 0/0/0
    assert mesh_edge_diagnostics(v_box.shape[0], t_box) == {
        "open_edges": 0,
        "nonmanifold_edges": 0,
        "flipped_edges": 0,
    }

    # Open mesh missing 1 triangle -> 3 open edges
    t_open = np.ascontiguousarray(t_box[1:], dtype=np.int32)
    assert mesh_edge_diagnostics(v_box.shape[0], t_open) == {
        "open_edges": 3,
        "nonmanifold_edges": 0,
        "flipped_edges": 0,
    }

    # Overlapping welded bodies with 4-way edges -> nonmanifold_edges > 0, open_edges == 0
    v_nm, t_nm = _make_nonmanifold_4way_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    ed_nm = mesh_edge_diagnostics(v_nm.shape[0], t_nm)
    assert ed_nm["open_edges"] == 0
    assert ed_nm["nonmanifold_edges"] == 4
    assert ed_nm["flipped_edges"] == 0

    # Box with 1 flipped triangle -> 3 flipped edges, 0 open, 0 non-manifold
    t_flip = t_box.copy()
    t_flip[0] = t_flip[0][[0, 2, 1]]
    assert mesh_edge_diagnostics(v_box.shape[0], t_flip) == {
        "open_edges": 0,
        "nonmanifold_edges": 0,
        "flipped_edges": 3,
    }


@pytest.mark.parametrize("device", DEVICES)
def test_part_edge_diagnostics_lazy_and_zero_cost_watertight(device: str) -> None:
    """GpuBvhPart.edge_diagnostics is lazy and returns 0/0/0 without caching on watertight parts."""
    v_box, t_box = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    wt = GpuBvhPart.from_mesh("wt", v_box, t_box, device=device)
    assert wt._edge_diagnostics_cache is None
    assert wt.edge_diagnostics == {"open_edges": 0, "nonmanifold_edges": 0, "flipped_edges": 0}
    assert wt._edge_diagnostics_cache is None

    v_nm, t_nm = _make_nonmanifold_4way_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    nm = GpuBvhPart.from_mesh("nm", v_nm, t_nm, device=device)
    assert nm._edge_diagnostics_cache is None  # not computed during __init__
    ed = nm.edge_diagnostics
    assert ed == {"open_edges": 0, "nonmanifold_edges": 4, "flipped_edges": 0}
    assert nm._edge_diagnostics_cache is not None
    # Returned dict must be a copy so mutating it doesn't corrupt the cache
    ed["nonmanifold_edges"] = 999
    assert nm.edge_diagnostics["nonmanifold_edges"] == 4


@pytest.mark.parametrize("device", DEVICES)
def test_cli_info_edge_diagnostics_json_and_text(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`runout info` reports exact edge diagnostics in --json and human-readable text output."""
    d = tmp_path / "asm"
    d.mkdir()

    v_wt, t_wt = _make_box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    _write_obj(d / "01_wt.obj", v_wt, t_wt)

    t_open = np.ascontiguousarray(t_wt[1:], dtype=np.int32)
    _write_obj(d / "02_open.obj", v_wt, t_open)

    v_nm, t_nm = _make_nonmanifold_4way_box((20.0, 0.0, 0.0), (30.0, 10.0, 10.0))
    _write_obj(d / "03_nonmanifold.obj", v_nm, t_nm)

    t_flip = t_wt.copy()
    t_flip[0] = t_flip[0][[0, 2, 1]]
    _write_obj(d / "04_flipped.obj", v_wt, t_flip)

    # 1. JSON output
    rc = cli_main(["info", str(d), "--device", device, "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["command"] == "info"
    assert data["all_watertight"] is False
    by_name = {row["name"]: row for row in data["parts"]}

    # Existing keys preserved + new edge diagnostic keys present
    for key in (
        "name",
        "n_vertices",
        "n_triangles",
        "watertight",
        "open_edges",
        "nonmanifold_edges",
        "flipped_edges",
        "n_components",
        "volume_mm3",
        "signed_volume_mm3",
        "surface_area_mm2",
        "aabb_min_mm",
        "aabb_max_mm",
        "extents_mm",
        "diag_mm",
    ):
        assert key in by_name["01_wt"]

    assert (
        by_name["01_wt"]["watertight"],
        by_name["01_wt"]["open_edges"],
        by_name["01_wt"]["nonmanifold_edges"],
        by_name["01_wt"]["flipped_edges"],
    ) == (True, 0, 0, 0)
    assert (
        by_name["02_open"]["watertight"],
        by_name["02_open"]["open_edges"],
        by_name["02_open"]["nonmanifold_edges"],
        by_name["02_open"]["flipped_edges"],
    ) == (False, 3, 0, 0)
    assert (
        by_name["03_nonmanifold"]["watertight"],
        by_name["03_nonmanifold"]["open_edges"],
        by_name["03_nonmanifold"]["nonmanifold_edges"],
        by_name["03_nonmanifold"]["flipped_edges"],
    ) == (False, 0, 4, 0)
    assert (
        by_name["04_flipped"]["watertight"],
        by_name["04_flipped"]["open_edges"],
        by_name["04_flipped"]["nonmanifold_edges"],
        by_name["04_flipped"]["flipped_edges"],
    ) == (False, 0, 0, 3)

    # 2. Human-readable text output
    rc_txt = cli_main(["info", str(d), "--device", device])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "Non-watertight edge diagnostics:" in txt
    assert "02_open: open=3, non-manifold=0, flipped=0" in txt
    assert "03_nonmanifold: open=0, non-manifold=4, flipped=0" in txt
    assert "possible unfused overlapping bodies" in txt
    assert "04_flipped: open=0, non-manifold=0, flipped=3" in txt
    assert "01_wt:" not in txt  # watertight part omitted from non-watertight diagnostic lines

    # 3. Clean watertight-only file omits non-watertight diagnostics section
    rc_wt = cli_main(["info", str(d / "01_wt.obj"), "--device", device])
    assert rc_wt == 0
    txt_wt = capsys.readouterr().out
    assert "Non-watertight edge diagnostics:" not in txt_wt


# ---------------------------------------------------------------------------
# 2. Sliding checks on inverted open shells, 4-way non-manifold bodies, F2/F3/F4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_sliding_inverted_open_shell_penetrating_and_clear(device: str) -> None:
    """Sliding checks against an inverted open shell must fail closed on penetration and pass cleanly outside."""
    v_box, t_box = _make_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))
    t_open_inv = np.ascontiguousarray(t_box[np.arange(t_box.shape[0]) != 2][:, [0, 2, 1]], dtype=np.int32)
    open_inv = GpuBvhPart.from_mesh("open_inv", v_box, t_open_inv, device=device)
    assert open_inv.watertight is False

    # 1. Clear exterior sliding: small box flush at y = 10..14 sliding along +X -> max_pen == 0, pass
    v_ext, t_ext = _make_box((0.0, 10.0, 2.0), (8.0, 14.0, 8.0))
    ext_part = GpuBvhPart.from_mesh("ext_part", v_ext, t_ext, device=device)
    t_vals = np.array([0.0, 5.0, 10.0, 25.0], dtype=np.float64)
    pens_clr, cross_clr = _batched_sliding_screen(
        [ext_part], open_inv, np.array([1.0, 0.0, 0.0], dtype=np.float64), t_vals
    )
    assert np.allclose(pens_clr, 0.0, atol=1.0e-9)
    assert not bool(np.any(cross_clr))
    res_clr = check_removable_gpu(
        {"open_inv": open_inv, "ext_part": ext_part},
        "ext_part",
        (1.0, 0.0, 0.0),
        sliding=["open_inv"],
        travel_mm=30.0,
        device=device,
    )
    assert res_clr.passed is True

    # 2. Pure interior penetrating probe (no triangle crossings at t=0!) inside inverted open shell
    v_in, t_in = _make_box((3.0, 3.0, 3.0), (7.0, 7.0, 7.0))
    in_part = GpuBvhPart.from_mesh("in_part", v_in, t_in, device=device)
    pens_in, _ = _batched_sliding_screen(
        [in_part], open_inv, np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 30.0])
    )
    assert pens_in[0] > 2.5
    assert pens_in[1] == pytest.approx(0.0, abs=1.0e-9)
    res_in = check_removable_gpu(
        {"open_inv": open_inv, "in_part": in_part},
        "in_part",
        (1.0, 0.0, 0.0),
        sliding=["open_inv"],
        travel_mm=30.0,
        device=device,
    )
    assert res_in.passed is False

    # 3. Also test moving = inverted open shell, guide = watertight block (reversed direction)
    res_rev_clr = check_removable_gpu(
        {"open_inv": open_inv, "ext_part": ext_part},
        "open_inv",
        (1.0, 0.0, 0.0),
        sliding=["ext_part"],
        travel_mm=30.0,
        device=device,
    )
    assert res_rev_clr.passed is True

    v_clash, t_clash = _make_box((5.0, 8.0, 2.0), (12.0, 14.0, 8.0))
    clash_part = GpuBvhPart.from_mesh("clash_part", v_clash, t_clash, device=device)
    res_rev_pen = check_removable_gpu(
        {"open_inv": open_inv, "clash_part": clash_part},
        "open_inv",
        (1.0, 0.0, 0.0),
        sliding=["clash_part"],
        travel_mm=30.0,
        device=device,
    )
    assert res_rev_pen.passed is False


@pytest.mark.parametrize("device", DEVICES)
def test_sliding_nonmanifold_4way_edge_body(device: str) -> None:
    """Sliding checks with a 4-way non-manifold overlapping welded body pass when clear and fail on clash."""
    v_nm, t_nm = _make_nonmanifold_4way_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0), boss_z_extra=2.0)
    nm_part = GpuBvhPart.from_mesh("nm_cover", v_nm, t_nm, device=device)
    assert nm_part.watertight is False
    assert nm_part.edge_diagnostics == {"open_edges": 0, "nonmanifold_edges": 4, "flipped_edges": 0}

    v_rail, t_rail = _make_box((0.0, 10.0, 0.0), (20.0, 14.0, 10.0))
    rail = GpuBvhPart.from_mesh("mount_rail", v_rail, t_rail, device=device)
    assert rail.watertight is True

    t_vals = np.array([0.0, 5.0, 10.0, 25.0], dtype=np.float64)
    pens_clr, cross_clr = _batched_sliding_screen(
        [nm_part], rail, np.array([1.0, 0.0, 0.0], dtype=np.float64), t_vals
    )
    assert np.allclose(pens_clr, 0.0, atol=1.0e-9)
    assert not bool(np.any(cross_clr))
    res_clr = check_removable_gpu(
        {"mount_rail": rail, "nm_cover": nm_part},
        "nm_cover",
        (1.0, 0.0, 0.0),
        sliding=["mount_rail"],
        travel_mm=30.0,
        device=device,
    )
    assert res_clr.passed is True

    v_pin, t_pin = _make_box((4.0, 3.0, 3.0), (8.0, 7.0, 7.0))
    pin = GpuBvhPart.from_mesh("pin", v_pin, t_pin, device=device)
    pens_hit, _ = _batched_sliding_screen(
        [nm_part], pin, np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 30.0])
    )
    assert pens_hit[0] > 2.5
    assert pens_hit[1] == pytest.approx(0.0, abs=1.0e-9)
    res_hit = check_removable_gpu(
        {"pin": pin, "nm_cover": nm_part},
        "nm_cover",
        (1.0, 0.0, 0.0),
        sliding=["pin"],
        travel_mm=30.0,
        device=device,
    )
    assert res_hit.passed is False


def _make_l_rail(
    *,
    x0: float = 0.0,
    x1: float = 20.0,
    clearance_mm: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight L-shaped rail in YZ wrapping around (y in [0, 10], z in [0, 10]) with sliding clearance.

    Its YZ AABB overlaps the moving block's YZ AABB (y in [0, 10], z in [0, 10]) in both Y and Z
    so sliding screening runs (n_evals > 0) with zero penetration.
    """
    c = float(clearance_mm)
    # Cross-section CCW in (y, z)
    poly_yz = [
        (0.0, -4.0 - c),   # 0
        (14.0 + c, -4.0 - c),  # 1
        (14.0 + c, 8.0),   # 2
        (10.0 + c, 8.0),   # 3
        (10.0 + c, -c),    # 4
        (0.0, -c),         # 5
    ]
    verts = np.array(
        [[x0, y, z] for y, z in poly_yz] + [[x1, y, z] for y, z in poly_yz],
        dtype=np.float64,
    )
    tris: list[list[int]] = []
    n = len(poly_yz)
    # Side quads along +X: outward normal for CCW (y,z) is (dy, dz) x (1,0,0)? Wait:
    # Edge p_i -> p_j in YZ has (0, dy, dz); along +X is (1, 0, 0).
    # (1,0,0) x (0,dy,dz) = (0, -dz, dy) -> wait for (0,-4)->(14,-4), dy=+14, dz=0 -> (0,0,+14) inward!
    # So outward side normal is (0, dy, dz) x (1, 0, 0) = (0, dz, -dy):
    # (0,-4)->(14,-4): (0, 0, -14) outward -Z! Correct: (i, j, j+n), (i, j+n, i+n).
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, j + n])
        tris.append([i, j + n, i + n])
    # End cap x=x0 (outward normal -X): CW in (y,z) -> reverse of CCW triangles
    # Decompose L into 4 triangles from corner 4=(10,0): (4,5,0), (4,0,1), (4,1,2), (4,2,3) are CCW in (y,z)
    ccw_cap = [(4, 5, 0), (4, 0, 1), (4, 1, 2), (4, 2, 3)]
    for a, b, c in ccw_cap:
        tris.append([a, c, b])           # x0 face (-X normal)
        tris.append([a + n, b + n, c + n])  # x1 face (+X normal)
    return verts, np.asarray(tris, dtype=np.int32)


def _make_grid_box(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    n_div: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Watertight box with n_div x n_div quads per face (so n_bvh_tris == n_tris without subdivision)."""
    x0, y0, z0 = (float(c) for c in lo)
    x1, y1, z1 = (float(c) for c in hi)
    xs = np.linspace(x0, x1, n_div + 1)
    ys = np.linspace(y0, y1, n_div + 1)
    zs = np.linspace(z0, z1, n_div + 1)
    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        idx = vmap.get(k)
        if idx is None:
            idx = len(verts)
            vmap[k] = idx
            verts.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return idx

    tris: list[tuple[int, int, int]] = []

    def quad(a: int, b: int, c: int, d: int) -> None:
        tris.append((a, b, c))
        tris.append((a, c, d))

    for i in range(n_div):
        for j in range(n_div):
            # -Z (normal -Z) and +Z (normal +Z)
            quad(vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0))
            quad(vid(i, j, n_div), vid(i + 1, j, n_div), vid(i + 1, j + 1, n_div), vid(i, j + 1, n_div))
            # -Y and +Y
            quad(vid(i, 0, j), vid(i + 1, 0, j), vid(i + 1, 0, j + 1), vid(i, 0, j + 1))
            quad(vid(i, n_div, j), vid(i, n_div, j + 1), vid(i + 1, n_div, j + 1), vid(i + 1, n_div, j))
            # -X and +X
            quad(vid(0, i, j), vid(0, i, j + 1), vid(0, i + 1, j + 1), vid(0, i + 1, j))
            quad(vid(n_div, i, j), vid(n_div, i + 1, j), vid(n_div, i + 1, j + 1), vid(n_div, i, j + 1))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_sliding_f2_voxel_oracle_and_large_offset_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 48^3 voxel oracle builds/caches on large sliding sweeps and matches NumPy at x=10,000 mm."""
    import runout.swept as swept_mod

    shift = np.array([10_000.0, -5_000.0, 2_500.0], dtype=np.float64)
    v_box, t_box = _make_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))
    t_open_inv = np.ascontiguousarray(t_box[np.arange(t_box.shape[0]) != 2][:, [0, 2, 1]], dtype=np.int32)
    # Use finely tessellated un-subdivided grid probes so Warp and NumPy evaluate the exact same points
    v_in, t_in = _make_grid_box((3.0, 3.0, 3.0), (7.0, 7.0, 7.0), n_div=4)
    v_ext, t_ext = _make_grid_box((0.0, 10.0, 2.0), (8.0, 14.0, 8.0), n_div=2)

    open_w = GpuBvhPart.from_mesh("open_inv", v_box + shift, t_open_inv, max_bvh_edge_mm=4.0, device=device)
    in_w = GpuBvhPart.from_mesh("in_probe", v_in + shift, t_in, max_bvh_edge_mm=100.0, device=device)
    ext_w = GpuBvhPart.from_mesh("ext_probe", v_ext + shift, t_ext, max_bvh_edge_mm=100.0, device=device)
    assert in_w.n_bvh_tris == in_w.n_tris

    n_pts_in = int(in_w._get_bvh_pen_pts_f64().shape[0])
    n_k_big = max(4, (32_768 + n_pts_in - 1) // n_pts_in)
    t_big = np.linspace(0.0, 30.0, n_k_big, dtype=np.float64)
    out_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    if device == "cpu":
        # Default CPU threshold avoids one-shot 48^3 grid build overhead on modest sweeps
        pens_no_grid, _ = _batched_sliding_screen([in_w], open_w, out_x, t_big)
        assert open_w._open_wn_grid_cache is None
        assert pens_no_grid[0] > 2.5
        monkeypatch.setattr(swept_mod, "_SLIDING_OPEN_WN_GRID_MIN_PT_POSES_CPU", 32_768)

    pens_w, _ = _batched_sliding_screen([in_w], open_w, out_x, t_big)
    assert open_w._open_wn_grid_cache is not None  # F2 48^3 oracle was built & cached!
    assert pens_w[0] > 2.5
    assert pens_w[-1] == pytest.approx(0.0, abs=1.0e-9)

    # Clear exterior probe reuses the cached F2 oracle and reports zero false positives
    pens_ext, cross_ext = _batched_sliding_screen([ext_w], open_w, out_x, np.array([0.0, 5.0, 10.0, 25.0]))
    assert np.allclose(pens_ext, 0.0, atol=1.0e-9)
    assert not bool(np.any(cross_ext))

    # Exact FP64 parity (< 1e-9 mm) against pure NumPy at sampled positions at x = 10,000 mm
    open_np = GpuBvhPart.from_mesh("open_inv", v_box + shift, t_open_inv, max_bvh_edge_mm=4.0, device="numpy")
    in_np = GpuBvhPart.from_mesh("in_probe", v_in + shift, t_in, max_bvh_edge_mm=100.0, device="numpy")
    t_chk = np.array([0.0, 10.0, 30.0], dtype=np.float64)
    pens_w_chk, _ = _batched_sliding_screen([in_w], open_w, out_x, t_chk)
    pens_np_chk, _ = _batched_sliding_screen([in_np], open_np, out_x, t_chk)
    assert np.allclose(pens_w_chk, pens_np_chk, atol=1.0e-9)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_bvh_pen_pts_cache_subdivision_and_geom_version_invalidation(device: str) -> None:
    """F3 cached BVH pen points keep BVH subdivision density and invalidate on transform updates."""
    v_box, t_box = _make_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))
    part = GpuBvhPart.from_mesh("sub_box", v_box, t_box, max_bvh_edge_mm=5.0, device=device)
    assert part.n_bvh_tris > part.n_tris

    pts0 = part._get_bvh_pen_pts_f64()
    assert pts0 is part._get_bvh_pen_pts_f64()  # cached hit
    assert int(pts0.shape[0]) == int(part._wp_verts_f64.shape[0]) + int(part.n_bvh_tris)
    assert int(pts0.shape[0]) > int(part.n_verts + part.n_tris)  # keeps BVH subdivision density!

    # `translate` / `set_transform` must invalidate cache and update coordinates
    part.translate((100.0, 0.0, 0.0))
    pts1 = part._get_bvh_pen_pts_f64()
    assert pts1 is not pts0
    pts1_np = pts1.numpy()
    assert float(pts1_np[:, 0].min()) == pytest.approx(100.0, abs=1.0e-9)
    assert float(pts1_np[:, 0].max()) == pytest.approx(120.0, abs=1.0e-9)

    # `from_rigid_clone` + `update_rigid_transform` must invalidate cache & reflect new pose in sliding screen
    v_obs, t_obs = _make_box((102.0, 2.0, 2.0), (108.0, 8.0, 8.0))
    obs = GpuBvhPart.from_mesh("obs", v_obs, t_obs, device=device)

    base = GpuBvhPart.from_mesh("base", v_box, t_box, max_bvh_edge_mm=5.0, device=device)
    proxy = GpuBvhPart.from_rigid_clone(base, name="proxy")
    out_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Initially at x in [0, 20]: clear of obs at x in [102, 108] at t=0
    p_before, _ = _batched_sliding_screen([proxy], obs, out_x, np.array([0.0]))
    assert p_before[0] == pytest.approx(0.0, abs=1.0e-9)

    # Move proxy rigidly onto obs (x in [100, 120]): must immediately detect penetration (no stale cache!)
    T_hit = np.eye(4, dtype=np.float64)
    T_hit[0, 3] = 100.0
    proxy.update_rigid_transform(base, T_hit)
    p_after, _ = _batched_sliding_screen([proxy], obs, out_x, np.array([0.0]))
    assert p_after[0] > 1.5


# ---------------------------------------------------------------------------
# 3. F1: Honest sampled-only caveat note when continuous sliding certification is skipped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_sliding_sampled_only_note_nonwatertight_and_watertight(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing sliding checks note sampled-only verification iff continuous certification is skipped."""
    # Watertight L-rail wrapping around moving block on both y=10 and z=0 (overlapping YZ AABBs!)
    v_rail, t_rail = _make_l_rail(x0=0.0, x1=20.0)
    rail = GpuBvhPart.from_mesh("mount_rail", v_rail, t_rail, device=device)
    assert rail.watertight is True

    # 1. Non-watertight 4-way cover -> passes with honest sampled-only caveat note
    v_nm, t_nm = _make_nonmanifold_4way_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0), boss_z_extra=2.0)
    nm_cover = GpuBvhPart.from_mesh("nm_cover", v_nm, t_nm, device=device)
    res_nm = check_removable_gpu(
        {"mount_rail": rail, "nm_cover": nm_cover},
        "nm_cover",
        (1.0, 0.0, 0.0),
        sliding=["mount_rail"],
        travel_mm=30.0,
        device=device,
    )
    assert res_nm.passed is True
    assert res_nm.n_evals > 0
    assert "sampled-only" in res_nm.note
    assert "non-watertight" in res_nm.note
    assert "nm_cover" in res_nm.note

    # 2. Clean watertight cover with manifold3d available -> continuously certified, NO caveat note
    v_wt, t_wt = _make_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))
    wt_cover = GpuBvhPart.from_mesh("wt_cover", v_wt, t_wt, device=device)
    if HAS_M3D:
        res_wt = check_removable_gpu(
            {"mount_rail": rail, "wt_cover": wt_cover},
            "wt_cover",
            (1.0, 0.0, 0.0),
            sliding=["mount_rail"],
            travel_mm=30.0,
            device=device,
        )
        assert res_wt.passed is True
        assert res_wt.n_evals > 0
        assert res_wt.note == ""

    # 3. Watertight parts when manifold3d is unavailable:
    #    - when active_ivs is non-empty (two diagonal-ramp prisms separating cleanly along +X,
    #      where opposing slanted faces overlap in X range so active_ivs = [(0, 9)] > 0)
    #      -> passes with sampled-only caveat note
    #    - when active_ivs is empty (sliding away from guide strictly behind) -> NO false caveat note
    import runout.swept as swept_mod

    monkeypatch.setattr(swept_mod, "_manifold3d_available", lambda: False)
    # G: prism 0 <= x <= 10 - z, y in [0, 10], z in [0, 10] (CCW in XZ: (0,0), (10,0), (0,10))
    def _make_xz_prism(tri_xz: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        v = np.array([[x, 0.0, z] for x, z in tri_xz] + [[x, 10.0, z] for x, z in tri_xz], dtype=np.float64)
        t = [
            [0, 1, 2],       # y=0 cap (-Y)
            [3, 5, 4],       # y=10 cap (+Y)
            [0, 4, 1], [0, 3, 4],
            [1, 5, 2], [1, 4, 5],
            [2, 3, 0], [2, 5, 3],
        ]
        return v, np.asarray(t, dtype=np.int32)

    vg_ramp, tg_ramp = _make_xz_prism([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)])
    vm_ramp, tm_ramp = _make_xz_prism([(11.0, 0.0), (20.0, 10.0), (1.0, 10.0)])
    g_ramp = GpuBvhPart.from_mesh("g_ramp", vg_ramp, tg_ramp, device=device)
    m_ramp = GpuBvhPart.from_mesh("m_ramp", vm_ramp, tm_ramp, device=device)
    assert g_ramp.watertight is True and m_ramp.watertight is True

    res_no_m3d_active = check_removable_gpu(
        {"g_ramp": g_ramp, "m_ramp": m_ramp},
        "m_ramp",
        (1.0, 0.0, 0.0),
        sliding=["g_ramp"],
        travel_mm=30.0,
        device=device,
    )
    assert res_no_m3d_active.passed is True
    assert "sampled-only" in res_no_m3d_active.note
    assert "manifold3d unavailable" in res_no_m3d_active.note

    v_behind, t_behind = _make_box((-15.0, 0.0, 0.0), (-5.0, 10.0, 10.0))
    guide_behind = GpuBvhPart.from_mesh("guide_behind", v_behind, t_behind, device=device)
    res_no_m3d_inactive = check_removable_gpu(
        {"guide_behind": guide_behind, "wt_cover": wt_cover},
        "wt_cover",
        (1.0, 0.0, 0.0),
        sliding=["guide_behind"],
        travel_mm=30.0,
        device=device,
    )
    assert res_no_m3d_inactive.passed is True
    assert res_no_m3d_inactive.note == ""


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_sliding_pose_chunking_matches_single_launch(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunking large K * n_pts / K * n_tris launches stays bit-exact with a single launch."""
    import runout.swept as swept_mod

    v_box, t_box = _make_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0))
    t_open_inv = np.ascontiguousarray(t_box[np.arange(t_box.shape[0]) != 2][:, [0, 2, 1]], dtype=np.int32)
    open_inv = GpuBvhPart.from_mesh("open_inv", v_box, t_open_inv, device=device)
    v_in, t_in = _make_box((3.0, 3.0, 3.0), (7.0, 7.0, 7.0))
    in_part = GpuBvhPart.from_mesh("in_part", v_in, t_in, device=device)
    t_vals = np.linspace(0.0, 30.0, 13, dtype=np.float64)
    out_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    ref_pen, ref_cross = _batched_sliding_screen([in_part], open_inv, out_x, t_vals)
    monkeypatch.setattr(swept_mod, "_SLIDING_MAX_LAUNCH_THREADS", 64)
    chk_pen, chk_cross = _batched_sliding_screen([in_part], open_inv, out_x, t_vals)
    assert np.array_equal(chk_pen, ref_pen)
    assert np.array_equal(chk_cross, ref_cross)


@pytest.mark.parametrize("device", DEVICES)
def test_cli_sequence_text_prints_sampled_only_note(
    device: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`runout sequence` text output prints Notes: for passing steps with a sampled-only caveat."""
    d = tmp_path / "seq_asm"
    d.mkdir()
    v_rail, t_rail = _make_l_rail(x0=0.0, x1=20.0)
    _write_obj(d / "mount_rail.obj", v_rail, t_rail)
    v_nm, t_nm = _make_nonmanifold_4way_box((0.0, 0.0, 0.0), (20.0, 10.0, 10.0), boss_z_extra=2.0)
    _write_obj(d / "nm_cover.obj", v_nm, t_nm)

    manifest = {
        "steps": [
            {
                "id": "slide_cover",
                "moving": ["nm_cover"],
                "outward": [1.0, 0.0, 0.0],
                "travel_mm": 30.0,
                "sliding": ["mount_rail"],
            }
        ]
    }
    mpath = tmp_path / "seq.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    rc = cli_main(["sequence", str(d), "--manifest", str(mpath), "--device", device])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "Notes:" in txt
    assert "slide_cover" in txt
    assert "sampled-only" in txt


# ---------------------------------------------------------------------------
# 4. PR #3 regression: multi-chunk & edge-case equivalence of _eval_axial_neighbor_z_batch
# ---------------------------------------------------------------------------


def _eval_axial_neighbor_z_scalar_ref(
    px: float,
    py: float,
    z_ref: float,
    want_below: bool,
    data: dict[str, np.ndarray],
    sel_idx: np.ndarray,
) -> float:
    if sel_idx.size == 0:
        return z_ref
    x_lo = data["x_lo"][sel_idx]
    x_hi = data["x_hi"][sel_idx]
    y_lo = data["y_lo"][sel_idx]
    y_hi = data["y_hi"][sel_idx]
    m = (px >= x_lo - 1.0e-11) & (px <= x_hi + 1.0e-11) & (py >= y_lo - 1.0e-11) & (py <= y_hi + 1.0e-11)
    if not np.any(m):
        return z_ref
    cand = sel_idx[m]
    v0x, v0y = data["v0x"][cand], data["v0y"][cand]
    v1x, v1y = data["v1x"][cand], data["v1y"][cand]
    v2x, v2y = data["v2x"][cand], data["v2y"][cand]
    a2 = data["area2"][cand]
    s0 = (v1x - v0x) * (py - v0y) - (v1y - v0y) * (px - v0x)
    s1 = (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x)
    s2 = (v0x - v2x) * (py - v2y) - (v0y - v2y) * (px - v2x)
    sgn = np.where(a2 >= 0.0, 1.0, -1.0)
    tol = -1.0e-10 * np.abs(a2)
    inside = (s0 * sgn >= tol) & (s1 * sgn >= tol) & (s2 * sgn >= tol)
    if not np.any(inside):
        return z_ref
    hit = cand[inside]
    z_vals = data["gx"][hit] * px + data["gy"][hit] * py + data["gz"][hit]
    if want_below:
        below = z_vals[z_vals < z_ref - 1.0e-11]
        return float(np.max(below)) if below.size > 0 else z_ref
    above = z_vals[z_vals > z_ref + 1.0e-11]
    return float(np.min(above)) if above.size > 0 else z_ref


def test_eval_axial_neighbor_z_batch_multichunk_and_edge_cases() -> None:
    """_eval_axial_neighbor_z_batch matches scalar reference across chunks, ties, degenerate tris, and inf."""
    rng = np.random.default_rng(12345)
    n_t = 32
    cx = rng.uniform(0.0, 10.0, n_t)
    cy = rng.uniform(0.0, 10.0, n_t)
    v0x, v0y = cx + rng.uniform(-2.5, 2.5, n_t), cy + rng.uniform(-2.5, 2.5, n_t)
    v1x, v1y = cx + rng.uniform(-2.5, 2.5, n_t), cy + rng.uniform(-2.5, 2.5, n_t)
    v2x, v2y = cx + rng.uniform(-2.5, 2.5, n_t), cy + rng.uniform(-2.5, 2.5, n_t)
    # Include a degenerate collinear triangle (area2 == 0) and a reversed-winding triangle
    v1x[0], v1y[0] = v0x[0] + 1.0, v0y[0] + 1.0
    v2x[0], v2y[0] = v0x[0] + 2.0, v0y[0] + 2.0
    # Include a triangle covering [0, 10]^2 with extreme plane z values (-inf / +inf)
    v0x[1], v0y[1], v1x[1], v1y[1], v2x[1], v2y[1] = 0.0, 0.0, 10.0, 0.0, 0.0, 10.0
    gx = rng.uniform(-0.3, 0.3, n_t)
    gy = rng.uniform(-0.3, 0.3, n_t)
    gz = rng.uniform(-5.0, 5.0, n_t)
    gx[1], gy[1], gz[1] = 0.0, 0.0, 2.0
    data = {
        "v0x": v0x,
        "v0y": v0y,
        "v1x": v1x,
        "v1y": v1y,
        "v2x": v2x,
        "v2y": v2y,
        "x_lo": np.minimum(v0x, np.minimum(v1x, v2x)),
        "x_hi": np.maximum(v0x, np.maximum(v1x, v2x)),
        "y_lo": np.minimum(v0y, np.minimum(v1y, v2y)),
        "y_hi": np.maximum(v0y, np.maximum(v1y, v2y)),
        "area2": (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x),
        "gx": gx,
        "gy": gy,
        "gz": gz,
    }
    sel = np.arange(0, n_t, dtype=np.int32)

    # Empty px and empty sel_idx
    empty_f = np.zeros(0, dtype=np.float64)
    assert _eval_axial_neighbor_z_batch(empty_f, empty_f, empty_f, True, data, sel).size == 0
    z_in = np.array([1.5, -2.5], dtype=np.float64)
    out_empty_sel = _eval_axial_neighbor_z_batch(
        np.array([1.0, 2.0]), np.array([1.0, 2.0]), z_in, False, data, np.zeros(0, dtype=np.int32)
    )
    assert np.array_equal(out_empty_sel, z_in)
    assert out_empty_sel is not z_in

    # Random + edge/vertex/tie/inf points across multi-chunk boundaries
    n_p = 45
    px = np.concatenate([rng.uniform(-1.0, 11.0, n_p), np.array([0.0, 5.0, 2.0, 2.0, 2.0])])
    py = np.concatenate([rng.uniform(-1.0, 11.0, n_p), np.array([0.0, 0.0, 2.0, 2.0, 2.0])])
    zr = np.concatenate([rng.uniform(-6.0, 6.0, n_p), np.array([2.0, 2.0 + 1.0e-12, 2.0 - 1.0e-12, np.inf, -np.inf])])

    for want_below in (True, False):
        ref = np.array(
            [_eval_axial_neighbor_z_scalar_ref(float(px[i]), float(py[i]), float(zr[i]), want_below, data, sel) for i in range(px.size)],
            dtype=np.float64,
        )
        # Default single chunk, small multi-chunk (chunk=3), and forced chunk=1 (max_cells < sel.size)
        for max_cells in (1 << 21, n_t * 3, 1):
            got = _eval_axial_neighbor_z_batch(px, py, zr, want_below, data, sel, max_cells=max_cells)
            assert np.array_equal(got, ref), f"Mismatch for want_below={want_below}, max_cells={max_cells}"
