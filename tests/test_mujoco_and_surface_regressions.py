"""Permanent regression tests for MuJoCo Warp bridge behavior, clash export, and packaging metadata."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import runout.mujoco as rm
from runout import GpuBvhPart
from runout.cli import main
from runout.mesh_io import load_stl, write_binary_stl
from runout.runtime import warp_available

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


def _parse_json(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return parsed


# =============================================================================
# Shipped MuJoCo insertion example explicit yaw-damping stability
# =============================================================================


def test_insertion_example_yaw_damping_is_numerically_stable() -> None:
    ex_path = _REPO_ROOT / "examples" / "mujoco_warp_insertion.py"
    assert ex_path.is_file()
    src = ex_path.read_text(encoding="utf-8")

    m = re.search(r"tz\s*=\s*wp\.float32\(([+-]?[0-9.eE+-]+)\)\s*\*\s*om\[2\]", src)
    assert m is not None, "Could not locate yaw-damping line in examples/mujoco_warp_insertion.py"
    gain = float(m.group(1))
    assert gain < 0.0, f"Expected negative damping gain, got {gain}"

    # Verify discrete explicit Euler stability bound |gain| * dt / I_zz < 2.0 (with large safety margin)
    # Exact solid-cylinder inertia for shaft (R=10.25 mm, L=42 mm, steel rho=7850 kg/m^3, dt=0.001 s)
    r_m = 0.01025
    l_m = 0.042
    rho = 7850.0
    dt = 0.001
    mass_kg = rho * math.pi * (r_m ** 2) * l_m
    i_zz = 0.5 * mass_kg * (r_m ** 2)
    step_ratio = abs(gain) * dt / i_zz
    assert step_ratio < 0.5, (
        f"Explicit yaw-damping ratio |gain|*dt/I_zz = {step_ratio:.3f} is unsafe (unstable >= 2.0)"
    )


# =============================================================================
# Material mixing parity across mujoco-warp 4.0.x (solmix) & 4.1.0+
# =============================================================================


def test_material_mixing_40x_and_410_priority_solref_parity() -> None:
    # 1. Model WITH geom_solmix (mujoco-warp 4.0.0 / 4.0.1):
    # Under priority p1 > p2, if either geom has direct solref (solref[0] <= 0), 4.0.x uses elementwise min.
    mj_40x = SimpleNamespace(
        npair=0,
        geom_priority=np.array([1, 0], dtype=np.int32),
        geom_condim=np.array([3, 4], dtype=np.int32),
        geom_solmix=np.array([1.0, 1.0], dtype=np.float64),
        geom_friction=np.array([[0.3, 0.01, 0.001], [0.7, 0.02, 0.002]], dtype=np.float64),
        geom_solref=np.array([[0.02, 1.0], [-3000.0, -50.0]], dtype=np.float64),
        geom_solimp=np.array([[0.8, 0.9, 0.001, 0.5, 2.0], [0.95, 0.99, 0.002, 0.5, 2.0]], dtype=np.float64),
    )
    _, _, cd_40, fr_40, sr_40, _, si_40, _ = rm._resolve_pair_material(
        rm.ContactPairSpec(0, 1), 0, 1, mj_40x, None
    )
    assert cd_40 == 3
    assert fr_40[0] == pytest.approx(0.3)
    assert si_40[0] == pytest.approx(0.8)
    assert sr_40 == pytest.approx((-3000.0, -50.0))

    # 2. Model WITHOUT geom_solmix (mujoco-warp >= 4.1.0):
    # Under priority p1 > p2, 4.1.0 copies the higher-priority geom's solref verbatim!
    mj_410 = SimpleNamespace(
        npair=0,
        geom_priority=np.array([1, 0], dtype=np.int32),
        geom_condim=np.array([3, 4], dtype=np.int32),
        geom_friction=np.array([[0.3, 0.01, 0.001], [0.7, 0.02, 0.002]], dtype=np.float64),
        geom_solref=np.array([[0.02, 1.0], [-3000.0, -50.0]], dtype=np.float64),
        geom_solimp=np.array([[0.8, 0.9, 0.001, 0.5, 2.0], [0.95, 0.99, 0.002, 0.5, 2.0]], dtype=np.float64),
    )
    _, _, cd_41, fr_41, sr_41, _, si_41, _ = rm._resolve_pair_material(
        rm.ContactPairSpec(0, 1), 0, 1, mj_410, None
    )
    assert cd_41 == 3
    assert fr_41[0] == pytest.approx(0.3)
    assert si_41[0] == pytest.approx(0.8)
    assert sr_41 == pytest.approx((0.02, 1.0))

    # Reverse priority p2 > p1 on 4.1.0: geom 1 wins verbatim even if geom 0 is direct
    mj_410.geom_priority = np.array([0, 2], dtype=np.int32)
    mj_410.geom_solref = np.array([[-2000.0, -40.0], [0.05, 0.5]], dtype=np.float64)
    _, _, cd_rev, fr_rev, sr_rev, _, si_rev, _ = rm._resolve_pair_material(
        rm.ContactPairSpec(0, 1), 0, 1, mj_410, None
    )
    assert cd_rev == 4
    assert fr_rev[0] == pytest.approx(0.7)
    assert si_rev[0] == pytest.approx(0.95)
    assert sr_rev == pytest.approx((0.05, 0.5))

    # Equal priority on 4.1.0 with mixed direct still takes elementwise min
    mj_410.geom_priority = np.array([0, 0], dtype=np.int32)
    mj_410.geom_solref = np.array([[0.02, 1.0], [-3000.0, -50.0]], dtype=np.float64)
    _, _, _, _, sr_eq, _, _, _ = rm._resolve_pair_material(
        rm.ContactPairSpec(0, 1), 0, 1, mj_410, None
    )
    assert sr_eq == pytest.approx((-3000.0, -50.0))

    # Equal priority on 4.1.0 with both standard averages with mix=0.5
    mj_410.geom_solref = np.array([[0.02, 1.0], [0.06, 2.0]], dtype=np.float64)
    _, _, _, _, sr_avg, _, _, _ = rm._resolve_pair_material(
        rm.ContactPairSpec(0, 1), 0, 1, mj_410, None
    )
    assert sr_avg == pytest.approx((0.04, 1.5))


# =============================================================================
# Sleep guard matches only runout-tagged contacts (suppress_native_pairs=False)
# =============================================================================


@pytest.mark.skipif(not warp_available(), reason="Warp unavailable")
def test_sleep_guard_preserves_runout_when_native_contacts_exist() -> None:
    import warp as wp

    wp.init()
    va, ta = _box_mesh((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
    vb, tb = _box_mesh((-6.0, -6.0, -10.0), (6.0, 6.0, 10.0))
    pa = GpuBvhPart.from_mesh("mj_a", va, ta, device="cpu")
    pb = GpuBvhPart.from_mesh("mj_b", vb, tb, device="cpu")

    br = rm.RunoutMjWarpBridge.from_ids(
        pa, pb, 0, 1, body_a=0, body_b=1, nworld=2, suppress_native_pairs=False
    )

    _vec5 = rm._vec5
    naconmax = 128
    # Pre-seed 4 native MuJoCo contacts (2 per world) on the SAME geom pair (0, 1) with native geomcollisionid 0..1
    geom_init = np.zeros((naconmax, 2), dtype=np.int32)
    world_init = np.zeros(naconmax, dtype=np.int32)
    type_init = np.zeros(naconmax, dtype=np.int32)
    gcid_init = np.zeros(naconmax, dtype=np.int32)
    for idx, (w, lid) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        geom_init[idx] = [0, 1]
        world_init[idx] = w
        type_init[idx] = 1  # ContactType.CONSTRAINT
        gcid_init[idx] = lid  # Native collision index (< _RUNOUT_GEOMCOLLISIONID_BASE)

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
        geom=wp.array(geom_init, dtype=wp.vec2i, device="cpu"),
        efc_address=wp.full((naconmax, 6), -1, dtype=wp.int32, device="cpu"),
        worldid=wp.array(world_init, dtype=wp.int32, device="cpu"),
        type=wp.array(type_init, dtype=wp.int32, device="cpu"),
        geomcollisionid=wp.array(gcid_init, dtype=wp.int32, device="cpu"),
        adhesion=wp.zeros(naconmax, dtype=wp.float32, device="cpu"),
    )
    xpos = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.019]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.019]],
        ],
        dtype=np.float32,
    )
    xquat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 2, 1))
    d = SimpleNamespace(
        nworld=2,
        naconmax=naconmax,
        nacon=wp.array(np.array([4], dtype=np.int32), dtype=wp.int32, device="cpu"),
        xpos=wp.array(xpos, dtype=wp.vec3f, device="cpu"),
        xquat=wp.array(xquat, dtype=wp.quatf, device="cpu"),
        contact=contact,
    )
    m_sleep = SimpleNamespace(opt=SimpleNamespace(enableflags=rm._sleep_enable_bit()))

    # Pass 1: native contacts MUST NOT suppress runout contacts!
    br.contactfilter(m_sleep, d)
    n_pass1 = int(d.nacon.numpy()[0])
    assert n_pass1 > 4, f"Sleep guard dropped runout contacts on pass 1 (nacon={n_pass1})"

    gcids = d.contact.geomcollisionid.numpy()[:n_pass1]
    assert np.all(gcids[:4] < rm._RUNOUT_GEOMCOLLISIONID_BASE)
    assert np.all(
        (gcids[4:] >= rm._RUNOUT_GEOMCOLLISIONID_BASE) & (gcids[4:] < rm._RUNOUT_GEOMCOLLISIONID_LIMIT)
    )
    wids_rn = d.contact.worldid.numpy()[4:n_pass1]
    assert int(np.sum(wids_rn == 0)) > 0
    assert int(np.sum(wids_rn == 1)) > 0

    # Pass 2: incremental sleep pass without zeroing nacon MUST deduplicate runout contacts!
    br.contactfilter(m_sleep, d)
    n_pass2 = int(d.nacon.numpy()[0])
    assert n_pass2 == n_pass1, f"Sleep pass 2 duplicated runout contacts: {n_pass1} -> {n_pass2}"


# =============================================================================
# export-clash skips non-manifold pairs and preserves valid exports & JSON
# =============================================================================


@pytest.mark.skipif(not _HAS_MANIFOLD3D, reason="manifold3d not installed")
@pytest.mark.parametrize("device", _DEVICES)
def test_export_clash_records_skipped_open_pairs_without_aborting(
    device: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not _manifold3d_available():
        pytest.skip("manifold3d blocked in current run")

    va, ta = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    # Closed deep clash with box_a (volume = 2 * 8 * 8 = 128 mm^3)
    vc, tc = _box_mesh((8.0, 1.0, 1.0), (18.0, 9.0, 9.0))
    # Open shell penetrating box_a on -X face (remove +X face indices 8, 9)
    vo, to_full = _box_mesh((-8.0, 1.0, 1.0), (2.0, 9.0, 9.0))
    to_open = np.vstack([to_full[:6], to_full[8:]])  # remove -Y or +X face -> open shell

    fa = write_binary_stl(tmp_path / "box_a.stl", va, ta)
    fc = write_binary_stl(tmp_path / "closed_deep.stl", vc, tc)
    fo = write_binary_stl(tmp_path / "open_pen.stl", vo, to_open)

    # Case 1: check with ONLY an open penetrating pair + --export-clash -> rc 1 + complete JSON + skipped entry
    stl_only_open = tmp_path / "clash_only_open.stl"
    rc1 = main(["check", str(fa), str(fo), "--export-clash", str(stl_only_open), "--device", device, "--json"])
    cap1 = capsys.readouterr()
    assert rc1 == 1, f"Expected rc 1, got {rc1}; err={cap1.err!r}"
    d1 = _parse_json(cap1.out)
    assert d1["passed"] is False
    assert d1["clash_export"] is not None
    assert d1["clash_export"]["path"] is None
    assert d1["clash_export"]["n_pairs"] == 0
    assert d1["clash_export"]["n_triangles"] == 0
    assert len(d1["clash_export"]["skipped"]) == 1
    sk1 = d1["clash_export"]["skipped"][0]
    assert {sk1["part_a"], sk1["part_b"]} == {"box_a", "open_pen"}
    assert "non-manifold" in sk1["reason"].lower() or "open" in sk1["reason"].lower()
    assert not stl_only_open.exists()

    # Case 2: check with MIXED valid watertight clash + open penetrating pair ->
    # rc 1 + valid JSON + clash STL written for watertight pair + open pair recorded in skipped!
    stl_mixed = tmp_path / "clash_mixed.stl"
    rc2 = main(
        ["check", str(fa), str(fc), str(fo), "--export-clash", str(stl_mixed), "--device", device, "--json"]
    )
    cap2 = capsys.readouterr()
    assert rc2 == 1, f"Expected rc 1, got {rc2}; err={cap2.err!r}"
    d2 = _parse_json(cap2.out)
    assert d2["passed"] is False
    ce2 = d2["clash_export"]
    assert ce2 is not None
    assert ce2["path"] == str(stl_mixed)
    assert ce2["n_pairs"] == 1
    assert ce2["n_triangles"] >= 12
    assert ce2["volume_mm3"] == pytest.approx(128.0, rel=1.0e-4)
    assert len(ce2["skipped"]) == 1
    assert {ce2["skipped"][0]["part_a"], ce2["skipped"][0]["part_b"]} == {"box_a", "open_pen"}
    assert stl_mixed.is_file()
    v_stl, t_stl = load_stl(stl_mixed)
    assert v_stl.shape[0] >= 8 and t_stl.shape[0] >= 12

    # Case 3: Human-readable (non-JSON) output with mixed & open-only clashes prints Clash skip cleanly
    rc3 = main(["check", str(fa), str(fo), "--export-clash", str(stl_only_open), "--device", device])
    cap3 = capsys.readouterr()
    assert rc3 == 1
    assert "Clash STL:" in cap3.out
    assert "Clash skip:" in cap3.out

    # Case 4: pair with open penetrating pair + --export-clash -> rc 1 + complete JSON + skipped entry
    stl_pair = tmp_path / "clash_pair_open.stl"
    rc4 = main(["pair", str(fa), str(fo), "--export-clash", str(stl_pair), "--device", device, "--json"])
    cap4 = capsys.readouterr()
    assert rc4 == 1
    d4 = _parse_json(cap4.out)
    assert d4["passed"] is False
    assert d4["clash_export"] is not None
    assert d4["clash_export"]["path"] is None
    assert d4["clash_export"]["n_pairs"] == 0
    assert len(d4["clash_export"]["skipped"]) == 1
    assert not stl_pair.exists()


# =============================================================================
# pyproject.toml [mujoco] Python >= 3.11 marker & README documentation
# =============================================================================


def test_pyproject_mujoco_extra_markers_and_readme_notes() -> None:
    pyproject_path = _REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    raw = pyproject_path.read_text(encoding="utf-8")

    if sys.version_info >= (3, 11):
        import tomllib

        meta = tomllib.loads(raw)
        mj_deps = meta["project"]["optional-dependencies"]["mujoco"]
        step_deps = meta["project"]["optional-dependencies"]["step"]
    else:
        m = re.search(r"mujoco\s*=\s*\[([^\]]+)\]", raw, re.DOTALL)
        assert m is not None
        mj_deps = re.findall(r'"([^"]+)"', m.group(1))
        ms = re.search(r"step\s*=\s*\[([^\]]+)\]", raw, re.DOTALL)
        assert ms is not None
        step_deps = re.findall(r'"([^"]+)"', ms.group(1))

    assert len(mj_deps) >= 2
    for req in mj_deps:
        assert "python_version" in req and "3.11" in req, (
            f"Missing Python >= 3.11 environment marker on mujoco extra entry: {req!r}"
        )
    assert len(step_deps) >= 1
    for req in step_deps:
        assert "python_version" in req and "3.12" in req, (
            f"Missing Python >= 3.12 environment marker on step extra entry: {req!r}"
        )

    readme_txt = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "3.11" in readme_txt and "runout[mujoco]" in readme_txt
    assert "3.12" in readme_txt and "runout[step]" in readme_txt
    assert "overlap_mm3" in readme_txt and "nan" in readme_txt.lower()
    # Keep invariant: zero relative links in README.md
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_txt):
        assert target.startswith(("https://", "http://", "#"))


# =============================================================================
# CI real mujoco-warp CPU job & CPU-runnable real mujoco_warp tests
# =============================================================================


def test_ci_and_bridge_cover_real_mujoco_warp_cpu() -> None:
    ci_path = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if ci_path.is_file():
        ci_txt = ci_path.read_text(encoding="utf-8")
        assert "test-mujoco-cpu" in ci_txt
        assert '"4.0.1"' in ci_txt and '"4.1.0"' in ci_txt
        assert "mujoco_warp_insertion.py --allow-cpu --nworld 2 --steps 600" in ci_txt
        if importlib.util.find_spec("yaml") is not None:
            import yaml

            parsed = yaml.safe_load(ci_txt)
            assert "test-mujoco-cpu" in parsed["jobs"]
            job = parsed["jobs"]["test-mujoco-cpu"]
            assert job["strategy"]["matrix"]["mjw-version"] == ["4.0.1", "4.1.0"]

    bridge_test_txt = (_REPO_ROOT / "tests" / "test_mujoco_bridge.py").read_text(encoding="utf-8")
    assert "_SKIP_CPU_MJWARP" in bridge_test_txt
    assert "test_real_mjwarp_box_on_box_contact_and_pose_layout" in bridge_test_txt
    assert "test_real_mjwarp_sleep_dedup_suppress_true_and_false" in bridge_test_txt
    assert "graph_conditional" in bridge_test_txt
    assert "test_real_mjwarp_material_mixing_parity" in bridge_test_txt
    assert "test_real_mjwarp_insertion_example_cpu_smoke" in bridge_test_txt
