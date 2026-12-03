"""Self-contained zero-copy MuJoCo Warp + ``runout.mujoco`` concave insertion example.

Generates a watertight concave chamfered blind-bore housing and matching chamfered
shaft purely in NumPy (zero external CAD dependencies), attaches ``runout`` exact-CAD
GPU contact to stock ``mujoco_warp`` in 5 lines via :func:`runout.mujoco.attach_mujoco_warp`,
and runs a 16-world parallel 6-DOF closed-loop insertion with blind RCC compliance.

When ``mujoco``, ``mujoco_warp``, or CUDA are not installed, prints an informative setup
guide, validates the generated CAD meshes locally, and exits non-zero (code 1).

Usage
-----
    python examples/mujoco_warp_insertion.py --nworld 16 --steps 1500
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import runout
from runout.mujoco import (
    ContactPairSpec,
    attach_mujoco_warp,
    inspect_contacts,
    mujoco_available,
    mujoco_warp_available,
)

# Geometry constants (millimeters)
HOUSING_R_OUT_MM: float = 22.0
HOUSING_H_MM: float = 50.0
HOUSING_R_BORE_MM: float = 10.50
HOUSING_R_CHAMFER_MM: float = 15.50
HOUSING_CHAMFER_H_MM: float = 5.0
Z_STOP_MM: float = 12.0

SHAFT_R_MM: float = 10.25  # 0.25 mm radial bore clearance
SHAFT_TIP_R_MM: float = 8.25
SHAFT_CHAMFER_H_MM: float = 2.0
SHAFT_LEN_MM: float = 42.0


def _revolve_closed_profile(
    rz_points: list[tuple[float, float]],
    n_seg: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a closed 2D ``(r, z)`` profile around ``+Z`` into a watertight outward mesh.

    The first and last points must lie on the Z axis (``r == 0.0``), tracing the outer
    boundary in counter-clockwise order in the ``(r, z)`` half-plane so triangle normals
    point strictly outward.
    """
    if len(rz_points) < 3:
        raise ValueError("Closed profile requires at least 3 (r, z) points")
    if abs(rz_points[0][0]) > 1.0e-12 or abs(rz_points[-1][0]) > 1.0e-12:
        raise ValueError("First and last profile points must lie on the Z axis (r == 0)")

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    ca = np.cos(angles)
    sa = np.sin(angles)

    verts: list[tuple[float, float, float]] = []
    ring_ids: list[int | list[int]] = []

    for r, z in rz_points:
        if r <= 1.0e-12:
            vid = len(verts)
            verts.append((0.0, 0.0, float(z)))
            ring_ids.append(vid)
        else:
            ids: list[int] = []
            for k in range(n_seg):
                ids.append(len(verts))
                verts.append((float(r * ca[k]), float(r * sa[k]), float(z)))
            ring_ids.append(ids)

    tris: list[tuple[int, int, int]] = []
    for i in range(len(ring_ids) - 1):
        a = ring_ids[i]
        b = ring_ids[i + 1]
        if isinstance(a, int) and isinstance(b, list):
            # Bottom fan from axis point a -> ring b
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((a, b[kn], b[k]))
        elif isinstance(a, list) and isinstance(b, int):
            # Top fan from ring a -> axis point b
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((a[k], a[kn], b))
        elif isinstance(a, list) and isinstance(b, list):
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((a[k], a[kn], b[kn]))
                tris.append((a[k], b[kn], b[k]))

    v_arr = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    t_arr = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))

    # Guarantee strictly positive signed volume (outward normals)
    v0 = v_arr[t_arr[:, 0]]
    v1 = v_arr[t_arr[:, 1]]
    v2 = v_arr[t_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        t_arr = np.ascontiguousarray(t_arr[:, [0, 2, 1]], dtype=np.int32)
    return v_arr, t_arr


def _subdivide_segment(
    p0: tuple[float, float], p1: tuple[float, float], n_sub: int
) -> list[tuple[float, float]]:
    return [
        (
            p0[0] + (p1[0] - p0[0]) * (k / n_sub),
            p0[1] + (p1[1] - p0[1]) * (k / n_sub),
        )
        for k in range(1, n_sub + 1)
    ]


def build_chamfered_housing_mesh(n_seg: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight concave housing with 45 deg entry chamfer and blind stop at Z = 12 mm."""
    z_chamf_bot = HOUSING_H_MM - HOUSING_CHAMFER_H_MM
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    pts += _subdivide_segment((0.0, 0.0), (HOUSING_R_OUT_MM, 0.0), 3)
    pts += _subdivide_segment((HOUSING_R_OUT_MM, 0.0), (HOUSING_R_OUT_MM, HOUSING_H_MM), 6)
    pts += _subdivide_segment((HOUSING_R_OUT_MM, HOUSING_H_MM), (HOUSING_R_CHAMFER_MM, HOUSING_H_MM), 2)
    pts += _subdivide_segment(
        (HOUSING_R_CHAMFER_MM, HOUSING_H_MM), (HOUSING_R_BORE_MM, z_chamf_bot), 5
    )
    pts += _subdivide_segment((HOUSING_R_BORE_MM, z_chamf_bot), (HOUSING_R_BORE_MM, Z_STOP_MM), 8)
    pts += _subdivide_segment((HOUSING_R_BORE_MM, Z_STOP_MM), (0.0, Z_STOP_MM), 3)
    return _revolve_closed_profile(pts, n_seg=n_seg)


def build_chamfered_shaft_mesh(n_seg: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight chamfered cylindrical shaft (tip at Z = 0, length = 42 mm)."""
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    pts += _subdivide_segment((0.0, 0.0), (SHAFT_TIP_R_MM, 0.0), 3)
    pts += _subdivide_segment((SHAFT_TIP_R_MM, 0.0), (SHAFT_R_MM, SHAFT_CHAMFER_H_MM), 4)
    pts += _subdivide_segment((SHAFT_R_MM, SHAFT_CHAMFER_H_MM), (SHAFT_R_MM, SHAFT_LEN_MM), 10)
    pts += _subdivide_segment((SHAFT_R_MM, SHAFT_LEN_MM), (0.0, SHAFT_LEN_MM), 3)
    return _revolve_closed_profile(pts, n_seg=n_seg)


def _euler_xyz_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    q = np.array(
        [
            cz * cy * cx + sz * sy * sx,
            cz * cy * sx - sz * sy * cx,
            cz * sy * cx + sz * cy * sx,
            sz * cy * cx - cz * sy * sx,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ],
        dtype=np.float64,
    )


def _generate_init_qpos(nworld: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    qpos = np.zeros((nworld, 7), dtype=np.float32)
    for w in range(nworld):
        r_mm = float(rng.uniform(0.8, 2.4))
        theta = 2.0 * math.pi * (w / max(1, nworld)) + float(rng.uniform(-0.2, 0.2))
        dx_mm = r_mm * math.cos(theta)
        dy_mm = r_mm * math.sin(theta)
        z_mm = float(rng.uniform(HOUSING_H_MM + 0.8, HOUSING_H_MM + 2.2))
        roll_deg = float(rng.uniform(-2.8, 2.8))
        pitch_deg = float(rng.uniform(-2.8, 2.8))
        yaw_deg = float(rng.uniform(-180.0, 180.0))
        q = _euler_xyz_to_quat_wxyz(roll_deg, pitch_deg, yaw_deg)
        qpos[w, 0:3] = np.array([dx_mm, dy_mm, z_mm], dtype=np.float64) * 1.0e-3
        qpos[w, 3:7] = q.astype(np.float32)
    return qpos


def _build_scene_xml(housing_stl: Path, shaft_stl: Path, dt: float) -> str:
    return f"""<mujoco model="runout_mjwarp_insertion">
  <compiler angle="degree"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <asset>
    <mesh name="housing_mesh" file="{housing_stl.resolve()}" scale="0.001 0.001 0.001" inertia="exact"/>
    <mesh name="shaft_mesh"   file="{shaft_stl.resolve()}"   scale="0.001 0.001 0.001" inertia="exact"/>
  </asset>
  <worldbody>
    <body name="housing" pos="0 0 0">
      <geom name="housing_geom" type="mesh" mesh="housing_mesh"
            friction="0.15 0.005 0.0001" solref="0.004 1.0" solimp="0.92 0.98 0.0005 0.5 2.0"/>
    </body>
    <body name="shaft" pos="0 0 0.055">
      <freejoint name="shaft_free"/>
      <geom name="shaft_geom" type="mesh" mesh="shaft_mesh" density="7850"
            friction="0.15 0.005 0.0001" solref="0.004 1.0" solimp="0.92 0.98 0.0005 0.5 2.0"/>
    </body>
  </worldbody>
</mujoco>"""


_CONTROLLER_KERNEL: Any = None


def _get_controller_kernel() -> Any:
    global _CONTROLLER_KERNEL
    if _CONTROLLER_KERNEL is not None:
        return _CONTROLLER_KERNEL

    import warp as wp

    @wp.func
    def _quat_to_mat_wxyz(q: wp.quatf) -> wp.mat33f:
        q00 = q[0] * q[0]
        q01 = q[0] * q[1]
        q02 = q[0] * q[2]
        q03 = q[0] * q[3]
        q11 = q[1] * q[1]
        q12 = q[1] * q[2]
        q13 = q[1] * q[3]
        q22 = q[2] * q[2]
        q23 = q[2] * q[3]
        q33 = q[3] * q[3]
        return wp.mat33f(
            q00 + q11 - q22 - q33,
            wp.float32(2.0) * (q12 - q03),
            wp.float32(2.0) * (q13 + q02),
            wp.float32(2.0) * (q12 + q03),
            q00 - q11 + q22 - q33,
            wp.float32(2.0) * (q23 - q01),
            wp.float32(2.0) * (q13 - q02),
            wp.float32(2.0) * (q23 + q01),
            q00 - q11 - q22 + q33,
        )

    @wp.kernel
    def _blind_rcc_controller(
        xpos: wp.array2d(dtype=wp.vec3f),
        xquat: wp.array2d(dtype=wp.quatf),
        qvel: wp.array2d(dtype=wp.float32),
        bid: wp.int32,
        mass: wp.float32,
        xfrc_applied: wp.array2d(dtype=wp.spatial_vector),
    ) -> None:
        """Blind 6-DOF RCC compliance controller (no knowledge of bore/stop geometry)."""
        w = wp.tid()
        pos = xpos[w, bid]
        R = _quat_to_mat_wxyz(xquat[w, bid])
        v = wp.vec3f(qvel[w, 0], qvel[w, 1], qvel[w, 2])
        om = R * wp.vec3f(qvel[w, 3], qvel[w, 4], qvel[w, 5])

        fx = wp.float32(-45.0) * pos[0] - wp.float32(8.0) * v[0]
        fy = wp.float32(-45.0) * pos[1] - wp.float32(8.0) * v[1]
        fz_cmd = wp.clamp(
            wp.float32(80.0) * (wp.float32(-0.040) - v[2]) - wp.float32(4.0),
            wp.float32(-4.5),
            wp.float32(4.5),
        )
        fz = fz_cmd + mass * wp.float32(9.81)

        z_axis = wp.vec3f(R[0, 2], R[1, 2], R[2, 2])
        tilt_err = wp.cross(z_axis, wp.vec3f(0.0, 0.0, 1.0))
        tx = wp.float32(2.8) * tilt_err[0] - wp.float32(0.025) * om[0]
        ty = wp.float32(2.8) * tilt_err[1] - wp.float32(0.025) * om[1]
        tz = wp.float32(-0.002) * om[2]
        xfrc_applied[w, bid] = wp.spatial_vector(fx, fy, fz, tx, ty, tz)

    _CONTROLLER_KERNEL = _blind_rcc_controller
    return _CONTROLLER_KERNEL


def run_insertion_demo(
    nworld: int = 16,
    steps: int = 1500,
    dt: float = 0.001,
    seed: int = 7,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    """Run the 16-world chamfered housing + shaft insertion demo (or gracefully report missing deps)."""
    hv, ht = build_chamfered_housing_mesh(n_seg=64)
    sv, st = build_chamfered_shaft_mesh(n_seg=64)

    if not mujoco_available() or not mujoco_warp_available():
        missing = [
            pkg
            for pkg, ok in (("mujoco", mujoco_available()), ("mujoco-warp", mujoco_warp_available()))
            if not ok
        ]
        dev = runout.resolve_device()
        ph = runout.GpuBvhPart.from_mesh("housing", hv, ht, device=dev)
        ps = runout.GpuBvhPart.from_mesh("shaft", sv, st, device=dev)
        print(
            f"[runout.mujoco example] Optional MuJoCo dependencies not installed ({', '.join(missing)}).\n"
            '  Install with: pip install "runout[mujoco]"\n'
            f"  Generated CAD meshes validated on device={dev!r}: "
            f"housing={ht.shape[0]} tris (watertight={ph.watertight}), "
            f"shaft={st.shape[0]} tris (watertight={ps.watertight})."
        )
        return {
            "status": "skipped_missing_mujoco",
            "missing": missing,
            "housing_tris": int(ht.shape[0]),
            "shaft_tris": int(st.shape[0]),
        }

    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.init()
    if not wp.is_cuda_available() and not allow_cpu:
        print(
            "[runout.mujoco example] CUDA GPU not available on this host.\n"
            "  Run on a CUDA GPU for full mujoco_warp acceleration (or pass --allow-cpu)."
        )
        return {"status": "skipped_no_cuda"}

    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    t0 = time.perf_counter()

    housing_part = runout.GpuBvhPart.from_mesh(
        "housing", hv, ht, bvh_constructor="sah", device=dev
    )
    shaft_part = runout.GpuBvhPart.from_mesh(
        "shaft", sv, st, bvh_constructor="sah", device=dev
    )

    with tempfile.TemporaryDirectory(prefix="runout_mjwarp_ex_") as tmpdir:
        tmp = Path(tmpdir)
        h_stl = tmp / "housing.stl"
        s_stl = tmp / "shaft.stl"
        runout.write_binary_stl(h_stl, hv, ht)
        runout.write_binary_stl(s_stl, sv, st)

        mj_model = mujoco.MjModel.from_xml_string(_build_scene_xml(h_stl, s_stl, dt))
        mjw_model = mjw.put_model(mj_model)
        mjw_data = mjw.make_data(mj_model, nworld=nworld, nconmax=32, njmax=128)

        # 5-line drop-in exact-CAD contact setup (auto-suppresses native convex hull for this pair!)
        bridge = attach_mujoco_warp(
            mj_model,
            mjw_model,
            parts={"housing_geom": housing_part, "shaft_geom": shaft_part},
            pairs=[ContactPairSpec("housing_geom", "shaft_geom")],
            nworld=nworld,
            part_unit="mm",
        )

        shaft_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "shaft"))
        shaft_mass = float(mj_model.body_mass[shaft_bid])
        controller_kernel = _get_controller_kernel()

        init_qpos = _generate_init_qpos(nworld, seed=seed)
        mjw_data.qpos.assign(init_qpos)
        mjw_data.qvel.zero_()
        mjw_data.xfrc_applied.zero_()
        mjw.forward(mjw_model, mjw_data)

        # Warmup 2 steps before capturing CUDA Graph
        for _ in range(2):
            wp.launch(
                controller_kernel,
                dim=nworld,
                inputs=[mjw_data.xpos, mjw_data.xquat, mjw_data.qvel, shaft_bid, shaft_mass, mjw_data.xfrc_applied],
                device=dev,
            )
            mjw.step(mjw_model, mjw_data)
        wp.synchronize()

        # Reset and run timed rollout
        mjw_data.qpos.assign(init_qpos)
        mjw_data.qvel.zero_()
        mjw_data.xfrc_applied.zero_()
        mjw_data.time.zero_()
        bridge.reset_diagnostics()
        mjw.forward(mjw_model, mjw_data)

        if wp.is_cuda_available():
            with wp.ScopedCapture() as cap:
                wp.launch(
                    controller_kernel,
                    dim=nworld,
                    inputs=[mjw_data.xpos, mjw_data.xquat, mjw_data.qvel, shaft_bid, shaft_mass, mjw_data.xfrc_applied],
                    device=dev,
                )
                mjw.step(mjw_model, mjw_data)
            graph = cap.graph
            for _ in range(steps):
                wp.capture_launch(graph)
        else:
            for _ in range(steps):
                wp.launch(
                    controller_kernel,
                    dim=nworld,
                    inputs=[mjw_data.xpos, mjw_data.xquat, mjw_data.qvel, shaft_bid, shaft_mass, mjw_data.xfrc_applied],
                    device=dev,
                )
                mjw.step(mjw_model, mjw_data)

        mjw.forward(mjw_model, mjw_data)
        wp.synchronize()
        wall_s = time.perf_counter() - t0

        stats = inspect_contacts(mjw_data, bridge, managed_only=True)
        final_pos_m = np.asarray(mjw_data.xpos.numpy()[:, shaft_bid, :], dtype=np.float64)
        final_quat = np.asarray(mjw_data.xquat.numpy()[:, shaft_bid, :], dtype=np.float64)

        # Independent exact FP64 CAD audit of final seated poses
        transforms = np.zeros((nworld, 4, 4), dtype=np.float64)
        transforms[:, 3, 3] = 1.0
        for w in range(nworld):
            transforms[w, :3, :3] = _quat_wxyz_to_mat(final_quat[w])
            transforms[w, :3, 3] = final_pos_m[w] * 1.0e3
        cad_audit = runout.pair_distance_poses_gpu(
            shaft_part, housing_part, transforms, exact=True, check_penetration=True
        )
        pen_um = np.array([float(r.max_penetration_mm) * 1.0e3 for r in cad_audit], dtype=np.float64)
        z_err_um = np.abs(final_pos_m[:, 2] * 1.0e3 - Z_STOP_MM) * 1.0e3
        n_seated = int(np.sum((z_err_um < 150.0) & (pen_um < 200.0)))

        print(
            f"Seated: {n_seated}/{nworld} | "
            f"median |z_err| = {float(np.median(z_err_um)):.2f} um (max {float(np.max(z_err_um)):.2f} um) | "
            f"median max_pen = {float(np.median(pen_um)):.2f} um | "
            f"contacts = {stats.managed_contacts} | "
            f"overflow = {stats.cand_overflow_total} | "
            f"wall = {wall_s:.2f} s"
        )
        return {
            "status": "ok",
            "nworld": nworld,
            "n_seated": n_seated,
            "median_z_err_um": float(np.median(z_err_um)),
            "max_z_err_um": float(np.max(z_err_um)),
            "median_max_pen_um": float(np.median(pen_um)),
            "managed_contacts": int(stats.managed_contacts),
            "cand_overflow_total": int(stats.cand_overflow_total),
            "wall_s": wall_s,
            "vram_mb": bridge.vram_breakdown_mb(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-copy MuJoCo Warp + runout.mujoco 16-world concave insertion example"
    )
    parser.add_argument("--nworld", type=int, default=16, help="Number of parallel MuJoCo Warp worlds")
    parser.add_argument("--steps", type=int, default=1500, help="Number of physics steps")
    parser.add_argument("--dt", type=float, default=0.001, help="Physics timestep in seconds")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for initial 6-DOF poses")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running mujoco_warp on CPU if CUDA is unavailable",
    )
    args = parser.parse_args()
    res = run_insertion_demo(
        nworld=args.nworld,
        steps=args.steps,
        dt=args.dt,
        seed=args.seed,
        allow_cpu=args.allow_cpu,
    )
    if (
        res.get("status") != "ok"
        or int(res.get("cand_overflow_total", 0)) != 0
        or int(res.get("n_seated", 0)) < int(res.get("nworld", 0))
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
