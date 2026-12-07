"""Reusable GPU `wp.Mesh` BVH + exact FP64 geometry container (`GpuBvhPart`)."""
from __future__ import annotations

import concurrent.futures
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cpu_bvh import _CpuBvh, _build_cpu_bvh
from .gpu_mesh_prep import (
    _view_indices_as_vec3i,
    gpu_build_pen_pts,
    gpu_center_verts_f32,
    gpu_count_components,
    gpu_crease_and_smooth_normals,
    gpu_finish_multi_shell_repair,
    gpu_flip_winding,
    gpu_prep_part_fused,
    gpu_sort_half_edges_and_watertight,
    gpu_subdivide_large_triangles,
)
from .kernels import _get_warp_kernels
from .mesh_io import load_obj, load_part_from_file, load_stl
from .mesh_utils import (
    _analyze_components_graph,
    _apply_transform_points,
    _as_rigid_transform_4x4,
    _as_transform_4x4,
    _compute_crease_and_smooth_normals,
    _is_rigid_transform_4x4,
    _lazy_extract_step,
    _mesh_metrics_fp64,
    _subdivide_large_triangles_fp64,
)
from .runtime import _ensure_warp_module_loaded, resolve_device
from .step_io import (
    _extract_step_worker,
    _get_step_pool,
    _reset_step_pool,
    extract_step_surface_mesh_from_source,
    step_backend_available,
)

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]

class GpuBvhPart:
    """Reusable GPU ``wp.Mesh`` BVH + exact FP64 geometry representation of one rigid part."""

    def __init__(
        self,
        name: str,
        verts_mm: np.ndarray,
        tris: np.ndarray,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        density_g_mm3: float = 2.70e-3,
        chord_deflection_mm: float = 0.0,
        ensure_outward: bool = True,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
        bvh_constructor: str = "lbvh",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.name: str = str(name)
        self.density_g_mm3: float = float(density_g_mm3)
        self.chord_deflection_mm: float = float(chord_deflection_mm)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self.bvh_constructor: str = str(bvh_constructor)
        self.device: str = resolve_device(device)
        self._base_verts_local_mm: np.ndarray | None = None
        self._base_clone_src: GpuBvhPart | None = None
        self._wt_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._cache_lock: threading.RLock = threading.RLock()
        self._wp_orig_mesh_cubql: Any = None
        self._wp_mesh_cubql: Any = None
        self._swept_ub_f32: Any = None
        self._swept_lb_f32: Any = None
        self._geom_version: int = 0
        self._k4_tri_frames_cache: Any = None
        self._k4_pen_pts_f32_cache: Any = None
        self._k4_tri_clusters_cache: Any = None
        self._k4_pen_clusters_cache: Any = None
        self._open_bdry_buckets_cache: Any = None
        self._open_wn_grid_cache: Any = None
        self._vert_max_edge_f32_cache: Any = None

        self._manifold_centered: Any = None
        self._manifold_use_count: int = 0
        self._n_components_cache: int | None = None
        self._rep_verts_mm_cache: np.ndarray | None = None
        self._neg_shell_rep_tris_cache: np.ndarray | None = None
        self._pen_pts_mm_cache: np.ndarray | None = None
        self._watertight_cache: bool | None = None
        self._tri_normals_cpu: np.ndarray | None = None
        self._tri_areas_cpu: np.ndarray | None = None
        self._gpu_edge_cache: tuple[Any, Any] | None = None
        self._bvh_verts_mm_cache: np.ndarray | None = None
        self._bvh_tris_cache: np.ndarray | None = None
        self._n_bvh_tris: int = 0
        self._mean_c_mm: np.ndarray | None = None

        self._wp_points_f32: Any = None
        self._wp_indices: Any = None
        self._wp_mesh: Any = None
        self._wp_verts_f64: Any = None
        self._wp_tris_i32: Any = None
        self._wp_rep_verts_f64_cache: Any = None
        self._wp_pen_pts_f64_cache: Any = None
        self._wp_orig_mesh: Any = None
        self._wp_orig_points_f32: Any = None
        self._wp_orig_indices: Any = None
        self._wp_orig_verts_f64: Any = None
        self._wp_orig_tris_i32: Any = None
        self._wp_tri_normals_f64: Any = None
        self._wp_tri_areas_f64: Any = None
        self._wp_smooth_0: Any = None
        self._wp_smooth_1: Any = None
        self._wp_smooth_2: Any = None
        self._wp_smooth_angle_deg: float | None = None
        self._wp_tri_lb_buf: Any = None
        self._wp_bounds_buf: Any = None
        self._wp_active_cnt_buf: Any = None
        self._wp_pen_buf: Any = None

        self._cpu_bvh_cache: _CpuBvh | None = None
        self._cpu_orig_bvh_cache: _CpuBvh | None = None
        self._crease_cache: tuple[float, np.ndarray, np.ndarray] | None = None
        self._crease_edges_cache: tuple[float, np.ndarray] | None = None
        self._crease_gpu_cache: dict[tuple[int, float], tuple[np.ndarray, Any, Any, Any, Any]] = {}

        raw_v_arr = np.asarray(verts_mm, dtype=np.float64)
        if raw_v_arr.ndim != 2 or raw_v_arr.shape[1] != 3:
            raise ValueError(
                f"GpuBvhPart {self.name!r} requires verts_mm with shape (N, 3), got {raw_v_arr.shape}"
            )
        raw_t_in = np.asarray(tris)
        if not np.issubdtype(raw_t_in.dtype, np.integer):
            raise ValueError(
                f"GpuBvhPart {self.name!r} requires integer triangle indices, got dtype {raw_t_in.dtype}"
            )
        if raw_t_in.ndim != 2 or raw_t_in.shape[1] != 3:
            raise ValueError(
                f"GpuBvhPart {self.name!r} requires tris with shape (M, 3), got {raw_t_in.shape}"
            )
        if raw_v_arr.shape[0] == 0 or raw_t_in.shape[0] == 0:
            raise ValueError(f"GpuBvhPart {self.name!r} requires non-empty vertices and triangles")
        t_min = int(raw_t_in.min())
        t_max = int(raw_t_in.max())
        if t_min < 0 or t_max >= int(raw_v_arr.shape[0]):
            raise ValueError(
                f"GpuBvhPart {self.name!r} triangle index out of bounds: "
                f"min={t_min}, max={t_max}, n_verts={raw_v_arr.shape[0]}"
            )

        def _compact_verts(v_arr: np.ndarray, t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n_v_cur = int(v_arr.shape[0])
            used_m = np.zeros(n_v_cur, dtype=bool)
            used_m[t_arr] = True
            if not bool(used_m.all()):
                used_idx = np.flatnonzero(used_m)
                remap = np.empty(n_v_cur, dtype=np.int32)
                remap[used_idx] = np.arange(used_idx.shape[0], dtype=np.int32)
                return (
                    np.ascontiguousarray(v_arr[used_idx], dtype=np.float64),
                    np.ascontiguousarray(remap[t_arr], dtype=np.int32),
                )
            return v_arr, t_arr

        def _cpu_clean_and_validate(
            v_in: np.ndarray, t_in: np.ndarray, *, check_finite: bool = True
        ) -> tuple[np.ndarray, np.ndarray]:
            if check_finite and not np.all(np.isfinite(v_in)):
                raise ValueError(f"GpuBvhPart {self.name!r} contains non-finite vertex coordinates")
            non_rep = (
                (t_in[:, 0] != t_in[:, 1])
                & (t_in[:, 1] != t_in[:, 2])
                & (t_in[:, 2] != t_in[:, 0])
            )
            if not bool(non_rep.all()):
                t_in = np.ascontiguousarray(t_in[non_rep], dtype=np.int32)
                if t_in.shape[0] == 0:
                    raise ValueError(
                        f"GpuBvhPart {self.name!r} contains no valid non-degenerate triangles"
                    )
            v_in, t_in = _compact_verts(v_in, t_in)
            raw_max_abs = float(np.max(np.abs(v_in))) if v_in.size > 0 else 0.0
            if raw_max_abs > 1.0e12 and transform_4x4 is None:
                raise ValueError(
                    f"GpuBvhPart {self.name!r} vertex coordinates exceed 1e12 mm limit "
                    f"(max |coord|={raw_max_abs:.3e} mm)"
                )
            v0_chk = v_in[t_in[:, 0]]
            e1_chk = v_in[t_in[:, 1]] - v0_chk
            e2_chk = v_in[t_in[:, 2]] - v0_chk
            e_scale = np.maximum(
                np.max(np.abs(e1_chk), axis=1),
                np.max(np.abs(e2_chk), axis=1),
            )
            non_zero_e = e_scale > 0.0
            inv_es = np.where(non_zero_e, 1.0 / np.where(non_zero_e, e_scale, 1.0), 0.0)
            e1x = e1_chk[:, 0] * inv_es
            e1y = e1_chk[:, 1] * inv_es
            e1z = e1_chk[:, 2] * inv_es
            e2x = e2_chk[:, 0] * inv_es
            e2y = e2_chk[:, 1] * inv_es
            e2z = e2_chk[:, 2] * inv_es
            cx_n = e1y * e2z - e1z * e2y
            cy_n = e1z * e2x - e1x * e2z
            cz_n = e1x * e2y - e1y * e2x
            area2_n_sq = cx_n * cx_n + cy_n * cy_n + cz_n * cz_n
            e1_n_sq = e1x * e1x + e1y * e1y + e1z * e1z
            e2_n_sq = e2x * e2x + e2y * e2y + e2z * e2z
            valid_area = non_zero_e & (area2_n_sq > 0.0) & (area2_n_sq > 1.0e-28 * (e1_n_sq * e2_n_sq))
            if not bool(valid_area.all()):
                t_in = np.ascontiguousarray(t_in[valid_area], dtype=np.int32)
                if t_in.shape[0] == 0:
                    raise ValueError(
                        f"GpuBvhPart {self.name!r} contains no valid non-degenerate triangles"
                    )
                v_in, t_in = _compact_verts(v_in, t_in)
            return v_in, t_in

        use_cuda_prep = (
            self.device.startswith("cuda")
            and wp is not None
            and int(raw_t_in.shape[0]) >= 600
        )
        fast_gpu_validate = use_cuda_prep and (transform_4x4 is None) and ensure_outward

        raw_v = np.array(raw_v_arr, dtype=np.float64, copy=True, order="C")
        raw_t = np.array(raw_t_in, dtype=np.int32, copy=True, order="C")

        if fast_gpu_validate:
            self.transform_4x4 = np.eye(4, dtype=np.float64)
            world_v = raw_v
        else:
            raw_v, raw_t = _cpu_clean_and_validate(raw_v, raw_t, check_finite=True)
            if transform_4x4 is None:
                self.transform_4x4 = np.eye(4, dtype=np.float64)
                world_v = raw_v
            else:
                raw_coord_scale = float(np.max(np.abs(raw_v))) if raw_v.size > 0 else 0.0
                T_init = _as_transform_4x4(transform_4x4, max_coord_mm=raw_coord_scale)
                is_rigid_init = _is_rigid_transform_4x4(T_init)
                if is_rigid_init:
                    T_init = _as_rigid_transform_4x4(T_init, max_coord_mm=raw_coord_scale)
                world_v = np.array(_apply_transform_points(T_init, raw_v), dtype=np.float64, copy=True, order="C")
                if float(np.linalg.det(T_init[:3, :3])) < 0.0:
                    raw_t = np.ascontiguousarray(raw_t[:, [0, 2, 1]], dtype=np.int32)
                if is_rigid_init:
                    self.transform_4x4 = T_init.copy()
                else:
                    self.transform_4x4 = np.eye(4, dtype=np.float64)
                if not np.all(np.isfinite(world_v)):
                    raise ValueError(f"GpuBvhPart {self.name!r} contains non-finite transformed vertex coordinates")
                max_abs_coord = float(np.max(np.abs(world_v)))
                if max_abs_coord > 1.0e12:
                    raise ValueError(
                        f"GpuBvhPart {self.name!r} vertex coordinates exceed 1e12 mm limit "
                        f"(max |coord|={max_abs_coord:.3e} mm)"
                    )

        if use_cuda_prep:
            can_enqueue_mesh = self.bvh_constructor in ("lbvh", "cubql")
            enqueue_mesh_fn = (
                (
                    lambda p32, idx: self._make_wp_mesh(
                        p32,
                        idx,
                        support_winding_number=False,
                        bvh_leaf_size=4 if self.bvh_constructor == "lbvh" else None,
                    )
                )
                if can_enqueue_mesh
                else None
            )

            prep = gpu_prep_part_fused(
                world_v,
                raw_t,
                self.device,
                ensure_outward=ensure_outward,
                enqueue_mesh_fn=enqueue_mesh_fn,
            )

            if prep["nonfinite"]:
                raise ValueError(f"GpuBvhPart {self.name!r} contains non-finite vertex coordinates")

            if fast_gpu_validate and (prep["has_degen"] or prep.get("has_unused_v", False)):
                # Rare dirty-mesh path: run exact CPU compaction/filtering then re-upload cleanly.
                world_v, raw_t = _cpu_clean_and_validate(world_v, raw_t, check_finite=False)
                prep = gpu_prep_part_fused(
                    world_v,
                    raw_t,
                    self.device,
                    ensure_outward=ensure_outward,
                    enqueue_mesh_fn=enqueue_mesh_fn,
                )

            if fast_gpu_validate:
                max_abs_coord = max(
                    float(np.max(np.abs(prep["aabb_min_mm"]))),
                    float(np.max(np.abs(prep["aabb_max_mm"]))),
                )
                if max_abs_coord > 1.0e12:
                    raise ValueError(
                        f"GpuBvhPart {self.name!r} vertex coordinates exceed 1e12 mm limit "
                        f"(max |coord|={max_abs_coord:.3e} mm)"
                    )

            self.verts_mm = world_v
            self.tris = raw_t
            self._wp_orig_verts_f64 = prep["wp_verts_f64"]
            self._wp_orig_indices = prep["wp_indices"]
            self._wp_orig_tris_i32 = prep["wp_tris_i32"]
            self._wp_tri_normals_f64 = prep["wp_tri_normals"]
            self._wp_tri_areas_f64 = prep["wp_tri_areas"]

            signed_vol = float(prep["signed_volume_mm3"])
            surf_area = float(prep["surface_area_mm2"])
            self.aabb_min_mm = prep["aabb_min_mm"]
            self.aabb_max_mm = prep["aabb_max_mm"]
            self._mean_c_mm = prep["mean_c_mm"]
            self.origin_mm = np.ascontiguousarray(
                0.5 * (self.aabb_min_mm + self.aabb_max_mm), dtype=np.float64
            )
            diag = float(np.linalg.norm(self.aabb_max_mm - self.aabb_min_mm))
            self.diag_mm = diag
            self.bvh_eps_mm = max(1.0e-4, 2.0e-6 * diag)

            flipped = False
            if ensure_outward:
                wt = bool(prep["watertight"])
                self._watertight_cache = wt
                self._gpu_edge_cache = prep["edge_cache"]
                if wt:
                    n_cc = int(prep["n_cc"])
                    if n_cc <= 1:
                        if signed_vol < 0.0:
                            gpu_flip_winding(self._wp_orig_tris_i32, self._wp_tri_normals_f64, self.device)
                            raw_t = np.ascontiguousarray(raw_t[:, [0, 2, 1]], dtype=np.int32)
                            self.tris = raw_t
                            signed_vol = -signed_vol
                            self._gpu_edge_cache = None
                            flipped = True
                        self._n_components_cache = n_cc
                        rep_v0 = int(prep["rep_v_0"]) if n_cc > 0 else 0
                        self._rep_verts_mm_cache = np.ascontiguousarray(
                            world_v[rep_v0 : rep_v0 + 1], dtype=np.float64
                        )
                        self._neg_shell_rep_tris_cache = np.zeros(0, dtype=np.int32)
                    else:
                        (
                            repaired_t,
                            signed_vol,
                            flipped,
                            n_solids_gpu,
                            rep_v_idx_gpu,
                            neg_rep_gpu,
                        ) = gpu_finish_multi_shell_repair(
                            self._wp_orig_verts_f64,
                            self._wp_orig_tris_i32,
                            self._wp_tri_normals_f64,
                            world_v,
                            raw_t,
                            n_cc,
                            signed_vol,
                            ensure_outward=True,
                            device=self.device,
                        )
                        if flipped:
                            self.tris = repaired_t
                            raw_t = repaired_t
                            self._gpu_edge_cache = None
                        self._n_components_cache = int(n_solids_gpu)
                        self._rep_verts_mm_cache = np.ascontiguousarray(
                            world_v[rep_v_idx_gpu] if rep_v_idx_gpu.size > 0 else world_v[:1],
                            dtype=np.float64,
                        )
                        self._neg_shell_rep_tris_cache = neg_rep_gpu

            self.signed_volume_mm3 = float(signed_vol)
            self.volume_mm3 = float(abs(signed_vol))
            self.mass_g = float(self.volume_mm3 * self.density_g_mm3)
            self.surface_area_mm2 = float(surf_area)

            max_bvh_tris = min(24_000, max(2_000, int(2.0 * raw_t.shape[0])))
            split_edge = (
                float(max_bvh_edge_mm)
                if max_bvh_edge_mm is not None
                else max(6.0, diag / 10.0)
            )
            skip_subdiv = (int(raw_t.shape[0]) >= max_bvh_tris) or (
                float(prep["max_edge_sq"]) <= split_edge * split_edge
            )

            did_split = False
            if skip_subdiv:
                self._bvh_verts_mm_cache = self.verts_mm
                self._bvh_tris_cache = self.tris
                self._n_bvh_tris = int(self.tris.shape[0])
                self._wp_orig_points_f32 = prep["wp_points_f32"]
                self._wp_points_f32 = prep["wp_points_f32"]
                self._wp_indices = self._wp_orig_indices
                self._wp_verts_f64 = self._wp_orig_verts_f64
                self._wp_tris_i32 = self._wp_orig_tris_i32
            else:
                bvh_v, bvh_idx, bvh_t, did_split = gpu_subdivide_large_triangles(
                    self._wp_orig_verts_f64,
                    self._wp_orig_indices,
                    self._wp_orig_tris_i32,
                    split_edge,
                    max_total_tris=max_bvh_tris,
                    max_rounds=4,
                    device=self.device,
                )
                if not did_split:
                    self._bvh_verts_mm_cache = self.verts_mm
                    self._bvh_tris_cache = self.tris
                    self._n_bvh_tris = int(self.tris.shape[0])
                    self._wp_orig_points_f32 = prep["wp_points_f32"]
                    self._wp_points_f32 = prep["wp_points_f32"]
                    self._wp_indices = self._wp_orig_indices
                    self._wp_verts_f64 = self._wp_orig_verts_f64
                    self._wp_tris_i32 = self._wp_orig_tris_i32
                else:
                    self._bvh_verts_mm_cache = None
                    self._bvh_tris_cache = None
                    self._n_bvh_tris = int(bvh_t.shape[0])
                    self._wp_verts_f64 = bvh_v
                    self._wp_indices = bvh_idx
                    self._wp_tris_i32 = bvh_t
                    self._wp_points_f32 = gpu_center_verts_f32(
                        bvh_v, self.origin_mm, self.device
                    )

            need_wn = self._watertight_cache is False
            prebuilt_mesh = prep["prebuilt_mesh"]
            if prebuilt_mesh is not None and not flipped and not did_split and not need_wn:
                self._wp_mesh = prebuilt_mesh
            else:
                self._wp_mesh = self._make_wp_mesh(
                    self._wp_points_f32,
                    self._wp_indices,
                    support_winding_number=need_wn,
                    bvh_leaf_size=4 if self.bvh_constructor == "lbvh" and not need_wn else None,
                )
        else:
            signed_vol, surf_area, tri_normals, tri_areas, watertight = _mesh_metrics_fp64(world_v, raw_t)
            if watertight:
                n_solids, rep_v_idx, neg_rep, tri_cc, cc_vols, depths = _analyze_components_graph(
                    world_v.shape[0], raw_t, world_v, watertight=True
                )
                if ensure_outward:
                    if depths.size <= 1:
                        if signed_vol < 0.0:
                            raw_t = np.ascontiguousarray(raw_t[:, [0, 2, 1]], dtype=np.int32)
                            signed_vol = -signed_vol
                            tri_normals = np.ascontiguousarray(-tri_normals, dtype=np.float64)
                    elif cc_vols.size == depths.size:
                        flip_cc = ((depths & 1) == 0) & (cc_vols < 0.0)
                        flip_cc |= ((depths & 1) == 1) & (cc_vols > 0.0)
                        if np.any(flip_cc):
                            tri_flip = flip_cc[tri_cc]
                            raw_t = raw_t.copy()
                            raw_t[tri_flip] = raw_t[tri_flip][:, [0, 2, 1]]
                            tri_normals = tri_normals.copy()
                            tri_normals[tri_flip] = -tri_normals[tri_flip]
                            signed_vol = float(
                                np.sum(np.where(flip_cc, -cc_vols, cc_vols))
                            )
                self._n_components_cache = int(n_solids)
                self._rep_verts_mm_cache = np.ascontiguousarray(
                    world_v[rep_v_idx] if rep_v_idx.size > 0 else world_v[:1],
                    dtype=np.float64,
                )
                self._neg_shell_rep_tris_cache = neg_rep

            self.verts_mm = world_v
            self.tris = raw_t
            self._tri_normals_cpu = tri_normals
            self._tri_areas_cpu = tri_areas
            self.signed_volume_mm3 = float(signed_vol)
            self.volume_mm3 = float(abs(signed_vol))
            self.mass_g = float(self.volume_mm3 * self.density_g_mm3)
            self.surface_area_mm2 = float(surf_area)
            self._watertight_cache = bool(watertight)

            self.aabb_min_mm = np.ascontiguousarray(world_v.min(axis=0), dtype=np.float64)
            self.aabb_max_mm = np.ascontiguousarray(world_v.max(axis=0), dtype=np.float64)
            self.origin_mm = np.ascontiguousarray(
                0.5 * (self.aabb_min_mm + self.aabb_max_mm), dtype=np.float64
            )
            diag = float(np.linalg.norm(self.aabb_max_mm - self.aabb_min_mm))
            self.diag_mm = diag
            self.bvh_eps_mm = max(1.0e-4, 2.0e-6 * diag)

            split_edge = (
                float(max_bvh_edge_mm)
                if max_bvh_edge_mm is not None
                else max(6.0, diag / 10.0)
            )
            max_bvh_tris = min(24_000, max(2_000, int(2.0 * self.tris.shape[0])))
            self._bvh_verts_mm, self._bvh_tris = _subdivide_large_triangles_fp64(
                self.verts_mm, self.tris, split_edge, max_total_tris=max_bvh_tris, max_rounds=4
            )

            if self.device != "numpy":
                self._upload_bvh_gpu()

        self.build_ms: float = (time.perf_counter() - t0) * 1.0e3

    @classmethod
    def from_mesh(
        cls,
        name: str,
        verts_mm: np.ndarray,
        tris: np.ndarray,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        density_g_mm3: float = 2.70e-3,
        chord_deflection_mm: float = 0.0,
        ensure_outward: bool = True,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
        bvh_constructor: str = "lbvh",
        metadata: dict[str, Any] | None = None,
    ) -> GpuBvhPart:
        return cls(
            name=name,
            verts_mm=verts_mm,
            tris=tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            chord_deflection_mm=chord_deflection_mm,
            ensure_outward=ensure_outward,
            device=device,
            max_bvh_edge_mm=max_bvh_edge_mm,
            bvh_constructor=bvh_constructor,
            metadata=metadata,
        )

    @classmethod
    def from_arrays(
        cls,
        *args: Any,
        name: str | None = None,
        verts_mm: np.ndarray | None = None,
        tris: np.ndarray | None = None,
        vertices: np.ndarray | None = None,
        triangles: np.ndarray | None = None,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        density_g_mm3: float = 2.70e-3,
        chord_deflection_mm: float = 0.0,
        ensure_outward: bool = True,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
        bvh_constructor: str = "lbvh",
        metadata: dict[str, Any] | None = None,
    ) -> GpuBvhPart:
        """Construct a :class:`GpuBvhPart` from vertex and triangle NumPy arrays.

        Accepts either ``from_arrays(name, verts_mm, tris, ...)`` or
        ``from_arrays(verts_mm, tris, name=..., ...)`` as well as keyword forms.
        """
        if verts_mm is not None and vertices is not None:
            raise TypeError("GpuBvhPart.from_arrays got both 'verts_mm' and 'vertices'")
        if tris is not None and triangles is not None:
            raise TypeError("GpuBvhPart.from_arrays got both 'tris' and 'triangles'")
        v_in = verts_mm if verts_mm is not None else vertices
        t_in = tris if tris is not None else triangles
        n_in = name

        if len(args) > 3:
            raise TypeError(
                f"GpuBvhPart.from_arrays takes at most 3 positional arguments, got {len(args)}"
            )
        p_name: str | None = None
        p_v: Any = None
        p_t: Any = None
        if len(args) == 3:
            if isinstance(args[0], str):
                p_name, p_v, p_t = args
            elif isinstance(args[2], str):
                p_v, p_t, p_name = args
            else:
                raise TypeError(
                    "GpuBvhPart.from_arrays with 3 positional arguments expects "
                    "(name, verts_mm, tris) or (verts_mm, tris, name)"
                )
        elif len(args) == 2:
            if isinstance(args[0], str):
                p_name, p_v = args
            else:
                p_v, p_t = args
        elif len(args) == 1:
            if isinstance(args[0], str):
                p_name = args[0]
            else:
                p_v = args[0]

        if p_name is not None:
            if n_in is not None:
                raise TypeError("GpuBvhPart.from_arrays got multiple values for 'name'")
            n_in = p_name
        if p_v is not None:
            if v_in is not None:
                raise TypeError("GpuBvhPart.from_arrays got multiple values for 'verts_mm'")
            v_in = p_v
        if p_t is not None:
            if t_in is not None:
                raise TypeError("GpuBvhPart.from_arrays got multiple values for 'tris'")
            t_in = p_t

        if v_in is None or t_in is None:
            raise TypeError("GpuBvhPart.from_arrays requires 'verts_mm' and 'tris'")
        return cls.from_mesh(
            "part" if n_in is None else str(n_in),
            v_in,
            t_in,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            chord_deflection_mm=chord_deflection_mm,
            ensure_outward=ensure_outward,
            device=device,
            max_bvh_edge_mm=max_bvh_edge_mm,
            bvh_constructor=bvh_constructor,
            metadata=metadata,
        )

    @classmethod
    def from_step(
        cls,
        name: str,
        step_source: str | Path | bytes | bytearray | memoryview,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        linear_deflection_mm: float = 0.03,
        angular_deflection_rad: float = 0.20,
        density_g_mm3: float = 2.70e-3,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
    ) -> GpuBvhPart:
        verts_mm, tris, exact_vol, meta = _lazy_extract_step(
            step_source,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
        )
        meta_out = dict(meta)
        meta_out["exact_occt_volume_mm3"] = float(exact_vol)
        meta_out["linear_deflection_mm"] = float(linear_deflection_mm)
        meta_out["angular_deflection_rad"] = float(angular_deflection_rad)
        return cls(
            name=name,
            verts_mm=verts_mm,
            tris=tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            chord_deflection_mm=float(linear_deflection_mm),
            ensure_outward=True,
            device=device,
            max_bvh_edge_mm=max_bvh_edge_mm,
            metadata=meta_out,
        )

    @classmethod
    def from_stl(
        cls,
        name: str,
        stl_source: str | Path | bytes | bytearray | memoryview,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        density_g_mm3: float = 2.70e-3,
        ensure_outward: bool = True,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
        weld_tol_mm: float = 1.0e-7,
        metadata: dict[str, Any] | None = None,
    ) -> GpuBvhPart:
        verts_mm, tris = load_stl(stl_source, weld_tol_mm=weld_tol_mm)
        meta = dict(metadata) if metadata is not None else {}
        meta.setdefault("source_format", "stl")
        return cls(
            name=name,
            verts_mm=verts_mm,
            tris=tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            ensure_outward=ensure_outward,
            device=device,
            max_bvh_edge_mm=max_bvh_edge_mm,
            metadata=meta,
        )

    @classmethod
    def from_obj(
        cls,
        name: str,
        obj_source: str | Path | bytes | bytearray | memoryview,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        density_g_mm3: float = 2.70e-3,
        ensure_outward: bool = True,
        device: str | None = None,
        max_bvh_edge_mm: float | None = None,
        weld_tol_mm: float = 1.0e-7,
        metadata: dict[str, Any] | None = None,
    ) -> GpuBvhPart:
        verts_mm, tris = load_obj(obj_source, weld_tol_mm=weld_tol_mm)
        meta = dict(metadata) if metadata is not None else {}
        meta.setdefault("source_format", "obj")
        return cls(
            name=name,
            verts_mm=verts_mm,
            tris=tris,
            transform_4x4=transform_4x4,
            density_g_mm3=density_g_mm3,
            ensure_outward=ensure_outward,
            device=device,
            max_bvh_edge_mm=max_bvh_edge_mm,
            metadata=meta,
        )

    @classmethod
    def from_file(
        cls,
        name: str,
        path: str | Path,
        *,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        linear_deflection_mm: float = 0.03,
        angular_deflection_rad: float = 0.20,
        density_g_mm3: float = 2.70e-3,
        device: str | None = None,
    ) -> GpuBvhPart:
        return load_part_from_file(
            path,
            name=name,
            transform_4x4=transform_4x4,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
            density_g_mm3=density_g_mm3,
            device=device,
        )

    @property
    def n_verts(self) -> int:
        return int(self.verts_mm.shape[0])

    @property
    def n_tris(self) -> int:
        return int(self.tris.shape[0])

    @property
    def n_bvh_tris(self) -> int:
        return int(self._n_bvh_tris) if self._n_bvh_tris > 0 else int(self._bvh_tris.shape[0])

    @property
    def _bvh_verts_mm(self) -> np.ndarray:
        if self._bvh_verts_mm_cache is None:
            if self._wp_verts_f64 is not None:
                self._bvh_verts_mm_cache = np.ascontiguousarray(
                    self._wp_verts_f64.numpy(), dtype=np.float64
                )
            else:
                self._bvh_verts_mm_cache = self.verts_mm
        return self._bvh_verts_mm_cache

    @_bvh_verts_mm.setter
    def _bvh_verts_mm(self, val: np.ndarray | None) -> None:
        self._bvh_verts_mm_cache = val

    @property
    def _bvh_tris(self) -> np.ndarray:
        if self._bvh_tris_cache is None:
            if self._wp_tris_i32 is not None:
                self._bvh_tris_cache = np.ascontiguousarray(
                    self._wp_tris_i32.numpy(), dtype=np.int32
                )
            else:
                self._bvh_tris_cache = self.tris
        return self._bvh_tris_cache

    @_bvh_tris.setter
    def _bvh_tris(self, val: np.ndarray | None) -> None:
        self._bvh_tris_cache = val
        if val is not None:
            self._n_bvh_tris = int(val.shape[0])

    @property
    def tri_normals(self) -> np.ndarray:
        if self._tri_normals_cpu is None:
            if self._wp_tri_normals_f64 is not None:
                self._tri_normals_cpu = np.ascontiguousarray(
                    self._wp_tri_normals_f64.numpy(), dtype=np.float64
                )
            else:
                _, _, tn, ta, _ = _mesh_metrics_fp64(self.verts_mm, self.tris)
                self._tri_normals_cpu = tn
                if self._tri_areas_cpu is None:
                    self._tri_areas_cpu = ta
        return self._tri_normals_cpu

    @tri_normals.setter
    def tri_normals(self, val: np.ndarray) -> None:
        self._tri_normals_cpu = val

    @property
    def tri_areas_mm2(self) -> np.ndarray:
        if self._tri_areas_cpu is None:
            if self._wp_tri_areas_f64 is not None:
                self._tri_areas_cpu = np.ascontiguousarray(
                    self._wp_tri_areas_f64.numpy(), dtype=np.float64
                )
            else:
                _, _, tn, ta, _ = _mesh_metrics_fp64(self.verts_mm, self.tris)
                self._tri_areas_cpu = ta
                if self._tri_normals_cpu is None:
                    self._tri_normals_cpu = tn
        return self._tri_areas_cpu

    @tri_areas_mm2.setter
    def tri_areas_mm2(self, val: np.ndarray) -> None:
        self._tri_areas_cpu = val

    def _upgrade_bvh_winding_number(self) -> None:
        """Ensure GPU BVH meshes support generalized winding numbers for non-watertight shells."""
        if self.device == "numpy" or wp is None:
            return
        if self._wp_mesh is not None and not getattr(self._wp_mesh, "support_winding_number", False):
            self._wp_mesh = self._make_wp_mesh(
                self._wp_points_f32, self._wp_indices, support_winding_number=True
            )
        if self._wp_orig_mesh is not None and not getattr(self._wp_orig_mesh, "support_winding_number", False):
            is_unsubdiv = (
                self.n_bvh_tris == int(self.tris.shape[0])
                and self._wp_points_f32 is not None
                and int(self._wp_points_f32.shape[0]) == int(self.verts_mm.shape[0])
            )
            pts = self._wp_orig_points_f32 if self._wp_orig_points_f32 is not None else (self._wp_points_f32 if is_unsubdiv else None)
            idx = self._wp_orig_indices if self._wp_orig_indices is not None else (self._wp_indices if is_unsubdiv else None)
            if is_unsubdiv and pts is self._wp_points_f32 and idx is self._wp_indices and self._wp_mesh is not None:
                self._wp_orig_mesh = self._wp_mesh
            elif pts is not None and idx is not None:
                self._wp_orig_mesh = self._make_wp_mesh(pts, idx, support_winding_number=True)

    def _ensure_watertight(self) -> None:
        if self._watertight_cache is not None:
            return
        with self._cache_lock:
            if self._watertight_cache is not None:
                return
            if self.device.startswith("cuda") and wp is not None:
                if self._wp_orig_tris_i32 is None:
                    self._wp_orig_indices = wp.array(
                        np.ascontiguousarray(self.tris.ravel(), dtype=np.int32),
                        dtype=wp.int32,
                        device=self.device,
                    )
                    self._wp_orig_tris_i32 = _view_indices_as_vec3i(
                        self._wp_orig_indices, int(self.tris.shape[0])
                    )
                wt, sk, sv = gpu_sort_half_edges_and_watertight(
                    self._wp_orig_tris_i32, int(self.verts_mm.shape[0]), self.device
                )
                self._watertight_cache = bool(wt)
                self._gpu_edge_cache = (sk, sv)
                if not self._watertight_cache:
                    self._upgrade_bvh_winding_number()
            else:
                if self.tris.shape[0] < 4 or (self.tris.shape[0] & 1) != 0:
                    self._watertight_cache = False
                else:
                    eu = np.concatenate([self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]]).astype(np.int64)
                    ev = np.concatenate([self.tris[:, 1], self.tris[:, 2], self.tris[:, 0]]).astype(np.int64)
                    lo = np.minimum(eu, ev)
                    hi = np.maximum(eu, ev)
                    dirs = (eu < ev).astype(np.int8)
                    keys = (lo << 32) | hi
                    order = np.argsort(keys, kind="quicksort")
                    sk = keys[order]
                    sd = dirs[order]
                    self._watertight_cache = bool(
                        sk.size > 0
                        and np.all(sk[0::2] == sk[1::2])
                        and (sk.size <= 2 or np.all(sk[2::2] != sk[1:-1:2]))
                        and np.all(sd[0::2] != sd[1::2])
                    )
                if not self._watertight_cache:
                    self._upgrade_bvh_winding_number()

    @property
    def watertight(self) -> bool:
        if self._watertight_cache is None:
            self._ensure_watertight()
        assert self._watertight_cache is not None
        return self._watertight_cache

    @watertight.setter
    def watertight(self, val: bool) -> None:
        self._watertight_cache = bool(val)
        if not self._watertight_cache:
            self._upgrade_bvh_winding_number()

    def _ensure_components(self) -> None:
        if self._n_components_cache is not None and self._rep_verts_mm_cache is not None:
            return
        with self._cache_lock:
            if self._n_components_cache is not None and self._rep_verts_mm_cache is not None:
                return
            wt = self.watertight
            if (
                self.device.startswith("cuda")
                and wp is not None
                and self._wp_orig_verts_f64 is not None
                and self._wp_orig_tris_i32 is not None
            ):
                mean_c = self._mean_c_mm if self._mean_c_mm is not None else self.verts_mm.mean(axis=0)
                graph_nc, rep_v_idx, neg_rep_tris = gpu_count_components(
                    self._wp_orig_verts_f64,
                    self._wp_orig_tris_i32,
                    mean_c,
                    watertight=wt,
                    device=self.device,
                    return_neg_rep_tris=True,
                )
                self._neg_shell_rep_tris_cache = neg_rep_tris
            else:
                graph_nc, rep_v_idx, neg_rep, _, _, _ = _analyze_components_graph(
                    self.verts_mm.shape[0], self.tris, self.verts_mm, watertight=wt
                )
                self._neg_shell_rep_tris_cache = neg_rep
            self._rep_verts_mm_cache = np.ascontiguousarray(
                self.verts_mm[rep_v_idx] if rep_v_idx.size > 0 else self.verts_mm[:1],
                dtype=np.float64,
            )
            self._n_components_cache = int(graph_nc)

    @property
    def n_components(self) -> int:
        if self._n_components_cache is None:
            self._ensure_components()
        assert self._n_components_cache is not None
        return self._n_components_cache

    @n_components.setter
    def n_components(self, val: int) -> None:
        self._n_components_cache = int(val)

    @property
    def _rep_verts_mm(self) -> np.ndarray:
        if self._rep_verts_mm_cache is None:
            self._ensure_components()
        assert self._rep_verts_mm_cache is not None
        return self._rep_verts_mm_cache

    @_rep_verts_mm.setter
    def _rep_verts_mm(self, val: np.ndarray | None) -> None:
        self._rep_verts_mm_cache = val

    @property
    def _wp_rep_verts_f64(self) -> Any:
        if self._wp_rep_verts_f64_cache is None and self.device != "numpy" and wp is not None:
            with self._cache_lock:
                if self._wp_rep_verts_f64_cache is None:
                    self._wp_rep_verts_f64_cache = wp.array(
                        self._rep_verts_mm, dtype=wp.vec3d, device=self.device
                    )
        return self._wp_rep_verts_f64_cache

    @_wp_rep_verts_f64.setter
    def _wp_rep_verts_f64(self, val: Any) -> None:
        self._wp_rep_verts_f64_cache = val

    @property
    def _pen_pts_mm(self) -> np.ndarray:
        if self._pen_pts_mm_cache is None:
            with self._cache_lock:
                if self._pen_pts_mm_cache is None:
                    if (
                        self.device.startswith("cuda")
                        and wp is not None
                        and self._wp_orig_verts_f64 is not None
                        and self._wp_orig_tris_i32 is not None
                    ):
                        wp_pen = self._wp_pen_pts_f64
                        if wp_pen is not None:
                            self._pen_pts_mm_cache = np.ascontiguousarray(wp_pen.numpy(), dtype=np.float64)
                            return self._pen_pts_mm_cache
                    n_v = int(self.verts_mm.shape[0])
                    n_t = int(self.tris.shape[0])
                    out = np.empty((n_v + n_t, 3), dtype=np.float64)
                    out[:n_v] = self.verts_mm
                    if n_t > 0:
                        v = self.verts_mm
                        t = self.tris
                        np.add(v[t[:, 0]], v[t[:, 1]], out=out[n_v:])
                        out[n_v:] += v[t[:, 2]]
                        out[n_v:] *= (1.0 / 3.0)
                    self._pen_pts_mm_cache = out
        return self._pen_pts_mm_cache

    @_pen_pts_mm.setter
    def _pen_pts_mm(self, val: np.ndarray | None) -> None:
        self._pen_pts_mm_cache = val

    @property
    def _wp_pen_pts_f64(self) -> Any:
        if self._wp_pen_pts_f64_cache is None and self.device != "numpy" and wp is not None:
            with self._cache_lock:
                if self._wp_pen_pts_f64_cache is None:
                    if (
                        self.device.startswith("cuda")
                        and self._wp_orig_verts_f64 is not None
                        and self._wp_orig_tris_i32 is not None
                        and self._pen_pts_mm_cache is None
                    ):
                        self._wp_pen_pts_f64_cache = gpu_build_pen_pts(
                            self._wp_orig_verts_f64, self._wp_orig_tris_i32, self.device
                        )
                    else:
                        self._wp_pen_pts_f64_cache = wp.array(
                            self._pen_pts_mm, dtype=wp.vec3d, device=self.device
                        )
        return self._wp_pen_pts_f64_cache

    @_wp_pen_pts_f64.setter
    def _wp_pen_pts_f64(self, val: Any) -> None:
        self._wp_pen_pts_f64_cache = val

    def _make_wp_mesh(
        self,
        points_f32: Any,
        indices_i32: Any,
        *,
        support_winding_number: bool = True,
        constructor: str | None = None,
        bvh_leaf_size: int | None = None,
    ) -> Any:
        """Construct a Warp `wp.Mesh` using LBVH/SAH/cuBQL."""
        ctor = self.bvh_constructor if constructor is None else str(constructor)
        if ctor == "cubql" and support_winding_number:
            ctor = "sah"
        if ctor == "lbvh" and support_winding_number and int(indices_i32.size // 3) > 50_000:
            ctor = "sah"
        if ctor == "lbvh" and self.device == "cpu":
            ctor = "sah"
        kw: dict[str, Any] = {
            "points": points_f32,
            "indices": indices_i32,
            "support_winding_number": support_winding_number,
            "bvh_constructor": ctor,
        }
        if bvh_leaf_size is not None:
            kw["bvh_leaf_size"] = int(bvh_leaf_size)
        try:
            return wp.Mesh(**kw)
        except TypeError:
            return wp.Mesh(
                points=points_f32,
                indices=indices_i32,
                support_winding_number=support_winding_number,
            )

    def _ensure_bvh_cubql_mesh(self) -> Any:
        """Build a lazy cuBQL-accelerated BVH mesh for pure AABB/ray queries (no winding number)."""
        if self._wp_mesh_cubql is not None:
            return self._wp_mesh_cubql
        if not self.device.startswith("cuda") or wp is None or self._wp_points_f32 is None:
            return self._wp_mesh
        if (
            self.bvh_constructor == "cubql"
            and self._wp_mesh is not None
            and not getattr(self._wp_mesh, "support_winding_number", False)
        ):
            self._wp_mesh_cubql = self._wp_mesh
            return self._wp_mesh_cubql
        try:
            self._wp_mesh_cubql = wp.Mesh(
                points=self._wp_points_f32,
                indices=self._wp_indices,
                support_winding_number=False,
                bvh_constructor="cubql",
            )
        except Exception:
            self._wp_mesh_cubql = self._wp_mesh
        return self._wp_mesh_cubql

    def _ensure_orig_cubql_mesh(self) -> Any:
        """Build a lazy cuBQL-accelerated raycast mesh (1.4x-3x faster rays for watertight meshes)."""
        if self._wp_orig_mesh_cubql is not None:
            return self._wp_orig_mesh_cubql
        if self.device == "numpy" or wp is None:
            return None
        is_unsubdiv = (
            self.n_bvh_tris == int(self.tris.shape[0])
            and self._wp_points_f32 is not None
            and int(self._wp_points_f32.shape[0]) == int(self.verts_mm.shape[0])
        )
        pts_f32 = self._wp_orig_points_f32
        idx_i32 = self._wp_orig_indices
        if pts_f32 is None:
            if is_unsubdiv:
                pts_f32 = self._wp_points_f32
            elif self._wp_orig_verts_f64 is not None and self.device.startswith("cuda"):
                pts_f32 = gpu_center_verts_f32(self._wp_orig_verts_f64, self.origin_mm, self.device)
            else:
                pts_c = np.ascontiguousarray(self.verts_mm - self.origin_mm, dtype=np.float32)
                pts_f32 = wp.array(pts_c, dtype=wp.vec3f, device=self.device)
            self._wp_orig_points_f32 = pts_f32
        if idx_i32 is None:
            if is_unsubdiv and self._wp_indices is not None:
                idx_i32 = self._wp_indices
            else:
                idx_f = np.ascontiguousarray(self.tris.ravel(), dtype=np.int32)
                idx_i32 = wp.array(idx_f, dtype=wp.int32, device=self.device)
            self._wp_orig_indices = idx_i32
        if pts_f32 is None or idx_i32 is None:
            return None
        try:
            self._wp_orig_mesh_cubql = wp.Mesh(
                points=pts_f32,
                indices=idx_i32,
                support_winding_number=False,
                bvh_constructor="cubql",
                bvh_leaf_size=3,
            )
        except Exception:
            self._wp_orig_mesh_cubql = self._wp_orig_mesh
        return self._wp_orig_mesh_cubql

    def set_transform(self, transform_4x4: np.ndarray | Sequence[Sequence[float]]) -> GpuBvhPart:
        """Update this part's rigid pose in-place on GPU (`wp.Mesh.refit()`) relative to its rest frame."""
        if self._base_clone_src is not None:
            coord_scale = max(
                float(np.max(np.abs(self._base_clone_src.aabb_min_mm))),
                float(np.max(np.abs(self._base_clone_src.aabb_max_mm))),
            )
        else:
            cur_T = getattr(self, "transform_4x4", np.eye(4, dtype=np.float64))
            if np.array_equal(cur_T, np.eye(4, dtype=np.float64)):
                coord_scale = max(
                    float(np.max(np.abs(self.aabb_min_mm))),
                    float(np.max(np.abs(self.aabb_max_mm))),
                )
            else:
                R_cur = cur_T[:3, :3]
                t_cur = cur_T[:3, 3]
                c_w = 0.5 * (self.aabb_min_mm + self.aabb_max_mm)
                h_w = 0.5 * (self.aabb_max_mm - self.aabb_min_mm)
                c_r = R_cur.T @ (c_w - t_cur)
                h_r = np.abs(R_cur.T) @ h_w
                coord_scale = max(float(np.max(np.abs(c_r - h_r))), float(np.max(np.abs(c_r + h_r))))
        mat = _as_rigid_transform_4x4(transform_4x4, max_coord_mm=coord_scale)
        if self._base_clone_src is None:
            # Snapshot unbaked rest coordinates once so repeated transforms never accumulate drift
            # and initial from_mesh(transform_4x4=T) is not double-applied.
            cur_T = getattr(self, "transform_4x4", np.eye(4, dtype=np.float64))
            if np.array_equal(cur_T, np.eye(4, dtype=np.float64)):
                rest = GpuBvhPart.from_rigid_clone(self, name=f"{self.name}_rest")
            else:
                T_inv = np.eye(4, dtype=np.float64)
                R_cur = cur_T[:3, :3]
                T_inv[:3, :3] = R_cur.T
                T_inv[:3, 3] = -(R_cur.T @ cur_T[:3, 3])
                rest = GpuBvhPart.from_rigid_clone(self, transform_4x4=T_inv, name=f"{self.name}_rest")
            # Break self -> _base_clone_src -> self reference cycle to avoid leaking GPU buffers
            rest._base_clone_src = None
            rest.transform_4x4 = np.eye(4, dtype=np.float64)
            self._base_clone_src = rest
        self.update_rigid_transform(self._base_clone_src, mat)
        self.transform_4x4 = mat.copy()
        self._manifold_centered = None
        self._manifold_use_count = 0
        self._open_bdry_buckets_cache = None
        self._open_wn_grid_cache = None
        self._wp_orig_mesh = None
        self._wp_orig_mesh_cubql = None
        self._wp_mesh_cubql = None
        self._swept_ub_f32 = None
        self._swept_lb_f32 = None
        self._wt_cache.clear()
        self._crease_gpu_cache.clear()
        return self

    def translate(self, delta_mm: Sequence[float] | np.ndarray) -> GpuBvhPart:
        """Translate this part in-place on GPU (`wp.Mesh.refit()`) by `delta_mm` relative to current pose."""
        d = np.asarray(delta_mm, dtype=np.float64).reshape(-1)
        if d.size != 3 or not np.all(np.isfinite(d)):
            raise ValueError(f"translate delta_mm must contain 3 finite numbers, got {delta_mm!r}")
        T_inc = np.eye(4, dtype=np.float64)
        T_inc[:3, 3] = d
        cur = getattr(self, "transform_4x4", np.eye(4, dtype=np.float64))
        return self.set_transform(T_inc @ cur)

    @property
    def orig_verts_mm(self) -> np.ndarray:
        return self.verts_mm

    @property
    def orig_tris(self) -> np.ndarray:
        return self.tris

    def _upload_bvh_gpu(self) -> None:
        if wp is None or self.device == "numpy":
            return
        pts_centered = np.ascontiguousarray(self._bvh_verts_mm - self.origin_mm, dtype=np.float32)
        idx_flat = np.ascontiguousarray(self._bvh_tris.ravel(), dtype=np.int32)
        self._wp_points_f32 = wp.array(pts_centered, dtype=wp.vec3f, device=self.device)
        self._wp_indices = wp.array(idx_flat, dtype=wp.int32, device=self.device)
        need_wn = not self.watertight
        self._wp_mesh = self._make_wp_mesh(
            self._wp_points_f32,
            self._wp_indices,
            support_winding_number=need_wn,
            bvh_leaf_size=4 if self.bvh_constructor == "lbvh" and not need_wn else None,
        )
        self._wp_verts_f64 = wp.array(
            np.ascontiguousarray(self._bvh_verts_mm, dtype=np.float64),
            dtype=wp.vec3d,
            device=self.device,
        )
        self._wp_tris_i32 = _view_indices_as_vec3i(self._wp_indices, int(self._bvh_tris.shape[0]))
        if self._bvh_tris is self.tris and self._bvh_verts_mm is self.verts_mm:
            self._wp_orig_verts_f64 = self._wp_verts_f64
            self._wp_orig_indices = self._wp_indices
            self._wp_orig_tris_i32 = self._wp_tris_i32
            self._wp_orig_points_f32 = self._wp_points_f32

    @classmethod
    def from_rigid_clone(
        cls,
        base: GpuBvhPart,
        transform_4x4: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        name: str | None = None,
    ) -> GpuBvhPart:
        """Create a reusable rigid-motion proxy sharing `base`'s topology and pre-subdivided BVH.

        Skips redundant mesh-metrics, manifold3d construction, and triangle subdivision; call
        :meth:`update_rigid_transform` across trajectory poses for zero-allocation GPU refit.
        """
        t0 = time.perf_counter()
        base_coord_scale = max(
            float(np.max(np.abs(base.aabb_min_mm))),
            float(np.max(np.abs(base.aabb_max_mm))),
        )
        mat_init = (
            None
            if transform_4x4 is None
            else _as_rigid_transform_4x4(transform_4x4, max_coord_mm=base_coord_scale)
        )
        obj = cls.__new__(cls)
        obj.name = str(name) if name is not None else f"{base.name}_proxy"
        obj.density_g_mm3 = base.density_g_mm3
        obj.chord_deflection_mm = base.chord_deflection_mm
        obj.metadata = dict(base.metadata)
        obj.tris = base.tris
        obj._tri_normals_cpu = base._tri_normals_cpu
        obj._tri_areas_cpu = base._tri_areas_cpu
        obj._wp_tri_normals_f64 = base._wp_tri_normals_f64
        obj._wp_tri_areas_f64 = base._wp_tri_areas_f64
        obj._gpu_edge_cache = base._gpu_edge_cache
        obj.signed_volume_mm3 = base.signed_volume_mm3
        obj.volume_mm3 = base.volume_mm3
        obj.mass_g = base.mass_g
        obj.surface_area_mm2 = base.surface_area_mm2
        obj._watertight_cache = base._watertight_cache
        obj.diag_mm = base.diag_mm
        obj.bvh_eps_mm = base.bvh_eps_mm
        obj._n_components_cache = base._n_components_cache
        obj._neg_shell_rep_tris_cache = base._neg_shell_rep_tris_cache
        obj._manifold_centered = None
        obj._manifold_use_count = 0
        obj._open_bdry_buckets_cache = None
        obj._open_wn_grid_cache = None
        obj._n_bvh_tris = base._n_bvh_tris
        obj._mean_c_mm = base._mean_c_mm
        obj._bvh_tris_cache = base._bvh_tris_cache
        obj.device = base.device

        obj.verts_mm = base.verts_mm.copy()
        obj.aabb_min_mm = base.aabb_min_mm.copy()
        obj.aabb_max_mm = base.aabb_max_mm.copy()
        obj.origin_mm = base.origin_mm.copy()
        obj._bvh_verts_mm_cache = None if base._bvh_verts_mm_cache is None else base._bvh_verts_mm_cache.copy()
        obj._rep_verts_mm_cache = None if base._rep_verts_mm_cache is None else base._rep_verts_mm_cache.copy()
        obj._pen_pts_mm_cache = None if base._pen_pts_mm_cache is None else base._pen_pts_mm_cache.copy()

        obj._wp_points_f32 = None
        obj._wp_indices = None
        obj._wp_mesh = None
        obj._wp_verts_f64 = None
        obj._wp_tris_i32 = None
        obj._wp_rep_verts_f64_cache = None
        obj._wp_pen_pts_f64_cache = None
        obj._wp_orig_mesh = None
        obj._wp_orig_points_f32 = None
        obj._wp_orig_indices = base._wp_orig_indices
        obj._wp_orig_verts_f64 = None
        obj._wp_orig_tris_i32 = base._wp_orig_tris_i32
        obj._wp_smooth_0 = None
        obj._wp_smooth_1 = None
        obj._wp_smooth_2 = None
        obj._wp_smooth_angle_deg = None
        obj._wp_tri_lb_buf = None
        obj._wp_bounds_buf = None
        obj._wp_active_cnt_buf = None
        obj._wp_pen_buf = None
        obj._cpu_bvh_cache = None
        obj._cpu_orig_bvh_cache = None
        obj._crease_cache = None
        obj._crease_edges_cache = None
        obj._crease_gpu_cache = {}
        obj.bvh_constructor = base.bvh_constructor
        obj._base_verts_local_mm = None
        # Do not pin mutable `base` as rest source: subsequent edits to `base` must never
        # shift later incremental `translate()` / `set_transform()` calls on this clone.
        obj._base_clone_src = None
        obj.transform_4x4 = np.eye(4, dtype=np.float64)
        obj._wt_cache = {}
        obj._cache_lock = threading.RLock()
        obj._wp_orig_mesh_cubql = None
        obj._wp_mesh_cubql = None
        obj._swept_ub_f32 = None
        obj._swept_lb_f32 = None
        obj._geom_version = 0
        obj._k4_tri_frames_cache = None
        obj._k4_pen_pts_f32_cache = None
        obj._k4_tri_clusters_cache = None
        obj._k4_pen_clusters_cache = None
        obj._vert_max_edge_f32_cache = None

        if obj.device != "numpy" and wp is not None and base._wp_verts_f64 is not None:
            if base._wp_points_f32 is not None:
                obj._wp_points_f32 = wp.clone(base._wp_points_f32)
            else:
                pts_centered = np.ascontiguousarray(
                    base._bvh_verts_mm - base.origin_mm, dtype=np.float32
                )
                obj._wp_points_f32 = wp.array(pts_centered, dtype=wp.vec3f, device=obj.device)
            obj._wp_indices = base._wp_indices
            need_wn = (obj._watertight_cache is False) or bool(
                getattr(base._wp_mesh, "support_winding_number", False)
            )
            obj._wp_mesh = obj._make_wp_mesh(
                obj._wp_points_f32,
                obj._wp_indices,
                support_winding_number=need_wn,
                bvh_leaf_size=4 if obj.bvh_constructor == "lbvh" and not need_wn else None,
            )
            obj._wp_verts_f64 = wp.empty_like(base._wp_verts_f64)
            obj._wp_tris_i32 = base._wp_tris_i32
            if base._wp_rep_verts_f64_cache is not None:
                obj._wp_rep_verts_f64_cache = wp.empty_like(base._wp_rep_verts_f64_cache)
            if base._wp_pen_pts_f64_cache is not None:
                obj._wp_pen_pts_f64_cache = wp.empty_like(base._wp_pen_pts_f64_cache)
            if transform_4x4 is None:
                wp.copy(obj._wp_verts_f64, base._wp_verts_f64)
                if obj._wp_rep_verts_f64_cache is not None and base._wp_rep_verts_f64_cache is not None:
                    wp.copy(obj._wp_rep_verts_f64_cache, base._wp_rep_verts_f64_cache)
                if obj._wp_pen_pts_f64_cache is not None and base._wp_pen_pts_f64_cache is not None:
                    wp.copy(obj._wp_pen_pts_f64_cache, base._wp_pen_pts_f64_cache)

        if mat_init is not None:
            obj.update_rigid_transform(base, mat_init)

        obj.build_ms = (time.perf_counter() - t0) * 1.0e3
        return obj

    def update_rigid_transform(
        self,
        base: GpuBvhPart,
        transform_4x4: np.ndarray | Sequence[Sequence[float]],
    ) -> None:
        """Transform this proxy in-place from `base` via `transform_4x4` + GPU `wp.Mesh.refit()`."""
        if not isinstance(base, GpuBvhPart):
            raise TypeError(f"update_rigid_transform expects a GpuBvhPart base, got {type(base).__name__}")
        if base.device != self.device:
            raise ValueError(
                f"update_rigid_transform device mismatch for {self.name!r}: "
                f"proxy device={self.device!r}, base device={base.device!r}"
            )
        if base.n_verts != self.n_verts or base.n_tris != self.n_tris:
            raise ValueError(
                f"update_rigid_transform topology mismatch for {self.name!r}: "
                f"proxy has ({self.n_verts} verts, {self.n_tris} tris), "
                f"base {base.name!r} has ({base.n_verts} verts, {base.n_tris} tris)"
            )
        if base.tris is not self.tris and not np.array_equal(base.tris, self.tris):
            raise ValueError(
                f"update_rigid_transform triangle connectivity mismatch between proxy {self.name!r} "
                f"and base {base.name!r}"
            )
        if base.n_bvh_tris != self.n_bvh_tris:
            raise ValueError(
                f"update_rigid_transform subdivided BVH mismatch for {self.name!r}: "
                f"proxy has {self.n_bvh_tris} BVH tris, base {base.name!r} has {base.n_bvh_tris}"
            )
        use_wp_refit = self.device != "numpy" and wp is not None and self._wp_mesh is not None
        if use_wp_refit:
            if base._wp_verts_f64 is None or self._wp_verts_f64 is None or self._wp_points_f32 is None:
                raise ValueError(
                    f"update_rigid_transform GPU buffers missing for proxy {self.name!r} or base {base.name!r}"
                )
            if (
                int(base._wp_verts_f64.shape[0]) != int(self._wp_verts_f64.shape[0])
                or int(base._wp_verts_f64.shape[0]) != int(self._wp_points_f32.shape[0])
            ):
                raise ValueError(
                    f"update_rigid_transform BVH vertex buffer mismatch for {self.name!r}: "
                    f"proxy has {int(self._wp_verts_f64.shape[0])}, base has {int(base._wp_verts_f64.shape[0])}"
                )
            if base._wp_tris_i32 is not self._wp_tris_i32 and not np.array_equal(base._bvh_tris, self._bvh_tris):
                raise ValueError(
                    f"update_rigid_transform BVH triangle connectivity mismatch for {self.name!r}"
                )
            if self._wp_pen_pts_f64_cache is not None:
                base_wp_pen_chk = base._wp_pen_pts_f64
                if base_wp_pen_chk is None or int(base_wp_pen_chk.shape[0]) != int(self._wp_pen_pts_f64_cache.shape[0]):
                    raise ValueError(
                        f"update_rigid_transform penetration buffer size mismatch for {self.name!r}"
                    )
            if self._wp_rep_verts_f64_cache is not None:
                base_wp_rep_chk = base._wp_rep_verts_f64
                if base_wp_rep_chk is None or int(base_wp_rep_chk.shape[0]) != int(self._wp_rep_verts_f64_cache.shape[0]):
                    raise ValueError(
                        f"update_rigid_transform representative-vertex buffer size mismatch for {self.name!r}"
                    )
        else:
            if int(base._bvh_verts_mm.shape[0]) != int(self._bvh_verts_mm.shape[0]):
                raise ValueError(
                    f"update_rigid_transform BVH vertex count mismatch for {self.name!r}: "
                    f"proxy has {int(self._bvh_verts_mm.shape[0])}, base has {int(base._bvh_verts_mm.shape[0])}"
                )
            if base._bvh_tris is not self._bvh_tris and not np.array_equal(base._bvh_tris, self._bvh_tris):
                raise ValueError(
                    f"update_rigid_transform BVH triangle connectivity mismatch for {self.name!r}"
                )

        base_coord_scale = max(
            float(np.max(np.abs(base.aabb_min_mm))),
            float(np.max(np.abs(base.aabb_max_mm))),
        )
        mat = _as_rigid_transform_4x4(transform_4x4, max_coord_mm=base_coord_scale)
        rot = np.ascontiguousarray(mat[:3, :3], dtype=np.float64)
        trans = np.ascontiguousarray(mat[:3, 3], dtype=np.float64)

        # Exact transformed AABB & origin from original surface vertices
        v_rot = base.verts_mm @ rot.T + trans[None, :]
        if not np.all(np.isfinite(v_rot)) or float(np.max(np.abs(v_rot))) > 1.0e12:
            raise ValueError(
                f"update_rigid_transform produced non-finite or >1e12 mm coordinates for {self.name!r}"
            )
        self.transform_4x4 = mat.copy()
        self.aabb_min_mm = np.ascontiguousarray(v_rot.min(axis=0), dtype=np.float64)
        self.aabb_max_mm = np.ascontiguousarray(v_rot.max(axis=0), dtype=np.float64)
        self.origin_mm = np.ascontiguousarray(
            0.5 * (self.aabb_min_mm + self.aabb_max_mm), dtype=np.float64
        )
        self.tri_normals = np.ascontiguousarray(base.tri_normals @ rot.T, dtype=np.float64)
        self._cpu_bvh_cache = None
        self._cpu_orig_bvh_cache = None
        self._crease_cache = None
        self._crease_edges_cache = None
        self._wp_smooth_angle_deg = None
        self._geom_version = int(getattr(self, "_geom_version", 0)) + 1
        self._wp_tri_normals_f64 = None
        self._wp_orig_verts_f64 = None
        self._wp_orig_points_f32 = None
        self._wp_orig_mesh = None
        self._wp_orig_mesh_cubql = None
        self._wp_mesh_cubql = None
        self._manifold_centered = None
        self._manifold_use_count = 0
        self._open_bdry_buckets_cache = None
        self._open_wn_grid_cache = None
        self._swept_ub_f32 = None
        self._swept_lb_f32 = None
        self._wt_cache.clear()
        self._crease_gpu_cache.clear()
        self._k4_tri_frames_cache = None
        self._k4_pen_pts_f32_cache = None
        self._k4_tri_clusters_cache = None
        self._k4_pen_clusters_cache = None
        self._vert_max_edge_f32_cache = None
        self._surf_extrema_mm_cache = None

        self.verts_mm = np.ascontiguousarray(v_rot, dtype=np.float64)
        if use_wp_refit:
            k = _get_warp_kernels()
            _ensure_warp_module_loaded(k["rigid_transform_bvh"], self.device)
            r0 = wp.vec3d(float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]))
            r1 = wp.vec3d(float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]))
            r2 = wp.vec3d(float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]))
            t_wp = wp.vec3d(float(trans[0]), float(trans[1]), float(trans[2]))
            o_wp = wp.vec3d(
                float(self.origin_mm[0]), float(self.origin_mm[1]), float(self.origin_mm[2])
            )
            self._bvh_verts_mm_cache = None
            self._mean_c_mm = None
            wp.launch(
                k["rigid_transform_bvh"],
                dim=int(base._wp_verts_f64.shape[0]),
                inputs=[
                    base._wp_verts_f64,
                    r0,
                    r1,
                    r2,
                    t_wp,
                    o_wp,
                    self._wp_verts_f64,
                    self._wp_points_f32,
                ],
                device=self.device,
            )
            if self._wp_pen_pts_f64_cache is not None:
                base_wp_pen = base._wp_pen_pts_f64
                wp.launch(
                    k["rigid_transform_vec3d"],
                    dim=int(base_wp_pen.shape[0]),
                    inputs=[base_wp_pen, r0, r1, r2, t_wp, self._wp_pen_pts_f64_cache],
                    device=self.device,
                )
            self._pen_pts_mm_cache = None
            if self._wp_rep_verts_f64_cache is not None:
                base_wp_rep = base._wp_rep_verts_f64
                wp.launch(
                    k["rigid_transform_vec3d"],
                    dim=int(base_wp_rep.shape[0]),
                    inputs=[base_wp_rep, r0, r1, r2, t_wp, self._wp_rep_verts_f64_cache],
                    device=self.device,
                )
            self._rep_verts_mm_cache = None
            self._wp_mesh.refit()
            return

        self.verts_mm = np.ascontiguousarray(v_rot, dtype=np.float64)
        self._bvh_verts_mm = np.ascontiguousarray(
            base._bvh_verts_mm @ rot.T + trans[None, :], dtype=np.float64
        )
        self._pen_pts_mm_cache = None
        self._rep_verts_mm_cache = None

    def _get_wall_crease_bundle(
        self, crease_angle_deg: float, *, need_orig_mesh: bool = True
    ) -> tuple[np.ndarray, Any, Any, Any, Any]:
        """Thread-safe immutable snapshot `(crease_edges, corner_smooth, wp_s0, wp_s1, wp_s2)` for `crease_angle_deg`."""
        with self._cache_lock:
            return self._get_wall_crease_bundle_locked(crease_angle_deg, need_orig_mesh=need_orig_mesh)

    def _get_wall_crease_bundle_locked(
        self, crease_angle_deg: float, *, need_orig_mesh: bool = True
    ) -> tuple[np.ndarray, Any, Any, Any, Any]:
        """Unlocked body of `_get_wall_crease_bundle` (caller holds `self._cache_lock`)."""
        geom_ver = int(getattr(self, "_geom_version", 0))
        angle_key = (geom_ver, float(crease_angle_deg))
        cached = self._crease_gpu_cache.get(angle_key)

        if self.device.startswith("cuda") and wp is not None:
            is_unsubdiv = (
                self.n_bvh_tris == int(self.tris.shape[0])
                and self._wp_verts_f64 is not None
                and int(self._wp_verts_f64.shape[0]) == int(self.verts_mm.shape[0])
            )
            if self._wp_orig_verts_f64 is None:
                if is_unsubdiv and self._wp_verts_f64 is not None:
                    self._wp_orig_verts_f64 = self._wp_verts_f64
                else:
                    self._wp_orig_verts_f64 = wp.array(
                        np.ascontiguousarray(self.verts_mm, dtype=np.float64),
                        dtype=wp.vec3d,
                        device=self.device,
                    )
            if self._wp_orig_indices is None or self._wp_orig_tris_i32 is None:
                if is_unsubdiv and self._wp_indices is not None and self._wp_tris_i32 is not None:
                    self._wp_orig_indices = self._wp_indices
                    self._wp_orig_tris_i32 = self._wp_tris_i32
                else:
                    self._wp_orig_indices = wp.array(
                        np.ascontiguousarray(self.tris.ravel(), dtype=np.int32),
                        dtype=wp.int32,
                        device=self.device,
                    )
                    self._wp_orig_tris_i32 = _view_indices_as_vec3i(
                        self._wp_orig_indices, int(self.tris.shape[0])
                    )
            if self._wp_tri_normals_f64 is None:
                self._wp_tri_normals_f64 = wp.array(
                    np.ascontiguousarray(self.tri_normals, dtype=np.float64),
                    dtype=wp.vec3d,
                    device=self.device,
                )
            if self._wp_tri_areas_f64 is None:
                self._wp_tri_areas_f64 = wp.array(
                    np.ascontiguousarray(self.tri_areas_mm2, dtype=np.float64),
                    dtype=wp.float64,
                    device=self.device,
                )

            if cached is None:
                wp_crease_u8, s0, s1, s2, wt_out, edge_cache = gpu_crease_and_smooth_normals(
                    self._wp_orig_tris_i32,
                    self._wp_tri_normals_f64,
                    self._wp_tri_areas_f64,
                    int(self.verts_mm.shape[0]),
                    crease_angle_deg,
                    self.device,
                    sorted_edges=self._gpu_edge_cache,
                    check_watertight=(self._watertight_cache is None),
                    return_cpu_crease=False,
                )
                if self._gpu_edge_cache is None and edge_cache is not None:
                    self._gpu_edge_cache = edge_cache
                if self._watertight_cache is None and wt_out is not None:
                    self._watertight_cache = bool(wt_out)
                    if not self._watertight_cache:
                        self._upgrade_bvh_winding_number()
                cached = (wp_crease_u8, None, s0, s1, s2)
                self._crease_gpu_cache[angle_key] = cached
                self._wp_smooth_0 = s0
                self._wp_smooth_1 = s1
                self._wp_smooth_2 = s2
                self._wp_smooth_angle_deg = float(crease_angle_deg)
                self._crease_edges_cache = None

            if self._wp_orig_mesh is None and (need_orig_mesh or not self.watertight):
                need_wn = not self.watertight
                if is_unsubdiv:
                    if need_wn and not getattr(self._wp_mesh, "support_winding_number", False):
                        self._upgrade_bvh_winding_number()
                    self._wp_orig_mesh = self._wp_mesh
                    self._wp_orig_points_f32 = self._wp_points_f32
                else:
                    if self._wp_orig_points_f32 is None:
                        self._wp_orig_points_f32 = gpu_center_verts_f32(
                            self._wp_orig_verts_f64, self.origin_mm, self.device
                        )
                    self._wp_orig_mesh = self._make_wp_mesh(
                        self._wp_orig_points_f32,
                        self._wp_orig_indices,
                        support_winding_number=need_wn,
                        bvh_leaf_size=4 if self.bvh_constructor == "lbvh" and not need_wn else None,
                    )
            elif self._wp_orig_points_f32 is None and not is_unsubdiv and self._wp_orig_verts_f64 is not None:
                self._wp_orig_points_f32 = gpu_center_verts_f32(
                    self._wp_orig_verts_f64, self.origin_mm, self.device
                )
            return cached

        if self.device != "numpy" and wp is not None:
            if self._wp_orig_mesh is None:
                need_wn = not self.watertight
                if self._bvh_tris.shape[0] == self.tris.shape[0] and self._bvh_verts_mm.shape[0] == self.verts_mm.shape[0]:
                    if need_wn and not getattr(self._wp_mesh, "support_winding_number", False):
                        self._upgrade_bvh_winding_number()
                    self._wp_orig_mesh = self._wp_mesh
                    self._wp_orig_verts_f64 = self._wp_verts_f64
                    self._wp_orig_tris_i32 = self._wp_tris_i32
                    self._wp_orig_points_f32 = self._wp_points_f32
                    self._wp_orig_indices = self._wp_indices
                else:
                    pts_c = np.ascontiguousarray(self.verts_mm - self.origin_mm, dtype=np.float32)
                    idx_f = np.ascontiguousarray(self.tris.ravel(), dtype=np.int32)
                    self._wp_orig_points_f32 = wp.array(pts_c, dtype=wp.vec3f, device=self.device)
                    self._wp_orig_indices = wp.array(idx_f, dtype=wp.int32, device=self.device)
                    self._wp_orig_mesh = self._make_wp_mesh(
                        self._wp_orig_points_f32,
                        self._wp_orig_indices,
                        support_winding_number=need_wn,
                        bvh_leaf_size=4 if self.bvh_constructor == "lbvh" and not need_wn else None,
                    )
                    self._wp_orig_verts_f64 = wp.array(
                        np.ascontiguousarray(self.verts_mm, dtype=np.float64),
                        dtype=wp.vec3d,
                        device=self.device,
                    )
                    self._wp_orig_tris_i32 = _view_indices_as_vec3i(
                        self._wp_orig_indices, int(self.tris.shape[0])
                    )
            if self._wp_tri_normals_f64 is None:
                self._wp_tri_normals_f64 = wp.array(
                    self.tri_normals, dtype=wp.vec3d, device=self.device
                )

        if cached is not None:
            return cached

        crease_edges, corner_smooth = _compute_crease_and_smooth_normals(
            self.verts_mm, self.tris, self.tri_normals, crease_angle_deg=crease_angle_deg
        )
        s0 = s1 = s2 = None
        if self.device != "numpy" and wp is not None:
            s0 = wp.array(
                np.ascontiguousarray(corner_smooth[:, 0, :]), dtype=wp.vec3d, device=self.device
            )
            s1 = wp.array(
                np.ascontiguousarray(corner_smooth[:, 1, :]), dtype=wp.vec3d, device=self.device
            )
            s2 = wp.array(
                np.ascontiguousarray(corner_smooth[:, 2, :]), dtype=wp.vec3d, device=self.device
            )
            self._wp_smooth_0 = s0
            self._wp_smooth_1 = s1
            self._wp_smooth_2 = s2
            self._wp_smooth_angle_deg = float(crease_angle_deg)
        self._crease_cache = (float(crease_angle_deg), crease_edges, corner_smooth)
        cached = (crease_edges, corner_smooth, s0, s1, s2)
        self._crease_gpu_cache[angle_key] = cached
        return cached

    def _ensure_orig_gpu_mesh(self, crease_angle_deg: float) -> tuple[np.ndarray, Any]:
        """Ensure original (un-subdivided) mesh + smooth normals are ready for ray-casting."""
        with self._cache_lock:
            return self._ensure_orig_gpu_mesh_locked(crease_angle_deg)

    def _ensure_orig_gpu_mesh_locked(self, crease_angle_deg: float) -> tuple[np.ndarray, Any]:
        """Unlocked body of `_ensure_orig_gpu_mesh` (caller holds `self._cache_lock`)."""
        ce, cs, _, _, _ = self._get_wall_crease_bundle_locked(crease_angle_deg)
        if not isinstance(ce, np.ndarray):
            ce = np.asarray(ce.numpy(), dtype=np.uint8).reshape(int(self.tris.shape[0]), 3).view(bool)
            self._crease_edges_cache = (float(crease_angle_deg), ce)
        return ce, cs

    def _get_crease_and_smooth(self, crease_angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
        with self._cache_lock:
            ce, cs, s0, s1, s2 = self._get_wall_crease_bundle_locked(crease_angle_deg)
            if not isinstance(ce, np.ndarray):
                ce = np.asarray(ce.numpy(), dtype=np.uint8).reshape(int(self.tris.shape[0]), 3).view(bool)
                self._crease_edges_cache = (float(crease_angle_deg), ce)
            if cs is None and s0 is not None:
                cs = np.ascontiguousarray(
                    np.stack([s0.numpy(), s1.numpy(), s2.numpy()], axis=1),
                    dtype=np.float64,
                )
            return ce, cs

    def _get_cpu_bvh(self) -> tuple[np.ndarray, _CpuBvh]:
        if self._cpu_bvh_cache is None:
            with self._cache_lock:
                if self._cpu_bvh_cache is None:
                    if (
                        self._cpu_orig_bvh_cache is not None
                        and self._bvh_tris is self.tris
                        and self._bvh_verts_mm is self.verts_mm
                    ):
                        self._cpu_bvh_cache = self._cpu_orig_bvh_cache
                    else:
                        tri_pts = self._bvh_verts_mm[self._bvh_tris]
                        self._cpu_bvh_cache = _build_cpu_bvh(tri_pts)
        return self._cpu_bvh_cache.tri_pts, self._cpu_bvh_cache

    def _get_cpu_orig_bvh(self) -> tuple[np.ndarray, _CpuBvh]:
        if self._cpu_orig_bvh_cache is None:
            with self._cache_lock:
                if self._cpu_orig_bvh_cache is None:
                    if (
                        self._cpu_bvh_cache is not None
                        and self._bvh_tris is self.tris
                        and self._bvh_verts_mm is self.verts_mm
                    ):
                        self._cpu_orig_bvh_cache = self._cpu_bvh_cache
                    else:
                        tri_pts = self.verts_mm[self.tris]
                        self._cpu_orig_bvh_cache = _build_cpu_bvh(tri_pts)
        return self._cpu_orig_bvh_cache.tri_pts, self._cpu_orig_bvh_cache

    def translated(self, offset_mm: Sequence[float] | np.ndarray, *, name: str | None = None) -> GpuBvhPart:
        off_raw = np.asarray(offset_mm, dtype=np.float64)
        if off_raw.size != 3:
            raise ValueError(f"translated offset_mm must contain 3 finite numbers, got shape {off_raw.shape}")
        off = off_raw.reshape(3)
        if not np.all(np.isfinite(off)):
            raise ValueError(f"translated offset_mm must contain 3 finite numbers, got {off.tolist()}")
        T_shift = np.eye(4, dtype=np.float64)
        T_shift[:3, 3] = off
        return GpuBvhPart(
            name=self.name if name is None else name,
            verts_mm=self.verts_mm + off[None, :],
            tris=self.tris,
            transform_4x4=None,
            density_g_mm3=self.density_g_mm3,
            chord_deflection_mm=self.chord_deflection_mm,
            ensure_outward=False,
            device=self.device,
            bvh_constructor=self.bvh_constructor,
            metadata=self.metadata,
        )


def _coerce_part(
    item: Any,
    *,
    default_name: str = "part",
    device: str | None = None,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
) -> GpuBvhPart:
    if isinstance(item, GpuBvhPart):
        if device is not None and resolve_device(device) != item.device:
            return GpuBvhPart(
                name=item.name,
                verts_mm=item.verts_mm,
                tris=item.tris,
                density_g_mm3=item.density_g_mm3,
                chord_deflection_mm=item.chord_deflection_mm,
                ensure_outward=False,
                device=device,
                metadata=item.metadata,
            )
        return item
    if isinstance(item, (str, Path)):
        p_path = Path(item)
        suf = p_path.suffix.lower()
        if suf in (".stl", ".obj"):
            return load_part_from_file(p_path, name=default_name, device=device)
        return GpuBvhPart.from_step(
            default_name,
            item,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
            device=device,
        )
    if isinstance(item, (bytes, bytearray, memoryview)):
        return GpuBvhPart.from_step(
            default_name,
            item,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
            device=device,
        )
    if isinstance(item, Mapping):
        name = str(item.get("name", default_name))
        T = item.get("transform_4x4")
        dens = float(item.get("density_g_mm3", 2.70e-3))
        if "part" in item and isinstance(item["part"], GpuBvhPart):
            base = item["part"]
            if T is None:
                return _coerce_part(base, default_name=name, device=device)
            return GpuBvhPart(
                name=name,
                verts_mm=base.verts_mm,
                tris=base.tris,
                transform_4x4=T,
                density_g_mm3=base.density_g_mm3,
                chord_deflection_mm=base.chord_deflection_mm,
                device=device or base.device,
                metadata=base.metadata,
            )
        if "stl" in item:
            return GpuBvhPart.from_stl(
                name, item["stl"], transform_4x4=T, density_g_mm3=dens, device=device
            )
        if "obj" in item:
            return GpuBvhPart.from_obj(
                name, item["obj"], transform_4x4=T, density_g_mm3=dens, device=device
            )
        if "path" in item:
            return load_part_from_file(
                item["path"],
                name=name,
                transform_4x4=T,
                linear_deflection_mm=float(item.get("linear_deflection_mm", linear_deflection_mm)),
                angular_deflection_rad=float(item.get("angular_deflection_rad", angular_deflection_rad)),
                density_g_mm3=dens,
                device=device,
            )
        if "step" in item or "step_path" in item or "step_bytes" in item:
            src = item.get("step", item.get("step_path", item.get("step_bytes")))
            return GpuBvhPart.from_step(
                name,
                src,
                transform_4x4=T,
                linear_deflection_mm=float(item.get("linear_deflection_mm", linear_deflection_mm)),
                angular_deflection_rad=float(item.get("angular_deflection_rad", angular_deflection_rad)),
                density_g_mm3=dens,
                device=device,
            )
        if "verts_mm" in item and "tris" in item:
            return GpuBvhPart.from_mesh(
                name,
                item["verts_mm"],
                item["tris"],
                transform_4x4=T,
                density_g_mm3=dens,
                chord_deflection_mm=float(item.get("chord_deflection_mm", 0.0)),
                device=device,
            )
    if isinstance(item, tuple) and len(item) == 2:
        return GpuBvhPart.from_mesh(default_name, item[0], item[1], device=device)
    raise TypeError(f"Unsupported part specification for {default_name!r}: {type(item).__name__}")


@dataclass(slots=True)
class _StepPartSpec:
    name: str
    source: str | bytes
    linear_deflection_mm: float
    angular_deflection_rad: float
    transform_4x4: Any
    density_g_mm3: float


def _extract_step_spec(
    item: Any,
    *,
    default_name: str,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
) -> _StepPartSpec | None:
    if isinstance(item, GpuBvhPart):
        return None
    if isinstance(item, (str, Path)):
        if Path(item).suffix.lower() in (".step", ".stp"):
            return _StepPartSpec(
                name=default_name,
                source=str(item),
                linear_deflection_mm=float(linear_deflection_mm),
                angular_deflection_rad=float(angular_deflection_rad),
                transform_4x4=None,
                density_g_mm3=2.70e-3,
            )
        return None
    if isinstance(item, (bytes, bytearray, memoryview)):
        head = bytes(item[:256])
        if b"ISO-10303-21" in head:
            return _StepPartSpec(
                name=default_name,
                source=bytes(item),
                linear_deflection_mm=float(linear_deflection_mm),
                angular_deflection_rad=float(angular_deflection_rad),
                transform_4x4=None,
                density_g_mm3=2.70e-3,
            )
        return None
    if isinstance(item, Mapping):
        if "part" in item and isinstance(item["part"], GpuBvhPart):
            return None
        name = str(item.get("name", default_name))
        transform = item.get("transform_4x4")
        dens = float(item.get("density_g_mm3", 2.70e-3))
        lin = float(item.get("linear_deflection_mm", linear_deflection_mm))
        ang = float(item.get("angular_deflection_rad", angular_deflection_rad))
        if "step" in item or "step_path" in item or "step_bytes" in item:
            src = item.get("step", item.get("step_path", item.get("step_bytes")))
            if isinstance(src, Path):
                src = str(src)
            elif isinstance(src, (bytearray, memoryview)):
                src = bytes(src)
            if isinstance(src, (str, bytes)):
                return _StepPartSpec(
                    name=name,
                    source=src,
                    linear_deflection_mm=lin,
                    angular_deflection_rad=ang,
                    transform_4x4=transform,
                    density_g_mm3=dens,
                )
        elif "path" in item and isinstance(item["path"], (str, Path)):
            if Path(item["path"]).suffix.lower() in (".step", ".stp"):
                return _StepPartSpec(
                    name=name,
                    source=str(item["path"]),
                    linear_deflection_mm=lin,
                    angular_deflection_rad=ang,
                    transform_4x4=transform,
                    density_g_mm3=dens,
                )
    return None


def _build_part_from_step_mesh(
    spec: _StepPartSpec,
    verts_mm: np.ndarray,
    tris: np.ndarray,
    exact_vol: float,
    meta: dict[str, Any],
    *,
    device: str | None,
) -> GpuBvhPart:
    meta_out = dict(meta)
    meta_out["exact_occt_volume_mm3"] = float(exact_vol)
    meta_out["linear_deflection_mm"] = float(spec.linear_deflection_mm)
    meta_out["angular_deflection_rad"] = float(spec.angular_deflection_rad)
    return GpuBvhPart(
        name=spec.name,
        verts_mm=verts_mm,
        tris=tris,
        transform_4x4=spec.transform_4x4,
        density_g_mm3=spec.density_g_mm3,
        chord_deflection_mm=float(spec.linear_deflection_mm),
        ensure_outward=True,
        device=device,
        metadata=meta_out,
    )


def _normalize_parts_map(
    parts: Mapping[str, Any] | Sequence[Any],
    *,
    device: str | None = None,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
) -> dict[str, GpuBvhPart]:
    is_mapping = isinstance(parts, Mapping)
    target_dev = resolve_device(device) if device is not None else None
    if is_mapping:
        if not parts:
            return {}
        # Zero-overhead fast path when caller passes an already-built dict[str, GpuBvhPart]
        if target_dev is None:
            if all(type(k) is str and isinstance(v, GpuBvhPart) for k, v in parts.items()):
                return parts if type(parts) is dict else dict(parts)
        else:
            if all(
                type(k) is str and isinstance(v, GpuBvhPart) and v.device == target_dev
                for k, v in parts.items()
            ):
                return parts if type(parts) is dict else dict(parts)
        entries: list[tuple[str | None, str, Any]] = [
            (str(name), str(name), item) for name, item in parts.items()
        ]
    else:
        entries = [
            (None, item.name if isinstance(item, GpuBvhPart) else f"part_{idx}", item)
            for idx, item in enumerate(parts)
        ]

    n_entries = len(entries)
    if n_entries == 0:
        return {}

    step_jobs: list[tuple[int, _StepPartSpec]] = []
    step_spec_by_idx: dict[int, _StepPartSpec] = {}
    for entry_idx, (_, default_name, item) in enumerate(entries):
        spec = _extract_step_spec(
            item,
            default_name=default_name,
            linear_deflection_mm=linear_deflection_mm,
            angular_deflection_rad=angular_deflection_rad,
        )
        if spec is not None:
            step_jobs.append((entry_idx, spec))
            step_spec_by_idx[entry_idx] = spec

    built_parts: list[GpuBvhPart | None] = [None] * n_entries
    pool = _get_step_pool(len(step_jobs))

    if pool is not None:
        fut_to_job: dict[concurrent.futures.Future[Any], tuple[int, _StepPartSpec]] = {}
        submitted_ok = True
        try:
            for entry_idx, spec in step_jobs:
                fut = pool.submit(
                    _extract_step_worker,
                    (spec.source, spec.linear_deflection_mm, spec.angular_deflection_rad, False),
                )
                fut_to_job[fut] = (entry_idx, spec)
        except (
            concurrent.futures.process.BrokenProcessPool,
            RuntimeError,
            OSError,
            PermissionError,
        ):
            _reset_step_pool()
            submitted_ok = False
            for fut in fut_to_job:
                fut.cancel()
            fut_to_job.clear()

        if submitted_ok:
            for entry_idx, (_, default_name, item) in enumerate(entries):
                if entry_idx not in step_spec_by_idx:
                    built_parts[entry_idx] = _coerce_part(
                        item,
                        default_name=default_name,
                        device=device,
                        linear_deflection_mm=linear_deflection_mm,
                        angular_deflection_rad=angular_deflection_rad,
                    )
            try:
                for fut in concurrent.futures.as_completed(fut_to_job):
                    entry_idx, spec = fut_to_job[fut]
                    verts_mm, tris, exact_vol, meta = fut.result()
                    built_parts[entry_idx] = _build_part_from_step_mesh(
                        spec, verts_mm, tris, exact_vol, meta, device=device
                    )
            except concurrent.futures.process.BrokenProcessPool:
                _reset_step_pool()
                for fut in fut_to_job:
                    fut.cancel()
            except Exception:
                for fut in fut_to_job:
                    fut.cancel()
                raise

    has_step_backend = bool(step_jobs) and (step_backend_available() is not None)
    for entry_idx, (_, default_name, item) in enumerate(entries):
        if built_parts[entry_idx] is not None:
            continue
        spec = step_spec_by_idx.get(entry_idx)
        if spec is not None and has_step_backend:
            verts_mm, tris, exact_vol, meta = extract_step_surface_mesh_from_source(
                spec.source,
                linear_deflection_mm=spec.linear_deflection_mm,
                angular_deflection_rad=spec.angular_deflection_rad,
                check_brep=False,
            )
            built_parts[entry_idx] = _build_part_from_step_mesh(
                spec, verts_mm, tris, exact_vol, meta, device=device
            )
        else:
            built_parts[entry_idx] = _coerce_part(
                item,
                default_name=default_name,
                device=device,
                linear_deflection_mm=linear_deflection_mm,
                angular_deflection_rad=angular_deflection_rad,
            )

    out: dict[str, GpuBvhPart] = {}
    if is_mapping:
        for (slot_key, _, _), part in zip(entries, built_parts):
            assert slot_key is not None and part is not None
            out[slot_key] = part
    else:
        for part in built_parts:
            assert part is not None
            if part.name in out:
                raise ValueError(f"Duplicate part name: {part.name!r}")
            out[part.name] = part
    return out


