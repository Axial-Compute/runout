"""Static multi-part assembly clearance, overlap volume, keep-out & coaxiality verification."""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .distance import (
    _is_chord_tangent_exempt,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
)
from .mesh_utils import _aabb_gap_batch_f64, _manifold3d_available, _orthonormal_basis_from_z
from .part import GpuBvhPart, _normalize_parts_map
from .runtime import resolve_device
from .swept import _names_tuple
from .types import (
    BoltCircleSpec,
    CoaxialBoreSpec,
    CoaxialityResult,
    KeepOutCheckResult,
    KeepOutSpec,
    OVERLAP_TOL_MM3,
    PairGeometryResult,
    PrecisionPreset,
    StepAssemblyGeometryResult,
    resolve_precision_preset,
)

def _sap_aabb_pairs_f64(
    los: np.ndarray,
    his: np.ndarray,
    max_gap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N log N + K) 3D Sweep-And-Prune finding all pairs (i < j) with aabb_gap <= max_gap."""
    n_p = int(los.shape[0])
    if n_p < 2:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    mg = float(max_gap)
    ar1 = np.arange(1, n_p + 1, dtype=np.int64)
    best_ax = 0
    best_order: np.ndarray | None = None
    best_counts: np.ndarray | None = None
    best_cost = -1
    for ax in range(3):
        order = np.argsort(los[:, ax], kind="mergesort")
        s_lo = los[order, ax]
        s_hi = his[order, ax]
        end = np.searchsorted(s_lo, s_hi + mg, side="right")
        counts = np.maximum(0, end - ar1)
        cost = int(np.sum(counts))
        if best_cost < 0 or cost < best_cost:
            best_cost = cost
            best_ax = ax
            best_order = order
            best_counts = counts
            if cost == 0:
                break

    assert best_order is not None and best_counts is not None
    if best_cost == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )

    ax1 = (best_ax + 1) % 3
    ax2 = (best_ax + 2) % 3
    nz = np.flatnonzero(best_counts > 0)
    c_nz = best_counts[nz]
    mg_sq = mg * mg

    ii_parts: list[np.ndarray] = []
    jj_parts: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []

    n_nz = int(nz.size)
    pos = 0
    chunk_limit = 524_288
    c_cumsum = np.cumsum(c_nz)
    while pos < n_nz:
        base_c = int(c_cumsum[pos - 1]) if pos > 0 else 0
        nxt = int(np.searchsorted(c_cumsum, base_c + chunk_limit, side="right"))
        if nxt <= pos:
            nxt = pos + 1
        nz_c = nz[pos:nxt]
        cnt_c = c_nz[pos:nxt]
        tot = int(c_cumsum[nxt - 1]) - base_c
        starts = np.empty(cnt_c.size, dtype=np.int64)
        starts[0] = 0
        if cnt_c.size > 1:
            np.cumsum(cnt_c[:-1], out=starts[1:])
        src_s = np.repeat(nz_c, cnt_c)
        offs = np.arange(tot, dtype=np.int64) - np.repeat(starts, cnt_c)
        dst_s = src_s + 1 + offs

        i_raw = best_order[src_s]
        j_raw = best_order[dst_s]

        # Filter on ax1 first (cheapest reject), then ax2, then exact Euclidean 3D AABB gap
        d1 = np.maximum(
            0.0,
            np.maximum(los[i_raw, ax1] - his[j_raw, ax1], los[j_raw, ax1] - his[i_raw, ax1]),
        )
        m1 = d1 <= mg
        if np.any(m1):
            i1 = i_raw[m1]
            j1 = j_raw[m1]
            d1_k = d1[m1]
            d2 = np.maximum(
                0.0,
                np.maximum(los[i1, ax2] - his[j1, ax2], los[j1, ax2] - his[i1, ax2]),
            )
            m2 = d2 <= mg
            if np.any(m2):
                i2 = i1[m2]
                j2 = j1[m2]
                d1_2 = d1_k[m2]
                d2_2 = d2[m2]
                d0_2 = np.maximum(
                    0.0,
                    np.maximum(
                        los[i2, best_ax] - his[j2, best_ax],
                        los[j2, best_ax] - his[i2, best_ax],
                    ),
                )
                g_sq = d0_2 * d0_2 + d1_2 * d1_2 + d2_2 * d2_2
                mg_m = g_sq <= mg_sq
                if np.any(mg_m):
                    ia = i2[mg_m]
                    ib = j2[mg_m]
                    ii_parts.append(np.minimum(ia, ib).astype(np.int32, copy=False))
                    jj_parts.append(np.maximum(ia, ib).astype(np.int32, copy=False))
                    g_parts.append(np.sqrt(g_sq[mg_m]))
        pos = nxt

    if not ii_parts:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    if len(ii_parts) == 1:
        return ii_parts[0], jj_parts[0], g_parts[0]
    return np.concatenate(ii_parts), np.concatenate(jj_parts), np.concatenate(g_parts)


def _shallow_overlap_can_exceed_tol(
    pa: GpuBvhPart,
    pb: GpuBvhPart,
    overlap_tol_mm3: float,
) -> bool:
    """Return True if an unflagged shallow overlap below FP64 surface tolerance
    could physically reach ``overlap_tol_mm3``.

    Rotation-invariant: checks strict 3-axis AABB overlap (with no upper cap on
    world-axis overlap extent) and bounds hidden collar volume using the exact
    ``surf_tol`` of ``_cpu_shallow_penetration_refine_fp64`` times the smaller
    solid's surface area.
    """
    ov_ext = np.minimum(pa.aabb_max_mm, pb.aabb_max_mm) - np.maximum(
        pa.aabb_min_mm, pb.aabb_min_mm
    )
    if float(np.min(ov_ext)) <= 0.0:
        return False
    if overlap_tol_mm3 <= 0.0:
        return True
    scale = max(1.0, float(pa.diag_mm), float(pb.diag_mm))
    d_hidden_ub = 10.0 * max(1.0e-10, 1.0e-12 * scale)
    area_ub = min(float(pa.surface_area_mm2), float(pb.surface_area_mm2))
    return (d_hidden_ub * area_ub) >= float(overlap_tol_mm3)


def _build_keepout_part(spec: KeepOutSpec, device: str | None) -> GpuBvhPart:
    """Create a watertight exact `GpuBvhPart` representing a box or cylinder keep-out."""
    if not math.isfinite(float(spec.min_clearance_mm)):
        raise ValueError(
            f"Keep-out {spec.name!r} min_clearance_mm must be finite, got {spec.min_clearance_mm!r}"
        )
    if spec.kind == "box":
        if spec.box_min_mm is None or spec.box_max_mm is None:
            raise ValueError(f"Box keep-out {spec.name!r} requires box_min_mm and box_max_mm")
        lo = np.asarray(spec.box_min_mm, dtype=np.float64).reshape(3)
        hi = np.asarray(spec.box_max_mm, dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError(f"Box keep-out {spec.name!r} requires finite box_min_mm and box_max_mm")
        if np.any(hi <= lo):
            raise ValueError(f"Box keep-out {spec.name!r} has non-positive extent")
        x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
        x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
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
        return GpuBvhPart.from_mesh(spec.name, verts, tris, device=device)

    if spec.kind == "cylinder":
        if spec.origin_mm is None or not (math.isfinite(float(spec.radius_mm)) and spec.radius_mm > 0.0):
            raise ValueError(f"Cylinder keep-out {spec.name!r} requires origin_mm and finite radius_mm > 0")
        origin = np.asarray(spec.origin_mm, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(origin)):
            raise ValueError(f"Cylinder keep-out {spec.name!r} requires finite origin_mm")
        e1, e2, axis = _orthonormal_basis_from_z(np.asarray(spec.axis, dtype=np.float64))
        if (spec.z_min_mm is None) != (spec.z_max_mm is None):
            raise ValueError(
                f"Cylinder keep-out {spec.name!r} must specify both z_min_mm and z_max_mm, or neither"
            )
        if spec.z_min_mm is not None and spec.z_max_mm is not None:
            z0, z1 = float(spec.z_min_mm), float(spec.z_max_mm)
            if not (math.isfinite(z0) and math.isfinite(z1)):
                raise ValueError(f"Cylinder keep-out {spec.name!r} requires finite z_min_mm and z_max_mm")
        else:
            if not (math.isfinite(float(spec.length_mm)) and spec.length_mm > 0.0):
                raise ValueError(f"Cylinder keep-out {spec.name!r} requires length_mm > 0 or z_min/z_max")
            z0, z1 = 0.0, float(spec.length_mm)
        if z1 <= z0:
            raise ValueError(f"Cylinder keep-out {spec.name!r} has non-positive axial span")
        # Adaptive circumscribed polygon: exact inradius == radius_mm (never undersizes keep-out),
        # with max vertex excess <= 1 um (capped at 1024 segments).
        r_nom = float(spec.radius_mm)
        cos_half = max(0.0, min(1.0, 1.0 - 1.0e-3 / max(r_nom, 1.0e-3)))
        half_ang = math.acos(cos_half)
        n_seg = 64 if half_ang <= 0.0 else max(64, min(1024, int(math.ceil(math.pi / half_ang))))
        r_circ = r_nom / math.cos(math.pi / float(n_seg))
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        ring = r_circ * (np.cos(ang)[:, None] * e1[None, :] + np.sin(ang)[:, None] * e2[None, :])
        bot_c = origin + z0 * axis
        top_c = origin + z1 * axis
        v_bot = bot_c[None, :] + ring
        v_top = top_c[None, :] + ring
        verts = np.vstack([v_bot, v_top, bot_c[None, :], top_c[None, :]])
        ib = 2 * n_seg
        it = 2 * n_seg + 1
        tris_l: list[tuple[int, int, int]] = []
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris_l.append((i, j, n_seg + j))
            tris_l.append((i, n_seg + j, n_seg + i))
            tris_l.append((ib, j, i))
            tris_l.append((it, n_seg + i, n_seg + j))
        return GpuBvhPart.from_mesh(spec.name, verts, np.array(tris_l, dtype=np.int32), device=device)

    raise ValueError(f"Unsupported keep-out kind: {spec.kind!r}")


def _coerce_keepout(item: KeepOutSpec | Mapping[str, Any]) -> KeepOutSpec:
    if isinstance(item, KeepOutSpec):
        return item
    return KeepOutSpec(
        name=str(item["name"]),
        kind=item["kind"],
        min_clearance_mm=float(item.get("min_clearance_mm", 0.0)),
        parts=None if item.get("parts") is None else _names_tuple(item["parts"]),
        box_min_mm=None if item.get("box_min_mm") is None else tuple(float(v) for v in item["box_min_mm"]),
        box_max_mm=None if item.get("box_max_mm") is None else tuple(float(v) for v in item["box_max_mm"]),
        origin_mm=None if item.get("origin_mm") is None else tuple(float(v) for v in item["origin_mm"]),
        axis=tuple(float(v) for v in item.get("axis", (0.0, 0.0, 1.0))),
        radius_mm=float(item.get("radius_mm", 0.0)),
        length_mm=float(item.get("length_mm", 0.0)),
        z_min_mm=None if item.get("z_min_mm") is None else float(item["z_min_mm"]),
        z_max_mm=None if item.get("z_max_mm") is None else float(item["z_max_mm"]),
    )


def _fit_cylindrical_feature_axis(
    part: GpuBvhPart,
    origin_mm: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    axis: np.ndarray,
    z_span: tuple[float, float],
    nom_radius: float,
    radial_tol: float,
    is_bore: bool | None,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, int]:
    """Fit exact FP64 cylinder center (2D) & axis direction from radial mesh triangles."""
    tri_pts = part.verts_mm[part.tris]
    cent = tri_pts.mean(axis=1)
    rel = cent - origin_mm[None, :]
    z = rel @ axis
    x = rel @ e1
    y = rel @ e2
    r = np.hypot(x, y)

    vol_sign = -1.0 if (part.watertight and float(part.signed_volume_mm3) < 0.0) else 1.0
    out_normals = part.tri_normals * vol_sign

    z0, z1 = min(z_span[0], z_span[1]), max(z_span[0], z_span[1])
    mask = (z >= z0 - 1.0e-6) & (z <= z1 + 1.0e-6) & (np.abs(r - nom_radius) <= radial_tol)
    n_ax = np.abs(out_normals @ axis)
    mask &= n_ax < 0.35
    if is_bore is not None and np.any(mask):
        # Outward normal of solid points INWARD toward axis for a bore, OUTWARD for a shaft
        rad_dir = np.where((r > 1.0e-12)[:, None], (x[:, None] * e1[None, :] + y[:, None] * e2[None, :]) / np.maximum(r, 1.0e-12)[:, None], 0.0)
        rad_dot = np.einsum("ij,ij->i", out_normals, rad_dir)
        mask &= (rad_dot < -0.5) if is_bore else (rad_dot > 0.5)

    idx = np.flatnonzero(mask)
    if idx.size < 6:
        return None, None, None, int(idx.size)

    # Area-weighted normal scatter matrix M = sum(w_i n_i n_i^T) / sum(w_i):
    # Cylinder side normals span the 2D plane orthogonal to the true cylinder axis regardless of axial length.
    n_sel = out_normals[idx]
    w_sel = np.maximum(part.tri_areas_mm2[idx], 1.0e-12)
    w_sum = float(np.sum(w_sel))
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        return None, None, None, int(idx.size)
    scatter = (n_sel.T * w_sel) @ n_sel / w_sum
    eigvals, eigvecs = np.linalg.eigh(scatter)
    lam0, lam1 = float(eigvals[0]), float(eigvals[1])
    if lam1 < 1.0e-3 or lam0 >= 0.25 * lam1:
        # Degenerate (flat/collinear normals) or non-cylindrical normal distribution -> fail closed
        return None, None, None, int(idx.size)
    axis_fit = np.ascontiguousarray(eigvecs[:, 0], dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis_fit))
    if not (math.isfinite(axis_norm) and axis_norm > 1.0e-12):
        return None, None, None, int(idx.size)
    axis_fit = axis_fit / axis_norm
    if float(axis_fit @ axis) < 0.0:
        axis_fit = -axis_fit

    # Use vertices of matching triangles for exact circle/cylinder least-squares fit in the
    # fitted cylinder's own orthogonal cross-section frame (f1, f2, axis_fit).
    f1, f2, _ = _orthonormal_basis_from_z(axis_fit)
    v_idx = np.unique(part.tris[idx].ravel())
    v_rel = part.verts_mm[v_idx] - origin_mm[None, :]
    vx = v_rel @ f1
    vy = v_rel @ f2
    vz = v_rel @ axis_fit
    z_mid = 0.5 * (float(np.min(vz)) + float(np.max(vz)))

    # Kåsa algebraic circle fit in (vx, vy): vx^2 + vy^2 = 2*cx*vx + 2*cy*vy + c (+ c_z * vz_c for tapers)
    b = vx * vx + vy * vy
    if float(np.ptp(vz)) > 1.0e-6:
        vz_c = vz - z_mid
        A = np.column_stack([2.0 * vx, 2.0 * vy, np.ones_like(vx), vz_c])
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    else:
        A = np.column_stack([2.0 * vx, 2.0 * vy, np.ones_like(vx)])
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    r_fit = math.sqrt(max(0.0, cx * cx + cy * cy + c_val))

    point_3d = np.ascontiguousarray(
        origin_mm + cx * f1 + cy * f2 + z_mid * axis_fit, dtype=np.float64
    )
    return point_3d, axis_fit, r_fit, int(idx.size)


def _eval_coaxial_bore(
    spec: CoaxialBoreSpec, parts_map: Mapping[str, GpuBvhPart]
) -> CoaxialityResult:
    if spec.part_a not in parts_map or spec.part_b not in parts_map:
        return CoaxialityResult(
            name=spec.name,
            part_a=spec.part_a,
            part_b=spec.part_b,
            passed=False,
            axis_offset_mm=float("inf"),
            tilt_deg=float("inf"),
            fitted_radius_a_mm=None,
            fitted_radius_b_mm=None,
            n_tris_a=0,
            n_tris_b=0,
            note="missing part in assembly",
        )
    origin = np.asarray(spec.axis_origin_mm, dtype=np.float64).reshape(3)
    e1, e2, axis = _orthonormal_basis_from_z(np.asarray(spec.axis_dir, dtype=np.float64))
    r_b_nom = spec.nominal_radius_mm if spec.nominal_radius_b_mm is None else spec.nominal_radius_b_mm

    pa, ax_a, ra, na = _fit_cylindrical_feature_axis(
        parts_map[spec.part_a], origin, e1, e2, axis,
        spec.z_span_a_mm, spec.nominal_radius_mm, spec.radial_search_tol_mm, spec.is_bore_a,
    )
    pb, ax_b, rb, nb = _fit_cylindrical_feature_axis(
        parts_map[spec.part_b], origin, e1, e2, axis,
        spec.z_span_b_mm, r_b_nom, spec.radial_search_tol_mm, spec.is_bore_b,
    )
    if pa is None or pb is None or ax_a is None or ax_b is None:
        return CoaxialityResult(
            name=spec.name,
            part_a=spec.part_a,
            part_b=spec.part_b,
            passed=False,
            axis_offset_mm=float("inf"),
            tilt_deg=float("inf"),
            fitted_radius_a_mm=ra,
            fitted_radius_b_mm=rb,
            n_tris_a=na,
            n_tris_b=nb,
            note=f"insufficient cylindrical triangles found (n_a={na}, n_b={nb})",
        )
    if float(ax_a @ ax_b) < 0.0:
        ax_b = -ax_b
    u_ref = ax_a + ax_b
    u_norm = float(np.linalg.norm(u_ref))
    u_ref = (u_ref / u_norm) if u_norm > 1.0e-12 else axis
    datum_mid = 0.5 * (pa + pb)
    da_den = float(ax_a @ u_ref)
    db_den = float(ax_b @ u_ref)
    qa = pa + (float((datum_mid - pa) @ u_ref) / da_den) * ax_a if abs(da_den) > 1.0e-12 else pa
    qb = pb + (float((datum_mid - pb) @ u_ref) / db_den) * ax_b if abs(db_den) > 1.0e-12 else pb
    offset = float(np.linalg.norm(qa - qb))
    cos_t = min(1.0, max(-1.0, abs(float(ax_a @ ax_b))))
    tilt_deg = math.degrees(math.acos(cos_t))
    passed = (offset <= spec.max_axis_offset_mm + 1.0e-9) and (tilt_deg <= spec.max_tilt_deg + 1.0e-9)
    return CoaxialityResult(
        name=spec.name,
        part_a=spec.part_a,
        part_b=spec.part_b,
        passed=passed,
        axis_offset_mm=offset,
        tilt_deg=tilt_deg,
        fitted_radius_a_mm=ra,
        fitted_radius_b_mm=rb,
        n_tris_a=na,
        n_tris_b=nb,
    )


def check_step_assembly_geometry_gpu(
    parts: Mapping[str, Any] | Sequence[Any],
    *,
    min_clearance_mm: float = 0.0,
    max_dist_mm: float | None = None,
    overlap_tol_mm3: float = OVERLAP_TOL_MM3,
    contact_tol_mm: float = 0.05,
    skip_pairs: Sequence[tuple[str, str]] | set[tuple[str, str]] = (),
    keep_outs: Sequence[KeepOutSpec | Mapping[str, Any]] = (),
    coaxial_bore_specs: Sequence[CoaxialBoreSpec | Mapping[str, Any]] = (),
    bolt_circles: Sequence[BoltCircleSpec | Mapping[str, Any]] = (),
    check_single_component: bool = True,
    chord_penetration_guard: bool | None = None,
    compute_overlap_volume: bool = True,
    precision: str | PrecisionPreset | None = None,
    linear_deflection_mm: float | None = None,
    angular_deflection_rad: float | None = None,
    device: str | None = None,
) -> StepAssemblyGeometryResult:
    """Static multi-part clearance, overlap volume, keep-out & coaxiality verification on GPU.

    Pipeline:
    1. Ensure all parts are uploaded as reusable `GpuBvhPart` objects (accepting prebuilt
       parts, raw `.STEP` paths/bytes + optional `transform_4x4`, or raw `(verts, tris)`).
    2. Check per-part `n_components == 1` (if enabled).
    3. Broad-phase AABB filter across all $N(N-1)/2$ pairs.
    4. Narrow-phase GPU BVH exact FP64 distance + bidirectional winding-number penetration
       depth across all close pairs (`d_aabb <= max(min_clearance_mm, contact_tol_mm)`).
    5. Selective `manifold3d` boolean intersection volume ONLY for pairs with
       `min_distance_mm <= contact_tol_mm` or `max_penetration_mm > 0`.
    6. Keep-out clearances and optional bore/bolt-circle coaxiality fits.
    """
    t0 = time.perf_counter()
    if not math.isfinite(float(min_clearance_mm)):
        raise ValueError(f"min_clearance_mm must be finite, got {min_clearance_mm!r}")
    max_dist_req: float | None = None
    if max_dist_mm is not None:
        max_dist_req = float(max_dist_mm)
        if not (math.isfinite(max_dist_req) and max_dist_req >= 0.0):
            raise ValueError(f"max_dist_mm must be finite and >= 0, got {max_dist_mm!r}")
        if float(min_clearance_mm) > max_dist_req + 1.0e-12:
            raise ValueError(
                f"max_dist_mm ({max_dist_req:g}) must be >= min_clearance_mm ({float(min_clearance_mm):g})"
            )
    if not (math.isfinite(float(overlap_tol_mm3)) and float(overlap_tol_mm3) >= 0.0):
        raise ValueError(f"overlap_tol_mm3 must be finite and >= 0, got {overlap_tol_mm3!r}")
    if not (math.isfinite(float(contact_tol_mm)) and float(contact_tol_mm) >= 0.0):
        raise ValueError(f"contact_tol_mm must be finite and >= 0, got {contact_tol_mm!r}")
    effective_compute_vol = bool(compute_overlap_volume) and _manifold3d_available()
    stage_ms: dict[str, float] = {}
    preset = resolve_precision_preset(
        precision,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        chord_penetration_guard=chord_penetration_guard,
    )
    linear_deflection_mm = preset.linear_deflection_mm
    angular_deflection_rad = preset.angular_deflection_rad
    chord_penetration_guard = preset.chord_penetration_guard

    t_load = time.perf_counter()
    parts_map = _normalize_parts_map(
        parts,
        device=device,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
    )
    stage_ms["load_bvh_ms"] = (time.perf_counter() - t_load) * 1.0e3
    names = list(parts_map.keys())
    active_dev = parts_map[names[0]].device if names else resolve_device(device)

    part_components = {n: parts_map[n].n_components for n in names}
    single_comp_viols = [n for n, nc in part_components.items() if nc != 1] if check_single_component else []

    skip_norm = {tuple(sorted((str(a), str(b)))) for a, b in skip_pairs}
    n_p = len(names)
    bvh_cut = max(float(min_clearance_mm), float(contact_tol_mm), 0.0)

    name_to_idx = {n: idx for idx, n in enumerate(names)}
    skip_idx_set: set[tuple[int, int]] = set()
    for a_s, b_s in skip_norm:
        ia_s = name_to_idx.get(a_s)
        ib_s = name_to_idx.get(b_s)
        if ia_s is not None and ib_s is not None and ia_s != ib_s:
            skip_idx_set.add((ia_s, ib_s) if ia_s < ib_s else (ib_s, ia_s))
    n_pairs_total = (n_p * (n_p - 1)) // 2 - len(skip_idx_set)

    t_broad = time.perf_counter()
    los = np.array([parts_map[n].aabb_min_mm for n in names], dtype=np.float64) if n_p else np.zeros((0, 3))
    his = np.array([parts_map[n].aabb_max_mm for n in names], dtype=np.float64) if n_p else np.zeros((0, 3))
    if max_dist_req is not None:
        ii, jj, aabb_gaps = _sap_aabb_pairs_f64(los, his, max_dist_req + 1.0e-9)
        if skip_idx_set and ii.size > 0:
            keep_m = np.fromiter(
                ((int(a), int(b)) not in skip_idx_set for a, b in zip(ii.tolist(), jj.tolist())),
                dtype=bool,
                count=int(ii.size),
            )
            ii = ii[keep_m]
            jj = jj[keep_m]
            aabb_gaps = aabb_gaps[keep_m]
    else:
        ii, jj = np.triu_indices(n_p, k=1)
        aabb_gaps = _aabb_gap_batch_f64(los[ii], his[ii], los[jj], his[jj]) if ii.size > 0 else np.zeros(0)
        if skip_idx_set and ii.size > 0:
            keep_m = np.ones(int(ii.size), dtype=bool)
            for ia_s, ib_s in skip_idx_set:
                flat_k = ia_s * n_p - (ia_s * (ia_s + 1)) // 2 + (ib_s - ia_s - 1)
                keep_m[flat_k] = False
            ii = ii[keep_m]
            jj = jj[keep_m]
            aabb_gaps = aabb_gaps[keep_m]
    stage_ms["broadphase_ms"] = (time.perf_counter() - t_broad) * 1.0e3

    pairs_out: list[PairGeometryResult] = []
    n_pairs_bvh = 0
    n_pairs_bool = 0
    max_ov = 0.0
    min_clr = float("inf")
    bvh_prefix = "gpu_bvh" if active_dev != "numpy" else "cpu_bvh"

    t_narrow = time.perf_counter()
    t_bool_acc = 0.0
    if ii.size > 0:
        close_m = aabb_gaps <= bvh_cut + 1.0e-9
        far_m = ~close_m
        close_indices: list[tuple[float, int, int]] = list(
            zip(aabb_gaps[close_m].tolist(), ii[close_m].tolist(), jj[close_m].tolist())
        )
        far_indices: list[tuple[float, int, int]] = list(
            zip(aabb_gaps[far_m].tolist(), ii[far_m].tolist(), jj[far_m].tolist())
        )
    else:
        close_indices = []
        far_indices = []

    # If ALL pairs are far apart (and within max_dist_mm when bounded), still compute exact BVH distance for the closest pair
    if not close_indices and far_indices:
        far_indices.sort()
        if max_dist_req is None or far_indices[0][0] <= max_dist_req + 1.0e-9:
            close_indices.append(far_indices.pop(0))

    far_pair_refs: list[tuple[float, int, int, int]] = []  # (aabb_gap, out_idx, i, j)
    for g, i, j in far_indices:
        na, nb = names[i], names[j]
        far_pair_refs.append((g, len(pairs_out), i, j))
        pairs_out.append(
            PairGeometryResult(
                part_a=na,
                part_b=nb,
                passed=True,
                min_distance_mm=g,
                max_penetration_mm=0.0,
                signed_clearance_mm=g,
                overlap_mm3=0.0,
                decided_by="aabb_bound",
            )
        )
        if g < min_clr:
            min_clr = g

    close_indices.sort()
    bvh_cap = max(bvh_cut, 0.25) if max_dist_req is None else max(bvh_cut, min(max_dist_req, 0.25))
    deferred_far_pairs: list[tuple[float, int, int, int, bool]] = []  # (lb, out_idx, i, j, is_pen_or_bool)
    close_pair_objs = [
        (parts_map[names[i]], parts_map[names[j]]) for _, i, j in close_indices
    ]
    close_dist_results = (
        pair_distance_batch_gpu(
            close_pair_objs,
            check_penetration=True,
            max_dist_mm=bvh_cap,
            exact=True,
        )
        if close_pair_objs
        else []
    )
    for (_, i, j), dist_res in zip(close_indices, close_dist_results):
        na, nb = names[i], names[j]
        pa, pb = parts_map[na], parts_map[nb]
        n_pairs_bvh += 1
        ov = 0.0
        decided = bvh_prefix
        chord_tangent = False
        both_wt = bool(pa.watertight) and bool(pb.watertight)
        shallow_ov_cand = (
            both_wt
            and (dist_res.min_distance_mm <= 1.0e-9)
            and _shallow_overlap_can_exceed_tol(pa, pb, overlap_tol_mm3)
        )
        is_bvh_pen = (dist_res.max_penetration_mm > 0.0) or dist_res.has_strict_crossing
        need_bool = is_bvh_pen or shallow_ov_cand
        gpu_pen_fail = False
        bool_verified = False
        if need_bool:
            if effective_compute_vol and both_wt:
                tb0 = time.perf_counter()
                ov_raw = overlap_volume_mm3(pa, pb)
                t_bool_acc += (time.perf_counter() - tb0) * 1.0e3
                n_pairs_bool += 1
                if not math.isfinite(ov_raw):
                    ov = 0.0
                    gpu_pen_fail = True
                    decided = f"{bvh_prefix}(manifold_error_fail_closed)"
                else:
                    ov = float(ov_raw)
                    bool_verified = True
                    decided = f"{bvh_prefix}+manifold3d"
                    # Curved STEP nominal-fit chord-sag guard: only exempt genuine curved-surface
                    # grazing slivers within 0.5*(eps_a + eps_b) (never flat faces or through-pins).
                    if chord_penetration_guard and ov > overlap_tol_mm3:
                        if _is_chord_tangent_exempt(
                            pa,
                            pb,
                            max_penetration_mm=dist_res.max_penetration_mm,
                            chord_penetration_guard=chord_penetration_guard,
                            overlap_mm3=ov,
                            overlap_tol_mm3=overlap_tol_mm3,
                            use_boolean_thickness=True,
                        ):
                            chord_tangent = True
                            decided = f"{bvh_prefix}+manifold3d(chord_tangent)"
            elif is_bvh_pen:
                # Pure-BVH pass/fail mode or non-watertight operand (fail-closed: never exonerate via 0.0 boolean)
                if _is_chord_tangent_exempt(
                    pa,
                    pb,
                    max_penetration_mm=dist_res.max_penetration_mm,
                    chord_penetration_guard=chord_penetration_guard,
                    overlap_mm3=None,
                    overlap_tol_mm3=overlap_tol_mm3,
                    use_boolean_thickness=False,
                ):
                    chord_tangent = True
                    decided = f"{bvh_prefix}(chord_tangent)"
                else:
                    gpu_pen_fail = True
                    decided = (
                        f"{bvh_prefix}(gpu_penetrating_non_watertight)"
                        if (effective_compute_vol and not both_wt)
                        else f"{bvh_prefix}(gpu_penetrating)"
                    )
            elif dist_res.min_distance_mm <= contact_tol_mm + 1.0e-9:
                decided = f"{bvh_prefix}(flush_clear)"
        elif dist_res.min_distance_mm <= contact_tol_mm + 1.0e-9:
            decided = f"{bvh_prefix}(flush_clear)"

        if dist_res.min_distance_mm >= bvh_cap - 1.0e-9 and (
            max_dist_req is None or bvh_cap < max_dist_req - 1.0e-9
        ):
            deferred_far_pairs.append((dist_res.lower_bound_mm, len(pairs_out), i, j, need_bool))

        eff_ov = 0.0 if chord_tangent else ov
        if eff_ov > max_ov:
            max_ov = eff_ov
        s_clr = dist_res.signed_clearance_mm
        if (not gpu_pen_fail) and s_clr < 0.0 and (
            chord_tangent or (bool_verified and eff_ov <= overlap_tol_mm3)
        ):
            # Flush/nominal contact with verified zero solid overlap: clamp surface tessellation noise
            s_clr = 0.0
        if s_clr < min_clr:
            min_clr = s_clr
        pair_ok = (not gpu_pen_fail) and (eff_ov <= overlap_tol_mm3) and (
            min_clearance_mm <= 0.0 or s_clr >= min_clearance_mm - 1.0e-6
        )
        pairs_out.append(
            PairGeometryResult(
                part_a=na,
                part_b=nb,
                passed=pair_ok,
                min_distance_mm=dist_res.min_distance_mm,
                max_penetration_mm=dist_res.max_penetration_mm,
                signed_clearance_mm=s_clr,
                overlap_mm3=ov,
                decided_by=decided,
            )
        )

    # Resolve exact uncapped distances for ALL deferred pairs (including enclosed penetrating pairs) that hit bvh_cap
    if deferred_far_pairs:
        deferred_far_pairs.sort()
        deferred_objs = [
            (parts_map[names[i]], parts_map[names[j]]) for _, _, i, j, _ in deferred_far_pairs
        ]
        deferred_res = pair_distance_batch_gpu(
            deferred_objs,
            check_penetration=False,
            max_dist_mm=max_dist_req,
            exact=True,
        )
        for (_, out_idx, _, _, is_pen_or_bool), dr_ex in zip(deferred_far_pairs, deferred_res):
            prev = pairs_out[out_idx]
            if is_pen_or_bool:
                pairs_out[out_idx] = PairGeometryResult(
                    part_a=prev.part_a,
                    part_b=prev.part_b,
                    passed=prev.passed,
                    min_distance_mm=dr_ex.min_distance_mm,
                    max_penetration_mm=prev.max_penetration_mm,
                    signed_clearance_mm=prev.signed_clearance_mm,
                    overlap_mm3=prev.overlap_mm3,
                    decided_by=prev.decided_by,
                )
            else:
                pairs_out[out_idx] = PairGeometryResult(
                    part_a=prev.part_a,
                    part_b=prev.part_b,
                    passed=(min_clearance_mm <= 0.0 or dr_ex.min_distance_mm >= min_clearance_mm - 1.0e-6),
                    min_distance_mm=dr_ex.min_distance_mm,
                    max_penetration_mm=prev.max_penetration_mm,
                    signed_clearance_mm=dr_ex.min_distance_mm,
                    overlap_mm3=prev.overlap_mm3,
                    decided_by=prev.decided_by,
                )

    # Maintain an exact global minimum-clearance incumbent: refine any aabb_bound pair
    # whose AABB gap lower bound lies below the best exact surface clearance.
    if far_pair_refs:
        exact_incumbent = min(
            (p.signed_clearance_mm for p in pairs_out if p.decided_by != "aabb_bound"),
            default=float("inf"),
        )
        if max_dist_req is not None:
            exact_incumbent = min(exact_incumbent, max_dist_req + 1.0e-9)
        cand_far = [r for r in far_pair_refs if r[0] < exact_incumbent]
        if cand_far:
            cand_far.sort()
            pos_f = 0
            n_cf = len(cand_far)
            while pos_f < n_cf:
                if cand_far[pos_f][0] >= exact_incumbent:
                    break
                batch_far: list[tuple[float, int, int, int]] = []
                while pos_f < n_cf and len(batch_far) < 16 and cand_far[pos_f][0] < exact_incumbent:
                    batch_far.append(cand_far[pos_f])
                    pos_f += 1
                if not batch_far:
                    break
                far_objs = [
                    (parts_map[names[i]], parts_map[names[j]]) for _, _, i, j in batch_far
                ]
                far_res = pair_distance_batch_gpu(
                    far_objs,
                    check_penetration=False,
                    max_dist_mm=max_dist_req,
                    exact=True,
                )
                for (_, out_idx, _, _), dr_far in zip(batch_far, far_res):
                    n_pairs_bvh += 1
                    prev = pairs_out[out_idx]
                    d_far = dr_far.min_distance_mm
                    pairs_out[out_idx] = PairGeometryResult(
                        part_a=prev.part_a,
                        part_b=prev.part_b,
                        passed=(min_clearance_mm <= 0.0 or d_far >= min_clearance_mm - 1.0e-6),
                        min_distance_mm=d_far,
                        max_penetration_mm=0.0,
                        signed_clearance_mm=d_far,
                        overlap_mm3=0.0,
                        decided_by=bvh_prefix,
                    )
                    if d_far < exact_incumbent:
                        exact_incumbent = d_far

    measured_clrs = [p.signed_clearance_mm for p in pairs_out if p.decided_by != "aabb_bound"]
    min_clr = (
        min(measured_clrs)
        if measured_clrs
        else min((p.signed_clearance_mm for p in pairs_out), default=float("inf"))
    )

    stage_ms["narrowphase_bvh_ms"] = (time.perf_counter() - t_narrow) * 1.0e3 - t_bool_acc
    stage_ms["boolean_overlap_ms"] = t_bool_acc

    # Keep-out clearances
    t_ko = time.perf_counter()
    ko_results: list[KeepOutCheckResult] = []
    min_ko_clr: float | None = None
    for raw_ko in keep_outs:
        ko_spec = _coerce_keepout(raw_ko)
        if ko_spec.parts is not None:
            missing_ko = [pname for pname in ko_spec.parts if pname not in parts_map]
            if missing_ko:
                raise ValueError(
                    f"KeepOutSpec {ko_spec.name!r} references unknown part(s): {missing_ko}"
                )
            target_names = list(ko_spec.parts)
        else:
            target_names = list(names)
        ko_part = _build_keepout_part(ko_spec, device=active_dev)
        ko_dist_results = (
            pair_distance_batch_gpu(
                [(parts_map[pname], ko_part) for pname in target_names],
                check_penetration=True,
                exact=True,
            )
            if target_names
            else []
        )
        best_clr = float("inf")
        best_part: str | None = None
        best_ov = 0.0
        any_pen_fail = False
        for pname, dr in zip(target_names, ko_dist_results):
            p = parts_map[pname]
            is_pen = bool(dr.is_penetrating)
            both_wt_ko = bool(p.watertight) and bool(ko_part.watertight)
            shallow_ko = (
                both_wt_ko
                and (dr.min_distance_mm <= 1.0e-9)
                and _shallow_overlap_can_exceed_tol(p, ko_part, overlap_tol_mm3)
            )
            ov = 0.0
            pen_fail = False
            ko_bool_ok = False
            if is_pen or shallow_ko:
                if effective_compute_vol and both_wt_ko:
                    ov_raw = overlap_volume_mm3(p, ko_part)
                    if not math.isfinite(ov_raw):
                        ov = 0.0
                        pen_fail = True
                    else:
                        ov = float(ov_raw)
                        ko_bool_ok = True
                        if ov > overlap_tol_mm3:
                            pen_fail = True
                elif is_pen:
                    pen_fail = True
            any_pen_fail = any_pen_fail or pen_fail
            s_c = dr.signed_clearance_mm
            if (not pen_fail) and ko_bool_ok and ov <= overlap_tol_mm3 and s_c < 0.0:
                s_c = 0.0
            if s_c < best_clr or (s_c == best_clr and ov > best_ov):
                best_clr = s_c
                best_part = pname
            if ov > best_ov:
                best_ov = ov
        ko_ok = (
            (not any_pen_fail)
            and (best_ov <= overlap_tol_mm3)
            and (best_clr >= ko_spec.min_clearance_mm - 1.0e-6)
        )
        ko_results.append(
            KeepOutCheckResult(
                name=ko_spec.name,
                kind=ko_spec.kind,
                passed=ko_ok,
                min_clearance_mm=best_clr,
                required_clearance_mm=ko_spec.min_clearance_mm,
                closest_part=best_part,
                overlap_mm3=best_ov,
            )
        )
        if min_ko_clr is None or best_clr < min_ko_clr:
            min_ko_clr = best_clr
    stage_ms["keepouts_ms"] = (time.perf_counter() - t_ko) * 1.0e3

    # Coaxial bore specs & bolt circles
    t_coax = time.perf_counter()
    coax_results: list[CoaxialityResult] = []
    for raw_cb in coaxial_bore_specs:
        cb = raw_cb if isinstance(raw_cb, CoaxialBoreSpec) else CoaxialBoreSpec(**dict(raw_cb))
        coax_results.append(_eval_coaxial_bore(cb, parts_map))

    for raw_bc in bolt_circles:
        bc = raw_bc if isinstance(raw_bc, BoltCircleSpec) else BoltCircleSpec(**dict(raw_bc))
        if int(bc.n_bolts) < 1:
            raise ValueError(f"BoltCircleSpec {bc.name!r} requires n_bolts >= 1, got {bc.n_bolts!r}")
        e1, e2, axis = _orthonormal_basis_from_z(np.asarray(bc.axis_dir, dtype=np.float64))
        if bc.ref_x_dir is not None:
            rx = np.asarray(bc.ref_x_dir, dtype=np.float64).reshape(3)
            rx = rx - float(rx @ axis) * axis
            if float(np.linalg.norm(rx)) > 1.0e-12:
                e1 = rx / float(np.linalg.norm(rx))
                e2 = np.cross(axis, e1)
        ctr = np.asarray(bc.center_mm, dtype=np.float64).reshape(3)
        for bi in range(bc.n_bolts):
            ang = math.radians(bc.start_angle_deg + bi * (360.0 / bc.n_bolts))
            h_orig = ctr + bc.bolt_circle_radius_mm * (math.cos(ang) * e1 + math.sin(ang) * e2)
            sub = CoaxialBoreSpec(
                name=f"{bc.name}[{bi}]",
                part_a=bc.part_a,
                part_b=bc.part_b,
                axis_origin_mm=(float(h_orig[0]), float(h_orig[1]), float(h_orig[2])),
                axis_dir=bc.axis_dir,
                z_span_a_mm=bc.z_span_a_mm,
                z_span_b_mm=bc.z_span_b_mm,
                nominal_radius_mm=bc.hole_radius_a_mm,
                nominal_radius_b_mm=bc.hole_radius_b_mm,
                radial_search_tol_mm=bc.radial_search_tol_mm,
                is_bore_a=True,
                is_bore_b=True,
                max_axis_offset_mm=bc.max_axis_offset_mm,
                max_tilt_deg=bc.max_tilt_deg,
            )
            coax_results.append(_eval_coaxial_bore(sub, parts_map))
    stage_ms["coaxiality_ms"] = (time.perf_counter() - t_coax) * 1.0e3

    passed = (
        all(p.passed for p in pairs_out)
        and all(k.passed for k in ko_results)
        and all(c.passed for c in coax_results)
        and (len(single_comp_viols) == 0)
    )
    wall_ms = (time.perf_counter() - t0) * 1.0e3
    return StepAssemblyGeometryResult(
        passed=passed,
        pairs=pairs_out,
        max_overlap_mm3=max_ov,
        min_clearance_mm=min_clr if math.isfinite(min_clr) else float("inf"),
        min_keepout_clr_mm=min_ko_clr,
        keepout_clearances=ko_results,
        coaxial_results=coax_results,
        part_components=part_components,
        single_component_violations=single_comp_viols,
        n_pairs_total=n_pairs_total,
        n_pairs_bvh=n_pairs_bvh,
        n_pairs_boolean=n_pairs_bool,
        wall_ms=wall_ms,
        stage_ms=stage_ms,
        device=active_dev,
    )


check_assembly_geometry_gpu = check_step_assembly_geometry_gpu
check_step_assembly = check_step_assembly_geometry_gpu
